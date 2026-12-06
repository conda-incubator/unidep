"""unidep - Unified Conda and Pip requirements management.

Verion conflict detections and resolution.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import TYPE_CHECKING, get_args

from packaging import version
from packaging.specifiers import Specifier

from unidep.platform_definitions import Platform, Spec
from unidep.utils import defaultdict_to_dict

if TYPE_CHECKING:
    from unidep.platform_definitions import CondaPip

# Full PEP 440 + conda operator set, ordered longest-prefix-first for matching
ALL_VERSION_OPERATORS: tuple[str, ...] = (
    "===",
    "==",
    "~=",
    ">=",
    "<=",
    "!=",
    ">",
    "<",
    "=",
)

# Subset used for conflict resolution (excludes PEP 440-only operators)
VALID_OPERATORS = [op for op in ALL_VERSION_OPERATORS if op not in ("===", "==", "~=")]

_REPO_URL = "https://github.com/conda-incubator/unidep"


def extract_version_operator(constraint: str) -> str:
    """Extract the version operator prefix from a constraint string.

    Returns the matched operator or "" if none matches.
    This is a pure extraction helper — it does not validate.
    """
    constraint = constraint.strip()
    return next(
        (op for op in ALL_VERSION_OPERATORS if constraint.startswith(op)),
        "",
    )


def _prepare_specs_for_conflict_resolution(
    requirements: dict[str, list[Spec]],
) -> dict[str, dict[Platform | None, dict[CondaPip, list[Spec]]]]:
    """Prepare and group metadata for conflict resolution.

    This function groups metadata by platform and source for each package.

    :param requirements: Dictionary mapping package names to a list of Spec objects.
    :return: Dictionary mapping package names to grouped metadata.
    """
    prepared_data = {}
    for package, spec_list in requirements.items():
        grouped_specs: dict[Platform | None, dict[CondaPip, list[Spec]]] = defaultdict(
            lambda: defaultdict(list),
        )
        for spec in spec_list:
            _platforms = spec.platforms()
            if _platforms is None:
                _platforms = [None]  # type: ignore[list-item]
            for _platform in _platforms:
                grouped_specs[_platform][spec.which].append(spec)

        prepared_data[package] = grouped_specs
    return defaultdict_to_dict(prepared_data)


def _pop_unused_platforms_and_maybe_expand_none(
    platform_data: dict[Platform | None, dict[CondaPip, list[Spec]]],
    platforms: list[Platform] | None,
) -> None:
    """Expand `None` to all platforms if there is a platform besides None."""
    allowed_platforms = get_args(Platform)
    if platforms:
        allowed_platforms = platforms  # type: ignore[assignment]

    # If there is a platform besides None, expand None to all platforms
    if len(platform_data) > 1 and None in platform_data:
        sources = platform_data.pop(None)
        for _platform in allowed_platforms:
            for which, specs in sources.items():
                platform_data.setdefault(_platform, {}).setdefault(which, []).extend(
                    specs,
                )

    # Remove platforms that are not allowed
    to_pop = platform_data.keys() - allowed_platforms
    to_pop.discard(None)
    for _platform in to_pop:
        platform_data.pop(_platform)


def _maybe_new_spec_with_combined_pinnings(
    specs: list[Spec],
    *,
    strict_conda_prefix: bool = False,
) -> Spec:
    pinned_specs = [m for m in specs if m.pin is not None]
    if len(pinned_specs) == 1:
        return pinned_specs[0]
    if len(pinned_specs) > 1:
        first = pinned_specs[0]
        pins = [m.pin for m in pinned_specs if m.pin is not None]
        pin = combine_version_pinnings(
            pins,
            name=first.name,
            which=first.which,
            strict_conda_prefix=strict_conda_prefix,
        )
        return Spec(
            name=first.name,
            which=first.which,
            pin=pin,
            identifier=first.identifier,  # should I create a new one?
        )

    # Flatten the list
    return specs[0]


def _combine_pinning_within_platform(
    data: dict[Platform | None, dict[CondaPip, list[Spec]]],
) -> dict[Platform | None, dict[CondaPip, Spec]]:
    reduced_data: dict[Platform | None, dict[CondaPip, Spec]] = {}
    for _platform, packages in data.items():
        reduced_data[_platform] = {}
        for which, specs in packages.items():
            spec = _maybe_new_spec_with_combined_pinnings(specs)
            reduced_data[_platform][which] = spec
    return reduced_data


class VersionConflictError(ValueError):
    """Raised when a version conflict is detected."""


def _add_optional_dependencies(
    requirements: dict[str, list[Spec]],
    optional_dependencies: dict[str, dict[str, list[Spec]]] | None,
) -> None:
    """Add optional dependencies to the requirements dictionary."""
    if optional_dependencies is None:
        return
    for dependencies in optional_dependencies.values():
        for pkg, specs in dependencies.items():
            requirements.setdefault(pkg, []).extend(specs)


def resolve_conflicts(
    requirements: dict[str, list[Spec]],
    platforms: list[Platform] | None = None,
    optional_dependencies: dict[str, dict[str, list[Spec]]] | None = None,
) -> dict[str, dict[Platform | None, dict[CondaPip, Spec]]]:
    """Resolve conflicts in a dict-based requirements model.

    This helper consolidates within-source duplicates on
    ``ParsedRequirements.requirements`` and preserves conda/pip alternatives in the
    returned metadata. CLI-facing renderers instead consume
    ``parse_requirements(...).dependency_entries`` and apply source selection later.

    Parameters
    ----------
    requirements
        Dictionary mapping package names to a list of Spec objects.
        Typically ``ParsedRequirements.requirements`` is passed here, which is
        returned by `parse_requirements`.
    platforms
        List of platforms to resolve conflicts for.
        Typically ``ParsedRequirements.platforms`` is passed here, which is
        returned by `parse_requirements`.
    optional_dependencies
        Dictionary mapping package names to a dictionary of optional dependencies.
        Typically ``ParsedRequirements.optional_dependencies`` is passed here, which is
        returned by `parse_requirements`. If passing this argument, all optional
        dependencies will be added to the requirements dictionary. Pass `None` to
        ignore optional dependencies.

    Returns
    -------
    Dictionary mapping package names to a dictionary of resolved metadata.
    The resolved metadata is a dictionary mapping platforms to a dictionary
    mapping sources to a single `Spec` object.

    """
    if platforms and not set(platforms).issubset(get_args(Platform)):
        msg = f"Invalid platform: {platforms}, must contain only {get_args(Platform)}"
        raise VersionConflictError(msg)

    _add_optional_dependencies(requirements, optional_dependencies)

    prepared = _prepare_specs_for_conflict_resolution(requirements)
    for data in prepared.values():
        _pop_unused_platforms_and_maybe_expand_none(data, platforms)
    return {
        pkg: _combine_pinning_within_platform(data) for pkg, data in prepared.items()
    }


def _parse_pinning(pinning: str) -> tuple[str, version.Version]:
    """Separates the operator and the version number."""
    pinning = pinning.strip()
    operator = extract_version_operator(pinning)
    if operator and operator in VALID_OPERATORS:
        version_part = pinning[len(operator) :].strip()
        if version_part:
            try:
                return operator, version.parse(version_part)
            except version.InvalidVersion:
                pass

    msg = f"Invalid version pinning: '{pinning}', must start with one of {VALID_OPERATORS}"  # noqa: E501
    raise VersionConflictError(msg)


def _is_redundant(pinning: str, other_pinnings: list[str]) -> bool:
    """Determines if a version pinning is redundant given a list of other pinnings."""
    operator = extract_version_operator(pinning)
    if not operator.startswith(("<", ">")):
        return False  # Prefix pins and exclusions are never removed here.
    op, version = _parse_pinning(pinning)

    for other in other_pinnings:
        if other == pinning or not other.startswith(op[0]):
            continue
        other_op, other_version = _parse_pinning(other)

        if op.startswith("<") and version > other_version:
            return True
        if op.startswith(">") and version < other_version:
            return True
        if version == other_version and (
            len(op) > len(other_op) or (op == other_op and other < pinning)
        ):
            return True

    return False


def _is_valid_pinning(pinning: str) -> bool:
    """Checks if a version pinning string is valid."""
    if any(op in pinning for op in VALID_OPERATORS):
        try:
            # Attempt to parse the version part of the pinning
            _parse_pinning(pinning)
            return True  # noqa: TRY300
        except VersionConflictError:
            # If parsing fails, the pinning is not valid
            return False
    # If the pinning doesn't contain any recognized operator, it's not valid
    return False


def _deduplicate(pinnings: list[str]) -> list[str]:
    """Removes duplicate strings."""
    return list(dict.fromkeys(pinnings))  # preserve order


def _split_pinnings(pinnings: list[str]) -> list[str]:
    """Extracts version pinnings from a list of Spec objects."""
    return [_pin.lstrip().rstrip() for pin in pinnings for _pin in pin.split(",")]


def _equality_pinnings_are_compatible(pinnings: list[str], which: CondaPip) -> bool:
    if which == "pip":
        return len({_parse_pinning(pin)[1] for pin in pinnings}) == 1
    narrowest = max(pinnings, key=len)
    return all(pin == narrowest or narrowest.startswith(f"{pin}.") for pin in pinnings)


def _check_pinning_bounds(
    pinnings: list[str],
    error_message: str,
    *,
    conda_prefix: str | None,
    strict_conda_prefix: bool,
) -> None:
    constraints = [
        (pin, *_parse_pinning(pin)) for pin in pinnings if not pin.startswith("=")
    ]
    if conda_prefix is not None and constraints:
        prefix = conda_prefix[1:]
        if all(part.isdecimal() for part in prefix.split(".")):
            head, _, last = prefix.rpartition(".")
            next_prefix = f"{head}.{int(last) + 1}" if head else str(int(last) + 1)
            # Prefix matching includes prereleases of this prefix, but not those of
            # the next prefix. These bounds are for validation, not for export.
            constraints[:0] = [
                (conda_prefix, ">=", version.Version(f"{prefix}.dev0")),
                (conda_prefix, "<", version.Version(f"{next_prefix}.dev0")),
            ]
        elif strict_conda_prefix:
            msg = f"Cannot safely combine Conda prefix '{conda_prefix}' with bounds."
            raise VersionConflictError(msg)
        # In a single platform's export, Conda can handle unmodeled prefixes.

    exclusions = {ver: pin for pin, op, ver in constraints if op == "!="}
    for first, second in combinations(constraints, 2):
        pin, op1, ver1 = first
        other_pin, op2, ver2 = second
        msg = f"{error_message}: {pin} and {other_pin}"
        if op1.startswith("<") and op2.startswith(">"):
            op1, ver1, op2, ver2 = op2, ver2, op1, ver1
        if not (op1.startswith(">") and op2.startswith("<")):
            continue
        if ver1 > ver2 or (ver1 == ver2 and (op1 == ">" or op2 == "<")):
            raise VersionConflictError(msg)
        if ver1 == ver2 and ver1 in exclusions:
            msg += f" leave only {ver1}, excluded by {exclusions[ver1]}"
            raise VersionConflictError(msg)


def combine_version_pinnings(
    pinnings: list[str],
    *,
    name: str | None = None,
    which: CondaPip = "conda",
    strict_conda_prefix: bool = False,
) -> str:
    """Combine version pins, checking opaque Conda prefixes only in strict mode."""
    pinnings = [p for p in pinnings if p != ""]
    pinnings = _split_pinnings(pinnings)
    pinnings = _deduplicate(pinnings)
    if len(pinnings) == 1:
        return pinnings[0]
    for pin in pinnings:
        version_pin = (
            pin.removesuffix(".*") if which == "conda" and pin.startswith("=") else pin
        )
        if not _is_valid_pinning(version_pin):
            ops = ", ".join(VALID_OPERATORS)
            url = f"{_REPO_URL}/blob/main/README.md#supported-version-pinnings"
            msg = (
                f"Invalid version pinning '{pin}' for '{name}'. "
                "UniDep supports only the following operators for combining pinnings: "
                f"{ops}. For complex pinnings (like VCS URLs, local paths, or build"
                " strings), ensure all pinnings are identical. Divergent complex"
                f" pinnings cannot be combined. See {url} for more information."
            )

            raise VersionConflictError(msg)

    valid_pinnings = _deduplicate([p.replace(" ", "") for p in pinnings])
    exact_pinnings = [p for p in valid_pinnings if p.startswith("=")]
    if len(exact_pinnings) > 1 and not _equality_pinnings_are_compatible(
        exact_pinnings,
        which,
    ):
        pinnings_str = ", ".join(exact_pinnings)
        msg = f"Multiple exact version pinnings found: {pinnings_str} for `{name}`"
        raise VersionConflictError(msg)

    err_msg = f"Contradictory version pinnings found for `{name}`"

    # Conda '=' is a prefix, not an exact version. Leave it intersected with
    # the other constraints so neither a narrower prefix nor an exclusion is lost.
    if exact_pinnings and which == "pip":
        exact_pin = min(exact_pinnings)
        equality = Specifier(f"={exact_pin}")
        exact_version = version.parse(equality.version)
        retained = [exact_pin]
        for other_pin in valid_pinnings:
            if not other_pin.startswith("="):
                op, ver = _parse_pinning(other_pin)
                if op == "!=" and Specifier(other_pin).contains(
                    exact_version,
                    prereleases=True,
                ):
                    if equality.contains(ver, prereleases=True):
                        retained.append(other_pin)
                    continue
                if not (
                    (op == "<" and exact_version < ver)
                    or (op == "<=" and exact_version <= ver)
                    or (op == ">" and exact_version > ver)
                    or (op == ">=" and exact_version >= ver)
                ):
                    msg = f"{err_msg}: {exact_pin} and {other_pin}"
                    raise VersionConflictError(msg)
        return ",".join(retained)

    non_redundant_pinnings = [
        pin for pin in valid_pinnings if not _is_redundant(pin, valid_pinnings)
    ]

    _check_pinning_bounds(
        non_redundant_pinnings,
        err_msg,
        conda_prefix=max(exact_pinnings, key=len) if exact_pinnings else None,
        strict_conda_prefix=strict_conda_prefix,
    )
    return ",".join(non_redundant_pinnings)
