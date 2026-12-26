"""Shared conda/pip dependency selection for CLI-facing outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional, cast

from packaging.specifiers import InvalidSpecifier, Specifier
from packaging.version import Version

from unidep._conflicts import (
    VersionConflictError,
    combine_version_pinnings,
    extract_version_operator,
)
from unidep.platform_definitions import PLATFORM_SELECTOR_MAP, CondaPip, Platform, Spec
from unidep.utils import dependency_name_key, split_pip_marker

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from unidep._dependencies_parsing import DependencyEntry, DependencyOrigin

TargetPlatform = Optional[Platform]
FamilyKey = tuple[Optional[str], Optional[str]]


@dataclass(frozen=True)
class SourceRequirement:
    source: CondaPip
    spec: Spec
    family_key: FamilyKey
    base_name: str
    normalized_name: str
    extras: tuple[str, ...]
    declared_platforms: tuple[Platform, ...] | None
    origin: DependencyOrigin
    alternative: Spec | None
    marker: str = ""


@dataclass(frozen=True)
class MergedSourceCandidate:
    source: CondaPip
    spec: Spec
    normalized_name: str
    family_keys: tuple[FamilyKey, ...]
    requirements: tuple[SourceRequirement, ...]
    declared_scopes: tuple[tuple[Platform, ...] | None, ...]
    # Keep losing declarations without merging their pins into the winner.
    competing_requirements: tuple[SourceRequirement, ...] = ()


@dataclass(frozen=True)
class PlatformCandidates:
    platform: TargetPlatform
    conda: MergedSourceCandidate | None
    pip: list[MergedSourceCandidate]


def _operator_order_key(constraint: str) -> tuple[int, str]:
    op = extract_version_operator(constraint)
    order = {
        "===": 0,
        "==": 1,
        "~=": 2,
        ">=": 3,
        "<=": 4,
        "!=": 5,
        ">": 6,
        "<": 7,
        "=": 8,
    }
    return (order.get(op, len(order)), constraint)


def _canonicalize_joined_pinnings(pinnings: list[str]) -> str:
    seen: set[str] = set()
    for pinning in pinnings:
        for stripped in filter(None, (token.strip() for token in pinning.split(","))):
            seen.add(stripped)
    return ",".join(sorted(seen, key=_operator_order_key))


def _parse_pip_name(name: str) -> tuple[str, tuple[str, ...]]:
    if not name.endswith("]") or "[" not in name:
        return name, ()
    base_name, extras = name[:-1].split("[", 1)
    parsed = tuple(sorted(e.strip() for e in extras.split(",") if e.strip()))
    return base_name, parsed


def _build_pip_name(base_name: str, extras: tuple[str, ...]) -> str:
    if not extras:
        return base_name
    return f"{base_name}[{','.join(extras)}]"


def _spec_is_pinned(spec: Spec) -> bool:
    return spec.pin is not None


def _candidate_scope_rank(candidate: MergedSourceCandidate) -> float:
    ranks = [len(scope) for scope in candidate.declared_scopes if scope is not None]
    if not ranks:
        return math.inf
    return min(ranks)


def _candidate_has_universal_origin(candidate: MergedSourceCandidate) -> bool:
    return any(scope is None for scope in candidate.declared_scopes)


def _candidate_has_pip_extras(candidate: MergedSourceCandidate) -> bool:
    return candidate.source == "pip" and bool(_parse_pip_name(candidate.spec.name)[1])


def _candidate_display_key(
    candidate: MergedSourceCandidate,
) -> tuple[int, str, str]:
    return (
        0 if candidate.source == "conda" else 1,
        candidate.normalized_name,
        candidate.spec.name_with_pin(is_pip=candidate.source == "pip"),
    )


def _origin_to_text(origin: DependencyOrigin) -> str:
    parts = [origin.source_file.as_posix(), f"item {origin.dependency_index}"]
    if origin.optional_group is not None:
        parts.append(f"group {origin.optional_group}")
    if origin.local_dependency_chain:
        chain = " -> ".join(path.as_posix() for path in origin.local_dependency_chain)
        parts.append(f"via {chain}")
    return ", ".join(parts)


def _candidate_to_text(candidate: MergedSourceCandidate) -> str:
    rendered = candidate.spec.name_with_pin(is_pip=candidate.source == "pip")
    origins = "; ".join(_origin_to_text(req.origin) for req in candidate.requirements)
    return f"{candidate.source}: {rendered} ({origins})"


def _matches_pinned_local_version(pinnings: list[str]) -> bool | None:
    """Check a fixed local build against pip constraints using PEP 440 matching."""
    if not any("+" in pin for pin in pinnings):
        return None
    specs = []
    for pinning in pinnings:
        for token in pinning.split(","):
            pin = token.strip()
            if extract_version_operator(pin) == "=":
                pin = f"={pin}"
            try:
                specs.append(Specifier(pin))
            except InvalidSpecifier:
                return None
    for spec in specs:
        if spec.operator == "==" and "+" in spec.version:
            return all(s.contains(spec.version, prereleases=True) for s in specs)
    return None


def _merge_pin_strings(
    requirements: list[SourceRequirement],
    *,
    which: CondaPip,
) -> str | None:
    pinned = [req.spec.pin for req in requirements if req.spec.pin is not None]
    if not pinned:
        return None
    unique = list(dict.fromkeys(pinned))
    if len(unique) == 1:
        return unique[0]
    if which == "pip":
        local_match = _matches_pinned_local_version(unique)
        if local_match is not None:
            if not local_match:
                msg = (
                    "Contradictory version pinnings found for "
                    f"`{requirements[0].base_name}`: {', '.join(unique)}"
                )
                raise VersionConflictError(msg)
            return _canonicalize_joined_pinnings(unique)
        exact_pinnings = [
            pin for pin in unique if extract_version_operator(pin) in {"=", "==", "==="}
        ]
        if len(exact_pinnings) > 1 and not _joined_pinnings_are_safely_satisfiable(
            exact_pinnings,
        ):
            pinnings_str = ", ".join(exact_pinnings)
            msg = (
                "Multiple exact version pinnings found: "
                f"{pinnings_str} for `{requirements[0].base_name}`"
            )
            raise VersionConflictError(msg)
    try:
        merged = combine_version_pinnings(
            unique,
            name=requirements[0].base_name,
            which=which,
        )
        return _canonicalize_joined_pinnings([merged])
    except VersionConflictError:
        if which == "pip" and _joined_pinnings_are_safely_satisfiable(
            unique,
        ):
            return _canonicalize_joined_pinnings(unique)
        raise


def _bump_release_prefix(release: tuple[int, ...], prefix_len: int) -> str:
    assert 0 < prefix_len <= len(release)
    bumped = list(release[:prefix_len])
    bumped[-1] += 1
    return ".".join(str(part) for part in bumped)


def _normalize_pinning_token_for_satisfiability(  # noqa: PLR0911
    pinning: str,
) -> list[str] | None:
    if extract_version_operator(pinning) == "=":
        pinning = f"={pinning}"
    try:
        specifier = Specifier(pinning)
    except InvalidSpecifier:
        return None

    operator = specifier.operator
    version_text = specifier.version

    if operator in {">", ">=", "<", "<="}:
        return [f"{operator}{version_text}"]

    if operator == "!=":
        if "*" in version_text:
            return None
        return [f"!={version_text}"]

    if operator == "==":
        if version_text.endswith(".*"):
            prefix = version_text[:-2]
            parsed = Version(prefix)
            upper = _bump_release_prefix(parsed.release, len(parsed.release))
            return [f">={prefix}", f"<{upper}"]
        Version(version_text)
        return [f"={version_text}"]

    if operator == "~=":
        parsed = Version(version_text)
        upper = _bump_release_prefix(parsed.release, len(parsed.release) - 1)
        return [f">={version_text}", f"<{upper}"]

    return None


def _parse_supported_pinning(pinning: str) -> tuple[str, Version]:
    operator = extract_version_operator(pinning)
    assert operator
    version_text = pinning[len(operator) :].strip()
    return operator, Version(version_text)


def _stricter_lower_bound(
    current: tuple[Version, bool] | None,
    candidate: tuple[Version, bool],
) -> tuple[Version, bool]:
    if current is None:
        return candidate
    if candidate[0] > current[0]:
        return candidate
    if candidate[0] < current[0]:
        return current
    return (current[0], current[1] and candidate[1])


def _stricter_upper_bound(
    current: tuple[Version, bool] | None,
    candidate: tuple[Version, bool],
) -> tuple[Version, bool]:
    if current is None:
        return candidate
    if candidate[0] < current[0]:
        return candidate
    if candidate[0] > current[0]:
        return current
    return (current[0], current[1] and candidate[1])


def _normalized_pinnings_are_satisfiable(  # noqa: PLR0911, PLR0912
    pinnings: list[str],
) -> bool:
    exact: Version | None = None
    excluded: set[Version] = set()
    lower: tuple[Version, bool] | None = None
    upper: tuple[Version, bool] | None = None

    for pinning in pinnings:
        operator, parsed_version = _parse_supported_pinning(pinning)
        if operator == "=":
            if exact is not None and exact != parsed_version:
                return False
            exact = parsed_version
        elif operator == "!=":
            excluded.add(parsed_version)
        elif operator == ">":
            lower = _stricter_lower_bound(lower, (parsed_version, False))
        elif operator == ">=":
            lower = _stricter_lower_bound(lower, (parsed_version, True))
        elif operator == "<":
            upper = _stricter_upper_bound(upper, (parsed_version, False))
        elif operator == "<=":
            upper = _stricter_upper_bound(upper, (parsed_version, True))

    if exact is not None:
        if exact in excluded or Version(exact.public) in excluded:
            return False
        if lower is not None and (
            exact < lower[0] or (exact == lower[0] and not lower[1])
        ):
            return False
        return not (
            upper is not None
            and (exact > upper[0] or (exact == upper[0] and not upper[1]))
        )

    if lower is not None and upper is not None:
        if lower[0] > upper[0]:
            return False
        if lower[0] == upper[0]:
            if not (lower[1] and upper[1]):
                return False
            if lower[0] in excluded:
                return False

    return True


def _joined_pinnings_are_safely_satisfiable(pinnings: list[str]) -> bool:
    normalized: list[str] = []
    for pinning in pinnings:
        for stripped in filter(None, (token.strip() for token in pinning.split(","))):
            normalized_tokens = _normalize_pinning_token_for_satisfiability(stripped)
            if normalized_tokens is None:
                return False
            normalized.extend(normalized_tokens)
    return _normalized_pinnings_are_satisfiable(normalized)


def _merge_source_requirements(
    source: CondaPip,
    requirements: list[SourceRequirement],
) -> MergedSourceCandidate:
    pin = _merge_pin_strings(requirements, which=source)
    if source == "pip":
        extras = tuple(
            sorted({extra for req in requirements for extra in req.extras}),
        )
        name = _build_pip_name(requirements[0].base_name, extras)
        if marker := requirements[0].marker:
            pin = f"{pin or ''} ; {marker}".lstrip()
        spec = Spec(name=name, which="pip", pin=pin)
        normalized_name = requirements[0].normalized_name
    else:
        spec = Spec(name=requirements[0].spec.name, which="conda", pin=pin)
        normalized_name = requirements[0].normalized_name
    return MergedSourceCandidate(
        source=source,
        spec=spec,
        normalized_name=normalized_name,
        family_keys=tuple(dict.fromkeys(req.family_key for req in requirements)),
        requirements=tuple(requirements),
        declared_scopes=tuple(req.declared_platforms for req in requirements),
    )


def _entry_family_key(entry: DependencyEntry) -> FamilyKey:
    conda_name = entry.conda.name if entry.conda is not None else None
    pip_name = None
    if entry.pip is not None:
        pip_name = dependency_name_key(entry.pip.name, "pip")
    return (conda_name, pip_name)


def _source_requirement_from_spec(
    spec: Spec,
    *,
    family_key: FamilyKey,
    origin: DependencyOrigin,
    declared_platforms: tuple[Platform, ...] | None,
    alternative: Spec | None,
) -> SourceRequirement:
    normalized_name: str
    marker = ""
    if spec.which == "pip":
        if spec.pin:
            pin, marker = split_pip_marker(spec.pin)
            spec = spec._replace(pin=pin or None)
        base_name, extras = _parse_pip_name(spec.name)
        normalized_name = dependency_name_key(base_name, "pip")
    else:
        base_name = spec.name
        extras = ()
        normalized_name = spec.name
    return SourceRequirement(
        source=spec.which,
        spec=spec,
        family_key=family_key,
        base_name=base_name,
        normalized_name=normalized_name,
        extras=extras,
        declared_platforms=declared_platforms,
        origin=origin,
        alternative=alternative,
        marker=marker,
    )


def _collect_target_platforms(
    _entries: Sequence[DependencyEntry],
    platforms: Sequence[Platform] | None,
) -> list[TargetPlatform]:
    if platforms:
        return cast("list[TargetPlatform]", list(platforms))
    return cast("list[TargetPlatform]", sorted(PLATFORM_SELECTOR_MAP))


def _entry_targets(
    spec: Spec,
    *,
    target_platforms: Sequence[TargetPlatform],
) -> tuple[tuple[Platform, ...] | None, list[TargetPlatform]]:
    declared = spec.platforms()
    if declared is None:
        return None, list(target_platforms)
    targets: list[TargetPlatform] = [
        platform for platform in declared if platform in target_platforms
    ]
    return tuple(declared), targets


def _family_components(keys: list[FamilyKey]) -> dict[FamilyKey, FamilyKey]:
    """Join families transitively by same-source package names."""
    parent = {key: key for key in keys}
    by_name: dict[tuple[int, str], FamilyKey] = {}

    def _root(key: FamilyKey) -> FamilyKey:
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key in parent:
        for source, name in enumerate(key):
            if name is not None:
                neighbor = by_name.setdefault((source, name), key)
                parent[_root(key)] = _root(neighbor)
    return {key: _root(key) for key in parent}


def _split_ambiguous_family(
    requirements: list[SourceRequirement],
) -> Iterable[list[SourceRequirement]]:
    # Multiple active names for the same package manager aren't interchangeable.
    # Keep their original declarations for the existing final collision checks.
    names = {(req.source, req.normalized_name) for req in requirements}
    if len(names) == len({source for source, _name in names}):
        return [requirements]
    by_original_family: dict[FamilyKey, list[SourceRequirement]] = {}
    for req in requirements:
        by_original_family.setdefault(req.family_key, []).append(req)
    return by_original_family.values()


def _build_platform_candidates(
    entries: Sequence[DependencyEntry],
    platforms: Sequence[Platform] | None = None,
    *,
    pip_only: bool = False,
) -> Iterable[PlatformCandidates]:
    target_platforms = _collect_target_platforms(entries, platforms)
    keys = [_entry_family_key(entry) for entry in entries]
    components = _family_components(keys)
    grouped: dict[tuple[FamilyKey, TargetPlatform], list[SourceRequirement]] = {}
    for entry, family_key in zip(entries, keys):
        for spec, alternative in ((entry.conda, entry.pip), (entry.pip, entry.conda)):
            if spec is None or (pip_only and spec.which == "conda"):
                continue
            declared_platforms, targets = _entry_targets(
                spec,
                target_platforms=target_platforms,
            )
            requirement = _source_requirement_from_spec(
                spec,
                family_key=family_key,
                origin=entry.origin,
                declared_platforms=declared_platforms,
                alternative=alternative,
            )
            for platform in targets:
                key = (components[family_key], platform)
                grouped.setdefault(key, []).append(requirement)

    for (_family, platform), requirements in grouped.items():
        for group in _split_ambiguous_family(requirements):
            conda = [req for req in group if req.source == "conda"]
            pip_by_marker: dict[str, list[SourceRequirement]] = {}
            for req in group:
                if req.source == "pip":
                    pip_by_marker.setdefault(req.marker, []).append(req)
            yield PlatformCandidates(
                platform=platform,
                conda=_merge_source_requirements("conda", conda) if conda else None,
                pip=[
                    _merge_source_requirements("pip", reqs)
                    for reqs in pip_by_marker.values()
                ],
            )


def _choose_by_precedence(
    conda: MergedSourceCandidate,
    pip: MergedSourceCandidate,
) -> MergedSourceCandidate:
    if _candidate_has_pip_extras(pip):
        return pip
    conda_pinned = _spec_is_pinned(conda.spec)
    pip_pinned = _spec_is_pinned(pip.spec)
    if conda_pinned != pip_pinned:
        return conda if conda_pinned else pip
    if conda_pinned and pip_pinned:
        conda_scope = _candidate_scope_rank(conda)
        pip_scope = _candidate_scope_rank(pip)
        if conda_scope != pip_scope:
            return conda if conda_scope < pip_scope else pip
    return conda


def _with_competing_requirements(
    winner: MergedSourceCandidate,
    *losers: MergedSourceCandidate,
) -> MergedSourceCandidate:
    return replace(
        winner,
        competing_requirements=winner.competing_requirements
        + tuple(
            req
            for loser in losers
            for req in (*loser.requirements, *loser.competing_requirements)
        ),
    )


def _select_platform_candidates(
    candidates: PlatformCandidates,
) -> list[MergedSourceCandidate]:
    conda = candidates.conda
    if conda is None:
        return candidates.pip
    if not candidates.pip:
        return [conda]
    pip_winners = [
        pip for pip in candidates.pip if _choose_by_precedence(conda, pip) is pip
    ]
    if not pip_winners:
        return [_with_competing_requirements(conda, *candidates.pip)]
    if len(pip_winners) != len(candidates.pip):
        msg = (
            f"Cannot select one installer for '{conda.normalized_name}' on "
            f"'{candidates.platform}': the marker-scoped alternatives select "
            "both Conda and Pip. Make the sources or marker scopes consistent."
        )
        raise ValueError(msg)
    return [_with_competing_requirements(winner, conda) for winner in pip_winners]


def _merge_candidate_group(
    candidates: Iterable[MergedSourceCandidate],
) -> MergedSourceCandidate:
    ordered = sorted(candidates, key=_candidate_display_key)
    source = ordered[0].source
    requirements = [
        requirement for candidate in ordered for requirement in candidate.requirements
    ]
    return replace(
        _merge_source_requirements(source, requirements),
        competing_requirements=tuple(
            req for candidate in ordered for req in candidate.competing_requirements
        ),
    )


def _can_reconcile_cross_source_collision(
    candidates: Iterable[MergedSourceCandidate],
) -> bool:
    conda_names = {
        conda_name
        for candidate in candidates
        for conda_name, _pip_name in candidate.family_keys
        if conda_name is not None
    }
    pip_names = {
        pip_name
        for candidate in candidates
        for _conda_name, pip_name in candidate.family_keys
        if pip_name is not None
    }
    return len(conda_names) <= 1 and len(pip_names) <= 1


def _raise_final_collision(
    *,
    platform: TargetPlatform,
    identity: str,
    candidates: Iterable[MergedSourceCandidate],
) -> None:
    platform_text = platform or "universal"
    rendered = "\n".join(
        f"  - {_candidate_to_text(candidate)}"
        for candidate in sorted(candidates, key=_candidate_display_key)
    )
    msg = (
        "Final Dependency Collision:\n"
        f"Multiple selected dependency families map to final install identity "
        f"'{identity}' on platform '{platform_text}':\n"
        f"{rendered}\n"
        "Resolve the ambiguity by removing one alternative or making the target "
        "package names distinct."
    )
    raise ValueError(msg)


def _resolve_final_collisions(
    selected: dict[TargetPlatform, list[MergedSourceCandidate]],
) -> dict[TargetPlatform, list[MergedSourceCandidate]]:
    resolved: dict[TargetPlatform, list[MergedSourceCandidate]] = {}
    for platform, candidates in selected.items():
        by_identity: dict[str, list[MergedSourceCandidate]] = {}
        for candidate in candidates:
            by_identity.setdefault(candidate.normalized_name, []).append(candidate)
        resolved_candidates: list[MergedSourceCandidate] = []
        for identity, group in sorted(by_identity.items()):
            if len(group) == 1:
                resolved_candidates.append(group[0])
                continue
            by_source: dict[tuple[CondaPip, str], list[MergedSourceCandidate]] = {}
            for candidate in group:
                by_source.setdefault(
                    (candidate.source, candidate.requirements[0].marker),
                    [],
                ).append(candidate)
            merged_group = [
                _merge_candidate_group(source_candidates)
                for source_candidates in by_source.values()
            ]
            conda = next(
                (
                    candidate
                    for candidate in merged_group
                    if candidate.source == "conda"
                ),
                None,
            )
            pip = [candidate for candidate in merged_group if candidate.source == "pip"]
            if (
                conda is not None
                and pip
                and not _can_reconcile_cross_source_collision(merged_group)
            ):
                _raise_final_collision(
                    platform=platform,
                    identity=identity,
                    candidates=merged_group,
                )
            resolved_candidates.extend(
                _select_platform_candidates(PlatformCandidates(platform, conda, pip)),
            )
        resolved[platform] = resolved_candidates
    return resolved


def select_conda_like_requirements(
    entries: Sequence[DependencyEntry],
    platforms: Sequence[Platform] | None = None,
) -> dict[TargetPlatform, list[MergedSourceCandidate]]:
    selected: dict[TargetPlatform, list[MergedSourceCandidate]] = {}
    for candidates in _build_platform_candidates(entries, platforms):
        selected.setdefault(candidates.platform, []).extend(
            _select_platform_candidates(candidates),
        )
    return _resolve_final_collisions(selected)


def select_pip_requirements(
    entries: Sequence[DependencyEntry],
    platforms: Sequence[Platform] | None = None,
) -> dict[TargetPlatform, list[MergedSourceCandidate]]:
    selected: dict[TargetPlatform, list[MergedSourceCandidate]] = {}
    for candidates in _build_platform_candidates(entries, platforms, pip_only=True):
        selected.setdefault(candidates.platform, []).extend(candidates.pip)
    return _resolve_final_collisions(selected)


def collapse_selected_universals(
    selected: dict[TargetPlatform, list[MergedSourceCandidate]],
    platforms: Sequence[Platform] | None = None,
) -> dict[TargetPlatform, list[MergedSourceCandidate]]:
    """Compress identical universal-origin candidates back to the universal bucket."""
    result: dict[TargetPlatform, list[MergedSourceCandidate]] = {}

    active_platforms = (
        list(platforms)
        if platforms
        else sorted(platform for platform in selected if platform is not None)
    )
    if not active_platforms:
        return result

    grouped: dict[
        tuple[CondaPip, Spec],
        dict[Platform, MergedSourceCandidate],
    ] = {}
    for platform in active_platforms:
        for candidate in selected.get(platform, []):
            grouped.setdefault(
                (candidate.source, candidate.spec),
                {},
            )[platform] = candidate

    for candidates_by_platform in grouped.values():
        if len(candidates_by_platform) == len(active_platforms) and all(
            _candidate_has_universal_origin(candidate)
            for candidate in candidates_by_platform.values()
        ):
            result.setdefault(None, []).append(
                next(iter(candidates_by_platform.values())),
            )
            continue
        for platform, candidate in candidates_by_platform.items():
            result.setdefault(platform, []).append(candidate)

    return result
