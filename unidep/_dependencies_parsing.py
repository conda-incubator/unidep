"""unidep - Unified Conda and Pip requirements management.

This module provides parsing of `requirements.yaml` and `pyproject.toml` files.
"""

from __future__ import annotations

import functools
import hashlib
import os
import sys
from collections import defaultdict
from collections.abc import Mapping
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast, get_args

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import Version
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from unidep._conflicts import extract_version_operator
from unidep._version import __version__
from unidep.platform_definitions import Platform, Spec, platforms_from_selector
from unidep.utils import (
    LocalDependency,
    LocalDependencyUse,
    PathWithExtras,
    defaultdict_to_dict,
    is_pip_installable,
    parse_folder_or_filename,
    parse_package_str,
    selector_from_comment,
    split_path_and_extras,
    split_pip_marker,
    unidep_configured_in_toml,
    warn,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from typing import Literal, Optional

    _TraversalKey = tuple[Path, Optional[str], int]


if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib


def find_requirements_files(
    base_dir: str | Path = ".",
    depth: int = 1,
    *,
    verbose: bool = False,
) -> list[Path]:
    """Scan a directory for `requirements.yaml` and `pyproject.toml` files."""
    base_path = Path(base_dir)
    found_files = []

    # Define a helper function to recursively scan directories
    def _scan_dir(path: Path, current_depth: int) -> None:
        if verbose:
            print(f"🔍 Scanning in `{path}` at depth {current_depth}")
        if current_depth > depth:
            return
        for child in sorted(path.iterdir()):
            if child.is_dir():
                _scan_dir(child, current_depth + 1)
            elif child.name == "requirements.yaml":
                found_files.append(child)
                if verbose:
                    print(f'🔍 Found `"requirements.yaml"` at `{child}`')
            elif child.name == "pyproject.toml" and unidep_configured_in_toml(child):
                if verbose:
                    print(f'🔍 Found `"pyproject.toml"` with dependencies at `{child}`')
                found_files.append(child)

    _scan_dir(base_path, 0)
    return sorted(found_files)


def _extract_first_comment(
    commented_map: Sequence[Any] | dict[str, Any],
    index_or_key: int | str,
) -> str | None:
    """Extract the first comment from a round-trip YAML container."""
    if not isinstance(commented_map, (CommentedMap, CommentedSeq)):
        return None
    comments = commented_map.ca.items.get(index_or_key, None)
    if comments is None:
        return None
    comment_strings = next(
        c.value.split("\n")[0].rstrip().lstrip() for c in comments if c is not None
    )
    if not comment_strings:
        # empty string
        return None
    return "".join(comment_strings)


def _identifier(identifier: int, selector: str | None) -> str:
    """Return a unique identifier based on the comment."""
    platforms = None if selector is None else tuple(platforms_from_selector(selector))
    data_str = f"{identifier}-{platforms}"
    # Hash using SHA256 and take the first 8 characters for a shorter hash
    return hashlib.sha256(data_str.encode()).hexdigest()[:8]


def _parse_dependency(
    dependency: str,
    dependencies: Sequence[Any] | dict[str, Any],
    index_or_key: int | str,
    which: Literal["conda", "pip", "both"],
    identifier: int,
    ignore_pins: list[str],
    overwrite_pins: dict[str, str | None],
    skip_dependencies: list[str],
) -> list[Spec]:
    name, pin, selector = parse_package_str(dependency)
    marker = ""
    if which == "pip" and pin:
        pin_str, marker = split_pip_marker(pin)
        pin = pin_str or None
    if name in ignore_pins:
        pin = None
    if name in skip_dependencies:
        return []
    if name in overwrite_pins:
        pin = overwrite_pins[name]
    if marker:
        pin = f"{pin or ''} ; {marker}".lstrip()
    comment = _extract_first_comment(dependencies, index_or_key)
    if comment and selector is None:
        selector = selector_from_comment(comment)
    identifier_hash = _identifier(identifier, selector)
    if which == "both":
        return [
            Spec(name, "conda", pin, identifier_hash, selector),
            Spec(name, "pip", pin, identifier_hash, selector),
        ]
    return [Spec(name, which, pin, identifier_hash, selector)]


class DependencyOrigin(NamedTuple):
    """Origin information for a parsed dependency entry."""

    source_file: Path
    dependency_index: int
    optional_group: str | None = None
    local_dependency_chain: tuple[Path, ...] = ()


class DependencyEntry(NamedTuple):
    """One original dependency declaration with optional conda/pip alternatives."""

    identifier: str
    selector: str | None
    conda: Spec | None
    pip: Spec | None
    origin: DependencyOrigin


class ParsedRequirements(NamedTuple):
    """Requirements with comments."""

    channels: list[str]
    platforms: list[Platform]
    requirements: dict[str, list[Spec]]
    optional_dependencies: dict[str, dict[str, list[Spec]]]
    dependency_entries: list[DependencyEntry]
    optional_dependency_entries: dict[str, list[DependencyEntry]]
    pip_indices: tuple[str, ...] = ()


class Requirements(NamedTuple):
    """Requirements as CommentedSeq."""

    # mypy doesn't support CommentedSeq[str], so we use list[str] instead.
    channels: list[str]  # actually a CommentedSeq[str]
    conda: list[str]  # actually a CommentedSeq[str]
    pip: list[str]  # actually a CommentedSeq[str]


class _LocalDependencyScope(NamedTuple):
    dependencies: list[LocalDependency]
    overrides: dict[Path, LocalDependency]
    scope_id: int = 0
    active_groups: frozenset[tuple[Path, str]] = frozenset()


class _LoadedRequirementData(NamedTuple):
    data: dict[str, Any]
    path: Path
    local_dependency_chain: tuple[Path, ...]
    include_base: bool
    is_nested: bool
    optional_groups: dict[str, list[Any]]
    pypi_dependencies: dict[str | None, list[dict[str, str]]]


def _parse_overwrite_pins(overwrite_pins: list[str]) -> dict[str, str | None]:
    """Parse overwrite pins."""
    result = {}
    for overwrite_pin in overwrite_pins:
        pkg = parse_package_str(overwrite_pin)
        result[pkg.name] = pkg.pin
    return result


def _check_requires_unidep(data: dict[str, Any], path: Path) -> None:
    requirement = data.get("requires_unidep")
    if requirement is None:
        return
    if not isinstance(requirement, str):
        msg = f"`requires_unidep` in `{path}` must be a string."
        raise TypeError(msg)
    if not extract_version_operator(requirement):
        msg = f"`requires_unidep` in `{path}` must start with a version operator."
        raise ValueError(msg)
    try:
        specifier = SpecifierSet(requirement, prereleases=True)
    except InvalidSpecifier as err:
        msg = f"Invalid `requires_unidep` in `{path}`: {requirement!r}."
        raise ValueError(msg) from err
    if Version(__version__) in specifier:
        return
    msg = (
        f"`{path}` requires unidep {requirement}, but this is unidep {__version__}. "
        "Upgrade unidep to use this file."
    )
    raise RuntimeError(msg)


def _collect_pip_indices(data: dict[str, Any]) -> list[str]:
    """Collect pip index URLs from the unidep config."""
    indices: list[str] = []
    if "pip_indices" not in data:
        return indices
    value = data["pip_indices"]
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        msg = "`pip_indices` must be a string or a list of strings."
        raise TypeError(msg)
    for index in values:
        if not isinstance(index, str):
            msg = "`pip_indices` entries must be strings."
            raise TypeError(msg)
        if index and index not in indices:
            indices.append(index)
    return indices


_CONFIG_KEYS = {
    "channels",
    "dependencies",
    "includes",
    "local_dependencies",
    "name",
    "optional_dependencies",
    "pip_indices",
    "platforms",
    "project_dependency_handling",
    "requires_unidep",
}


def _require_config_type(value: object, expected: type, field: str, path: Path) -> None:
    if not isinstance(value, expected):
        msg = f"{field} in `{path}` must be a {expected.__name__.lower()}."
        raise ValueError(msg)  # noqa: TRY004 - Invalid configuration content.


def _validate_config(data: dict[str, Any], path: Path) -> None:
    _require_config_type(data, Mapping, "UniDep configuration", path)
    if unknown := data.keys() - _CONFIG_KEYS:
        section = "[tool.unidep] in " if path.suffix == ".toml" else ""
        msg = f"Unknown UniDep keys in {section}`{path}`: {sorted(unknown, key=str)}."
        if "optional-dependencies" in unknown:
            msg += " Use `optional_dependencies` (with an underscore) for UniDep."
        raise ValueError(msg)
    for key in (
        "channels",
        "dependencies",
        "includes",
        "local_dependencies",
        "platforms",
    ):
        _require_config_type(data.get(key, []), list, f"`{key}`", path)
    if invalid := [p for p in data.get("platforms", []) if p not in get_args(Platform)]:
        msg = (
            f"Invalid platform in `{path}`: {invalid}. Use one of {get_args(Platform)}."
        )
        raise ValueError(msg)
    for dep in data.get("dependencies", []):
        if isinstance(dep, dict):
            _check_dependency_keys(dep, path)
    optional = data.get("optional_dependencies")
    if optional is not None:
        _require_config_type(optional, Mapping, "`optional_dependencies`", path)
        for group, deps in optional.items():
            _require_config_type(
                deps,
                list,
                f"Optional dependency group `{group}`",
                path,
            )
            for dep in deps:
                if isinstance(dep, dict):
                    _check_dependency_keys(dep, path, optional=True)
    _check_requires_unidep(data, path)


@functools.lru_cache
def _load(p: Path, yaml: YAML) -> dict[str, Any]:
    project_dependencies: list[str] = []
    if p.suffix == ".toml":
        with p.open("rb") as f:
            pyproject = tomllib.load(f)
        project = pyproject.get("project", {})
        _require_config_type(project, Mapping, "`[project]`", p)
        project_dependencies = project.get("dependencies", [])
        _require_config_type(project_dependencies, list, "`[project].dependencies`", p)
        tool = pyproject.get("tool", {})
        _require_config_type(tool, Mapping, "`[tool]`", p)
        data = tool["unidep"]
    else:
        with p.open() as f:
            data = yaml.load(f)
    _validate_config(data, p)
    if data.get("optional_dependencies") is None:
        data.pop("optional_dependencies", None)
    if project_dependencies:
        _add_project_dependencies(
            project_dependencies,
            data.setdefault("dependencies", []),
            data.get("project_dependency_handling", "ignore"),
        )
    return data


def _add_project_dependencies(
    project_dependencies: list[str],
    unidep_dependencies: list[dict[str, str] | str],
    project_dependency_handling: Literal["same-name", "pip-only", "ignore"],
) -> None:
    """Add project dependencies to unidep dependencies based on the chosen handling."""
    if project_dependency_handling == "ignore":
        return
    if project_dependency_handling not in {"same-name", "pip-only"}:
        msg = (
            f"Invalid `project_dependency_handling` value: {project_dependency_handling}."  # noqa: E501
            " Must be one of 'same-name', 'pip-only', 'ignore'."
        )
        raise ValueError(msg)
    for dep in project_dependencies:
        requirement = Requirement(dep)
        if project_dependency_handling == "pip-only" or requirement.marker:
            unidep_dependencies.append({"pip": str(requirement)})
        else:
            unidep_dependencies.append(dep)


def _parse_local_dependency_item(item: str | dict[str, str]) -> LocalDependency:
    """Parse a single local dependency item into a LocalDependency object."""
    if isinstance(item, str):
        return LocalDependency(local=item, pypi=None)
    if isinstance(item, dict):
        if "local" not in item:
            msg = "Dictionary-style local dependency must have a 'local' key"
            raise ValueError(msg)
        use = _normalize_local_dependency_use(item.get("use"))
        pypi_value = item.get("pypi")
        if use == "pypi" and not pypi_value:
            msg = "Local dependency with `use: pypi` must specify a `pypi` alternative."
            raise ValueError(msg)
        return LocalDependency(local=item["local"], pypi=pypi_value, use=use)
    msg = f"Invalid local dependency format: {item}"
    raise TypeError(msg)


def _normalize_local_dependency_use(use_value: str | None) -> LocalDependencyUse:
    if use_value is None:
        return "local"
    normalized = use_value.strip().lower()
    valid = {"local", "pypi", "skip"}
    if normalized not in valid:
        options = ", ".join(sorted(valid))
        msg = f"Invalid `use` value `{use_value}`. Supported values: {options}."
        raise ValueError(msg)
    return cast("LocalDependencyUse", normalized)


def get_local_dependencies(data: dict[str, Any]) -> list[LocalDependency]:
    """Get `local_dependencies` from a `requirements.yaml` or `pyproject.toml` file."""
    raw_deps = []
    if "local_dependencies" in data:
        raw_deps = data["local_dependencies"]
    elif "includes" in data:
        warn(
            "⚠️ You are using `includes` in `requirements.yaml` or `pyproject.toml`"
            " `[unidep.tool]` which is deprecated since 0.42.0 and has been renamed to"
            " `local_dependencies`.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        raw_deps = data["includes"]

    return [_parse_local_dependency_item(item) for item in raw_deps]


def _to_path_with_extras(
    paths: Sequence[Path],
    extras: list[list[str]] | Literal["*"] | None,
) -> list[PathWithExtras]:
    if isinstance(extras, (list, tuple)) and len(extras) != len(paths):
        msg = (
            f"Length of `extras` ({len(extras)}) does not match length"
            f" of `paths` ({len(paths)})."
        )
        raise ValueError(msg)
    paths_with_extras = [parse_folder_or_filename(p) for p in paths]
    if extras is None:
        return paths_with_extras
    assert extras is not None
    if any(p.extras for p in paths_with_extras):
        msg = (
            "Cannot specify `extras` list when paths are"
            " specified like `path/to/project[extra1,extra2]`, `extras` must be `None`"
            " or specify pure paths without extras like `path/to/project` and specify"
            " extras in `extras`."
        )
        raise ValueError(msg)
    if extras == "*":
        extras = [["*"]] * len(paths)  # type: ignore[list-item]

    return [PathWithExtras(p.path, e) for p, e in zip(paths_with_extras, extras)]


def _selected_optional_groups(
    data: dict[str, Any],
    extras: list[str],
) -> dict[str, list[Any]]:
    return {
        group: deps
        for group, deps in data.get("optional_dependencies", {}).items()
        if group in extras or "*" in extras
    }


def _optional_local_dependency(item: Any) -> LocalDependency | None:
    if (isinstance(item, str) and _str_is_path_like(item)) or (
        isinstance(item, dict) and "local" in item
    ):
        return _parse_local_dependency_item(item)
    return None


def _optional_local_dependencies(deps: list[Any]) -> list[LocalDependency]:
    return [local for dep in deps if (local := _optional_local_dependency(dep))]


def _update_data_structures(
    *,
    path_with_extras: PathWithExtras,
    loaded_data: list[_LoadedRequirementData],
    seen: dict[Path, set[str]],
    traversed: set[_TraversalKey],
    yaml: YAML,
    is_nested: bool,
    local_scope: _LocalDependencyScope,
    scope_ids: Iterator[int],
    local_dependency_chain: tuple[Path, ...] = (),
    include_local_dependencies: bool = True,
    root_local_scopes: dict[str | None, _LocalDependencyScope] | None = None,
    verbose: bool = False,
) -> None:
    path = path_with_extras.path
    if verbose:
        print(f"📄 Parsing `{path_with_extras.path_with_extras}`")
    data = _load(path, yaml)
    optional_groups = _selected_optional_groups(data, path_with_extras.extras)
    resolved = path.resolve()
    include_base = resolved not in seen
    seen_groups = seen.setdefault(resolved, set())
    emitted_optional_groups = optional_groups
    if is_nested:
        emitted_optional_groups = {
            group: deps
            for group, deps in optional_groups.items()
            if group not in seen_groups
        }
        seen_groups.update(optional_groups)
    pypi_dependencies: dict[str | None, list[dict[str, str]]] = {}
    loaded_data.append(
        _LoadedRequirementData(
            data,
            path,
            local_dependency_chain,
            include_base,
            is_nested,
            emitted_optional_groups,
            pypi_dependencies,
        ),
    )

    # An already-emitted file can have different local edges in a new scope.
    # Root extras also emit into a different destination than nested extras.
    scope_id = local_scope.scope_id
    if is_nested:
        optional_groups = {
            group: deps
            for group, deps in optional_groups.items()
            if (resolved, group, scope_id) not in traversed
        }
    for group, scope in _scoped_local_dependencies(
        data,
        optional_groups,
        path=path,
        local_scope=local_scope,
        scope_ids=scope_ids,
        include_base=(resolved, None, scope_id) not in traversed,
    ):
        if group is None or is_nested:
            traversed.add((resolved, group, scope_id))
        if root_local_scopes is not None:
            root_local_scopes[group] = scope._replace(overrides=scope.overrides.copy())
        for effective_local_dep in scope.dependencies:
            if effective_local_dep.use == "pypi":
                assert effective_local_dep.pypi is not None
                pypi_dependencies.setdefault(group, []).append(
                    {"pip": effective_local_dep.pypi},
                )
            elif (
                effective_local_dep.use == "local"
                and include_local_dependencies
                and (group is None or root_local_scopes is None)
            ):
                _add_local_dependencies(
                    local_dependency=effective_local_dep.local,
                    path=path,
                    loaded_data=loaded_data,
                    seen=seen,
                    traversed=traversed,
                    yaml=yaml,
                    local_scope=scope,
                    scope_ids=scope_ids,
                    local_dependency_chain=(*local_dependency_chain, resolved),
                    verbose=verbose,
                )


def _resolve_local_dependency_path(base_dir: Path, local: str) -> Path:
    local_path, _ = split_path_and_extras(local)
    return (base_dir / local_path).resolve()


def _try_parse_local_dependency_requirement_file(
    *,
    base_dir: Path,
    local_dependency: str,
) -> PathWithExtras | None:
    """Return managed requirements file for a local dependency, if present."""
    try:
        requirements_dep_file = parse_folder_or_filename(base_dir / local_dependency)
    except FileNotFoundError:
        return None
    if requirements_dep_file.path.suffix in (".whl", ".zip"):
        return None
    return requirements_dep_file


def _apply_local_dependency_override(
    *,
    local_dependency: LocalDependency,
    base_dir: Path,
    overrides: dict[Path, LocalDependency],
) -> LocalDependency:
    try:
        resolved_path = _resolve_local_dependency_path(base_dir, local_dependency.local)
    except (OSError, RuntimeError, ValueError):  # pragma: no cover
        resolved_path = None
    if local_dependency.use != "local" and resolved_path is not None:
        overrides[resolved_path] = local_dependency
        return local_dependency
    if (
        local_dependency.use == "local"
        and resolved_path is not None
        and resolved_path in overrides
    ):
        override = overrides[resolved_path]
        return LocalDependency(
            local=local_dependency.local,
            pypi=local_dependency.pypi or override.pypi,
            use=override.use,
        )
    return local_dependency


def _effective_local_dependencies(
    local_dependencies: Sequence[LocalDependency],
    *,
    base_dir: Path,
    overrides: dict[Path, LocalDependency],
) -> list[LocalDependency]:
    """Return local dependencies after applying global ``use`` overrides."""
    for local_dep_obj in local_dependencies:
        if local_dep_obj.use != "local":
            _apply_local_dependency_override(
                local_dependency=local_dep_obj,
                base_dir=base_dir,
                overrides=overrides,
            )
    return [
        _apply_local_dependency_override(
            local_dependency=local_dep_obj,
            base_dir=base_dir,
            overrides=overrides,
        )
        for local_dep_obj in local_dependencies
    ]


def _scoped_local_dependencies(
    data: dict[str, Any],
    optional_groups: dict[str, list[Any]],
    *,
    path: Path,
    local_scope: _LocalDependencyScope,
    scope_ids: Iterator[int],
    include_base: bool = True,
) -> Iterator[tuple[str | None, _LocalDependencyScope]]:
    """Resolve base deps in the current scope and isolate every extra."""
    overrides = local_scope.overrides
    if include_base:
        yield (
            None,
            local_scope._replace(
                dependencies=_effective_local_dependencies(
                    get_local_dependencies(data),
                    base_dir=path.parent,
                    overrides=overrides,
                ),
            ),
        )
    for group, deps in optional_groups.items():
        key = (path.resolve(), group)
        # A cycle must not keep re-entering the same extra with a fresh ID.
        if key in local_scope.active_groups:
            continue
        group_overrides = overrides.copy()
        yield (
            group,
            _LocalDependencyScope(
                _effective_local_dependencies(
                    _optional_local_dependencies(deps),
                    base_dir=path.parent,
                    overrides=group_overrides,
                ),
                group_overrides,
                next(scope_ids),
                local_scope.active_groups | {key},
            ),
        )


def _add_local_dependencies(
    *,
    local_dependency: str,
    path: Path,
    loaded_data: list[_LoadedRequirementData],
    seen: dict[Path, set[str]],
    traversed: set[_TraversalKey],
    yaml: YAML,
    local_scope: _LocalDependencyScope,
    scope_ids: Iterator[int],
    local_dependency_chain: tuple[Path, ...] = (),
    verbose: bool = False,
) -> None:
    requirements_dep_file = _try_parse_local_dependency_requirement_file(
        base_dir=path.parent,
        local_dependency=local_dependency,
    )
    if requirements_dep_file is None:
        local_path, _ = split_path_and_extras(local_dependency)
        abs_local = (path.parent / local_path).resolve()
        if verbose and abs_local.suffix in (".whl", ".zip") and abs_local.exists():
            print(
                f"⚠️  Local dependency `{local_dependency}` is a wheel or zip file. "
                "Skipping parsing, but it will be installed by pip if "
                "`--skip-local` is not set. Note that unidep will not "
                "detect its dependencies.",
            )
        return
    if verbose:
        print(f"📄 Parsing `{local_dependency}` from `local_dependencies`")
    _update_data_structures(
        path_with_extras=requirements_dep_file,
        loaded_data=loaded_data,  # modified in place
        seen=seen,  # modified in place
        traversed=traversed,
        yaml=yaml,
        verbose=verbose,
        is_nested=True,
        local_scope=local_scope,
        scope_ids=scope_ids,
        local_dependency_chain=local_dependency_chain,
    )


def parse_requirements(
    *paths: Path,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
    skip_dependencies: list[str] | None = None,
    verbose: bool = False,
    extras: list[list[str]] | Literal["*"] | None = None,
    include_local_dependencies: bool = True,
) -> ParsedRequirements:
    """Parse a list of `requirements.yaml` or `pyproject.toml` files.

    Parameters
    ----------
    paths
        Paths to `requirements.yaml` or `pyproject.toml` files.
    ignore_pins
        List of package names to ignore pins for.
    overwrite_pins
        List of package names with pins to overwrite.
    skip_dependencies
        List of package names to skip.
    verbose
        Whether to print verbose output.
    extras
        List of lists of extras to include. The outer list corresponds to the
        `requirements.yaml` or `pyproject.toml` files, the inner list to the
        extras to include for that file. If "*", all extras are included,
        if None, no extras are included.
    include_local_dependencies
        Whether local dependencies should be recursively parsed and merged into
        the result. When False, local dependencies with `use: pypi` are still
        translated to pip dependencies, but `use: local` entries are not
        traversed.

    """
    return _parse_requirements_internal(
        *paths,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
        extras=extras,
        include_local_dependencies=include_local_dependencies,
    )


def _parse_requirements_internal(
    *paths: Path,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
    skip_dependencies: list[str] | None = None,
    verbose: bool = False,
    extras: list[list[str]] | Literal["*"] | None = None,
    include_local_dependencies: bool = True,
    root_local_scopes: dict[str | None, _LocalDependencyScope] | None = None,
    inherited_local_overrides: dict[Path, LocalDependency] | None = None,
    identifiers: Iterator[int] | None = None,
) -> ParsedRequirements:
    paths_with_extras = _to_path_with_extras(paths, extras)
    ignore_pins = ignore_pins or []
    skip_dependencies = skip_dependencies or []
    overwrite_pins_map = _parse_overwrite_pins(overwrite_pins or [])

    loaded_data: list[_LoadedRequirementData] = []
    seen: dict[Path, set[str]] = {}
    traversed: set[_TraversalKey] = set()
    local_scope = _LocalDependencyScope([], dict(inherited_local_overrides or {}))
    scope_ids = count(1)
    yaml = YAML(typ="rt")  # Might be unused if all are TOML files
    for path_with_extras in paths_with_extras:
        _update_data_structures(
            path_with_extras=path_with_extras,
            loaded_data=loaded_data,  # modified in place
            seen=seen,  # modified in place
            traversed=traversed,
            yaml=yaml,
            verbose=verbose,
            is_nested=False,
            local_scope=local_scope,
            scope_ids=scope_ids,
            include_local_dependencies=include_local_dependencies,
            root_local_scopes=root_local_scopes,
        )

    # Parse the requirements from loaded data
    requirements: dict[str, list[Spec]] = defaultdict(list)
    optional_dependencies: dict[str, dict[str, list[Spec]]] = defaultdict(
        lambda: defaultdict(list),
    )
    dependency_entries: list[DependencyEntry] = []
    optional_dependency_entries: dict[str, list[DependencyEntry]] = defaultdict(list)
    channels: set[str] = set()
    pip_indices: list[str] = []  # Preserve order, first is primary
    platforms: set[Platform] = set()

    if identifiers is None:
        identifiers = count()
    emitted_fallbacks: set[tuple[Path, str | None, str]] = set()
    for loaded in loaded_data:
        data = loaded.data
        if loaded.include_base:
            channels.update(data.get("channels", []))
            for index in _collect_pip_indices(data):
                if index not in pip_indices:
                    pip_indices.append(index)
            platforms.update(data.get("platforms", []))
        for group, deps in _requirement_sequences(loaded, emitted_fallbacks):
            target_specs = requirements
            target_entries = dependency_entries
            if group is not None and not loaded.is_nested:
                if not any(_optional_local_dependency(dep) is None for dep in deps):
                    if verbose and group not in loaded.pypi_dependencies:
                        print(
                            f"📄 Removing empty `{group}` section from "
                            "`optional_dependencies`",
                        )
                    continue
                target_specs = optional_dependencies[group]
                target_entries = optional_dependency_entries[group]
            _add_dependencies(
                deps,
                target_specs,
                target_entries,
                identifiers,
                ignore_pins,
                overwrite_pins_map,
                skip_dependencies,
                optional_group=group,
                source_file=loaded.path,
                local_dependency_chain=loaded.local_dependency_chain,
            )

    return ParsedRequirements(
        sorted(channels),
        sorted(platforms),
        dict(requirements),
        defaultdict_to_dict(optional_dependencies),
        dependency_entries,
        defaultdict_to_dict(optional_dependency_entries),
        tuple(pip_indices),
    )


def _requirement_sequences(
    loaded: _LoadedRequirementData,
    emitted_fallbacks: set[tuple[Path, str | None, str]],
) -> Iterator[tuple[str | None, Sequence[str | dict[str, str]]]]:
    """Yield original dependency lists and previously unseen PyPI fallbacks."""
    if loaded.include_base:
        yield None, loaded.data.get("dependencies", [])
    for group, deps in loaded.pypi_dependencies.items():
        destination = None if loaded.is_nested else group
        new_fallbacks = []
        for fallback in deps:
            key = (loaded.path.resolve(), destination, fallback["pip"])
            if key not in emitted_fallbacks:
                emitted_fallbacks.add(key)
                new_fallbacks.append(fallback)
        yield group, new_fallbacks
    yield from loaded.optional_groups.items()


def _str_is_path_like(s: str) -> bool:
    """Check if a string is path-like."""
    return os.path.sep in s or "/" in s or s.startswith(".")


def _check_allowed_local_dependency(name: str) -> None:
    if _str_is_path_like(name):
        msg = (
            f"Local dependencies (`{name}`) are not allowed in `dependencies`."
            " Use the `local_dependencies` section instead."
        )
        raise ValueError(msg)


def _check_dependency_keys(
    dep: dict[str, str],
    source_file: Path,
    *,
    optional: bool = False,
) -> None:
    allowed = (
        {"local", "pypi", "use"} if optional and "local" in dep else {"conda", "pip"}
    )
    if unknown := dep.keys() - allowed:
        msg = (
            f"Unknown dependency keys in `{source_file}`: {sorted(unknown, key=str)}."
            f" Use only {', '.join(sorted(allowed))}."
        )
        raise ValueError(msg)


def _add_dependencies(
    dependencies: Sequence[str | dict[str, str]],
    requirements: dict[str, list[Spec]],  # modified in place
    dependency_entries: list[DependencyEntry],  # modified in place
    identifiers: Iterator[int],
    ignore_pins: list[str],
    overwrite_pins_map: dict[str, str | None],
    skip_dependencies: list[str],
    *,
    optional_group: str | None = None,
    source_file: Path,
    local_dependency_chain: tuple[Path, ...] = (),
) -> None:
    for i, dep in enumerate(dependencies):
        if optional_group is not None and _optional_local_dependency(dep):
            continue
        identifier = next(identifiers)
        origin = DependencyOrigin(
            source_file=source_file,
            dependency_index=i + 1,
            optional_group=optional_group,
            local_dependency_chain=local_dependency_chain,
        )
        if isinstance(dep, str):
            specs = _parse_dependency(
                dep,
                dependencies,
                i,
                "both",
                identifier,
                ignore_pins,
                overwrite_pins_map,
                skip_dependencies,
            )
            if not specs:
                continue
            for spec in specs:
                _check_allowed_local_dependency(spec.name)
                requirements.setdefault(spec.name, []).append(spec)
            dependency_entries.append(
                DependencyEntry(
                    identifier=specs[0].identifier
                    or _identifier(identifier, specs[0].selector),
                    selector=specs[0].selector,
                    conda=next((spec for spec in specs if spec.which == "conda"), None),
                    pip=next((spec for spec in specs if spec.which == "pip"), None),
                    origin=origin,
                ),
            )
            continue
        assert isinstance(dep, dict)
        conda_spec: Spec | None = None
        pip_spec: Spec | None = None
        for which in ["conda", "pip"]:
            if which in dep:
                specs = _parse_dependency(
                    dep[which],
                    dep,
                    which,
                    which,  # type: ignore[arg-type]
                    identifier,
                    ignore_pins,
                    overwrite_pins_map,
                    skip_dependencies,
                )
                if not specs:
                    continue
                for spec in specs:
                    _check_allowed_local_dependency(spec.name)
                    requirements.setdefault(spec.name, []).append(spec)
                    if spec.which == "conda":
                        conda_spec = spec
                    else:
                        pip_spec = spec
        if conda_spec is not None or pip_spec is not None:
            identifier_hash = (
                conda_spec.identifier if conda_spec is not None else pip_spec.identifier  # type: ignore[union-attr]
            )
            selector = (
                conda_spec.selector
                if conda_spec is not None and conda_spec.selector is not None
                else pip_spec.selector
                if pip_spec is not None
                else None
            )
            dependency_entries.append(
                DependencyEntry(
                    identifier=identifier_hash or _identifier(identifier, selector),
                    selector=selector,
                    conda=conda_spec,
                    pip=pip_spec,
                    origin=origin,
                ),
            )


# Alias for backwards compatibility
parse_yaml_requirements = parse_requirements


def _extract_local_dependencies(  # noqa: PLR0912
    path_with_extras: PathWithExtras,
    base_path: Path,
    processed: set[tuple[PathWithExtras, int]],
    dependencies: dict[str, set[str]],
    *,
    check_pip_installable: bool = True,
    verbose: bool = False,
    raise_if_missing: bool = True,
    warn_non_managed: bool = True,
    local_scope: _LocalDependencyScope,
    scope_ids: Iterator[int],
) -> None:
    key = (path_with_extras.resolved(), local_scope.scope_id)
    if key in processed:
        return
    processed.add(key)
    path, extras = path_with_extras
    yaml = YAML(typ="safe")
    data = _load(path, yaml)
    scoped_dependencies = _scoped_local_dependencies(
        data,
        _selected_optional_groups(data, extras),
        path=path,
        local_scope=local_scope,
        scope_ids=scope_ids,
    )
    for effective_local_dep, child_scope in (
        (dep, scope) for _, scope in scoped_dependencies for dep in scope.dependencies
    ):
        if effective_local_dep.use != "local":
            continue
        local_dependency = effective_local_dep.local
        assert not os.path.isabs(local_dependency)  # noqa: PTH117
        local_path, extras = split_path_and_extras(local_dependency)
        abs_local = (path.parent / local_path).resolve()
        if not abs_local.exists():
            if raise_if_missing:
                msg = f"File `{abs_local}` not found."
                raise FileNotFoundError(msg)
            continue
        if abs_local.suffix in (".whl", ".zip"):
            if verbose:
                print(f"🔗 Adding `{local_dependency}` from `local_dependencies`")
            dependencies[str(base_path)].add(str(abs_local))
            continue

        try:
            requirements_path = parse_folder_or_filename(abs_local).path
        except FileNotFoundError:
            # Means that this is a local package that is not managed by unidep.
            if is_pip_installable(abs_local):
                dependencies[str(base_path)].add(str(abs_local))
                if warn_non_managed:
                    # We do not need to emit this warning when `pip install` is called
                    warn(
                        f"⚠️ Installing a local dependency (`{abs_local.name}`) which"
                        " is not managed by unidep, this will skip all of its"
                        " dependencies, i.e., it will call `pip install` with"
                        "  `--no-deps`. To properly manage this dependency,"
                        " add a `requirements.yaml` or `pyproject.toml` file with"
                        " `[tool.unidep]` in its directory.",
                    )
            elif _is_empty_folder(abs_local):
                msg = (
                    f"`{local_dependency}` in `local_dependencies` is not pip"
                    " installable because it is an empty folder. Is it perhaps"
                    " an uninitialized Git submodule? If so, initialize it with"
                    " `git submodule update --init --recursive`. Otherwise,"
                    " remove it from `local_dependencies`."
                )
                raise RuntimeError(msg) from None
            elif _is_empty_git_submodule(abs_local):
                # Extra check for empty Git submodules (common problem folks run into)
                msg = (
                    f"`{local_dependency}` in `local_dependencies` is not installable"
                    " by pip because it is an empty Git submodule. Either remove it"
                    " from `local_dependencies` or fetch the submodule with"
                    " `git submodule update --init --recursive`."
                )
                raise RuntimeError(msg) from None
            else:
                msg = (
                    f"`{local_dependency}` in `local_dependencies` is not pip"
                    " installable nor is it managed by unidep. Remove it"
                    " from `local_dependencies`."
                )
                raise RuntimeError(msg) from None
            continue

        project_path = str(requirements_path.parent)
        if project_path != str(base_path) and (
            not check_pip_installable or is_pip_installable(requirements_path.parent)
        ):
            dependencies[str(base_path)].add(project_path)
        if verbose:
            print(f"🔗 Adding `{requirements_path}` from `local_dependencies`")
        _extract_local_dependencies(
            PathWithExtras(requirements_path, extras),
            base_path,
            processed,
            dependencies,
            check_pip_installable=check_pip_installable,
            verbose=verbose,
            raise_if_missing=raise_if_missing,
            warn_non_managed=warn_non_managed,
            local_scope=child_scope,
            scope_ids=scope_ids,
        )


def parse_local_dependencies(
    *paths: Path,
    check_pip_installable: bool = True,
    verbose: bool = False,
    raise_if_missing: bool = True,
    warn_non_managed: bool = True,
) -> dict[Path, list[Path]]:
    """Extract local project dependencies from a list of `requirements.yaml` or `pyproject.toml` files.

    Works by loading the specified `local_dependencies` list.

    Returns a dictionary with the:
    name of the project folder => list of `Path`s of local dependencies folders.
    """  # noqa: E501
    dependencies: dict[str, set[str]] = defaultdict(set)
    local_scope = _LocalDependencyScope([], {})
    scope_ids = count(1)

    for p in paths:
        if verbose:
            print(f"🔗 Analyzing dependencies in `{p}`")
        path_with_extras = parse_folder_or_filename(p)
        _extract_local_dependencies(
            path_with_extras=path_with_extras,
            base_path=path_with_extras.path.resolve().parent,
            processed=set(),
            dependencies=dependencies,
            check_pip_installable=check_pip_installable,
            verbose=verbose,
            raise_if_missing=raise_if_missing,
            warn_non_managed=warn_non_managed,
            local_scope=local_scope,
            scope_ids=scope_ids,
        )

    return {
        Path(k): sorted({Path(v) for v in v_set})
        for k, v_set in sorted(dependencies.items())
    }


def yaml_to_toml(yaml_path: Path) -> str:
    """Converts a `requirements.yaml` file TOML format."""
    try:
        import tomli_w
    except ImportError:  # pragma: no cover
        msg = (
            "❌ `tomli_w` is required to convert YAML to TOML."
            " Install it with `pip install tomli_w`."
        )
        raise ImportError(msg) from None
    yaml = YAML(typ="rt")
    data = dict(_load(yaml_path, yaml))
    data.pop("name", None)
    if "dependencies" in data:
        data["dependencies"] = _inline_yaml_selectors(data["dependencies"])
    if "optional_dependencies" in data:
        data["optional_dependencies"] = {
            group: _inline_yaml_selectors(deps)
            for group, deps in data["optional_dependencies"].items()
        }
    return tomli_w.dumps({"tool": {"unidep": data}})


def _inline_yaml_selectors(dependencies: list[Any]) -> list[Any]:
    def _inline(
        dep: str,
        container: Sequence[Any] | dict[str, Any],
        key: int | str,
    ) -> str:
        comment = _extract_first_comment(container, key)
        selector = selector_from_comment(comment) if comment else None
        return f"{dep}:{selector}" if selector else dep

    return [
        _inline(dep, dependencies, i)
        if isinstance(dep, str)
        else {
            key: _inline(value, dep, key) if key in {"conda", "pip"} else value
            for key, value in dep.items()
        }
        for i, dep in enumerate(dependencies)
    ]


def _is_empty_git_submodule(path: Path) -> bool:
    """Checks if the given path is an empty Git submodule."""
    if not path.is_dir():
        return False

    git_file = path / ".git"
    if not git_file.exists() or not git_file.is_file():
        return False

    # Check if it's empty (apart from the .git file)
    return len(list(path.iterdir())) == 1  # Only .git should be present


def _is_empty_folder(path: Path) -> bool:
    """Checks if the given path is an empty folder."""
    return not any(path.iterdir())
