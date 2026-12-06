#!/usr/bin/env python3
"""unidep - Unified Conda and Pip requirements management.

This module provides setuptools integration for unidep.
"""

from __future__ import annotations

import os
from itertools import count
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, NamedTuple

from unidep._dependencies_parsing import (
    DependencyEntry,
    _add_dependencies,
    _parse_overwrite_pins,
    _parse_requirements_internal,
    _try_parse_local_dependency_requirement_file,
)
from unidep._dependency_selection import (
    collapse_selected_universals,
    select_pip_requirements,
)
from unidep.utils import (
    _DIRECT_PIP_REFERENCE,
    build_pep508_environment_marker,
    format_pip_requirement,
    is_pip_installable,
    package_name_from_path,
    parse_folder_or_filename,
    split_path_and_extras,
)

if TYPE_CHECKING:
    from typing import Literal

    from setuptools import Distribution

    from unidep._dependencies_parsing import _LocalDependencyScope
    from unidep.platform_definitions import Platform, Spec
    from unidep.utils import LocalDependency


def filter_python_dependencies(
    entries: list[DependencyEntry],
    platforms: list[Platform] | None = None,
) -> list[str]:
    """Filter out conda dependencies and return only pip dependencies.

    Examples
    --------
    >>> requirements = parse_requirements("requirements.yaml")
    >>> python_deps = filter_python_dependencies(
    ...     requirements.dependency_entries, requirements.platforms
    ... )

    """
    if isinstance(entries, dict):
        msg = (
            "`filter_python_dependencies()` now requires dependency entries from "
            "`parse_requirements(...).dependency_entries`, not the output of "
            "`resolve_conflicts()`."
        )
        raise TypeError(msg)
    entries = list(entries)
    selected = collapse_selected_universals(
        select_pip_requirements(entries, platforms),
        platforms,
    )
    pip_deps: list[str] = []
    by_spec: dict[Spec, list[Platform | None]] = {}
    for _platform, candidates in selected.items():
        for candidate in candidates:
            by_spec.setdefault(candidate.spec, []).append(_platform)

    for spec, _platforms in by_spec.items():
        dep_str = spec.name_with_pin(is_pip=True)
        marker = ""
        if _platforms != [None] and all(
            platform is not None for platform in _platforms
        ):
            marker = build_pep508_environment_marker(_platforms)  # type: ignore[arg-type]
        pip_deps.append(format_pip_requirement(dep_str, marker))
    return sorted(pip_deps)


class Dependencies(NamedTuple):
    dependencies: list[str]
    extras: dict[str, list[str]]


def _path_to_file_uri(path: PurePath) -> str:
    """Return a RFC 8089 compliant file URI for an absolute path."""
    # Keep in sync with CI helper and discussion in
    # https://github.com/conda-incubator/unidep/pull/214#issuecomment-2568663364
    if isinstance(path, Path):
        target = path if path.is_absolute() else path.resolve()
        return target.as_uri()

    uri_path = path.as_posix().lstrip("/")
    return f"file:///{uri_path.replace(' ', '%20')}"


def _build_local_requirements(
    local_dependencies: list[LocalDependency],
    base_dir: Path,
    *,
    include_local_dependencies: bool,
    resolve_includes: bool = False,
) -> tuple[list[str], list[dict[str, str]], list[Path]]:
    direct: list[str] = []
    fallbacks: list[dict[str, str]] = []
    includes: list[Path] = []
    for dep in local_dependencies:
        if dep.use != "local":
            continue
        if include_local_dependencies:
            matched_local = False
            local_path, extras = split_path_and_extras(dep.local)
            target = (base_dir / local_path).resolve()
            if target.exists():
                if target.suffix in (".whl", ".zip"):
                    direct.append(f"{target.name} @ {_path_to_file_uri(target)}")
                    continue
                if is_pip_installable(target):
                    name = package_name_from_path(target)
                    if extras:
                        name = f"{name}[{','.join(extras)}]"
                    direct.append(f"{name} @ {_path_to_file_uri(target)}")
                    matched_local = True
            if (
                resolve_includes
                and (
                    include := _try_parse_local_dependency_requirement_file(
                        base_dir=base_dir,
                        local_dependency=dep.local,
                    )
                )
                is not None
            ):
                includes.append(include.path_with_extras)
                matched_local = True
            if matched_local:
                continue
        if dep.pypi:
            if _DIRECT_PIP_REFERENCE.match(dep.pypi):
                # Pip can resolve a direct URL together with numeric constraints.
                direct.append(dep.pypi)
            else:
                fallbacks.append({"pip": dep.pypi})
    return direct, fallbacks, includes


def get_python_dependencies(
    filename: str
    | Path
    | Literal["requirements.yaml", "pyproject.toml"] = "requirements.yaml",  # noqa: PYI051
    *,
    verbose: bool = False,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
    skip_dependencies: list[str] | None = None,
    platforms: list[Platform] | None = None,
    raises_if_missing: bool = True,
    include_local_dependencies: bool = False,
) -> Dependencies:
    """Extract Python (pip) requirements from a `requirements.yaml` or `pyproject.toml` file."""  # noqa: E501
    try:
        p = parse_folder_or_filename(filename)
    except FileNotFoundError:
        if raises_if_missing:
            raise
        return Dependencies(dependencies=[], extras={})

    local_scopes: dict[str | None, _LocalDependencyScope] = {}
    identifiers = count()
    requirements = _parse_requirements_internal(
        p.path,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
        extras="*",
        include_local_dependencies=include_local_dependencies,
        root_local_scopes=local_scopes,
        identifiers=identifiers,
    )
    overwrite = _parse_overwrite_pins(overwrite_pins or [])

    def _export(entries: list[DependencyEntry], group: str | None) -> list[str]:
        scope = local_scopes[group]
        direct, fallbacks, includes = _build_local_requirements(
            scope.dependencies,
            p.path.parent,
            include_local_dependencies=include_local_dependencies,
            resolve_includes=group is not None,
        )
        entries = list(entries)
        group_platforms = requirements.platforms
        if platforms:
            group_platforms = platforms
        if includes:
            included = _parse_requirements_internal(
                *includes,
                ignore_pins=ignore_pins,
                overwrite_pins=overwrite_pins,
                skip_dependencies=skip_dependencies,
                verbose=verbose,
                inherited_local_overrides=scope.overrides,
                identifiers=identifiers,
            )
            entries.extend(included.dependency_entries)
            for optional_entries in included.optional_dependency_entries.values():
                entries.extend(optional_entries)
            if not platforms:
                group_platforms = sorted(set(group_platforms) | set(included.platforms))
        # Parse only implicit fallbacks; `use: pypi` is already handled.
        _add_dependencies(
            fallbacks,
            {},
            entries,
            identifiers,
            ignore_pins or [],
            overwrite,
            skip_dependencies or [],
            source_file=p.path,
            optional_group=group,
        )
        # Preserve the spelling of existing compact PyPI fallbacks if unchanged.
        raw_fallbacks = {dep["pip"] for dep in fallbacks}
        return [
            compact if (compact := dep.replace(" ", "", 1)) in raw_fallbacks else dep
            for dep in filter_python_dependencies(entries, group_platforms)
        ] + direct

    dependencies = _export(requirements.dependency_entries, None)
    extras = {
        group: _export(requirements.optional_dependency_entries.get(group, []), group)
        for group in local_scopes
        if group is not None
    }

    return Dependencies(dependencies=dependencies, extras=extras)


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _deps(requirements_file: Path) -> Dependencies:
    return get_python_dependencies(
        requirements_file,
        platforms=None,
        raises_if_missing=False,
        verbose=_env_flag("UNIDEP_VERBOSE"),
        include_local_dependencies=not _env_flag("UNIDEP_SKIP_LOCAL_DEPS"),
    )


def _setuptools_finalizer(dist: Distribution) -> None:
    """Entry point called by setuptools to get the dependencies for a project."""
    # PEP 517 says that "All hooks are run with working directory set to the
    # root of the source tree".
    project_root = Path.cwd()
    try:
        requirements_file = parse_folder_or_filename(project_root).path
    except FileNotFoundError:
        return
    if requirements_file.exists() and dist.install_requires:  # type: ignore[attr-defined]
        msg = (
            "You have a `requirements.yaml` file in your project root or"
            " configured unidep in `pyproject.toml` with `[tool.unidep]`,"
            " but you are also using setuptools' `install_requires`."
            " Remove the `install_requires` line from `setup.py`."
        )
        raise RuntimeError(msg)

    deps = _deps(requirements_file)
    dist.install_requires = deps.dependencies  # type: ignore[attr-defined]

    if deps.extras:
        dist.extras_require = deps.extras  # type: ignore[attr-defined]
