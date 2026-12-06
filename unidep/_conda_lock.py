"""unidep - Unified Conda and Pip requirements management.

This module provides the `unidep conda-lock` CLI command, used in `unidep._cli`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from ruamel.yaml import YAML

from unidep._dependencies_parsing import find_requirements_files, parse_requirements
from unidep._dependency_selection import (
    collapse_selected_universals,
    select_conda_like_requirements,
)
from unidep.utils import (
    add_comment_to_file,
    dependency_name_key,
    remove_top_comments,
    warn,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Literal

    from unidep._dependencies_parsing import DependencyEntry
    from unidep.platform_definitions import CondaPip, Platform

_SKIPPED_KEY = "unidep.skipped_dependencies"


class PartialLockError(ValueError):
    """A partial lock cannot be generated or installed as requested."""


class LockExclusions(NamedTuple):
    """Names eligible for repair and packages already supplied by the lock."""

    skipped: list[str]
    locked: set[tuple[CondaPip, str]]


def read_lock_exclusions(lock_file: Path, platform: Platform) -> LockExclusions | None:
    """Read explicit partial-lock metadata, never inferring it from comments."""
    data = YAML(typ="safe").load(lock_file) or {}
    custom = (data.get("metadata") or {}).get("custom_metadata") or {}
    if _SKIPPED_KEY not in custom:
        return None
    raw = custom[_SKIPPED_KEY]
    try:
        skipped = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        skipped = None
    if not isinstance(skipped, list) or not all(
        isinstance(name, str) and name.strip() for name in skipped
    ):
        msg = (
            f"Invalid metadata.custom_metadata[{_SKIPPED_KEY!r}] in `{lock_file}`: "
            "expected a JSON list of non-empty package names. Regenerate the lock."
        )
        raise PartialLockError(msg)
    return LockExclusions(
        skipped,
        {
            (p["manager"], dependency_name_key(p["name"], p["manager"]))
            for p in data["package"]
            if p["platform"] == platform
        },
    )


def partition_lock_sources(
    entries: list[DependencyEntry],
    skip_dependencies: Sequence[str],
    platforms: list[Platform],
) -> tuple[list[DependencyEntry], set[str], list[Platform]]:
    """Filter roots and record matched exclusions and potential pip repair targets."""
    if not skip_dependencies:
        return entries, set(), []
    kept = []
    matched: set[str] = set()
    deferred_pip: set[Platform] = set()
    for entry in entries:
        retained = {}
        for spec in (entry.conda, entry.pip):
            if spec is None:
                continue
            names = {
                name
                for name in skip_dependencies
                if dependency_name_key(name, spec.which)
                == dependency_name_key(spec.name, spec.which)
            }
            if not names:
                retained[spec.which] = spec
                continue
            targets = set(platforms).intersection(spec.platforms() or platforms)
            if targets:
                matched.update(names)
                if spec.which == "pip":
                    # Install-time pins and skips can change the winning source.
                    deferred_pip.update(targets)
        if retained:
            kept.append(
                entry._replace(conda=retained.get("conda"), pip=retained.get("pip")),
            )
    if deferred_pip and any(
        dependency_name_key(name, "conda") == "pip" for name in skip_dependencies
    ):
        msg = "Cannot skip Conda `pip` when skipped pip dependencies may need repair."
        raise PartialLockError(msg)
    return kept, matched, sorted(deferred_pip)


def _update_lock_exclusions(metadata: dict[str, Any], skipped: set[str]) -> bool:
    custom = metadata.get("custom_metadata") or {}
    if skipped:
        encoded = json.dumps(sorted(skipped))
        if custom.get(_SKIPPED_KEY) == encoded:
            return False
        custom[_SKIPPED_KEY] = encoded
        metadata["custom_metadata"] = custom
    elif _SKIPPED_KEY in custom:
        del custom[_SKIPPED_KEY]
        if not custom:
            del metadata["custom_metadata"]
    else:
        return False
    return True


def _run_conda_lock(
    tmp_env: Path,
    conda_lock_output: Path,
    *,
    check_input_hash: bool = False,
    extra_flags: list[str],
) -> None:  # pragma: no cover
    if shutil.which("conda-lock") is None:
        msg = (
            "Cannot find `conda-lock`."
            " Please install it with `pip install conda-lock`, or"
            " `pipx install conda-lock`, or"
            " `conda install -c conda-forge conda-lock`."
        )
        raise RuntimeError(msg)
    if not check_input_hash and conda_lock_output.exists():
        print(f"🗑️ Removing existing `{conda_lock_output}`")
        conda_lock_output.unlink()
    cmd = [
        "conda-lock",
        "lock",
        "--file",
        str(tmp_env),
        "--lockfile",
        str(conda_lock_output),
        *extra_flags,
    ]
    if check_input_hash:
        cmd.append("--check-input-hash")
    print(f"🔒 Locking dependencies with `{' '.join(cmd)}`\n")
    try:
        subprocess.run(cmd, check=True, text=True, capture_output=True)
        remove_top_comments(conda_lock_output)
        add_comment_to_file(
            conda_lock_output,
            extra_lines=[
                "#",
                "# This environment can be installed with",
                "# `micromamba create -f conda-lock.yml -n myenv`",
                "# This file is a `conda-lock` file generated via `unidep`.",
                "# For details see https://conda.github.io/conda-lock/",
            ],
        )
    except subprocess.CalledProcessError as e:
        print("❌ Error occurred:\n", e)
        print("Return code:", e.returncode)
        print("Output:", e.output)
        print("Error Output:", e.stderr)
        sys.exit(1)


def _conda_lock_global(
    *,
    depth: int,
    directory: Path,
    files: list[Path] | None,
    platforms: list[Platform],
    verbose: bool,
    check_input_hash: bool,
    ignore_pins: list[str],
    skip_dependencies: list[str],
    overwrite_pins: list[str],
    extra_flags: list[str],
    lockfile: str,
) -> Path:
    """Generate a conda-lock file for the global dependencies."""
    from unidep._cli import _merge_command

    if files:
        directory = files[0].parent

    tmp_env = directory / "tmp.environment.yaml"
    conda_lock_output = directory / lockfile
    skipped = _merge_command(
        depth=depth,
        directory=directory,
        files=files,
        name="myenv",
        output=tmp_env,
        stdout=False,
        selector="comment",
        platforms=platforms,
        optional_dependencies=[],
        all_optional_dependencies=False,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
        validate_pip_indices=True,
        for_lock=True,
    )
    _run_conda_lock(
        tmp_env,
        conda_lock_output,
        check_input_hash=check_input_hash,
        extra_flags=extra_flags,
    )
    yaml = YAML(typ="rt")
    data = yaml.load(conda_lock_output)
    if _update_lock_exclusions(data["metadata"], skipped):
        yaml.dump(data, conda_lock_output)
    print(f"✅ Global dependencies locked successfully in `{conda_lock_output}`.")
    return conda_lock_output


class LockSpec(NamedTuple):
    """A specification of the lock file."""

    packages: dict[tuple[CondaPip, Platform, str], dict[str, Any]]
    dependencies: dict[tuple[CondaPip, Platform, str], set[str]]


def _parse_conda_lock_packages(
    conda_lock_packages: list[dict[str, Any]],
) -> LockSpec:
    deps: dict[CondaPip, dict[Platform, dict[str, set[str]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set)),
    )

    def _recurse(
        package_name: str,
        resolved: dict[str, set[str]],
        dependencies: dict[str, set[str]],
        seen: set[str],
    ) -> set[str]:
        if package_name in resolved:
            return resolved[package_name]
        if package_name in seen:  # Circular dependency detected
            return set()
        seen.add(package_name)

        all_deps = set(dependencies[package_name])
        for dep in dependencies[package_name]:
            all_deps.update(_recurse(dep, resolved, dependencies, seen))

        resolved[package_name] = all_deps
        seen.remove(package_name)
        return all_deps

    for p in conda_lock_packages:
        deps[p["manager"]][p["platform"]][p["name"]].update(p["dependencies"])

    resolved: dict[CondaPip, dict[Platform, dict[str, set[str]]]] = {}
    for manager, platforms in deps.items():
        resolved_manager = resolved.setdefault(manager, {})
        for _platform, pkgs in platforms.items():
            _resolved: dict[str, set[str]] = {}
            for package in list(pkgs):
                _recurse(package, _resolved, pkgs, set())
            resolved_manager[_platform] = _resolved

    packages: dict[tuple[CondaPip, Platform, str], dict[str, Any]] = {}
    for p in conda_lock_packages:
        key = (p["manager"], p["platform"], p["name"])
        assert key not in packages
        packages[key] = p

    # Flatten the `dependencies` dict to same format as `packages`
    dependencies = {
        (which, platform, name): deps
        for which, platforms in resolved.items()
        for platform, pkgs in platforms.items()
        for name, deps in pkgs.items()
    }
    return LockSpec(packages, dependencies)


def _add_package_to_lock(
    *,
    name: str,
    which: CondaPip,
    platform: Platform,
    packages: dict[tuple[CondaPip, Platform, str], dict[str, Any]],
    locked: list[dict[str, Any]],
    locked_keys: set[tuple[CondaPip, Platform, str]],
) -> tuple[CondaPip, Platform, str] | None:
    key = _find_lock_key(
        name=name,
        which=which,
        platform=platform,
        packages=packages,
    )
    if key is None:
        return None
    if key not in locked_keys:
        locked.append(packages[key])
        locked_keys.add(key)  # Add identifier to the set
    return key


def _find_lock_key(
    *,
    name: str,
    which: CondaPip,
    platform: Platform,
    packages: dict[tuple[CondaPip, Platform, str], dict[str, Any]],
) -> tuple[CondaPip, Platform, str] | None:
    key = (which, platform, name)
    if key in packages:
        return key
    if which != "pip":
        return None
    normalized_name = dependency_name_key(name, which)
    for _which, _platform, _name in packages:
        if _which != which or _platform != platform:
            continue
        if dependency_name_key(_name, which) == normalized_name:
            return (_which, _platform, _name)
    return None


def _add_package_with_dependencies_to_lock(
    *,
    name: str,
    which: CondaPip,
    platform: Platform,
    lock_spec: LockSpec,
    locked: list[dict[str, Any]],
    locked_keys: set[tuple[CondaPip, Platform, str]],
    missing_keys: set[tuple[CondaPip, Platform, str]],
) -> None:
    found_key = _find_lock_key(
        name=name,
        which=which,
        platform=platform,
        packages=lock_spec.packages,
    )
    if found_key is None:
        missing_keys.add((which, platform, name))
        return
    _add_package_to_lock(
        name=found_key[2],
        which=found_key[0],
        platform=found_key[1],
        packages=lock_spec.packages,
        locked=locked,
        locked_keys=locked_keys,
    )
    for dep in lock_spec.dependencies.get(found_key, set()):
        if dep.startswith("__"):  # pragma: no cover
            continue  # Skip meta packages
        dep_key = _add_package_to_lock(
            name=dep,
            which=which,
            platform=platform,
            packages=lock_spec.packages,
            locked=locked,
            locked_keys=locked_keys,
        )
        if dep_key is None:
            missing_keys.add((which, platform, dep))


def _handle_missing_keys(
    lock_spec: LockSpec,
    locked_keys: set[tuple[CondaPip, Platform, str]],
    missing_keys: set[tuple[CondaPip, Platform, str]],
    locked: list[dict[str, Any]],
    skip_dependencies: list[str],
) -> None:
    _discard_skipped_missing_keys(missing_keys, skip_dependencies)
    add_pkg = partial(
        _add_package_with_dependencies_to_lock,
        lock_spec=lock_spec,
        locked=locked,
        locked_keys=locked_keys,
        missing_keys=missing_keys,
    )

    # Do not re-add packages that with pip that are
    # already added with conda
    for which, _platform, name in locked_keys:
        if which == "conda":
            key = ("pip", _platform, name)
            missing_keys.discard(key)  # type: ignore[arg-type]

    # Add missing pip packages using conda (if possible)
    for which, _platform, name in list(missing_keys):
        if which == "pip":
            missing_keys.discard((which, _platform, name))
            add_pkg(name=name, which="conda", platform=_platform)
            if ("conda", _platform, name) in missing_keys:
                # If the package wasn't added, restore the missing key
                missing_keys.discard(("conda", _platform, name))
                missing_keys.add(("pip", _platform, name))

    if not missing_keys:
        return

    # Finally there might be some pip packages that are missing
    # because in the lock file they are installed with conda, however,
    # on Conda the name might be different than on PyPI. For example,
    # `msgpack` (pip) and `msgpack-python` (conda).
    options = {
        (which, platform, name): pkg
        for which, platform, name in missing_keys
        for (_which, _platform, _name), pkg in lock_spec.packages.items()
        if which == "pip"
        and _which == "conda"
        and platform == _platform
        and name in _name
    }
    for (which, _platform, name), pkg in options.items():
        names = _download_and_get_package_names(pkg)
        if names is None:
            continue
        if name in names:
            add_pkg(name=pkg["name"], which=pkg["manager"], platform=pkg["platform"])
            missing_keys.discard((which, _platform, name))
    if missing_keys:
        print(f"❌ Missing keys {missing_keys}")


def _discard_skipped_missing_keys(
    missing_keys: set[tuple[CondaPip, Platform, str]],
    skip_dependencies: list[str],
) -> None:
    if not skip_dependencies:
        return
    for key in list(missing_keys):
        which, _, name = key
        if any(
            dependency_name_key(name, which) == dependency_name_key(skip, which)
            for skip in skip_dependencies
        ):
            missing_keys.discard(key)


def _conda_lock_subpackage(
    *,
    file: Path,
    lock_spec: LockSpec,
    channels: list[str],
    platforms: list[Platform],
    yaml: YAML | None,  # Passing this to preserve order!
    skip_dependencies: list[str] | None = None,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
) -> Path:
    skip_dependencies = skip_dependencies or []
    requirements = parse_requirements(
        file,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
    )
    entries, skipped, deferred_pip = partition_lock_sources(
        requirements.dependency_entries,
        skip_dependencies,
        platforms,
    )
    locked: list[dict[str, Any]] = []
    locked_keys: set[tuple[CondaPip, Platform, str]] = set()
    missing_keys: set[tuple[CondaPip, Platform, str]] = set()

    add_pkg = partial(
        _add_package_with_dependencies_to_lock,
        lock_spec=lock_spec,
        locked=locked,
        locked_keys=locked_keys,
        missing_keys=missing_keys,
    )

    for target in deferred_pip:
        if ("conda", target, "pip") not in lock_spec.packages:
            msg = (
                f"Global lock is missing Conda `pip` on {target}, needed by `{file}`. "
                "Regenerate the global lock."
            )
            raise PartialLockError(msg)
        add_pkg(name="pip", which="conda", platform=target)

    selected = collapse_selected_universals(
        select_conda_like_requirements(entries, platforms),
        platforms,
    )
    for target_platform, candidates in selected.items():
        candidate_platforms = (
            platforms if target_platform is None else [target_platform]
        )
        for candidate in candidates:
            if candidate.spec.name.startswith("__"):  # pragma: no cover
                continue
            for candidate_platform in candidate_platforms:
                add_pkg(
                    name=candidate.spec.name,
                    which=candidate.source,
                    platform=candidate_platform,
                )
    _handle_missing_keys(
        lock_spec=lock_spec,
        locked_keys=locked_keys,
        missing_keys=missing_keys,
        locked=locked,
        skip_dependencies=skip_dependencies,
    )

    # Sort locked packages by manager, name, platform
    locked = sorted(locked, key=lambda p: (p["manager"], p["name"], p["platform"]))

    # Sort dependencies within each package
    for package in locked:
        deps = package["dependencies"]
        if deps:
            package["dependencies"] = dict(sorted(deps.items()))

    if yaml is None:  # pragma: no cover
        # When passing the same YAML instance that is used to load the file,
        # we preserve the order of the keys.
        yaml = YAML(typ="rt")
    yaml.default_flow_style = False
    yaml.width = 4096
    yaml.representer.ignore_aliases = lambda *_: True  # Disable anchors
    conda_lock_output = file.parent / "conda-lock.yml"
    metadata = {
        "content_hash": dict.fromkeys(platforms, "unidep-is-awesome"),
        "channels": [{"url": c, "used_env_vars": []} for c in channels],
        "platforms": platforms,
        "sources": [str(file)],
    }
    if conda_lock_output.is_file():
        previous = yaml.load(conda_lock_output) or {}
        if custom := (previous.get("metadata") or {}).get("custom_metadata"):
            metadata["custom_metadata"] = custom
    _update_lock_exclusions(metadata, skipped)
    with conda_lock_output.open("w") as fp:
        yaml.dump({"version": 1, "metadata": metadata, "package": locked}, fp)
    add_comment_to_file(
        conda_lock_output,
        extra_lines=[
            "#",
            "# This environment can be installed with",
            "# `micromamba create -f conda-lock.yml -n myenv`",
            "# This file is a `conda-lock` file generated via `unidep`.",
            "# For details see https://conda.github.io/conda-lock/",
        ],
    )
    return conda_lock_output


def _download_and_get_package_names(
    package: dict[str, Any],
    component: Literal["info", "pkg"] | None = None,
) -> list[str] | None:
    try:
        import conda_package_handling.api
    except ImportError:  # pragma: no cover
        print(
            "❌ Could not import `conda-package-handling` module."
            " Please install it with `pip install conda-package-handling`.",
        )
        sys.exit(1)
    url = package["url"]
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        file_path = temp_path / Path(url).name
        urllib.request.urlretrieve(url, str(file_path))  # noqa: S310
        conda_package_handling.api.extract(
            str(file_path),
            dest_dir=str(temp_path),
            components=component,
        )

        if (temp_path / "site-packages").exists():
            site_packages_path = temp_path / "site-packages"
        elif (temp_path / "lib").exists():
            lib_path = temp_path / "lib"
            python_dirs = [
                d
                for d in lib_path.iterdir()
                if d.is_dir() and d.name.startswith("python")
            ]
            if not python_dirs:
                return None
            site_packages_path = python_dirs[0] / "site-packages"
        else:
            return None

        if not site_packages_path.exists():
            return None

        return [
            d.name
            for d in site_packages_path.iterdir()
            if d.is_dir() and not d.name.endswith((".dist-info", ".egg-info"))
        ]


def _conda_lock_subpackages(
    directory: Path,
    depth: int,
    conda_lock_file: str | Path,
    skip_dependencies: list[str] | None = None,
    *,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
) -> list[Path]:
    skip_dependencies = skip_dependencies or []
    conda_lock_file = Path(conda_lock_file)
    with YAML(typ="rt") as yaml, conda_lock_file.open() as fp:
        data = yaml.load(fp)
    channels = [c["url"] for c in data["metadata"]["channels"]]
    platforms = data["metadata"]["platforms"]
    lock_spec = _parse_conda_lock_packages(data["package"])

    lock_files: list[Path] = []
    # Assumes that different platforms have the same versions
    found_files = find_requirements_files(directory, depth)
    for file in found_files:
        if file.parent == directory:
            # This is a `requirements.yaml` file in the root directory
            # for e.g., common packages, so skip it.
            continue
        sublock_file = _conda_lock_subpackage(
            file=file,
            lock_spec=lock_spec,
            channels=channels,
            platforms=platforms,
            yaml=yaml,
            skip_dependencies=skip_dependencies,
            ignore_pins=ignore_pins,
            overwrite_pins=overwrite_pins,
        )
        print(f"📝 Generated lock file for `{file}`: `{sublock_file}`")
        lock_files.append(sublock_file)
    return lock_files


def conda_lock_command(
    *,
    depth: int,
    directory: Path,
    files: list[Path] | None,
    platforms: list[Platform],
    verbose: bool,
    only_global: bool,
    check_input_hash: bool,
    ignore_pins: list[str],
    skip_dependencies: list[str],
    overwrite_pins: list[str],
    extra_flags: list[str],
    lockfile: str = "conda-lock.yml",
) -> None:
    """Generate a conda-lock file a collection of `requirements.yaml` and/or `pyproject.toml` files."""  # noqa: E501
    if extra_flags and extra_flags[0] != "--":
        print(
            "❌ Separate extra flags with `--` for `unidep conda-lock`.",
            file=sys.stderr,
        )
        sys.exit(1)
    if extra_flags:
        extra_flags = extra_flags[1:]
        if verbose:
            print(f"📝 Extra flags for `conda-lock lock`: {extra_flags}")

    conda_lock_output = _conda_lock_global(
        depth=depth,
        directory=directory,
        files=files,
        platforms=platforms,
        verbose=verbose,
        check_input_hash=check_input_hash,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        extra_flags=extra_flags,
        lockfile=lockfile,
    )
    if only_global or files:
        return
    sub_lock_files = _conda_lock_subpackages(
        directory=directory,
        depth=depth,
        conda_lock_file=conda_lock_output,
        skip_dependencies=skip_dependencies,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
    )
    mismatches = _check_consistent_lock_files(
        global_lock_file=conda_lock_output,
        sub_lock_files=sub_lock_files,
    )
    if not mismatches:
        print("✅ Analyzed all lock files and found no inconsistencies.")
    elif len(mismatches) > 1:  # pragma: no cover
        print("❌ Complete table of package version mismatches:")
        _mismatch_report(mismatches, raises=False)


class Mismatch(NamedTuple):
    """A mismatch between a global and subpackage lock file."""

    name: str
    version: str
    version_global: str
    platform: Platform
    lock_file: Path
    which: CondaPip


def _check_consistent_lock_files(
    global_lock_file: Path,
    sub_lock_files: list[Path],
) -> list[Mismatch]:
    yaml = YAML(typ="safe")
    with global_lock_file.open() as fp:
        global_data = yaml.load(fp)

    global_packages: dict[str, dict[Platform, dict[CondaPip, str]]] = defaultdict(
        lambda: defaultdict(dict),
    )
    for p in global_data["package"]:
        global_packages[p["name"]][p["platform"]][p["manager"]] = p["version"]

    mismatched_packages = []
    for lock_file in sub_lock_files:
        with lock_file.open() as fp:
            data = yaml.load(fp)

        for p in data["package"]:
            name = p["name"]
            platform = p["platform"]
            version = p["version"]
            which = p["manager"]
            if global_packages.get(name, {}).get(platform, {}).get(which) == version:
                continue

            global_version = global_packages[name][platform][which]
            if global_version != version:
                mismatched_packages.append(
                    Mismatch(
                        name=name,
                        version=version,
                        version_global=global_version,
                        platform=platform,
                        lock_file=lock_file,
                        which=which,
                    ),
                )
    return mismatched_packages


def _format_table_row(
    row: list[str],
    widths: list[int],
    seperator: str = " | ",
) -> str:  # pragma: no cover
    """Format a row of the table with specified column widths."""
    return seperator.join(f"{cell:<{widths[i]}}" for i, cell in enumerate(row))


def _mismatch_report(
    mismatched_packages: list[Mismatch],
    *,
    raises: bool = False,
) -> None:  # pragma: no cover
    if not mismatched_packages:
        return

    headers = [
        "Subpackage",
        "Manager",
        "Package",
        "Version (Sub)",
        "Version (Global)",
        "Platform",
    ]

    def _to_seq(m: Mismatch) -> list[str]:
        return [
            m.lock_file.parent.name,
            m.which,
            m.name,
            m.version,
            m.version_global,
            str(m.platform),
        ]

    column_widths = [len(header) for header in headers]
    for m in mismatched_packages:
        attrs = _to_seq(m)
        for i, attr in enumerate(attrs):
            column_widths[i] = max(column_widths[i], len(attr))

    # Create the table rows
    separator_line = [w * "-" for w in column_widths]
    table_rows = [
        _format_table_row(separator_line, column_widths, seperator="-+-"),
        _format_table_row(headers, column_widths),
        _format_table_row(["-" * width for width in column_widths], column_widths),
    ]
    for m in mismatched_packages:
        row = _to_seq(m)
        table_rows.append(_format_table_row(row, column_widths))
    table_rows.append(_format_table_row(separator_line, column_widths, seperator="-+-"))

    table = "\n".join(table_rows)

    full_error_message = (
        "Version mismatches found between global and subpackage lock files:\n"
        + table
        + "\n\n‼️ You might want to pin some versions stricter"
        " in your `requirements.yaml` and/or `pyproject.toml` files."
    )

    if raises:
        raise RuntimeError(full_error_message)
    warn(full_error_message, stacklevel=2)
