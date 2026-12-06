#!/usr/bin/env python3
"""unidep - Unified Conda and Pip requirements management.

This module provides a command-line tool for managing conda environment.yaml files.
"""

from __future__ import annotations

import argparse
import functools
import importlib.util
import itertools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from importlib import resources as importlib_resources
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, cast, get_args

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from ruamel.yaml import YAML

from unidep._cli_output import print_command, print_phase, rich_class
from unidep._conda_env import (
    create_conda_env_specification,
    write_conda_environment_file,
)
from unidep._conda_lock import (
    PartialLockError,
    conda_lock_command,
    read_lock_exclusions,
)
from unidep._dependencies_parsing import (
    DependencyEntry,
    _load,
    find_requirements_files,
    parse_local_dependencies,
    parse_requirements,
)
from unidep._dependency_selection import select_conda_like_requirements
from unidep._doctor import run_doctor_command
from unidep._pip_indices import (
    MissingPipIndexEnvironmentVariablesError,
    _validate_pip_indices_env_vars,
    format_command_for_display,
    prepare_pip_index_arguments,
    redact_command_for_exception,
)
from unidep._pixi import generate_pixi_toml
from unidep._setuptools_integration import (
    filter_python_dependencies,
    get_python_dependencies,
)
from unidep._version import __version__
from unidep.platform_definitions import Platform
from unidep.utils import (
    add_comment_to_file,
    dependency_name_key,
    dependency_name_keys,
    escape_unicode,
    format_pip_requirement,
    get_package_version,
    identify_current_platform,
    is_pip_installable,
    parse_folder_or_filename,
    parse_package_str,
    resolve_platforms,
    split_pip_marker,
    warn,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from unidep._conda_lock import LockExclusions
    from unidep._pip_indices import PipIndexArguments
    from unidep.platform_definitions import Spec
    from unidep.utils import PathWithExtras

try:  # pragma: no cover
    from rich_argparse import RichHelpFormatter

    class _HelpFormatter(RichHelpFormatter):
        def _get_help_string(self, action: argparse.Action) -> str | None:
            # escapes "[" in text, otherwise e.g., [linux] is removed
            if action.help is not None:
                return action.help.replace("[", r"\[")
            return None
except ImportError:  # pragma: no cover
    from argparse import HelpFormatter as _HelpFormatter  # type: ignore[assignment]

_DEP_FILES = "`requirements.yaml` or `pyproject.toml`"
_CONDA_NUMERIC_VERSION = re.compile(r"[0-9]+(?:\.[0-9]+)*")
_CONDA_NUMERIC_PIN = re.compile(rf"(?:==|!=|[<>]=?)\s*{_CONDA_NUMERIC_VERSION.pattern}")
CondaExecutable = Literal["conda", "mamba", "micromamba"]


class InstallableLocalPaths(NamedTuple):
    """Pip-installable local paths split by install phase."""

    all_paths: list[Path]
    dependency_paths: list[Path]


def _flatten_selected_dependency_entries(
    dependency_entries: list[DependencyEntry],
    optional_dependency_entries: dict[str, list[DependencyEntry]],
) -> list[DependencyEntry]:
    entries = list(dependency_entries)
    for group_entries in optional_dependency_entries.values():
        entries.extend(group_entries)
    return entries


def _collect_available_optional_dependency_groups(
    found_files: list[Path],
) -> list[str]:
    # Inspect only the top-level files so local-only groups remain visible
    # without traversing local dependencies.
    yaml = YAML(typ="rt")
    groups: set[str] = set()
    for found_file in found_files:
        groups.update(_load(found_file, yaml).get("optional_dependencies", {}))
    return sorted(groups)


def _merge_optional_dependency_extras(
    *,
    found_files: list[Path],
    optional_dependencies: list[str],
    all_optional_dependencies: bool,
) -> list[list[str]] | Literal["*"] | None:
    if all_optional_dependencies:
        return "*"
    if not optional_dependencies:
        return None

    available_groups = _collect_available_optional_dependency_groups(
        found_files,
    )
    missing_groups = [
        group_name
        for group_name in dict.fromkeys(optional_dependencies)
        if group_name not in available_groups
    ]
    if missing_groups:
        missing = ", ".join(f"`{group_name}`" for group_name in missing_groups)
        if available_groups:
            available = ", ".join(f"`{group_name}`" for group_name in available_groups)
            print(
                "❌ Unknown optional dependency group(s): "
                f"{missing}. Valid groups: {available}.",
            )
        else:
            print(
                "❌ Unknown optional dependency group(s): "
                f"{missing}. No optional dependency groups were found.",
            )
        sys.exit(1)

    selected_groups = list(dict.fromkeys(optional_dependencies))
    return [selected_groups.copy() for _ in found_files]


def _collect_selected_conda_like_platforms(
    entries: list[DependencyEntry],
) -> list[Platform]:
    """Collect all platforms referenced directly by dependency selectors."""
    selector_platforms: set[Platform] = set()
    for entry in entries:
        for spec in (entry.conda, entry.pip):
            if spec is None or spec.selector is None:
                continue
            entry_platforms = spec.platforms()
            if entry_platforms is not None:
                selector_platforms.update(entry_platforms)
    return sorted(selector_platforms)


def _add_common_args(  # noqa: PLR0912, C901
    sub_parser: argparse.ArgumentParser,
    options: set[str],
) -> None:  # pragma: no cover
    if "directory" in options:
        sub_parser.add_argument(
            "-d",
            "--directory",
            type=Path,
            default=".",
            help=f"Base directory to scan for {_DEP_FILES} file(s), by default `.`",
        )
    if "depth" in options:
        sub_parser.add_argument(
            "--depth",
            type=int,
            default=1,
            help=f"Maximum depth to scan for {_DEP_FILES} files, by default 1",
        )
    if "file" in options or "file-alt" in options:
        if "file-alt" in options:
            help_msg = (
                f"A single {_DEP_FILES} file to use, or"
                " folder that contains that file. This is an alternative to using"
                f" `--directory` which searches for all {_DEP_FILES} files in the"
                " directory and its subdirectories."
            )
        else:
            help_msg = (
                f"The {_DEP_FILES} file to parse, or folder"
                " that contains that file, by default `.`"
            )
        assert "conda-lock-file" not in options  # both use "-f"
        sub_parser.add_argument(
            "-f",
            "--file",
            type=Path,
            default=[],
            action="append",
            help=help_msg,
        )
    if "*files" in options:
        sub_parser.add_argument(
            "files",
            type=Path,
            nargs="+",
            help=f"The {_DEP_FILES} file(s) to parse"
            " or folder(s) that contain those file(s), by default `.`",
            default=None,
        )
    if "verbose" in options:
        sub_parser.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="Print verbose output",
        )
    if "platform" in options:
        sub_parser.add_argument(
            "-p",
            "--platform",
            type=str,
            action="append",  # Allow multiple instances of -p
            default=[],
            choices=get_args(Platform),
            help="The platform(s) to get the requirements for. "
            "Multiple platforms can be specified. "
            "If omitted, behavior is command-specific: platforms may be inferred "
            "from requirements files, otherwise the current platform is used.",
        )
    if "editable" in options:
        sub_parser.add_argument(
            "-e",
            "--editable",
            action="store_true",
            help="Install the project in editable mode",
        )
    if "skip-local" in options:
        sub_parser.add_argument(
            "--skip-local",
            action="store_true",
            help="Skip installing local dependencies",
        )
    if "skip-pip" in options:
        sub_parser.add_argument(
            "--skip-pip",
            action="store_true",
            help=f"Skip installing pip dependencies from {_DEP_FILES}",
        )
    if "skip-conda" in options:
        sub_parser.add_argument(
            "--skip-conda",
            action="store_true",
            help=f"Skip installing conda dependencies from {_DEP_FILES}",
        )
    if "skip-dependency" in options:
        sub_parser.add_argument(
            "--skip-dependency",
            type=str,
            action="append",
            default=[],
            help="Skip installing a specific dependency that is in one of the"
            f" {_DEP_FILES}"
            " files. This option can be used multiple times, each"
            " time specifying a different package to skip."
            " For example, use `--skip-dependency pandas` to skip installing pandas.",
        )
    if "no-dependencies" in options:
        sub_parser.add_argument(
            "--no-dependencies",
            "--no-deps",
            action="store_true",
            help=f"Skip installing dependencies from {_DEP_FILES}"
            " file(s) and only install local package(s). Useful after"
            " installing a `conda-lock.yml` file because then all"
            " dependencies have already been installed.",
        )
    if "conda-executable" in options:
        sub_parser.add_argument(
            "--conda-executable",
            type=str,
            choices=("conda", "mamba", "micromamba"),
            help="The conda executable to use",
            default=None,
        )
    if "conda-env" in options:
        grp = sub_parser.add_mutually_exclusive_group()
        grp.add_argument(
            "-n",
            "--conda-env-name",
            type=str,
            default=None,
            help="Name of the conda environment, if not provided, the currently"
            " active environment name is used, unless `--conda-env-prefix` is"
            " provided",
        )
        grp.add_argument(
            "-p",  # Overlaps with `--platform`, but that's fine
            "--conda-env-prefix",
            type=Path,
            default=None,
            help="Path to the conda environment, if not provided, the currently"
            " active environment path is used, unless `--conda-env-name` is"
            " provided",
        )
    if "dry-run" in options:
        sub_parser.add_argument(
            "--dry-run",
            "--dry",
            action="store_true",
            help="Only print the commands that would be run",
        )
    if "ignore-pin" in options:
        sub_parser.add_argument(
            "--ignore-pin",
            type=str,
            action="append",
            default=[],
            help="Ignore the version pin for a specific package,"
            " e.g., `--ignore-pin numpy`. This option can be repeated"
            " to ignore multiple packages.",
        )
    if "overwrite-pin" in options:
        sub_parser.add_argument(
            "--overwrite-pin",
            type=str,
            action="append",
            default=[],
            help="Overwrite the version pin for a specific package,"
            " e.g., `--overwrite-pin 'numpy=1.19.2'`. This option can be repeated"
            " to overwrite the pins of multiple packages.",
        )
    if "conda-lock-file" in options:
        sub_parser.add_argument(
            "-f",
            "--conda-lock-file",
            type=Path,
            help="Path to the `conda-lock.yml` file to use for creating the new"
            " environment. Assumes that the lock file contains all dependencies."
            " Must be used with `--conda-env-name` or `--conda-env-prefix`.",
        )
    if "no-uv" in options:
        sub_parser.add_argument(
            "--no-uv",
            action="store_true",
            help="Disables the use of `uv` for pip install. By default, `uv` is used"
            " if it is available in the PATH.",
        )


def _add_extra_flags(
    subparser: argparse.ArgumentParser,
    downstream_command: str,
    unidep_subcommand: str,
    example: str,
) -> None:
    subparser.add_argument(
        "extra_flags",
        nargs=argparse.REMAINDER,
        help=f"Extra flags to pass to `{downstream_command}`. These flags are passed"
        f" directly and should be provided in the format expected by"
        f" `{downstream_command}`. For example, `unidep {unidep_subcommand} -- {example}`."  # noqa: E501
        f" Note that the `--` is required to separate the flags for"
        f" `unidep {unidep_subcommand}` from the flags for `{downstream_command}`.",
    )


def _parse_args() -> argparse.Namespace:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        description="Unified Conda and Pip requirements management.",
        formatter_class=_HelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", help="Subcommands")

    # Subparser for the 'merge' command
    merge_help = (
        f"Combine multiple (or a single) {_DEP_FILES}"
        " files into a"
        " single Conda installable `environment.yaml` file."
    )
    merge_example = (
        " Example usage: `unidep merge --directory . --depth 1 --output environment.yaml`"  # noqa: E501
        f" to search for {_DEP_FILES}"
        " files in the current directory and its"
        " subdirectories and create `environment.yaml`. These are the defaults, so you"
        " can also just run `unidep merge`. For Pixi support, use `unidep pixi`."
    )
    parser_merge = subparsers.add_parser(
        "merge",
        help=merge_help,
        description=merge_help + merge_example,
        formatter_class=_HelpFormatter,
    )
    parser_merge.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output file for the conda environment, by default `environment.yaml`",
    )
    parser_merge.add_argument(
        "-n",
        "--name",
        type=str,
        default="myenv",
        help="Name of the conda environment, by default `myenv`",
    )
    parser_merge.add_argument(
        "--stdout",
        action="store_true",
        help="Output to stdout instead of a file",
    )
    parser_merge.add_argument(
        "--selector",
        type=str,
        choices=("sel", "comment"),
        default="sel",
        help="The selector to use for the environment markers, if `sel` then"
        " `- numpy # [linux]` becomes `sel(linux): numpy`, if `comment` then"
        " it remains `- numpy # [linux]`, by default `sel`",
    )
    merge_optional_group = parser_merge.add_mutually_exclusive_group()
    merge_optional_group.add_argument(
        "--optional-dependencies",
        nargs="+",
        metavar="GROUP",
        default=[],
        help="Include the named optional dependency group(s) from the discovered"
        " requirements files.",
    )
    merge_optional_group.add_argument(
        "--all-optional-dependencies",
        action="store_true",
        help="Include all optional dependency groups from the discovered"
        " requirements files.",
    )
    _add_common_args(
        parser_merge,
        {
            "directory",
            "verbose",
            "platform",
            "depth",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
        },
    )

    # Subparser for the 'install' command
    install_help = (
        f"Automatically install all dependencies from one or more {_DEP_FILES} files."
        " This command first installs dependencies"
        " with Conda, then with Pip. Finally, it installs local packages"
        f" (those containing the {_DEP_FILES} files)"
        " using `pip install [-e] ./project`."
    )
    install_example = (
        " Example usage: `unidep install .` for a single project."
        " For multiple projects: `unidep install ./project1 ./project2`."
        " The command accepts both file paths and directories containing"
        f" a {_DEP_FILES} file. Use `--editable` or"
        " `-e` to install the local packages in editable mode. See"
        f" `unidep install-all` to install all {_DEP_FILES} files in and below the"
        " current folder."
    )

    parser_install = subparsers.add_parser(
        "install",
        help=install_help,
        description=install_help + install_example,
        formatter_class=_HelpFormatter,
    )

    # Add positional argument for the file
    _add_common_args(
        parser_install,
        {
            "*files",
            "conda-executable",
            "conda-env",
            "conda-lock-file",
            "dry-run",
            "editable",
            "skip-local",
            "skip-pip",
            "skip-conda",
            "no-dependencies",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
            "no-uv",
            "verbose",
        },
    )
    install_all_help = (
        f"Install dependencies from all {_DEP_FILES}"
        " files found in the current"
        " directory or specified directory. This command first installs dependencies"
        " using Conda, then Pip, and finally the local packages."
    )
    install_all_example = (
        " Example usage: `unidep install-all` to install dependencies from all"
        f" {_DEP_FILES}"
        " files in the current directory. Use"
        " `--directory ./path/to/dir` to specify a different directory. Use"
        " `--depth` to control the depth of directory search. Add `--editable`"
        " or `-e` for installing local packages in editable mode."
    )

    parser_install_all = subparsers.add_parser(
        "install-all",
        help=install_all_help,
        description=install_all_help + install_all_example,
        formatter_class=_HelpFormatter,
    )

    # Add positional argument for the file
    _add_common_args(
        parser_install_all,
        {
            "conda-executable",
            "conda-env",
            "conda-lock-file",
            "dry-run",
            "editable",
            "depth",
            "directory",
            "skip-local",
            "skip-pip",
            "skip-conda",
            "no-dependencies",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
            "no-uv",
            "verbose",
        },
    )

    # Subparser for the 'conda-lock' command

    conda_lock_help = (
        "Generate a global `conda-lock.yml` file for a collection of"
        f" {_DEP_FILES}"
        " files. Additionally, create individual"
        f" `conda-lock.yml` files for each {_DEP_FILES} file"
        " consistent with the global lock file."
    )
    conda_lock_example = (
        " Example usage: `unidep conda-lock --directory ./projects` to generate"
        f" conda-lock files for all {_DEP_FILES}"
        " files in the `./projects`"
        " directory. Use `--only-global` to generate only the global lock file."
        " The `--check-input-hash` option can be used to avoid regenerating lock"
        " files if the input hasn't changed."
    )

    parser_lock = subparsers.add_parser(
        "conda-lock",
        help=conda_lock_help,
        description=conda_lock_help + conda_lock_example,
        formatter_class=_HelpFormatter,
    )

    parser_lock.add_argument(
        "--only-global",
        action="store_true",
        help="Only generate the global lock file",
    )
    parser_lock.add_argument(
        "--lockfile",
        type=Path,
        default="conda-lock.yml",
        help="Specify a path for the global lockfile (default: `conda-lock.yml`"
        " in current directory). Path should be relative, e.g.,"
        " `--lockfile ./locks/example.conda-lock.yml`.",
    )
    parser_lock.add_argument(
        "--check-input-hash",
        action="store_true",
        help="Check existing input hashes in lockfiles before regenerating lock files."
        " This flag is directly passed to `conda-lock`.",
    )
    _add_common_args(
        parser_lock,
        {
            "directory",
            "file-alt",
            "verbose",
            "platform",
            "depth",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
        },
    )
    _add_extra_flags(parser_lock, "conda-lock lock", "conda-lock", "--micromamba")

    # Subparser for the 'pixi' command
    pixi_help = f"Generate a `pixi.toml` file from {_DEP_FILES} files."
    pixi_example = (
        " Example usage: `unidep pixi` to generate a pixi.toml file. "
        "Use `--output` to specify a different output path. "
        "Use `--name` to set the project name. "
        "After generating, use `pixi lock` and `pixi install` directly."
    )
    parser_pixi = subparsers.add_parser(
        "pixi",
        help=pixi_help,
        description=pixi_help + pixi_example,
        formatter_class=_HelpFormatter,
    )
    parser_pixi.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path for pixi.toml (default: pixi.toml in current directory)",
    )
    parser_pixi.add_argument(
        "-n",
        "--name",
        type=str,
        default=None,
        help="Name of the project (default: current directory name)",
    )
    parser_pixi.add_argument(
        "--stdout",
        action="store_true",
        help="Output to stdout instead of a file",
    )
    parser_pixi.add_argument(
        "-c",
        "--channel",
        action="append",
        help="Conda channel to include. Can be repeated. Overrides channels"
        " declared in requirements files. If omitted, channels are read from"
        " the requirements files (defaulting to conda-forge).",
    )
    _add_common_args(
        parser_pixi,
        {
            "directory",
            "file-alt",
            "verbose",
            "platform",
            "depth",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
        },
    )

    # Subparser for the 'pip-compile' command
    pip_compile_help = (
        "Generate a fully pinned `requirements.txt` file from one or more"
        f" {_DEP_FILES}"
        " files using `pip-compile` from `pip-tools`. This"
        f" command consolidates all pip dependencies defined in the {_DEP_FILES}"
        " files and compiles them into a single `requirements.txt` file, taking"
        " into account the specific versions and dependencies of each package."
    )
    pip_compile_example = (
        " Example usage: `unidep pip-compile --directory ./projects` to generate"
        f" a `requirements.txt` file for all {_DEP_FILES}"
        " files in the"
        " `./projects` directory. Use `--output-file requirements.txt` to specify a"
        " different output file."
    )

    parser_pip_compile = subparsers.add_parser(
        "pip-compile",
        help=pip_compile_help,
        description=pip_compile_help + pip_compile_example,
        formatter_class=_HelpFormatter,
    )
    parser_pip_compile.add_argument(
        "-o",
        "--output-file",
        type=Path,
        default=None,
        help="Output file for the pip requirements, by default `requirements.txt`",
    )
    _add_common_args(
        parser_pip_compile,
        {
            "directory",
            "verbose",
            "platform",
            "depth",
            "ignore-pin",
            "skip-dependency",
            "overwrite-pin",
        },
    )
    _add_extra_flags(
        parser_pip_compile,
        "pip-compile",
        "pip-compile",
        "--generate-hashes --allow-unsafe",
    )

    # Subparser for the 'pip' and 'conda' command
    help_str = "Get the {} requirements for the current platform only."
    help_example = (
        " Example usage: `unidep {which} --file folder1"
        " --separator ' ' --platform linux-64` to extract {which} dependencies"
        " specific to the linux-64 platform. `--file` can be a file or a folder"
        f" that contains a {_DEP_FILES} file."
    )
    parser_pip = subparsers.add_parser(
        "pip",
        help=help_str.format("pip"),
        description=help_str.format("pip") + help_example.format(which="pip"),
        formatter_class=_HelpFormatter,
    )
    parser_conda = subparsers.add_parser(
        "conda",
        help=help_str.format("conda"),
        description=help_str.format("conda")
        + help_example.format(which="conda")
        + " Repeat `--file` for multiple files or `--platform` for multiple platforms.",
        formatter_class=_HelpFormatter,
    )
    for sub_parser in [parser_pip, parser_conda]:
        _add_common_args(
            sub_parser,
            {
                "verbose",
                "platform",
                "file",
                "ignore-pin",
                "skip-dependency",
                "overwrite-pin",
            },
        )
        sub_parser.add_argument(
            "--separator",
            type=str,
            default=" ",
            help="The separator between the dependencies, by default ` `",
        )

    # Subparser for the 'doctor' command
    parser_doctor = subparsers.add_parser(
        "doctor",
        help="Diagnose common Python and Conda environment issues.",
        description=(
            "Run read-only diagnostics for common Python and Conda environment "
            "issues, including stacked environments, shell startup conflicts "
            "such as stale Conda/Mamba install roots, interpreter/environment "
            "mismatches, Homebrew Python inside Conda environments, and PATH "
            "shadowing for environment tools with version context. Also check "
            "project local dependencies for uninitialized Git submodules."
        ),
        formatter_class=_HelpFormatter,
    )
    parser_doctor.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of terminal-formatted text.",
    )
    parser_doctor.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 1 when warnings are found.",
    )

    # Subparser for the 'version' command
    subparsers.add_parser(
        "version",
        help="Print version information of unidep.",
        formatter_class=_HelpFormatter,
    )
    subparsers.add_parser(
        "docs",
        help="Print the full README.md documentation.",
        formatter_class=_HelpFormatter,
    )

    args = parser.parse_args()

    if args.command is None:  # pragma: no cover
        parser.print_help()
        sys.exit(1)

    if args.command == "pip" and len(args.file) > 1:
        print("❌ `unidep pip` accepts at most one `--file`.", file=sys.stderr)
        sys.exit(1)

    if "file" in args:
        _ensure_files(args.file)

    return args


def _ensure_files(files: list[Path]) -> None:
    """Ensure that the files exist."""
    missing = []
    for i, f in enumerate(files):
        try:
            path_with_extras = parse_folder_or_filename(f)
        except FileNotFoundError:  # noqa: PERF203
            missing.append(f"`{f}`")
        else:
            files[i] = path_with_extras.path_with_extras
    if missing:
        print(f"❌ One or more files ({', '.join(missing)}) not found.")
        sys.exit(1)


def _read_docs() -> str:
    """Read the project README for `unidep docs`."""
    try:
        files = getattr(importlib_resources, "files", None)
        if files is not None:
            return (files("unidep") / "README.md").read_text(encoding="utf-8")
        return importlib_resources.read_text(  # type: ignore[attr-defined]
            "unidep",
            "README.md",
            encoding="utf-8",
        )
    except FileNotFoundError:
        readme = Path(__file__).resolve().parent.parent / "README.md"
        if readme.is_file():
            return readme.read_text(encoding="utf-8")

    msg = "Could not find README.md for `unidep docs`."
    raise FileNotFoundError(msg)


def _docs_command() -> None:
    """Print the full README.md documentation."""
    print(_read_docs(), end="")


def _get_conda_executable(which: CondaExecutable) -> str | None:
    if shutil.which(which):
        return which  # Found in PATH so return the name
    # e.g., micromamba might be a bash function, check env var in that case
    env_var = "CONDA_EXE" if which == "conda" else "MAMBA_EXE"
    exe = os.environ.get(env_var, None)
    if exe is None:  # pragma: no cover
        return None
    if Path(exe).name != which:  # pragma: no cover
        return None
    return exe


def _identify_conda_executable() -> CondaExecutable:  # pragma: no cover
    """Identify the conda executable to use.

    This function checks for micromamba, mamba, and conda in that order.
    """
    if _get_conda_executable("micromamba") is not None:
        return "micromamba"
    if _get_conda_executable("mamba") is not None:
        return "mamba"
    if _get_conda_executable("conda") is not None:
        return "conda"
    msg = "Could not identify conda executable."
    raise RuntimeError(msg)


def _maybe_conda_executable() -> CondaExecutable | None:
    try:
        return _identify_conda_executable()
    except RuntimeError:  # pragma: no cover
        return None


def _format_inline_conda_package(package: str) -> str:
    pkg = parse_package_str(package)
    if pkg.pin is None:
        return pkg.name
    return f'{pkg.name}"{pkg.pin.strip()}"'


def _maybe_exe(conda_executable: CondaExecutable) -> str:
    """Add .exe on Windows."""
    if os.name == "nt":  # pragma: no cover
        if conda_executable in ("micromamba", "mamba") and os.environ.get("MAMBA_EXE"):
            return os.path.normpath(os.environ["MAMBA_EXE"])
        if os.environ.get("CONDA_EXE"):
            return os.path.normpath(os.environ["CONDA_EXE"])

        executables = [f"{conda_executable}.exe", conda_executable]
        for exe in executables:
            path = shutil.which(exe)
            if path is not None:
                return os.path.normpath(path)

        print(
            "🔍 Going to search in different common paths"
            f" because `{conda_executable}` was not found in PATH.",
        )
        return os.path.normpath(_find_windows_path(conda_executable))
    executable = _get_conda_executable(conda_executable)
    if executable is None:
        print(f"❌ Conda executable `{conda_executable}` not found.", file=sys.stderr)
        sys.exit(1)
    return executable


def _capitalize_dir(path: str, *, capitalize: bool = True, index: int = -1) -> str:
    """Capitalize or lowercase a directory in a path, on Windows only."""
    sep = "\\"
    parts = path.split(sep)
    if capitalize:
        parts[index] = parts[index].capitalize()
    else:
        parts[index] = parts[index].lower()
    return sep.join(parts)


@functools.lru_cache(1)
def _find_windows_path(conda_executable: CondaExecutable) -> str:
    """Find the path to the conda executable on Windows."""
    searched = []
    conda_roots = [
        r"%USERPROFILE%\Anaconda3",  # https://stackoverflow.com/a/58211115
        r"%USERPROFILE%\Miniconda3",  # https://stackoverflow.com/a/76545804
        r"C:\Anaconda3",  # https://stackoverflow.com/a/44597801
        r"C:\Miniconda3",  # https://stackoverflow.com/a/53685910
        r"C:\ProgramData\Anaconda3",  # https://stackoverflow.com/a/58211115
        r"C:\ProgramData\Miniconda3",  # https://stackoverflow.com/a/51003321
    ]
    if conda_executable == "mamba":
        conda_roots = [
            r"C:\ProgramData\mambaforge",  # https://github.com/mamba-org/mamba/issues/1756#issuecomment-1517284831
            r"%USERPROFILE%\AppData\Local\mambaforge",  # https://stackoverflow.com/a/75612393
            # First try native mamba locations, then Conda locations (in
            # case `conda install mamba` was used)
            *conda_roots,
        ]
    if conda_executable == "micromamba":
        conda_roots = [
            # Default installation directory based on the installation script
            # https://raw.githubusercontent.com/mamba-org/micromamba-releases/main/install.ps1
            r"%LOCALAPPDATA%\micromamba",
        ]

    extensions = (".exe", "", ".bat")
    subs = ("condabin\\", "Scripts\\", "")  # The "" is for micromamba
    for root, sub, ext, cap in itertools.product(
        conda_roots,
        subs,
        extensions,
        (True, False),
    ):
        # @sbalk reported that his `anaconda3` folder is lowercase
        path = rf"{_capitalize_dir(root, capitalize=cap)}\{sub}{conda_executable}{ext}"
        path = os.path.expandvars(path)
        searched.append(path)
        if os.path.exists(path):  # noqa: PTH110
            return path
    msg = f"Could not find {conda_executable}."
    searched_str = "\n👉 ".join(searched)
    msg = f"Could not find {conda_executable}. Searched in:\n👉 {searched_str}"
    raise FileNotFoundError(msg)


def _conda_cli_command_json(
    conda_executable: CondaExecutable,
    *args: str,
) -> dict[str, list[str]]:
    """Run a conda command and return the JSON output."""
    try:
        result = subprocess.run(
            [_maybe_exe(conda_executable), *args, "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)
    except subprocess.CalledProcessError as e:  # pragma: no cover
        print(f"Error occurred: {e}")
        raise
    except json.JSONDecodeError as e:  # pragma: no cover
        print(f"Failed to parse JSON: {e}")
        raise


@functools.cache
def _conda_env_list(conda_executable: CondaExecutable) -> list[str]:
    """Get a list of conda environments."""
    return _conda_cli_command_json(conda_executable, "env", "list")["envs"]


@functools.cache
def _conda_info(conda_executable: CondaExecutable) -> dict:
    return _conda_cli_command_json(conda_executable, "info")


def _conda_root_prefix(conda_executable: CondaExecutable) -> Path:  # pragma: no cover
    """Get the root prefix of the conda installation."""
    if os.environ.get("MAMBA_ROOT_PREFIX"):
        return Path(os.environ["MAMBA_ROOT_PREFIX"])
    if os.environ.get("CONDA_ROOT"):
        return Path(os.environ["CONDA_ROOT"])
    info_dict = _conda_info(conda_executable)
    if conda_executable in ("conda", "mamba"):
        prefix = info_dict.get("root_prefix") or info_dict["conda_prefix"]
    else:
        assert conda_executable == "micromamba"
        prefix = info_dict["base environment"]
    return Path(prefix)


def _conda_env_dirs(
    conda_executable: CondaExecutable,
) -> list[Path]:  # pragma: no cover
    """Get a list of conda environment directories."""
    info_dict = _conda_info(conda_executable)
    if conda_executable in ("conda", "mamba"):
        envs_dirs = info_dict["envs_dirs"]
    else:
        assert conda_executable == "micromamba"
        envs_dirs = info_dict["envs directories"]
    return [Path(d) for d in envs_dirs]


def _conda_env_name_to_prefix(
    conda_executable: CondaExecutable,
    conda_env_name: str,
    *,
    raise_if_not_found: bool = True,
) -> Path | None:  # pragma: no cover
    """Get the prefix of a conda environment."""
    # Based on `conda.base.context.locate_prefix_by_name`
    # https://github.com/conda/conda/blob/72fe69dac8b2fef351c511c813493fef17f295e1/conda/base/context.py#L1976-L1977
    root_prefix = _conda_root_prefix(conda_executable)
    if conda_env_name in ("base", "root"):
        return root_prefix

    for envs_dir in _conda_env_dirs(conda_executable):
        prefix = envs_dir / conda_env_name
        if prefix.exists():
            return prefix
    if not raise_if_not_found:
        return None
    envs = _conda_env_list(conda_executable)
    envs_str = "\n👉 ".join(envs)
    msg = (
        f"Could not find conda prefix with name `{conda_env_name}`."
        f" Available prefixes:\n👉 {envs_str}"
    )
    raise ValueError(msg)


def _maybe_create_conda_env_args(
    conda_executable: CondaExecutable,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
    *,
    dry_run: bool = False,
) -> list[str]:
    if not conda_env_name and not conda_env_prefix:
        return []
    conda_env_args = []
    if conda_env_name:
        conda_env_args = ["--name", conda_env_name]
        prefix = _conda_env_name_to_prefix(
            conda_executable,
            conda_env_name,
            raise_if_not_found=False,
        )
        if prefix is None:
            _create_conda_environment(
                conda_executable,
                *conda_env_args,
                dry_run=dry_run,
            )
    elif conda_env_prefix:
        conda_env_args = ["--prefix", str(conda_env_prefix)]
        if not conda_env_prefix.exists():
            _create_conda_environment(
                conda_executable,
                *conda_env_args,
                dry_run=dry_run,
            )
    return conda_env_args


def _create_conda_environment(
    conda_executable: CondaExecutable,
    *args: str,
    dry_run: bool = False,
) -> None:
    """Create an empty conda environment."""
    conda_command = [_maybe_exe(conda_executable), "create", "--yes", *args]
    print_phase("Creating empty conda environment")
    print_command(
        "Creating empty conda environment",
        " ".join(conda_command),
    )
    if not dry_run:
        subprocess.run(conda_command, check=True)


def _python_executable(
    conda_executable: CondaExecutable | None,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
    *,
    dry_run: bool = False,
) -> str:
    """Get the Python executable to use for a conda environment."""
    if conda_env_name:
        if conda_executable is None and not dry_run:
            print(
                "❌ A conda executable is required to look up an environment by name.",
                file=sys.stderr,
            )
            sys.exit(1)
        if dry_run:
            conda_env_prefix = Path(f"<conda-env:{conda_env_name}>")
        else:
            assert conda_executable is not None
            conda_env_prefix = _conda_env_name_to_prefix(
                conda_executable,
                conda_env_name,
            )
            assert conda_env_prefix is not None
    elif conda_env_prefix is None:
        return sys.executable
    if platform.system() == "Windows":  # pragma: no cover
        python_executable = conda_env_prefix / "python.exe"
    else:
        python_executable = conda_env_prefix / "bin" / "python"
    if not dry_run and not python_executable.exists():
        print(
            f"❌ Python executable not found at `{python_executable}`.",
            file=sys.stderr,
        )
        sys.exit(1)
    return str(python_executable)


def _use_uv(no_uv: bool) -> bool:  # noqa: FBT001
    """Check if the user wants to use the `uv` package."""
    if no_uv:
        return False
    return shutil.which("uv") is not None


def _run_pip_install(
    installer: Sequence[str],
    arguments: Sequence[str],
    *,
    index_args: PipIndexArguments,
    label: str,
    dry_run: bool,
) -> None:
    display_command = [*installer, *index_args.display, *arguments]
    print_phase(label)
    print_command(label, format_command_for_display(display_command))
    if dry_run:
        return
    try:
        subprocess.run([*installer, *index_args.installer, *arguments], check=True)
    except subprocess.CalledProcessError as exc:
        exc.cmd = redact_command_for_exception(display_command)
        raise


def _pip_install_local_arguments(
    folders: Sequence[str | Path],
    *,
    editable: bool,
) -> list[str]:
    args: list[str] = []
    for folder in sorted(folders):
        if not os.path.isabs(folder):  # noqa: PTH117
            relative_prefix = ".\\" if os.name == "nt" else "./"
            folder = f"{relative_prefix}{folder}"  # noqa: PLW2901

        if (
            editable
            and not str(folder).endswith(".whl")
            and not str(folder).endswith(".zip")
        ):
            args.extend(["-e", str(folder)])
        else:
            args.append(str(folder))
    return args


def _pip_install_local(
    *folders: str | Path,
    editable: bool,
    dry_run: bool,
    python_executable: str,
    conda_run: list[str],
    no_uv: bool,
    index_args: PipIndexArguments,
    flags: list[str] | None = None,
) -> None:
    if _use_uv(no_uv):
        installer = [*conda_run, "uv", "pip", "install", "--python", python_executable]
    else:
        installer = [*conda_run, python_executable, "-m", "pip", "install"]
    arguments = [
        *(flags or []),
        *_pip_install_local_arguments(folders, editable=editable),
    ]
    _run_pip_install(
        installer,
        arguments,
        index_args=index_args,
        label="Installing project",
        dry_run=dry_run,
    )


def _collect_installable_local_paths(
    paths_with_extras: Sequence[PathWithExtras],
    *,
    verbose: bool,
) -> InstallableLocalPaths:
    installable: list[Path] = []
    for file in paths_with_extras:
        if is_pip_installable(file.path.parent):
            installable.append(file.path.parent)
        else:  # pragma: no cover
            print(
                f"⚠️  Project {file.path.parent} is not pip installable. "
                "Could not find setup.py or [build-system] in pyproject.toml.",
            )

    local_dependencies = parse_local_dependencies(
        *[p.path_with_extras for p in paths_with_extras],
        check_pip_installable=True,
        verbose=verbose,
    )
    names = {k.name: [dep.name for dep in v] for k, v in local_dependencies.items()}
    print(f"📝 Found local dependencies: {names}\n")

    installable_set = {p.resolve() for p in installable}
    local_dependency_installable: list[Path] = []
    local_dependency_installable_set: set[Path] = set()
    for deps in local_dependencies.values():
        for dep in deps:
            resolved_dep = dep.resolve()
            if resolved_dep not in local_dependency_installable_set:
                local_dependency_installable_set.add(resolved_dep)
                local_dependency_installable.append(dep)
            if resolved_dep in installable_set:
                continue
            installable_set.add(resolved_dep)
            installable.append(dep)

    return InstallableLocalPaths(
        all_paths=installable,
        dependency_paths=local_dependency_installable,
    )


def _conda_dependencies_with_required_pip(
    conda_dependencies: Sequence[str | dict[str, str]],
    *,
    has_pip_dependencies: bool,
    has_local_install_targets: bool,
    skip_conda: bool,
    conda_executable: CondaExecutable | None,
) -> list[str]:
    dependencies = cast("list[str]", list(conda_dependencies))
    needs_pip = has_pip_dependencies or has_local_install_targets
    if needs_pip and not skip_conda and conda_executable:
        has_pip = any(
            isinstance(pkg, str) and parse_package_str(pkg).name == "pip"
            for pkg in dependencies
        )
        if not has_pip:
            dependencies.append("pip")
    return dependencies


def _locked_version_satisfies(versions: set[str], required: Spec) -> bool:
    pin = required.pin or ""
    if required.which == "pip":
        pin, _ = split_pip_marker(pin)
    if not pin:
        return True

    tokens = [token.strip() for token in pin.split(",")]
    if required.which == "conda":
        # Only compare within the subset where Conda and PEP 440 agree.
        if not all(_CONDA_NUMERIC_PIN.fullmatch(token) for token in tokens):
            return False
        versions = {v for v in versions if _CONDA_NUMERIC_VERSION.fullmatch(v)}
    else:
        tokens = [
            f"={token}"
            if token.startswith("=") and not token.startswith("==")
            else token
            for token in tokens
        ]
    try:
        specifiers = SpecifierSet(",".join(tokens))
    except InvalidSpecifier:
        return False
    for version in versions:
        with suppress(InvalidVersion):
            if specifiers.contains(Version(version), prereleases=True):
                return True
    return False


def plan_lock_repair(
    entries: list[DependencyEntry],
    platform: Platform,
    exclusions: LockExclusions | None,
    *,
    skip_pip: bool,
    skip_conda: bool,
) -> tuple[list[str], list[str]]:
    """Plan repairs from active source winners, not from lock metadata alone."""
    if exclusions is None or not exclusions.skipped or (skip_pip and skip_conda):
        return [], []

    def is_locked(spec: Spec, required: Spec) -> bool:
        versions = exclusions.locked.get(
            (spec.which, dependency_name_key(spec.name, spec.which)),
        )
        return bool(versions and _locked_version_satisfies(versions, required))

    allowlist = dependency_name_keys(exclusions.skipped)
    pip_specs = []
    conda_names = []
    selected = select_conda_like_requirements(entries, [platform])
    for candidate in selected.get(platform, []):
        spec = candidate.spec
        if (spec.which, candidate.normalized_name) not in allowlist:
            continue
        if not any(req.extras for req in candidate.requirements) and (
            is_locked(spec, spec)
            or any(
                (alt := req.alternative) is not None
                and platform in (alt.platforms() or [platform])
                and is_locked(alt, spec)
                for req in candidate.requirements
            )
        ):
            continue
        if spec.which == "pip" and not skip_pip:
            pip_specs.append(format_pip_requirement(spec.name_with_pin(is_pip=True)))
        elif spec.which == "conda" and not skip_conda:
            conda_names.append(spec.name)
    return pip_specs, conda_names


def _install_command(  # noqa: PLR0912, PLR0915
    *files: Path,
    conda_executable: CondaExecutable | None,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
    conda_lock_file: Path | None,
    dry_run: bool,
    editable: bool,
    skip_local: bool = False,
    skip_pip: bool = False,
    skip_conda: bool = False,
    no_dependencies: bool = False,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
    skip_dependencies: list[str] | None = None,
    no_uv: bool = True,
    verbose: bool = False,
) -> None:
    """Install the dependencies of a single `requirements.yaml` or `pyproject.toml` file."""  # noqa: E501
    start_time = time.time()
    paths_with_extras = [parse_folder_or_filename(f) for f in files]
    requirements = parse_requirements(
        *[f.path for f in paths_with_extras],
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
        extras=[f.extras for f in paths_with_extras],
    )
    target = identify_current_platform()
    env_entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )
    if not conda_executable:  # None or empty string
        conda_executable = _maybe_conda_executable()
    if conda_lock_file:
        if conda_executable is None:
            print(
                "❌ A conda executable is required with `--conda-lock-file`.",
                file=sys.stderr,
            )
            sys.exit(1)
        pip_specs, unsupported = plan_lock_repair(
            env_entries,
            target,
            read_lock_exclusions(conda_lock_file, target),
            skip_pip=skip_pip or no_dependencies,
            skip_conda=skip_conda or no_dependencies,
        )
        if unsupported:
            msg = (
                f"Partial lock does not satisfy Conda dependencies on {target}: "
                f"{', '.join(unsupported)}. Regenerate the lock without those "
                "exclusions or pass `--skip-conda` or `--skip-dependency NAME`."
            )
            raise PartialLockError(msg)
        conda_specs: list[str | dict[str, str]] = []
        skip_conda = True
    else:
        env_spec = create_conda_env_specification(
            env_entries,
            requirements.channels,
            platforms=[target],
        )
        pip_specs = [] if skip_pip or no_dependencies else env_spec.pip
        conda_specs = env_spec.conda
        skip_conda = skip_conda or no_dependencies

    if skip_local:
        local_paths = InstallableLocalPaths(all_paths=[], dependency_paths=[])
    else:
        local_paths = _collect_installable_local_paths(
            paths_with_extras,
            verbose=verbose,
        )
    install_pip_dependencies = bool(pip_specs)
    needs_python = install_pip_dependencies or bool(local_paths.all_paths)
    index_args = prepare_pip_index_arguments(
        requirements.pip_indices if needs_python else (),
        dry_run=dry_run,
    )
    if conda_lock_file:
        assert conda_executable is not None
        _create_env_from_lock(
            conda_lock_file,
            conda_executable,
            conda_env_name=conda_env_name,
            conda_env_prefix=conda_env_prefix,
            dry_run=dry_run,
            verbose=verbose,
        )

    conda_dependencies = _conda_dependencies_with_required_pip(
        conda_specs,
        has_pip_dependencies=install_pip_dependencies,
        has_local_install_targets=bool(local_paths.all_paths),
        skip_conda=skip_conda,
        conda_executable=conda_executable,
    )

    if conda_dependencies and not skip_conda:
        if conda_executable is None:
            print(
                "❌ A conda executable is required to install conda dependencies."
                " Use `--skip-conda` to skip them.",
                file=sys.stderr,
            )
            sys.exit(1)
        channel_args = ["--override-channels"] if requirements.channels else []
        for channel in requirements.channels:
            channel_args.extend(["--channel", channel])
        conda_env_args = _maybe_create_conda_env_args(
            conda_executable,
            conda_env_name,
            conda_env_prefix,
            dry_run=dry_run,
        )
        conda_command = [
            _maybe_exe(conda_executable),
            "install",
            "--yes",
            *channel_args,
            *conda_env_args,
        ]
        # When running the command in terminal, we need to wrap the pin in quotes
        # so what we print is what the user would type (copy-paste).
        to_print = [_format_inline_conda_package(pkg) for pkg in conda_dependencies]
        conda_command_str = " ".join((*conda_command, *to_print))
        print_phase("Installing conda dependencies")
        print_command(
            "Installing conda dependencies",
            conda_command_str,
        )
        if not dry_run:  # pragma: no cover
            subprocess.run((*conda_command, *conda_dependencies), check=True)
    if needs_python:
        python_executable = _python_executable(
            conda_executable,
            conda_env_name,
            conda_env_prefix,
            dry_run=dry_run,
        )
        conda_run = _maybe_conda_run(conda_executable, conda_env_name, conda_env_prefix)

    if install_pip_dependencies:
        use_uv = _use_uv(no_uv)
        # uv resolves the whole command up front. Local dependencies must be
        # direct requirements here; the later --no-deps editable install is too
        # late to satisfy transitive requirements from private index packages.
        local_dependency_args = _pip_install_local_arguments(
            local_paths.dependency_paths if use_uv and editable else [],
            editable=True,
        )
        if use_uv:
            installer = [
                *conda_run,
                "uv",
                "pip",
                "install",
                "--python",
                python_executable,
            ]
        else:
            installer = [*conda_run, python_executable, "-m", "pip", "install"]
        _run_pip_install(
            installer,
            [*local_dependency_args, *pip_specs],
            index_args=index_args,
            label="Installing pip dependencies",
            dry_run=dry_run,
        )

    if local_paths.all_paths:
        pip_flags = ["--no-deps"]  # we just ran pip/conda install, so skip
        if verbose:
            pip_flags.append("--verbose")
        _pip_install_local(
            *sorted(local_paths.all_paths),
            editable=editable,
            dry_run=dry_run,
            python_executable=python_executable,
            flags=pip_flags,
            no_uv=no_uv,
            index_args=index_args,
            conda_run=conda_run,
        )

    if not dry_run:  # pragma: no cover
        total_time = time.time() - start_time
        msg = f"✅ All dependencies installed successfully in {total_time:.2f} seconds."
        print(msg)


def _install_all_command(
    *,
    conda_executable: CondaExecutable | None,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
    conda_lock_file: Path | None,
    dry_run: bool,
    editable: bool,
    depth: int,
    directory: Path,
    skip_local: bool = False,
    skip_pip: bool = False,
    skip_conda: bool = False,
    no_dependencies: bool = False,
    ignore_pins: list[str] | None = None,
    overwrite_pins: list[str] | None = None,
    skip_dependencies: list[str] | None = None,
    no_uv: bool = True,
    verbose: bool = False,
) -> None:  # pragma: no cover
    found_files = find_requirements_files(
        directory,
        depth,
        verbose=verbose,
    )
    if not found_files:
        print(f"❌ No {_DEP_FILES} files found in {directory}")
        sys.exit(1)
    _install_command(
        *found_files,
        conda_executable=conda_executable,
        conda_env_name=conda_env_name,
        conda_env_prefix=conda_env_prefix,
        conda_lock_file=conda_lock_file,
        dry_run=dry_run,
        editable=editable,
        skip_local=skip_local,
        skip_pip=skip_pip,
        skip_conda=skip_conda,
        no_dependencies=no_dependencies,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        no_uv=no_uv,
        verbose=verbose,
    )


def _maybe_conda_run(
    conda_executable: CondaExecutable | None,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
) -> list[str]:
    if not conda_executable:  # None or empty string
        return []
    if conda_env_name is None and conda_env_prefix is None:
        exe = Path(sys.executable)
        conda_prefix = exe.parent if os.name == "nt" else exe.parent.parent
        if active_prefix := os.getenv("CONDA_PREFIX"):
            in_conda_env = conda_prefix.resolve() == Path(active_prefix).resolve()
        elif mamba_root := os.getenv("MAMBA_ROOT_PREFIX"):
            in_conda_env = (
                conda_prefix / "conda-meta"
            ).is_dir() or conda_prefix.resolve() == Path(mamba_root).resolve()
        else:
            in_conda_env = False
        if not in_conda_env:
            return []
        env_args = ["--prefix", str(conda_prefix)]
    elif conda_env_name:
        env_args = ["--name", conda_env_name]
    elif conda_env_prefix:
        env_args = ["--prefix", str(conda_env_prefix)]
    return [_maybe_exe(conda_executable), "run", *env_args]


def _create_env_from_lock(  # noqa: PLR0912
    conda_lock_file: Path,
    conda_executable: CondaExecutable,
    conda_env_name: str | None,
    conda_env_prefix: Path | None,
    *,
    dry_run: bool,
    verbose: bool,
) -> None:
    if conda_env_name is None and conda_env_prefix is None:
        print(
            "❌ Please provide either `--conda-env-name` or"
            " `--conda-env-prefix` when using `--conda-lock-file`.",
        )
        sys.exit(1)
    elif conda_env_name:
        env_args = ["--name", conda_env_name]
    elif conda_env_prefix:
        env_args = ["--prefix", str(conda_env_prefix)]

    if conda_executable == "micromamba":
        create_cmd = [
            _maybe_exe(conda_executable),
            "create",
            "-f",
            str(conda_lock_file),
            "--yes",
            *env_args,
        ]
        if verbose:
            create_cmd.append("--verbose")
    else:  # conda or mamba
        if not dry_run:
            _verify_conda_lock_installed()
        create_cmd = ["conda-lock", "install", *env_args]

        if conda_executable == "mamba":
            create_cmd.append("--mamba")
        elif conda_executable == "conda":
            create_cmd.extend(["--conda", "conda"])

        create_cmd.append(str(conda_lock_file))

        if verbose:
            create_cmd.append("--log-level=DEBUG")
    create_cmd_str = " ".join(map(str, create_cmd))
    env_identifier = (
        f"'{conda_env_name}'" if conda_env_name else f"at '{conda_env_prefix}'"
    )
    label = f"Creating conda environment {env_identifier}"

    if not dry_run:  # pragma: no cover
        try:
            print_phase(label)
            print_command(label, create_cmd_str, blank_after=False)
            subprocess.run(create_cmd, check=True)
            if verbose:
                print(f"✅ Environment {env_identifier} created successfully.")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to create environment: {e}")
            sys.exit(1)
    else:
        print_command(label, create_cmd_str, blank_after=False)
        print("🏁 Dry run completed. No environment was created.")


def _verify_conda_lock_installed() -> None:
    """Verify that conda-lock is installed and accessible."""
    if shutil.which("conda-lock") is None:
        print(
            "❌ conda-lock is not installed or not found in PATH.\n"
            "Please install it with one of the following commands:\n"
            "  pip install conda-lock\n"
            "  conda install conda-lock -c conda-forge\n"
            "  mamba install conda-lock -c conda-forge",
        )
        sys.exit(1)

    try:
        # Check if conda-lock is working correctly
        subprocess.run(
            ["conda-lock", "--version"],  # noqa: S607
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        print(
            "❌ conda-lock is installed but not working correctly.\n"
            "Please try reinstalling it with one of the following commands:\n"
            "  `pip install --force-reinstall conda-lock`\n"
            "  `conda install --force-reinstall conda-lock -c conda-forge`\n"
            "  `mamba install --force-reinstall conda-lock -c conda-forge`\n"
            "  `pipx install --force-reinstall conda-lock`",
        )
        sys.exit(1)

    # If we get here, conda-lock is installed and working


def _merge_command(
    *,
    depth: int,
    directory: Path,
    files: list[Path] | None,
    name: str,
    output: Path | None,
    stdout: bool,
    selector: Literal["sel", "comment"],
    platforms: list[Platform],
    ignore_pins: list[str],
    skip_dependencies: list[str],
    overwrite_pins: list[str],
    verbose: bool,
    optional_dependencies: list[str] | None = None,
    all_optional_dependencies: bool = False,
    validate_pip_indices: bool = False,
) -> None:  # pragma: no cover
    # When using stdout, suppress verbose output
    verbose = verbose and not stdout
    if output is None:
        output = Path("environment.yaml")

    if files:  # ignores depth and directory!
        found_files = files
    else:
        found_files = find_requirements_files(
            directory,
            depth,
            verbose=verbose,
        )
        if not found_files:
            print(f"❌ No {_DEP_FILES} files found in {directory}")
            sys.exit(1)

    extras = _merge_optional_dependency_extras(
        found_files=found_files,
        optional_dependencies=optional_dependencies or [],
        all_optional_dependencies=all_optional_dependencies,
    )
    requirements = parse_requirements(
        *found_files,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
        extras=extras,
    )
    env_entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )
    platforms = resolve_platforms(
        requested_platforms=platforms,
        declared_platforms=requirements.platforms,
        selector_platforms=_collect_selected_conda_like_platforms(env_entries),
    )
    env_spec = create_conda_env_specification(
        env_entries,
        requirements.channels,
        requirements.pip_indices,
        platforms,
        selector=selector,
    )
    if validate_pip_indices and env_spec.pip:
        _validate_pip_indices_env_vars(env_spec.pip_indices)
    output_file = None if stdout else output
    write_conda_environment_file(env_spec, output_file, name, verbose=verbose)
    if output_file:
        found_files_str = ", ".join(f"`{f}`" for f in found_files)
        print(
            f"✅ Generated environment file at `{output_file}` from {found_files_str}",
        )


def _pixi_command(
    *,
    depth: int,
    directory: Path,
    files: list[Path] | None,
    name: str | None,
    output: Path | None,
    stdout: bool,
    channels: list[str] | None,
    platforms: list[Platform] | None,
    ignore_pins: list[str],
    skip_dependencies: list[str],
    overwrite_pins: list[str],
    verbose: bool,
) -> None:  # pragma: no cover
    """Generate a pixi.toml file from requirements files."""
    # When using stdout, suppress verbose output
    verbose = verbose and not stdout
    if output is None:
        output = Path("pixi.toml")

    if files:  # ignores depth and directory!
        found_files = files
    else:
        found_files = find_requirements_files(
            directory,
            depth,
            verbose=verbose,
        )
        if not found_files:
            print(f"❌ No {_DEP_FILES} files found in {directory}")
            sys.exit(1)

    output_file = None if stdout else output
    generate_pixi_toml(
        *found_files,
        project_name=name,
        channels=channels,
        platforms=platforms,
        output_file=output_file,
        verbose=verbose,
        ignore_pins=ignore_pins,
        skip_dependencies=skip_dependencies,
        overwrite_pins=overwrite_pins,
    )

    if output_file:
        found_files_str = ", ".join(f"`{f}`" for f in found_files)
        print(f"✅ Generated `{output_file}` from {found_files_str}")
        print("   Run `pixi install` to install dependencies.")


def _pip_compile_command(
    *,
    depth: int,
    directory: Path,
    platform: Platform,
    ignore_pins: list[str],
    skip_dependencies: list[str],
    overwrite_pins: list[str],
    verbose: bool,
    extra_flags: list[str],
    output_file: Path | None = None,
) -> None:
    if extra_flags and extra_flags[0] != "--":
        print(
            "❌ Separate extra flags with `--` for `unidep pip-compile`.",
            file=sys.stderr,
        )
        sys.exit(1)

    if importlib.util.find_spec("piptools") is None:  # pragma: no cover
        print(
            "❌ Could not import `pip-tools` module."
            " Please install it with `pip install pip-tools`.",
        )
        sys.exit(1)

    found_files = find_requirements_files(
        directory,
        depth,
        verbose=verbose,
    )

    requirements = parse_requirements(
        *found_files,
        ignore_pins=ignore_pins,
        overwrite_pins=overwrite_pins,
        skip_dependencies=skip_dependencies,
        verbose=verbose,
    )
    pip_entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )
    python_deps = filter_python_dependencies(pip_entries, [platform])
    requirements_in = directory / "requirements.in"
    with requirements_in.open("w") as f:
        f.write("\n".join(python_deps))
    print("✅ Generated `requirements.in` file.")
    if extra_flags:
        extra_flags = extra_flags[1:]
        if verbose:
            print(f"📝 Extra flags for `pip-compile`: {extra_flags}")

    if output_file is None:
        output_file = directory / "requirements.txt"

    cmd = [
        "pip-compile",
        "--output-file",
        str(output_file),
        *extra_flags,
        str(requirements_in),
    ]
    print(f"🔒 Locking dependencies with `{' '.join(cmd)}`\n")
    subprocess.run(cmd, check=True)
    if output_file.exists():  # pragma: no cover
        # might not exist in tests
        add_comment_to_file(output_file)
    print(f"✅ Generated `{output_file}`.")


def _check_conda_prefix() -> None:
    """Check if sys.executable is in the $CONDA_PREFIX."""
    if "CONDA_PREFIX" not in os.environ:
        return
    conda_prefix = Path(os.environ["CONDA_PREFIX"])
    python_executable = Path(sys.executable)
    prefix = os.path.normcase(os.fspath(conda_prefix.expanduser().absolute()))
    executable = os.path.normcase(os.fspath(python_executable.expanduser().absolute()))
    try:
        python_is_inside_prefix = os.path.commonpath([prefix, executable]) == prefix
    except ValueError:
        python_is_inside_prefix = False
    if python_is_inside_prefix:
        return
    msg = (
        "UniDep should be run from the current Conda environment for correct"
        " operation. However, it's currently running with the Python interpreter"
        f" at `{sys.executable}`, which is not in the active Conda environment"
        f" (`{conda_prefix}`). Please install and run UniDep in the current"
        " Conda environment to avoid any issues, or provide the `--conda-env-name`"
        " or `--conda-env-prefix` option to specify the Conda environment to use."
    )
    warn(msg, stacklevel=2)
    sys.exit(1)


def _print_versions() -> None:  # pragma: no cover
    """Print version information."""
    path = Path(__file__).parent
    txt = [
        f"unidep version: {__version__}",
        f"unidep location: {path}",
        f"Python version: {sys.version}",
        f"Python executable: {sys.executable}",
    ]
    extra_packages = [
        "rich_argparse",
        "rich",
        "conda_lock",
        "pydantic",
        "pip_tools",
        "conda_package_handling",
        "ruamel.yaml",
        "packaging",
        "tomli",
    ]
    for package in extra_packages:
        version = get_package_version(package)
        if version is not None:
            txt.append(f"{package} version: {version}")

    if importlib.util.find_spec("rich") is not None:
        _print_with_rich(txt)
    else:
        print("\n".join(txt))


def _print_with_rich(data: list) -> None:
    """Print data as a table using rich, if it's installed."""
    console_cls = rich_class("rich.console", "Console")
    table_cls = rich_class("rich.table", "Table")
    if console_cls is None or table_cls is None:
        print("\n".join(data))
        return

    console = console_cls()
    table = table_cls(show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")
    for line in data:
        prop, value = line.split(":", 1)
        table.add_row(prop, value.strip())
    console.print(table)


def _pip_subcommand(
    *,
    file: list[Path],
    platforms: list[Platform],
    verbose: bool,
    ignore_pins: list[str] | None,
    skip_dependencies: list[str] | None,
    overwrite_pins: list[str] | None,
    separator: str,
) -> str:  # pragma: no cover
    platforms = platforms or [identify_current_platform()]
    path = file[0] if file else Path()
    deps = get_python_dependencies(
        path,
        platforms=platforms,
        verbose=verbose,
        ignore_pins=ignore_pins,
        skip_dependencies=skip_dependencies,
        overwrite_pins=overwrite_pins,
        include_local_dependencies=True,
    )
    pip_dependencies = deps.dependencies
    for extra in parse_folder_or_filename(path).extras:
        pip_dependencies.extend(deps.extras[extra])
    return escape_unicode(separator).join(pip_dependencies)


def _main() -> None:  # noqa: PLR0912
    """Main entry point for the command-line tool."""
    args = _parse_args()

    if (
        args.command in ("install", "install-all")
        and not args.skip_conda
        and not args.dry_run
        and args.conda_env_name is None
        and args.conda_env_prefix is None
    ):
        _check_conda_prefix()

    if args.command == "merge":  # pragma: no cover
        _merge_command(
            depth=args.depth,
            directory=args.directory,
            files=None,
            name=args.name,
            output=args.output,
            stdout=args.stdout,
            selector=args.selector,
            platforms=args.platform,
            optional_dependencies=args.optional_dependencies,
            all_optional_dependencies=args.all_optional_dependencies,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            verbose=args.verbose,
        )
    elif args.command == "pip":  # pragma: no cover
        print(
            _pip_subcommand(
                file=args.file,
                platforms=args.platform,
                verbose=args.verbose,
                ignore_pins=args.ignore_pin,
                skip_dependencies=args.skip_dependency,
                overwrite_pins=args.overwrite_pin,
                separator=args.separator,
            ),
        )
    elif args.command == "conda":  # pragma: no cover
        platforms = args.platform or [identify_current_platform()]
        files = args.file or [Path()]
        requirements = parse_requirements(
            *files,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            verbose=args.verbose,
        )
        env_entries = _flatten_selected_dependency_entries(
            requirements.dependency_entries,
            requirements.optional_dependency_entries,
        )
        env_spec = create_conda_env_specification(
            env_entries,
            requirements.channels,
            requirements.pip_indices,
            platforms=platforms,
        )

        if any(parse_folder_or_filename(f).extras for f in files):
            msg = "🚧 The `conda` command currently does not support extras."
            print(msg)
            sys.exit(1)

        conda_deps = (
            dep
            if isinstance(dep, str)
            else " ".join(f"{sel}: {pkg}" for sel, pkg in dep.items())
            for dep in env_spec.conda
        )
        print(escape_unicode(args.separator).join(conda_deps))
    elif args.command == "install":
        _install_command(
            *(args.files or [Path()]),
            conda_executable=args.conda_executable,
            conda_env_name=args.conda_env_name,
            conda_env_prefix=args.conda_env_prefix,
            conda_lock_file=args.conda_lock_file,
            dry_run=args.dry_run,
            editable=args.editable,
            skip_local=args.skip_local,
            skip_pip=args.skip_pip,
            skip_conda=args.skip_conda,
            no_dependencies=args.no_dependencies,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            no_uv=args.no_uv,
            verbose=args.verbose,
        )
    elif args.command == "install-all":
        _install_all_command(
            conda_executable=args.conda_executable,
            conda_env_name=args.conda_env_name,
            conda_env_prefix=args.conda_env_prefix,
            conda_lock_file=args.conda_lock_file,
            dry_run=args.dry_run,
            editable=args.editable,
            depth=args.depth,
            directory=args.directory,
            skip_local=args.skip_local,
            skip_pip=args.skip_pip,
            skip_conda=args.skip_conda,
            no_dependencies=args.no_dependencies,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            no_uv=args.no_uv,
            verbose=args.verbose,
        )
    elif args.command == "conda-lock":  # pragma: no cover
        conda_lock_command(
            depth=args.depth,
            directory=args.directory,
            files=args.file or None,
            platforms=args.platform,
            verbose=args.verbose,
            only_global=args.only_global,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            check_input_hash=args.check_input_hash,
            extra_flags=args.extra_flags,
            lockfile=args.lockfile,
        )
    elif args.command == "pixi":  # pragma: no cover
        _pixi_command(
            depth=args.depth,
            directory=args.directory,
            files=args.file or None,
            name=args.name,
            output=args.output,
            stdout=args.stdout,
            channels=args.channel or None,
            platforms=args.platform or None,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            verbose=args.verbose,
        )
    elif args.command == "pip-compile":  # pragma: no cover
        if args.platform and len(args.platform) > 1:
            print(
                "❌ The `pip-compile` command does not support multiple platforms.",
            )
            sys.exit(1)
        platform = args.platform[0] if args.platform else identify_current_platform()
        _pip_compile_command(
            depth=args.depth,
            directory=args.directory,
            platform=platform,
            verbose=args.verbose,
            ignore_pins=args.ignore_pin,
            skip_dependencies=args.skip_dependency,
            overwrite_pins=args.overwrite_pin,
            extra_flags=args.extra_flags,
            output_file=args.output_file,
        )
    elif args.command == "doctor":  # pragma: no cover
        exit_code = run_doctor_command(
            output_format="json" if args.json else "text",
            strict=args.strict,
        )
        if exit_code:
            sys.exit(exit_code)
    elif args.command == "version":  # pragma: no cover
        _print_versions()
    elif args.command == "docs":
        _docs_command()


def main() -> None:
    """Run the command-line tool with user-facing error reporting."""
    try:
        _main()
    except (MissingPipIndexEnvironmentVariablesError, PartialLockError) as error:
        print(f"❌ {error}", file=sys.stderr)
        sys.exit(1)
