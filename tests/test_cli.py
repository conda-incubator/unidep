"""unidep CLI tests."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

import unidep._cli as cli
from unidep._cli import (
    CondaExecutable,
    _capitalize_dir,
    _check_conda_prefix,
    _collect_available_optional_dependency_groups,
    _collect_selected_conda_like_platforms,
    _conda_dependencies_with_required_pip,
    _conda_env_list,
    _conda_info,
    _conda_root_prefix,
    _find_windows_path,
    _flatten_selected_dependency_entries,
    _get_conda_executable,
    _identify_conda_executable,
    _install_all_command,
    _install_command,
    _maybe_conda_run,
    _maybe_create_conda_env_args,
    _merge_command,
    _merge_optional_dependency_extras,
    _pip_compile_command,
    _pip_install_local_arguments,
    _pip_subcommand,
    _print_versions,
    _print_with_rich,
    main,
)
from unidep._dependencies_parsing import parse_requirements
from unidep._setuptools_integration import _deps

REPO_ROOT = Path(__file__).parent.parent

EXAMPLE_PROJECTS = [
    "setup_py_project",
    "setuptools_project",
    "hatch_project",
    "pyproject_toml_project",
    "hatch2_project",
]


def current_env_and_prefix() -> tuple[str, Path]:
    """Get the current conda environment name and prefix."""
    try:
        prefix = _conda_root_prefix("conda")
    except (KeyError, FileNotFoundError):
        prefix = _conda_root_prefix("micromamba")
    folder, env_name = Path(os.environ["CONDA_PREFIX"]).parts[-2:]
    if folder != "envs":
        return "base", prefix
    return env_name, prefix / "envs" / env_name


@pytest.mark.parametrize(
    "project",
    EXAMPLE_PROJECTS,
)
def test_install_command(project: str, capsys: pytest.CaptureFixture) -> None:
    current_env, prefix = current_env_and_prefix()
    print(f"current_env: {current_env}, prefix: {prefix}")
    for kw in [
        {"conda_env_name": current_env, "conda_env_prefix": None},
        {"conda_env_name": None, "conda_env_prefix": prefix},
    ]:
        _install_command(
            REPO_ROOT / "example" / project,
            conda_executable="",  # type: ignore[arg-type]
            conda_lock_file=None,
            dry_run=True,
            editable=False,
            verbose=True,
            **kw,  # type: ignore[arg-type]
        )
        captured = capsys.readouterr()
        assert "Installing conda dependencies" in captured.out
        assert "Installing pip dependencies" in captured.out
        assert "Installing project with" in captured.out


@pytest.mark.parametrize(
    "project",
    EXAMPLE_PROJECTS,
)
def test_unidep_install_dry_run(project: str) -> None:
    # Path to the requirements file
    requirements_path = REPO_ROOT / "example" / project

    # Ensure the requirements file exists
    assert requirements_path.exists(), "Requirements file does not exist"

    # Run the unidep install command
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "install",
            "--dry-run",
            str(requirements_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    # Check the output
    assert result.returncode == 0, "Command failed to execute successfully"
    if project in ("setup_py_project", "setuptools_project"):
        assert "◆ Installing conda dependencies..." in result.stdout
        assert "📦 Installing conda dependencies with" in result.stdout
    assert "◆ Installing pip dependencies..." in result.stdout
    assert "📦 Installing pip dependencies with" in result.stdout
    assert "◆ Installing project..." in result.stdout
    assert "📦 Installing project with" in result.stdout


def test_install_all_command(capsys: pytest.CaptureFixture) -> None:
    _install_all_command(
        conda_executable="",  # type: ignore[arg-type]
        conda_env_name=None,
        conda_env_prefix=None,
        conda_lock_file=None,
        dry_run=True,
        editable=True,
        directory=REPO_ROOT / "example",
        depth=1,
        verbose=False,
    )
    captured = capsys.readouterr()
    assert "◆ Installing conda dependencies..." in captured.out
    assert "Installing conda dependencies" in captured.out
    assert "◆ Installing pip dependencies..." in captured.out
    assert "Installing pip dependencies" in captured.out
    assert "◆ Installing project..." in captured.out
    projects = [REPO_ROOT / "example" / p for p in EXAMPLE_PROJECTS]
    pkgs = " ".join([f"-e {p}" for p in sorted(projects)])
    assert f"pip install --no-deps {pkgs}`" in captured.out


def test_install_command_prints_phase_before_command_when_running_pip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            dependencies:
              - pip: markdown-code-runner
            """,
        ),
    )

    with patch("unidep._cli.subprocess.run"):
        _install_command(
            project,
            conda_executable="micromamba",
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_local=True,
            skip_conda=True,
            no_uv=True,
            verbose=False,
        )

    output = capsys.readouterr().out
    assert output.index("◆ Installing pip dependencies...") < output.index(
        "📦 Installing pip dependencies with",
    )


def test_install_command_installs_pip_when_target_env_needs_pip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - pip: markdown-code-runner
            """,
        ),
    )

    with (
        patch("unidep._cli._get_conda_executable", return_value="micromamba"),
        patch(
            "unidep._cli._maybe_create_conda_env_args",
            return_value=["--name", "new-env"],
        ),
        patch(
            "unidep._cli._python_executable",
            return_value="/opt/micromamba/envs/new-env/bin/python",
        ),
    ):
        _install_command(
            project,
            conda_executable="micromamba",
            conda_env_name="new-env",
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=True,
            editable=False,
            skip_local=True,
            no_uv=True,
            verbose=True,
        )

    output = capsys.readouterr().out
    assert "◆ Installing conda dependencies..." in output
    assert re.search(
        r"Installing conda dependencies with `.*install --yes --override-channels "
        r"--channel conda-forge --name new-env pip`",
        output,
    )
    assert re.search(
        r"Installing pip dependencies with `.*run --name new-env "
        r"/opt/micromamba/envs/new-env/bin/python -m pip install "
        r"markdown-code-runner`",
        output,
    )


def test_install_command_does_not_install_pip_without_pip_operations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - conda: zlib
            """,
        ),
    )

    with (
        patch("unidep._cli._get_conda_executable", return_value="micromamba"),
        patch(
            "unidep._cli._maybe_create_conda_env_args",
            return_value=["--name", "new-env"],
        ),
        patch(
            "unidep._cli._python_executable",
            return_value="/opt/micromamba/envs/new-env/bin/python",
        ),
    ):
        _install_command(
            project,
            conda_executable="micromamba",
            conda_env_name="new-env",
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=True,
            editable=False,
            no_uv=True,
            verbose=True,
        )

    output = capsys.readouterr().out
    assert re.search(
        r"Installing conda dependencies with `.*install --yes --override-channels "
        r"--channel conda-forge --name new-env zlib`",
        output,
    )
    assert "Installing pip dependencies" not in output
    assert "Installing project with" not in output


def test_install_command_installs_pip_when_local_project_needs_pip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    (project / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - conda: zlib
            """,
        ),
    )

    with (
        patch("unidep._cli._get_conda_executable", return_value="micromamba"),
        patch(
            "unidep._cli._maybe_create_conda_env_args",
            return_value=["--name", "new-env"],
        ),
        patch(
            "unidep._cli._python_executable",
            return_value="/opt/micromamba/envs/new-env/bin/python",
        ),
    ):
        _install_command(
            project,
            conda_executable="micromamba",
            conda_env_name="new-env",
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=True,
            editable=False,
            no_uv=True,
            verbose=False,
        )

    output = capsys.readouterr().out
    assert re.search(
        r"Installing conda dependencies with `.*install --yes --override-channels "
        r"--channel conda-forge --name new-env zlib pip`",
        output,
    )
    assert re.search(
        r"Installing project with `.*run --name new-env "
        r"/opt/micromamba/envs/new-env/bin/python -m pip install --no-deps "
        rf"{re.escape(str(project))}`",
        output,
    )


def test_conda_dependencies_with_required_pip_handles_selector_dependencies() -> None:
    assert _conda_dependencies_with_required_pip(
        [{"sel(linux)": "zlib"}, "pip >=25"],
        has_pip_dependencies=True,
        has_local_install_targets=False,
        skip_conda=False,
        conda_executable="micromamba",
    ) == [{"sel(linux)": "zlib"}, "pip >=25"]


def test_install_command_deduplicates_shared_local_dependencies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    fixture_root = REPO_ROOT / "tests" / "shared_local_install_monorepo"
    monorepo = tmp_path / fixture_root.name
    shutil.copytree(fixture_root, monorepo)
    shared = monorepo / "shared"
    project1 = monorepo / "project1"
    project2 = monorepo / "project2"

    _install_command(
        project1,
        project2,
        conda_executable="",  # type: ignore[arg-type]
        conda_env_name=None,
        conda_env_prefix=None,
        conda_lock_file=None,
        dry_run=True,
        editable=True,
        no_dependencies=True,
        no_uv=True,
        verbose=False,
    )

    captured = capsys.readouterr()
    pkgs = " ".join([f"-e {p}" for p in sorted((project1, project2, shared))])
    assert f"pip install --no-deps {pkgs}`" in captured.out
    assert captured.out.count(f"-e {shared}") == 1


def test_pip_install_local_arguments_formats_paths() -> None:
    prefix = ".\\" if os.name == "nt" else "./"

    assert _pip_install_local_arguments(
        [Path("local_project")],
        editable=True,
    ) == ["-e", f"{prefix}local_project"]
    assert _pip_install_local_arguments(
        [Path("local_project")],
        editable=False,
    ) == [f"{prefix}local_project"]
    assert _pip_install_local_arguments(
        [Path("package.whl")],
        editable=True,
    ) == [f"{prefix}package.whl"]


def _write_editable_install_order_pyproject(
    project: Path,
    *,
    name: str,
    unidep_config: str = "",
) -> None:
    project.mkdir()
    package_dir = project / name.replace("-", "_")
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("")
    if not unidep_config:
        unidep_config = """
            [tool.unidep]
            dependencies = []
        """
    (project / "pyproject.toml").write_text(
        textwrap.dedent(
            f"""\
            [build-system]
            requires = ["setuptools"]
            build-backend = "setuptools.build_meta"

            [project]
            name = "{name}"
            version = "0.1.0"
            {unidep_config}
            """,
        ),
    )


@patch("unidep._cli._maybe_conda_executable")
@patch("unidep._cli._use_uv")
def test_uv_editable_install_passes_local_deps_as_direct_requirements(
    mock_use_uv: Any,
    mock_conda: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_use_uv.return_value = True
    mock_conda.return_value = None
    monkeypatch.setenv("PRIVATE_INDEX_TOKEN", "secret-token")
    app = tmp_path / "app"
    lib = tmp_path / "lib"
    _write_editable_install_order_pyproject(lib, name="example-lib")
    _write_editable_install_order_pyproject(
        app,
        name="example-app",
        unidep_config="""
            [tool.unidep]
            dependencies = [
                { pip = "private-package" },
            ]
            pip_indices = [
                "https://pypi.org/simple/",
                "https://${PRIVATE_INDEX_TOKEN}@private.example/simple/",
            ]
            local_dependencies = [
                { local = "../lib", pypi = "example-lib" },
            ]
        """,
    )

    _install_command(
        app,
        conda_executable=None,
        conda_env_name=None,
        conda_env_prefix=None,
        conda_lock_file=None,
        dry_run=True,
        editable=True,
        skip_conda=True,
        no_uv=False,
        verbose=False,
    )

    output = capsys.readouterr().out
    commands = re.findall(r"with `([^`]+)`", output)
    # Regression: uv can only resolve against requirements in this command.
    # The local package must be present here, not only in the final no-deps phase.
    pip_dependency_commands = [
        cmd for cmd in commands if "uv pip install" in cmd and "private-package" in cmd
    ]
    assert len(pip_dependency_commands) == 1
    pip_dependency_command = pip_dependency_commands[0]
    assert f"-e {lib}" in pip_dependency_command
    assert "example-lib" not in pip_dependency_command
    assert "secret-token" not in output

    final_local_install_commands = [
        cmd for cmd in commands if "uv pip install" in cmd and f"-e {app}" in cmd
    ]
    assert len(final_local_install_commands) == 1
    final_local_install_command = final_local_install_commands[0]
    assert "--no-deps" in final_local_install_command
    assert f"-e {lib}" in final_local_install_command


@patch("unidep._cli._maybe_conda_executable")
@patch("unidep._cli._use_uv")
def test_uv_editable_install_all_passes_local_deps_as_direct_requirements(
    mock_use_uv: Any,
    mock_conda: Any,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    mock_use_uv.return_value = True
    mock_conda.return_value = None
    app = tmp_path / "app"
    lib = tmp_path / "lib"
    _write_editable_install_order_pyproject(lib, name="example-lib")
    _write_editable_install_order_pyproject(
        app,
        name="example-app",
        unidep_config="""
            [tool.unidep]
            dependencies = [
                { pip = "private-package" },
            ]
            local_dependencies = [
                { local = "../lib", pypi = "example-lib" },
            ]
        """,
    )

    _install_command(
        app,
        lib,
        conda_executable=None,
        conda_env_name=None,
        conda_env_prefix=None,
        conda_lock_file=None,
        dry_run=True,
        editable=True,
        skip_conda=True,
        no_uv=False,
        verbose=False,
    )

    output = capsys.readouterr().out
    commands = re.findall(r"with `([^`]+)`", output)
    pip_dependency_commands = [
        cmd for cmd in commands if "uv pip install" in cmd and "private-package" in cmd
    ]
    assert len(pip_dependency_commands) == 1
    assert f"-e {lib}" in pip_dependency_commands[0]
    assert "example-lib" not in pip_dependency_commands[0]


def test_skip_local_deps_env_uses_pypi_fallback_for_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = tmp_path / "app"
    lib = tmp_path / "lib"
    _write_editable_install_order_pyproject(lib, name="example-lib")
    _write_editable_install_order_pyproject(
        app,
        name="example-app",
        unidep_config="""
            [tool.unidep]
            local_dependencies = [
                { local = "../lib", pypi = "example-lib" },
            ]
        """,
    )

    monkeypatch.setenv("UNIDEP_SKIP_LOCAL_DEPS", "1")

    deps = _deps(app / "pyproject.toml")

    assert "example-lib" in deps.dependencies
    assert not any("file://" in dependency for dependency in deps.dependencies)


def mock_uv_env(tmp_path: Path) -> dict[str, str]:
    """Create a mock uv executable and return env with it in the PATH."""
    mock_uv_path = tmp_path / ("uv.bat" if platform.system() == "Windows" else "uv")
    if platform.system() == "Windows":
        mock_uv_path.write_text("@echo off\necho Mock uv called %*")
    else:
        mock_uv_path.write_text("#!/bin/sh\necho 'Mock uv called' \"$@\"")
    mock_uv_path.chmod(0o755)  # Make it executable

    # Add tmp_path to the PATH environment variable
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}{os.pathsep}{env['PATH']}"
    return env


@pytest.mark.parametrize("with_uv", [True, False])
def test_unidep_install_all_dry_run(tmp_path: Path, with_uv: bool) -> None:  # noqa: FBT001
    # Path to the requirements file
    requirements_path = REPO_ROOT / "example"

    # Ensure the requirements file exists
    assert requirements_path.exists(), "Requirements file does not exist"

    # Run the unidep install command
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "install-all",
            "--dry-run",
            "--editable",
            "--directory",
            str(requirements_path),
            *(["--no-uv"] if not with_uv else []),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=mock_uv_env(tmp_path) if with_uv else None,
    )

    # Check the output
    assert result.returncode == 0, "Command failed to execute successfully"
    assert "📦 Installing conda dependencies with `" in result.stdout

    assert r"📦 Installing pip dependencies with `" in result.stdout
    assert (
        "📝 Found local dependencies: {'pyproject_toml_project': ['hatch_project'], 'setup_py_project': ['hatch_project', 'setuptools_project'], 'setuptools_project': ['hatch_project']}"
        in result.stdout
    )
    projects = [REPO_ROOT / "example" / p for p in EXAMPLE_PROJECTS]
    pkgs = " ".join([f"-e {p}" for p in sorted(projects)])
    assert "📦 Installing project with `" in result.stdout
    if with_uv:
        assert "uv pip install --python" in result.stdout
    else:
        assert f" -m pip install --no-deps {pkgs}" in result.stdout


def test_unidep_conda() -> None:
    # Path to the requirements file
    requirements_path = REPO_ROOT / "example" / "setup_py_project"

    assert requirements_path.exists(), "Requirements file does not exist"

    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "conda",
            "--file",
            str(requirements_path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    # Check the output
    assert result.returncode == 0, "Command failed to execute successfully"
    assert "pandas" in result.stdout


def test_unidep_pixi_cli_respects_overrides(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy >=1.20
              - pandas >=2.0
              - scipy <1.10
              - pyobjc  # [osx]
            platforms:
              - linux-64
              - osx-arm64
            """,
        ),
    )

    output_file = tmp_path / "pixi.toml"
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "pixi",
            "--file",
            str(req_file),
            "--output",
            str(output_file),
            "--name",
            "test-project",
            "--platform",
            "linux-64",
            "--ignore-pin",
            "numpy",
            "--skip-dependency",
            "pandas",
            "--overwrite-pin",
            "scipy>=1.11",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, "Command failed to execute successfully"
    with output_file.open("rb") as f:
        data = tomllib.load(f)

    deps = data["dependencies"]
    assert deps["numpy"] == "*"
    assert "pandas" not in deps
    assert deps["scipy"] == ">=1.11"
    assert data["workspace"]["platforms"] == ["linux-64"]
    assert "target" not in data or "osx-arm64" not in data["target"]


def test_unidep_pixi_cli_channel_override(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy
            platforms:
              - linux-64
            """,
        ),
    )

    output_file = tmp_path / "pixi.toml"
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "pixi",
            "--file",
            str(req_file),
            "--output",
            str(output_file),
            "--channel",
            "defaults",
            "--channel",
            "bioconda",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0
    with output_file.open("rb") as f:
        data = tomllib.load(f)

    assert data["workspace"]["channels"] == ["defaults", "bioconda"]


def test_unidep_pixi_cli_ranged_build_string(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - conda: numpy >=1.20,<1.21 py310*
            platforms:
              - linux-64
            """,
        ),
    )

    output_file = tmp_path / "pixi.toml"
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "pixi",
            "--file",
            str(req_file),
            "--output",
            str(output_file),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, "Command failed to execute successfully"
    with output_file.open("rb") as f:
        data = tomllib.load(f)

    numpy_spec = data["dependencies"]["numpy"]
    assert numpy_spec["version"] == ">=1.20,<1.21"
    assert numpy_spec["build"] == "py310*"


def test_merge_uses_selector_platforms_when_no_platforms_declared(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - cuda-toolkit  # [linux64]
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    with patch("unidep.utils.identify_current_platform", return_value="osx-arm64"):
        _merge_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            name="myenv",
            output=output_file,
            stdout=False,
            selector="comment",
            platforms=[],
            optional_dependencies=[],
            all_optional_dependencies=False,
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            verbose=False,
        )

    content = output_file.read_text()
    assert "platforms:" in content
    assert "  - linux-64" in content
    assert "  - osx-arm64" not in content


@pytest.mark.parametrize(
    (
        "content",
        "current_platform",
        "expected_dependency",
        "expected_platforms",
        "excluded_platform",
    ),
    [
        (
            """\
            dependencies:
              - conda: click >=8
              - pip: click  # [osx]
            """,
            "linux-64",
            "  - click >=8",
            ["  - osx-64", "  - osx-arm64"],
            "  - linux-64",
        ),
        (
            """\
            dependencies:
              - pip: click ==0.1
              - conda: click  # [linux64]
            """,
            "osx-arm64",
            "    - click ==0.1",
            ["  - linux-64"],
            "  - osx-arm64",
        ),
    ],
)
def test_merge_uses_selector_platforms_even_for_losing_alternatives(
    tmp_path: Path,
    content: str,
    current_platform: str,
    expected_dependency: str,
    expected_platforms: list[str],
    excluded_platform: str,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(textwrap.dedent(content))
    output_file = tmp_path / "environment.yaml"

    with patch("unidep.utils.identify_current_platform", return_value=current_platform):
        _merge_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            name="myenv",
            output=output_file,
            stdout=False,
            selector="comment",
            platforms=[],
            optional_dependencies=[],
            all_optional_dependencies=False,
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            verbose=False,
        )

    merged = output_file.read_text()
    assert expected_dependency in merged
    assert "platforms:" in merged
    for expected_platform in expected_platforms:
        assert expected_platform in merged
    assert excluded_platform not in merged


def test_merge_command_includes_selected_optional_dependencies(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              docs:
                - sphinx
              test:
                - pytest
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    _merge_command(
        depth=1,
        directory=tmp_path,
        files=[req_file],
        name="myenv",
        output=output_file,
        stdout=False,
        selector="comment",
        platforms=[],
        optional_dependencies=["docs", "test"],
        all_optional_dependencies=False,
        ignore_pins=[],
        skip_dependencies=[],
        overwrite_pins=[],
        verbose=False,
    )

    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - sphinx" in merged
    assert "  - pytest" in merged


def test_merge_command_includes_all_optional_dependencies(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              docs:
                - sphinx
              test:
                - pytest
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    _merge_command(
        depth=1,
        directory=tmp_path,
        files=[req_file],
        name="myenv",
        output=output_file,
        stdout=False,
        selector="comment",
        platforms=[],
        optional_dependencies=[],
        all_optional_dependencies=True,
        ignore_pins=[],
        skip_dependencies=[],
        overwrite_pins=[],
        verbose=False,
    )

    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - sphinx" in merged
    assert "  - pytest" in merged


def test_merge_command_includes_local_only_optional_dependencies(
    tmp_path: Path,
) -> None:
    local_project = tmp_path / "local-project"
    local_project.mkdir()
    (local_project / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            dependencies:
              - adaptive
            optional_dependencies:
              test:
                - pytest
            """,
        ),
    )
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              local:
                - ./local-project[test]
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    _merge_command(
        depth=1,
        directory=tmp_path,
        files=[req_file],
        name="myenv",
        output=output_file,
        stdout=False,
        selector="comment",
        platforms=[],
        optional_dependencies=["local"],
        all_optional_dependencies=False,
        ignore_pins=[],
        skip_dependencies=[],
        overwrite_pins=[],
        verbose=False,
    )

    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - adaptive" in merged
    assert "  - pytest" in merged


def test_merge_optional_dependency_extras_rejects_unknown_group(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            optional_dependencies:
              docs:
                - sphinx
              test:
                - pytest
            """,
        ),
    )

    with pytest.raises(SystemExit, match="1"):
        _merge_optional_dependency_extras(
            found_files=[req_file],
            optional_dependencies=["dev"],
            all_optional_dependencies=False,
        )

    captured = capsys.readouterr()
    assert "Unknown optional dependency group(s): `dev`" in captured.out
    assert "Valid groups: `docs`, `test`." in captured.out


def test_merge_optional_dependency_extras_validates_across_all_files(
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project1.mkdir()
    req1 = project1 / "pyproject.toml"
    req1.write_text(
        textwrap.dedent(
            """\
            [tool.unidep]
            [tool.unidep.optional_dependencies]
            docs = ["sphinx"]
            """,
        ),
    )
    project2 = tmp_path / "project2"
    project2.mkdir()
    req2 = project2 / "requirements.yaml"
    req2.write_text(
        textwrap.dedent(
            """\
            optional_dependencies:
              test:
                - pytest
            """,
        ),
    )

    extras = _merge_optional_dependency_extras(
        found_files=[req1, req2],
        optional_dependencies=["test"],
        all_optional_dependencies=False,
    )

    assert extras == [["test"], ["test"]]


def test_collect_available_optional_dependency_groups_preserves_local_only_groups(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            optional_dependencies:
              docs:
                - sphinx
              local:
                - ../missing-project[test]
            """,
        ),
    )

    groups = _collect_available_optional_dependency_groups([req_file])

    assert groups == ["docs", "local"]


def test_merge_optional_dependency_extras_reports_when_no_groups_exist(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text("dependencies:\n  - numpy\n")

    with pytest.raises(SystemExit, match="1"):
        _merge_optional_dependency_extras(
            found_files=[req_file],
            optional_dependencies=["dev"],
            all_optional_dependencies=False,
        )

    captured = capsys.readouterr()
    assert "Unknown optional dependency group(s): `dev`" in captured.out
    assert "No optional dependency groups were found." in captured.out


def test_flatten_selected_dependency_entries_includes_optional_groups(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              dev:
                - pytest
            """,
        ),
    )

    requirements = parse_requirements(req_file, extras=[["*"]])
    entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )

    def entry_name(entry: Any) -> str:
        conda = entry.conda
        pip = entry.pip
        if conda is not None:
            return conda.name
        assert pip is not None
        return pip.name

    assert [entry_name(entry) for entry in entries] == [
        "numpy",
        "pytest",
    ]


def test_collect_selected_conda_like_platforms_uses_both_source_selectors(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - conda: click  # [linux64]
                pip: click  # [osx]
            """,
        ),
    )

    requirements = parse_requirements(req_file)
    entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )

    assert _collect_selected_conda_like_platforms(entries) == [
        "linux-64",
        "osx-64",
        "osx-arm64",
    ]


def test_collect_selected_conda_like_platforms_preserves_selector_platforms(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - conda: click >=8
              - pip: click  # [osx]
            """,
        ),
    )

    requirements = parse_requirements(req_file)
    entries = _flatten_selected_dependency_entries(
        requirements.dependency_entries,
        requirements.optional_dependency_entries,
    )

    assert _collect_selected_conda_like_platforms(entries) == [
        "osx-64",
        "osx-arm64",
    ]


def test_unidep_pixi_cli_optional_monorepo_env_includes_base(
    tmp_path: Path,
) -> None:
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = project1_dir / "requirements.yaml"
    req1.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy
            optional_dependencies:
              dev:
                - pytest
            platforms:
              - linux-64
            """,
        ),
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = project2_dir / "requirements.yaml"
    req2.write_text(
        textwrap.dedent(
            """\
            channels:
              - conda-forge
            dependencies:
              - pandas
            platforms:
              - linux-64
            """,
        ),
    )

    output_file = tmp_path / "pixi.toml"
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "pixi",
            "--file",
            str(project1_dir),
            "--file",
            str(project2_dir),
            "--output",
            str(output_file),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 0, "Command failed to execute successfully"
    with output_file.open("rb") as f:
        data = tomllib.load(f)

    envs = data["environments"]
    assert set(envs["project1-dev"]) == {"project1", "project1-dev"}


def test_unidep_file_not_found_error() -> None:
    # Path to the requirements file
    requirements_path = REPO_ROOT / "yolo"

    assert not requirements_path.exists()

    # Run the unidep install command
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "conda",
            "--file",
            str(requirements_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert result.returncode == 1, "Command unexpectedly succeeded"
    assert "❌ One or more files" in result.stdout


def test_doubly_nested_project_folder_installable(
    tmp_path: Path,
) -> None:
    example_folder = tmp_path / "example"
    shutil.copytree(REPO_ROOT / "example", example_folder)

    # Add an extra project
    extra_projects = example_folder / "extra_projects"
    extra_projects.mkdir(exist_ok=True, parents=True)
    project4 = extra_projects / "project4"
    project4.mkdir(exist_ok=True, parents=True)
    (project4 / "requirements.yaml").write_text(
        "local_dependencies: [../../setup_py_project]",
    )
    pyproject_toml = "\n".join(  # noqa: FLY002
        (
            "[build-system]",
            'requires = ["setuptools", "unidep"]',
            'build-backend = "setuptools.build_meta"',
        ),
    )

    (project4 / "pyproject.toml").write_text(pyproject_toml)
    setup = "\n".join(  # noqa: FLY002
        (
            "from setuptools import setup",
            'setup(name="project4", version="0.1.0", description="yolo", py_modules=["setup_py_project"])',
        ),
    )
    (project4 / "setup.py").write_text(setup)
    (project4 / "project4.py").write_text("print('hello')")

    # Run the unidep install command
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "install",
            "--dry-run",
            "--editable",
            "--no-dependencies",
            "--no-uv",
            str(project4 / "requirements.yaml"),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    p1 = str(tmp_path / "example" / "hatch_project")
    p2 = str(tmp_path / "example" / "setup_py_project")
    p3 = str(tmp_path / "example" / "setuptools_project")
    p4 = str(tmp_path / "example" / "extra_projects" / "project4")
    pkgs = " ".join([f"-e {p}" for p in sorted((p1, p2, p3, p4))])
    assert f"pip install --no-deps {pkgs}`" in result.stdout

    p5 = str(tmp_path / "example" / "pyproject_toml_project")
    p6 = str(tmp_path / "example" / "hatch2_project")
    # Test depth 2
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "install-all",
            "--dry-run",
            "--editable",
            "--no-dependencies",
            "--no-uv",
            "--directory",
            str(example_folder),
            "--depth",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    pkgs = " ".join([f"-e {p}" for p in sorted((p1, p2, p3, p4, p5, p6))])
    assert f"pip install --no-deps {pkgs}`" in result.stdout

    # Test depth 1 (should not install project4)
    result = subprocess.run(
        [  # noqa: S607
            "unidep",
            "install-all",
            "--dry-run",
            "--editable",
            "--no-dependencies",
            "--no-uv",
            "--directory",
            str(example_folder),
            "--depth",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    pkgs = " ".join([f"-e {p}" for p in sorted((p1, p2, p3, p5, p6))])
    assert f"pip install --no-deps {pkgs}`" in result.stdout


def test_pip_compile_command(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    folder = tmp_path / "example"
    shutil.copytree(REPO_ROOT / "example", folder)
    with (
        patch("subprocess.run", return_value=None),
        patch(
            "importlib.util.find_spec",
            return_value=True,
        ),
    ):
        _pip_compile_command(
            depth=2,
            directory=folder,
            platform="linux-64",
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            verbose=True,
            extra_flags=["--", "--allow-unsafe"],
        )
    requirements_in = folder / "requirements.in"
    assert requirements_in.exists()
    with requirements_in.open() as f:
        assert "adaptive" in f.read()
    requirements_txt = folder / "requirements.txt"

    assert (
        f"Locking dependencies with `pip-compile --output-file {requirements_txt} --allow-unsafe {requirements_in}`"
        in capsys.readouterr().out
    )


def test_install_non_existing_file() -> None:
    with pytest.raises(FileNotFoundError, match=r"File `does_not_exist` not found\."):
        _install_command(
            Path("does_not_exist"),
            conda_executable="",  # type: ignore[arg-type]
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=True,
            editable=True,
            verbose=True,
        )


def test_install_non_existing_folder(tmp_path: Path) -> None:
    requirements_file = tmp_path / "requirements.yaml"
    pyproject_file = tmp_path / "pyproject.toml"
    match = re.escape(
        f"File `{requirements_file}` or `{pyproject_file}`"
        f" (with unidep configuration) not found in `{tmp_path}`",
    )
    with pytest.raises(FileNotFoundError, match=match):
        _install_command(
            tmp_path,
            conda_executable="",  # type: ignore[arg-type]
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=True,
            editable=True,
            verbose=True,
        )


def test_version(capsys: pytest.CaptureFixture) -> None:
    _print_versions()
    captured = capsys.readouterr()
    assert "unidep location" in captured.out
    assert "unidep version" in captured.out
    assert "packaging" in captured.out


def test_docs_cli_prints_readme(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr(sys, "argv", ["unidep", "docs"])

    main()

    captured = capsys.readouterr()
    assert captured.out == (REPO_ROOT / "README.md").read_text(encoding="utf-8")


def test_read_docs_uses_packaged_readme(monkeypatch: pytest.MonkeyPatch) -> None:
    class PackagedReadme:
        def read_text(self, *, encoding: str) -> str:
            assert encoding == "utf-8"
            return "packaged README"

    class PackageFiles:
        def __truediv__(self, resource: str) -> PackagedReadme:
            assert resource == "README.md"
            return PackagedReadme()

    def package_files(package: str) -> PackageFiles:
        assert package == "unidep"
        return PackageFiles()

    monkeypatch.setattr(cli.importlib_resources, "files", package_files)

    assert cli._read_docs() == "packaged README"


def test_read_docs_uses_legacy_importlib_resources_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def read_text(package: str, resource: str, *, encoding: str) -> str:
        assert package == "unidep"
        assert resource == "README.md"
        assert encoding == "utf-8"
        return "legacy README"

    monkeypatch.setattr(cli.importlib_resources, "files", None)
    monkeypatch.setattr(cli.importlib_resources, "read_text", read_text)

    assert cli._read_docs() == "legacy README"


def test_read_docs_reports_missing_readme(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing_package_files(_package: str) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(cli.importlib_resources, "files", missing_package_files)
    monkeypatch.setattr(cli.Path, "is_file", lambda _self: False)

    with pytest.raises(FileNotFoundError, match="Could not find README.md"):
        cli._read_docs()


def test_readme_is_configured_as_wheel_package_data() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())

    assert "README.md" in pyproject["tool"]["setuptools"]["package-data"]["unidep"]
    assert (
        pyproject["tool"]["setuptools"]["cmdclass"]["build_py"]
        == "build_readme.build_py"
    )


def test_build_readme_hook_is_included_in_sdist_manifest() -> None:
    manifest = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()

    assert "include build_readme.py" in manifest


def test_doctor_cli_dispatches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["unidep", "doctor"])
    with patch("unidep._cli.run_doctor_command", return_value=0) as doctor:
        main()

    doctor.assert_called_once_with(output_format="text", strict=False)


def test_doctor_cli_dispatches_options_and_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", ["unidep", "doctor", "--json", "--strict"])
    with (
        patch(
            "unidep._cli.run_doctor_command",
            return_value=5,
        ) as doctor,
        pytest.raises(SystemExit) as excinfo,
    ):
        main()

    assert excinfo.value.code == 5
    doctor.assert_called_once_with(output_format="json", strict=True)


def test_conda_env_list() -> None:
    conda_executable = _identify_conda_executable()
    _conda_env_list(conda_executable)


def test_conda_root_prefix_uses_conda_info_when_env_vars_are_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _conda_info.cache_clear()
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    monkeypatch.delenv("CONDA_ROOT", raising=False)
    try:
        with patch(
            "unidep._cli._conda_cli_command_json",
            return_value={"root_prefix": "/opt/conda", "conda_prefix": "/fallback"},
        ) as conda_cli_command_json:
            assert _conda_root_prefix("conda") == Path("/opt/conda")

        conda_cli_command_json.assert_called_once_with("conda", "info")
    finally:
        _conda_info.cache_clear()


def test_check_conda_prefix_allows_missing_conda_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setattr(sys, "executable", "/opt/python/bin/python")

    _check_conda_prefix()


def test_check_conda_prefix_allows_python_inside_conda_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "env"
    python = prefix / "bin" / "python"
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.setattr(sys, "executable", str(python))

    _check_conda_prefix()


def test_check_conda_prefix_rejects_sibling_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "env"
    python = tmp_path / "env-old" / "bin" / "python"
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.setattr(sys, "executable", str(python))

    with (
        pytest.warns(
            UserWarning,
            match="not in the active Conda environment",
        ),
        pytest.raises(SystemExit) as excinfo,
    ):
        _check_conda_prefix()

    assert excinfo.value.code == 1


def test_check_conda_prefix_rejects_uncomparable_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefix = tmp_path / "env"
    python = tmp_path / "outside" / "bin" / "python"
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    monkeypatch.setattr(sys, "executable", str(python))

    def commonpath(_paths: list[str]) -> str:
        msg = "paths are on different drives"
        raise ValueError(msg)

    monkeypatch.setattr("unidep._cli.os.path.commonpath", commonpath)

    with (
        pytest.warns(
            UserWarning,
            match="not in the active Conda environment",
        ),
        pytest.raises(SystemExit) as excinfo,
    ):
        _check_conda_prefix()

    assert excinfo.value.code == 1


@pytest.mark.parametrize(
    ("which", "env_var"),
    [("conda", "CONDA_EXE"), ("micromamba", "MAMBA_EXE")],
)
def test_get_conda_executable_uses_env_var_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    which: CondaExecutable,
    env_var: str,
) -> None:
    exe = str(tmp_path / which)
    monkeypatch.setenv(env_var, exe)
    with patch("shutil.which", return_value=None):
        assert _get_conda_executable(which) == exe


def test_unidep_version_uses_rich_when_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    rich_dir = tmp_path / "rich"
    rich_dir.mkdir()
    (rich_dir / "__init__.py").write_text("")
    (rich_dir / "console.py").write_text(
        textwrap.dedent(
            """\
            class Console:
                def print(self, table):
                    print(f"RICH:{table.columns}|{table.rows}")
            """,
        ),
    )
    (rich_dir / "table.py").write_text(
        textwrap.dedent(
            """\
            class Table:
                def __init__(self, *, show_header):
                    self.show_header = show_header
                    self.columns = []
                    self.rows = []

                def add_column(self, name, *, style):
                    self.columns.append((name, style))

                def add_row(self, prop, value):
                    self.rows.append((prop, value))
            """,
        ),
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "rich", raising=False)
    monkeypatch.delitem(sys.modules, "rich.console", raising=False)
    monkeypatch.delitem(sys.modules, "rich.table", raising=False)

    try:
        _print_versions()
    finally:
        sys.modules.pop("rich", None)
        sys.modules.pop("rich.console", None)
        sys.modules.pop("rich.table", None)

    output = capsys.readouterr().out
    assert "RICH:[('Property', 'cyan'), ('Value', 'magenta')]" in output
    assert "('unidep version'," in output
    assert "('packaging version'," in output


def test_print_with_rich_falls_back_when_rich_components_are_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    monkeypatch.setattr("unidep._cli.rich_class", lambda *_args: None)

    _print_with_rich(["unidep version: 1.2.3", "Python version: 3.11"])

    assert capsys.readouterr().out == "unidep version: 1.2.3\nPython version: 3.11\n"


def test_pip_optional(tmp_path: Path) -> None:
    p = tmp_path / "requirements.yaml"
    p.write_text(
        textwrap.dedent(
            """\
            dependencies:
                - foo
            optional_dependencies:
                test:
                    - bar
            """,
        ),
    )
    txt = _pip_subcommand(
        file=[p],
        platforms=[],
        verbose=True,
        ignore_pins=None,
        skip_dependencies=None,
        overwrite_pins=None,
        separator=" ",
    )
    assert txt == "foo"

    txt = _pip_subcommand(
        file=[f"{p}[test]"],  # type: ignore[list-item]
        platforms=[],
        verbose=True,
        ignore_pins=None,
        skip_dependencies=None,
        overwrite_pins=None,
        separator=" ",
    )
    assert txt == "foo bar"


def test_capitalize_last_dir() -> None:
    # Just needs to work for Windows paths
    assert _capitalize_dir(r"foo\bar\baz") == r"foo\bar\Baz"
    assert _capitalize_dir(r"foo\bar\baz", capitalize=False) == r"foo\bar\baz"
    assert _capitalize_dir(r"foo\bar\baz", capitalize=True) == r"foo\bar\Baz"


@pytest.mark.skipif(
    os.name == "nt",
    reason="Don't test on Windows to make sure that conda is not found.",
)
def test_find_conda_windows() -> None:
    """Tests whether the function searches the expected paths."""
    with pytest.raises(
        FileNotFoundError,
        match=r"Could not find conda\.",
    ) as excinfo:
        _find_windows_path("conda")
    # This Windows hell... 🤦‍♂️
    paths = [
        r"👉 %USERPROFILE%\Anaconda3\condabin\conda.exe",
        r"👉 %USERPROFILE%\anaconda3\condabin\conda.exe",
        r"👉 %USERPROFILE%\Anaconda3\condabin\conda",
        r"👉 %USERPROFILE%\anaconda3\condabin\conda",
        r"👉 %USERPROFILE%\Anaconda3\condabin\conda.bat",
        r"👉 %USERPROFILE%\anaconda3\condabin\conda.bat",
        r"👉 %USERPROFILE%\Anaconda3\Scripts\conda.exe",
        r"👉 %USERPROFILE%\anaconda3\Scripts\conda.exe",
        r"👉 %USERPROFILE%\Anaconda3\Scripts\conda",
        r"👉 %USERPROFILE%\anaconda3\Scripts\conda",
        r"👉 %USERPROFILE%\Anaconda3\Scripts\conda.bat",
        r"👉 %USERPROFILE%\anaconda3\Scripts\conda.bat",
        r"👉 %USERPROFILE%\Anaconda3\conda.exe",
        r"👉 %USERPROFILE%\anaconda3\conda.exe",
        r"👉 %USERPROFILE%\Anaconda3\conda",
        r"👉 %USERPROFILE%\anaconda3\conda",
        r"👉 %USERPROFILE%\Anaconda3\conda.bat",
        r"👉 %USERPROFILE%\anaconda3\conda.bat",
        r"👉 %USERPROFILE%\Miniconda3\condabin\conda.exe",
        r"👉 %USERPROFILE%\miniconda3\condabin\conda.exe",
        r"👉 %USERPROFILE%\Miniconda3\condabin\conda",
        r"👉 %USERPROFILE%\miniconda3\condabin\conda",
        r"👉 %USERPROFILE%\Miniconda3\condabin\conda.bat",
        r"👉 %USERPROFILE%\miniconda3\condabin\conda.bat",
        r"👉 %USERPROFILE%\Miniconda3\Scripts\conda.exe",
        r"👉 %USERPROFILE%\miniconda3\Scripts\conda.exe",
        r"👉 %USERPROFILE%\Miniconda3\Scripts\conda",
        r"👉 %USERPROFILE%\miniconda3\Scripts\conda",
        r"👉 %USERPROFILE%\Miniconda3\Scripts\conda.bat",
        r"👉 %USERPROFILE%\miniconda3\Scripts\conda.bat",
        r"👉 %USERPROFILE%\Miniconda3\conda.exe",
        r"👉 %USERPROFILE%\miniconda3\conda.exe",
        r"👉 %USERPROFILE%\Miniconda3\conda",
        r"👉 %USERPROFILE%\miniconda3\conda",
        r"👉 %USERPROFILE%\Miniconda3\conda.bat",
        r"👉 %USERPROFILE%\miniconda3\conda.bat",
        r"👉 C:\Anaconda3\condabin\conda.exe",
        r"👉 C:\anaconda3\condabin\conda.exe",
        r"👉 C:\Anaconda3\condabin\conda",
        r"👉 C:\anaconda3\condabin\conda",
        r"👉 C:\Anaconda3\condabin\conda.bat",
        r"👉 C:\anaconda3\condabin\conda.bat",
        r"👉 C:\Anaconda3\Scripts\conda.exe",
        r"👉 C:\anaconda3\Scripts\conda.exe",
        r"👉 C:\Anaconda3\Scripts\conda",
        r"👉 C:\anaconda3\Scripts\conda",
        r"👉 C:\Anaconda3\Scripts\conda.bat",
        r"👉 C:\anaconda3\Scripts\conda.bat",
        r"👉 C:\Anaconda3\conda.exe",
        r"👉 C:\anaconda3\conda.exe",
        r"👉 C:\Anaconda3\conda",
        r"👉 C:\anaconda3\conda",
        r"👉 C:\Anaconda3\conda.bat",
        r"👉 C:\anaconda3\conda.bat",
        r"👉 C:\Miniconda3\condabin\conda.exe",
        r"👉 C:\miniconda3\condabin\conda.exe",
        r"👉 C:\Miniconda3\condabin\conda",
        r"👉 C:\miniconda3\condabin\conda",
        r"👉 C:\Miniconda3\condabin\conda.bat",
        r"👉 C:\miniconda3\condabin\conda.bat",
        r"👉 C:\Miniconda3\Scripts\conda.exe",
        r"👉 C:\miniconda3\Scripts\conda.exe",
        r"👉 C:\Miniconda3\Scripts\conda",
        r"👉 C:\miniconda3\Scripts\conda",
        r"👉 C:\Miniconda3\Scripts\conda.bat",
        r"👉 C:\miniconda3\Scripts\conda.bat",
        r"👉 C:\Miniconda3\conda.exe",
        r"👉 C:\miniconda3\conda.exe",
        r"👉 C:\Miniconda3\conda",
        r"👉 C:\miniconda3\conda",
        r"👉 C:\Miniconda3\conda.bat",
        r"👉 C:\miniconda3\conda.bat",
        r"👉 C:\ProgramData\Anaconda3\condabin\conda.exe",
        r"👉 C:\ProgramData\anaconda3\condabin\conda.exe",
        r"👉 C:\ProgramData\Anaconda3\condabin\conda",
        r"👉 C:\ProgramData\anaconda3\condabin\conda",
        r"👉 C:\ProgramData\Anaconda3\condabin\conda.bat",
        r"👉 C:\ProgramData\anaconda3\condabin\conda.bat",
        r"👉 C:\ProgramData\Anaconda3\Scripts\conda.exe",
        r"👉 C:\ProgramData\anaconda3\Scripts\conda.exe",
        r"👉 C:\ProgramData\Anaconda3\Scripts\conda",
        r"👉 C:\ProgramData\anaconda3\Scripts\conda",
        r"👉 C:\ProgramData\Anaconda3\Scripts\conda.bat",
        r"👉 C:\ProgramData\anaconda3\Scripts\conda.bat",
        r"👉 C:\ProgramData\Anaconda3\conda.exe",
        r"👉 C:\ProgramData\anaconda3\conda.exe",
        r"👉 C:\ProgramData\Anaconda3\conda",
        r"👉 C:\ProgramData\anaconda3\conda",
        r"👉 C:\ProgramData\Anaconda3\conda.bat",
        r"👉 C:\ProgramData\anaconda3\conda.bat",
        r"👉 C:\ProgramData\Miniconda3\condabin\conda.exe",
        r"👉 C:\ProgramData\miniconda3\condabin\conda.exe",
        r"👉 C:\ProgramData\Miniconda3\condabin\conda",
        r"👉 C:\ProgramData\miniconda3\condabin\conda",
        r"👉 C:\ProgramData\Miniconda3\condabin\conda.bat",
        r"👉 C:\ProgramData\miniconda3\condabin\conda.bat",
        r"👉 C:\ProgramData\Miniconda3\Scripts\conda.exe",
        r"👉 C:\ProgramData\miniconda3\Scripts\conda.exe",
        r"👉 C:\ProgramData\Miniconda3\Scripts\conda",
        r"👉 C:\ProgramData\miniconda3\Scripts\conda",
        r"👉 C:\ProgramData\Miniconda3\Scripts\conda.bat",
        r"👉 C:\ProgramData\miniconda3\Scripts\conda.bat",
        r"👉 C:\ProgramData\Miniconda3\conda.exe",
        r"👉 C:\ProgramData\miniconda3\conda.exe",
        r"👉 C:\ProgramData\Miniconda3\conda",
        r"👉 C:\ProgramData\miniconda3\conda",
        r"👉 C:\ProgramData\Miniconda3\conda.bat",
        r"👉 C:\ProgramData\miniconda3\conda.bat",
    ]
    for path in paths:
        assert path in excinfo.value.args[0]


def test_find_windows_path_returns_existing_mamba_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "os.path.exists",
        lambda path: "mambaforge" in path and str(path).endswith("mamba.exe"),
    )
    found = _find_windows_path("mamba")
    assert found.endswith(r"mambaforge\condabin\mamba.exe")


def test_find_windows_path_returns_existing_micromamba_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "os.path.exists",
        lambda path: "micromamba" in path and str(path).endswith("micromamba.exe"),
    )
    found = _find_windows_path("micromamba")
    assert found.endswith(r"Micromamba\condabin\micromamba.exe")


@contextmanager
def set_env_var(key: str, value: str) -> Generator[None, None, None]:
    original_value = os.environ.get(key)
    os.environ[key] = value
    try:
        yield
    finally:
        if original_value is None:
            del os.environ[key]
        else:
            os.environ[key] = original_value


@pytest.mark.skipif(
    os.name == "nt",
    reason="On Windows it will search for Conda because of `_maybe_exe`.",
)
def test_maybe_conda_run() -> None:
    with set_env_var("CONDA_EXE", "conda"):
        result = _maybe_conda_run("conda", "my_env", None)
        assert result == ["conda", "run", "--name", "my_env"]

    p = Path("/path/to/env")
    with set_env_var("CONDA_EXE", "conda"):
        result = _maybe_conda_run("conda", None, p)
        assert result == ["conda", "run", "--prefix", str(p)]

    with set_env_var("MAMBA_EXE", "mamba"):
        result = _maybe_conda_run("mamba", "my_env", None)
        assert result == ["mamba", "run", "--name", "my_env"]


def test_maybe_conda_run_without_executable_returns_empty() -> None:
    assert _maybe_conda_run(None, "my_env", None) == []


def test_maybe_conda_run_without_active_environment_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    assert _maybe_conda_run("conda", None, None) == []


def test_maybe_conda_run_uses_python_prefix_for_active_environment(
    conda_cli: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = Path(sys.executable)
    prefix = exe.parent if os.name == "nt" else exe.parent.parent
    monkeypatch.setenv("CONDA_PREFIX", str(prefix))
    assert _maybe_conda_run("conda", None, None) == [
        conda_cli,
        "run",
        "--prefix",
        str(prefix),
    ]


@pytest.mark.parametrize("prefix_kind", ["root", "managed", "foreign"])
def test_maybe_conda_run_with_mamba_root_only(
    prefix_kind: str,
    conda_cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "mamba-root"
    prefix = root if prefix_kind == "root" else tmp_path / "other-prefix"
    if prefix_kind == "managed":
        (prefix / "conda-meta").mkdir(parents=True)
    exe = prefix / ("python.exe" if os.name == "nt" else "bin/python")
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("MAMBA_ROOT_PREFIX", str(root))

    expected = (
        [] if prefix_kind == "foreign" else [conda_cli, "run", "--prefix", str(prefix)]
    )
    assert _maybe_conda_run("conda", None, None) == expected


@pytest.fixture
def conda_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Make executable discovery deterministic without running Conda."""
    executable = str(tmp_path / "conda")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("CONDA_EXE", executable)
    monkeypatch.delenv("MAMBA_EXE", raising=False)
    monkeypatch.delenv("CONDA_ROOT", raising=False)
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    monkeypatch.setattr(
        cli,
        "_conda_info",
        lambda _: {"root_prefix": str(tmp_path), "envs_dirs": [str(tmp_path / "envs")]},
    )
    return executable


@pytest.mark.parametrize("target", ["name", "prefix"])
def test_maybe_create_conda_env_args_creates_env(
    target: str,
    tmp_path: Path,
    conda_cli: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    name = "brand-new" if target == "name" else None
    prefix = tmp_path / "brand-new" if target == "prefix" else None
    with patch("subprocess.run") as run:
        args = _maybe_create_conda_env_args("conda", name, prefix)

    assert args == [f"--{target}", name or str(prefix)]
    run.assert_called_once_with([conda_cli, "create", "--yes", *args], check=True)
    assert "Creating empty conda environment" in capsys.readouterr().out


@pytest.mark.parametrize("target", ["name", "prefix", "lock-local", "lock-only"])
def test_install_dry_run_new_conda_environment(
    target: str,
    conda_cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - conda: zlib\n  - pip: example-pip\n")
    prefix = tmp_path / "brand-new"
    lock_file = tmp_path / "conda-lock.yml"
    lock_file.touch()
    args = ["-p", str(prefix)] if target == "prefix" else ["-n", "brand-new"]
    if target.startswith("lock-"):
        args += ["--conda-lock-file", str(lock_file)]
    if target == "lock-local":
        (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", "install", str(req), "--dry-run", "--no-uv", "--verbose", *args],
    )
    with patch("subprocess.run") as run:
        main()

    run.assert_not_called()
    out = capsys.readouterr().out
    if target.startswith("lock-"):
        assert "conda-lock install --name brand-new --conda conda" in out
        assert "No environment was created" in out
        assert "Installing conda dependencies" not in out
        assert "Installing pip dependencies" not in out
    else:
        assert "Creating empty conda environment" in out
        option = "name" if target == "name" else "prefix"
        assert f"{conda_cli} create --yes --{option} " in out
        assert "Installing pip dependencies" in out
    if target == "lock-only":
        assert "Installing project" not in out
    else:
        display_prefix = prefix if target == "prefix" else Path("<conda-env:brand-new>")
        python = display_prefix / ("python.exe" if os.name == "nt" else "bin/python")
        assert f"{python} -m pip install" in out


@pytest.mark.parametrize(
    "mode",
    ["legacy", "other-platform", "repair", "omit-pip", "skip-name", "all"],
)
def test_partial_lock_dry_run_from_active_sources(
    tmp_path: Path,
    conda_cli: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text(
        "dependencies:\n"
        "  - pip: some-pkg[extra] >=2 ; python_version >= '3.10'\n"
        "  - pip: transitive_pkg\n  - conda: conda-alt\n    pip: paired-pkg >=2\n"
        "  - conda: wrong-alt  # [win]\n    pip: active-pkg >=2\n"
        "  - pip: on-win  # [win]\n  - pip: unlisted\n"
        "optional_dependencies:\n  requested:\n    - pip: optional-pkg =1\n"
        "  dormant:\n    - pip: dormant-pkg\n",
    )
    lock = tmp_path / "conda-lock.yml"
    scope = "osx-arm64" if mode == "other-platform" else "linux-64"
    names = "SOME.PKG transitive-pkg paired-pkg active-pkg on-win optional-pkg dormant-pkg not-declared".split()
    skipped = json.dumps({scope: names})
    metadata = (
        "metadata: {}\n"
        if mode == "legacy"
        else f"metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: '{skipped}'\n"
    )
    lock.write_text(
        "# File generated with: `unidep conda-lock --skip-dependency some-pkg`\n"
        f"{metadata}package:\n"
        "  - {name: TRANSITIVE-PKG, manager: pip, platform: linux-64, version: '1'}\n"
        "  - {name: some-pkg, manager: pip, platform: win-64, version: '2'}\n"
        "  - {name: conda-alt, manager: conda, platform: linux-64, version: '2'}\n"
        "  - {name: wrong-alt, manager: conda, platform: linux-64, version: '2'}\n",
    )
    command = (
        ["install-all", "-d", str(tmp_path)]
        if mode == "all"
        else ["install", f"{req}[requested]"]
    )
    monkeypatch.setattr(cli, "identify_current_platform", lambda: "linux-64")
    flags = "-n target --dry-run --skip-local --no-uv --ignore-pin some-pkg[extra] --overwrite-pin optional-pkg=4".split()
    flags += {
        "omit-pip": ["--skip-pip"],
        "skip-name": ["--skip-dependency", "SOME_PKG"],
    }.get(mode, [])
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", *command, "-f", str(lock), *flags],
    )
    with patch("subprocess.run") as run:
        main()
    run.assert_not_called()
    out = capsys.readouterr().out
    assert "Creating conda environment" in out
    if mode in {"legacy", "other-platform", "omit-pip"}:
        assert "Installing pip dependencies" not in out
    else:
        assert f"{conda_cli} run --name target" in out
        assert " -m pip install " in out
        assert ("some-pkg[extra]; python_version >= '3.10'" in out) == (
            mode != "skip-name"
        )
        assert "active-pkg >=2" in out
        assert ("optional-pkg ==4" in out) == (mode != "all")
    for ignored in [
        "dormant-pkg",
        "not-declared",
        "unlisted",
        "transitive_pkg",
        "paired-pkg",
        "on-win",
    ]:
        assert ignored not in out


def test_install_uses_python_from_existing_prefix(
    conda_cli: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - pip: example-pip\n")
    prefix = tmp_path / "existing-env"
    python = prefix / ("python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True)
    python.touch()
    with patch("subprocess.run") as run:
        _install_command(
            req,
            conda_executable="conda",
            conda_env_name=None,
            conda_env_prefix=prefix,
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_conda=True,
        )

    run.assert_called_once_with(
        [
            conda_cli,
            "run",
            "--prefix",
            str(prefix),
            str(python),
            "-m",
            "pip",
            "install",
            "example-pip",
        ],
        check=True,
    )
    assert "All dependencies installed successfully" in capsys.readouterr().out


def test_install_without_pip_work_does_not_resolve_python(tmp_path: Path) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - pip: example-pip\n")
    # The prefix has no interpreter. A real install must not inspect it
    # when there are no pip or local targets to install.
    with patch("subprocess.run") as run:
        _install_command(
            req,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=tmp_path / "new-prefix",
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_conda=True,
            skip_pip=True,
        )

    run.assert_not_called()


@pytest.mark.parametrize(
    "operation",
    [
        "dependencies",
        "lock",
        "named-pip",
        pytest.param(
            "explicit",
            marks=pytest.mark.skipif(os.name == "nt", reason="Unix executable lookup"),
        ),
    ],
)
def test_install_reports_required_conda_executable(
    operation: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("CONDA_EXE", raising=False)
    monkeypatch.delenv("MAMBA_EXE", raising=False)
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - conda: zlib\n  - pip: example-pip\n")
    args = ["unidep", "install", str(req), "-n", "brand-new"]
    if operation == "lock":
        args += ["--conda-lock-file", str(tmp_path / "conda-lock.yml")]
    elif operation == "named-pip":
        args += ["--skip-conda"]
    elif operation == "explicit":
        args += ["--conda-executable", "conda"]
    monkeypatch.setattr(sys, "argv", args)

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    assert "conda executable" in capsys.readouterr().err.lower()


def test_install_reports_missing_target_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - pip: example-pip\n")
    prefix = tmp_path / "missing-env"
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", "install", str(req), "--skip-conda", "-p", str(prefix)],
    )
    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "Python executable" in error
    assert str(prefix) in error


@pytest.mark.parametrize("command", ["install", "install-all"])
@pytest.mark.parametrize("flag", ["--skip-conda", "--dry-run", None])
def test_cli_checks_conda_prefix_only_for_real_conda_installs(
    command: str,
    flag: str | None,
    conda_cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text("dependencies:\n  - pip: example-pip\n")
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "other-conda-prefix"))
    project_arg = [str(req)] if command == "install" else ["--directory", str(tmp_path)]
    flags = [flag] if flag else []
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", command, "--skip-local", "--no-uv", *flags, *project_arg],
    )
    if flag:
        with patch("subprocess.run") as run:
            main()
        if flag == "--skip-conda":
            run.assert_called_once_with(
                [sys.executable, "-m", "pip", "install", "example-pip"],
                check=True,
            )
        else:
            run.assert_not_called()
        captured = capsys.readouterr()
        assert "Installing pip dependencies" in captured.out
        assert conda_cli not in captured.out.split("Installing pip dependencies", 1)[1]
        assert not captured.err
    else:
        with (
            pytest.warns(UserWarning, match="not in the active Conda environment"),
            pytest.raises(SystemExit) as exc,
        ):
            main()
        assert exc.value.code == 1


def test_pip_rejects_multiple_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["unidep", "pip", "-f", "a", "-f", "b"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "accepts at most one `--file`" in capsys.readouterr().err


def test_conda_formats_multiplatform_selectors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text(
        "pip_indices:\n  - https://${UNIDEP_TEST_TOKEN}@example/simple/\n"
        "dependencies:\n  - conda: shared\n  - conda: linux-dep  # [linux]\n  - conda: osx-dep  # [osx]\n",
    )
    monkeypatch.delenv("UNIDEP_TEST_TOKEN", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "unidep",
            "conda",
            "-f",
            str(req),
            "-p",
            "linux-64",
            "-p",
            "osx-arm64",
            "--separator",
            r"\n",
        ],
    )
    main()
    assert capsys.readouterr().out.splitlines() == [
        "sel(linux): linux-dep",
        "shared",
        "sel(osx): osx-dep",
    ]


@pytest.mark.parametrize("command", ["pip-compile", "conda-lock"])
def test_cli_requires_extra_flag_separator(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "requirements.yaml").write_text("dependencies: [example]\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", command, "--directory", str(tmp_path), "stray"],
    )
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert (
        f"Separate extra flags with `--` for `unidep {command}`."
        in capsys.readouterr().err
    )
    assert not (tmp_path / "requirements.in").exists()
    assert not (tmp_path / "tmp.environment.yaml").exists()


def test_unidep_merge_cli_optional_dependencies(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              docs:
                - sphinx
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unidep._cli import main; main()",
            "merge",
            "--directory",
            str(tmp_path),
            "--depth",
            "0",
            "--output",
            str(output_file),
            "--optional-dependencies",
            "docs",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )

    assert result.returncode == 0
    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - sphinx" in merged


def test_unidep_merge_cli_all_optional_dependencies(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              docs:
                - sphinx
              test:
                - pytest
            """,
        ),
    )
    output_file = tmp_path / "environment.yaml"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unidep._cli import main; main()",
            "merge",
            "--directory",
            str(tmp_path),
            "--depth",
            "0",
            "--output",
            str(output_file),
            "--all-optional-dependencies",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )

    assert result.returncode == 0
    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - sphinx" in merged
    assert "  - pytest" in merged


def test_unidep_merge_cli_rejects_unknown_optional_dependency_group(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            optional_dependencies:
              docs:
                - sphinx
            """,
        ),
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unidep._cli import main; main()",
            "merge",
            "--directory",
            str(tmp_path),
            "--depth",
            "0",
            "--optional-dependencies",
            "dev",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )

    assert result.returncode == 1
    assert "Unknown optional dependency group(s): `dev`" in result.stdout
    assert "Valid groups: `docs`." in result.stdout


def test_unidep_merge_cli_rejects_mutually_exclusive_optional_flags(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        textwrap.dedent(
            """\
            optional_dependencies:
              docs:
                - sphinx
            """,
        ),
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unidep._cli import main; main()",
            "merge",
            "--directory",
            str(tmp_path),
            "--depth",
            "0",
            "--optional-dependencies",
            "docs",
            "--all-optional-dependencies",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=False,
    )

    assert result.returncode == 2
    assert "not allowed with argument" in result.stderr


def test_unidep_merge_cli_optional_dependencies_across_multiple_files(
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project1.mkdir()
    (project1 / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            dependencies:
              - numpy
            optional_dependencies:
              docs:
                - sphinx
            """,
        ),
    )

    project2 = tmp_path / "project2"
    project2.mkdir()
    (project2 / "requirements.yaml").write_text(
        textwrap.dedent(
            """\
            dependencies:
              - pandas
            optional_dependencies:
              test:
                - pytest
            """,
        ),
    )

    output_file = tmp_path / "environment.yaml"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from unidep._cli import main; main()",
            "merge",
            "--directory",
            str(tmp_path),
            "--depth",
            "1",
            "--output",
            str(output_file),
            "--optional-dependencies",
            "test",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
    )

    assert result.returncode == 0
    merged = output_file.read_text()
    assert "  - numpy" in merged
    assert "  - pandas" in merged
    assert "  - pytest" in merged
    assert "  - sphinx" not in merged
