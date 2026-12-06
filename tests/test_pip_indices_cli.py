"""Tests for pip_indices CLI functionality to achieve 100% coverage."""

from __future__ import annotations

import ntpath
import os
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path  # noqa: TC003
from unittest.mock import MagicMock, patch

import pytest
import yaml

from unidep._cli import _install_command, main
from unidep._conda_env import create_conda_env_specification
from unidep._pip_indices import (
    MissingPipIndexEnvironmentVariablesError,
    build_pip_index_arguments,
    prepare_pip_index_arguments,
)


def test_index_overrides_are_literal_and_keep_ambient_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = r"literal$OTHER\1"
    template = "https://$TOKEN@example.test/${TOKEN}/${OTHER}/simple/"
    monkeypatch.setenv("TOKEN", "ambient")
    monkeypatch.setenv("OTHER", "fallback")

    args = prepare_pip_index_arguments(
        [template],
        env_overrides={"TOKEN": value},
    )
    assert args.installer == [
        "--index-url",
        f"https://{value}@example.test/{value}/fallback/simple/",
    ]
    assert args.display == ["--index-url", template]


def test_ambient_index_env_uses_platform_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = "https://example.test/%UNIDEP_TEST_TOKEN%/simple/"
    monkeypatch.setenv("UNIDEP_TEST_TOKEN", "ambient")
    monkeypatch.setattr(os.path, "expandvars", ntpath.expandvars)
    args = prepare_pip_index_arguments([template])
    assert args.installer == ["--index-url", "https://example.test/ambient/simple/"]
    assert args.display == ["--index-url", template]


@pytest.mark.parametrize("dry_run", [False, True])
def test_missing_ambient_index_var_stops_conda_and_helper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dry_run: bool,  # noqa: FBT001
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text(
        textwrap.dedent("""\
        pip_indices:
          - https://example.test/$HELPER_TOKEN/simple/
          - https://other.test/$MISSING_AMBIENT/simple/
        env_vars: {HELPER_TOKEN: {command: [refresh-index], refresh: always}}
        dependencies: [numpy, {pip: private-package}]
        """),
    )
    monkeypatch.delenv("HELPER_TOKEN", raising=False)
    monkeypatch.delenv("MISSING_AMBIENT", raising=False)
    result = subprocess.CompletedProcess(("refresh-index",), 0, b"synthetic\n")
    expected = (
        nullcontext()
        if dry_run
        else pytest.raises(
            MissingPipIndexEnvironmentVariablesError,
            match="MISSING_AMBIENT",
        )
    )
    with (
        patch("unidep._cli._maybe_exe", return_value="micromamba"),
        patch("subprocess.run", return_value=result) as run,
        expected,
    ):
        _install_command(
            req,
            conda_executable="micromamba",
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=dry_run,
            editable=False,
            skip_local=True,
        )
    run.assert_not_called()
    if dry_run:
        err = capsys.readouterr().err
        assert (
            "Unresolved environment variable(s) MISSING_AMBIENT in pip_indices" in err
        )
        assert "HELPER_TOKEN would be resolved by env_vars command(s)" in err


def test_mixed_index_credentials_preserve_native_ambient_expansion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text(
        textwrap.dedent("""\
        pip_indices:
          - https://example.test/%AMBIENT%/$HELPER_TOKEN/${OTHER}/simple/
          - https://other.test/%AMBIENT%/simple/
        env_vars:
          HELPER_TOKEN: {command: [refresh-index], refresh: always}
          UNUSED_TOKEN: {command: [must-not-run], refresh: always}
        dependencies: [{pip: private-package}]
        """),
    )
    monkeypatch.setenv("AMBIENT", "native-value")
    monkeypatch.setenv("OTHER", "other-value")
    monkeypatch.setattr(os.path, "expandvars", ntpath.expandvars)
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", "install", str(req), "--skip-conda", "--skip-local", "--no-uv"],
    )
    value = r"literal%AMBIENT%$OTHER\1"
    result = subprocess.CompletedProcess(("refresh-index",), 0, value.encode())
    with patch("subprocess.run", return_value=result) as run:
        main()
    helper, installer = [call.args[0] for call in run.call_args_list]
    assert helper == ("refresh-index",)
    assert installer[installer.index("--index-url") : -1] == [
        "--index-url",
        f"https://example.test/native-value/{value}/other-value/simple/",
        "--extra-index-url",
        "https://other.test/native-value/simple/",
    ]


class TestBuildPipIndexArguments:
    """Test the build_pip_index_arguments function."""

    def test_empty_indices(self) -> None:
        """Test with empty pip_indices list."""
        args = build_pip_index_arguments([])
        assert args == []

    def test_single_index(self) -> None:
        """Test with a single index URL."""
        indices = ["https://pypi.org/simple/"]
        args = build_pip_index_arguments(indices)
        assert args == ["--index-url", "https://pypi.org/simple/"]

    def test_multiple_indices(self) -> None:
        """Test with multiple index URLs."""
        indices = [
            "https://pypi.org/simple/",
            "https://test.pypi.org/simple/",
            "https://private.com/simple/",
        ]
        args = build_pip_index_arguments(indices)
        assert args == [
            "--index-url",
            "https://pypi.org/simple/",
            "--extra-index-url",
            "https://test.pypi.org/simple/",
            "--extra-index-url",
            "https://private.com/simple/",
        ]

    def test_environment_variable_expansion(self) -> None:
        """Test that environment variables are expanded in URLs."""
        # Set environment variables
        os.environ["PIP_USER"] = "testuser"
        os.environ["PIP_PASSWORD"] = "testpass"  # noqa: S105

        try:
            indices = [
                "https://${PIP_USER}:${PIP_PASSWORD}@private.com/simple/",
                "https://public.com/simple/",
            ]
            args = build_pip_index_arguments(indices)

            assert args == [
                "--index-url",
                "https://testuser:testpass@private.com/simple/",
                "--extra-index-url",
                "https://public.com/simple/",
            ]
        finally:
            # Clean up
            del os.environ["PIP_USER"]
            del os.environ["PIP_PASSWORD"]

    def test_missing_environment_variable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test handling of missing environment variables."""
        monkeypatch.delenv("NONEXISTENT_VAR", raising=False)

        indices = ["https://${NONEXISTENT_VAR}@private.com/simple/"]

        with pytest.raises(
            ValueError,
            match=r"NONEXISTENT_VAR.*pip_indices",
        ):
            build_pip_index_arguments(indices)

        assert build_pip_index_arguments(indices, dry_run=True) == [
            "--index-url",
            *indices,
        ]

    def test_complex_environment_variables(self) -> None:
        """Test complex environment variable patterns."""
        os.environ["DOMAIN"] = "example.com"
        os.environ["PORT"] = "8080"

        try:
            indices = [
                "https://${DOMAIN}:${PORT}/simple/",
                "https://backup.${DOMAIN}/simple/",
            ]
            args = build_pip_index_arguments(indices)

            assert args == [
                "--index-url",
                "https://example.com:8080/simple/",
                "--extra-index-url",
                "https://backup.example.com/simple/",
            ]
        finally:
            del os.environ["DOMAIN"]
            del os.environ["PORT"]


class TestPipInstallLocalWithIndices:
    """Test pip install with custom indices."""

    @patch("unidep._cli.subprocess.run")
    @patch("unidep._cli.shutil.which")
    def test_pip_install_with_indices(
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        """Test that pip install uses the correct index arguments."""
        from unidep._cli import _pip_install_local

        mock_which.return_value = "/usr/bin/pip"
        mock_run.return_value = MagicMock(returncode=0)

        # Call with explicit index arguments
        _pip_install_local(
            "test_package",
            editable=False,
            dry_run=False,
            python_executable="/usr/bin/python",
            conda_run=[],
            no_uv=True,
            index_args=prepare_pip_index_arguments(
                ["https://pypi.org/simple/", "https://test.pypi.org/simple/"],
            ),
            flags=["--no-deps"],
        )

        # Verify the command includes index arguments
        call_args = mock_run.call_args[0][0]
        assert "--index-url" in call_args
        assert "https://pypi.org/simple/" in call_args
        assert "--extra-index-url" in call_args
        assert "https://test.pypi.org/simple/" in call_args

    @patch("unidep._cli.subprocess.run")
    @patch("unidep._cli.shutil.which")
    def test_uv_install_with_indices(
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
    ) -> None:
        """Test that uv install uses the correct index arguments."""
        from unidep._cli import _pip_install_local

        # Mock uv as the installer
        def which_side_effect(cmd: str) -> str | None:
            if cmd == "uv":
                return "/usr/bin/uv"
            return None

        mock_which.side_effect = which_side_effect
        mock_run.return_value = MagicMock(returncode=0)

        # Call with explicit index arguments
        _pip_install_local(
            "test_package",
            editable=False,
            dry_run=False,
            python_executable="/usr/bin/python",
            conda_run=[],
            no_uv=False,  # Enable uv
            index_args=prepare_pip_index_arguments(["https://private.com/simple/"]),
            flags=["--no-deps"],
        )

        # Verify uv command includes index arguments
        call_args = mock_run.call_args[0][0]
        assert "uv" in call_args
        assert "pip" in call_args
        assert "install" in call_args
        assert "--index-url" in call_args
        assert "https://private.com/simple/" in call_args


class TestCondaEnvWithPipRepositories:
    """Test conda environment generation with pip-repositories."""

    def test_write_env_with_pip_repositories(self, tmp_path: Path) -> None:
        """Test that `pip-repositories` is written to environment.yaml."""
        from unidep._conda_env import CondaEnvironmentSpec, write_conda_environment_file

        env_spec = CondaEnvironmentSpec(
            channels=["conda-forge"],
            pip_indices=[
                "https://pypi.org/simple/",
                "https://private.company.com/simple/",
            ],
            platforms=["linux-64"],
            conda=["python=3.11"],
            pip=["requests"],
        )

        env_file = tmp_path / "environment.yaml"
        write_conda_environment_file(env_spec, env_file, name="test_env")

        content = env_file.read_text()
        assert "pip-repositories:" in content
        assert "https://pypi.org/simple/" in content
        assert "https://private.company.com/simple/" in content

        # Verify order is preserved
        lines = content.split("\n")
        repo_lines = [
            line for line in lines if "https://" in line and "simple/" in line
        ]
        assert "pypi.org" in repo_lines[0]
        assert "private.company.com" in repo_lines[1]

    def test_write_env_without_pip_repositories(self, tmp_path: Path) -> None:
        """Test environment.yaml without `pip-repositories` when the list is empty."""
        from unidep._conda_env import CondaEnvironmentSpec, write_conda_environment_file

        env_spec = CondaEnvironmentSpec(
            channels=["conda-forge"],
            pip_indices=[],  # Empty list
            platforms=["linux-64"],
            conda=["python=3.11"],
            pip=["requests"],
        )

        env_file = tmp_path / "environment.yaml"
        write_conda_environment_file(env_spec, env_file, name="test_env")

        content = env_file.read_text()
        assert "pip-repositories:" not in content


class TestCreateCondaEnvSpecificationCompatibility:
    """Test compatibility paths in create_conda_env_specification."""

    def test_accepts_string_keyword_pip_indices(self) -> None:
        """Test pip_indices passed as a single string keyword."""
        env_spec = create_conda_env_specification(
            [],
            [],
            platforms=["linux-64"],
            pip_indices="https://pypi.org/simple/",
        )

        assert env_spec.platforms == ["linux-64"]
        assert env_spec.pip_indices == ("https://pypi.org/simple/",)

    def test_accepts_legacy_positional_selector(self) -> None:
        """Test the older positional selector calling convention."""
        env_spec = create_conda_env_specification([], [], ["linux-64"], "comment")

        assert env_spec.platforms == ["linux-64"]
        assert env_spec.pip_indices == ()

    def test_accepts_legacy_positional_pip_indices_and_selector(self) -> None:
        """Test the fully positional legacy calling convention."""
        env_spec = create_conda_env_specification(
            [],
            [],
            ["https://pypi.org/simple/"],
            ["linux-64"],
            "comment",
        )

        assert env_spec.platforms == ["linux-64"]
        assert env_spec.pip_indices == ("https://pypi.org/simple/",)

    def test_rejects_missing_platforms_argument(self) -> None:
        """Test that platforms remain required."""
        with pytest.raises(TypeError, match="Missing required `platforms` argument."):
            create_conda_env_specification([], [])

    def test_rejects_too_many_positionals_with_platforms_keyword(self) -> None:
        """Test too many positional arguments when platforms is keyword-only."""
        with pytest.raises(
            TypeError,
            match="Too many positional arguments",
        ):
            create_conda_env_specification(
                [],
                [],
                ["https://pypi.org/simple/"],
                "comment",
                platforms=["linux-64"],
            )

    def test_rejects_duplicate_pip_indices_with_platforms_keyword(self) -> None:
        """Test duplicate positional and keyword pip_indices."""
        with pytest.raises(
            TypeError,
            match="`pip_indices` was provided both positionally and by keyword.",
        ):
            create_conda_env_specification(
                [],
                [],
                ["https://pypi.org/simple/"],
                platforms=["linux-64"],
                pip_indices=["https://test.pypi.org/simple/"],
            )

    def test_rejects_duplicate_pip_indices_in_legacy_two_argument_form(self) -> None:
        """Test duplicate pip_indices in the legacy two-argument form."""
        with pytest.raises(
            TypeError,
            match="`pip_indices` was provided both positionally and by keyword.",
        ):
            create_conda_env_specification(
                [],
                [],
                ["https://pypi.org/simple/"],
                ["linux-64"],
                pip_indices=["https://test.pypi.org/simple/"],
            )

    def test_rejects_duplicate_pip_indices_in_legacy_three_argument_form(
        self,
    ) -> None:
        """Test duplicate pip_indices in the legacy three-argument form."""
        with pytest.raises(
            TypeError,
            match="`pip_indices` was provided both positionally and by keyword.",
        ):
            create_conda_env_specification(
                [],
                [],
                ["https://pypi.org/simple/"],
                ["linux-64"],
                "comment",
                pip_indices=["https://test.pypi.org/simple/"],
            )

    def test_rejects_too_many_legacy_positional_arguments(self) -> None:
        """Test too many positional arguments in the legacy form."""
        with pytest.raises(
            TypeError,
            match="Too many positional arguments",
        ):
            create_conda_env_specification(
                [],
                [],
                ["https://pypi.org/simple/"],
                ["linux-64"],
                "comment",
                "extra",
            )


class TestInstallCommandWithIndices:
    """Test the install command with pip_indices."""

    @patch("unidep._cli.subprocess.run")
    @patch("unidep._cli._maybe_conda_executable")
    @patch("unidep._cli._use_uv")
    def test_install_command_with_pip_indices(
        self,
        mock_use_uv: MagicMock,
        mock_conda: MagicMock,
        mock_run: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test install command properly passes pip_indices to pip install."""
        from unidep._cli import _install_command

        # Setup mocks
        mock_use_uv.return_value = False  # Don't use uv
        mock_conda.return_value = None  # No conda
        mock_run.return_value = MagicMock(returncode=0)

        # Create a requirements file with pip_indices
        req_file = tmp_path / "requirements.yaml"
        req_file.write_text("""
name: test_project
pip_indices:
  - https://pypi.org/simple/
  - https://private.com/simple/
dependencies:
  - pip: requests
  - pip: private-package
""")

        # Run install command
        _install_command(
            req_file,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_local=True,
            skip_pip=False,
            skip_conda=True,
            no_dependencies=False,
            no_uv=True,
            verbose=False,
        )

        # Check that pip was called with index arguments
        pip_call_found = False
        for call in mock_run.call_args_list:
            args = call[0][0] if call[0] else []
            if "pip" in args and "install" in args:
                pip_call_found = True
                assert "--index-url" in args
                assert "https://pypi.org/simple/" in args
                assert "--extra-index-url" in args
                assert "https://private.com/simple/" in args
                break

        assert pip_call_found, "pip install was not called with indices"

    @patch("unidep._cli.subprocess.run")
    @patch("unidep._cli._maybe_conda_executable")
    @patch("unidep._cli._use_uv")
    def test_install_command_with_uv_and_indices(
        self,
        mock_use_uv: MagicMock,
        mock_conda: MagicMock,
        mock_run: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Test install command with uv properly passes pip_indices."""
        from unidep._cli import _install_command

        # Setup mocks
        mock_use_uv.return_value = True  # Use uv
        mock_conda.return_value = None  # No conda
        mock_run.return_value = MagicMock(returncode=0)

        # Create a requirements file with pip_indices
        req_file = tmp_path / "requirements.yaml"
        req_file.write_text("""
name: test_project
pip_indices:
  - https://private.com/simple/
dependencies:
  - pip: private-package
""")

        # Run install command
        _install_command(
            req_file,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_local=True,
            skip_pip=False,
            skip_conda=True,
            no_dependencies=False,
            no_uv=False,  # Allow uv
            verbose=False,
        )

        # Check that uv was called with index arguments
        uv_call_found = False
        for call in mock_run.call_args_list:
            args = call[0][0] if call[0] else []
            if "uv" in args and "pip" in args and "install" in args:
                uv_call_found = True
                assert "--index-url" in args
                assert "https://private.com/simple/" in args
                break

        assert uv_call_found, "uv pip install was not called with indices"


class TestPipIndicesIntegration:
    """Integration tests for pip_indices throughout the workflow."""

    @pytest.mark.parametrize("command", ["install", "install-all"])
    @pytest.mark.parametrize("opt_out", [False, True])
    def test_install_reports_env_errors_without_traceback(
        self,
        command: str,
        opt_out: bool,  # noqa: FBT001
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Report missing variables and failed resolver commands without tracebacks."""
        project = tmp_path / "project"
        project.mkdir()
        (project / "requirements.yaml").write_text(
            textwrap.dedent(
                """\
                pip_indices:
                  - https://${PRIVATE_INDEX_TOKEN}@private.example/simple/
                env_vars:
                  PRIVATE_INDEX_TOKEN:
                    command: [nonexistent-unidep-test-env-resolver]
                dependencies:
                  - pip: private-package
                """,
            ),
        )
        monkeypatch.delenv("PRIVATE_INDEX_TOKEN", raising=False)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "unidep",
                command,
                *(
                    ["--directory", str(tmp_path), "--depth", "1"]
                    if command == "install-all"
                    else [str(project)]
                ),
                "--skip-conda",
                "--skip-local",
                *(["--no-env-commands"] if opt_out else []),
            ],
        )

        with pytest.raises(SystemExit) as excinfo:
            main()

        captured = capsys.readouterr()
        assert excinfo.value.code == 1
        (error,) = captured.err.splitlines()
        assert "PRIVATE_INDEX_TOKEN" in error
        assert (
            "Unresolved environment variable" if opt_out else "was not found"
        ) in error
        assert "nonexistent-unidep-test-env-resolver" not in error

    def test_full_workflow_with_indices(self, tmp_path: Path) -> None:
        """Test complete workflow from parsing to environment generation."""
        from unidep._conda_env import (
            create_conda_env_specification,
            write_conda_environment_file,
        )
        from unidep._dependencies_parsing import parse_requirements

        # Create a requirements file with pip_indices
        req_file = tmp_path / "requirements.yaml"
        req_file.write_text("""
name: test_project
channels:
  - conda-forge
pip_indices:
  - https://pypi.org/simple/
  - https://test.pypi.org/simple/
dependencies:
  - python=3.11
  - pip: requests
  - pip: pytest
platforms:
  - linux-64
  - osx-arm64
""")

        # Parse requirements
        parsed = parse_requirements(req_file)
        assert len(parsed.pip_indices) == 2
        assert parsed.pip_indices[0] == "https://pypi.org/simple/"
        assert parsed.pip_indices[1] == "https://test.pypi.org/simple/"

        # Create conda env specification
        env_spec = create_conda_env_specification(
            parsed.dependency_entries,
            parsed.channels,
            parsed.platforms,
            pip_indices=parsed.pip_indices,
        )

        assert env_spec.pip_indices == parsed.pip_indices

        # Write environment file
        env_file = tmp_path / "environment.yaml"
        write_conda_environment_file(env_spec, env_file)

        # Verify the output
        content = env_file.read_text()
        assert "pip-repositories:" in content
        assert "- https://pypi.org/simple/" in content
        assert "- https://test.pypi.org/simple/" in content

    @patch("unidep._conda_lock._run_conda_lock")
    def test_conda_lock_with_pip_indices(
        self,
        mock_run_lock: MagicMock,
        tmp_path: Path,
    ) -> None:
        """Check the actual environment spec passed to the lock runner."""
        from unidep._conda_lock import _conda_lock_global

        req_file = tmp_path / "requirements.yaml"
        req_file.write_text("""\
channels:
  - conda-forge
pip_indices:
  - https://pypi.org/simple/
  - https://private.com/simple/
dependencies:
  - pip: requests
""")
        (tmp_path / "conda-lock.yml").write_text("metadata: {platforms: [linux-64]}\n")

        _conda_lock_global(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            platforms=["linux-64"],
            verbose=False,
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            check_input_hash=False,
            extra_flags=[],
            lockfile="conda-lock.yml",
        )

        mock_run_lock.assert_called_once()
        env_file = mock_run_lock.call_args.args[0]
        assert yaml.safe_load(env_file.read_text())["pip-repositories"] == [
            "https://pypi.org/simple/",
            "https://private.com/simple/",
        ]

    def test_merge_command_with_indices(self, tmp_path: Path) -> None:
        """Test unidep merge command with pip_indices."""
        from unidep._cli import _merge_command

        # Create requirements file
        req_file = tmp_path / "requirements.yaml"
        req_file.write_text("""
name: test
channels:
  - conda-forge
pip_indices:
  - https://private.com/simple/
dependencies:
  - numpy
""")

        output_file = tmp_path / "environment.yaml"

        # Run merge command
        _merge_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            name="merged_env",
            output=output_file,
            stdout=False,
            selector="sel",
            platforms=[],
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            verbose=False,
        )

        # Check output file
        assert output_file.exists()
        content = output_file.read_text()
        assert "pip-repositories:" in content
        assert "https://private.com/simple/" in content
