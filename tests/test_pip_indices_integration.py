"""Exercise pip indices through UniDep's install, merge, and lock paths."""

from __future__ import annotations

import subprocess
import sys
from contextlib import nullcontext
from textwrap import dedent
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import yaml

from unidep._cli import _install_command, _merge_command, main
from unidep._conda_lock import _conda_lock_global
from unidep._pip_indices import MissingPipIndexEnvironmentVariablesError

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

PRIVATE_INDEX = "https://user:${UNIDEP_TEST_TOKEN}@private.example/simple/"
PUBLIC_INDEX = "https://pypi.org/simple/"


@pytest.fixture
def index_projects(tmp_path: Path) -> list[Path]:
    first = tmp_path / "requirements.yaml"
    first.write_text(
        dedent(f"""\
        pip_indices:
          - {PRIVATE_INDEX}
        dependencies:
          - pip: private-package
        """),
    )
    second = tmp_path / "second" / "requirements.yaml"
    second.parent.mkdir()
    second.write_text(
        dedent(f"""\
        pip_indices:
          - {PUBLIC_INDEX}
          - {PRIVATE_INDEX}
        dependencies:
          - pip: public-package
        """),
    )
    return [first, second]


@pytest.fixture
def index_command_projects(index_projects: list[Path]) -> list[Path]:
    first = index_projects[0]
    first.write_text(
        first.read_text()
        + "env_vars: {UNIDEP_TEST_TOKEN: {command: [refresh-index], refresh: always}}\n",
    )
    return index_projects


@patch("subprocess.run")
def test_merge_preserves_unset_indices_in_file_order(
    run: MagicMock,
    index_command_projects: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("UNIDEP_TEST_TOKEN", raising=False)
    output = tmp_path / "environment.yaml"
    _merge_command(
        depth=1,
        directory=tmp_path,
        files=index_command_projects,
        name="merged",
        output=output,
        stdout=False,
        selector="sel",
        platforms=["linux-64"],
        ignore_pins=[],
        skip_dependencies=[],
        overwrite_pins=[],
        verbose=False,
    )

    spec = yaml.safe_load(output.read_text())
    run.assert_not_called()
    assert spec["pip-repositories"] == [PRIVATE_INDEX, PUBLIC_INDEX]
    assert {"pip": ["private-package", "public-package"]} in spec["dependencies"]


@pytest.mark.parametrize("token_is_set", [False, True])
@patch("subprocess.run")
def test_global_lock_validates_indices_before_writing_environment(
    subprocess_run: MagicMock,
    index_command_projects: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    token_is_set: bool,  # noqa: FBT001
) -> None:
    if token_is_set:
        monkeypatch.setenv("UNIDEP_TEST_TOKEN", "example-secret")
        (tmp_path / "conda-lock.yml").write_text("metadata: {platforms: [linux-64]}\n")
    else:
        monkeypatch.delenv("UNIDEP_TEST_TOKEN", raising=False)
    expected = (
        nullcontext()
        if token_is_set
        else pytest.raises(
            MissingPipIndexEnvironmentVariablesError,
            match="UNIDEP_TEST_TOKEN",
        )
    )
    with patch("unidep._conda_lock._run_conda_lock") as run, expected:
        lock, platforms = _conda_lock_global(
            depth=1,
            directory=tmp_path,
            files=index_command_projects,
            platforms=["linux-64"],
            verbose=False,
            check_input_hash=False,
            ignore_pins=[],
            skip_dependencies=[],
            overwrite_pins=[],
            extra_flags=[],
            lockfile="conda-lock.yml",
        )

    subprocess_run.assert_not_called()
    if not token_is_set:
        run.assert_not_called()
        assert not (tmp_path / "tmp.environment.yaml").exists()
        return

    assert lock == tmp_path / "conda-lock.yml"
    assert platforms == ["linux-64"]
    run.assert_called_once()
    environment, destination = run.call_args.args
    assert destination == lock
    assert yaml.safe_load(environment.read_text())["pip-repositories"] == [
        PRIVATE_INDEX,
        PUBLIC_INDEX,
    ]


@pytest.mark.parametrize("command", ["pixi", "pip"])
def test_export_does_not_run_env_commands(
    command: str,
    index_command_projects: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = index_command_projects[0].parent / "pixi.toml"
    flags = ["--output", str(output)] if command == "pixi" else []
    monkeypatch.setenv("UNIDEP_TEST_TOKEN", "ambient-secret")
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", command, "-f", str(index_command_projects[0]), *flags],
    )
    with patch("subprocess.run") as run:
        main()
    run.assert_not_called()
    text = output.read_text() if command == "pixi" else capsys.readouterr().out
    assert "private-package" in text
    assert "ambient-secret" not in text


@pytest.mark.parametrize(
    ("flags", "installs"),
    [
        ([], 2),
        (["--skip-pip"], 1),
        (["--skip-pip", "--skip-local"], 0),
        (["--dry-run"], 0),
        (["--dry-run", "--no-env-commands"], 0),
    ],
)
def test_install_refreshes_only_for_active_indices(
    flags: list[str],
    installs: int,
    index_command_projects: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = index_command_projects[0]
    (project.parent / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    template = PRIVATE_INDEX + "$UNIDEP_TEST_TOKEN/"
    project.write_text(project.read_text().replace(PRIVATE_INDEX, template))
    monkeypatch.delenv("UNIDEP_TEST_TOKEN", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["unidep", "install", str(project), "--skip-conda", "--no-uv", *flags],
    )
    with patch("subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess(
            ("refresh-index",),
            0,
            b"fresh-secret\n",
        )
        main()

    commands = [call.args[0] for call in run.call_args_list]
    assert commands.count(("refresh-index",)) == bool(installs)
    assert len(commands) == installs + bool(installs)
    for command in commands[1:]:
        assert (
            "https://user:fresh-secret@private.example/simple/fresh-secret/" in command
        )
    out, err = capsys.readouterr()
    assert "fresh-secret" not in out + err
    if "--no-env-commands" in flags:
        assert "Unresolved environment variable(s) UNIDEP_TEST_TOKEN" in err
        assert "would be resolved by" not in err
    elif "--dry-run" in flags:
        assert "UNIDEP_TEST_TOKEN would be resolved by env_vars command(s)" in err
        assert "Unresolved environment variable(s)" not in err
    else:
        assert not err


@pytest.mark.parametrize("preflight", ["missing-lock-target", "missing-python"])
def test_invalid_install_does_not_run_credential_commands(
    preflight: str,
    index_command_projects: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = index_command_projects[0]
    (project.parent / "setup.py").write_text("from setuptools import setup\nsetup()\n")
    args = ["unidep", "install", str(project), "--skip-conda"]
    if preflight == "missing-lock-target":
        lock = project.parent / "conda-lock.yml"
        lock.touch()
        args += ["--conda-executable", "micromamba", "--conda-lock-file", str(lock)]
        message = "Please provide either `--conda-env-name` or `--conda-env-prefix`"
    else:
        args += ["--conda-env-prefix", str(project.parent / "missing-python")]
        message = "Python executable not found"
    monkeypatch.setattr(sys, "argv", args)
    result = subprocess.CompletedProcess(("refresh-index",), 0, b"synthetic\n")
    with (
        patch("subprocess.run", return_value=result) as run,
        pytest.raises(SystemExit) as error,
    ):
        main()
    assert error.value.code == 1
    out, err = capsys.readouterr()
    assert message in out + err
    run.assert_not_called()


@pytest.mark.parametrize(
    "mode",
    ["skip-pip", "dry-run", "install", "dry-run-local", "install-local"],
)
def test_install_with_unset_index_token(
    index_projects: list[Path],
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("UNIDEP_TEST_TOKEN", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    is_local = mode.endswith("-local")
    if is_local:
        (index_projects[0].parent / "setup.py").write_text(
            "from setuptools import setup\nsetup()\n",
        )
    expected = (
        pytest.raises(
            MissingPipIndexEnvironmentVariablesError,
            match="UNIDEP_TEST_TOKEN",
        )
        if mode.startswith("install")
        else nullcontext()
    )
    with patch("subprocess.run") as run, expected:
        _install_command(
            *index_projects,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=mode.startswith("dry-run"),
            editable=False,
            skip_conda=True,
            skip_local=not is_local,
            skip_pip=mode == "skip-pip" or is_local,
        )

    run.assert_not_called()
    captured = capsys.readouterr()
    if mode.startswith("dry-run"):
        assert (
            "Dry run: Unresolved environment variable(s) UNIDEP_TEST_TOKEN"
            in captured.err
        )
        assert (
            "Installing project" if is_local else "Installing pip dependencies"
        ) in captured.out
        assert "--index-url https://***@private.example/simple/" in captured.out
    elif mode == "skip-pip":
        assert "Installing pip dependencies" not in captured.out
        assert not captured.err


def test_installer_gets_expanded_deduplicated_indices_without_logging_secrets(
    index_projects: list[Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("UNIDEP_TEST_TOKEN", "example-secret")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    with patch("subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess([], 0)
        _install_command(
            *index_projects,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=False,
            editable=False,
            skip_conda=True,
        )

    run.assert_called_once_with(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--index-url",
            "https://user:example-secret@private.example/simple/",
            "--extra-index-url",
            PUBLIC_INDEX,
            "private-package",
            "public-package",
        ],
        check=False,
    )
    out = capsys.readouterr().out
    assert "example-secret" not in out
    assert "--index-url https://***@private.example/simple/" in out


@pytest.mark.parametrize("dry_run", [False, True])
@pytest.mark.parametrize("phase", ["dependencies", "local"])
def test_installer_uses_index_template_in_logs_and_exceptions(
    dry_run: bool,  # noqa: FBT001
    phase: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expanded_value = "synthetic-path-secret"
    template = "https://dl.cloudsmith.io/${UNIDEP_TEST_TOKEN}/org/repo/python/simple/"
    literal_url = (
        "https://user:literal-pass@private.example/simple/?token=literal-token"
    )
    monkeypatch.setenv("UNIDEP_TEST_TOKEN", expanded_value)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("MAMBA_ROOT_PREFIX", raising=False)
    req = tmp_path / "requirements.yaml"
    req.write_text(
        f"pip_indices:\n  - {template}\n  - {literal_url}\ndependencies:\n  - pip: example\n",
    )
    if phase == "local":
        (tmp_path / "setup.py").write_text("from setuptools import setup\nsetup()\n")

    expected = (
        nullcontext() if dry_run else pytest.raises(subprocess.CalledProcessError)
    )
    result: subprocess.CompletedProcess[bytes] = subprocess.CompletedProcess([], 1)
    with patch("subprocess.run", return_value=result) as run, expected as failure:
        _install_command(
            req,
            conda_executable=None,
            conda_env_name=None,
            conda_env_prefix=None,
            conda_lock_file=None,
            dry_run=dry_run,
            editable=False,
            skip_conda=True,
            skip_local=phase == "dependencies",
            skip_pip=phase == "local",
        )

    captured = capsys.readouterr()
    output = captured.out + captured.err
    if dry_run:
        run.assert_not_called()
    else:
        run.assert_called_once()
        invoked = run.call_args.args[0]
        assert template.replace("${UNIDEP_TEST_TOKEN}", expanded_value) in invoked
        assert literal_url in invoked
        assert failure is not None
        assert template in failure.value.cmd
        output += str(failure.value) + repr(failure.value) + repr(failure.value.args)
    assert template in captured.out
    assert "https://***@private.example/simple/?token=***" in captured.out
    assert expanded_value not in output
    assert "literal-pass" not in output
    assert "literal-token" not in output
