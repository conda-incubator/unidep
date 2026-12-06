"""Tests for the `unidep._cli` module (installing conda environment from lock file)."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from ruamel.yaml import YAML

from unidep._cli import (
    CondaExecutable,
    _create_env_from_lock,
    _verify_conda_lock_installed,
    main,
)


@pytest.fixture
def mock_subprocess_run(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock()
    monkeypatch.setattr("subprocess.run", mock)
    return mock


@pytest.fixture
def mock_print(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock()
    monkeypatch.setattr("builtins.print", mock)
    return mock


@pytest.mark.parametrize("conda_executable", ["conda", "mamba", "micromamba"])
@pytest.mark.parametrize(
    "env_spec",
    [
        {"conda_env_name": "test_env", "conda_env_prefix": None},
        {"conda_env_name": None, "conda_env_prefix": Path("/path/to/env")},
    ],
)
def test_create_env_from_lock_dry_run(
    conda_executable: CondaExecutable,
    env_spec: dict,
    mock_subprocess_run: Mock,
    mock_print: Mock,
) -> None:
    conda_lock_file = Path("conda-lock.yml")

    with patch("unidep._cli._verify_conda_lock_installed"):
        _create_env_from_lock(
            conda_lock_file=conda_lock_file,
            conda_executable=conda_executable,
            **env_spec,
            dry_run=True,
            verbose=True,
        )

    # Check that subprocess.run was not called
    mock_subprocess_run.assert_not_called()

    # Check that appropriate messages were printed
    env_identifier = (
        f"'{env_spec['conda_env_name']}'"
        if env_spec["conda_env_name"]
        else f"at '{env_spec['conda_env_prefix']}'"
    )

    assert len(mock_print.call_args_list) == 2

    # Check the first message (creating environment)
    first_call = mock_print.call_args_list[0]
    assert first_call.args[0].startswith(
        f"📦 Creating conda environment {env_identifier} with ",
    )

    # Check the command string separately
    cmd_str = first_call.args[0]
    if conda_executable == "micromamba":
        assert "micromamba create" in cmd_str or "micromamba.exe create" in cmd_str
        assert "-f conda-lock.yml" in cmd_str
        assert "--yes" in cmd_str
        assert "--verbose" in cmd_str
    else:
        assert "conda-lock install" in cmd_str
        assert "--log-level=DEBUG" in cmd_str
        if conda_executable == "mamba":
            assert "--mamba" in cmd_str
        elif conda_executable == "conda":
            assert "--conda conda" in cmd_str

    if env_spec["conda_env_name"]:
        assert f"--name {env_spec['conda_env_name']}" in cmd_str
    elif env_spec["conda_env_prefix"]:
        assert f"--prefix {env_spec['conda_env_prefix']}" in cmd_str

    # Check the second message (dry run completed)
    assert mock_print.call_args_list[1] == call(
        "🏁 Dry run completed. No environment was created.",
    )


def test_create_env_from_lock_no_env_specified(mock_print: Mock) -> None:
    conda_lock_file = Path("conda-lock.yml")

    with pytest.raises(SystemExit):
        _create_env_from_lock(
            conda_lock_file=conda_lock_file,
            conda_executable="conda",
            conda_env_name=None,
            conda_env_prefix=None,
            dry_run=True,
            verbose=True,
        )

    mock_print.assert_called_once_with(
        "❌ Please provide either `--conda-env-name` or"
        " `--conda-env-prefix` when using `--conda-lock-file`.",
    )


def test_create_env_from_lock_verifies_installation_for_conda(
    mock_subprocess_run: Mock,
) -> None:
    with patch("unidep._cli._verify_conda_lock_installed") as verify:
        _create_env_from_lock(
            conda_lock_file=Path("conda-lock.yml"),
            conda_executable="conda",
            conda_env_name="test-env",
            conda_env_prefix=None,
            dry_run=False,
            verbose=False,
        )

    verify.assert_called_once()
    mock_subprocess_run.assert_called_once()


def test_verify_conda_lock_installed_not_found(
    monkeypatch: pytest.MonkeyPatch,
    mock_print: Mock,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)

    with pytest.raises(SystemExit):
        _verify_conda_lock_installed()

    assert (
        "❌ conda-lock is not installed or not found in PATH."
        in mock_print.call_args[0][0]
    )


def test_verify_conda_lock_installed_not_working(
    monkeypatch: pytest.MonkeyPatch,
    mock_print: Mock,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _: "/path/to/conda-lock")
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(side_effect=subprocess.CalledProcessError(1, "conda-lock")),
    )

    with pytest.raises(SystemExit):
        _verify_conda_lock_installed()

    assert (
        "❌ conda-lock is installed but not working correctly."
        in mock_print.call_args[0][0]
    )


@pytest.fixture
def partial_install(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, list[str]]:
    (tmp_path / "requirements.yaml").write_text(
        "pip_indices: ['https://user:${PARTIAL_TOKEN}@private.example/simple/']\n"
        "dependencies:\n  - pip: Private_Pkg[extra] =2\n  - pip: public-helper\n",
    )
    (tmp_path / "setup.py").touch()
    monkeypatch.setattr("unidep._cli.identify_current_platform", lambda: "linux-64")
    monkeypatch.setattr("unidep._cli._maybe_exe", lambda exe: exe)
    lock = tmp_path / "conda-lock.yml"
    args = [
        "unidep",
        "install",
        str(tmp_path),
        "-f",
        str(lock),
        *"--conda-executable micromamba -n target".split(),
    ]
    return lock, args


def _write_partial_lock(lock: Path, skipped_json: object) -> None:
    custom = {"unidep.skipped_dependencies": skipped_json}
    YAML().dump({"metadata": {"custom_metadata": custom}, "package": []}, lock)


@pytest.mark.parametrize(
    "header",
    ["", "# Generated explicit lock\n\n# platform: linux-64\n"],
)
def test_install_passes_rendered_explicit_lock_to_installer(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    header: str,
) -> None:
    lock, args = partial_install
    explicit = lock.with_suffix(".lock")
    explicit.write_text(
        f"{header}@EXPLICIT\nhttps://example.com/linux-64/zlib.tar.bz2\n",
    )
    args[args.index("-f") + 1] = str(explicit)
    monkeypatch.setattr(sys, "argv", [*args, "--skip-local"])
    main()
    mock_subprocess_run.assert_called_once_with(
        ["micromamba", "create", "-f", str(explicit), "--yes", "--name", "target"],
        check=True,
    )


@pytest.mark.parametrize(
    ("manager", "locked_name"),
    [("pip", "requests"), ("conda", "requests-conda")],
)
def test_install_repairs_extras_when_base_or_alternative_is_locked(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    manager: str,
    locked_name: str,
) -> None:
    lock, args = partial_install
    lock.with_name("requirements.yaml").write_text(
        "dependencies:\n  - conda: requests-conda\n    pip: requests[socks]\n",
    )
    lock.write_text(
        'metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: \'{"linux-64": ["requests"]}\'\n'
        f"package:\n  - {{name: {locked_name}, manager: {manager}, platform: linux-64, version: '2.31'}}\n",
    )
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run", "--skip-local", "--no-uv"])
    main()
    assert " -m pip install requests[socks]" in capsys.readouterr().out
    mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(
    ("pin", "version", "repair"),
    [
        (">=2.32", "2.31", True),
        (">=2.30", "2.31", False),
        (">=2.31", "2.31+local", False),
        ("=2.31", "2.31", False),
        (">=2.30 ; python_version >= '3.10'", "2.31rc1", False),
        (">=2.30", "not-pep440", True),
        ("@ https://example.com/requests.whl", "2.31", True),
    ],
)
def test_install_checks_locked_version_for_a_pinned_pip_requirement(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    pin: str,
    version: str,
    *,
    repair: bool,
) -> None:
    lock, args = partial_install
    lock.with_name("requirements.yaml").write_text(
        f"dependencies:\n  - pip: requests {pin}\n",
    )
    lock.write_text(
        'metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: \'{"linux-64": ["requests"]}\'\n'
        f"package:\n  - {{name: requests, manager: pip, platform: linux-64, version: '{version}'}}\n",
    )
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run", "--skip-local", "--no-uv"])
    main()
    output = capsys.readouterr().out
    assert ("Installing pip dependencies" in output) == repair
    if repair:
        assert f" -m pip install requests {pin}" in output
    mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(
    ("pin", "version", "satisfied"),
    [
        (">=2", "1.26.4", False),
        (">=2, <3", "2.1.0", True),
        ("==2.1", "2.1.0", True),
        ("=2.1", "2.1.5", False),
        ("==2.*", "2.1.0", False),
        (">=2 py312_*", "2.1.0", False),
        ("[channel=conda-forge]", "2.1.0", False),
        (">=2.1.0", "2.1.0+local", False),
        (">2.1.0", "2.1.0.post1", False),
        ("<2.1.0", "2.0.0rc1", False),
        (">=2.1.0rc1", "2.1.0", False),
        (">=2", "2.1.0_custom", False),
        ("", "2.1.0_custom", True),
        ("*", "2.1.0", False),
    ],
)
def test_install_checks_locked_version_for_deferred_conda_requirement(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    pin: str,
    version: str,
    *,
    satisfied: bool,
) -> None:
    lock, args = partial_install
    lock.with_name("requirements.yaml").write_text(
        f"dependencies:\n  - conda: numpy {pin}\n",
    )
    lock.write_text(
        'metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: \'{"linux-64": ["numpy"]}\'\n'
        f"package:\n  - {{name: numpy, manager: conda, platform: linux-64, version: '{version}'}}\n",
    )
    monkeypatch.setattr(sys, "argv", [*args, "--skip-local"])
    if satisfied:
        main()
        mock_subprocess_run.assert_called_once_with(
            ["micromamba", "create", "-f", str(lock), "--yes", "--name", "target"],
            check=True,
        )
    else:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
        assert (
            "does not satisfy Conda dependencies on linux-64: numpy"
            in capsys.readouterr().err
        )
        mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(("version", "satisfied"), [("1.26.4", False), ("2.0", True)])
def test_install_checks_the_locked_alternatives_own_pin(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    version: str,
    *,
    satisfied: bool,
) -> None:
    lock, args = partial_install
    lock.with_name("requirements.yaml").write_text(
        "dependencies:\n  - conda: numpy >=1.26\n    pip: numpy >=2\n",
    )
    lock.write_text(
        'metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: \'{"linux-64": ["numpy"]}\'\n'
        f"package:\n  - {{name: numpy, manager: pip, platform: linux-64, version: '{version}'}}\n",
    )
    monkeypatch.setattr(sys, "argv", [*args, "--skip-local"])
    if satisfied:
        main()
        mock_subprocess_run.assert_called_once()
    else:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
        assert (
            "does not satisfy Conda dependencies on linux-64: numpy"
            in capsys.readouterr().err
        )
        mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(("version", "repair"), [("1.26.4", True), ("2.1", False)])
def test_locked_alternative_must_satisfy_every_merged_declaration(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    version: str,
    *,
    repair: bool,
) -> None:
    lock, args = partial_install
    lock.with_name("requirements.yaml").write_text("dependencies:\n  - numpy\n")
    project_b = lock.parent / "project-b"
    project_b.mkdir()
    (project_b / "requirements.yaml").write_text("dependencies:\n  - pip: numpy >=2\n")
    lock.write_text(
        'metadata:\n  custom_metadata:\n    unidep.skipped_dependencies: \'{"linux-64": ["numpy"]}\'\n'
        f"package:\n  - {{name: numpy, manager: conda, platform: linux-64, version: '{version}'}}\n",
    )
    argv = [
        *args[:3],
        str(project_b),
        *args[3:],
        "--dry-run",
        "--skip-local",
        "--no-uv",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert (" -m pip install numpy >=2" in capsys.readouterr().out) == repair
    mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(
    "malformed",
    [
        "not-json",
        '["pkg"]',
        '{1: ["pkg"]}',
        '{"linux-64": "pkg"}',
        '{"linux-64": [" "]}',
        '{"linux-64": [1]}',
        ["pkg"],
        None,
    ],
)
def test_install_rejects_malformed_partial_lock(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    malformed: object,
) -> None:
    lock, args = partial_install
    _write_partial_lock(lock, malformed)
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run", "--skip-local"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    error = capsys.readouterr().err
    assert "unidep.skipped_dependencies" in error
    assert "Regenerate the lock" in error
    mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize(
    "flag",
    [
        [],
        ["--skip-pip"],
        ["--skip-conda"],
        ["--skip-dependency", "conda-alt"],
        ["--no-dependencies"],
    ],
)
def test_install_omitted_conda_winner(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    flag: list[str],
) -> None:
    lock, args = partial_install
    source = lock.with_name("requirements.yaml")
    with source.open("a") as fp:
        fp.write("  - conda: conda-alt\n    pip: pip-alt\n")
    _write_partial_lock(
        lock,
        json.dumps({"linux-64": ["private-pkg", "conda-alt", "pip-alt"]}),
    )
    monkeypatch.setenv("PARTIAL_TOKEN", "fixture-token")
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run", "--no-uv", *flag])
    if not flag or flag == ["--skip-pip"]:
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
        out, err = capsys.readouterr()
        assert "conda-alt" in err
        assert "linux-64" in err
        assert "--skip-conda" in err
        assert "Creating conda environment" not in out
    else:
        main()
        out = capsys.readouterr().out
        assert "Creating conda environment" in out
        assert "Installing project" in out
        assert ("Private_Pkg[extra] ==2" in out) == (flag != ["--no-dependencies"])
        assert ("pip-alt" in out) == (flag[0] == "--skip-dependency")
    mock_subprocess_run.assert_not_called()


@pytest.mark.parametrize("installer", ["pip", "uv"])
def test_partial_install_preflight_and_execution_order(
    partial_install: tuple[Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    mock_subprocess_run: Mock,
    capsys: pytest.CaptureFixture[str],
    installer: str,
) -> None:
    lock, args = partial_install
    _write_partial_lock(lock, '{"linux-64": ["private-pkg"]}')
    prefix = lock.parent / "target"
    interpreter = prefix / ("python.exe" if sys.platform == "win32" else "bin/python")
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    python = str(interpreter)
    create = ["micromamba", "create", "-f", str(lock), "--yes", "--name", "target"]

    def find_prefix(_exe: str, _name: str) -> Path:
        mock_subprocess_run.assert_called_once_with(create, check=True)
        return prefix

    monkeypatch.setattr("unidep._cli._conda_env_name_to_prefix", find_prefix)
    monkeypatch.setattr("unidep._cli.shutil.which", lambda exe: exe)
    monkeypatch.setattr(
        sys,
        "argv",
        [*args, "--editable", *(["--no-uv"] if installer == "pip" else [])],
    )
    monkeypatch.delenv("PARTIAL_TOKEN", raising=False)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "PARTIAL_TOKEN" in capsys.readouterr().err
    mock_subprocess_run.assert_not_called()

    monkeypatch.setenv("PARTIAL_TOKEN", "fixture-token")
    main()
    command = (
        [python, "-m", "pip", "install"]
        if installer == "pip"
        else ["uv", "pip", "install", "--python", python]
    )
    run = [
        "micromamba",
        "run",
        "--name",
        "target",
        *command,
        "--index-url",
        "https://user:fixture-token@private.example/simple/",
    ]
    assert mock_subprocess_run.call_args_list == [
        call(create, check=True),
        call([*run, "Private_Pkg[extra] ==2"], check=True),
        call([*run, "--no-deps", "-e", str(lock.parent)], check=True),
    ]
    out = capsys.readouterr().out
    assert "fixture-token" not in out
    assert "***@private.example" in out
