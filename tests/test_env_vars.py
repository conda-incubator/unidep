"""Tests for install-only environment variable command configuration and resolution."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest

from unidep._dependencies_parsing import _parse_requirements_with_env_vars
from unidep._env_vars import (
    EnvVarCommand,
    EnvVarCommandError,
    parse_env_vars,
    resolve_env_vars,
)


@pytest.mark.parametrize(
    ("raw", "field"),
    [
        (None, "env_vars"),
        ([], "env_vars"),
        ({123: {}}, "env_vars"),
        ({"BAD-NAME": {}}, "env_vars"),
        ({"TÖKEN": {}}, "env_vars"),
        ({"TOKEN": None}, "env_vars.TOKEN"),
        ({"TOKEN": []}, "env_vars.TOKEN"),
        ({"TOKEN": {"config-sentinel": None}}, "env_vars.TOKEN"),
        ({"TOKEN": {}}, "command"),
        ({"TOKEN": {"command": None}}, "command"),
        ({"TOKEN": {"command": "config-sentinel"}}, "command"),
        ({"TOKEN": {"command": []}}, "command"),
        ({"TOKEN": {"command": [1]}}, "command"),
        ({"TOKEN": {"command": [""]}}, "command"),
        ({"TOKEN": {"command": ["config-sentinel\0"]}}, "command"),
        ({"TOKEN": {"command": ["get"], "refresh": None}}, "refresh"),
        ({"TOKEN": {"command": ["get"], "refresh": "config-sentinel"}}, "refresh"),
    ],
)
def test_env_var_schema(raw: object, field: str, tmp_path: Path) -> None:
    source = tmp_path / "requirements.yaml"
    with pytest.raises(ValueError, match=re.escape(field)) as error:
        parse_env_vars(raw, source=source)
    message = str(error.value)
    assert str(source) in message
    assert "config-sentinel" not in message


@pytest.mark.parametrize("key", [None, "local_dependencies", "includes"])
def test_env_var_specs_merge_across_files(tmp_path: Path, key: str | None) -> None:
    root = tmp_path / "requirements.yaml"
    child = tmp_path / "child.yaml"
    root.write_text(
        "env_vars: {TOKEN: {command: [root-sentinel]}}\n"
        + (f"{key}: [./child.yaml]\n" if key else ""),
    )
    paths = (root,) if key else (root, child)
    warning = (
        pytest.warns(DeprecationWarning, match="`includes`")
        if key == "includes"
        else nullcontext()
    )
    child.write_text(
        "env_vars: {TOKEN: {command: [root-sentinel], refresh: missing}}\n",
    )
    with warning:
        _, specs = _parse_requirements_with_env_vars(*paths)
        assert specs == {"TOKEN": EnvVarCommand(("root-sentinel",))}
        child.write_text("env_vars: {TOKEN: {command: [child-sentinel]}}\n")
        with pytest.raises(ValueError, match="TOKEN") as error:
            _parse_requirements_with_env_vars(*paths)
    assert all(str(path) in str(error.value) for path in (root, child))
    assert "sentinel" not in str(error.value)


def test_resolve_requested_vars_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UNIDEP_FIRST", "ambient")
    monkeypatch.delenv("UNIDEP_SECOND", raising=False)
    unused = {"command": ["must-not-run"]}
    get_token = (
        f"import os, sys; assert os.getcwd() == {str(Path.cwd())!r}; "
        r"sys.stdout.buffer.write(b' fresh value \r\n\r\n')"
    )
    from_env = "import os; print(os.environ['UNIDEP_FIRST'])"
    specs = parse_env_vars(
        {
            "UNIDEP_FIRST": {
                "command": (sys.executable, "-c", get_token),
                "refresh": "always",
            },
            "UNIDEP_SECOND": {"command": [sys.executable, "-c", from_env]},
            "EMPTY": unused,
            "UNUSED": unused,
        },
        source=tmp_path / "requirements.yaml",
    )
    ambient = {"UNIDEP_FIRST": "ambient", "EMPTY": "", "NO_SPEC": "present"}
    resolved = resolve_env_vars(
        ["UNIDEP_FIRST", "UNIDEP_SECOND", "UNIDEP_FIRST", "EMPTY", "NO_SPEC", "UNSET"],
        specs,
        env=ambient,
    )
    assert resolved == {
        "UNIDEP_FIRST": " fresh value ",
        "UNIDEP_SECOND": "ambient",
        "EMPTY": "",
        "NO_SPEC": "present",
    }
    assert ambient == {"UNIDEP_FIRST": "ambient", "EMPTY": "", "NO_SPEC": "present"}
    assert os.environ["UNIDEP_FIRST"] == "ambient"
    assert "UNIDEP_SECOND" not in os.environ


@pytest.mark.parametrize(
    ("result", "reason"),
    [
        (FileNotFoundError("argv-sentinel"), "not found"),
        (OSError("argv-sentinel"), "could not start"),
        (
            subprocess.TimeoutExpired(
                "argv-sentinel",
                60,
                b"stdout-sentinel",
                b"stderr-sentinel",
            ),
            "timed out",
        ),
        ((7, b"stdout-sentinel"), "exited with status 7"),
        ((0, b"stdout-sentinel\xff"), "invalid UTF-8"),
        ((0, b""), "invalid or empty output"),
        ((0, b" \t\r\n"), "invalid or empty output"),
        ((0, b"stdout-sentinel\nsecond\n"), "invalid or empty output"),
        ((0, b"stdout-sentinel\rsecond"), "invalid or empty output"),
        ((0, b"stdout-sentinel\0"), "invalid or empty output"),
    ],
)
def test_command_failures_are_redacted(
    result: BaseException | tuple[int, bytes],
    reason: str,
) -> None:
    command = ("argv-sentinel",)
    with patch("subprocess.run") as run:
        if isinstance(result, BaseException):
            run.side_effect = result
        else:
            status, stdout = result
            run.return_value = subprocess.CompletedProcess(
                command,
                status,
                stdout,
                b"stderr-sentinel",
            )
        with pytest.raises(EnvVarCommandError, match=f"TOKEN.*{reason}") as error:
            resolve_env_vars(["TOKEN"], {"TOKEN": EnvVarCommand(command)}, env={})
    assert "sentinel" not in repr(error.value)
    assert error.value.__cause__ is None
    assert error.value.__suppress_context__
