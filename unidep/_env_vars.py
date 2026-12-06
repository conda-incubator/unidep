"""Parse and resolve install-time commands for pip index credentials."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path


_ENV_VAR_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class EnvVarCommand:
    """Command and refresh policy for a single environment variable."""

    command: tuple[str, ...]
    refresh: Literal["missing", "always"] = "missing"


class EnvVarCommandError(RuntimeError):
    """A resolver command failed without exposing its argv or output."""


def parse_env_vars(raw: object, *, source: Path) -> dict[str, EnvVarCommand]:
    """Validate env_vars configuration without executing commands."""
    if not isinstance(raw, dict):
        msg = f"`env_vars` in `{source}` must be a mapping."
        raise ValueError(msg)  # noqa: TRY004 - Invalid configuration content.
    specs: dict[str, EnvVarCommand] = {}
    for name, config in raw.items():
        if not isinstance(name, str) or not _ENV_VAR_NAME.fullmatch(name):
            msg = f"`env_vars` in `{source}` must use ASCII environment variable names."
            raise ValueError(msg)
        field = f"env_vars.{name}"
        if not isinstance(config, dict) or config.keys() - {"command", "refresh"}:
            msg = (
                f"`{field}` in `{source}` must be a mapping "
                "with only `command` and optional `refresh`."
            )
            raise ValueError(msg)
        command = config.get("command")
        if (
            not isinstance(command, (list, tuple))
            or not command
            or any(not isinstance(a, str) or not a or "\0" in a for a in command)
        ):
            msg = (
                f"`{field}.command` in `{source}` must be a non-empty list "
                "of non-empty strings without NULs."
            )
            raise ValueError(msg)
        refresh: object = config.get("refresh", "missing")
        if not isinstance(refresh, str) or refresh not in ("missing", "always"):
            msg = f"`{field}.refresh` in `{source}` must be 'missing' or 'always'."
            raise ValueError(msg)
        specs[name] = EnvVarCommand(
            tuple(command),
            cast("Literal['missing', 'always']", refresh),
        )
    return specs


def _run_env_var_command(name: str, spec: EnvVarCommand) -> str:
    label = f"Command for environment variable {name}"
    try:
        result = subprocess.run(
            spec.command,
            shell=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
    except FileNotFoundError:
        msg = f"{label} was not found."
        raise EnvVarCommandError(msg) from None
    except OSError:
        msg = f"{label} could not start."
        raise EnvVarCommandError(msg) from None
    except subprocess.TimeoutExpired:
        msg = f"{label} timed out."
        raise EnvVarCommandError(msg) from None
    if result.returncode:
        msg = f"{label} exited with status {result.returncode}."
        raise EnvVarCommandError(msg) from None
    try:
        value = result.stdout.decode("utf-8", errors="strict").rstrip("\r\n")
    except UnicodeDecodeError:
        msg = f"{label} returned invalid UTF-8."
        raise EnvVarCommandError(msg) from None
    if not value.strip() or any(char in value for char in "\r\n\0"):
        msg = f"{label} returned invalid or empty output."
        raise EnvVarCommandError(msg) from None
    return value


def resolve_env_vars(
    names: Iterable[str],
    specs: Mapping[str, EnvVarCommand],
    *,
    env: Mapping[str, str],
) -> dict[str, str]:
    """Resolve requested names once in input order without modifying the environment."""
    resolved: dict[str, str] = {}
    for name in dict.fromkeys(names):
        spec = specs.get(name)
        if spec is not None and (spec.refresh == "always" or name not in env):
            resolved[name] = _run_env_var_command(name, spec)
        elif name in env:
            resolved[name] = env[name]
    return resolved
