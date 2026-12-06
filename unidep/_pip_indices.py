"""Helpers for UniDep pip index URLs."""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING
from urllib.parse import unquote_plus, urlsplit, urlunsplit

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


_ENV_VAR_PATTERN = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))",
)

_HTTP_URL_PATTERN = re.compile(
    r"((?:git\+)?https?://)([^/?#\s]+)([^#\s]*)",
    re.IGNORECASE,
)
_STANDALONE_USERINFO_URL = re.compile(
    r"((?:git\+)?https?://)[^/?#]+@([^@/?#\s]+(?:[/?#]\S*)?)",
    re.IGNORECASE,
)
_SENSITIVE_QUERY_PARAMS = {
    "token",
    "access_token",
    "auth",
    "key",
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
}


class MissingPipIndexEnvironmentVariablesError(ValueError):
    """Raised when pip index URL environment variable placeholders are unset."""


def _validate_pip_indices_env_vars(pip_indices: Sequence[str]) -> None:
    """Validate that all env vars referenced by pip index URLs are set."""
    missing_names = sorted(
        {
            match.group("braced") or match.group("plain")
            for index in pip_indices
            for match in _ENV_VAR_PATTERN.finditer(index)
            if (match.group("braced") or match.group("plain")) not in os.environ
        },
    )
    if missing_names:
        names = ", ".join(missing_names)
        msg = (
            f"Unresolved environment variable(s) {names} in pip_indices."
            " Set the variable(s) before installing or remove the placeholder(s)."
        )
        raise MissingPipIndexEnvironmentVariablesError(msg)


def _expand_pip_indices_for_installer(
    pip_indices: Sequence[str],
    *,
    dry_run: bool,
) -> tuple[str, ...]:
    """Expand index env vars for installation, allowing placeholders in previews."""
    try:
        _validate_pip_indices_env_vars(pip_indices)
    except MissingPipIndexEnvironmentVariablesError as error:
        if not dry_run:
            raise
        print(f"Dry run: {error}", file=sys.stderr)
        return tuple(pip_indices)
    return tuple(os.path.expandvars(index) for index in pip_indices)


def normalize_pip_indices(pip_indices: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize configured pip index URLs without expanding secrets."""
    if pip_indices is None:
        return ()
    if isinstance(pip_indices, str):
        return (pip_indices,)
    return tuple(pip_indices)


def build_pip_index_arguments(
    pip_indices: Sequence[str],
    *,
    dry_run: bool = False,
) -> list[str]:
    """Build pip/uv index arguments from pip_indices list."""
    args = []
    if pip_indices:
        expanded_indices = _expand_pip_indices_for_installer(
            pip_indices,
            dry_run=dry_run,
        )
        args.extend(["--index-url", expanded_indices[0]])
        for index in expanded_indices[1:]:
            args.extend(["--extra-index-url", index])
    return args


def _redact_url_credentials(value: str) -> str:
    """Redact userinfo and sensitive query values in embedded HTTP(S) URLs."""

    def redact_url(match: re.Match[str]) -> str:
        scheme, authority, suffix = match.groups()
        _, at, host = authority.rpartition("@")
        if at and host:
            authority = f"***@{host}"

        path, question, query = suffix.partition("?")
        query_parts = query.split("&")
        for i, part in enumerate(query_parts):
            key, equals, _value = part.partition("=")
            if equals and unquote_plus(key).lower() in _SENSITIVE_QUERY_PARAMS:
                query_parts[i] = f"{key}=***"
        return f"{scheme}{authority}{path}{question}{'&'.join(query_parts)}"

    # A standalone URL may contain whitespace in its userinfo. Recognize it
    # before scanning embedded URLs so whitespace between command args still works.
    standalone = _STANDALONE_USERINFO_URL.fullmatch(value)
    if standalone is not None:
        try:
            parsed = urlsplit(value)
        except ValueError:
            # A malformed host need not prevent redacting the preceding userinfo.
            scheme, destination = standalone.groups()
            value = f"{scheme}***@{destination}"
        else:
            _, _, host = parsed.netloc.rpartition("@")
            value = urlunsplit(
                (
                    parsed.scheme,
                    f"***@{host}",
                    parsed.path,
                    parsed.query,
                    parsed.fragment,
                ),
            )

    return _HTTP_URL_PATTERN.sub(redact_url, value)


def format_command_for_display(command: Sequence[str | Path]) -> str:
    """Format a command for logging without exposing URL credentials."""
    return " ".join(_redact_url_credentials(str(part)) for part in command)


def redact_command_for_exception(command: object) -> object:
    """Redact URL credentials from a subprocess exception command."""
    if isinstance(command, str):
        return _redact_url_credentials(command)
    if isinstance(command, list):
        return [_redact_url_credentials(str(part)) for part in command]
    if isinstance(command, tuple):
        return tuple(_redact_url_credentials(str(part)) for part in command)
    return command
