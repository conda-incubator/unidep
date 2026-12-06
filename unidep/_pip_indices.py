"""Helpers for UniDep pip index URLs."""

from __future__ import annotations

import os
import re
import sys
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import unquote_plus, urlsplit, urlunsplit

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Mapping, Sequence
    from pathlib import Path


_ENV_VAR_PATTERN = re.compile(
    r"\$(?:\{(?P<braced>[A-Za-z_][A-Za-z0-9_]*)\}|(?P<plain>[A-Za-z_][A-Za-z0-9_]*))",
)

_HTTP_URL_PATTERN = re.compile(r"(?:git\+)?https?://[^/?#\s]+[^#\s]*", re.IGNORECASE)
_HTTP_URL_ARG_PREFIX = re.compile(
    r"(?:--[\w-]+=)?(?=(?:git\+)?https?://)",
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
    "sig",
    "signature",
    "x-amz-signature",
    "x-amz-security-token",
    "x-amz-credential",
    "x-goog-signature",
}


class MissingPipIndexEnvironmentVariablesError(ValueError):
    """Raised when pip index URL environment variable placeholders are unset."""


class PipIndexArguments(NamedTuple):
    """Installer arguments and their unexpanded display counterparts."""

    installer: list[str]
    display: list[str]


def _placeholder_name(match: re.Match[str]) -> str:
    return match["braced"] or match["plain"]


def pip_index_env_var_names(pip_indices: Iterable[str]) -> tuple[str, ...]:
    """Return the unique variable names referenced by pip index URLs."""
    names = {
        _placeholder_name(match)
        for index in pip_indices
        for match in _ENV_VAR_PATTERN.finditer(index)
    }
    return tuple(sorted(names))


def _validate_pip_indices_env_vars(
    pip_indices: Sequence[str],
    *,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
    provided_names: Container[str] = (),
) -> bool:
    """Validate ambient or explicitly supplied names, allowing deferred values."""
    env = os.environ if env is None else env
    missing_names = [
        name
        for name in pip_index_env_var_names(pip_indices)
        if name not in env and name not in provided_names
    ]
    if not missing_names:
        return True
    names = ", ".join(missing_names)
    msg = (
        f"Unresolved environment variable(s) {names} in pip_indices."
        " Set the variable(s) before installing or remove the placeholder(s)."
    )
    if not dry_run:
        raise MissingPipIndexEnvironmentVariablesError(msg)
    print(f"Dry run: {msg}", file=sys.stderr)
    return False


def normalize_pip_indices(pip_indices: Sequence[str] | None) -> tuple[str, ...]:
    """Normalize configured pip index URLs without expanding secrets."""
    if pip_indices is None:
        return ()
    if isinstance(pip_indices, str):
        return (pip_indices,)
    return tuple(pip_indices)


def _format_pip_index_arguments(pip_indices: Sequence[str]) -> list[str]:
    args = []
    for i, index in enumerate(pip_indices):
        args.extend(["--extra-index-url" if i else "--index-url", index])
    return args


def _expand_ambient_index(url: str, overrides: Mapping[str, str]) -> str:
    """Use native expansion only on original text, never on an override value."""
    if not overrides:
        return os.path.expandvars(url)
    parts = []
    start = 0
    for match in _ENV_VAR_PATTERN.finditer(url):
        if (name := _placeholder_name(match)) in overrides:
            parts.append(os.path.expandvars(url[start : match.start()]))
            parts.append(overrides[name])
            start = match.end()
    parts.append(os.path.expandvars(url[start:]))
    return "".join(parts)


def build_pip_index_arguments(
    pip_indices: Sequence[str],
    *,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> list[str]:
    """Build installer arguments, overlaying literal values on the selected env."""
    overrides = env_overrides or {}
    if not _validate_pip_indices_env_vars(
        pip_indices,
        dry_run=dry_run,
        env=env,
        provided_names=overrides,
    ):
        return _format_pip_index_arguments(pip_indices)
    if env is None:
        return _format_pip_index_arguments(
            [_expand_ambient_index(url, overrides) for url in pip_indices],
        )
    lookup = {**env, **overrides} if overrides else env
    return _format_pip_index_arguments(
        [
            _ENV_VAR_PATTERN.sub(lambda match: lookup[_placeholder_name(match)], index)
            for index in pip_indices
        ],
    )


def prepare_pip_index_arguments(
    pip_indices: Sequence[str],
    *,
    dry_run: bool = False,
    env: Mapping[str, str] | None = None,
    env_overrides: Mapping[str, str] | None = None,
) -> PipIndexArguments:
    """Keep expanded credentials out of the display argv, even in URL paths."""
    display_args = _format_pip_index_arguments(pip_indices)
    if dry_run:
        _validate_pip_indices_env_vars(
            pip_indices,
            dry_run=True,
            env=env,
            provided_names=env_overrides or (),
        )
        return PipIndexArguments([], display_args)
    return PipIndexArguments(
        build_pip_index_arguments(pip_indices, env=env, env_overrides=env_overrides),
        display_args,
    )


def _redact_userinfo(authority: str) -> str:
    _, at, host = authority.rpartition("@")
    return f"***@{host}" if at and host else authority


def _redact_query(query: str) -> str:
    parts = query.split("&")
    for i, part in enumerate(parts):
        key, equals, _value = part.partition("=")
        if equals and unquote_plus(key).lower() in _SENSITIVE_QUERY_PARAMS:
            parts[i] = f"{key}=***"
    return "&".join(parts)


def _redact_http_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        # Even a malformed host should not prevent masking credentials.
        scheme, separator, rest = url.partition("://")
        authority, *suffix = re.split(r"([/?#])", rest, maxsplit=1)
        resource, hashmark, fragment = "".join(suffix).partition("#")
        path, question, query = resource.partition("?")
        return (
            f"{scheme}{separator}{_redact_userinfo(authority)}"
            f"{path}{question}{_redact_query(query)}{hashmark}{fragment}"
        )
    authority = _redact_userinfo(parsed.netloc)
    query = _redact_query(parsed.query)
    if authority == parsed.netloc and query == parsed.query:
        return url
    return urlunsplit(parsed._replace(netloc=authority, query=query))


def _redact_embedded_urls(value: str) -> str:
    return _HTTP_URL_PATTERN.sub(lambda match: _redact_http_url(match.group()), value)


def _redact_url_credentials(value: str) -> str:
    """Redact both standalone and embedded HTTP(S) URLs in one argv element."""
    if prefix := _HTTP_URL_ARG_PREFIX.match(value):
        # argv gives us the URL boundary even with unescaped spaces in the URL.
        return prefix.group() + _redact_http_url(value[prefix.end() :])
    return _redact_embedded_urls(value)


def format_command_for_display(command: Sequence[str | Path]) -> str:
    """Format a command for logging without exposing URL credentials."""
    return " ".join(_redact_url_credentials(str(part)) for part in command)


def redact_command_for_exception(command: Sequence[str]) -> list[str]:
    """Redact URL credentials from subprocess argv for an exception."""
    return [_redact_url_credentials(part) for part in command]
