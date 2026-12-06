"""Tests for redacting pip index credentials in displayed commands."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from unidep._cli import _install_command, _pip_install_local
from unidep._pip_indices import (
    format_command_for_display,
    prepare_pip_index_arguments,
    redact_command_for_exception,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_pip_install_local_print_redacts_index_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PRIVATE_REPO_TOKEN", "synthetic-token")

    with patch("unidep._cli.subprocess.run") as run:
        run.return_value = MagicMock(returncode=0)
        _pip_install_local(
            "test_package",
            editable=False,
            dry_run=False,
            python_executable="/usr/bin/python",
            conda_run=[],
            no_uv=True,
            index_args=prepare_pip_index_arguments(
                [
                    "https://token:${PRIVATE_REPO_TOKEN}@private.example.com/simple/",
                ],
            ),
            flags=None,
        )

    out = capsys.readouterr().out
    assert "synthetic-token" not in out
    assert "https://***@private.example.com/simple/" in out
    assert (
        "https://token:synthetic-token@private.example.com/simple/"
        in run.call_args[0][0]
    )


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://[not-valid/simple/", "https://[not-valid/simple/"),
        ("https://token@", "https://token@"),
    ],
)
def test_format_command_for_display_keeps_unparseable_urls(
    url: str,
    expected: str,
) -> None:
    assert format_command_for_display(["pip", "install", url]) == (
        f"pip install {expected}"
    )


def test_redact_command_for_exception_handles_non_list_commands() -> None:
    tuple_command = (
        "pip",
        "install",
        "https://token:synthetic-token@private.example.com/simple/",
    )

    assert (
        redact_command_for_exception(
            "https://token:synthetic-token@private.example.com/simple/",
        )
        == "https://***@private.example.com/simple/"
    )
    assert redact_command_for_exception(tuple_command) == (
        "pip",
        "install",
        "https://***@private.example.com/simple/",
    )

    sentinel = object()
    assert redact_command_for_exception(sentinel) is sentinel


def test_pip_install_local_error_redacts_index_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIVATE_REPO_TOKEN", "synthetic-token")
    index_url = "https://token:synthetic-token@private.example.com/simple/"

    with (
        patch(
            "unidep._cli.subprocess.run",
            side_effect=subprocess.CalledProcessError(
                1,
                ["/usr/bin/python", "-m", "pip", "install", "--index-url", index_url],
            ),
        ),
        pytest.raises(subprocess.CalledProcessError) as exc_info,
    ):
        _pip_install_local(
            "test_package",
            editable=False,
            dry_run=False,
            python_executable="/usr/bin/python",
            conda_run=[],
            no_uv=True,
            index_args=prepare_pip_index_arguments(
                [
                    "https://token:${PRIVATE_REPO_TOKEN}@private.example.com/simple/",
                ],
            ),
            flags=None,
        )

    assert all(
        "synthetic-token" not in text
        for text in (
            str(exc_info.value),
            repr(exc_info.value),
            repr(exc_info.value.args),
        )
    )
    assert "https://***@private.example.com/simple/" in str(exc_info.value)


def test_install_command_print_redacts_index_credentials(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PRIVATE_REPO_TOKEN", "synthetic-token")
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
name: test_project
pip_indices:
  - https://token:${PRIVATE_REPO_TOKEN}@private.example.com/simple/
dependencies:
  - pip: private-package
""",
    )

    with (
        patch("unidep._cli._maybe_conda_executable", return_value=None),
        patch(
            "unidep._cli.subprocess.run",
        ) as run,
    ):
        run.return_value = MagicMock(returncode=0)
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

    out = capsys.readouterr().out
    assert "synthetic-token" not in out
    assert "https://***@private.example.com/simple/" in out
    assert (
        "https://token:synthetic-token@private.example.com/simple/"
        in run.call_args[0][0]
    )


def test_install_command_error_redacts_index_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PRIVATE_REPO_TOKEN", "synthetic-token")
    index_url = "https://token:synthetic-token@private.example.com/simple/"
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
name: test_project
pip_indices:
  - https://token:${PRIVATE_REPO_TOKEN}@private.example.com/simple/
dependencies:
  - pip: private-package
""",
    )

    with (
        patch("unidep._cli._maybe_conda_executable", return_value=None),
        patch(
            "unidep._cli.subprocess.run",
            side_effect=subprocess.CalledProcessError(
                1,
                ["/usr/bin/python", "-m", "pip", "install", "--index-url", index_url],
            ),
        ),
        pytest.raises(subprocess.CalledProcessError) as exc_info,
    ):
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

    assert "synthetic-token" not in str(exc_info.value)
    assert "https://***@private.example.com/simple/" in str(exc_info.value)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        (
            "git+https://user:secret@example/repo.git",
            "git+https://***@example/repo.git",
        ),
        (
            "https://user:secret@[bad-host/?token=abc",
            "https://***@[bad-host/?token=***",
        ),
        (
            "pkg @ https://user:secret@example/pkg.whl?token=abc&download=1",
            "pkg @ https://***@example/pkg.whl?token=***&download=1",
        ),
        (
            "example @ https://store.example/a.whl?sv=2025-01-05&sp=r&sig=fixture-signature",
            "example @ https://store.example/a.whl?sv=2025-01-05&sp=r&sig=***",
        ),
        (
            "example @ https://store.example/b.whl?X-Amz-Signature=fixture-signature"
            "&X-Amz-Security-Token=fixture-token&X-Amz-Credential=fixture-auth",
            "example @ https://store.example/b.whl?X-Amz-Signature=***"
            "&X-Amz-Security-Token=***&X-Amz-Credential=***",
        ),
        (
            "example @ https://store.example/c.whl?X-Goog-Signature=fixture-signature&signature=fixture-key",
            "example @ https://store.example/c.whl?X-Goog-Signature=***&signature=***",
        ),
        (
            "--index-url=https://user:secret@example/simple/?Api%5FKey=abc#fragment",
            "--index-url=https://***@example/simple/?Api%5FKey=***#fragment",
        ),
        (
            "https://example/download?x=a%20b&access_token=abc&auth=a'b&password=x=y",
            "https://example/download?x=a%20b&access_token=***&auth=***&password=***",
        ),
        (
            "https://example/@public?key=x&apikey=y&passwd=z&secret=123",
            "https://example/@public?key=***&apikey=***&passwd=***&secret=***",
        ),
        (
            "https://example/abc?download=true#token=not-a-query",
            "https://example/abc?download=true#token=not-a-query",
        ),
    ],
)
def test_embedded_url_credentials_are_redacted(argument: str, expected: str) -> None:
    assert format_command_for_display(["install", argument]) == f"install {expected}"
    assert redact_command_for_exception(["install", argument]) == ["install", expected]


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        (
            "https://user:synthetic pass@repo.example/simple/?comment=hello world",
            "https://***@repo.example/simple/?comment=hello world",
        ),
        (
            "https://repo.example/simple/?password=synthetic pass",
            "https://repo.example/simple/?password=***",
        ),
        (
            "--index-url=GIT+HTTPS://user:synthetic pass@repo.example/some path?token=a b",
            "--index-url=git+https://***@repo.example/some path?token=***",
        ),
        (
            "https://user:synthetic pass@[bad-host/?password=synthetic pass#keep",
            "https://***@[bad-host/?password=***#keep",
        ),
    ],
)
def test_standalone_url_redacts_entire_argv_argument(
    argument: str,
    expected: str,
) -> None:
    assert format_command_for_display(["pip", "install", argument]) == (
        f"pip install {expected}"
    )
    assert redact_command_for_exception(("pip", "install", argument)) == (
        "pip",
        "install",
        expected,
    )


@pytest.mark.parametrize("scheme", ["https", "git+https"])
@pytest.mark.parametrize("whitespace", [" ", "\t"])
def test_standalone_url_masks_whitespace_in_password(
    scheme: str,
    whitespace: str,
) -> None:
    url = f"{scheme}://user:synthetic{whitespace}pass@repo.example/simple/?token=abc"
    expected = f"{scheme}://***@repo.example/simple/?token=***"
    command = ["pip", "install", "--index-url", url]
    assert format_command_for_display(command) == f"pip install --index-url {expected}"
    assert redact_command_for_exception(command) == [*command[:-1], expected]


def test_redact_command_for_exception_scans_urls_in_command_string() -> None:
    command = (
        "https://user:first@repo.example/simple/?download=yes\t"
        "git+https://user:second@repo.example/repo.git?token=abc"
    )
    assert redact_command_for_exception(command) == (
        "https://***@repo.example/simple/?download=yes\t"
        "git+https://***@repo.example/repo.git?token=***"
    )
