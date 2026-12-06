"""Tests for the unidep.utils module."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import pytest
from packaging.requirements import Requirement

from unidep.platform_definitions import Platform, Selector, Spec
from unidep.utils import (
    PathWithExtras,
    UnsupportedPlatformError,
    build_pep508_environment_marker,
    collect_selector_platforms,
    escape_unicode,
    extract_matching_platforms,
    format_pip_requirement,
    get_package_version,
    identify_current_platform,
    parse_package_str,
    resolve_platforms,
    split_path_and_extras,
)


def test_escape_unicode() -> None:
    assert escape_unicode("foo\\n") == "foo\n"
    assert escape_unicode("foo\\t") == "foo\t"


def test_build_pep508_environment_marker() -> None:
    # Test with a single platform
    assert (
        build_pep508_environment_marker(["linux-64"])
        == "sys_platform == 'linux' and platform_machine == 'x86_64'"
    )

    # Test with multiple platforms
    assert (
        build_pep508_environment_marker(["linux-64", "osx-64"])
        == "sys_platform == 'linux' and platform_machine == 'x86_64' or sys_platform == 'darwin' and platform_machine == 'x86_64'"
    )

    # Test with an empty list
    assert not build_pep508_environment_marker([])

    # Test with a platform not in PEP508_MARKERS
    assert not build_pep508_environment_marker(["unknown-platform"])  # type: ignore[list-item]

    # Test with a mix of valid and invalid platforms
    assert (
        build_pep508_environment_marker(["linux-64", "unknown-platform"])  # type: ignore[list-item]
        == "sys_platform == 'linux' and platform_machine == 'x86_64'"
    )


def test_spec_rendering_helpers() -> None:
    spec = Spec(
        name="numpy",
        which="conda",
        pin="=1.26,>=1.20",
        identifier="abc",
        selector="linux64",
    )
    assert spec.pprint() == "numpy =1.26,>=1.20 # [linux64]"
    assert spec.name_with_pin() == "numpy =1.26,>=1.20"
    assert spec.name_with_pin(is_pip=True) == "numpy ==1.26,>=1.20"


def test_detect_platform() -> None:
    with (
        patch("platform.system", return_value="Linux"),
        patch(
            "platform.machine",
            return_value="x86_64",
        ),
    ):
        assert identify_current_platform() == "linux-64"

    with (
        patch("platform.system", return_value="Linux"),
        patch(
            "platform.machine",
            return_value="aarch64",
        ),
    ):
        assert identify_current_platform() == "linux-aarch64"

    with (
        patch("platform.system", return_value="Darwin"),
        patch(
            "platform.machine",
            return_value="x86_64",
        ),
    ):
        assert identify_current_platform() == "osx-64"

    with (
        patch("platform.system", return_value="Darwin"),
        patch(
            "platform.machine",
            return_value="arm64",
        ),
    ):
        assert identify_current_platform() == "osx-arm64"

    with (
        patch("platform.system", return_value="Windows"),
        patch(
            "platform.machine",
            return_value="AMD64",
        ),
    ):
        assert identify_current_platform() == "win-64"

    with (
        patch("platform.system", return_value="Linux"),
        patch(
            "platform.machine",
            return_value="unknown",
        ),
        pytest.raises(UnsupportedPlatformError, match="Unsupported Linux architecture"),
    ):
        identify_current_platform()

    with (
        patch("platform.system", return_value="Darwin"),
        patch(
            "platform.machine",
            return_value="unknown",
        ),
        pytest.raises(UnsupportedPlatformError, match="Unsupported macOS architecture"),
    ):
        identify_current_platform()

    with (
        patch("platform.system", return_value="Windows"),
        patch(
            "platform.machine",
            return_value="unknown",
        ),
        pytest.raises(
            UnsupportedPlatformError,
            match="Unsupported Windows architecture",
        ),
    ):
        identify_current_platform()

    with (
        patch("platform.system", return_value="Linux"),
        patch(
            "platform.machine",
            return_value="ppc64le",
        ),
    ):
        assert identify_current_platform() == "linux-ppc64le"

    with (
        patch("platform.system", return_value="Unknown"),
        patch(
            "platform.machine",
            return_value="x86_64",
        ),
        pytest.raises(UnsupportedPlatformError, match="Unsupported operating system"),
    ):
        identify_current_platform()


def test_collect_selector_platforms_with_optional_dependencies() -> None:
    requirements = {
        "numpy": [
            Spec(name="numpy", which="conda", pin=">=1.20", identifier="a1"),
            Spec(
                name="numpy",
                which="conda",
                pin=">=1.20",
                identifier="a2",
                selector="linux64",
            ),
        ],
    }
    optional_dependencies = {
        "dev": {
            "pyobjc": [
                Spec(name="pyobjc", which="pip", identifier="b1", selector="osx"),
            ],
            "pytest": [Spec(name="pytest", which="pip", selector="win")],
        },
    }

    assert collect_selector_platforms(requirements, optional_dependencies) == [
        "linux-64",
        "osx-64",
        "osx-arm64",
        "win-64",
    ]


@pytest.mark.parametrize("empty_requested_platforms", [None, []])
def test_resolve_platforms_precedence_and_fallback(
    empty_requested_platforms: list[Platform] | None,
) -> None:
    assert resolve_platforms(
        requested_platforms=["osx-64", "osx-64"],
        declared_platforms=["linux-64"],
        selector_platforms=["win-64"],
    ) == ["osx-64"]

    assert resolve_platforms(
        requested_platforms=empty_requested_platforms,
        declared_platforms={"linux-64", "linux-aarch64"},
        selector_platforms=["win-64"],
    ) == ["linux-64", "linux-aarch64"]

    assert resolve_platforms(
        requested_platforms=empty_requested_platforms,
        declared_platforms=None,
        selector_platforms=["win-64", "win-64"],
    ) == ["win-64"]

    with patch("unidep.utils.identify_current_platform", return_value="linux-64"):
        assert resolve_platforms(
            requested_platforms=empty_requested_platforms,
            declared_platforms=None,
            selector_platforms=None,
            default_current=True,
        ) == ["linux-64"]

    assert (
        resolve_platforms(
            requested_platforms=empty_requested_platforms,
            declared_platforms=None,
            selector_platforms=None,
            default_current=False,
        )
        == []
    )


def test_parse_package_str() -> None:
    # Test with version pin
    assert parse_package_str("numpy >=1.20.0") == ("numpy", ">=1.20.0", None)
    assert parse_package_str("pandas<2.0,>=1.1.3") == ("pandas", "<2.0,>=1.1.3", None)

    # Test a name that includes a dash
    assert parse_package_str("python-yolo>=1.20.0") == ("python-yolo", ">=1.20.0", None)

    # Test with multiple version conditions
    assert parse_package_str("scipy>=1.2.3, <1.3") == ("scipy", ">=1.2.3, <1.3", None)

    # Test with no version pin
    assert parse_package_str("matplotlib") == ("matplotlib", None, None)

    # Test with whitespace variations
    assert parse_package_str("requests >= 2.25") == ("requests", ">= 2.25", None)

    # Test when installing from a URL
    url = "https://github.com/python-adaptive/adaptive.git@main"
    pin = f"@ git+{url}"
    assert parse_package_str(f"adaptive {pin}") == ("adaptive", pin, None)

    # Test with invalid input
    with pytest.raises(ValueError, match="Invalid package string"):
        parse_package_str(">=1.20.0 numpy")


def test_path_with_extras_eq_handles_non_matching_object() -> None:
    path_with_extras = PathWithExtras(Path("requirements.yaml"), ["dev"])
    assert path_with_extras.__eq__(object()) is NotImplemented


def test_get_package_version_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _name: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError),
    )
    assert get_package_version("definitely-not-installed") is None


def test_parse_package_str_with_selector() -> None:
    # Test with version pin
    assert parse_package_str("numpy >=1.20.0:linux64") == (
        "numpy",
        ">=1.20.0",
        "linux64",
    )
    assert parse_package_str("pandas<2.0,>=1.1.3:osx") == (
        "pandas",
        "<2.0,>=1.1.3",
        "osx",
    )

    # Test with multiple version conditions
    assert parse_package_str("scipy>=1.2.3, <1.3:win") == (
        "scipy",
        ">=1.2.3, <1.3",
        "win",
    )

    # Test with no version pin
    assert parse_package_str("matplotlib:win") == ("matplotlib", None, "win")

    # Test with whitespace variations
    assert parse_package_str("requests >= 2.25:win") == ("requests", ">= 2.25", "win")

    # Test when installing from a URL
    url = "https://github.com/python-adaptive/adaptive.git@main"
    pin = f"@ git+{url}"
    assert parse_package_str(f"adaptive {pin}:win") == ("adaptive", pin, "win")

    for sel in get_args(Selector):
        assert parse_package_str(f"numpy:{sel}") == ("numpy", None, sel)

    # Test with multiple selectors
    assert parse_package_str("numpy:linux64 win64") == ("numpy", None, "linux64 win64")
    with pytest.raises(ValueError, match="Invalid platform selector: `unknown`"):
        assert parse_package_str("numpy:linux64 unknown")


def test_parse_package_str_with_extras() -> None:
    assert parse_package_str("numpy[full]") == ("numpy[full]", None, None)
    assert parse_package_str("numpy[full]:win") == ("numpy[full]", None, "win")
    assert parse_package_str("numpy[full]>1.20.0:win") == (
        "numpy[full]",
        ">1.20.0",
        "win",
    )

    assert parse_package_str("../path/to/package[full]") == (
        "../path/to/package[full]",
        None,
        None,
    )
    assert parse_package_str("../path/to/package[full]:win") == (
        "../path/to/package[full]",
        None,
        "win",
    )
    assert parse_package_str("../path/to/package[full]>1.20.0:win") == (
        "../path/to/package[full]",
        ">1.20.0",
        "win",
    )

    assert parse_package_str("python-yolo[full]>1.20.0:win") == (
        "python-yolo[full]",
        ">1.20.0",
        "win",
    )


def test_extract_matching_platforms() -> None:
    # Test with a line having a linux selector
    content_linux = "dependency1  # [linux]"
    assert set(extract_matching_platforms(content_linux)) == {
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
    }

    # Test with a line having a win selector
    content_win = "dependency2  # [win]"
    assert set(extract_matching_platforms(content_win)) == {"win-64"}

    # Test with a line having an osx64 selector
    content_osx64 = "dependency3  # [osx64]"
    assert set(extract_matching_platforms(content_osx64)) == {"osx-64"}

    # Test with a line having no selector
    content_none = "dependency4"
    assert extract_matching_platforms(content_none) == []

    # Test with a comment line
    content_comment = "# This is a comment"
    assert extract_matching_platforms(content_comment) == []

    # Test with a line having a unix selector
    content_unix = "dependency5  # [unix]"
    expected_unix = {
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "osx-64",
        "osx-arm64",
    }
    assert set(extract_matching_platforms(content_unix)) == expected_unix

    # Test with a line having multiple selectors
    content_multi = "dependency7  # [linux64 unix]"
    expected_multi = {
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "osx-64",
        "osx-arm64",
    }
    assert set(extract_matching_platforms(content_multi)) == expected_multi

    # Test with a line having multiple []
    content_multi = "dependency7  # [linux64] [win]"
    with pytest.raises(ValueError, match="Multiple bracketed selectors"):
        extract_matching_platforms(content_multi)

    incorrect_platform = "dependency8  # [unknown-platform]"
    with pytest.raises(ValueError, match="Invalid platform selector"):
        extract_matching_platforms(incorrect_platform)


def test_split_path_and_extras() -> None:
    # parse_with_extras
    s = "any/path[something, another]"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path")
    assert extras == ["something", "another"]
    pe = PathWithExtras(path, extras)
    assert pe.path_with_extras == Path("any/path[something,another]")

    # parse_without_extras
    s = "any/path"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path")
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    # parse_incorrect_format
    # Technically this path is not correct, but we don't check for multiple []
    s = "any/path[something][another]"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path[something]")
    assert extras == ["another"]
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    # parse_empty_string
    s = ""
    path, extras = split_path_and_extras(s)
    assert path == Path()
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    s = "any/path[something]/other"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path[something]/other")
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    s = "any/path[something]/other[foo]"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path[something]/other")
    assert extras == ["foo"]
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    s = "any/path]something["
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path]something[")
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    s = "any/path[something"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path[something")
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)

    s = "any/path]something]"
    path, extras = split_path_and_extras(s)
    assert path == Path("any/path]something]")
    assert extras == []
    assert PathWithExtras(path, extras).path_with_extras == Path(s)


def test_path_with_extras_hash_uses_unique_extras() -> None:
    first = PathWithExtras(Path("requirements.yaml"), ["dev", "docs"])
    second = PathWithExtras(first.path, ["docs", "dev", "dev"])
    assert first == second
    assert {first, second} == {first}


@pytest.mark.parametrize("separator", ["@", " @", "@ ", " @ "])
def test_format_marked_direct_url_preserves_required_whitespace(separator: str) -> None:
    url = "https://example.org/demo.whl;download=1"
    formatted = format_pip_requirement(
        f'demo[dev]{separator}{url}\t; python_version < "3.11"',
    )
    requirement = Requirement(formatted)
    assert requirement.url == url
    assert requirement.marker is not None
    assert str(requirement.marker) == 'python_version < "3.11"'
