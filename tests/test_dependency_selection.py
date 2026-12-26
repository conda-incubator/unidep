"""Tests for user-shaped dependency selection behavior."""

from __future__ import annotations

import textwrap
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, cast

import pytest
from packaging.requirements import Requirement

from unidep._conda_env import create_conda_env_specification
from unidep._conflicts import VersionConflictError
from unidep._dependencies_parsing import DependencyOrigin, parse_requirements
from unidep._dependency_selection import (
    MergedSourceCandidate,
    _joined_pinnings_are_safely_satisfiable,
    _origin_to_text,
    collapse_selected_universals,
    select_conda_like_requirements,
    select_pip_requirements,
)
from unidep._setuptools_integration import filter_python_dependencies

if TYPE_CHECKING:
    from unidep.platform_definitions import Platform


def _write_requirements(tmp_path: Path, content: str) -> Path:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(textwrap.dedent(content))
    return req_file


def _selected_summary(
    selected: dict[Platform | None, list[MergedSourceCandidate]],
) -> dict[Platform | None, list[tuple[str, str, str | None]]]:
    return {
        platform: [
            (candidate.source, candidate.spec.name, candidate.spec.pin)
            for candidate in candidates
        ]
        for platform, candidates in selected.items()
    }


def test_origin_to_text_includes_optional_group_and_local_chain() -> None:
    origin = DependencyOrigin(
        source_file=Path("requirements.yaml"),
        dependency_index=3,
        optional_group="dev",
        local_dependency_chain=(Path("libs/a"), Path("libs/b")),
    )
    assert _origin_to_text(origin) == (
        "requirements.yaml, item 3, group dev, via libs/a -> libs/b"
    )


def test_origin_to_text_normalizes_windows_style_local_chain() -> None:
    origin = DependencyOrigin(
        source_file=Path("requirements.yaml"),
        dependency_index=3,
        optional_group="dev",
        local_dependency_chain=cast(
            "tuple[Path, ...]",
            (
                PureWindowsPath("libs\\a"),
                PureWindowsPath("libs\\b"),
            ),
        ),
    )
    assert _origin_to_text(origin) == (
        "requirements.yaml, item 3, group dev, via libs/a -> libs/b"
    )


def test_joined_pinnings_are_safely_satisfiable_for_user_shaped_pin_strings() -> None:
    assert _joined_pinnings_are_safely_satisfiable(
        [">=2", ">=1", ">2", "<=3", "<4"],
    )
    assert _joined_pinnings_are_safely_satisfiable(["==1", "~=1.0"])
    assert not _joined_pinnings_are_safely_satisfiable(["==2.*", "<=1"])
    assert not _joined_pinnings_are_safely_satisfiable(["==1.*", "<=1", "!=1"])
    assert not _joined_pinnings_are_safely_satisfiable(["!=1.*"])
    assert not _joined_pinnings_are_safely_satisfiable(["===1"])
    assert not _joined_pinnings_are_safely_satisfiable(
        ["@ git+https://example.com/example.git"],
    )


def test_select_conda_like_requirements_prefers_pinned_conda_over_unpinned_pip(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - conda: click >=8
            pip: click
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_conda_like_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )

    assert _selected_summary(selected) == {
        "linux-64": [("conda", "click", ">=8")],
    }


def test_select_conda_like_requirements_prefers_pip_extras_over_conda(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - conda: adaptive
            pip: adaptive[notebook]
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_conda_like_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )

    assert _selected_summary(selected) == {
        "linux-64": [("pip", "adaptive[notebook]", None)],
    }


def test_select_conda_like_requirements_prefers_narrower_pinned_selector_scope(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
          - osx-64
          - osx-arm64
        dependencies:
          - conda: click >=8
          - pip: click >1  # [osx]
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_conda_like_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )

    assert _selected_summary(selected) == {
        "linux-64": [("conda", "click", ">=8")],
        "osx-64": [("pip", "click", ">1")],
        "osx-arm64": [("pip", "click", ">1")],
    }


def test_select_conda_like_requirements_reports_final_collisions_with_origins(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - conda: foo
          - conda: python-foo
            pip: foo >1
        """,
    )

    requirements = parse_requirements(req_file)
    match = (
        r"(?s)Final Dependency Collision:"
        r".*'foo' on platform 'linux-64'"
        r".*conda: foo \("
        r".*requirements\.yaml, item 1"
        r".*pip: foo >1 \("
        r".*requirements\.yaml, item 2"
    )
    with pytest.raises(ValueError, match=match):
        select_conda_like_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        )


def test_select_pip_requirements_merges_supported_wildcard_pinnings(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - conda: numpy
          - pip: foo ==1.*
          - pip: foo >=1.5
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_pip_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )

    assert _selected_summary(selected) == {
        "linux-64": [("pip", "foo", "==1.*,>=1.5")],
    }


def test_select_pip_requirements_merges_compatible_compatible_release_pinnings(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - pip: foo ~=1.4
          - pip: foo <2
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_pip_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )

    assert _selected_summary(selected) == {
        "linux-64": [("pip", "foo", "~=1.4,<2")],
    }


def test_select_pip_requirements_rejects_unsafely_merged_wildcard_pinnings(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - pip: foo ==1.*
          - pip: foo >2
        """,
    )

    requirements = parse_requirements(req_file)
    with pytest.raises(VersionConflictError, match="Invalid version pinning '==1."):
        select_pip_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        )


def test_select_pip_requirements_rejects_multiple_exact_pinnings(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
        dependencies:
          - pip: foo ==1
          - pip: foo ==2
        """,
    )

    requirements = parse_requirements(req_file)
    with pytest.raises(
        VersionConflictError,
        match="Multiple exact version pinnings found: ==1, ==2 for `foo`",
    ):
        select_pip_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        )


def test_collapse_selected_universals_collapses_user_declared_universal_dependencies(
    tmp_path: Path,
) -> None:
    req_file = _write_requirements(
        tmp_path,
        """\
        platforms:
          - linux-64
          - osx-arm64
        dependencies:
          - conda: numpy >=1
        """,
    )

    requirements = parse_requirements(req_file)
    selected = select_conda_like_requirements(
        requirements.dependency_entries,
        requirements.platforms,
    )
    collapsed = collapse_selected_universals(selected, requirements.platforms)

    assert _selected_summary(collapsed) == {
        None: [("conda", "numpy", ">=1")],
    }


def test_select_reconciles_partial_families_using_canonical_pip_names(
    tmp_path: Path,
) -> None:
    requirements = parse_requirements(
        _write_requirements(
            tmp_path,
            """\
        platforms: [linux-64]
        dependencies:
          - conda: python-foo
            pip: Foo_Bar
          - pip: foo-bar >=2
        """,
        ),
    )
    assert _selected_summary(
        select_conda_like_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        ),
    ) == {"linux-64": [("pip", "Foo_Bar", ">=2")]}


def test_pip_selection_ignores_conflicting_conda_constraints(tmp_path: Path) -> None:
    requirements = parse_requirements(
        _write_requirements(
            tmp_path,
            """\
        platforms: [linux-64]
        dependencies:
          - conda: python-foo <2
            pip: foo
          - conda: python-foo >=2
        """,
        ),
    )
    assert _selected_summary(
        select_pip_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        ),
    ) == {"linux-64": [("pip", "foo", None)]}


@pytest.mark.parametrize(
    ("left", "right", "version"),
    [("==1", "==1.0", "1"), ("==1.*", "==1.2.*", "1.2.3"), ("==1", "=1.0", "1")],
)
def test_select_pip_accepts_compatible_exact_pins(
    tmp_path: Path,
    left: str,
    right: str,
    version: str,
) -> None:
    requirements = parse_requirements(
        _write_requirements(
            tmp_path,
            f"""\
        platforms: [linux-64]
        dependencies:
          - pip: foo {left}
          - pip: foo {right}
        """,
        ),
    )
    dependencies = filter_python_dependencies(
        requirements.dependency_entries,
        requirements.platforms,
    )
    assert len(dependencies) == 1
    assert Requirement(dependencies[0]).specifier.contains(version)


def test_selection_follows_transitive_alternatives_across_platforms(
    tmp_path: Path,
) -> None:
    requirements = parse_requirements(
        _write_requirements(
            tmp_path,
            """        platforms: [linux-64]
        dependencies:
          - conda: python-foo:linux
            pip: foo:osx
          - conda: python-foo:osx
            pip: foo-extra:osx
          - pip: foo-extra >=2:linux
        """,
        ),
    )
    assert _selected_summary(
        select_conda_like_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        ),
    ) == {"linux-64": [("pip", "foo-extra", ">=2")]}


def test_pip_aliases_of_distinct_conda_packages_keep_both_constraints(
    tmp_path: Path,
) -> None:
    requirements = parse_requirements(
        _write_requirements(
            tmp_path,
            """        platforms: [linux-64]
        dependencies:
          - conda: python-foo
            pip: foo[dev]
          - conda: foo-conda
            pip: foo >=2
        """,
        ),
    )
    assert _selected_summary(
        select_conda_like_requirements(
            requirements.dependency_entries,
            requirements.platforms,
        ),
    ) == {"linux-64": [("pip", "foo[dev]", ">=2")]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("pins", "conda_pin", "pip_pin"),
    [
        (("=2", "=2.0"), "=2,=2.0", "==2"),
        (("=2.0", "!=2.0.3"), "!=2.0.3,=2.0", "==2.0"),
    ],
)
def test_conda_prefix_pins_and_pip_exact_pins_are_merged_separately(
    tmp_path: Path,
    *,
    reverse: bool,
    pins: tuple[str, str],
    conda_pin: str,
    pip_pin: str,
) -> None:
    first, second = pins[::-1] if reverse else pins
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            f"""\
        platforms: [linux-64]
        dependencies:
          - pandas {first}
          - pandas {second}
        """,
        ),
    )
    env_spec = create_conda_env_specification(
        parsed.dependency_entries,
        [],
        parsed.platforms,
    )
    assert env_spec.conda == [f"pandas {conda_pin}"]
    assert not env_spec.pip
    assert filter_python_dependencies(parsed.dependency_entries, parsed.platforms) == [
        f"pandas {pip_pin}",
    ]


def test_marked_pip_alternative_is_not_installed_alongside_conda(
    tmp_path: Path,
) -> None:
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            """\
        platforms: [win-64]
        dependencies:
          - conda: pywin32:win
            pip: 'pywin32; sys_platform == "win32"'
        """,
        ),
    )
    env_spec = create_conda_env_specification(
        parsed.dependency_entries,
        [],
        parsed.platforms,
    )
    assert env_spec.conda == []
    assert env_spec.pip == ['pywin32; sys_platform == "win32"']


def test_scoped_pip_precedence_rejects_a_mix_of_installers(tmp_path: Path) -> None:
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            """\
        platforms: [linux-64]
        dependencies:
          - conda: foo >=2
            pip: 'foo >=1; python_version < "3.10"'
          - pip: foo[extra]
        """,
        ),
    )
    with pytest.raises(
        ValueError,
        match="marker-scoped alternatives select both Conda and Pip",
    ):
        create_conda_env_specification(parsed.dependency_entries, [], parsed.platforms)


@pytest.mark.parametrize("public_pin", ["==2.5.1", "=2.5.1", "<=2.5.1"])
@pytest.mark.parametrize("reverse", [False, True])
def test_pip_local_build_matches_public_pin(
    tmp_path: Path,
    public_pin: str,
    *,
    reverse: bool,
) -> None:
    pins = [public_pin, "==2.5.1+cpu"]
    if reverse:
        pins.reverse()
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            f"""\
        dependencies:
          - pip: torch {pins[0]}
          - pip: torch {pins[1]}
        """,
        ),
    )
    (dependency,) = filter_python_dependencies(parsed.dependency_entries)
    specifier = Requirement(dependency).specifier
    assert specifier.contains("2.5.1+cpu")
    assert not specifier.contains("2.5.1")
    assert not specifier.contains("2.5.1+cuda")


@pytest.mark.parametrize(
    "other",
    ["==2.5.1+cuda", ">2.5.1", "!=2.5.1", "@ file:///pkg+test.whl"],
)
def test_pip_local_build_rejects_conflicting_pin(tmp_path: Path, other: str) -> None:
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            f"""\
        dependencies:
          - pip: torch ==2.5.1+cpu
          - pip: torch {other}
        """,
        ),
    )
    with pytest.raises(VersionConflictError):
        filter_python_dependencies(parsed.dependency_entries)


@pytest.mark.parametrize("equality", ["=2.5.1", "==2.5.*"])
def test_pip_equality_does_not_drop_excluded_local_build(
    tmp_path: Path,
    equality: str,
) -> None:
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            f"""\
        dependencies:
          - pip: torch {equality}
          - pip: torch !=2.5.1+cpu
        """,
        ),
    )
    (dependency,) = filter_python_dependencies(parsed.dependency_entries)
    specifier = Requirement(dependency).specifier
    assert specifier.contains("2.5.1")
    assert specifier.contains("2.5.1+cuda")
    assert not specifier.contains("2.5.1+cpu")


def test_pip_local_equality_conflicts_with_public_version_exclusion(
    tmp_path: Path,
) -> None:
    parsed = parse_requirements(
        _write_requirements(
            tmp_path,
            """\
        dependencies:
          - pip: torch =2.5.1+cpu
          - pip: torch !=2.5.1
        """,
        ),
    )
    with pytest.raises(VersionConflictError, match="Contradictory version pinnings"):
        filter_python_dependencies(parsed.dependency_entries)
