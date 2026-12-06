"""Focused tests for active internal dependency-parsing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from ruamel.yaml import YAML

from unidep._dependencies_parsing import (
    _is_empty_git_submodule,
    _load,
    parse_requirements,
)
from unidep._doctor import _check_project_local_dependencies

if TYPE_CHECKING:
    from pathlib import Path


def test_cached_data_remains_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        "dependencies: [numpy]\n"
        "local_dependencies: [{local: ../dep, use: pypi, pypi: remote-dep}]\n"
        "optional_dependencies: {dev: [pytest, ../dev]}\n",
    )
    yaml = YAML(typ="rt")
    monkeypatch.setattr("unidep._dependencies_parsing.YAML", lambda **_: yaml)
    cached = _load(req_file, yaml)
    result = parse_requirements(req_file, extras="*")
    assert set(result.requirements) == {"numpy", "remote-dep"}
    assert set(result.optional_dependencies["dev"]) == {"pytest"}
    assert _load(req_file, yaml) is cached
    assert cached == {
        "dependencies": ["numpy"],
        "local_dependencies": [
            {"local": "../dep", "use": "pypi", "pypi": "remote-dep"},
        ],
        "optional_dependencies": {"dev": ["pytest", "../dev"]},
    }


def test_parse_requirements_skips_empty_paired_dependency_after_filtering(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        dependencies:
          - conda: numpy
            pip: numpy
        """,
    )

    requirements = parse_requirements(req_file, skip_dependencies=["numpy"])

    assert requirements.requirements == {}
    assert requirements.dependency_entries == []


def test_is_empty_git_submodule_false_for_non_directory(tmp_path: Path) -> None:
    file_path = tmp_path / "file.txt"
    file_path.write_text("not a directory")
    assert _is_empty_git_submodule(file_path) is False


def test_parse_requirements_allows_yaml_with_satisfied_requires_unidep(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        requires_unidep: ">=3.4.1"
        dependencies:
          - numpy
        """,
    )

    requirements = parse_requirements(req_file)

    assert "numpy" in requirements.requirements


@pytest.mark.parametrize(
    ("filename", "content"),
    [
        (
            "requirements.yaml",
            """\
            requires_unidep: ">=999.0"
            dependencies:
              - numpy
            """,
        ),
        (
            "pyproject.toml",
            """\
            [tool.unidep]
            requires_unidep = ">=999.0"
            dependencies = ["numpy"]
            """,
        ),
    ],
)
def test_parse_requirements_rejects_unsatisfied_requires_unidep(
    tmp_path: Path,
    filename: str,
    content: str,
) -> None:
    req_file = tmp_path / filename
    req_file.write_text(content)

    with pytest.raises(RuntimeError, match=r"requires unidep >=999\.0"):
        parse_requirements(req_file)


def test_parse_requirements_rejects_non_string_requires_unidep(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        requires_unidep: 3.4
        dependencies:
          - numpy
        """,
    )

    with pytest.raises(TypeError, match="must be a string"):
        parse_requirements(req_file)


def test_parse_requirements_rejects_invalid_requires_unidep(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        requires_unidep: ">=not-a-version"
        dependencies:
          - numpy
        """,
    )

    with pytest.raises(ValueError, match="Invalid `requires_unidep`"):
        parse_requirements(req_file)


def test_parse_requirements_rejects_requires_unidep_without_operator(
    tmp_path: Path,
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        requires_unidep: "3.4.1"
        dependencies:
          - numpy
        """,
    )

    with pytest.raises(ValueError, match="must start with a version operator"):
        parse_requirements(req_file)


def test_requires_unidep_accepts_prerelease_in_range(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unidep._dependencies_parsing.__version__", "3.5.0rc1")
    path = tmp_path / "requirements.yaml"
    path.write_text('requires_unidep: ">=3.4"\ndependencies: [numpy]\n')
    assert "numpy" in parse_requirements(path).requirements


@pytest.mark.parametrize("platform", ["noarch", "nope"])
def test_rejects_invalid_declared_platform(tmp_path: Path, platform: str) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text(f"platforms: [{platform}]\n")
    with pytest.raises(ValueError, match=f"Invalid platform.*{platform}"):
        parse_requirements(path)


@pytest.mark.parametrize(
    "text",
    [
        "dependencies: [{conda: foo, pipp: foo}]\n",
        "optional_dependencies: {dev: [{pipp: foo}]}\n",
        "optional_dependencies: {dev: [{local: ./foo, pipp: foo}]}\n",
    ],
)
def test_rejects_unknown_dependency_key(tmp_path: Path, text: str) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="Unknown dependency keys.*pipp"):
        parse_requirements(path)


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        (
            "pyproject.toml",
            "[tool.unidep]\noptional-dependencies = {}\n",
            r"\[tool.unidep\].*Use `optional_dependencies`",
        ),
        ("requirements.yaml", "unknown: []\n", "Unknown UniDep keys.*unknown"),
    ],
)
def test_rejects_unknown_config_key(
    tmp_path: Path,
    filename: str,
    content: str,
    message: str,
) -> None:
    path = tmp_path / filename
    path.write_text(content)
    with pytest.raises(ValueError, match=message):
        parse_requirements(path)


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("requirements.yaml", "[]\n", "configuration"),
        ("requirements.yaml", "optional_dependencies: []\n", "optional_dependencies"),
        ("requirements.yaml", "dependencies: {conda: numpy}\n", "dependencies"),
        ("requirements.yaml", "local_dependencies: 7\n", "local_dependencies"),
        ("requirements.yaml", "includes: hello\n", "includes"),
        ("requirements.yaml", "channels: conda-forge\n", "channels"),
        ("requirements.yaml", "platforms: {}\n", "platforms"),
        (
            "pyproject.toml",
            "[tool.unidep]\noptional_dependencies = []\n",
            "optional_dependencies",
        ),
        ("pyproject.toml", "[tool]\nunidep = []\n", "configuration"),
        ("pyproject.toml", "tool = []\n", "[tool]"),
        ("pyproject.toml", "project = []\n[tool.unidep]\n", "[project]"),
        (
            "pyproject.toml",
            "[project]\ndependencies = 7\n[tool.unidep]\n",
            "[project].dependencies",
        ),
    ],
)
def test_malformed_config_types_raise_path_qualified_value_errors(
    tmp_path: Path,
    filename: str,
    content: str,
    expected: str,
) -> None:
    path = tmp_path / filename
    path.write_text(content)
    with pytest.raises(ValueError, match="must be a") as error:
        parse_requirements(path)
    assert str(path) in str(error.value)
    assert expected in str(error.value)


def test_null_optional_groups_are_treated_as_absent(tmp_path: Path) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text("dependencies: [numpy]\noptional_dependencies: null\n")
    parsed = parse_requirements(path, extras="*")
    assert "numpy" in parsed.requirements
    assert not parsed.optional_dependencies


def test_directory_discovers_malformed_toml_tool_table(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text("tool = []\n")
    with pytest.raises(
        ValueError,
        match=r"\[tool\].*pyproject.toml.*must be a mapping",
    ):
        parse_requirements(tmp_path)


def test_doctor_reports_invalid_optional_dependencies_mapping(tmp_path: Path) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text("optional_dependencies: []\n")
    (finding,) = _check_project_local_dependencies(tmp_path)
    assert finding.code == "project-local-dependency-scan-failed"
    assert finding.details is not None
    assert "`optional_dependencies`" in finding.details
    assert str(path) in finding.details
