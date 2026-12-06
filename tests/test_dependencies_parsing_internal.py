"""Focused tests for active internal dependency-parsing helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from ruamel.yaml import YAML

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib

from unidep._dependencies_parsing import (
    _is_empty_git_submodule,
    _load,
    parse_requirements,
    yaml_to_toml,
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
            requires-unidep = ">=999.0"
            future-key = true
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

    with pytest.raises(RuntimeError, match=r"requires unidep >=999\.0.*Upgrade unidep"):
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


def test_requires_unidep_checks_version_before_future_schema(tmp_path: Path) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text('requires_unidep: ">=99"\nfuture_key: true\ndependencies: {}\n')
    with pytest.raises(RuntimeError, match="Upgrade unidep"):
        parse_requirements(path)


def test_toml_top_level_dash_keys(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text(
        """\
        [project]
        dependencies = ["project-pkg"]
        [project.optional-dependencies]
        unrelated = ["unrelated-pkg"]
        [tool.unidep]
        requires-unidep = ">=3.4.1"
        pip-indices = ["https://example.org/simple/"]
        project-dependency-handling = "pip-only"
        local-dependencies = [{local = "./local", use = "pypi", pypi = "local-pkg"}]
        [tool.unidep.optional-dependencies]
        dev-tools = ["dev-pkg"]
        """,
    )

    parsed = parse_requirements(path, extras="*")

    assert parsed.pip_indices == ("https://example.org/simple/",)
    assert set(parsed.requirements) == {"project-pkg", "local-pkg"}
    assert [spec.which for spec in parsed.requirements["project-pkg"]] == ["pip"]
    assert set(parsed.optional_dependencies) == {"dev-tools"}
    assert set(parsed.optional_dependencies["dev-tools"]) == {"dev-pkg"}


def test_yaml_top_level_dash_keys_preserve_selectors_and_nested_keys(
    tmp_path: Path,
) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text(
        """\
        requires-unidep: ">=3.4.1"
        pip-indices: https://example.org/simple/
        env-vars: {_Repo_TOKEN: {command: [get-token]}}
        includes: [./unused]
        local-dependencies: [{local: ./local, use: pypi, pypi: local-pkg}]
        platforms: [win-arm64]
        dependencies:
          - base-pkg  # [linux64]
        optional-dependencies:
          dev-tools:
            - conda: dev-pkg  # [osx64]
              metadata-tag: untouched
        """,
    )

    parsed = parse_requirements(path, extras="*")

    assert parsed.platforms == ["win-arm64"]
    assert parsed.pip_indices == ("https://example.org/simple/",)
    assert len(parsed) == 7  # Public positional unpacking must remain supported.
    assert set(parsed.requirements) == {"base-pkg", "local-pkg"}
    assert {spec.selector for spec in parsed.requirements["base-pkg"]} == {"linux64"}
    assert set(parsed.optional_dependencies) == {"dev-tools"}
    (spec,) = parsed.optional_dependencies["dev-tools"]["dev-pkg"]
    assert spec.selector == "osx64"
    assert tomllib.loads(yaml_to_toml(path))["tool"]["unidep"] == {
        "requires_unidep": ">=3.4.1",
        "pip_indices": "https://example.org/simple/",
        "env_vars": {"_Repo_TOKEN": {"command": ["get-token"]}},
        "includes": ["./unused"],
        "local_dependencies": [
            {"local": "./local", "use": "pypi", "pypi": "local-pkg"},
        ],
        "platforms": ["win-arm64"],
        "dependencies": ["base-pkg:linux64"],
        "optional_dependencies": {
            "dev-tools": [{"conda": "dev-pkg:osx64", "metadata-tag": "untouched"}],
        },
    }


@pytest.mark.parametrize(
    ("filename", "content", "unknown"),
    [
        (
            "pyproject.toml",
            "[tool.unidep.optional_dependency]\ndev = []\n",
            "`optional_dependency` (did you mean `optional_dependencies`?)",
        ),
        (
            "pyproject.toml",
            '[tool.unidep]\npip-index = "https://example.org/simple/"\nincluuds = true\n',
            "`pip-index` (did you mean `pip_indices`?), `incluuds`",
        ),
        (
            "requirements.yaml",
            "optional-dependency: {}\nproject_dependency_handling: pip-only\n",
            "`optional-dependency` (did you mean `optional_dependencies`?), "
            "`project_dependency_handling`",
        ),
    ],
)
def test_unknown_top_level_keys(
    tmp_path: Path,
    filename: str,
    content: str,
    unknown: str,
) -> None:
    path = tmp_path / filename
    path.write_text(content)
    location = f"`{path}`"
    valid = (
        "channels, dependencies, env_vars, local_dependencies, name, "
        "optional_dependencies, pip_indices, platforms, "
    )
    if filename == "pyproject.toml":
        location = f"`[tool.unidep]` of {location}"
        valid += "project_dependency_handling, "
    with pytest.raises(ValueError, match="Unknown key") as error:
        parse_requirements(path)
    assert str(error.value) == (
        f"Unknown key(s) {unknown} in {location}. Valid keys: {valid}requires_unidep."
    )


@pytest.mark.parametrize(
    ("filename", "content", "key"),
    [
        ("requirements.yaml", "env_vars: {}\nenv-vars: {}\n", "env_vars"),
        (
            "requirements.yaml",
            "optional_dependencies: {}\noptional-dependencies: {}\n",
            "optional_dependencies",
        ),
        (
            "pyproject.toml",
            '[tool.unidep]\nrequires_unidep = ">=999.0"\nrequires-unidep = ">=3.4.1"\n',
            "requires_unidep",
        ),
    ],
)
def test_colliding_top_level_keys(
    tmp_path: Path,
    filename: str,
    content: str,
    key: str,
) -> None:
    path = tmp_path / filename
    path.write_text(content)
    with pytest.raises(ValueError, match="both normalize") as error:
        parse_requirements(path)
    assert f"`{key}` and `{key.replace('_', '-')}`" in str(error.value)
    assert str(path) in str(error.value)
    if filename == "pyproject.toml":
        assert "`[tool.unidep]`" in str(error.value)


@pytest.mark.parametrize(
    ("filename", "content"),
    [("requirements.yaml", "{}\n"), ("pyproject.toml", "[tool.unidep]\n")],
)
def test_accepts_empty_config(tmp_path: Path, filename: str, content: str) -> None:
    path = tmp_path / filename
    path.write_text(content)
    data = _load(path, YAML(typ="rt"))
    assert type(data) is dict
    assert data == {}


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("requirements.yaml", "", "configuration"),
        ("requirements.yaml", "null\n", "configuration"),
        ("requirements.yaml", "[]\n", "configuration"),
        ("requirements.yaml", "123: foo\n", "configuration key 123"),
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
        ("pyproject.toml", '[tool]\nunidep = "bad"\n', "configuration"),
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


def test_null_optional_config_tables_are_treated_as_absent(tmp_path: Path) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text("dependencies: [numpy]\noptional_dependencies: null\nenv_vars:\n")
    parsed = parse_requirements(path, extras="*")
    assert "numpy" in parsed.requirements
    assert not parsed.optional_dependencies
    assert tomllib.loads(yaml_to_toml(path))["tool"]["unidep"] == {
        "dependencies": ["numpy"],
    }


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


def test_yaml_conversion_and_doctor_validate_env_vars(tmp_path: Path) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text("env_vars: {TOKEN: {command: not-an-argv-list}}\n")
    with pytest.raises(
        ValueError,
        match=r"env_vars\.TOKEN\.command.*requirements\.yaml",
    ):
        yaml_to_toml(path)

    (finding,) = _check_project_local_dependencies(tmp_path)
    assert finding.code == "project-local-dependency-scan-failed"
    assert finding.details is not None
    assert "env_vars.TOKEN.command" in finding.details


def test_doctor_reports_unsatisfied_requires_unidep(tmp_path: Path) -> None:
    path = tmp_path / "pyproject.toml"
    path.write_text('[tool.unidep]\nrequires-unidep = ">=999.0"\nfuture-key = true\n')

    (finding,) = _check_project_local_dependencies(tmp_path)

    assert finding.code == "project-local-dependency-scan-failed"
    assert finding.details is not None
    assert str(path) in finding.details
    assert "Upgrade unidep" in finding.details
