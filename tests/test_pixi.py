"""Tests for simple Pixi.toml generation."""

from __future__ import annotations

import os
import sys
import textwrap
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

from unidep._conflicts import VersionConflictError
from unidep._dependencies_parsing import DependencyEntry, DependencyOrigin
from unidep._pixi import (
    _add_editable_local_dependencies,
    _add_single_file_optional_environments,
    _derive_feature_names,
    _discover_local_dependency_graph,
    _editable_dependency_path,
    _environment_editable_overrides,
    _extract_dependencies,
    _feature_platforms_for_entries,
    _filter_targets_by_platforms,
    _local_extras_by_path,
    _make_pip_version_spec,
    _parse_direct_requirements_for_node,
    _parse_version_build,
    _unique_env_name,
    _unique_optional_feature_name,
    generate_pixi_toml,
)
from unidep.platform_definitions import Spec
from unidep.utils import PathWithExtras

_UNSET = object()


def _write_file(path: Path, content: str) -> Path:
    path.write_text(textwrap.dedent(content))
    return path


def _make_local_checkout(path: Path, name: str) -> None:
    path.mkdir()
    script = f"from setuptools import setup; setup(name={name!r})"
    (path / "setup.py").write_text(script)


def _generate_and_load(
    output_file: Path,
    *requirements_files: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    if "verbose" not in kwargs:
        kwargs["verbose"] = False
    generate_pixi_toml(*requirements_files, output_file=output_file, **kwargs)
    with output_file.open("rb") as f:
        return tomllib.load(f)


def _setup_app_lib_other(
    tmp_path: Path,
    app_optional_deps: str,
) -> tuple[Path, Path]:
    """Create app/lib/other monorepo layout and return (app_req, other_req)."""
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    deps_block = textwrap.indent(textwrap.dedent(app_optional_deps), "    ")
    yaml_content = (
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        "  - pandas\n"
        "optional_dependencies:\n"
        "  dev:\n"
        f"{deps_block}"
    )
    app_req = app_dir / "requirements.yaml"
    app_req.write_text(yaml_content)

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_req = _write_file(
        other_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - scipy
        """,
    )

    return app_req, other_req


def test_simple_pixi_generation(tmp_path: Path) -> None:
    """Test basic pixi.toml generation from a single requirements.yaml."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy >=1.20
          - pandas
          - pip: requests
        platforms:
          - linux-64
          - osx-arm64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        project_name="test-project",
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    # Check basic structure
    assert "[workspace]" in content
    assert 'name = "test-project"' in content
    assert "conda-forge" in content
    assert "linux-64" in content
    assert "osx-arm64" in content

    # Check dependencies
    assert "[dependencies]" in content
    assert 'numpy = ">=1.20"' in content
    assert 'pandas = "*"' in content

    assert "[pypi-dependencies]" in content
    assert 'requests = "*"' in content


def test_channels_resolution_behaviors(tmp_path: Path) -> None:
    """Explicit channels override file/default channels, while None falls back."""
    cases: list[tuple[str, str, object, list[str]]] = [
        (
            "override",
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy
            platforms:
              - linux-64
            """,
            ["defaults", "bioconda"],
            ["defaults", "bioconda"],
        ),
        (
            "fallback",
            """\
            dependencies:
              - numpy
            platforms:
              - linux-64
            """,
            _UNSET,
            ["conda-forge"],
        ),
        (
            "empty-explicit",
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy
            platforms:
              - linux-64
            """,
            [],
            [],
        ),
    ]

    for case_name, req_content, channels_arg, expected in cases:
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        req_file = _write_file(case_dir / "requirements.yaml", req_content)
        output_file = case_dir / "pixi.toml"
        kwargs: dict[str, Any] = {}
        if channels_arg is not _UNSET:
            kwargs["channels"] = channels_arg

        data = _generate_and_load(output_file, req_file, **kwargs)
        assert data["workspace"]["channels"] == expected


def test_monorepo_pixi_generation(tmp_path: Path) -> None:
    """Test pixi.toml generation with features for multiple requirements files."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - conda: scipy
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
          - pip: requests
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req1,
        req2,
        project_name="monorepo",
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    # Check project section
    assert "[workspace]" in content
    assert 'name = "monorepo"' in content

    # Check feature dependencies (TOML writes them directly without parent section)
    assert "[feature.project1.dependencies]" in content
    assert 'numpy = "*"' in content
    assert 'scipy = "*"' in content

    assert "[feature.project2.dependencies]" in content
    assert 'pandas = "*"' in content

    assert "[feature.project2.pypi-dependencies]" in content
    assert 'requests = "*"' in content

    # Check environments (be flexible with TOML formatting)
    assert "[environments]" in content
    assert "default =" in content
    assert "project1" in content
    assert "project2" in content
    # Verify that default includes both projects
    assert content.count('"project1"') >= 1
    assert content.count('"project2"') >= 1


def test_pixi_monorepo_feature_names_unique_for_same_leaf_dir(tmp_path: Path) -> None:
    """Feature names should not collide when leaf directory names are identical."""
    apps_api_dir = tmp_path / "apps" / "api"
    apps_api_dir.mkdir(parents=True)
    apps_req = _write_file(
        apps_api_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    libs_api_dir = tmp_path / "libs" / "api"
    libs_api_dir.mkdir(parents=True)
    libs_req = _write_file(
        libs_api_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", apps_req, libs_req)

    features = data["feature"]
    assert len(features) == 2
    assert len(set(features)) == 2

    numpy_features = [
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("numpy") == "*"
    ]
    pandas_features = [
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("pandas") == "*"
    ]
    assert len(numpy_features) == 1
    assert len(pandas_features) == 1
    assert numpy_features[0] != pandas_features[0]
    assert set(data["environments"]["default"]) == {
        numpy_features[0],
        pandas_features[0],
    }


def test_pixi_monorepo_feature_name_not_empty_for_relative_root_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relative root-level requirements file should not produce an empty feature key."""
    root_req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    sub_dir = tmp_path / "project"
    sub_dir.mkdir()
    sub_req = _write_file(
        sub_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]
    output_file = tmp_path / "pixi.toml"
    data = _generate_and_load(
        output_file,
        root_req.relative_to(tmp_path),
        sub_req.relative_to(tmp_path),
    )

    features = data["feature"]
    assert len(features) == 2
    assert "" not in features
    assert all(name for name in features)


def test_pixi_with_version_pins(tmp_path: Path) -> None:
    """Test that version pins are passed through without resolution."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy >=1.20,<2.0
          - conda: scipy =1.9.0
          - pip: requests >2.20
          - sympy >= 1.11
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()

    # Check that pins are preserved exactly (spaces removed)
    assert 'numpy = ">=1.20,<2.0"' in content
    assert 'scipy = "=1.9.0"' in content
    assert 'requests = ">2.20"' in content
    assert 'sympy = ">=1.11"' in content  # Space should be removed


def test_pixi_normalizes_single_equals_for_pip_pins(tmp_path: Path) -> None:
    """Pip pins with single '=' should be normalized to '=='."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pip: pygsti =0.9.13.3
        """,
    )
    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
    )

    assert data["pypi-dependencies"]["pygsti"] == "==0.9.13.3"


def test_pixi_direct_url_pypi_dependency_uses_url_table(tmp_path: Path) -> None:
    """Direct URL PyPI dependencies must use Pixi's table syntax."""
    url = "https://files.pythonhosted.org/packages/example/pyqir.whl#sha256=abc"
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        f"""\
        dependencies:
          - pip: pyqir @ {url}:linux64
        platforms:
          - linux-64
          - osx-arm64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
    )

    assert data["target"]["linux-64"]["pypi-dependencies"]["pyqir"] == {
        "url": url,
    }
    assert "osx-arm64" not in data.get("target", {})


def test_pixi_prefers_pip_pin_over_unpinned_conda(tmp_path: Path) -> None:
    """Pinned pip spec should override unpinned conda spec."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - pip: foo >=1.2
            conda: foo
        """,
    )
    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
    )

    assert data["dependencies"].get("foo") is None
    assert data["pypi-dependencies"]["foo"] == ">=1.2"


def test_pixi_prefers_conda_for_unpinned_both_sources(tmp_path: Path) -> None:
    """Unpinned dependencies available in both sources should use conda only."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - pandas
        """,
    )
    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
    )

    deps = data["dependencies"]
    assert deps["numpy"] == "*"
    assert deps["pandas"] == "*"
    assert "pypi-dependencies" not in data


def test_pixi_prefers_conda_for_equally_pinned_both_sources(tmp_path: Path) -> None:
    """When conda and pip have the same pin, use conda only."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - scipy >=1.10
        """,
    )
    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
    )

    assert data["dependencies"]["scipy"] == ">=1.10"
    assert "pypi-dependencies" not in data


# --- Parametrized single-platform conflict resolution tests ---


@pytest.mark.parametrize(
    (
        "deps_yaml",
        "in_universal",
        "in_universal_pypi",
        "in_target_deps",
        "in_target_pypi",
    ),
    [
        pytest.param(
            """\
            - click
            - pip: click ==0.1 # [linux64]
            """,
            None,
            "==0.1",
            None,
            None,
            id="universal-conda-target-pip",
        ),
        pytest.param(
            """\
            - conda: click >=8
            - pip: click ==0.1 # [linux64]
            """,
            None,
            "==0.1",
            None,
            None,
            id="universal-pinned-conda-target-pinned-pip-prefers-target",
        ),
        pytest.param(
            """\
            - conda: click >=8
            - pip: click # [linux64]
            """,
            ">=8",
            None,
            None,
            None,
            id="universal-pinned-conda-beats-target-unpinned-pip",
        ),
        pytest.param(
            """\
            - pip: click
            - conda: click >=8 # [linux64]
            """,
            ">=8",
            None,
            None,
            None,
            id="universal-pip-target-conda-prefers-narrower-conda",
        ),
        pytest.param(
            """\
            - pip: click ==0.1
            - conda: click # [linux64]
            """,
            None,
            "==0.1",
            None,
            None,
            id="universal-pinned-pip-beats-target-unpinned-conda",
        ),
    ],
)
def test_pixi_reconciles_single_platform_conflict(
    tmp_path: Path,
    deps_yaml: str,
    in_universal: str | None,
    in_universal_pypi: str | None,
    in_target_deps: str | None,
    in_target_pypi: str | None,
) -> None:
    """Single-platform pixi output compresses the winner into the universal section."""
    deps_block = textwrap.indent(textwrap.dedent(deps_yaml), "  ")
    yaml_content = (
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        f"{deps_block}"
        "platforms:\n"
        "  - linux-64\n"
    )
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(yaml_content)
    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    if in_universal is not None:
        assert data["dependencies"]["click"] == in_universal
    else:
        assert "click" not in data.get("dependencies", {})

    if in_universal_pypi is not None:
        assert data["pypi-dependencies"]["click"] == in_universal_pypi
    else:
        assert "click" not in data.get("pypi-dependencies", {})

    linux_target = data.get("target", {}).get("linux-64", {})
    if in_target_deps is not None:
        assert linux_target["dependencies"]["click"] == in_target_deps
    else:
        assert "click" not in linux_target.get("dependencies", {})

    if in_target_pypi is not None:
        assert linux_target["pypi-dependencies"]["click"] == in_target_pypi
    else:
        assert "click" not in linux_target.get("pypi-dependencies", {})


def test_pixi_reconcile_is_order_independent_for_universal_and_target_conflicts(
    tmp_path: Path,
) -> None:
    """Universal/target conflict reconciliation should not depend on declaration order."""
    req_target_then_universal = _write_file(
        tmp_path / "target_then_universal.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pip: click ==0.1 # [linux64]
          - conda: click >=8
        platforms:
          - linux-64
        """,
    )

    req_universal_then_target = _write_file(
        tmp_path / "universal_then_target.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: click >=8
          - pip: click ==0.1 # [linux64]
        platforms:
          - linux-64
        """,
    )

    out1 = tmp_path / "pixi-target-then-universal.toml"
    out2 = tmp_path / "pixi-universal-then-target.toml"
    data1 = _generate_and_load(out1, req_target_then_universal)
    data2 = _generate_and_load(out2, req_universal_then_target)

    assert data1 == data2
    assert "click" not in data1.get("dependencies", {})
    assert data1["pypi-dependencies"]["click"] == "==0.1"
    assert "target" not in data1


def test_pixi_demoted_reconciliation_is_order_independent_with_repeated_universals(
    tmp_path: Path,
) -> None:
    """All declaration orders should yield the same reconciled demoted result."""
    deps = [
        "- conda: click >=8",
        "- pip: click ==0.1 # [linux64]",
        "- conda: click >=9",
    ]

    results = []
    for i, dep_order in enumerate(permutations(deps)):
        deps_block = "\n".join(f"  {dep}" for dep in dep_order)
        req_file = _write_file(
            tmp_path / f"requirements-{i}.yaml",
            (
                "channels:\n"
                "  - conda-forge\n"
                "dependencies:\n"
                f"{deps_block}\n"
                "platforms:\n"
                "  - linux-64\n"
                "  - osx-64\n"
            ),
        )
        data = _generate_and_load(tmp_path / f"pixi-{i}.toml", req_file)

        assert data["target"]["linux-64"]["pypi-dependencies"]["click"] == "==0.1"
        assert data["target"]["osx-64"]["dependencies"]["click"] == ">=9"
        assert "click" not in data.get("dependencies", {})
        assert "click" not in data.get("pypi-dependencies", {})
        results.append(data)

    assert all(result == results[0] for result in results[1:])


# --- Parametrized multiplatform conflict resolution tests ---


@pytest.mark.parametrize(
    ("deps_yaml", "linux_section", "linux_val", "osx_section", "osx_val"),
    [
        pytest.param(
            """\
            - conda: click >=8
            - pip: click ==0.1 # [linux64]
            """,
            "pypi-dependencies",
            "==0.1",
            "dependencies",
            ">=8",
            id="universal-conda-target-pip-multiplatform",
        ),
        pytest.param(
            """\
            - pip: click ==0.1
            - conda: click >=8 # [linux64]
            """,
            "dependencies",
            ">=8",
            "pypi-dependencies",
            "==0.1",
            id="universal-pip-target-conda-multiplatform",
        ),
    ],
)
def test_pixi_reconciles_multiplatform_conflict(
    tmp_path: Path,
    deps_yaml: str,
    linux_section: str,
    linux_val: str,
    osx_section: str,
    osx_val: str,
) -> None:
    """Universal deps should be promoted to non-overriding target platforms."""
    deps_block = textwrap.indent(textwrap.dedent(deps_yaml), "  ")
    yaml_content = (
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        f"{deps_block}"
        "platforms:\n"
        "  - linux-64\n"
        "  - osx-arm64\n"
    )
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(yaml_content)
    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert "click" not in data.get("dependencies", {})
    assert "click" not in data.get("pypi-dependencies", {})
    assert data["target"]["linux-64"][linux_section]["click"] == linux_val
    assert data["target"]["osx-arm64"][osx_section]["click"] == osx_val


def test_pixi_with_local_package(tmp_path: Path) -> None:
    """Test that local packages are added as editable dependencies."""
    project_dir = tmp_path / "my_package"
    project_dir.mkdir()

    _write_file(
        project_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    _write_file(
        project_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "my-package"
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        project_dir,
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    assert "pypi-dependencies" in content
    assert "my_package" in content
    assert 'path = "./my_package"' in content
    assert "editable = true" in content
    assert 'numpy = "*"' in content


def test_pixi_single_file_editable_path_relative_to_output(tmp_path: Path) -> None:
    """Single-file mode should use editable path relative to output location."""
    project_dir = tmp_path / "services" / "api"
    project_dir.mkdir(parents=True)

    _write_file(
        project_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    _write_file(
        project_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "My..LIB_name"
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", project_dir / "requirements.yaml")

    editable = {"path": "./services/api", "editable": True}
    assert data["pypi-dependencies"] == {"My__LIB_name": editable}
    assert data["pypi-options"]["dependency-overrides"] == {"my-lib-name": editable}


def test_pixi_single_file_includes_local_dependency_package_as_editable(
    tmp_path: Path,
) -> None:
    """Single-file mode should install local dependency projects as editable packages."""
    app_dir = tmp_path / "app"
    _make_local_checkout(app_dir, "app")
    _make_local_checkout(tmp_path / "leaf", "leaf")
    req_file = _write_file(
        app_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - pip: LIB[extra] >=1.0
        local_dependencies:
          - ../lib
        """,
    )

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "requirements.yaml",
        """\
        dependencies:
          - pandas
        local_dependencies:
          - ../leaf
        """,
    )
    _write_file(
        lib_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "lib"
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert data["dependencies"]["numpy"] == "*"
    assert data["dependencies"]["pandas"] == "*"
    overrides = {
        name: {"path": f"./{name}", "editable": True} for name in ("app", "lib", "leaf")
    }
    overrides["lib"]["extras"] = ["extra"]
    assert data["pypi-options"]["dependency-overrides"] == overrides
    assert data["pypi-dependencies"] == {
        "app": overrides["app"],
        "LIB": overrides["lib"],
        "leaf": overrides["leaf"],
    }


def test_pixi_empty_dependencies(tmp_path: Path) -> None:
    """Test handling of requirements file with no dependencies."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    assert "[workspace]" in content
    assert "[dependencies]" not in content
    assert "[pypi-dependencies]" not in content
    assert "pypi-options" not in content


def test_pixi_with_platform_selectors(tmp_path: Path) -> None:
    """Test that platform selectors are converted to target sections."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - cuda-toolkit =11.8  # [linux64]
          - pip: pyobjc  # [osx]
        platforms:
          - linux-64
          - osx-arm64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
        project_name="test-selectors",
    )

    assert data["dependencies"]["numpy"] == "*"
    assert "cuda-toolkit" not in data["dependencies"]
    assert "pyobjc" not in data.get("pypi-dependencies", {})

    assert data["target"]["linux-64"]["dependencies"]["cuda-toolkit"] == "=11.8"
    osx_target = data["target"].get("osx-arm64") or data["target"].get("osx-64")
    assert osx_target is not None
    assert osx_target["pypi-dependencies"]["pyobjc"] == "*"


def test_pixi_selector_targets_preserved_without_explicit_platforms(
    tmp_path: Path,
) -> None:
    """Selector targets should not be dropped when input files omit platforms."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - cuda-toolkit  # [linux64]
          - pip: pyobjc  # [osx]
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert "linux-64" in data["workspace"]["platforms"]
    assert any(p in data["workspace"]["platforms"] for p in ("osx-64", "osx-arm64"))
    assert data["target"]["linux-64"]["dependencies"]["cuda-toolkit"] == "*"
    osx_target = data["target"].get("osx-arm64") or data["target"].get("osx-64")
    assert osx_target is not None
    assert osx_target["pypi-dependencies"]["pyobjc"] == "*"


def test_pixi_with_multiple_platform_selectors(tmp_path: Path) -> None:
    """Test that broad selectors like 'unix' expand to multiple platforms."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - readline  # [unix]
          - pywin32  # [win64]
        platforms:
          - linux-64
          - osx-arm64
          - win-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
        project_name="test-multi-platform",
    )

    assert data["dependencies"]["numpy"] == "*"
    assert "readline" not in data["dependencies"]
    assert "pywin32" not in data["dependencies"]
    assert data["target"]["linux-64"]["dependencies"]["readline"] == "*"
    assert data["target"]["osx-arm64"]["dependencies"]["readline"] == "*"
    assert data["target"]["win-64"]["dependencies"]["pywin32"] == "*"


def test_pixi_monorepo_with_platform_selectors(tmp_path: Path) -> None:
    """Test platform selectors in monorepo mode (multiple files)."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - cuda-toolkit  # [linux64]
        platforms:
          - linux-64
          - osx-arm64
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
          - pip: pyobjc  # [arm64]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req1,
        req2,
        project_name="monorepo-selectors",
    )

    project1 = data["feature"]["project1"]
    project2 = data["feature"]["project2"]

    assert "dependencies" not in project1
    assert project1["target"]["linux-64"]["dependencies"]["numpy"] == "*"
    assert project1["target"]["osx-arm64"]["dependencies"]["numpy"] == "*"
    assert project1["target"]["linux-64"]["dependencies"]["cuda-toolkit"] == "*"

    assert project2["dependencies"]["pandas"] == "*"
    assert "pyobjc" not in project2.get("pypi-dependencies", {})
    assert project2["target"]["osx-arm64"]["pypi-dependencies"]["pyobjc"] == "*"


def test_pixi_monorepo_preserves_selector_only_platforms_without_declared_platforms(
    tmp_path: Path,
) -> None:
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        platforms:
          - linux-64
        dependencies:
          - numpy
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pip: pyobjc  # [osx]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req1,
        req2,
        project_name="monorepo-selector-only-platforms",
    )

    assert data["workspace"]["platforms"] == ["linux-64", "osx-64", "osx-arm64"]
    project2 = data["feature"]["project2"]
    assert "pypi-dependencies" not in project2
    assert project2["target"]["osx-64"]["pypi-dependencies"]["pyobjc"] == "*"
    assert project2["target"]["osx-arm64"]["pypi-dependencies"]["pyobjc"] == "*"


def test_pixi_single_file_preserves_selector_only_platforms_without_declared_platforms(
    tmp_path: Path,
) -> None:
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy  # [linux]
          - numpy  # [osx]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req,
        project_name="single-file-selector-only-platforms",
    )

    assert data["workspace"]["platforms"] == [
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "osx-64",
        "osx-arm64",
    ]
    assert data["dependencies"]["numpy"] == "*"
    assert "target" not in data


def test_pixi_monorepo_optional_group_preserves_selector_only_platforms(
    tmp_path: Path,
) -> None:
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        platforms:
          - linux-64
        dependencies:
          - numpy
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        optional_dependencies:
          dev:
            - pip: pyobjc  # [osx]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req1,
        req2,
        project_name="monorepo-selector-only-optional-platforms",
    )

    assert data["workspace"]["platforms"] == ["linux-64", "osx-64", "osx-arm64"]
    project2_dev = data["feature"]["project2-dev"]
    assert "pypi-dependencies" not in project2_dev
    assert project2_dev["target"]["osx-64"]["pypi-dependencies"]["pyobjc"] == "*"
    assert project2_dev["target"]["osx-arm64"]["pypi-dependencies"]["pyobjc"] == "*"


def test_pixi_single_file_optional_group_preserves_selector_only_platforms(
    tmp_path: Path,
) -> None:
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        optional_dependencies:
          dev:
            - numpy  # [linux]
            - numpy  # [osx]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req,
        project_name="single-file-selector-only-optional-platforms",
    )

    assert data["workspace"]["platforms"] == [
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "osx-64",
        "osx-arm64",
    ]
    assert data["feature"]["dev"]["dependencies"]["numpy"] == "*"


def test_pixi_single_file_optional_group_keeps_platform_specific_dep_targeted(
    tmp_path: Path,
) -> None:
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - click  # [linux]
        optional_dependencies:
          dev:
            - pip: pyobjc  # [osx]
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req,
        project_name="single-file-optional-platform-hoist",
    )

    assert data["workspace"]["platforms"] == [
        "linux-64",
        "linux-aarch64",
        "linux-ppc64le",
        "osx-64",
        "osx-arm64",
    ]
    dev = data["feature"]["dev"]
    assert "pypi-dependencies" not in dev
    assert dev["target"]["osx-64"]["pypi-dependencies"]["pyobjc"] == "*"
    assert dev["target"]["osx-arm64"]["pypi-dependencies"]["pyobjc"] == "*"


@pytest.mark.parametrize(
    ("first_pin", "second_pin"),
    [
        (">1", "<1"),
        ("~=1.0", "<1"),
        ("==1", "!=1"),
    ],
)
def test_pixi_rejects_contradictory_pip_constraints(
    tmp_path: Path,
    first_pin: str,
    second_pin: str,
) -> None:
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        f"""\
        channels:
          - conda-forge
        dependencies:
          - pip: pkg {first_pin}
          - pip: pkg {second_pin}
        """,
    )

    with pytest.raises(VersionConflictError, match="pkg"):
        generate_pixi_toml(req_file, output_file=tmp_path / "pixi.toml", verbose=False)


def test_pixi_monorepo_with_local_packages(tmp_path: Path) -> None:
    """Test that local packages in monorepo are added as editable dependencies."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )
    _write_file(
        project1_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "project-one"
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )
    _write_file(
        project2_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "project-two"
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req1,
        req2,
        project_name="monorepo-local",
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    assert "[feature.project1.pypi-dependencies.project_one]" in content
    assert "[feature.project2.pypi-dependencies.project_two]" in content
    assert 'path = "./project1"' in content
    assert 'path = "./project2"' in content
    assert "editable = true" in content


def test_pixi_monorepo_keeps_unmanaged_local_dependency_as_editable(
    tmp_path: Path,
) -> None:
    """Monorepo mode should keep unmanaged but installable local packages."""
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    req_app = _write_file(
        app_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - ../lib
        """,
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    req_other = _write_file(
        other_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "lib-pkg"
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_app, req_other)

    assert "lib" not in data["feature"]
    app_editable = data["feature"]["app"]["pypi-dependencies"]["lib_pkg"]
    assert app_editable["editable"] is True
    assert app_editable["path"] == "./lib"


@pytest.mark.parametrize("managed", [False, True])
@pytest.mark.parametrize("multi_file", [False, True])
def test_pixi_preserves_local_dependency_extras(
    tmp_path: Path,
    *,
    managed: bool,
    multi_file: bool,
) -> None:
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    app = _write_file(
        app_dir / "requirements.yaml",
        """\
        dependencies: [numpy]
        local_dependencies: ["../lib[fast]"]
        optional_dependencies:
          dev: ["../lib[fast,slow]"]
        """,
    )
    lib = tmp_path / "lib"
    lib.mkdir()
    _write_file(
        lib / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]
        [project]
        name = "lib"
        [project.optional-dependencies]
        fast = ["six"]
        slow = ["idna"]
        """,
    )
    if managed:
        _write_file(lib / "requirements.yaml", "dependencies: []\n")
    other = _write_file(tmp_path / "other.yaml", "dependencies: [scipy]\n")
    roots = (app, other) if multi_file else (app,)
    data = _generate_and_load(tmp_path / "pixi.toml", *roots)

    features = data["feature"]
    base = features["lib" if managed else "app"] if multi_file else data
    editable = {"path": "./lib", "editable": True, "extras": ["fast"]}
    assert base["pypi-dependencies"]["lib"] == editable
    assert base["pypi-options"]["dependency-overrides"]["lib"] == editable

    dev = "app-dev" if multi_file else "dev"
    overrides = [
        features[name].get("pypi-options", {}).get("dependency-overrides", {})
        for name in data["environments"][dev]
    ]
    assert next(specs["lib"] for specs in overrides if "lib" in specs) == {
        **editable,
        "extras": ["fast", "slow"],
    }


def test_pixi_monorepo_optional_unmanaged_deduped_against_base(
    tmp_path: Path,
) -> None:
    """Unmanaged local dep in both base and optional should only appear in base feature."""
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    _write_file(
        app_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - ../lib
        optional_dependencies:
          dev:
            - ../lib
            - xarray
        """,
    )

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "lib-pkg"
        """,
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    _write_file(
        other_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        app_dir / "requirements.yaml",
        other_dir / "requirements.yaml",
    )

    assert "lib_pkg" in data["feature"]["app"]["pypi-dependencies"]
    assert data["feature"]["app"]["pypi-options"]["dependency-overrides"] == {
        "lib-pkg": {"path": "./lib", "editable": True},
    }
    assert data["feature"]["app-dev"] == {"dependencies": {"xarray": "*"}}


def test_pixi_monorepo_optional_unmanaged_only_group_creates_feature(
    tmp_path: Path,
) -> None:
    """An optional group with only unmanaged local deps should still create a feature."""
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    _write_file(
        app_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          dev:
            - ../lib
        """,
    )

    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "lib-pkg"
        """,
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    _write_file(
        other_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        app_dir / "requirements.yaml",
        other_dir / "requirements.yaml",
    )

    opt_feature = data["feature"]["app-dev"]
    opt_pypi = opt_feature["pypi-dependencies"]
    assert opt_pypi == {"lib_pkg": {"path": "./lib", "editable": True}}
    assert opt_feature["pypi-options"]["dependency-overrides"] == {
        "lib-pkg": opt_pypi["lib_pkg"],
    }
    assert "app-dev" in data["environments"]["app-dev"]


def test_pixi_monorepo_editable_paths_use_project_paths(tmp_path: Path) -> None:
    """Editable paths should point to project dirs, not derived feature names."""
    apps_api_dir = tmp_path / "apps" / "api"
    apps_api_dir.mkdir(parents=True)
    _write_file(
        apps_api_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )
    _write_file(
        apps_api_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "apps-api"
        """,
    )

    libs_api_dir = tmp_path / "libs" / "api"
    libs_api_dir.mkdir(parents=True)
    _write_file(
        libs_api_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )
    _write_file(
        libs_api_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]

        [project]
        name = "libs-api"
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        apps_api_dir / "requirements.yaml",
        libs_api_dir / "requirements.yaml",
    )

    editable_paths = {
        dep_data["path"]
        for feature in data["feature"].values()
        for dep_data in feature.get("pypi-dependencies", {}).values()
        if isinstance(dep_data, dict) and dep_data.get("editable") is True
    }
    assert editable_paths == {"./apps/api", "./libs/api"}


def test_pixi_monorepo_shared_local_file_becomes_single_feature(tmp_path: Path) -> None:
    """Shared local requirements should be represented as a separate feature."""
    _write_file(
        tmp_path / "dev-requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pytest
        """,
    )

    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - ../dev-requirements.yaml
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        local_dependencies:
          - ../dev-requirements.yaml
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req1, req2)

    features = data["feature"]
    project1_feature = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("numpy") == "*"
    )
    project2_feature = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("pandas") == "*"
    )
    shared_feature = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("pytest") == "*"
    )

    assert project1_feature != shared_feature
    assert project2_feature != shared_feature
    assert shared_feature.startswith("dev-requirements")
    assert "pytest" not in features[project1_feature].get("dependencies", {})
    assert "pytest" not in features[project2_feature].get("dependencies", {})

    assert set(data["environments"]["default"]) == {
        project1_feature,
        project2_feature,
        shared_feature,
    }


def test_pixi_monorepo_transitive_local_dependencies_are_composed_in_envs(
    tmp_path: Path,
) -> None:
    """Features should stay local while envs include transitive local dependencies."""
    project_c = tmp_path / "project_c"
    project_c.mkdir()
    _write_file(
        project_c / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - sympy
        """,
    )

    project_b = tmp_path / "project_b"
    _make_local_checkout(project_b, "b")
    _write_file(
        project_b / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        local_dependencies:
          - ../project_c
        """,
    )

    project_a = tmp_path / "project_a"
    project_a.mkdir()
    req_a = _write_file(
        project_a / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - ../project_b
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_a,
        project_c / "requirements.yaml",
    )

    features = data["feature"]
    feature_a = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("numpy") == "*"
    )
    feature_b = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("pandas") == "*"
    )
    feature_c = next(
        name
        for name, feature in features.items()
        if feature.get("dependencies", {}).get("sympy") == "*"
    )

    assert "pandas" not in features[feature_a].get("dependencies", {})
    assert "sympy" not in features[feature_a].get("dependencies", {})
    assert "sympy" not in features[feature_b].get("dependencies", {})

    assert set(data["environments"]["default"]) == {feature_a, feature_b, feature_c}
    assert features[feature_b]["pypi-options"]["dependency-overrides"] == {
        "b": {"path": "./project_b", "editable": True},
    }
    for section in (data, features[feature_a], features[feature_c]):
        assert "pypi-options" not in section


def test_pixi_monorepo_ignores_wheel_local_dependencies_in_graph(
    tmp_path: Path,
) -> None:
    """Multi-file mode should skip wheel/zip locals while discovering features."""
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    wheel_file = wheels_dir / "example-0.1.0-py3-none-any.whl"
    wheel_file.write_text("not-a-real-wheel")

    project1 = tmp_path / "project1"
    project1.mkdir()
    req1 = _write_file(
        project1 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - ../wheels/example-0.1.0-py3-none-any.whl
        """,
    )

    project2 = tmp_path / "project2"
    project2.mkdir()
    req2 = _write_file(
        project2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req1, req2)

    assert set(data["feature"]) == {"project1", "project2"}


def test_pixi_single_file_local_dependency_use_modes(tmp_path: Path) -> None:
    """`use: pypi` should add pip dep, while `use: skip` should add nothing."""
    pypi_local = tmp_path / "pypi_local"
    pypi_local.mkdir()
    _write_file(
        pypi_local / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    skipped_local = tmp_path / "skipped_local"
    skipped_local.mkdir()
    _write_file(
        skipped_local / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - scipy
        """,
    )
    for project in (pypi_local, skipped_local):
        _write_file(project / "setup.py", "from setuptools import setup; setup()")

    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        local_dependencies:
          - local: ./pypi_local
            use: pypi
            pypi: pypi-local-package >=1.2
          - local: ./skipped_local
            use: skip
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert data["dependencies"]["numpy"] == "*"
    assert "pandas" not in data["dependencies"]
    assert "scipy" not in data["dependencies"]
    assert data["pypi-dependencies"]["pypi-local-package"] == ">=1.2"
    assert "skipped_local" not in data.get("pypi-dependencies", {})
    assert "target" not in data
    assert "pypi-options" not in data


def test_pixi_with_directory_input(tmp_path: Path) -> None:
    """Test passing a directory instead of a file."""
    project_dir = tmp_path / "myproject"
    project_dir.mkdir()
    _write_file(
        project_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        project_dir,
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()
    assert 'numpy = "*"' in content


def test_pixi_verbose_output(tmp_path: Path, capsys: object) -> None:
    """Test verbose output mode."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        output_file=output_file,
        verbose=True,
    )

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert "Generated pixi.toml" in captured.out


def test_pixi_fallback_package_name(tmp_path: Path) -> None:
    """Test fallback to directory name when pyproject.toml has no project.name."""
    project_dir = tmp_path / "my_fallback_pkg"
    project_dir.mkdir()

    _write_file(
        project_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    _write_file(
        project_dir / "pyproject.toml",
        """\
        [build-system]
        requires = ["setuptools"]
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        project_dir,
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()
    assert "my_fallback_pkg" in content


def test_pixi_filtering_removes_empty_targets(tmp_path: Path) -> None:
    """Test that filtering removes targets entirely when no platforms match."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - cuda-toolkit  # [linux64]
        platforms:
          - osx-arm64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()
    assert "cuda-toolkit" not in content
    assert "[target." not in content


def test_pixi_stdout_output(tmp_path: Path, capsys: object) -> None:
    """Test output to stdout when output_file is None."""
    _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        platforms:
          - linux-64
        """,
    )

    generate_pixi_toml(
        tmp_path / "requirements.yaml",
        output_file=None,
        verbose=False,
    )

    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert 'numpy = "*"' in captured.out
    assert "[workspace]" in captured.out


def test_pixi_monorepo_with_directory_input(tmp_path: Path) -> None:
    """Test monorepo mode passing directories instead of files."""
    project1_dir = tmp_path / "proj1"
    project1_dir.mkdir()
    _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    project2_dir = tmp_path / "proj2"
    project2_dir.mkdir()
    _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        project1_dir,
        project2_dir,
        project_name="monorepo-dirs",
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()
    assert "[feature.proj1.dependencies]" in content
    assert "[feature.proj2.dependencies]" in content


def test_pixi_monorepo_filtering_removes_empty_feature_targets(tmp_path: Path) -> None:
    """Test that filtering removes empty feature targets in monorepo mode."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
          - cuda-toolkit  # [linux64]
        platforms:
          - osx-arm64
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req1,
        req2,
        project_name="monorepo-filter",
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()
    assert "cuda-toolkit" not in content
    assert "[feature.project1.target.osx-arm64.dependencies]" in content
    assert "[feature.project1.target.linux-64.dependencies]" not in content


def test_pixi_default_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that generate_pixi_toml uses cwd when no args provided."""
    _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        platforms:
          - linux-64
        """,
    )

    monkeypatch.chdir(tmp_path)  # type: ignore[attr-defined]

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()
    assert 'numpy = "*"' in content


def test_pixi_optional_dependencies_single_file(tmp_path: Path) -> None:
    """Test optional dependencies with realistic user scenario."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy >=1.20
        optional_dependencies:
          dev:
            - pytest >=7.0
            - pip: black
            - pexpect  # [unix]
            - wexpect  # [win64]
          docs:
            - sphinx
            - sphinx-rtd-theme
        platforms:
          - linux-64
          - win-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        project_name="test-project",
        output_file=output_file,
        verbose=False,
    )

    assert output_file.exists()
    content = output_file.read_text()

    assert "[dependencies]" in content
    assert 'numpy = ">=1.20"' in content

    assert "[feature.dev.dependencies]" in content
    assert 'pytest = ">=7.0"' in content
    assert "[feature.dev.pypi-dependencies]" in content
    assert 'black = "*"' in content
    assert "[feature.dev.target.linux-64.dependencies]" in content
    assert "[feature.dev.target.win-64.dependencies]" in content

    assert "[feature.docs.dependencies]" in content
    assert 'sphinx = "*"' in content

    assert "[environments]" in content
    assert "default = []" in content
    assert "dev = [" in content
    assert "docs = [" in content
    assert "all = [" in content


def test_pixi_optional_dependencies_single_group(tmp_path: Path) -> None:
    """Test single optional group doesn't create 'all' environment."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          test:
            - pytest
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req_file,
        project_name="test-project",
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()

    assert "[feature.test.dependencies]" in content
    assert 'pytest = "*"' in content
    assert "all = [" not in content


def test_pixi_single_file_optional_group_named_all_keeps_unique_env(
    tmp_path: Path,
) -> None:
    """A user-defined optional group named 'all' should not be overwritten."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          all:
            - pandas
          dev:
            - pytest
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert "all" in data["feature"]
    assert "dev" in data["feature"]

    envs = data["environments"]
    assert envs["all"] == ["all", "dev"]
    user_all_envs = [name for name, feats in envs.items() if feats == ["all"]]
    assert len(user_all_envs) == 1
    assert user_all_envs[0] != "all"


def test_pixi_single_file_optional_local_dependency_stays_optional(
    tmp_path: Path,
) -> None:
    """Optional local deps should appear in optional features, not root deps."""
    local_dep_dir = tmp_path / "localdep"
    local_dep_dir.mkdir()
    _write_file(
        local_dep_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    root_req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          dev:
            - ./localdep
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", root_req)

    assert data["dependencies"]["numpy"] == "*"
    assert "pandas" not in data.get("dependencies", {})
    assert data["feature"]["dev"]["dependencies"]["pandas"] == "*"
    assert data["environments"]["default"] == []
    assert data["environments"]["dev"] == ["dev"]


def test_pixi_optional_dependencies_monorepo(tmp_path: Path) -> None:
    """Test optional dependencies in monorepo setup."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          test:
            - pytest
        platforms:
          - linux-64
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        optional_dependencies:
          lint:
            - black
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(
        req1,
        req2,
        project_name="monorepo",
        output_file=output_file,
        verbose=False,
    )

    content = output_file.read_text()

    assert "[feature.project1.target.linux-64.dependencies]" in content
    assert 'numpy = "*"' in content
    assert "[feature.project2.target.linux-64.dependencies]" in content
    assert 'pandas = "*"' in content

    assert "[feature.project1-test.target.linux-64.dependencies]" in content
    assert 'pytest = "*"' in content
    assert "[feature.project2-lint.target.linux-64.dependencies]" in content
    assert 'black = "*"' in content


def test_pixi_monorepo_optional_local_dependency_is_only_in_optional_env(
    tmp_path: Path,
) -> None:
    """Optional local projects should be included only in the optional env."""
    app_req, other_req = _setup_app_lib_other(
        tmp_path,
        """\
        - ../lib
        - pytest
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", app_req, other_req)

    features = data["feature"]
    assert "app" in features
    assert "app-dev" in features
    assert "lib" in features
    assert "other" in features

    envs = data["environments"]
    assert "lib" not in envs["default"]
    assert "lib" in envs["app-dev"]


def test_pixi_monorepo_optional_group_with_only_local_deps_creates_env(
    tmp_path: Path,
) -> None:
    """Local-only optional groups should still create optional environments."""
    app_req, other_req = _setup_app_lib_other(
        tmp_path,
        """\
        - ../lib
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", app_req, other_req)

    features = data["feature"]
    envs = data["environments"]

    assert "app" in features
    assert "lib" in features
    assert "other" in features
    assert "app-dev" not in features
    assert "app-dev" in envs
    assert "lib" not in envs["default"]
    assert "lib" in envs["app-dev"]


def test_pixi_monorepo_optional_feature_name_collision_does_not_overwrite_base_feature(
    tmp_path: Path,
) -> None:
    """Optional feature names must not overwrite existing base feature keys."""
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    _write_file(
        project_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          dev:
            - pytest
        """,
    )

    project_dev_dir = tmp_path / "project-dev"
    project_dev_dir.mkdir()
    _write_file(
        project_dev_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        project_dir / "requirements.yaml",
        project_dev_dir / "requirements.yaml",
    )

    features = data["feature"]
    assert features["project-dev"]["dependencies"]["pandas"] == "*"
    assert features["project-dev-opt"]["dependencies"]["pytest"] == "*"
    assert data["environments"]["project-dev-opt"] == ["project", "project-dev-opt"]


def test_pixi_monorepo_default_env_excludes_optional_features(
    tmp_path: Path,
) -> None:
    """Ensure monorepo default env only includes base features."""
    project1_dir = tmp_path / "project1"
    project1_dir.mkdir()
    req1 = _write_file(
        project1_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          dev:
            - pytest
        platforms:
          - linux-64
        """,
    )

    project2_dir = tmp_path / "project2"
    project2_dir.mkdir()
    req2 = _write_file(
        project2_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req1,
        req2,
        project_name="monorepo",
    )

    envs = data["environments"]
    assert set(envs["default"]) == {"project1", "project2"}
    assert "project1-dev" not in envs["default"]
    assert set(envs["project1-dev"]) == {"project1", "project1-dev"}


def test_pixi_empty_platform_override_uses_file_platforms(tmp_path: Path) -> None:
    """Passing platforms=[] should fall back to platforms from requirements files."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        platforms:
          - linux-64
          - osx-arm64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req_file,
        platforms=[],
    )

    assert set(data["workspace"]["platforms"]) == {"linux-64", "osx-arm64"}


def test_pixi_monorepo_keeps_optional_groups_when_base_feature_empty(
    tmp_path: Path,
) -> None:
    """Optional sub-features should be preserved even when base feature is empty."""
    project1 = tmp_path / "project1"
    project1.mkdir()
    req1 = _write_file(
        project1 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies: []
        optional_dependencies:
          docs:
            - sphinx
        """,
    )

    project2 = tmp_path / "project2"
    project2.mkdir()
    req2 = _write_file(
        project2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req1, req2)

    features = data["feature"]
    assert "project1" not in features
    assert features["project1-docs"]["dependencies"]["sphinx"] == "*"
    assert "project2" in features

    envs = data["environments"]
    assert envs["default"] == ["project2"]
    assert envs["project1-docs"] == ["project1-docs"]


def test_pixi_monorepo_skips_empty_optional_feature_group(tmp_path: Path) -> None:
    """Empty optional groups should not create empty sub-features."""
    project1 = tmp_path / "project1"
    project1.mkdir()
    req1 = _write_file(
        project1 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          docs:
            - pytest
        """,
    )

    project2 = tmp_path / "project2"
    project2.mkdir()
    req2 = _write_file(
        project2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req1,
        req2,
        skip_dependencies=["pytest"],
    )

    assert "project1-docs" not in data["feature"]


def test_derive_feature_names_handles_commonpath_valueerror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature naming should fall back when commonpath raises ValueError."""
    first = tmp_path / "a" / "api"
    second = tmp_path / "b" / "api"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    req1 = first / "requirements.yaml"
    req2 = second / "requirements.yaml"
    req1.write_text("dependencies: [numpy]\n")
    req2.write_text("dependencies: [pandas]\n")

    def _raise_commonpath(_: list[str]) -> str:
        msg = "boom"
        raise ValueError(msg)

    monkeypatch.setattr("unidep._pixi.os.path.commonpath", _raise_commonpath)
    names = _derive_feature_names([req1, req2])
    assert len(names) == 2
    assert len(set(names)) == 2


def test_derive_feature_names_handles_relative_to_valueerror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Feature naming should still be unique if relative_to raises ValueError."""
    root1 = tmp_path / "a+b" / "api"
    root2 = tmp_path / "a b" / "api"
    root3 = tmp_path / "a@b" / "api"
    root1.mkdir(parents=True)
    root2.mkdir(parents=True)
    root3.mkdir(parents=True)
    req1 = root1 / "requirements.yaml"
    req2 = root2 / "requirements.yaml"
    req3 = root3 / "requirements.yaml"
    req1.write_text("dependencies: [numpy]\n")
    req2.write_text("dependencies: [pandas]\n")
    req3.write_text("dependencies: [scipy]\n")

    path_type = type(tmp_path)

    def _raise_relative_to(_self: Path, *_args: object, **_kwargs: object) -> Path:
        msg = "boom"
        raise ValueError(msg)

    monkeypatch.setattr(path_type, "relative_to", _raise_relative_to)
    names = _derive_feature_names([req1, req2, req3])
    assert len(names) == 3
    assert len(set(names)) == 3
    assert any(name.endswith("-2") for name in names)


def test_editable_dependency_path_relative_forms(tmp_path: Path) -> None:
    """Editable path helper should preserve '.' and '../' relative forms."""
    project_dir = tmp_path / "pkg"
    project_dir.mkdir()
    same_dir_output = project_dir / "pixi.toml"
    assert _editable_dependency_path(project_dir, same_dir_output) == "."

    nested_output = tmp_path / "nested" / "pixi.toml"
    nested_output.parent.mkdir()
    assert _editable_dependency_path(project_dir, nested_output) == "../pkg"


def test_editable_dependency_path_cross_drive(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """On Windows, cross-drive paths should fall back to absolute instead of crashing."""
    project_dir = tmp_path / "pkg"
    project_dir.mkdir()
    output = tmp_path / "pixi.toml"

    original_relpath = os.path.relpath

    def raising_relpath(_path: Any, _start: Any = None) -> str:
        msg = "path is on mount 'C:', start on mount 'D:'"
        raise ValueError(msg)

    monkeypatch.setattr(os.path, "relpath", raising_relpath)
    result = _editable_dependency_path(project_dir, output)
    assert project_dir.resolve().as_posix() == result

    monkeypatch.setattr(os.path, "relpath", original_relpath)
    assert _editable_dependency_path(project_dir, output) == "./pkg"


def test_discover_local_dependency_graph_skips_non_local_and_missing(
    tmp_path: Path,
) -> None:
    """Graph discovery should ignore skipped/pypi/missing local entries safely."""
    root = tmp_path / "root"
    root.mkdir()
    req = _write_file(
        root / "requirements.yaml",
        """\
        dependencies:
          - numpy
        local_dependencies:
          - local: ../missing
            use: local
          - local: ../skipme
            use: skip
          - local: ../pypi-alt
            use: pypi
            pypi: foo>=1
        """,
    )

    result = _discover_local_dependency_graph([req])
    assert result.roots == result.discovered
    assert len(result.roots) == 1
    assert result.graph[result.roots[0]] == []
    assert result.optional_group_graph == {}
    assert result.unmanaged_local_graph[result.roots[0]] == []
    assert result.optional_group_unmanaged_graph == {}


# --- Parametrized _parse_direct_requirements_for_node tests ---


@pytest.mark.parametrize(
    ("extras", "req_content", "expected_in"),
    [
        pytest.param(
            ["dev"],
            """\
            dependencies:
              - numpy
            optional_dependencies:
              dev:
                - pytest
            """,
            ["numpy", "pytest"],
            id="selected-extras",
        ),
        pytest.param(
            ["*"],
            """\
            dependencies:
              - numpy
            optional_dependencies:
              dev:
                - pytest
              docs:
                - sphinx
            """,
            ["numpy", "pytest", "sphinx"],
            id="star-extra",
        ),
    ],
)
def test_parse_direct_requirements_for_node_extras(
    tmp_path: Path,
    extras: list[str],
    req_content: str,
    expected_in: list[str],
) -> None:
    """Extras on a local node should merge into required dependencies."""
    req = _write_file(tmp_path / "requirements.yaml", req_content)
    node = PathWithExtras(req, extras)
    parsed = _parse_direct_requirements_for_node(
        node,
        verbose=False,
        ignore_pins=None,
        skip_dependencies=None,
        overwrite_pins=None,
    )
    for name in expected_in:
        assert name in parsed.requirements
    assert parsed.optional_dependencies == {}


def test_pixi_local_scope_deduplicates_nodes_in_cycles(tmp_path: Path) -> None:
    """A scope walk visits each node once and does not include its own root."""
    for directory in ("a", "b"):
        (tmp_path / directory).mkdir()
    req_a = _write_file(
        tmp_path / "a" / "requirements.yaml",
        "local_dependencies: [../b, ../b]\n",
    )
    req_b = _write_file(
        tmp_path / "b" / "requirements.yaml",
        "local_dependencies: [../a]\n",
    )
    graph = _discover_local_dependency_graph([req_a])
    assert graph.discovered == [PathWithExtras(req_a, []), PathWithExtras(req_b, [])]
    assert graph.graph == {PathWithExtras(req_a, []): [PathWithExtras(req_b, [])]}


def test_pixi_with_build_string(tmp_path: Path) -> None:
    """Test pixi.toml generation with build strings in version specs."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: qsimcirq >=0.21.0 cuda*  # [linux64]
          - gcc =11
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(req_file, output_file=output_file, verbose=False)

    content = output_file.read_text()

    assert "[dependencies.qsimcirq]" in content
    assert 'version = ">=0.21.0"' in content
    assert 'build = "cuda*"' in content
    assert 'gcc = "=11"' in content


def test_pixi_with_pip_extras(tmp_path: Path) -> None:
    """Test pixi.toml generation with pip extras."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pip: pipefunc[extras]
          - pip: package[dev,test] >=1.0
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(req_file, output_file=output_file, verbose=False)

    content = output_file.read_text()

    assert "[pypi-dependencies.pipefunc]" in content
    assert 'version = "*"' in content
    assert '"extras"' in content

    assert "[pypi-dependencies.package]" in content
    assert 'version = ">=1.0"' in content
    assert '"dev"' in content
    assert '"test"' in content


def test_pixi_with_merged_constraints(tmp_path: Path) -> None:
    """Test pixi.toml generation merges version constraints."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - scipy >=1.7,<2
          - scipy <1.16
          - numpy >=1.20
          - numpy <2.0
        platforms:
          - linux-64
        """,
    )

    output_file = tmp_path / "pixi.toml"
    generate_pixi_toml(req_file, output_file=output_file, verbose=False)

    content = output_file.read_text()

    assert 'scipy = ">=1.7,<1.16"' in content
    assert 'numpy = ">=1.20,<2.0"' in content


def test_pixi_optional_local_dep_does_not_leak_base_local_deps(
    tmp_path: Path,
) -> None:
    """Base local deps must not appear in optional features."""
    lib1 = tmp_path / "lib1"
    lib1.mkdir()
    _write_file(
        lib1 / "requirements.yaml",
        """\
        dependencies:
          - pandas
          - scipy
        """,
    )

    lib2 = tmp_path / "lib2"
    lib2.mkdir()
    _write_file(
        lib2 / "requirements.yaml",
        """\
        dependencies:
          - requests
        """,
    )

    root_req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        dependencies:
          - numpy
        local_dependencies:
          - ./lib1
        optional_dependencies:
          dev:
            - ./lib2
            - pytest
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", root_req)

    root_deps = set(data.get("dependencies", {}).keys())
    dev_deps = set(data["feature"]["dev"].get("dependencies", {}).keys())

    assert "pandas" in root_deps
    assert "scipy" in root_deps
    assert "pandas" not in dev_deps, "base local dep leaked into optional feature"
    assert "scipy" not in dev_deps, "base local dep leaked into optional feature"
    assert "requests" in dev_deps
    assert "pytest" in dev_deps


# --- Parametrized demotion weak-target tests ---


@pytest.mark.parametrize(
    ("deps_yaml", "osx_dep_section", "osx_click_val"),
    [
        pytest.param(
            """\
            - conda: click >=8
            - pip: click ==0.1  # [linux64]
            - pip: click        # [osx64]
            """,
            "dependencies",
            ">=8",
            id="pinned-narrower-pip-beats-universal-conda",
        ),
        pytest.param(
            """\
            - conda: click
            - pip: click ==0.1  # [linux64]
            - pip: click        # [osx64]
            """,
            "dependencies",
            "*",
            id="unpinned-universal-conda-beats-unpinned-target-pip",
        ),
    ],
)
def test_pixi_demoted_universal_weak_target(
    tmp_path: Path,
    deps_yaml: str,
    osx_dep_section: str,
    osx_click_val: str,
) -> None:
    """Demoted universals should replace weak target overrides correctly."""
    deps_block = textwrap.indent(textwrap.dedent(deps_yaml), "  ")
    yaml_content = (
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        f"{deps_block}"
        "platforms:\n"
        "  - linux-64\n"
        "  - osx-64\n"
    )
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(yaml_content)

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    linux = data["target"]["linux-64"]
    assert linux["pypi-dependencies"]["click"] == "==0.1"

    osx = data["target"]["osx-64"]
    assert osx[osx_dep_section]["click"] == osx_click_val
    if osx_dep_section == "pypi-dependencies":
        assert "click" not in osx.get("dependencies", {})
    else:
        assert "click" not in osx.get("pypi-dependencies", {})


def test_pixi_demoted_universal_uses_latest_merged_constraint(
    tmp_path: Path,
) -> None:
    """Repeated universal specs must not leave a stale weaker constraint in demoted."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: click >=8
          - pip: click ==0.1  # [linux64]
          - conda: click >=9
        platforms:
          - linux-64
          - osx-64
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    # linux-64 should keep the target-specific pip override
    assert data["target"]["linux-64"]["pypi-dependencies"]["click"] == "==0.1"

    # osx-64 must get the final merged constraint (>=9), NOT the stale first (>=8)
    assert data["target"]["osx-64"]["dependencies"]["click"] == ">=9"
    assert "click" not in data["target"]["osx-64"].get("pypi-dependencies", {})

    # Universal should be empty (demoted to per-platform targets)
    assert "click" not in data.get("dependencies", {})
    assert "click" not in data.get("pypi-dependencies", {})


def test_pixi_demoted_universal_merges_constraints_across_demotions(
    tmp_path: Path,
) -> None:
    """Demoted universal constraints should keep cumulative merged bounds."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: click >=8
          - pip: click ==0.1  # [linux64]
          - conda: click <=10
        platforms:
          - linux-64
          - osx-64
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req_file)

    assert data["target"]["linux-64"]["pypi-dependencies"]["click"] == "==0.1"
    assert data["target"]["osx-64"]["dependencies"]["click"] == ">=8,<=10"


def test_pixi_raises_when_losing_pip_alternative_is_internally_contradictory(
    tmp_path: Path,
) -> None:
    """Contradictory pip alternatives should fail even if conda would otherwise win."""
    req_file = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: click >=8
          - pip: click ==0.1 # [linux64]
          - pip: click >=8
          - conda: click >=9 # [linux64]
        platforms:
          - linux-64
          - osx-64
        """,
    )

    with pytest.raises(VersionConflictError, match="click"):
        _generate_and_load(tmp_path / "pixi.toml", req_file)


def test_parse_version_build_whitespace_only() -> None:
    assert _parse_version_build("  ") == "*"


def test_make_pip_version_spec_dict_with_extras() -> None:
    result = _make_pip_version_spec({"version": ">=1.0", "build": "py3*"}, ["extra1"])
    assert result == {"version": ">=1.0", "build": "py3*", "extras": ["extra1"]}


def test_local_extras_by_path_merges_requests(tmp_path: Path) -> None:
    project = tmp_path / "app"
    projects = [
        PathWithExtras(project, ["fast", "*"]),
        PathWithExtras(project / ".." / "app", ["slow", "fast"]),
    ]
    assert _local_extras_by_path(projects) == {project.resolve(): {"fast", "slow"}}


def test_add_editable_local_dependencies_checks_paths(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _make_local_checkout(first, "Pkg_Name")
    _make_local_checkout(second, "pkg-name")

    section: dict[str, Any] = {}
    output = tmp_path / "pixi.toml"
    for _ in range(2):
        _add_editable_local_dependencies(section, {first: set()}, output_file=output)
    editable = {"path": "./first", "editable": True}
    assert section == {"pypi-dependencies": {"Pkg_Name": editable}}
    with pytest.raises(ValueError, match=r"pkg-name.*\./first.*\./second"):
        _add_editable_local_dependencies(section, {second: set()}, output_file=output)


def test_unique_optional_feature_name_double_collision() -> None:
    taken: set[str] = {"feat-dev", "feat-dev-opt"}
    name = _unique_optional_feature_name(
        parent_feature="feat",
        group_name="dev",
        taken_names=taken,
    )
    assert name == "feat-dev-opt-2"
    assert name in taken


def test_unique_env_name_triple_collision() -> None:
    taken: set[str] = {"foo-bar", "foo-bar-2"}
    assert _unique_env_name("foo_bar", taken) == "foo-bar-3"


def test_add_single_file_optional_environments_noop_without_features() -> None:
    pixi_data: dict[str, Any] = {"environments": {}}
    _add_single_file_optional_environments(pixi_data, [])
    assert pixi_data == {"environments": {}}


def test_feature_platforms_for_entries_prefers_override() -> None:
    origin = DependencyOrigin(Path("requirements.yaml"), 0)
    entries = [
        DependencyEntry(
            identifier="numpy",
            selector=None,
            conda=Spec(name="numpy", which="conda"),
            pip=None,
            origin=origin,
        ),
    ]

    assert _feature_platforms_for_entries(
        entries=entries,
        declared_platforms=["linux-64"],
        global_declared_platforms={"osx-arm64"},
        platforms_override=["win-64"],
    ) == ["win-64"]


def test_extract_dependencies_handles_universal_pip_and_mixed_buckets() -> None:
    origin = DependencyOrigin(Path("requirements.yaml"), 0)
    entries = [
        DependencyEntry(
            identifier="numpy",
            selector=None,
            conda=Spec(name="numpy", which="conda"),
            pip=None,
            origin=origin,
        ),
        DependencyEntry(
            identifier="click",
            selector="linux64",
            conda=None,
            pip=Spec(name="click", which="pip", selector="linux64"),
            origin=origin,
        ),
    ]

    deps = _extract_dependencies(
        entries,
        platforms=["linux-64", "osx-64"],
        allow_hoist_without_universal_origin=True,
    )
    assert deps[None][0]["numpy"] == "*"
    assert deps["linux-64"][1]["click"] == "*"
    assert "osx-64" not in deps or "click" not in deps["osx-64"][1]


def test_filter_targets_by_platforms_removes_empty_sections() -> None:
    pixi_data: dict[str, Any] = {
        "target": {
            "osx-64": {"dependencies": {"numpy": "*"}},
        },
        "feature": {
            "dev": {
                "target": {
                    "linux-64": {"dependencies": {"pytest": "*"}},
                },
            },
        },
    }

    _filter_targets_by_platforms(pixi_data, {"osx-arm64"})

    assert "target" not in pixi_data
    assert "target" not in pixi_data["feature"]["dev"]


def test_pixi_single_file_optional_local_dep_transitive_dedup(
    tmp_path: Path,
) -> None:
    """Cover single-file optional local dep dedup and pip-installable path."""
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    _write_file(
        shared_dir / "requirements.yaml",
        """\
        dependencies:
          - scipy
    """,
    )
    (shared_dir / "setup.py").write_text(
        "from setuptools import setup; setup(name='shared')",
    )

    opt_a_dir = tmp_path / "opt_a"
    opt_a_dir.mkdir()
    _write_file(
        opt_a_dir / "requirements.yaml",
        """\
        dependencies:
          - pandas
        local_dependencies:
          - ../shared
    """,
    )
    (opt_a_dir / "setup.py").write_text(
        "from setuptools import setup; setup(name='opt-a')",
    )

    opt_b_dir = tmp_path / "opt_b"
    opt_b_dir.mkdir()
    _write_file(
        opt_b_dir / "requirements.yaml",
        """\
        dependencies:
          - polars
        local_dependencies:
          - ../shared
    """,
    )
    (opt_b_dir / "setup.py").write_text(
        "from setuptools import setup; setup(name='opt-b')",
    )

    (tmp_path / "setup.py").write_text(
        "from setuptools import setup; setup(name='root')",
    )
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          extras:
            - ./opt_a
            - ./opt_b
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", req)

    assert "extras" in data["feature"]
    extras_deps = data["feature"]["extras"].get("dependencies", {})
    assert "pandas" in extras_deps or "polars" in extras_deps


def test_pixi_single_file_optional_group_demoted_universal(
    tmp_path: Path,
) -> None:
    """Cover optional group's own deps trigger demotion."""
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          special:
            - conda: click
            - pip: click >=2.0  # [linux64]
        platforms:
          - linux-64
          - osx-arm64
        """,
    )
    data = _generate_and_load(tmp_path / "pixi.toml", req)

    special = data["feature"]["special"]
    assert special["target"]["linux-64"]["pypi-dependencies"]["click"] == ">=2.0"
    assert special["target"]["osx-arm64"]["dependencies"]["click"] == "*"
    assert "click" not in special.get("dependencies", {})
    assert "click" not in special.get("pypi-dependencies", {})


# --- Parametrized monorepo demotion tests ---


@pytest.mark.parametrize(
    (
        "proj_deps",
        "proj_feature_key",
        "universal_pkg",
        "linux_pip_val",
        "osx_conda_val",
    ),
    [
        pytest.param(
            """\
            channels:
              - conda-forge
            dependencies:
              - conda: requests
              - pip: requests >=2.0  # [linux64]
            platforms:
              - linux-64
              - osx-arm64
            """,
            "proj",
            "requests",
            ">=2.0",
            "*",
            id="feature-demoted-universal",
        ),
        pytest.param(
            """\
            channels:
              - conda-forge
            dependencies:
              - numpy
            optional_dependencies:
              special:
                - conda: click
                - pip: click >=2.0  # [linux64]
            platforms:
              - linux-64
              - osx-arm64
            """,
            "proj-special",
            "click",
            ">=2.0",
            "*",
            id="optional-group-demoted",
        ),
    ],
)
def test_pixi_monorepo_demotion(
    tmp_path: Path,
    proj_deps: str,
    proj_feature_key: str,
    universal_pkg: str,
    linux_pip_val: str,
    osx_conda_val: str,
) -> None:
    """Monorepo feature/optional-group demotion + restore."""
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_file(proj / "requirements.yaml", proj_deps)

    proj2 = tmp_path / "proj2"
    proj2.mkdir()
    _write_file(
        proj2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        proj / "requirements.yaml",
        proj2 / "requirements.yaml",
    )

    feature = data["feature"][proj_feature_key]
    assert (
        feature["target"]["linux-64"]["pypi-dependencies"][universal_pkg]
        == linux_pip_val
    )
    assert (
        feature["target"]["osx-arm64"]["dependencies"][universal_pkg] == osx_conda_val
    )
    assert universal_pkg not in feature.get("dependencies", {})
    assert universal_pkg not in feature.get("pypi-dependencies", {})
    assert (
        data["feature"]["proj2"]["target"]["linux-64"]["dependencies"]["pandas"] == "*"
    )


def test_pixi_monorepo_feature_subset_does_not_leak_universal_deps(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    _write_file(
        proj / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        platforms:
          - osx-arm64
        """,
    )

    proj2 = tmp_path / "proj2"
    proj2.mkdir()
    _write_file(
        proj2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - click
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        proj / "requirements.yaml",
        proj2 / "requirements.yaml",
    )

    feature = data["feature"]["proj"]
    assert "pandas" not in feature.get("dependencies", {})
    assert feature["target"]["osx-arm64"]["dependencies"]["pandas"] == "*"
    assert "linux-64" not in feature.get("target", {})


def test_pixi_single_file_env_name_collision(tmp_path: Path) -> None:
    """Optional groups whose names collide after underscore-to-hyphen normalization."""
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          foo_bar:
            - pandas
          foo-bar:
            - polars
        platforms:
          - linux-64
        """,
    )
    data = _generate_and_load(tmp_path / "pixi.toml", req)

    envs = data["environments"]
    env_feature_lists = [v for k, v in envs.items() if k not in ("default", "all")]
    flat_features = [feat for lst in env_feature_lists for feat in lst]
    assert "foo_bar" in flat_features
    assert "foo-bar" in flat_features
    assert len(env_feature_lists) == 2


def test_pixi_discover_graph_rejects_non_list_optional_group(
    tmp_path: Path,
) -> None:
    """Malformed optional groups fail before graph discovery."""
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        dependencies:
          - numpy
        optional_dependencies:
          bad_group: "not a list"
        platforms:
          - linux-64
        """,
    )
    with pytest.raises(
        ValueError,
        match="bad_group.*requirements.yaml.*must be a list",
    ):
        _discover_local_dependency_graph([req])


def test_pixi_discover_graph_skips_non_local_optional_dep(
    tmp_path: Path,
) -> None:
    """Cover optional dep with use != local via override side-effect."""
    proj = tmp_path / "proj"
    proj.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (other / "setup.py").write_text(
        "from setuptools import setup; setup(name='other')",
    )
    _write_file(
        other / "requirements.yaml",
        """\
        dependencies:
          - scipy
        """,
    )
    _write_file(
        proj / "requirements.yaml",
        """\
        dependencies:
          - numpy
        local_dependencies:
          - local: ../other
            use: pypi
            pypi: other-pkg
        optional_dependencies:
          extras:
            - ../other
        platforms:
          - linux-64
        """,
    )
    result = _discover_local_dependency_graph(
        [proj / "requirements.yaml"],
    )
    assert len(result.roots) == 1
    assert not result.optional_group_graph.get(result.roots[0], {}).get("extras", [])


def test_pixi_discover_graph_skips_non_installable_optional_unmanaged(
    tmp_path: Path,
) -> None:
    """Cover optional unmanaged dep that is not pip-installable."""
    proj = tmp_path / "proj"
    proj.mkdir()
    not_installable = tmp_path / "nosetup"
    not_installable.mkdir()
    _write_file(
        proj / "requirements.yaml",
        """\
        dependencies:
          - numpy
        optional_dependencies:
          extras:
            - ../nosetup
        platforms:
          - linux-64
        """,
    )
    result = _discover_local_dependency_graph(
        [proj / "requirements.yaml"],
    )
    assert len(result.roots) == 1
    assert not result.optional_group_graph.get(result.roots[0], {}).get("extras", [])
    assert not result.optional_group_unmanaged_graph.get(result.roots[0], {}).get(
        "extras",
        [],
    )


def test_restore_demoted_skips_when_still_in_universal(tmp_path: Path) -> None:
    """Cover restore skips when pkg is in universal deps or target."""
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - conda: numpy >=1.0
          - pip: numpy >=2.0  # [linux64]
          - conda: scipy
        platforms:
          - linux-64
          - osx-arm64
        """,
    )
    data = _generate_and_load(tmp_path / "pixi.toml", req)
    assert "scipy" in data["dependencies"]


def test_pixi_monorepo_optional_local_feature_not_in_pixi_data(
    tmp_path: Path,
) -> None:
    """Cover optional local dep feature not in pixi_data."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    _write_file(
        empty_dir / "requirements.yaml",
        """\
        dependencies: []
    """,
    )

    proj = tmp_path / "proj"
    proj.mkdir()
    _write_file(
        proj / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          extras:
            - ../empty
        platforms:
          - linux-64
        """,
    )

    proj2 = tmp_path / "proj2"
    proj2.mkdir()
    _write_file(
        proj2 / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        proj / "requirements.yaml",
        proj2 / "requirements.yaml",
    )
    for env_features in data.get("environments", {}).values():
        assert "empty" not in env_features


def test_pixi_single_file_installable_optional_local_dep_not_in_root(
    tmp_path: Path,
) -> None:
    """Pip-installable optional local deps must NOT leak into root pypi-dependencies."""
    localdep_dir = tmp_path / "localdep"
    localdep_dir.mkdir()
    _write_file(
        localdep_dir / "requirements.yaml",
        """\
        dependencies:
          - pandas
        """,
    )
    (localdep_dir / "setup.py").write_text(
        "from setuptools import setup; setup(name='localdep')",
    )

    root_req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          dev:
            - ./localdep
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(tmp_path / "pixi.toml", root_req)

    # localdep must NOT appear in root pypi-dependencies
    root_pypi = data.get("pypi-dependencies", {})
    assert "localdep" not in root_pypi, (
        "pip-installable optional local dep leaked into root pypi-dependencies"
    )
    assert "pypi-options" not in data

    # localdep MUST appear in the dev feature
    dev_pypi = data["feature"]["dev"].get("pypi-dependencies", {})
    assert "localdep" in dev_pypi, "optional local dep missing from dev feature"
    assert dev_pypi["localdep"]["editable"] is True
    assert data["feature"]["dev"]["pypi-options"]["dependency-overrides"] == dev_pypi


@pytest.mark.parametrize("multi_file", [False, True])
def test_pixi_optional_extra_on_default_editable(
    tmp_path: Path,
    *,
    multi_file: bool,
) -> None:
    app = tmp_path / "app"
    _make_local_checkout(app, "my-lib")
    req = _write_file(
        app / "requirements.yaml",
        "platforms: [linux-64]\noptional_dependencies:\n  dev:\n    - pip: MY_LIB[fast]\n",
    )
    other = _write_file(tmp_path / "other.yaml", "dependencies: [numpy]\n")
    roots = (req, other) if multi_file else (req,)
    data = _generate_and_load(tmp_path / "pixi.toml", *roots)

    dev = "app-dev" if multi_file else "dev"
    base = data["feature"]["app"] if multi_file else data
    bare = {"path": "./app", "editable": True}
    assert base["pypi-options"]["dependency-overrides"] == {"my-lib": bare}
    override_feature, *remaining = data["environments"][dev]
    if multi_file:
        assert remaining == ["app", "app-dev"]
        assert data["environments"]["default"] == ["app", "other"]
    else:
        assert override_feature == dev
        assert not remaining
    options = data["feature"][override_feature]["pypi-options"]
    assert options["dependency-overrides"] == {
        "my-lib": {**bare, "extras": ["fast"]},
    }


def test_pixi_target_only_extra_omits_shared_override(tmp_path: Path) -> None:
    app = tmp_path / "app"
    _make_local_checkout(app, "my-lib")
    req = _write_file(
        app / "requirements.yaml",
        """\
        platforms: [linux-64, osx-64]
        optional_dependencies:
          dev:
            - pip: my-lib[fast]  # [linux]
        """,
    )
    data = _generate_and_load(tmp_path / "pixi.toml", req)
    dev = data["feature"]["dev"]
    linux_deps = dev["target"]["linux-64"]["pypi-dependencies"]
    assert linux_deps["my-lib"]["extras"] == ["fast"]
    assert data["pypi-dependencies"]["my_lib"] == {"path": "./app", "editable": True}
    assert "pypi-options" not in data
    assert "pypi-options" not in dev
    assert data["environments"]["dev"] == ["dev"]


@pytest.mark.parametrize("skip_optional", [False, True])
def test_pixi_target_registry_pins_shadow_editable(
    tmp_path: Path,
    *,
    skip_optional: bool,
) -> None:
    app = tmp_path / "app"
    _make_local_checkout(app, "my-lib")
    req = _write_file(
        app / "requirements.yaml",
        """\
        platforms: [linux-64, osx-64]
        dependencies:
          - pip: my-lib[fast] ==1  # [linux]
          - pip: my-lib[fast] ==2  # [osx]
        """,
    )
    if skip_optional:
        req.write_text(req.read_text() + "optional_dependencies: {dev: [pytest]}\n")
    data = _generate_and_load(
        tmp_path / "pixi.toml",
        req,
        skip_dependencies=["pytest"] if skip_optional else None,
    )
    assert data.get("environments") == ({} if skip_optional else None)
    for platform, pin in (("linux-64", "==1"), ("osx-64", "==2")):
        spec = data["target"][platform]["pypi-dependencies"]["my-lib"]
        assert spec == {"version": pin, "extras": ["fast"]}
    assert data["pypi-dependencies"]["my_lib"] == {"path": "./app", "editable": True}
    assert "pypi-options" not in data


@pytest.mark.parametrize("other_feature", [False, True])
def test_pixi_target_shadow_is_feature_local(*, other_feature: bool) -> None:
    editable = {"path": "./app", "editable": True}
    section: dict[str, Any] = {
        "pypi-dependencies": {"my_lib": editable},
        "target": {"linux-64": {"pypi-dependencies": {"MY..LIB": "*"}}},
    }
    sections = [section]
    if other_feature:
        sections.append({"pypi-dependencies": {"my-lib": editable}})

    overrides = _environment_editable_overrides(
        "default",
        sections,
        ["linux-64", "osx-64"],
    )
    assert overrides == ({"my-lib": editable} if other_feature else {})


def test_pixi_all_combines_explicit_extras_without_leaking(tmp_path: Path) -> None:
    _make_local_checkout(tmp_path / "lib", "my-lib")
    req = _write_file(
        tmp_path / "requirements.yaml",
        """\
        local_dependencies: [./lib]
        dependencies:
          - pip: my-lib[base]
        optional_dependencies:
          dev:
            - pip: my-lib[fast]
          docs:
            - pip: my-lib[html]
        """,
    )
    data = _generate_and_load(tmp_path / "pixi.toml", req)
    for env_name, expected in (
        ("dev", ["base", "fast"]),
        ("docs", ["base", "html"]),
        ("all", ["base", "fast", "html"]),
    ):
        first = data["environments"][env_name][0]
        overrides = data["feature"][first]["pypi-options"]["dependency-overrides"]
        assert overrides["my-lib"]["extras"] == expected
    assert data["pypi-options"]["dependency-overrides"]["my-lib"]["extras"] == ["base"]


def test_pixi_shared_feature_does_not_extend_editable_scope(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    _make_local_checkout(lib, "my-lib")
    lib_req = _write_file(lib / "requirements.yaml", "dependencies: []\n")
    app = _write_file(
        tmp_path / "app.yaml",
        "dependencies: [{pip: 'my-lib[fast]'}]\noptional_dependencies: {dev: [numpy]}\n",
    )
    data = _generate_and_load(tmp_path / "pixi.toml", app, lib_req)
    features = data["feature"]
    assert all(
        "pypi-options" not in features[name] for name in data["environments"]["app-dev"]
    )
    assert data["environments"]["default"] == ["app", "lib"]
    assert features["lib"]["pypi-options"]["dependency-overrides"]["my-lib"] == {
        "path": "./lib",
        "editable": True,
        "extras": ["fast"],
    }


def test_pixi_optional_editable_conflicts_only_when_co_enabled(tmp_path: Path) -> None:
    for checkout in ("first", "second"):
        _make_local_checkout(tmp_path / checkout, "pkg")
    req = _write_file(
        tmp_path / "app.yaml",
        "optional_dependencies:\n  a: [./first]\n  b: [./second]\n",
    )
    output = tmp_path / "pixi.toml"
    with pytest.raises(
        ValueError,
        match=r"pkg.*environment 'all'.*\./first.*\./second",
    ):
        _generate_and_load(output, req)

    other = _write_file(tmp_path / "other.yaml", "dependencies: [numpy]\n")
    data = _generate_and_load(output, req, other)
    for group, checkout in (("a", "first"), ("b", "second")):
        feature = f"app-{group}"
        assert data["environments"][feature] == [feature]
        assert data["feature"][feature]["pypi-options"]["dependency-overrides"] == {
            "pkg": {"path": f"./{checkout}", "editable": True},
        }


def test_pixi_monorepo_optional_aggregator_transitive_deps_in_env(
    tmp_path: Path,
) -> None:
    """Empty aggregator in optional group must still pull transitive features into env."""
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    _write_file(
        lib_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - scipy
        """,
    )

    agg_dir = tmp_path / "agg"
    agg_dir.mkdir()
    _write_file(
        agg_dir / "requirements.yaml",
        """\
        dependencies: []
        local_dependencies:
          - ../lib
        """,
    )

    app_dir = tmp_path / "app"
    app_dir.mkdir()
    _write_file(
        app_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - numpy
        optional_dependencies:
          extras:
            - ../agg
        platforms:
          - linux-64
        """,
    )

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    _write_file(
        other_dir / "requirements.yaml",
        """\
        channels:
          - conda-forge
        dependencies:
          - pandas
        platforms:
          - linux-64
        """,
    )

    data = _generate_and_load(
        tmp_path / "pixi.toml",
        app_dir / "requirements.yaml",
        other_dir / "requirements.yaml",
    )

    app_extras_env = data["environments"].get("app-extras", [])
    assert "lib" in app_extras_env, (
        f"transitive dep 'lib' missing from app-extras env: {app_extras_env}"
    )


@pytest.mark.parametrize("platforms", ["", 'platforms = ["linux-64"]'])
def test_pixi_rejects_pep508_marked_project_dependencies(
    tmp_path: Path,
    platforms: str,
) -> None:
    project = _write_file(
        tmp_path / "pyproject.toml",
        f"""\
        [project]
        dependencies = [
            "importlib-metadata<5; python_version < '3.10'",
            "importlib-metadata>=8; python_version >= '3.10'",
        ]
        [tool.unidep]
        project_dependency_handling = "pip-only"
        {platforms}
        """,
    )
    output = tmp_path / "pixi.toml"
    with pytest.raises(
        ValueError,
        match=r"Pixi \[pypi-dependencies\].*PEP 508.*importlib-metadata.*unidep pip",
    ):
        generate_pixi_toml(project, output_file=output)
    assert not output.exists()


@pytest.mark.parametrize("multi_file", [False, True])
def test_pixi_unmanaged_transitive_local_dependencies_stay_in_their_scope(
    tmp_path: Path,
    *,
    multi_file: bool,
) -> None:
    app, other = _setup_app_lib_other(tmp_path, "- ../lib\n")
    (tmp_path / "base").mkdir()
    app.write_text(app.read_text() + "local_dependencies: [../base]\n")
    _write_file(
        tmp_path / "base" / "requirements.yaml",
        "local_dependencies: [../base-pkg]\n",
    )
    child = tmp_path / "lib" / "requirements.yaml"
    child.write_text(child.read_text() + "local_dependencies: [../dev-pkg]\n")
    for package in ("base-pkg", "dev-pkg"):
        (tmp_path / package).mkdir()
        _write_file(
            tmp_path / package / "setup.py",
            f"from setuptools import setup\nsetup(name='{package}')\n",
        )
    paths = (app, other) if multi_file else (app,)
    data = _generate_and_load(tmp_path / "pixi.toml", *paths)
    if multi_file:
        by_feature = data["feature"]
        base_packages = {
            name
            for feature in data["environments"]["default"]
            for name in by_feature[feature].get("pypi-dependencies", {})
        }
        dev_packages = {
            name
            for feature in data["environments"]["app-dev"]
            for name in by_feature[feature].get("pypi-dependencies", {})
        }
    else:
        base_packages = set(data["pypi-dependencies"])
        dev_packages = base_packages | set(data["feature"]["dev"]["pypi-dependencies"])
    assert base_packages == {"base_pkg"}
    assert dev_packages == {"base_pkg", "dev_pkg"}


def test_pixi_optional_local_override_does_not_leak_to_other_roots(
    tmp_path: Path,
) -> None:
    app, other = _setup_app_lib_other(tmp_path, "- ../lib\n")
    child = tmp_path / "lib" / "requirements.yaml"
    child.write_text(
        child.read_text() + "local_dependencies: [{local: ../vendor, use: skip}]\n",
    )
    other.write_text(other.read_text() + "local_dependencies: [../vendor]\n")
    (tmp_path / "vendor").mkdir()
    _write_file(
        tmp_path / "vendor" / "requirements.yaml",
        "dependencies: [vendor-runtime]\n",
    )

    data = _generate_and_load(tmp_path / "pixi.toml", app, other)
    assert set(data["environments"]["default"]) == {"app", "other", "vendor"}
    assert set(data["environments"]["app-dev"]) == {"app", "lib"}


@pytest.mark.parametrize("reverse", [False, True])
def test_pixi_base_override_applies_to_other_roots_regardless_of_order(
    tmp_path: Path,
    *,
    reverse: bool,
) -> None:
    app, other = _setup_app_lib_other(tmp_path, "- pytest\n")
    app.write_text(app.read_text() + "local_dependencies: [../lib]\n")
    child = tmp_path / "lib" / "requirements.yaml"
    child.write_text(child.read_text() + "local_dependencies: [../vendor]\n")
    (tmp_path / "vendor").mkdir()
    _write_file(
        tmp_path / "vendor" / "requirements.yaml",
        "dependencies: [vendor-runtime]\n",
    )
    other.write_text(
        other.read_text() + "local_dependencies: [{local: ../vendor, use: skip}]\n",
    )
    roots = (other, app) if reverse else (app, other)

    data = _generate_and_load(tmp_path / "pixi.toml", *roots)
    assert set(data["environments"]["default"]) == {"app", "lib", "other"}
