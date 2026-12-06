"""Tests for setuptools integration."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from packaging.requirements import Requirement
from setuptools import Distribution

from unidep._cli import _pip_subcommand
from unidep._setuptools_integration import (
    _deps,
    _setuptools_finalizer,
    filter_python_dependencies,
    get_python_dependencies,
)
from unidep.utils import (
    package_name_from_path,
    package_name_from_pyproject_toml,
    package_name_from_setup_cfg,
    package_name_from_setup_py,
)

if TYPE_CHECKING:
    from unidep.platform_definitions import Platform

REPO_ROOT = Path(__file__).parent.parent


def test_package_name_from_path() -> None:
    example = REPO_ROOT / "example"
    # Could not find the package name, so it uses the folder name
    assert package_name_from_path(example) == "example"
    # The following should read from the setup.py or pyproject.toml file
    assert package_name_from_path(example / "hatch_project") == "hatch_project"
    assert (
        package_name_from_pyproject_toml(example / "hatch_project" / "pyproject.toml")
        == "hatch_project"
    )
    assert package_name_from_path(example / "hatch2_project") == "hatch2_project"
    assert (
        package_name_from_pyproject_toml(example / "hatch2_project" / "pyproject.toml")
        == "hatch2_project"
    )
    assert (
        package_name_from_path(example / "pyproject_toml_project")
        == "pyproject_toml_project"
    )
    assert (
        package_name_from_pyproject_toml(
            example / "pyproject_toml_project" / "pyproject.toml",
        )
        == "pyproject_toml_project"
    )
    assert package_name_from_path(example / "setup_py_project") == "setup_py_project"
    assert (
        package_name_from_setup_py(example / "setup_py_project" / "setup.py")
        == "setup_py_project"
    )
    assert (
        package_name_from_path(example / "setuptools_project") == "setuptools_project"
    )
    assert (
        package_name_from_pyproject_toml(
            example / "setuptools_project" / "pyproject.toml",
        )
        == "setuptools_project"
    )


def test_package_name_from_cfg(tmp_path: Path) -> None:
    setup_cfg = tmp_path / "setup.cfg"
    setup_cfg.write_text(
        textwrap.dedent(
            """\
            [metadata]
            name = setup_cfg_project
            """,
        ),
    )
    assert package_name_from_path(tmp_path) == "setup_cfg_project"
    assert package_name_from_setup_cfg(setup_cfg) == "setup_cfg_project"
    missing = tmp_path / "missing" / "setup.cfg"
    assert not missing.exists()
    with pytest.raises(KeyError):
        package_name_from_setup_cfg(missing)

    setup_cfg2 = tmp_path / "setup.cfg"
    setup_cfg2.write_text(
        textwrap.dedent(
            """\
            [metadata]
            yolo = missing
            """,
        ),
    )
    with pytest.raises(KeyError):
        package_name_from_setup_cfg(setup_cfg2)


def test_package_name_from_setup_py_requires_literal_name(tmp_path: Path) -> None:
    setup_py = tmp_path / "setup.py"
    setup_py.write_text(
        textwrap.dedent(
            """\
            from setuptools import setup
            NAME = "dynamic_name"
            setup(name=NAME)
            """,
        ),
    )

    with pytest.raises(
        KeyError,
        match=r"Could not find the package name in the setup\.py",
    ):
        package_name_from_setup_py(setup_py)


def test_package_name_from_path_falls_back_on_invalid_pyproject(tmp_path: Path) -> None:
    pyproject_toml = tmp_path / "pyproject.toml"
    pyproject_toml.write_text("this is not valid toml = [")

    assert package_name_from_path(tmp_path) == tmp_path.name


def test_package_name_from_path_falls_back_on_invalid_setup_py(tmp_path: Path) -> None:
    setup_py = tmp_path / "setup.py"
    setup_py.write_text("from setuptools import setup\nsetup(name='missing'")

    assert package_name_from_path(tmp_path) == tmp_path.name


def test_package_name_from_path_does_not_suppress_unexpected_errors(
    tmp_path: Path,
) -> None:
    setup_py = tmp_path / "setup.py"
    setup_py.write_text("from setuptools import setup\nsetup(name='pkg')")

    with (
        patch(
            "unidep.utils.package_name_from_setup_py",
            side_effect=RuntimeError("boom"),
        ),
        pytest.raises(RuntimeError, match="boom"),
    ):
        package_name_from_path(tmp_path)


def test_filter_python_dependencies_rejects_resolved_dict_input() -> None:
    with pytest.raises(
        TypeError,
        match="now requires dependency entries",
    ):
        filter_python_dependencies({})  # type: ignore[arg-type]


@pytest.mark.parametrize("skip", ["0", "1"])
def test_deps_exports_portable_markers_and_keeps_local_paths_in_extras(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    skip: str,
) -> None:
    root = tmp_path / "requirements.yaml"
    child = tmp_path / "child"
    child.mkdir()
    (child / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='child')\n",
    )
    root.write_text(
        textwrap.dedent("""\
        platforms: [linux-64, osx-arm64]
        dependencies:
          - base
          - pip: pyobjc # [osx]
        optional_dependencies:
          local: [./child]
          fallback: [{local: ./child, pypi: child>=2}]
          remote: [{local: ./child, pypi: child>=2, use: pypi}]
        """),
    )
    monkeypatch.setenv("UNIDEP_SKIP_LOCAL_DEPS", skip)
    monkeypatch.setenv("UNIDEP_VERBOSE", " On " if skip == "1" else "false")

    deps = _deps(root)
    assert deps.dependencies == [
        "base",
        "pyobjc; sys_platform == 'darwin' and platform_machine == 'arm64'",
    ]
    if skip == "0":
        assert deps.extras == {
            "local": [f"child @ {child.as_uri()}"],
            "fallback": [f"child @ {child.as_uri()}"],
            "remote": ["child >=2"],
        }
        assert not capsys.readouterr().out
    else:
        assert deps.extras == {
            "local": [],
            "fallback": ["child>=2"],
            "remote": ["child >=2"],
        }
        assert "Parsing" in capsys.readouterr().out


def test_setuptools_finalizer_populates_distribution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    dist = Distribution()
    _setuptools_finalizer(dist)
    assert not dist.install_requires  # type: ignore[attr-defined]
    (tmp_path / "requirements.yaml").write_text(
        "dependencies: [numpy]\noptional_dependencies: {dev: [pytest]}\n",
    )
    _setuptools_finalizer(dist)
    assert dist.install_requires == ["numpy"]  # type: ignore[attr-defined]
    assert dist.extras_require == {"dev": ["pytest"]}  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="also using setuptools' `install_requires`"):
        _setuptools_finalizer(dist)


def test_hatch_metadata_hook_uses_project_root(tmp_path: Path) -> None:
    pytest.importorskip("hatchling")
    from unidep._hatch_integration import (
        UnidepRequirementsMetadataHook,
        hatch_register_metadata_hook,
    )

    assert hatch_register_metadata_hook() is UnidepRequirementsMetadataHook
    hook = UnidepRequirementsMetadataHook(str(tmp_path), {})
    missing = {"dynamic": ["dependencies"]}
    hook.update(missing)
    assert "dependencies" not in missing

    (tmp_path / "requirements.yaml").write_text(
        "dependencies: [numpy]\noptional_dependencies: {dev: [pytest]}\n",
    )
    metadata: dict[str, list[str] | dict[str, list[str]]] = {
        "dynamic": ["dependencies", "optional-dependencies"],
    }
    hook.update(metadata)
    assert metadata["dependencies"] == ["numpy"]
    assert metadata["optional-dependencies"] == {"dev": ["pytest"]}

    with pytest.raises(RuntimeError, match=r"you cannot use both"):
        hook.update(metadata)

    optional_static = {
        "dynamic": ["dependencies"],
        "optional-dependencies": {"dev": ["black"]},
    }
    hook.update(optional_static)
    assert optional_static["dependencies"] == ["numpy"]
    assert optional_static["optional-dependencies"] == {"dev": ["black"]}

    static = {"dependencies": ["black"]}
    hook.update(static)
    assert static["dependencies"] == ["black"]


def test_pip_export_keeps_a_group_when_its_only_dependency_is_skipped(
    tmp_path: Path,
) -> None:
    requirements = tmp_path / "requirements.yaml"
    requirements.write_text(
        "dependencies: [numpy]\noptional_dependencies: {test: [pytest]}\n",
    )
    assert get_python_dependencies(
        requirements,
        skip_dependencies=["pytest"],
    ).extras == {"test": []}
    assert (
        _pip_subcommand(
            file=[Path(f"{requirements}[test]")],
            platforms=["linux-64"],
            verbose=False,
            ignore_pins=None,
            skip_dependencies=["pytest"],
            overwrite_pins=None,
            separator="\n",
        )
        == "numpy"
    )


def test_optional_requirements_file_contributes_to_its_own_extra(
    tmp_path: Path,
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "requirements.yaml").write_text(
        "dependencies: [pytest]\noptional_dependencies: {style: [ruff]}\n",
    )
    root = tmp_path / "requirements.yaml"
    root.write_text(
        "dependencies: [numpy]\n"
        "optional_dependencies: {dev: ['./shared/requirements.yaml[style]']}\n",
    )
    deps = get_python_dependencies(root, include_local_dependencies=True)
    assert deps.dependencies == ["numpy"]
    assert deps.extras == {"dev": ["pytest", "ruff"]}


def test_optional_installable_project_exports_reference_and_managed_requirements(
    tmp_path: Path,
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    (child / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='child')\n",
    )
    (child / "requirements.yaml").write_text("dependencies: [helper-runtime]\n")
    root = tmp_path / "requirements.yaml"
    root.write_text(
        "dependencies: [base]\n"
        "optional_dependencies: {dev: [{local: ./child, pypi: child>=2}]}\n",
    )

    deps = get_python_dependencies(root, include_local_dependencies=True)
    assert deps.dependencies == ["base"]
    assert deps.extras == {"dev": ["helper-runtime", f"child @ {child.as_uri()}"]}


def test_direct_url_fallback_is_exported_alongside_numeric_pin(tmp_path: Path) -> None:
    fallback = "foo @ https://packages.example.org/foo-2.0-py3-none-any.whl"
    root = tmp_path / "requirements.yaml"
    root.write_text(
        "dependencies: [{pip: foo>=2}]\n"
        f"local_dependencies: [{{local: ./missing, pypi: '{fallback}'}}]\n",
    )

    deps = get_python_dependencies(root, include_local_dependencies=True)
    assert deps.dependencies == ["foo >=2", fallback]


@pytest.mark.parametrize(
    ("override", "expected"),
    [("use: skip", []), ("use: pypi, pypi: helper>=2", ["helper >=2"])],
)
def test_optional_local_path_respects_root_override(
    tmp_path: Path,
    override: str,
    expected: list[str],
) -> None:
    helper = tmp_path / "helper"
    helper.mkdir()
    (helper / "setup.py").write_text(
        "from setuptools import setup\nsetup(name='helper')\n",
    )
    (helper / "requirements.yaml").write_text("dependencies: [helper-dep]\n")
    root = tmp_path / "requirements.yaml"
    root.write_text(
        f"local_dependencies: [{{local: ./helper, {override}}}]\n"
        "optional_dependencies: {dev: [./helper]}\n",
    )
    deps = get_python_dependencies(root, include_local_dependencies=True)
    assert deps.dependencies == expected
    assert deps.extras == {"dev": expected}


@pytest.mark.parametrize(
    ("override", "expected"),
    [("use: skip", []), ("use: pypi, pypi: helper>=2", ["helper >=2"])],
)
def test_optional_requirements_include_inherits_root_override(
    tmp_path: Path,
    override: str,
    expected: list[str],
) -> None:
    for name in ("helper", "shared"):
        (tmp_path / name).mkdir()
    (tmp_path / "helper" / "requirements.yaml").write_text(
        "dependencies: [helper-dep]\n",
    )
    (tmp_path / "shared" / "requirements.yaml").write_text(
        "dependencies: [pytest]\nlocal_dependencies: [../helper]\n",
    )
    root = tmp_path / "requirements.yaml"
    root.write_text(
        f"local_dependencies: [{{local: ./helper, {override}}}]\n"
        "optional_dependencies: {dev: [./shared/requirements.yaml]}\n",
    )
    deps = get_python_dependencies(root, include_local_dependencies=True)
    assert deps.dependencies == expected
    assert deps.extras == {"dev": [*expected, "pytest"]}


@pytest.mark.parametrize(
    ("platforms", "expected"),
    [
        (None, {"pytest", "pywin32"}),
        ([], {"pytest", "pywin32"}),
        (["linux-64"], {"pytest"}),
        (["win-64"], {"pywin32"}),
    ],
)
def test_optional_include_platforms_are_inferred_unless_explicitly_filtered(
    tmp_path: Path,
    platforms: list[Platform] | None,
    expected: set[str],
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "requirements.yaml").write_text(
        "platforms: [win-64]\ndependencies: [pywin32:win]\n",
    )
    root = tmp_path / "requirements.yaml"
    root.write_text(
        "platforms: [linux-64]\n"
        "optional_dependencies: {dev: [pytest:linux, ./shared/requirements.yaml]}\n",
    )
    deps = get_python_dependencies(
        root,
        include_local_dependencies=True,
        platforms=platforms,
    )
    requirements = {req.name: req for req in map(Requirement, deps.extras["dev"])}
    assert set(requirements) == expected
    if not platforms:
        marker = requirements["pytest"].marker
        assert marker is not None
        assert not marker.evaluate(
            {"sys_platform": "linux", "platform_machine": "aarch64"},
        )


def test_pip_export_preserves_marked_direct_url_without_space_after_at(
    tmp_path: Path,
) -> None:
    path = tmp_path / "requirements.yaml"
    path.write_text(
        """dependencies: [{pip: 'demo @https://example.org/demo.whl ; python_version < "3.11"'}]\n""",
    )
    (dependency,) = get_python_dependencies(path).dependencies
    requirement = Requirement(dependency)
    assert requirement.url == "https://example.org/demo.whl"
    assert str(requirement.marker) == 'python_version < "3.11"'


def test_pip_export_allocates_distinct_ids_for_includes_and_fallbacks(
    tmp_path: Path,
) -> None:
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "requirements.yaml").write_text("dependencies: [pytest]\n")
    root = tmp_path / "requirements.yaml"
    root.write_text(
        textwrap.dedent("""\
        optional_dependencies:
          dev:
            - coverage
            - ./shared/requirements.yaml
            - local: ./missing
              pypi: ruff>=1
        """),
    )
    with patch(
        "unidep._setuptools_integration.filter_python_dependencies",
        wraps=filter_python_dependencies,
    ) as export:
        result = get_python_dependencies(root, include_local_dependencies=True)
    assert result.extras["dev"] == ["coverage", "pytest", "ruff>=1"]
    entries = export.call_args.args[0]
    assert len({entry.identifier for entry in entries}) == len(entries) == 3
