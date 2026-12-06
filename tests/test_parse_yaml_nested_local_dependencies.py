"""Test parsing nested local dependencies from YAML files."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from unidep import _dependencies_parsing as parsing
from unidep import _pixi as pixi
from unidep import parse_local_dependencies, parse_requirements

from .helpers import maybe_as_toml

if TYPE_CHECKING:
    from typing import Literal


REPO_ROOT = Path(__file__).parent.parent


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_nested_local_dependencies_multiple_levels(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project2 = tmp_path / "project2"
    project3 = tmp_path / "project3"
    project4 = tmp_path / "project4"
    for project in [project1, project2, project3, project4]:
        project.mkdir(exist_ok=True, parents=True)
        (project / "setup.py").touch()  # Make projects pip installable

    r1 = project1 / "requirements.yaml"
    r2 = project2 / "requirements.yaml"
    r3 = project3 / "requirements.yaml"
    r4 = project4 / "requirements.yaml"

    r1.write_text(
        textwrap.dedent("""
        dependencies:
            - package1
        local_dependencies:
            - ../project2
    """),
    )

    r2.write_text(
        textwrap.dedent("""
        dependencies:
            - package2
        local_dependencies:
            - ../project3
    """),
    )

    r3.write_text(
        textwrap.dedent("""
        dependencies:
            - package3
        local_dependencies:
            - ../project4
    """),
    )

    r4.write_text(
        textwrap.dedent("""
        dependencies:
            - package4
    """),
    )

    r1 = maybe_as_toml(toml_or_yaml, r1)
    r2 = maybe_as_toml(toml_or_yaml, r2)
    r3 = maybe_as_toml(toml_or_yaml, r3)
    r4 = maybe_as_toml(toml_or_yaml, r4)

    local_dependencies = parse_local_dependencies(
        r1,
        verbose=True,
        check_pip_installable=True,
    )

    assert local_dependencies == {
        project1.resolve(): [
            project2.resolve(),
            project3.resolve(),
            project4.resolve(),
        ],
    }

    requirements = parse_requirements(r1, verbose=True)
    assert set(requirements.requirements.keys()) == {
        "package1",
        "package2",
        "package3",
        "package4",
    }


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_nested_local_dependencies_with_circular_reference(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project2 = tmp_path / "project2"
    project3 = tmp_path / "project3"
    for project in [project1, project2, project3]:
        project.mkdir(exist_ok=True, parents=True)
        (project / "setup.py").touch()  # Make projects pip installable

    r1 = project1 / "requirements.yaml"
    r2 = project2 / "requirements.yaml"
    r3 = project3 / "requirements.yaml"

    r1.write_text(
        textwrap.dedent("""
        dependencies:
            - package1
        local_dependencies:
            - ../project2
    """),
    )

    r2.write_text(
        textwrap.dedent("""
        dependencies:
            - package2
        local_dependencies:
            - ../project3
    """),
    )

    r3.write_text(
        textwrap.dedent("""
        dependencies:
            - package3
        local_dependencies:
            - ../project1
    """),
    )

    r1 = maybe_as_toml(toml_or_yaml, r1)
    r2 = maybe_as_toml(toml_or_yaml, r2)
    r3 = maybe_as_toml(toml_or_yaml, r3)

    local_dependencies = parse_local_dependencies(
        r1,
        verbose=True,
        check_pip_installable=True,
    )

    assert local_dependencies == {
        project1.resolve(): [project2.resolve(), project3.resolve()],
    }

    requirements = parse_requirements(r1, verbose=True)
    assert set(requirements.requirements.keys()) == {"package1", "package2", "package3"}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_nested_local_dependencies_with_non_unidep_managed_project(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project2 = tmp_path / "project2"
    project3 = tmp_path / "project3"
    for project in [project1, project2]:
        project.mkdir(exist_ok=True, parents=True)
        (project / "setup.py").touch()  # Make projects pip installable

    # Create project3 as a non-unidep managed project
    project3.mkdir(exist_ok=True, parents=True)
    (project3 / "setup.py").touch()  # Make it pip installable but not unidep managed

    r1 = project1 / "requirements.yaml"
    r2 = project2 / "requirements.yaml"

    r1.write_text(
        textwrap.dedent("""
        dependencies:
            - package1
        local_dependencies:
            - ../project2
    """),
    )

    r2.write_text(
        textwrap.dedent("""
        dependencies:
            - package2
        local_dependencies:
            - ../project3
    """),
    )

    r1 = maybe_as_toml(toml_or_yaml, r1)
    r2 = maybe_as_toml(toml_or_yaml, r2)

    # project3 is non-unidep managed but pip installable

    with pytest.warns(UserWarning, match="not managed by unidep"):
        local_dependencies = parse_local_dependencies(
            r1,
            verbose=True,
            check_pip_installable=True,
            warn_non_managed=True,
        )

    assert local_dependencies == {
        project1.resolve(): [project2.resolve(), project3.resolve()],
    }

    # We don't expect a warning here anymore, as it should have been raised in parse_local_dependencies
    requirements = parse_requirements(r1, verbose=True)

    assert set(requirements.requirements.keys()) == {"package1", "package2"}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_skip_propagates_to_nested_local_dependency(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    system = root / "system"
    shared = root / "shared"
    system.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)

    root_req = root / "requirements.yaml"
    system_req = system / "requirements.yaml"

    root_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - ./system
              - local: ./shared
                use: skip
            """,
        ),
    )

    system_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - ../shared
            """,
        ),
    )

    root_req = maybe_as_toml(toml_or_yaml, root_req)
    system_req = maybe_as_toml(toml_or_yaml, system_req)

    requirements = parse_requirements(root_req)
    assert "shared" not in requirements.requirements

    local_dependencies = parse_local_dependencies(root_req, check_pip_installable=False)
    assert local_dependencies == {root.resolve(): [system.resolve()]}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_pypi_override_propagates_to_nested_local_dependency(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    system = root / "system"
    shared = root / "shared"
    system.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)

    root_req = root / "requirements.yaml"
    system_req = system / "requirements.yaml"

    root_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - ./system
              - local: ./shared
                pypi: company-shared>=1.0
                use: pypi
            """,
        ),
    )

    system_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - ../shared
            """,
        ),
    )

    root_req = maybe_as_toml(toml_or_yaml, root_req)
    system_req = maybe_as_toml(toml_or_yaml, system_req)

    requirements = parse_requirements(root_req)
    assert "company-shared" in requirements.requirements

    local_dependencies = parse_local_dependencies(root_req, check_pip_installable=False)
    assert local_dependencies == {root.resolve(): [system.resolve()]}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_skip_propagates_when_nested_entry_is_dict(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    system = root / "system"
    shared = root / "shared"
    system.mkdir(parents=True, exist_ok=True)
    shared.mkdir(parents=True, exist_ok=True)

    root_req = root / "requirements.yaml"
    system_req = system / "requirements.yaml"

    root_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - ./system
              - local: ./shared
                use: skip
            """,
        ),
    )

    system_req.write_text(
        textwrap.dedent(
            """
            local_dependencies:
              - local: ../shared
            """,
        ),
    )

    root_req = maybe_as_toml(toml_or_yaml, root_req)
    system_req = maybe_as_toml(toml_or_yaml, system_req)

    requirements = parse_requirements(root_req)
    assert "shared" not in requirements.requirements

    local_dependencies = parse_local_dependencies(root_req, check_pip_installable=False)
    assert local_dependencies == {root.resolve(): [system.resolve()]}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_nested_local_dependencies_with_extras(
    toml_or_yaml: Literal["toml", "yaml"],
    tmp_path: Path,
) -> None:
    project1 = tmp_path / "project1"
    project2 = tmp_path / "project2"
    project3 = tmp_path / "project3"
    for project in [project1, project2, project3]:
        project.mkdir(exist_ok=True, parents=True)
        (project / "setup.py").touch()  # Make projects pip installable

    r1 = project1 / "requirements.yaml"
    r2 = project2 / "requirements.yaml"
    r3 = project3 / "requirements.yaml"

    r1.write_text(
        textwrap.dedent("""
        dependencies:
            - package1
        local_dependencies:
            - ../project2[test,docs]
        optional_dependencies:
            dev:
                - dev-package
    """),
    )

    r2.write_text(
        textwrap.dedent("""
        dependencies:
            - package2
        local_dependencies:
            - ../project3[full]
        optional_dependencies:
            test:
                - pytest
            docs:
                - sphinx
    """),
    )

    r3.write_text(
        textwrap.dedent("""
        dependencies:
            - package3
        optional_dependencies:
            full:
                - extra-package
    """),
    )

    r1 = maybe_as_toml(toml_or_yaml, r1)
    r2 = maybe_as_toml(toml_or_yaml, r2)
    r3 = maybe_as_toml(toml_or_yaml, r3)

    local_dependencies = parse_local_dependencies(
        Path(f"{r1}[dev]"),
        verbose=True,
        check_pip_installable=True,
    )

    assert local_dependencies == {
        project1.resolve(): [project2.resolve(), project3.resolve()],
    }

    requirements = parse_requirements(r1, verbose=True, extras=[["dev"]])
    assert set(requirements.requirements.keys()) == {
        "package1",
        "package2",
        "package3",
        "pytest",
        "sphinx",
        "extra-package",
    }

    # Test with different extras
    requirements_full = parse_requirements(r1, verbose=True, extras=[["dev", "full"]])
    assert set(requirements_full.requirements.keys()) == {
        "package1",
        "package2",
        "package3",
        "pytest",
        "sphinx",
        "extra-package",
    }
    assert requirements_full.optional_dependencies.keys() == {"dev"}
    assert requirements_full.optional_dependencies["dev"].keys() == {"dev-package"}


@pytest.mark.parametrize("toml_or_yaml", ["toml", "yaml"])
def test_repeated_child_keeps_each_selected_extra_and_selector(
    tmp_path: Path,
    toml_or_yaml: Literal["toml", "yaml"],
) -> None:
    for name in ("child", "helper"):
        (tmp_path / name).mkdir()
    root = tmp_path / "requirements.yaml"
    root.write_text(
        "local_dependencies: [./child, './child[dev]', './child[docs]', './child[*]']\n",
    )
    child = tmp_path / "child" / "requirements.yaml"
    child.write_text(
        textwrap.dedent("""\
        dependencies: [child-base]
        optional_dependencies:
          dev:
            - pyobjc # [osx]
            - ../helper
          docs:
            - pip: sphinx # [linux]
        """),
    )
    helper = tmp_path / "helper" / "requirements.yaml"
    helper.write_text("dependencies: [helper-base]\n")
    root = maybe_as_toml(toml_or_yaml, root)
    maybe_as_toml(toml_or_yaml, child)

    parsed = parse_requirements(root)
    assert set(parsed.requirements) == {"child-base", "helper-base", "pyobjc", "sphinx"}
    assert len(parsed.dependency_entries) == 4
    assert {spec.selector for spec in parsed.requirements["pyobjc"]} == {"osx"}
    assert parsed.requirements["sphinx"][0].selector == "linux"
    assert parse_local_dependencies(root, check_pip_installable=False) == {
        tmp_path: [tmp_path / "child", tmp_path / "helper"],
    }


def test_growing_base_overrides_do_not_rewalk_a_shared_dependency_chain(
    tmp_path: Path,
) -> None:
    # Each project adds a new fallback, then enters the same dependency chain.
    # Count loads instead of timing the traversal, which is machine-dependent.
    base = tmp_path / "base"
    base.mkdir()
    (base / "requirements.yaml").write_text("dependencies: [shared]\n")
    roots = []
    size = 12
    for i in range(size):
        project = tmp_path / f"project{i}"
        project.mkdir()
        file = project / "requirements.yaml"
        file.write_text(
            textwrap.dedent(f"""\
            local_dependencies:
              - {{local: ../external{i}, use: pypi, pypi: external{i}}}
              - ../{"base" if i == 0 else f"project{i - 1}"}
            """),
        )
        roots.append(f"./{project.name}")
    root = tmp_path / "requirements.yaml"
    root.write_text(f"local_dependencies: [{', '.join(roots)}]\n")

    with patch.object(parsing, "_load", wraps=parsing._load) as load:
        parsed = parse_requirements(root)
        assert len(parsed.dependency_entries) == size + 1
        assert load.call_count <= 2 * size + 1
    with patch.object(parsing, "_load", wraps=parsing._load) as load:
        assert (
            len(parse_local_dependencies(root, check_pip_installable=False)[tmp_path])
            == size + 1
        )
        assert load.call_count == size + 2


def test_optional_cycle_terminates(tmp_path: Path) -> None:
    child = tmp_path / "child"
    child.mkdir()
    root = tmp_path / "requirements.yaml"
    root.write_text("dependencies: [app]\noptional_dependencies: {dev: [./child]}\n")
    (child / "requirements.yaml").write_text(
        "dependencies: [helper]\nlocal_dependencies: ['..[dev]']\n",
    )
    selected = Path(f"{root}[dev]")
    assert set(parse_requirements(selected).requirements) == {"app", "helper"}
    assert parse_local_dependencies(selected, check_pip_installable=False) == {
        tmp_path: [child],
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_root_extra_and_nested_extra_both_emit_their_fallback(
    tmp_path: Path,
    *,
    reverse: bool,
) -> None:
    app = tmp_path / "requirements.yaml"
    app.write_text("local_dependencies: ['./child[dev]']\n")
    child = tmp_path / "child"
    child.mkdir()
    (child / "requirements.yaml").write_text(
        "local_dependencies: [{local: ../vendor, use: pypi, pypi: vendor-runtime}]\n"
        "optional_dependencies: {dev: [../vendor]}\n",
    )
    roots = (app, Path(f"{child}[dev]"))
    if reverse:
        roots = roots[::-1]
    parsed = parse_requirements(*roots)
    assert set(parsed.requirements) == {"vendor-runtime"}
    assert set(parsed.optional_dependencies["dev"]) == {"vendor-runtime"}


@pytest.mark.parametrize("operation", ["requirements", "local", "pixi"])
def test_extra_diamonds_do_not_rewalk_shared_projects(
    tmp_path: Path,
    operation: str,
) -> None:
    size = 16
    projects = []
    for i in range(size):
        project = tmp_path / f"p{i}"
        project.mkdir()
        req = project / "requirements.yaml"
        children = ", ".join(f"'../p{j}[dev]'" for j in range(max(0, i - 2), i))
        req.write_text(
            f"dependencies: [pkg{i}]\noptional_dependencies: {{dev: [{children}]}}\n",
        )
        projects.append(req)
    root = Path(f"{projects[-1]}[dev]")

    if operation == "pixi":
        with patch.object(pixi, "_load", wraps=pixi._load) as load:
            graph = pixi._discover_local_dependency_graph([root])
        assert {node.path for node in graph.discovered} == set(projects)
    else:
        with patch.object(parsing, "_load", wraps=parsing._load) as load:
            if operation == "requirements":
                result = parse_requirements(root)
                assert len(result.dependency_entries) == size
            else:
                result_paths = parse_local_dependencies(
                    root,
                    check_pip_installable=False,
                )
                assert set(result_paths[projects[-1].parent]) == {
                    req.parent for req in projects[:-1]
                }
    assert load.call_count <= 2 * size + 2
