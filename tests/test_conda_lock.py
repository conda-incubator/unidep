"""unidep conda-lock tests."""

from __future__ import annotations

import json
import shutil
import sys
import types
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from ruamel.yaml import YAML

from unidep._cli import main
from unidep._conda_lock import (
    LockSpec,
    _check_consistent_lock_files,
    _conda_lock_subpackage,
    _conda_lock_subpackages,
    _download_and_get_package_names,
    _handle_missing_keys,
    _parse_conda_lock_packages,
    conda_lock_command,
)
from unidep.utils import remove_top_comments

if TYPE_CHECKING:
    from collections.abc import Iterator

    from unidep.platform_definitions import CondaPip, Platform

SKIPPED_KEY = "unidep.skipped_dependencies"


@contextmanager
def _ignore_conda_lock_import_warnings() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=PendingDeprecationWarning,
            module=r"conda_lock\..*",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"path is deprecated\. Use files\(\) instead\.",
            category=DeprecationWarning,
        )
        yield


def _assert_custom_metadata(path: Path, expected: dict[str, str] | None) -> None:
    data = YAML(typ="safe").load(path)
    assert data["metadata"].get("custom_metadata") == expected
    if expected is None:
        assert "custom_metadata" not in data["metadata"]
    with _ignore_conda_lock_import_warnings():
        try:
            from conda_lock.lockfile import parse_conda_lock_file
        except ImportError:  # Optional dependency; assert exact shape either way.
            return
    assert parse_conda_lock_file(path).metadata.custom_metadata == expected


def test_conda_lock_command(tmp_path: Path) -> None:
    folder = tmp_path / "simple_monorepo"
    shutil.copytree(Path(__file__).parent / "simple_monorepo", folder)
    with patch("unidep._conda_lock._run_conda_lock", return_value=None):
        conda_lock_command(
            depth=1,
            directory=folder,
            files=None,
            platforms=["linux-64", "osx-arm64"],
            verbose=True,
            only_global=False,
            check_input_hash=True,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=[],
            extra_flags=["--", "--micromamba"],
        )
    with YAML(typ="safe") as yaml:
        with (folder / "project1" / "conda-lock.yml").open() as f:
            lock1 = yaml.load(f)
        with (folder / "project2" / "conda-lock.yml").open() as f:
            lock2 = yaml.load(f)

    assert [p["name"] for p in lock1["package"] if p["platform"] == "osx-arm64"] == [
        "bzip2",
        "python_abi",
        "tzdata",
    ]
    assert [p["name"] for p in lock2["package"] if p["platform"] == "osx-arm64"] == [
        "python_abi",
        "tzdata",
    ]


@pytest.mark.parametrize("skip_pybind11", [False, True])
def test_conda_lock_command_pip_package_with_conda_dependency(
    tmp_path: Path,
    *,
    skip_pybind11: bool,
) -> None:
    folder = tmp_path / "test-pip-package-with-conda-dependency"
    shutil.copytree(
        Path(__file__).parent / "test-pip-package-with-conda-dependency",
        folder,
    )
    if skip_pybind11:
        conda_source = folder / "project1" / "requirements.yaml"
        conda_source.write_text(
            conda_source.read_text().replace("- pybind11", "- conda: pybind11"),
        )
        pip_sibling = folder / "project3"
        pip_sibling.mkdir()
        (pip_sibling / "requirements.yaml").write_text(
            "dependencies:\n  - pip: PyBind11\n",
        )
    with patch("unidep._conda_lock._run_conda_lock", return_value=None):
        conda_lock_command(
            depth=1,
            directory=folder,
            files=None,
            platforms=["linux-64"],
            verbose=True,
            only_global=False,
            check_input_hash=True,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=["PyBind11"] if skip_pybind11 else [],
            extra_flags=[],
        )
    with YAML(typ="safe") as yaml:
        with (folder / "project1" / "conda-lock.yml").open() as f:
            lock1 = yaml.load(f)
        with (folder / "project2" / "conda-lock.yml").open() as f:
            lock2 = yaml.load(f)
    assert [p["name"] for p in lock1["package"]] == [
        "_libgcc_mutex",
        "_openmp_mutex",
        "bzip2",
        "ca-certificates",
        "ld_impl_linux-64",
        "libexpat",
        "libffi",
        "libgcc-ng",
        "libgomp",
        "libnsl",
        "libsqlite",
        "libstdcxx-ng",
        "libuuid",
        "libzlib",
        "ncurses",
        "openssl",
        "pybind11",
        "pybind11-global",
        "python",
        "python_abi",
        "readline",
        "tk",
        "tzdata",
        "xz",
    ]
    assert [p["name"] for p in lock2["package"]] == [
        "_libgcc_mutex",
        "_openmp_mutex",
        "bzip2",
        "ca-certificates",
        "ld_impl_linux-64",
        "libexpat",
        "libffi",
        "libgcc-ng",
        "libgomp",
        "libnsl",
        "libsqlite",
        "libstdcxx-ng",
        "libuuid",
        "libzlib",
        "ncurses",
        "openssl",
        "pybind11",
        "pybind11-global",
        "python",
        "python_abi",
        "readline",
        "tk",
        "tzdata",
        "xz",
        "cutde",
        "mako",
        "markupsafe",
        "rsync-time-machine",
    ]
    assert "custom_metadata" not in lock2["metadata"]


@pytest.mark.parametrize("skip", [[], ["CUDA.toolkit[extra]"]])
def test_conda_lock_global_infers_selector_platforms(
    tmp_path: Path,
    skip: list[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
channels:
  - conda-forge
dependencies:
  - pip: cuda-toolkit  # [linux64]
""",
    )
    lock = tmp_path / "conda-lock.yml"
    _write_fake_lock_file(lock, [])
    with (
        patch("unidep._conda_lock._run_conda_lock", return_value=None),
        patch(
            "unidep.utils.identify_current_platform",
            return_value="osx-arm64",
        ),
    ):
        conda_lock_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            platforms=[],
            verbose=False,
            only_global=True,
            check_input_hash=False,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=skip,
            extra_flags=[],
        )

    tmp_env = tmp_path / "tmp.environment.yaml"
    with YAML(typ="safe") as yaml, tmp_env.open() as f:
        data = yaml.load(f)
    assert data["platforms"] == ["linux-64"]
    expected: list[str | dict[str, list[str]]] = (
        ["pip"] if skip else [{"pip": ["cuda-toolkit"]}]
    )
    assert data["dependencies"] == expected
    _assert_custom_metadata(
        lock,
        {SKIPPED_KEY: json.dumps({"linux-64": skip})} if skip else None,
    )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_conda_lock_command_pip_and_conda_different_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    folder = tmp_path / "test-pip-and-conda-different-name"
    shutil.copytree(Path(__file__).parent / "test-pip-and-conda-different-name", folder)
    files = [
        folder / "project1" / "requirements.yaml",
        folder / "project2" / "requirements.yaml",
    ]
    _write_fake_lock_file(files[0].parent / "conda-lock.yml", [])
    with patch("unidep._conda_lock._run_conda_lock", return_value=None):
        conda_lock_command(
            depth=1,
            directory=folder,  # ignored when using files
            files=files,
            platforms=["linux-64"],
            verbose=True,
            only_global=False,
            check_input_hash=True,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=[],
            extra_flags=[],
        )
    assert "Missing keys" not in capsys.readouterr().out


def _write_private_index_project(
    project: Path,
    dependencies: str,
    *,
    auth_value: str = "${PRIVATE_REPO_TOKEN}",
    local_dependencies: str = "",
) -> Path:
    pyproject = project / "pyproject.toml"
    local_block = (
        f"\nlocal_dependencies = [\n{local_dependencies}]\n"
        if local_dependencies
        else ""
    )
    pyproject.write_text(
        f"""\
[tool.unidep]
dependencies = [
{dependencies}]
pip_indices = [
    "https://token:{auth_value}@private.example.com/simple/",
    "https://pypi.org/simple/",
]{local_block}
""",
    )
    return pyproject


def _write_fake_lock_file(
    conda_lock_output: Path,
    packages: list[dict[str, object]],
    platforms: tuple[Platform, ...] = ("linux-64",),
    *,
    custom_metadata: dict[str, str] | None = None,
) -> None:
    yaml = YAML(typ="rt")
    with conda_lock_output.open("w") as fp:
        yaml.dump(
            {
                "version": 1,
                "metadata": {
                    "content_hash": dict.fromkeys(platforms, "test"),
                    "channels": [{"url": "conda-forge", "used_env_vars": []}],
                    "platforms": list(platforms),
                    "sources": ["tmp.environment.yaml"],
                    **({"custom_metadata": custom_metadata} if custom_metadata else {}),
                },
                "package": [
                    {
                        "url": "https://example.com/package.tar.bz2",
                        "hash": {"md5": "0" * 32},
                        "category": "main",
                        "optional": False,
                        **pkg,
                    }
                    for pkg in packages
                ],
            },
            fp,
        )


@pytest.mark.parametrize("missing_pip", [False, True])
def test_conda_lock_scopes_partial_sublocks(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    *,
    missing_pip: bool,
) -> None:
    app = tmp_path / "app_pkg"
    core = tmp_path / "core_pkg"
    app.mkdir()
    core.mkdir()
    monkeypatch.delenv("PRIVATE_REPO_TOKEN", raising=False)
    core.joinpath("pyproject.toml").write_text(
        """\
[tool.unidep]
dependencies = []
""",
    )
    req = _write_private_index_project(
        app,
        """\
    { pip = "private-config" },
    { pip = "private-runtime" },
""",
        local_dependencies='    { local = "../core_pkg", pypi = "core-pkg" },\n',
    )
    with req.open("a") as fp:
        fp.write(
            '\n[tool.unidep.env_vars.PRIVATE_REPO_TOKEN]\ncommand = ["must-not-run"]\n',
        )
    core_lock = core / "conda-lock.yml"
    _write_fake_lock_file(
        core_lock,
        [],
        custom_metadata={SKIPPED_KEY: "malformed", "owner": "stale"},
    )

    def fake_run_conda_lock(
        tmp_env: Path,
        conda_lock_output: Path,
        *,
        check_input_hash: bool,
        extra_flags: list[str],
    ) -> None:
        del check_input_hash, extra_flags
        assert YAML(typ="safe").load(tmp_env)["dependencies"] == ["pip"]
        _write_fake_lock_file(
            conda_lock_output,
            []
            if missing_pip
            else [
                {
                    "name": name,
                    "manager": "conda",
                    "platform": "linux-64",
                    "version": "1.0.0",
                    "dependencies": deps,
                }
                for name, deps in [
                    ("pip", {"python": ">=3"}),
                    ("python", {"zlib": ""}),
                    ("zlib", {}),
                ]
            ],
            custom_metadata={"owner": "global"},
        )

    app_lock = app / "conda-lock.yml"
    flags = "-p linux-64 --skip-dependency PRIVATE_CONFIG[extra] --skip-dependency private-runtime --skip-dependency unused".split()
    argv = ["unidep", "conda-lock", "-d", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with patch("unidep._conda_lock._run_conda_lock", side_effect=fake_run_conda_lock):
        if missing_pip:
            with pytest.raises(SystemExit) as exc:
                main()
            assert exc.value.code == 1
            err = capsys.readouterr().err
            assert "Global lock is missing Conda `pip` on linux-64" in err
            assert str(req) in err
            assert not app_lock.exists()
            return
        main()

    assert "Missing keys" not in capsys.readouterr().out
    assert [p["name"] for p in YAML(typ="safe").load(app_lock)["package"]] == [
        "pip",
        "python",
        "zlib",
    ]
    assert YAML(typ="safe").load(core_lock)["package"] == []
    _assert_custom_metadata(
        app_lock,
        {
            "owner": "global",
            SKIPPED_KEY: '{"linux-64": ["PRIVATE_CONFIG[extra]", "private-runtime"]}',
        },
    )
    _assert_custom_metadata(core_lock, {"owner": "global"})


@pytest.mark.parametrize("skip", [[], ["private-runtime"]])
def test_conda_lock_fails_before_lock_when_pip_index_env_var_is_unset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip: list[str],
) -> None:
    monkeypatch.delenv("PRIVATE_REPO_TOKEN", raising=False)
    req_file = _write_private_index_project(
        tmp_path,
        """\
    { pip = "private-runtime" },
    { pip = "public-helper" },
""",
    )

    with (
        patch("unidep._conda_lock._run_conda_lock") as run_conda_lock,
        pytest.raises(
            ValueError,
            match=r"PRIVATE_REPO_TOKEN.*pip_indices",
        ),
    ):
        conda_lock_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            platforms=["linux-64"],
            verbose=False,
            only_global=True,
            check_input_hash=False,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=skip,
            extra_flags=[],
        )

    run_conda_lock.assert_not_called()


def test_conda_lock_preserves_pip_index_env_var_in_temp_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PRIVATE_REPO_TOKEN", "synthetic-token")
    req_file = _write_private_index_project(
        tmp_path,
        """\
    { pip = "private-runtime" },
""",
    )

    def fake_run_conda_lock(
        tmp_env: Path,
        conda_lock_output: Path,
        *,
        check_input_hash: bool,
        extra_flags: list[str],
    ) -> None:
        del check_input_hash, extra_flags
        tmp_env_content = tmp_env.read_text()
        assert "${PRIVATE_REPO_TOKEN}" in tmp_env_content
        assert "synthetic-token" not in tmp_env_content
        _write_fake_lock_file(conda_lock_output, [])

    with patch("unidep._conda_lock._run_conda_lock", side_effect=fake_run_conda_lock):
        conda_lock_command(
            depth=1,
            directory=tmp_path,
            files=[req_file],
            platforms=["linux-64"],
            verbose=False,
            only_global=True,
            check_input_hash=False,
            ignore_pins=[],
            overwrite_pins=[],
            skip_dependencies=[],
            extra_flags=[],
        )


@pytest.mark.parametrize("pip_selector", ["", "  # [linux64]"])
def test_conda_lock_reconciles_hash_hit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pip_selector: str,
) -> None:
    req = tmp_path / "requirements.yaml"
    req.write_text(
        "platforms: [linux-64, osx-arm64]\ndependencies:\n"
        f"  - conda: pip >=24{pip_selector}\n"
        "  - pip: private-pkg  # [linux64 arm64]\n"
        "  - conda: zlib\n  - pip: out-of-scope  # [win]\n",
    )
    lock = tmp_path / "conda-lock.yml"
    _write_fake_lock_file(lock, [], ("linux-64", "osx-arm64"))
    data = YAML(typ="safe").load(lock)
    data["metadata"]["custom_metadata"] = {SKIPPED_KEY: '{"linux-64": ["old"]}'}
    if pip_selector:
        data["metadata"]["custom_metadata"]["owner"] = "team"
    YAML(typ="rt").dump(data, lock)
    args = [
        "unidep",
        "conda-lock",
        "-f",
        str(req),
        "--only-global",
        "--check-input-hash",
    ]
    flags = [
        flag
        for name in ("Private_Pkg", "Private_Pkg", "out-of-scope", "ZLIB", "???")
        for flag in ("--skip-dependency", name)
    ]
    monkeypatch.setattr(sys, "argv", [*args, *flags])
    expected = {"owner": "team"} if pip_selector else {}
    with patch("unidep._conda_lock._run_conda_lock") as solver:
        main()
        solver.assert_called_once_with(
            tmp_path / "tmp.environment.yaml",
            lock,
            check_input_hash=True,
            extra_flags=[],
        )
        _assert_custom_metadata(
            lock,
            {
                **expected,
                SKIPPED_KEY: '{"linux-64": ["Private_Pkg"], "osx-arm64": ["Private_Pkg"]}',
            },
        )
        env = (tmp_path / "tmp.environment.yaml").read_text()
        assert YAML(typ="safe").load(env)["dependencies"] == (
            ["pip >=24", "pip", "zlib"] if pip_selector else ["pip >=24", "zlib"]
        )
        if pip_selector:
            assert "pip >=24  # [linux64]" in env
            assert "pip # [arm64]" in env
        main()  # Reconciled metadata is unchanged on the next hash hit.
        monkeypatch.setattr(sys, "argv", args)
        main()
    _assert_custom_metadata(lock, expected or None)


def test_conda_lock_rejects_skipping_pip_bootstrap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "requirements.yaml").write_text("dependencies:\n  - pip: private-pkg\n")
    flags = "--skip-dependency pip --skip-dependency private-pkg".split()
    argv = ["unidep", "conda-lock", "-d", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("unidep._conda_lock._run_conda_lock") as solver,
        pytest.raises(SystemExit) as exc,
    ):
        main()
    assert exc.value.code == 1
    assert "Cannot skip Conda `pip`" in capsys.readouterr().err
    solver.assert_not_called()


@pytest.mark.parametrize(
    "flag",
    ["-p osx-arm64", "-posx-arm64", "--platform osx-arm64", "--platform=osx-arm64"],
)
def test_conda_lock_rejects_forwarded_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
) -> None:
    flags = ["--skip-dependency", "private-wheel", "--", *flag.split()]
    argv = ["unidep", "conda-lock", "-d", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with (
        patch("unidep._conda_lock._run_conda_lock") as solver,
        pytest.raises(SystemExit) as exc,
    ):
        main()
    assert exc.value.code == 1
    assert (
        "Pass `-p` / `--platform` to `unidep conda-lock` before `--`"
        in capsys.readouterr().err
    )
    solver.assert_not_called()


def test_conda_lock_only_platform_scoped_bootstrap_has_parseable_dependencies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "requirements.yaml").write_text(
        "dependencies:\n  - pip: private-wheel  # [linux64]\n",
    )
    platforms: tuple[Platform, ...] = ("linux-64", "osx-arm64")
    _write_fake_lock_file(tmp_path / "conda-lock.yml", [], platforms)
    flags = (
        "--only-global -p linux-64 -p osx-arm64 --skip-dependency private-wheel".split()
    )
    argv = ["unidep", "conda-lock", "-d", str(tmp_path), *flags]
    monkeypatch.setattr(sys, "argv", argv)
    with patch("unidep._conda_lock._run_conda_lock"):
        main()
    solver_input = tmp_path / "tmp.environment.yaml"
    assert YAML(typ="safe").load(solver_input)["dependencies"] == ["pip", {}]
    with _ignore_conda_lock_import_warnings():
        try:
            from conda_lock.src_parser.environment_yaml import parse_environment_file
        except ImportError:  # Optional dependency; assert the wire format either way.
            return
    spec = parse_environment_file(solver_input, list(platforms), mapping_url="")
    assert {
        target: [dep.name for dep in deps] for target, deps in spec.dependencies.items()
    } == {
        "linux-64": ["pip"],
        "osx-arm64": [],
    }


@pytest.mark.parametrize("mode", ["paired", "separate", "repeat-overwrite"])
def test_partial_platform_refresh_uses_locked_manager_on_untouched_platforms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    mode: str,
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    repeat_overwrite = mode == "repeat-overwrite"
    pip_name = "requests" if mode == "separate" else "graphviz"
    conda_name = "requests" if mode == "separate" else "python-graphviz"
    pip_prefix = "  - " if mode == "separate" else "    "
    initial_pin = ">=0.20" if repeat_overwrite else ">=2"
    source_pin = "" if repeat_overwrite else f" {initial_pin}"
    (app / "requirements.yaml").write_text(
        f"dependencies:\n  - conda: {conda_name}\n{pip_prefix}pip: {pip_name}{source_pin}\n",
    )
    platforms: tuple[Platform, ...] = ("linux-64", "osx-arm64")
    mac: dict[str, object] = {
        "name": pip_name,
        "manager": "pip",
        "platform": "osx-arm64",
        "version": "2",
        "dependencies": {},
    }
    linux_pip = dict(mac, platform="linux-64")
    linux_conda = dict(linux_pip, name=conda_name, manager="conda")
    linux = linux_pip if repeat_overwrite else linux_conda
    global_lock = tmp_path / "conda-lock.yml"

    def refresh(
        solver_input: Path,
        lock: Path,
        *,
        check_input_hash: bool,
        extra_flags: list[str],
    ) -> None:
        assert not extra_flags
        data = YAML(typ="safe").load(solver_input)
        assert data["platforms"] == (
            ["linux-64"] if check_input_hash else list(platforms)
        )
        expected: list[str | dict[str, list[str]]] = (
            [conda_name]
            if check_input_hash and not repeat_overwrite
            else [{"pip": [f"{pip_name} {initial_pin}"]}]
        )
        assert data["dependencies"] == expected
        assert lock == global_lock
        _write_fake_lock_file(
            lock,
            [mac, linux if check_input_hash else linux_pip],
            platforms,
        )

    overwrite = (
        ["--overwrite-pin", f"{pip_name}{initial_pin}"] if repeat_overwrite else []
    )
    argv = ["unidep", "conda-lock", "-d", str(tmp_path)]
    with patch("unidep._conda_lock._run_conda_lock", side_effect=refresh):
        initial = "--only-global -p linux-64 -p osx-arm64".split()
        monkeypatch.setattr(sys, "argv", [*argv, *initial, *overwrite])
        main()
        pins = overwrite or ["--ignore-pin", pip_name]
        monkeypatch.setattr(
            sys,
            "argv",
            [*argv, "--check-input-hash", "-p", "linux-64", *pins],
        )
        main()
    data = YAML(typ="safe").load(app / "conda-lock.yml")
    assert {(p["platform"], p["manager"], p["name"]) for p in data["package"]} == {
        ("linux-64", linux["manager"], linux["name"]),
        ("osx-arm64", "pip", pip_name),
    }
    assert "Missing keys" not in capsys.readouterr().out


@pytest.mark.parametrize("initial_only_global", [False, True])
def test_partial_platform_refresh_preserves_other_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    initial_only_global: bool,
) -> None:
    app = tmp_path / "app"
    app.mkdir()
    (app / "requirements.yaml").write_text(
        "dependencies:\n  - pip: private-linux  # [linux64]\n"
        "  - pip: private-mac  # [arm64]\n",
    )
    targets: tuple[Platform, ...] = ("linux-64", "osx-arm64")
    global_lock = tmp_path / "conda-lock.yml"
    sublock = app / "conda-lock.yml"

    def solve(
        env_file: Path,
        output: Path,
        *,
        check_input_hash: bool,
        extra_flags: list[str],
    ) -> None:
        assert not extra_flags
        environment = YAML(typ="safe").load(env_file)
        platforms = environment["platforms"]
        assert check_input_hash == (len(platforms) == 1)
        runtime = "python" if check_input_hash else "old-runtime"
        pip = {"name": "pip", "manager": "conda", "version": "25.0", "dependencies": {}}
        packages: list[dict[str, object]] = [
            {**pip, "platform": "linux-64"},
            {**pip, "platform": "osx-arm64", "dependencies": {runtime: ""}},
            {**pip, "platform": "osx-arm64", "name": runtime},
        ]
        if platforms == ["linux-64"]:
            assert environment["dependencies"] == [{"pip": ["private-linux"]}]
            packages.append(
                {
                    **pip,
                    "name": "private-linux",
                    "manager": "pip",
                    "platform": "linux-64",
                },
            )
        # Model a rewritten global lock still containing both platforms, but no custom metadata.
        _write_fake_lock_file(output, packages, targets)

    args = ["unidep", "conda-lock", "-d", str(tmp_path)]
    with patch("unidep._conda_lock._run_conda_lock", side_effect=solve):
        initial_flags = "-p linux-64 -p osx-arm64 --skip-dependency private-linux --skip-dependency private-mac".split()
        only = ["--only-global"] if initial_only_global else []
        monkeypatch.setattr(sys, "argv", [*args, *initial_flags, *only])
        main()
        initial = {
            SKIPPED_KEY: '{"linux-64": ["private-linux"], "osx-arm64": ["private-mac"]}',
        }
        _assert_custom_metadata(global_lock, initial)
        if initial_only_global:
            assert not sublock.exists()
        else:
            _assert_custom_metadata(sublock, initial)
            assert any(
                p["name"] == "old-runtime"
                for p in YAML(typ="safe").load(sublock)["package"]
            )

        # An intervening global-only refresh replaces a package from the old macOS closure.
        mac_refresh = "-p osx-arm64 --only-global --check-input-hash --skip-dependency private-mac".split()
        monkeypatch.setattr(sys, "argv", [*args, *mac_refresh])
        main()

        monkeypatch.setattr(
            sys,
            "argv",
            [*args, "-p", "linux-64", "--check-input-hash"],
        )
        main()
    for path in (global_lock, sublock):
        _assert_custom_metadata(path, {SKIPPED_KEY: '{"osx-arm64": ["private-mac"]}'})
    data = YAML(typ="safe").load(sublock)
    assert data["metadata"]["platforms"] == list(targets)
    assert {(p["platform"], p["name"]) for p in data["package"]} == {
        ("linux-64", "private-linux"),
        ("osx-arm64", "pip"),
        ("osx-arm64", "python"),
    }


def test_conda_lock_no_sources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["unidep", "conda-lock", "-d", str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "files found" in capsys.readouterr().err


def test_remove_top_comments(tmp_path: Path) -> None:
    test_file = tmp_path / "test_file.txt"
    test_file.write_text(
        "# Comment line 1\n# Comment line 2\nActual content line 1\nActual content line 2",
    )

    remove_top_comments(test_file)

    with test_file.open("r") as file:
        content = file.read()

    assert content == "Actual content line 1\nActual content line 2"


def test_handle_missing_keys(capsys: pytest.CaptureFixture) -> None:
    lock_spec = LockSpec(
        packages={
            ("conda", "linux-64", "python-nonexistent"): {
                "name": "python-nonexistent",
                "manager": "conda",
                "platform": "linux-64",
                "dependencies": [],
                "url": "https://example.com/nonexistent",
            },
        },
        dependencies={("conda", "linux-64", "nonexistent"): set()},
    )
    # Here the package name on pip contains the conda package name, so we will download
    # the conda package to verify that this is our package.

    locked: list[dict[str, Any]] = []
    locked_keys: set[tuple[CondaPip, Platform, str]] = {}  # type: ignore[assignment]
    missing_keys: set[tuple[CondaPip, Platform, str]] = {
        ("pip", "linux-64", "nonexistent"),
    }
    with patch(
        "unidep._conda_lock._download_and_get_package_names",
        return_value=None,
    ) as mock:
        _handle_missing_keys(
            lock_spec=lock_spec,
            locked_keys=locked_keys,
            missing_keys=missing_keys,
            locked=locked,
        )
        mock.assert_called_once()

    assert f"❌ Missing keys {missing_keys}" in capsys.readouterr().out
    assert ("pip", "linux-64", "nonexistent") in missing_keys


def test_handle_missing_keys_adds_matching_conda_package() -> None:
    pkg = {
        "name": "msgpack-python",
        "manager": "conda",
        "platform": "linux-64",
        "dependencies": {},
        "url": "https://example.com/msgpack-python.conda",
    }
    lock_spec = LockSpec(
        packages={("conda", "linux-64", "msgpack-python"): pkg},
        dependencies={("conda", "linux-64", "msgpack-python"): set()},
    )
    locked: list[dict[str, Any]] = []
    locked_keys: set[tuple[CondaPip, Platform, str]] = set()
    missing_keys: set[tuple[CondaPip, Platform, str]] = {
        ("pip", "linux-64", "msgpack"),
    }

    with patch(
        "unidep._conda_lock._download_and_get_package_names",
        return_value=["msgpack"],
    ):
        _handle_missing_keys(
            lock_spec=lock_spec,
            locked_keys=locked_keys,
            missing_keys=missing_keys,
            locked=locked,
        )

    assert missing_keys == set()
    assert locked == [pkg]
    assert ("conda", "linux-64", "msgpack-python") in locked_keys


def test_download_and_get_package_names_reads_site_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlretrieve(_url: str, filename: str) -> None:
        Path(filename).write_text("archive")

    def fake_extract(
        _src: str,
        *,
        dest_dir: str,
        components: str | None = None,
    ) -> None:
        del components
        site_packages = Path(dest_dir) / "site-packages"
        (site_packages / "pkg").mkdir(parents=True)
        (site_packages / "pkg.dist-info").mkdir()
        (site_packages / "pkg.egg-info").mkdir()

    api_module = types.ModuleType("conda_package_handling.api")
    api_module.extract = fake_extract  # type: ignore[attr-defined]
    package_module = types.ModuleType("conda_package_handling")
    package_module.api = api_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "conda_package_handling", package_module)
    monkeypatch.setitem(sys.modules, "conda_package_handling.api", api_module)
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    names = _download_and_get_package_names(
        {
            "name": "pkg",
            "manager": "conda",
            "platform": "linux-64",
            "url": "https://example.com/pkg.conda",
        },
    )
    assert names == ["pkg"]


def test_download_and_get_package_names_returns_none_without_python_dirs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlretrieve(_url: str, filename: str) -> None:
        Path(filename).write_text("archive")

    def fake_extract(
        _src: str,
        *,
        dest_dir: str,
        components: str | None = None,
    ) -> None:
        del components
        (Path(dest_dir) / "lib" / "not-python").mkdir(parents=True)

    api_module = types.ModuleType("conda_package_handling.api")
    api_module.extract = fake_extract  # type: ignore[attr-defined]
    package_module = types.ModuleType("conda_package_handling")
    package_module.api = api_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "conda_package_handling", package_module)
    monkeypatch.setitem(sys.modules, "conda_package_handling.api", api_module)
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    names = _download_and_get_package_names(
        {
            "name": "pkg",
            "manager": "conda",
            "platform": "linux-64",
            "url": "https://example.com/pkg.conda",
        },
    )
    assert names is None


def test_download_and_get_package_names_returns_none_without_lib_or_site_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlretrieve(_url: str, filename: str) -> None:
        Path(filename).write_text("archive")

    def fake_extract(
        _src: str,
        *,
        dest_dir: str,
        components: str | None = None,
    ) -> None:
        del components
        (Path(dest_dir) / "share").mkdir(parents=True)

    api_module = types.ModuleType("conda_package_handling.api")
    api_module.extract = fake_extract  # type: ignore[attr-defined]
    package_module = types.ModuleType("conda_package_handling")
    package_module.api = api_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "conda_package_handling", package_module)
    monkeypatch.setitem(sys.modules, "conda_package_handling.api", api_module)
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    names = _download_and_get_package_names(
        {
            "name": "pkg",
            "manager": "conda",
            "platform": "linux-64",
            "url": "https://example.com/pkg.conda",
        },
    )
    assert names is None


def test_download_and_get_package_names_returns_none_without_site_packages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlretrieve(_url: str, filename: str) -> None:
        Path(filename).write_text("archive")

    def fake_extract(
        _src: str,
        *,
        dest_dir: str,
        components: str | None = None,
    ) -> None:
        del components
        (Path(dest_dir) / "lib" / "python3.12").mkdir(parents=True)

    api_module = types.ModuleType("conda_package_handling.api")
    api_module.extract = fake_extract  # type: ignore[attr-defined]
    package_module = types.ModuleType("conda_package_handling")
    package_module.api = api_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "conda_package_handling", package_module)
    monkeypatch.setitem(sys.modules, "conda_package_handling.api", api_module)
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)

    names = _download_and_get_package_names(
        {
            "name": "pkg",
            "manager": "conda",
            "platform": "linux-64",
            "url": "https://example.com/pkg.conda",
        },
    )
    assert names is None


def test_conda_lock_subpackages_skips_root_requirements(
    tmp_path: Path,
) -> None:
    root_req = tmp_path / "requirements.yaml"
    root_req.write_text("dependencies:\n  - numpy\n")
    subdir = tmp_path / "project"
    subdir.mkdir()
    sub_req = subdir / "requirements.yaml"
    sub_req.write_text("dependencies:\n  - pandas\n")

    conda_lock_file = tmp_path / "conda-lock.yml"
    yaml = YAML(typ="rt")
    with conda_lock_file.open("w") as fp:
        yaml.dump(
            {
                "metadata": {
                    "channels": [{"url": "conda-forge"}],
                    "platforms": ["linux-64"],
                },
                "package": [],
            },
            fp,
        )

    with (
        patch(
            "unidep._conda_lock.find_requirements_files",
            return_value=[root_req, sub_req],
        ),
        patch(
            "unidep._conda_lock._conda_lock_subpackage",
            return_value=subdir / "conda-lock.yml",
        ) as mock,
    ):
        lock_files = _conda_lock_subpackages(tmp_path, 1, conda_lock_file)

    mock.assert_called_once()
    assert mock.call_args.kwargs["file"] == sub_req
    assert lock_files == [subdir / "conda-lock.yml"]


def test_check_consistent_lock_files_reports_mismatches(tmp_path: Path) -> None:
    global_lock = tmp_path / "global.yml"
    sub_lock = tmp_path / "sub.yml"
    lock_data = {
        "metadata": {"channels": [], "platforms": ["linux-64"]},
        "package": [
            {
                "name": "numpy",
                "platform": "linux-64",
                "manager": "conda",
                "version": "1.0",
            },
        ],
    }
    sub_data = {
        "metadata": {"channels": [], "platforms": ["linux-64"]},
        "package": [
            {
                "name": "numpy",
                "platform": "linux-64",
                "manager": "conda",
                "version": "2.0",
            },
        ],
    }
    yaml = YAML(typ="safe")
    with global_lock.open("w") as fp:
        yaml.dump(lock_data, fp)
    with sub_lock.open("w") as fp:
        yaml.dump(sub_data, fp)

    mismatches = _check_consistent_lock_files(global_lock, [sub_lock])
    assert len(mismatches) == 1
    assert mismatches[0].name == "numpy"
    assert mismatches[0].version == "2.0"
    assert mismatches[0].version_global == "1.0"


def test_conda_lock_subpackage_uses_selected_same_name_pip_winner(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        dependencies:
          - conda: foo
          - pip: foo >1
        """,
    )
    lock_spec = LockSpec(
        packages={
            ("pip", "linux-64", "foo"): {
                "name": "foo",
                "manager": "pip",
                "platform": "linux-64",
                "version": "2.0",
                "dependencies": {},
            },
        },
        dependencies={("pip", "linux-64", "foo"): set()},
    )

    output = _conda_lock_subpackage(
        file=req_file,
        lock_spec=lock_spec,
        global_metadata={
            "channels": [{"url": "conda-forge"}],
            "platforms": ["linux-64"],
        },
        yaml=YAML(typ="rt"),
    )

    assert "Missing keys" not in capsys.readouterr().out
    yaml = YAML(typ="safe")
    with output.open() as fp:
        data = yaml.load(fp)
    assert [(pkg["manager"], pkg["name"]) for pkg in data["package"]] == [
        ("pip", "foo"),
    ]


def test_conda_lock_subpackage_uses_selected_paired_different_name_pip_winner(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        dependencies:
          - conda: python-graphviz
            pip: graphviz >1
        """,
    )
    lock_spec = LockSpec(
        packages={
            ("pip", "linux-64", "graphviz"): {
                "name": "graphviz",
                "manager": "pip",
                "platform": "linux-64",
                "version": "2.0",
                "dependencies": {},
            },
        },
        dependencies={("pip", "linux-64", "graphviz"): set()},
    )

    output = _conda_lock_subpackage(
        file=req_file,
        lock_spec=lock_spec,
        global_metadata={
            "channels": [{"url": "conda-forge"}],
            "platforms": ["linux-64"],
        },
        yaml=YAML(typ="rt"),
    )

    assert "Missing keys" not in capsys.readouterr().out
    yaml = YAML(typ="safe")
    with output.open() as fp:
        data = yaml.load(fp)
    assert [(pkg["manager"], pkg["name"]) for pkg in data["package"]] == [
        ("pip", "graphviz"),
    ]


def test_conda_lock_subpackage_uses_selected_pip_winner_with_extras(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    req_file = tmp_path / "requirements.yaml"
    req_file.write_text(
        """\
        dependencies:
          - conda: adaptive
            pip: adaptive[notebook]
        """,
    )
    lock_spec = LockSpec(
        packages={
            ("pip", "linux-64", "adaptive"): {
                "name": "adaptive",
                "manager": "pip",
                "platform": "linux-64",
                "version": "1.0",
                "dependencies": {"rich": "13.0"},
            },
            ("pip", "linux-64", "rich"): {
                "name": "rich",
                "manager": "pip",
                "platform": "linux-64",
                "version": "13.0",
                "dependencies": {},
            },
        },
        dependencies={
            ("pip", "linux-64", "adaptive"): {"rich"},
            ("pip", "linux-64", "rich"): set(),
        },
    )

    output = _conda_lock_subpackage(
        file=req_file,
        lock_spec=lock_spec,
        global_metadata={
            "channels": [{"url": "conda-forge"}],
            "platforms": ["linux-64"],
        },
        yaml=YAML(typ="rt"),
    )

    assert "Missing keys" not in capsys.readouterr().out
    yaml = YAML(typ="safe")
    with output.open() as fp:
        data = yaml.load(fp)
    assert [(pkg["manager"], pkg["name"]) for pkg in data["package"]] == [
        ("pip", "adaptive"),
        ("pip", "rich"),
    ]


def test_circular_dependency() -> None:
    """Test that circular dependencies are handled correctly.

    This test is based on the following requirements.yml file:

    ```yaml
    channels:
        - conda-forge
    dependencies:
        - sphinx
    platforms:
        - linux-64
    ```

    The sphinx package has a circular dependency to itself, e.g., `sphinx` depends
    on `sphinxcontrib-applehelp` which depends on `sphinx`.

    Then we called `unidep conda-lock` on the above requirements.yml file. The
    bit to reproduce the error is in the `package` list below.
    """
    package = [
        {
            "name": "sphinx",
            "manager": "conda",
            "platform": "linux-64",
            "dependencies": {"sphinxcontrib-applehelp": ""},
        },
        {
            "name": "sphinxcontrib-applehelp",
            "version": "1.0.8",
            "manager": "conda",
            "platform": "linux-64",
            "dependencies": {"sphinx": ">=5"},
        },
    ]
    lock_spec = _parse_conda_lock_packages(package)
    assert lock_spec.packages == {
        ("conda", "linux-64", "sphinx"): {
            "name": "sphinx",
            "manager": "conda",
            "platform": "linux-64",
            "dependencies": {"sphinxcontrib-applehelp": ""},
        },
        ("conda", "linux-64", "sphinxcontrib-applehelp"): {
            "name": "sphinxcontrib-applehelp",
            "version": "1.0.8",
            "manager": "conda",
            "platform": "linux-64",
            "dependencies": {"sphinx": ">=5"},
        },
    }
