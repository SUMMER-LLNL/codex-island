# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Venv mounts: what a sandbox must read to run a venv's python, editable installs included."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from codex_island.venv import (
    editable_source_roots,
    interpreter_read_roots,
    venv_read_roots,
    venvs_read_roots,
)


def site(venv: Path) -> Path:
    """The venv's site-packages, laid out as for the Python running the tests."""
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return venv / "lib" / version / "site-packages"


def make_venv(tmp_path: Path) -> Path:
    venv = tmp_path / "venv"
    site(venv).mkdir(parents=True)
    return venv


def test_setuptools_finder_mappings_are_found(tmp_path):
    venv = make_venv(tmp_path)
    pkg = tmp_path / "checkout" / "example_pkg"
    pkg.mkdir(parents=True)
    (site(venv) / "__editable___example_pkg_0_1_0_finder.py").write_text(
        f"import sys\nMAPPING: dict[str, str] = {{'example_pkg': '{pkg}'}}\nNAMESPACES = {{}}\n"
    )

    assert editable_source_roots(venv) == [pkg.resolve()]


def test_pth_directory_entries_are_found(tmp_path):
    venv = make_venv(tmp_path)
    src = tmp_path / "codex_island"
    src.mkdir()
    (site(venv) / "_editable_impl_codex_island.pth").write_text(f"{src}\n")

    assert editable_source_roots(venv) == [src.resolve()]


def test_import_lines_relative_and_missing_paths_are_ignored(tmp_path):
    venv = make_venv(tmp_path)
    (site(venv) / "__editable__.x.pth").write_text(
        "import __editable___x_finder; __editable___x_finder.install()\n"
        "# comment\n"
        "relative/path\n"
        f"{tmp_path / 'does-not-exist'}\n"
    )

    assert editable_source_roots(venv) == []


def test_paths_inside_the_venv_are_not_repeated(tmp_path):
    """The venv itself is mounted already."""
    venv = make_venv(tmp_path)
    inside = site(venv) / "pkg"
    inside.mkdir()
    (site(venv) / "inside.pth").write_text(f"{inside}\n")

    assert editable_source_roots(venv) == []


def test_duplicates_are_collapsed(tmp_path):
    venv = make_venv(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (site(venv) / "a.pth").write_text(f"{src}\n")
    (site(venv) / "b.pth").write_text(f"{src}\n")

    assert editable_source_roots(venv) == [src.resolve()]


def test_a_venv_without_editables_gives_nothing(tmp_path):
    assert editable_source_roots(make_venv(tmp_path)) == []


# ----------------------------------------------------------------------
# venv_read_roots / venvs_read_roots / `codex-island venv-mounts`: real venvs
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_venv(tmp_path_factory):
    """A real venv of the running Python, with one editable source directory."""
    root = tmp_path_factory.mktemp("venvs")
    venv = root / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    pkg = root / "checkout" / "example_pkg"
    pkg.mkdir(parents=True)
    (site(venv) / "_editable_impl_example_pkg.pth").write_text(f"{pkg}\n")
    return venv, pkg


def test_the_venv_comes_first_then_its_interpreter_and_editables(real_venv):
    venv, pkg = real_venv

    roots = venv_read_roots(venv)

    assert roots[0] == venv.resolve()
    assert roots[1:-1] == interpreter_read_roots(venv)  # interpreter and base prefix
    assert roots[-1] == pkg.resolve()
    assert len(roots) == len(set(roots))


def test_several_venvs_are_combined_without_duplicates(real_venv, tmp_path):
    venv, _ = real_venv
    other = tmp_path / "other"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(other)], check=True)

    roots = venvs_read_roots([venv, other])

    assert roots[: len(venv_read_roots(venv))] == venv_read_roots(venv)
    assert other.resolve() in roots
    assert len(roots) == len(set(roots))  # the shared interpreter roots once


def test_mount_venv_grants_exactly_these_roots(real_venv, tmp_path):
    from codex_island.sandbox import SessionSpec, new_session

    venv, _ = real_venv
    spec = SessionSpec(
        codex_bin=Path("/bin/true"),
        sessions_dir=tmp_path,
        base_url="https://models.example/v1",
        model="test-model",
        api_key_env="CODEX_ISLAND_TEST_KEY",
        mount_venv=venv,
    )
    session = new_session(spec)

    mounts = yaml.safe_load(session.sandbox_config.read_text())["mounts"]["paths"]
    assert [f"ro:{root}" for root in venv_read_roots(venv)] == [m for m in mounts if m.startswith("ro:")][1:]
    session.destroy()


def run_cli(*args):
    from codex_island import cli

    with pytest.raises(SystemExit) as exit_info:
        cli.app(list(args))
    return exit_info.value.code


def test_the_cli_prints_a_blackhole_config(real_venv, capsys):
    venv, _ = real_venv

    assert run_cli("venv-mounts", str(venv)) in (0, None)

    config = yaml.safe_load(capsys.readouterr().out)
    assert config == {"mounts": {"paths": [f"ro:{root}" for root in venv_read_roots(venv)]}}


def test_the_cli_prints_plain_paths(real_venv, capsys):
    venv, _ = real_venv

    assert run_cli("venv-mounts", "--format", "paths", str(venv)) in (0, None)

    assert capsys.readouterr().out.splitlines() == [str(root) for root in venv_read_roots(venv)]


def test_the_cli_explains_a_path_that_is_not_a_venv(tmp_path):
    from codex_island import cli

    with pytest.raises(SystemExit, match="not a usable venv"):
        cli.app(["venv-mounts", str(tmp_path)])
