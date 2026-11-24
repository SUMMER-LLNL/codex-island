"""editable_source_roots: code of `pip install -e` packages lives outside the venv."""

import sys
from pathlib import Path

from codex_island.venv import editable_source_roots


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
