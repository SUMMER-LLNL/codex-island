# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Read roots for a read-only mounted venv.

A venv is not self-contained: ``<venv>/bin/python`` is usually a symlink chain out to the
real interpreter (uv, pyenv, system python), and ``pyvenv.cfg`` points at a base prefix
holding the stdlib. This module appends all the relevant paths.
"""

from __future__ import annotations

import ast
import functools
import os
import re
import subprocess
from pathlib import Path


@functools.lru_cache(maxsize=16)
def _interpreter_roots_cached(python: str) -> tuple[str, str]:
    code = "import os, sys;print(os.path.realpath(sys.base_prefix));print(os.path.realpath(sys.executable))"
    proc = subprocess.run(
        [python, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    base_prefix, executable = proc.stdout.strip().splitlines()[:2]
    return base_prefix, executable


def venv_interpreter_roots(venv_path: Path) -> tuple[Path, Path]:
    """Return ``(realpath(venv), realpath(sys.base_prefix))`` for the venv.

    Both must be readable inside the sandbox: the venv holds site-packages, the
    base prefix holds the interpreter binary and the standard library.
    """
    venv = Path(venv_path).expanduser().resolve()
    python = venv / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"no interpreter at {python}")
    base_prefix, _executable = _interpreter_roots_cached(str(python))
    return venv, Path(base_prefix)


_MAPPING_RE = re.compile(r"^MAPPING\b[^=]*=\s*(\{.*\})\s*$", re.M)


def editable_source_roots(venv_path: Path) -> list[Path]:
    """Source directories of the venv's editable (``pip install -e``) installs.

    An editable install leaves only a pointer in site-packages: a ``.pth`` file
    listing a directory, or a setuptools ``__editable___*_finder.py`` whose
    ``MAPPING`` names each package's source directory. The code itself stays in
    the checkout, so a sandbox that mounts only the venv cannot import it.
    Returns the existing directories, without duplicates, in a stable order.
    """
    venv = Path(venv_path).expanduser().resolve()
    roots: dict[str, Path] = {}
    for site in sorted(venv.glob("lib/python*/site-packages")):
        for pth in sorted(site.glob("*.pth")):
            for line in pth.read_text(errors="replace").splitlines():
                line = line.strip()
                if line and not line.startswith(("#", "import ")):
                    path = Path(line)
                    if path.is_absolute() and path.is_dir():
                        roots.setdefault(str(path.resolve()), path.resolve())
        for finder in sorted(site.glob("__editable___*_finder.py")):
            match = _MAPPING_RE.search(finder.read_text(errors="replace"))
            if not match:
                continue
            try:
                mapping = ast.literal_eval(match.group(1))
            except (ValueError, SyntaxError):
                continue
            for source in mapping.values():
                path = Path(source)
                # A package dir's parent is what goes on sys.path; grant the package itself.
                if path.is_dir():
                    roots.setdefault(str(path.resolve()), path.resolve())
    return [root for root in roots.values() if not root.is_relative_to(venv)]


def _symlink_hops(path: Path) -> list[Path]:
    """
    Every path visited while resolving ``path`` link by link (excluding ``path`` itself).
    Chains above 32 symlinks are not traversed (could be cycles).
    """
    hops: list[Path] = []
    current = Path(os.path.abspath(path))
    for _ in range(32):
        if not os.path.islink(current):
            break
        target = os.readlink(current)
        current = Path(os.path.normpath(os.path.join(os.path.dirname(current), target)))
        hops.append(current)
    return hops


def _grantable(path: Path) -> bool:
    """Never grant ``/``, two-part roots (``/usr``, ``/home``) or the shared temp dirs;
    three-part roots like ``/usr/bin`` and ``/usr/lib64`` are fine (a system python
    needs them, and the outer sandbox mounts nothing system-wide by itself)."""
    if len(path.parts) < 3:
        return False
    text = str(path)
    return not any(text == p or text.startswith(p + "/") for p in ("/tmp", "/var/tmp"))


def interpreter_read_roots(venv_path: Path) -> list[Path]:
    """Directories the sandbox must be able to read to *exec* the venv's interpreter.

    uv/pyenv style installs reach the real binary through several symlinks; resolving
    each hop needs read access where the link lives, so we grant, for every hop, the
    symlinked ancestors (literal and resolved) and the resolved parent directory.
    Returned in a stable order without duplicates; the venv itself (granted separately)
    and anything inside it are dropped, as are roots covered by a broader root.
    """
    venv, base_prefix = venv_interpreter_roots(venv_path)
    python = venv / "bin" / "python"
    roots: dict[str, Path] = {}

    def add(candidate: Path) -> None:
        for p in (candidate, Path(os.path.realpath(candidate))):
            if _grantable(p):
                roots.setdefault(str(p), p)

    for hop in [python, *_symlink_hops(python)]:
        for ancestor in list(hop.parents)[::-1]:
            if os.path.islink(ancestor):
                # Reading the link itself needs access where it lives (its real parent dir);
                # following it needs access to the target.
                add(ancestor.parent)
                add(Path(os.path.realpath(ancestor)))
        add(Path(os.path.realpath(hop)).parent)
        if os.path.islink(hop):
            add(hop.parent)
    roots.setdefault(str(base_prefix), base_prefix)
    # The venv itself is granted separately; drop it and anything inside it.
    for key in [k for k, p in roots.items() if p == venv or p.is_relative_to(venv)]:
        roots.pop(key)
    # Drop roots already covered by a broader root.
    ordered = sorted(roots.values(), key=lambda p: len(p.parts))
    kept: list[Path] = []
    for root in ordered:
        if not any(root == k or root.is_relative_to(k) for k in kept):
            kept.append(root)
    return kept


def venv_read_roots(venv_path: Path) -> list[Path]:
    """Every directory a sandbox must mount read-only to run the venv's python and import its
    packages: the venv itself first, then its interpreter's roots (``interpreter_read_roots``,
    including the base prefix), then the source directories of its editable installs."""
    venv, _base_prefix = venv_interpreter_roots(venv_path)
    roots = [venv, *interpreter_read_roots(venv_path)]
    # Editable installs keep their code in the checkout, outside the venv.
    return roots + [root for root in editable_source_roots(venv_path) if root not in roots]


def venvs_read_roots(venv_paths: list[Path]) -> list[Path]:
    """``venv_read_roots`` of each venv in turn, as one list without duplicates."""
    return list(dict.fromkeys(root for venv in venv_paths for root in venv_read_roots(venv)))
