# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Prompt history for the interactive CLI.

Up/Down recall earlier prompts and Ctrl-R searches them through Python's ``readline``.
The history lives in the session's ``logs/input_history``.
"""

from __future__ import annotations

import contextlib
import readline
from pathlib import Path

#: Lines kept in the history file.
HISTORY_LENGTH = 1000

#: First line of a libedit history file.
_LIBEDIT_HEADER = "_HiStOrY_V2_"


def _backend() -> str:
    """ "readline" (GNU) or "editline" (libedit)."""
    backend = getattr(readline, "backend", None)  # Python >= 3.13
    if backend:
        return backend
    return "editline" if "libedit" in (readline.__doc__ or "") else "readline"


class InputHistory:
    """The session's prompt history; ``read`` replaces ``input`` for the interactive loop."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.backend = _backend()
        self._last: str | None = None

    @property
    def enabled(self) -> bool:
        return True

    def load(self) -> str | None:
        """Restore earlier prompts; returns a note when the file had to be skipped."""
        readline.clear_history()
        readline.set_history_length(HISTORY_LENGTH)
        readline.set_auto_history(False)  # lines are added by read(), skipping repeats
        if not self.path.is_file():
            return None
        try:
            first = self.path.read_text(errors="replace").split("\n", 1)[0]
        except OSError:
            return None
        written_by_libedit = first.strip() == _LIBEDIT_HEADER
        if written_by_libedit != (self.backend == "editline"):
            other = "libedit" if written_by_libedit else "GNU readline"
            return f"prompt history in {self.path.name} was written by {other}; starting a new one"
        with contextlib.suppress(OSError):
            readline.read_history_file(str(self.path))
        return None

    def read(self, prompt: str = "") -> str:
        """One line from the user, recorded in the history.

        ``prompt`` may hold ANSI color codes; they are marked so readline knows they take
        no space on screen, which keeps the cursor right when long lines are recalled.
        """
        line = input(_mark_invisible(prompt))
        if line.strip() and line != self._last:
            readline.add_history(line)
            self._last = line
        return line

    def save(self) -> None:
        """Write the history file; a session folder that cannot be written is ignored."""
        with contextlib.suppress(OSError):
            readline.write_history_file(str(self.path))


def _mark_invisible(prompt: str) -> str:
    """Wrap each ANSI escape sequence in readline's \\001 ... \\002 markers."""
    out: list[str] = []
    i = 0
    while i < len(prompt):
        if prompt[i] == "\x1b":
            end = i + 1
            while end < len(prompt) and not prompt[end].isalpha():
                end += 1
            out.append("\001" + prompt[i : end + 1] + "\002")
            i = end + 1
        else:
            out.append(prompt[i])
            i += 1
    return "".join(out)
