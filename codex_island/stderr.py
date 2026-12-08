# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Hand each line the codex app-server writes to stderr to a callback.

The SDK reads the app-server's stderr on a background thread into a private
ring buffer.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: The app-server's stderr, in the session's ``logs/`` folder.
STDERR_LOG = "app-server.stderr.log"


class StderrLog:
    """Appends each stderr line to a file, line-buffered (so a crash loses nothing).

    Called from the SDK's stderr thread and closed from the event loop, so writing and
    closing share a lock. Lines arriving after ``close`` are dropped.
    """

    def __init__(self, path: Path) -> None:
        self._file = path.open("a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def __call__(self, line: str) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.write(line + "\n")

    def close(self) -> None:
        with self._lock:
            self._file.close()


#: Where the SDK (openai-codex 0.163) keeps the buffer: AsyncCodex._client (AsyncCodexClient)
#: ._sync (CodexClient)._stderr_lines. An SDK upgrade may move it; tap_stderr then returns False.
_PATH = ("_client", "_sync", "_stderr_lines")


class StderrTap(deque):
    """A bounded deque that also passes every appended line to ``on_line``."""

    def __init__(self, on_line: Callable[[str], None], lines: Iterable[str] = (), maxlen: int | None = None) -> None:
        super().__init__(lines, maxlen)
        self.on_line = on_line

    def append(self, line: str) -> None:
        super().append(line)
        try:
            self.on_line(line)
        except Exception:  # a failing callback must not stop the SDK reading stderr
            log.exception("stderr callback failed")


def tap_stderr(codex: Any, on_line: Callable[[str], None]) -> bool:
    """Call ``on_line`` for each stderr line of an opened ``AsyncCodex``; False if unsupported.

    Install it right after the app-server starts.
    """
    owner = codex
    for name in _PATH[:-1]:
        owner = getattr(owner, name, None)
    buffer = getattr(owner, _PATH[-1], None)
    if not isinstance(buffer, deque):
        log.warning("cannot capture codex stderr: the openai-codex SDK no longer exposes its buffer")
        return False
    for line in list(buffer):
        on_line(line)
    setattr(owner, _PATH[-1], StderrTap(on_line, buffer, buffer.maxlen))
    return True
