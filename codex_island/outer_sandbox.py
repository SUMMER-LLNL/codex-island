"""Detect whether codex runs inside an outer sandbox such as blackhole.

Sandbox wrappers export ``SANDBOX_ENGINE`` (e.g. ``blackhole``) and then exec the engine, so the
process codex-island launched carries the variable once the app-server is up. Codex's own
sandbox (bubblewrap on Linux) is then redundant, and inside blackhole a ``workspace-write``
sandbox hangs every command once two run at the same time. ``Session.open`` uses this
to pick ``danger-full-access`` under an outer sandbox and ``workspace-write`` otherwise.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Set by sandbox wrappers before they exec the engine.
ENGINE_VARIABLE = "SANDBOX_ENGINE"

#: Where the SDK (openai-codex 0.163) keeps the launched process: AsyncCodex._client
#: (AsyncCodexClient)._sync (CodexClient)._proc (subprocess.Popen). An SDK upgrade may move it.
_PATH = ("_client", "_sync", "_proc")


def environ_value(pid: int, name: str, proc: Path = Path("/proc")) -> str | None:
    """``name`` from the environment process ``pid`` started with; None if unreadable."""
    try:
        raw = (proc / str(pid) / "environ").read_bytes()
    except OSError:  # no /proc (macOS), process gone, or not ours
        return None
    prefix = name.encode() + b"="
    for entry in raw.split(b"\0"):
        if entry.startswith(prefix):
            return entry[len(prefix) :].decode(errors="replace")
    return None


def outer_sandbox_engine(codex: Any, proc: Path = Path("/proc")) -> str | None:
    """The outer sandbox engine an opened ``AsyncCodex`` runs in (e.g. "blackhole"), or None.

    Call it after the app-server's handshake: by then the wrapper has exec'd its engine,
    whose environment carries the variable. codex-island itself running inside an engine
    (the variable in this process) means codex does too, whatever the SDK exposes.
    """
    own = os.environ.get(ENGINE_VARIABLE) or None
    process: Any = codex
    for name in _PATH:
        process = getattr(process, name, None)
    pid = getattr(process, "pid", None)
    if pid is None:
        # Detection matters: under blackhole the fallback, workspace-write, hangs commands.
        log.error(
            "cannot detect an outer sandbox: the openai-codex SDK no longer exposes its process "
            "(tested with 0.163); pass codex_sandbox explicitly if codex runs inside one"
        )
        return own
    return environ_value(pid, ENGINE_VARIABLE, proc) or own
