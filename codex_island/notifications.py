# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Hand the notifications codex sends outside any turn to a callback.

Codex reports some events per thread or per process rather than per turn, e.g. each MCP
server's start-up (``mcpServer/startupStatus/updated``: starting, ready or failed, with
the error). They carry no turn id, so the SDK queues them on its global notification
queue instead of a turn's stream, and nothing reads that queue unless asked to.
``watch_notifications`` reads it on a background thread and passes each notification on.

The SDK reads that queue itself only for goal operations (``thread.run_goal``), which
codex-island does not use; a watched session must not use them either.

``on_notification`` runs on the watcher thread, not the event loop. It must be
thread-safe and must not touch asyncio objects directly.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

#: Every notification, in the session's ``logs/``; turns append theirs to it too.
EVENTS_LOG = "events.jsonl"

#: Where the SDK (openai-codex 0.163) keeps the sync client that owns the global queue:
#: AsyncCodex._client (AsyncCodexClient)._sync (CodexClient). An SDK upgrade may move it;
#: watch_notifications then returns None.
_PATH = ("_client", "_sync")


def event_record(notification: Any) -> str:
    """One ``{"method", "payload"}`` JSON line, the format of ``events.jsonl``."""
    payload = notification.payload
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json", by_alias=False, exclude_none=True)
    return json.dumps({"method": notification.method, "payload": payload}, default=str) + "\n"


class NotificationLog:
    """Appends each notification to ``events.jsonl``, one flushed line at a time.

    Written from the watcher thread and closed from the event loop, so the two share a
    lock. Notifications arriving after ``close`` are dropped.
    """

    def __init__(self, path: Path) -> None:
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def __call__(self, notification: Any) -> None:
        line = event_record(notification)
        with self._lock:
            if not self._file.closed:
                self._file.write(line)
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            self._file.close()


def watch_notifications(codex: Any, on_notification: Callable[[Any], None]) -> threading.Thread | None:
    """Pass every notification codex sends outside a turn to ``on_notification``.

    Start it before the thread starts, so start-up notifications are not missed. The
    watcher ends when codex closes: the SDK then fails the queue, waking the read.
    Returns None, after logging why, if the SDK no longer exposes its queue.
    """
    client: Any = codex
    for name in _PATH:
        client = getattr(client, name, None)
    read = getattr(client, "next_notification", None)
    if read is None:
        log.warning(
            "cannot read codex's notifications outside turns (MCP server start-up, ...): "
            "the openai-codex SDK no longer exposes its client (tested with 0.163)"
        )
        return None

    def run() -> None:
        while True:
            try:
                notification = read()
            except BaseException:  # the transport closed; the SDK raises its failure here
                return
            try:
                on_notification(notification)
            except Exception:  # a failing callback must not stop the watcher
                log.exception("notification callback failed for %s", notification.method)

    watcher = threading.Thread(target=run, name="codex-island-notifications", daemon=True)
    watcher.start()
    return watcher
