# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""watch_notifications: notifications codex sends outside any turn reach a callback and the log."""

import json
import queue
import threading
from types import SimpleNamespace

import pytest
from notifications import n

from codex_island import sandbox
from codex_island.notifications import NotificationLog, watch_notifications
from codex_island.sandbox import SessionSpec, new_session


class GlobalQueue:
    """The SDK's sync client as far as the watcher can tell: a blocking ``next_notification``
    that raises once the transport closes, as the SDK's router does."""

    def __init__(self):
        self._items = queue.Queue()

    def put(self, notification):
        self._items.put(notification)

    def close(self):
        self._items.put(ConnectionError("app-server closed"))

    def next_notification(self):
        item = self._items.get()
        if isinstance(item, BaseException):
            raise item
        return item


def fake_codex():
    sync = GlobalQueue()
    return SimpleNamespace(_client=SimpleNamespace(_sync=sync)), sync


def server_status(name, status, **extra):
    return n("mcpServer/startupStatus/updated", name=name, status=status, **extra)


def test_notifications_reach_the_callback_and_the_watcher_ends_on_close():
    codex, sync = fake_codex()
    seen = []

    watcher = watch_notifications(codex, seen.append)
    sync.put(server_status("example", "starting"))
    sync.put(server_status("example", "failed", error="connection refused"))
    sync.close()
    watcher.join(timeout=5)

    assert not watcher.is_alive()
    assert [(s.payload.name, s.payload.status.value) for s in seen] == [("example", "starting"), ("example", "failed")]


def test_a_failing_callback_does_not_stop_the_watcher():
    codex, sync = fake_codex()
    seen = []

    def flaky(notification):
        seen.append(notification)
        if len(seen) == 1:
            raise RuntimeError("callback broke")

    watcher = watch_notifications(codex, flaky)
    sync.put(server_status("one", "failed"))
    sync.put(server_status("two", "ready"))
    sync.close()
    watcher.join(timeout=5)

    assert [s.payload.name for s in seen] == ["one", "two"]


def test_an_sdk_without_the_client_is_reported(caplog):
    assert watch_notifications(SimpleNamespace(), lambda n: None) is None
    assert "no longer exposes" in caplog.text


def test_the_log_drops_notifications_after_close(tmp_path):
    log = NotificationLog(tmp_path / "events.jsonl")
    log(server_status("example", "ready"))
    log.close()
    log(server_status("example", "failed"))

    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert [json.loads(line)["payload"]["status"] for line in lines] == ["ready"]


@pytest.mark.asyncio
async def test_open_logs_out_of_turn_notifications_and_passes_them_on(tmp_path, monkeypatch):
    sync = GlobalQueue()
    started = threading.Event()

    class FakeCodex:
        def __init__(self, config):
            self._client = SimpleNamespace(_sync=sync)

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            # The thread's MCP servers start up as the thread does.
            failed = server_status("example", "failed", error="403 Forbidden", failureReason="reauthenticationRequired")
            sync.put(failed)
            started.set()
            return SimpleNamespace(id="thr_test")

        async def close(self):
            sync.close()

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)
    spec = SessionSpec(
        codex_bin=tmp_path / "codex",
        sessions_dir=tmp_path,
        base_url="https://models.example/v1",
        model="test-model",
        api_key_env="CODEX_ISLAND_TEST_KEY",
    )
    spec.codex_bin.write_text("#!/bin/sh\n")
    session = new_session(spec)
    seen: queue.SimpleQueue = queue.SimpleQueue()

    codex, _ = await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"}, on_notification=seen.put)
    notification = seen.get(timeout=5)
    await codex.close()
    session.close_logs()

    assert notification.payload.error == "403 Forbidden"
    record = json.loads((session.logs / "events.jsonl").read_text().splitlines()[0])
    assert record["method"] == "mcpServer/startupStatus/updated"
    assert record["payload"]["status"] == "failed"
    session.destroy()
