# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""tap_stderr: every line the app-server writes to stderr reaches a callback."""

from collections import deque
from types import SimpleNamespace

from codex_island.stderr import StderrTap, tap_stderr


def fake_codex(lines=()):
    """An opened AsyncCodex as far as tap_stderr can tell: the SDK's buffer, nested as in 0.163."""
    sync = SimpleNamespace(_stderr_lines=deque(lines, maxlen=400))
    return SimpleNamespace(_client=SimpleNamespace(_sync=sync)), sync


def test_new_lines_reach_the_callback():
    codex, sync = fake_codex()
    seen = []

    assert tap_stderr(codex, seen.append)
    sync._stderr_lines.append("warning: one")
    sync._stderr_lines.append("warning: two")

    assert seen == ["warning: one", "warning: two"]


def test_lines_written_before_the_tap_are_not_lost():
    codex, sync = fake_codex(["started"])
    seen = []

    tap_stderr(codex, seen.append)

    assert seen == ["started"]
    assert list(sync._stderr_lines) == ["started"]


def test_every_line_is_delivered_past_the_buffer_limit():
    """Polling a full ring buffer misses lines; the tap must not."""
    codex, sync = fake_codex()
    seen = []

    tap_stderr(codex, seen.append)
    for n in range(1000):
        sync._stderr_lines.append(f"line {n}")

    assert len(seen) == 1000
    assert len(sync._stderr_lines) == 400  # the SDK's crash-report tail keeps its size
    assert sync._stderr_lines[-1] == "line 999"


def test_a_failing_callback_does_not_stop_the_buffer():
    def boom(line):
        raise RuntimeError("callback broke")

    tap = StderrTap(boom, maxlen=400)
    tap.append("still kept")

    assert list(tap) == ["still kept"]


def test_an_sdk_without_the_buffer_is_reported():
    assert tap_stderr(SimpleNamespace(), lambda line: None) is False


def test_a_line_after_close_is_dropped_quietly(tmp_path, caplog):
    from codex_island.stderr import StderrLog

    log = StderrLog(tmp_path / "app-server.stderr.log")
    log("kept")
    log.close()
    log("too late")  # e.g. the SDK's drain thread outliving close()

    assert (tmp_path / "app-server.stderr.log").read_text() == "kept\n"
    assert not caplog.records
