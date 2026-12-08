# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Turn: one codex turn with a time limit."""

import asyncio

import pytest
from notifications import build
from openai_codex.types import ReasoningEffort

from codex_island.turn import Turn, TurnTimeout


class StubHandle:
    def __init__(self, notifications, delay=0.0):
        self._notifications = notifications
        self._delay = delay
        self.interrupted = False
        self.steered = []

    async def stream(self):
        for notification in self._notifications:
            await asyncio.sleep(self._delay)
            yield notification

    async def interrupt(self):
        self.interrupted = True

    async def steer(self, text):
        self.steered.append(text)


class StubThread:
    def __init__(self, notifications=(), delay=0.0):
        self.handle = StubHandle(list(notifications), delay)
        self.calls = []

    async def turn(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        return self.handle


@pytest.mark.asyncio
async def test_notifications_pass_through_unchanged():
    notes = build()
    thread = StubThread(notes)

    seen = [n async for n in Turn(thread, "go").notifications()]

    assert seen == notes


@pytest.mark.asyncio
async def test_inputs_and_effort_reach_the_thread(tmp_path):
    image = tmp_path / "image.png"
    thread = StubThread()

    _ = [n async for n in Turn(thread, "go", images=[image], effort="high").notifications()]

    [(inputs, kwargs)] = thread.calls
    assert inputs[0].text == "go"
    assert len(inputs) == 2
    assert kwargs == {"effort": ReasoningEffort("high")}


@pytest.mark.asyncio
async def test_no_effort_means_no_effort_argument():
    thread = StubThread()

    _ = [n async for n in Turn(thread, "go").notifications()]

    assert thread.calls[0][1] == {}


@pytest.mark.asyncio
async def test_a_timeout_interrupts_and_raises_from_notifications():
    thread = StubThread(build(), delay=0.05)

    with pytest.raises(TurnTimeout, match="exceeded"):
        _ = [n async for n in Turn(thread, "go", timeout=0.01).notifications()]
    assert thread.handle.interrupted


@pytest.mark.asyncio
async def test_interrupt_is_safe_before_and_after_the_turn():
    turn = Turn(StubThread(build()), "go")

    await turn.interrupt()  # not started
    _ = [n async for n in turn.notifications()]
    await turn.interrupt()  # finished


@pytest.mark.asyncio
async def test_notifications_can_be_logged_as_json_lines(tmp_path):
    import json

    log = tmp_path / "events.jsonl"
    notes = build()

    _ = [n async for n in Turn(StubThread(notes), "go", log=log).notifications()]
    _ = [n async for n in Turn(StubThread(notes[:2]), "again", log=log).notifications()]

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == len(notes) + 2  # appended across turns
    assert lines[0]["method"] == "turn/started"
    assert set(lines[0]) == {"method", "payload"}


@pytest.mark.asyncio
async def test_no_log_file_unless_asked(tmp_path):
    _ = [n async for n in Turn(StubThread(build()), "go").notifications()]

    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_a_deadline_passing_in_the_consumer_is_a_timeout_not_a_cancellation():
    """The turn limit is total time, but it must surface as TurnTimeout where the stream
    is read, never as a CancelledError inside whatever the consumer awaits meanwhile."""
    thread = StubThread(build())
    turn = Turn(thread, "go", timeout=0.05)
    seen = 0

    with pytest.raises(TurnTimeout):
        async for _ in turn.notifications():
            await asyncio.sleep(0.1)  # the deadline passes here, in the consumer
            seen += 1  # reached: the consumer's own await was not cancelled

    assert seen == 1
    assert thread.handle.interrupted


@pytest.mark.asyncio
async def test_a_stalled_codex_still_times_out_with_a_slow_consumer():
    thread = StubThread(build(), delay=0.2)
    turn = Turn(thread, "go", timeout=0.05)

    with pytest.raises(TurnTimeout):
        async for _ in turn.notifications():
            await asyncio.sleep(0.01)
    assert thread.handle.interrupted


@pytest.mark.asyncio
async def test_steer_reaches_only_a_running_turn():
    thread = StubThread(build(), delay=0.01)
    turn = Turn(thread, "go")

    assert not await turn.steer("too early")  # not started
    stream = turn.notifications()
    await anext(stream)
    assert await turn.steer("use a smaller basis set")
    assert not await turn.steer("   ")  # nothing to send
    _ = [n async for n in stream]
    assert not await turn.steer("too late")  # finished

    assert thread.handle.steered == ["use a smaller basis set"]


# ----------------------------------------------------------------------
# ShellCommand: a "!" line, run by the real app-server (skipped without a codex binary)
# ----------------------------------------------------------------------


def _real_codex():
    import os
    from pathlib import Path

    candidates = [os.environ.get("CODEX_ISLAND_TEST_CODEX")]
    try:
        from codex_cli_bin import bundled_codex_path

        candidates.append(str(bundled_codex_path()))
    except Exception:  # the SDK's binary package is optional
        pass
    return next((Path(c) for c in candidates if c and Path(c).is_file() and os.access(c, os.X_OK)), None)


REAL_CODEX = _real_codex()


@pytest.mark.skipif(REAL_CODEX is None, reason="no codex binary (set CODEX_ISLAND_TEST_CODEX)")
@pytest.mark.asyncio
async def test_a_shell_command_runs_in_the_thread_without_the_model(tmp_path):
    """No model is called (the provider URL is unreachable): the command runs in the workspace,
    shell syntax works, its output and exit code come back as one commandExecution item."""
    from codex_island.sandbox import SessionSpec, new_session
    from codex_island.turn import ShellCommand

    session = new_session(
        SessionSpec(
            codex_bin=REAL_CODEX,
            sessions_dir=tmp_path,
            base_url="https://example.invalid/v1",
            api_key_env="CODEX_ISLAND_TEST_KEY",
            model="test-model",
        )
    )
    codex, thread = await session.open(env={"CODEX_ISLAND_TEST_KEY": "unused"})
    try:
        results = []
        for command in ("echo hi > out.txt && cat out.txt | tr a-z A-Z", "exit 3"):
            methods, item = [], None
            async for n in ShellCommand(codex, thread.id, command, timeout=60).notifications():
                methods.append(n.method)
                if n.method == "item/completed":
                    item = n.payload.item.root
            results.append((methods, item))
    finally:
        await codex.close()
        session.close_logs()

    (methods, ok), (_, failed) = results
    assert methods[0] == "turn/started" and methods[-1] == "turn/completed"
    assert ok.type == "commandExecution" and ok.exit_code == 0 and ok.aggregated_output == "HI\n"
    assert (session.workspace / "out.txt").read_text() == "hi\n"  # ran in the workspace
    assert failed.exit_code == 3
