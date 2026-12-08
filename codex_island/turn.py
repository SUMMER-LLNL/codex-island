# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Run one codex turn with a time limit.

Every front end does the same thing per turn: start it on the thread, read its
notification stream, steer or interrupt it on demand, and give up after a time limit.
``Turn`` does that once. ``notifications()`` yields the app-server's notifications unchanged.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any

from openai_codex import LocalImageInput, TextInput
from openai_codex.types import ReasoningEffort

log = logging.getLogger(__name__)


class TurnTimeout(TimeoutError):
    """The turn ran past its time limit and was interrupted."""

    def __init__(self, seconds: float) -> None:
        super().__init__(f"turn exceeded {seconds:.0f}s and was interrupted")
        self.seconds = seconds


class Turn:
    """One turn on an open thread. Iterate ``notifications()`` once."""

    def __init__(
        self,
        thread: Any,
        text: str,
        *,
        images: Sequence[Path] = (),
        effort: ReasoningEffort | str | None = None,
        timeout: float | None = None,
        log: Path | None = None,
    ) -> None:
        self._thread = thread
        self._inputs: list[Any] = [TextInput(text), *(LocalImageInput(str(p)) for p in images)]
        self._kwargs = {"effort": ReasoningEffort(effort)} if effort else {}
        self.timeout = timeout
        self._log = log
        self._handle: Any = None

    async def notifications(self) -> AsyncIterator[Any]:
        """The raw notification stream. Raises ``TurnTimeout`` after interrupting.

        With ``log`` set, every notification is also appended to that file as one
        ``{"method", "payload"}`` JSON line, the same format as the CLI's ``events.jsonl``.
        """
        self._handle = await self._thread.turn(self._inputs, **self._kwargs)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout if self.timeout is not None else None
        log = self._log.open("a", encoding="utf-8") if self._log is not None else None
        stream = self._handle.stream()
        try:
            while True:
                # Only the wait for the next notification is timed: a deadline left open
                # across ``yield`` would fire inside the consumer and cancel its task.
                try:
                    async with asyncio.timeout_at(deadline):
                        notification = await anext(stream)
                except StopAsyncIteration:
                    return
                except TimeoutError as error:
                    await self.interrupt()
                    raise TurnTimeout(self.timeout or 0) from error
                if log is not None:
                    record = {
                        "method": notification.method,
                        "payload": jsonable(notification.payload),
                    }
                    log.write(json.dumps(record, default=str) + "\n")
                    log.flush()
                yield notification
        finally:
            self._handle = None
            with contextlib.suppress(Exception):
                await stream.aclose()
            if log is not None:
                log.close()

    async def steer(self, text: str) -> bool:
        """Send ``text`` to the running turn, as a user typing while the agent works.

        Returns False, sending nothing, when no turn is running (before it starts, after it
        ends, or if codex refuses the input); the caller can then use the text for the next turn.
        """
        handle = self._handle
        if handle is None or not text.strip():
            return False
        try:
            await handle.steer(text)
        except Exception as error:  # the turn ended between the check and the call, or codex refused
            log.debug("steer not delivered: %s", error)
            return False
        return True

    async def interrupt(self) -> None:
        """Interrupt the turn if it is running; safe to call at any time."""
        handle = self._handle
        if handle is not None:
            with contextlib.suppress(Exception):
                await handle.interrupt()


def jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", by_alias=False, exclude_none=True)
    return obj


class ShellCommand:
    """A ``!`` command: the app-server's ``thread/shellCommand``, as Codex's TUI runs it.

    The command string runs through the thread's shell (pipes, redirects and quoting work), in
    the thread's working directory and environment, and joins the thread's history, so the
    model sees it and its output on the next turn. Codex runs it outside its *own* sandbox
    (the user typed it), which is why codex-island refuses it unless an outer sandbox confines
    the whole app-server. The app-server reports it as a turn of its own (``turn/started``, one
    ``commandExecution`` item, ``turn/completed``); ``notifications()`` yields those.
    """

    #: Where the SDK (openai-codex 0.169) keeps the sync client: AsyncCodex._client._sync.
    _PATH = ("_client", "_sync")

    def __init__(self, codex: Any, thread_id: str, command: str, *, timeout: float | None = None) -> None:
        self._codex = codex
        self._thread_id = thread_id
        self.command = command
        self.timeout = timeout
        self._turn_id: str | None = None

    def _sync(self) -> Any:
        client: Any = self._codex
        for name in self._PATH:
            client = getattr(client, name, None)
        if client is None or not hasattr(client, "_router"):
            raise RuntimeError("cannot run ! commands: the openai-codex SDK no longer exposes its client")
        return client

    async def notifications(self) -> AsyncIterator[Any]:
        """The command's turn notifications, ending with ``turn/completed``."""
        from openai_codex.generated.v2_all import ThreadShellCommandResponse

        client = self._sync()
        router = client._router
        params: dict[str, Any] = {"threadId": self._thread_id, "command": self.command}
        if self.timeout is not None:
            params["timeoutMs"] = int(self.timeout * 1000)
        # Buffer the thread's events from before the request, as the SDK does for turn/start: the
        # turn id is only known from its turn/started notification, which may arrive first.
        with router.pending_turn(self._thread_id) as cursors:
            await asyncio.to_thread(
                client.request, "thread/shellCommand", params, response_model=ThreadShellCommandResponse
            )
            turn_id = await asyncio.to_thread(self._find_turn, router, cursors)
            subscription = router.prepare_turn(turn_id, self._thread_id, cursors, for_handle=True)
        self._turn_id = turn_id
        while True:
            try:
                notification = await asyncio.to_thread(subscription.next)
            except Exception:  # the SDK ends a completed turn's stream with an error
                return
            yield notification
            if notification.method == "turn/completed":
                return

    def _find_turn(self, router: Any, cursors: dict[str, int], wait: float = 30.0) -> str:
        """The id of the turn the shell command started on this thread (new since ``cursors``)."""
        with router._turn_condition:
            ok = router._turn_condition.wait_for(lambda: self._new_turn(router, cursors) is not None, timeout=wait)
            if not ok:
                raise TimeoutError("the app-server did not start the ! command")
            return self._new_turn(router, cursors)

    def _new_turn(self, router: Any, cursors: dict[str, int]) -> str | None:
        for turn_id, state in router._turn_states.items():
            if state.thread_id == self._thread_id and turn_id not in cursors:
                return turn_id
        return None

    async def interrupt(self) -> None:
        if self._turn_id is not None:
            client = self._sync()
            await asyncio.to_thread(client.turn_interrupt, self._thread_id, self._turn_id)
