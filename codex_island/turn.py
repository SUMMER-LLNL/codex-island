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
