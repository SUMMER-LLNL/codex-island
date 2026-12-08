# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""A realistic notification stream, built from wire-format JSON through the SDK's own models."""

from openai_codex.generated.notification_registry import NOTIFICATION_MODELS
from openai_codex.models import Notification

T = "turn-1"
TH = "thread-1"


def turn(status, **fields):
    """A turn payload. The app-server always sends ``itemsView``; without it the SDK's string default
    ("full", not the enum) makes pydantic warn whenever the turn is serialized."""
    return {"id": T, "items": [], "status": status, "itemsView": "notLoaded", **fields}


def n(method, **payload):
    model = NOTIFICATION_MODELS[method]
    return Notification(method=method, payload=model.model_validate(payload))


def item(kind, **fields):
    if kind == "commandExecution":
        # The app-server always sends ``source``; without it the SDK's string default ("agent", not
        # the enum) makes pydantic warn whenever the item is serialized.
        fields.setdefault("source", "agent")
    return {"type": kind, **fields}


def started(it):
    return n("item/started", threadId=TH, turnId=T, startedAtMs=1, item=it)


def completed(it):
    return n("item/completed", threadId=TH, turnId=T, completedAtMs=2, item=it)


def build():
    out = []
    out.append(n("turn/started", threadId=TH, turn=turn("inProgress")))
    # streamed reasoning, then its completion (must not repeat)
    out.append(
        n(
            "item/reasoning/summaryTextDelta",
            threadId=TH,
            turnId=T,
            itemId="r1",
            delta="Consider ",
            summaryIndex=0,
        )
    )
    out.append(
        n(
            "item/reasoning/summaryTextDelta",
            threadId=TH,
            turnId=T,
            itemId="r1",
            delta="the inputs.",
            summaryIndex=0,
        )
    )
    out.append(completed(item("reasoning", id="r1", summary=["Consider the inputs."], content=[])))
    # unstreamed reasoning (must print)
    out.append(completed(item("reasoning", id="r2", summary=["Second thought."], content=[])))
    # command with streamed output
    out.append(
        started(
            item(
                "commandExecution",
                id="c1",
                command="python summarize.py",
                cwd="/w",
                status="inProgress",
                commandActions=[],
            )
        )
    )
    out.append(
        n(
            "item/commandExecution/outputDelta",
            threadId=TH,
            turnId=T,
            itemId="c1",
            delta="total: 3\n",
        )
    )
    out.append(
        completed(
            item(
                "commandExecution",
                id="c1",
                command="python summarize.py",
                cwd="/w",
                status="completed",
                exitCode=0,
                durationMs=42,
                aggregatedOutput="total: 3\n",
                commandActions=[],
            )
        )
    )
    # command without streaming, failing
    out.append(
        started(
            item(
                "commandExecution",
                id="c2",
                command="false",
                cwd="/w",
                status="inProgress",
                commandActions=[],
            )
        )
    )
    out.append(
        completed(
            item(
                "commandExecution",
                id="c2",
                command="false",
                cwd="/w",
                status="failed",
                exitCode=1,
                durationMs=3,
                aggregatedOutput="boom\n",
                commandActions=[],
            )
        )
    )
    # MCP tool call: success and progress
    out.append(
        started(
            item(
                "mcpToolCall",
                id="m1",
                server="tools",
                tool="lookup",
                arguments={"query": "example"},
                status="inProgress",
            )
        )
    )
    out.append(n("item/mcpToolCall/progress", threadId=TH, turnId=T, itemId="m1", message="halfway"))
    out.append(
        completed(
            item(
                "mcpToolCall",
                id="m1",
                server="tools",
                tool="lookup",
                arguments={"query": "example"},
                status="completed",
                result={"content": [{"type": "text", "text": '["value", 1.2]'}]},
            )
        )
    )
    # MCP tool call: error
    out.append(
        completed(
            item(
                "mcpToolCall",
                id="m2",
                server="tools",
                tool="lookup",
                arguments={},
                status="failed",
                error={"message": "timed out"},
            )
        )
    )
    # file change, plan
    out.append(
        completed(
            item(
                "fileChange",
                id="f1",
                status="completed",
                changes=[{"path": "report.json", "kind": {"type": "add"}, "diff": ""}],
            )
        )
    )
    out.append(completed(item("plan", id="p1", text="1. explore\n2. summarize")))
    # streamed message, then completion (must not repeat); then unstreamed message
    out.append(n("item/agentMessage/delta", threadId=TH, turnId=T, itemId="a1", delta="Done "))
    out.append(n("item/agentMessage/delta", threadId=TH, turnId=T, itemId="a1", delta="with step 1."))
    out.append(completed(item("agentMessage", id="a1", text="Done with step 1.")))
    out.append(completed(item("agentMessage", id="a2", text="Final summary.")))
    # usage, error, turn end
    out.append(
        n(
            "thread/tokenUsage/updated",
            threadId=TH,
            turnId=T,
            tokenUsage={
                "last": {
                    "inputTokens": 100,
                    "cachedInputTokens": 20,
                    "outputTokens": 30,
                    "reasoningOutputTokens": 5,
                    "totalTokens": 130,
                },
                "total": {
                    "inputTokens": 500,
                    "cachedInputTokens": 50,
                    "outputTokens": 90,
                    "reasoningOutputTokens": 9,
                    "totalTokens": 590,
                },
                "modelContextWindow": 1000,
            },
        )
    )
    out.append(n("error", threadId=TH, turnId=T, error={"message": "rate limited"}, willRetry=True))
    out.append(n("turn/completed", threadId=TH, turn=turn("completed")))
    return out
