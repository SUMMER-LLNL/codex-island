# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Recorder: the terminal transcript produced from a notification stream."""

import io
from typing import cast

import pytest
from notifications import TH, T, build, completed, item, n, turn
from rich.console import Console

from codex_island.cli import Recorder


def transcript(tmp_path, *, show_reasoning=True, verbose=False):
    console = Console(file=io.StringIO(), force_terminal=False, no_color=True, width=120)
    recorder = Recorder(tmp_path, console, json_out=False, show_reasoning=show_reasoning, verbose=verbose)
    for note in build():
        recorder.emit(note)
    recorder.close()
    sio = cast(io.StringIO, console.file)
    return sio.getvalue()


def test_streamed_items_are_not_repeated(tmp_path):
    text = transcript(tmp_path)
    assert text.count("Consider the inputs.") == 1
    assert text.count("Done with step 1.") == 1
    assert text.count("total: 3") == 1


def test_unstreamed_items_are_shown(tmp_path):
    text = transcript(tmp_path)
    assert "thinking: Second thought." in text
    assert "Final summary." in text
    assert "boom" in text  # failed command's output was never streamed


def test_tools_commands_and_turns(tmp_path):
    text = transcript(tmp_path)
    assert "$ python summarize.py" in text
    assert "→ exit 0 (42 ms)" in text
    assert "⚙ tools.lookup → failed" in text
    assert '"timed out"' in text
    assert "   … halfway" in text
    assert "✎ files: report.json (completed)" in text
    assert "⚠ rate limited (retrying)" in text
    assert "turn completed" in text


@pytest.mark.parametrize("show_reasoning", [True, False])
def test_reasoning_can_be_hidden(tmp_path, show_reasoning):
    text = transcript(tmp_path, show_reasoning=show_reasoning)
    assert ("Second thought." in text) is show_reasoning
    assert ("Consider the inputs." in text) is show_reasoning


@pytest.mark.parametrize("verbose", [True, False])
def test_context_left_only_when_verbose(tmp_path, verbose):
    text = transcript(tmp_path, verbose=verbose)
    assert "tokens: in=100 (cached 20) out=30 | session 500 in / 90 out" in text
    assert ("context 87% left" in text) is verbose


def test_every_notification_is_logged_verbatim(tmp_path):
    transcript(tmp_path)
    lines = (tmp_path / "events.jsonl").read_text().splitlines()
    assert len(lines) == len(build())


def styles(tmp_path, notes):
    """(text, style) of every line the recorder prints for ``notes``."""
    recorder = Recorder(tmp_path, Console(file=io.StringIO()), json_out=False, show_reasoning=True)
    printed = []
    recorder._print = lambda *args, **kw: printed.extend(
        (
            getattr(a, "plain", None) or getattr(a, "title", None) or str(a),
            str(getattr(a, "style", "")),
        )
        for a in args
    )
    for note in notes:
        recorder.emit(note)
    recorder.close()
    return printed


@pytest.mark.parametrize("status, style", [("completed", "green"), ("failed", "red"), ("interrupted", "red")])
def test_the_turn_rule_is_green_only_when_the_turn_completed(tmp_path, status, style):
    note = n("turn/completed", threadId=TH, turn=turn(status))
    assert styles(tmp_path, [note]) == [(f"turn {status}", style)]


@pytest.mark.parametrize("status, style", [("completed", "green"), ("failed", "red")])
def test_an_mcp_call_is_red_when_it_failed(tmp_path, status, style):
    call = item("mcpToolCall", id="m1", server="tools", tool="lookup", arguments={}, status=status)
    assert styles(tmp_path, [completed(call)])[0] == (f"⚙ tools.lookup → {status}", style)


@pytest.mark.parametrize(
    "status, style", [("starting", "dim"), ("ready", "dim"), ("cancelled", "dim"), ("failed", "yellow")]
)
def test_every_mcp_server_status_is_shown_and_a_failure_stands_out(tmp_path, status, style):
    note = n("mcpServer/startupStatus/updated", name="example", status=status)
    [(text, shown)] = styles(tmp_path, [note])
    assert text.endswith(f"MCP server example: {status}") and shown == style


def test_a_failed_mcp_server_shows_its_error_and_reason(tmp_path):
    note = n(
        "mcpServer/startupStatus/updated",
        name="example",
        status="failed",
        error="403 Forbidden",
        failureReason="reauthenticationRequired",
    )
    expected = "⚠ MCP server example: failed 403 Forbidden (reauthenticationRequired)"
    assert styles(tmp_path, [note]) == [(expected, "yellow")]


# ----------------------------------------------------------------------
# AnsiRenderer: the CLI's rendering, as text for another terminal
# ----------------------------------------------------------------------


def test_the_ansi_renderer_matches_the_cli_and_writes_no_files(tmp_path, monkeypatch):
    import re

    from codex_island.cli import AnsiRenderer

    monkeypatch.chdir(tmp_path)
    renderer = AnsiRenderer(width=120)
    rendered = "".join(renderer.render(note) for note in build())

    assert "\x1b[" in rendered  # coloured, for a terminal
    plain = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    assert plain.count("Consider the inputs.") == 1  # streamed once, as in the CLI
    assert "$ python summarize.py" in plain
    assert "⚙ tools.lookup → failed" in plain
    assert list(tmp_path.iterdir()) == []  # no events.jsonl or transcript.log


def test_the_ansi_renderer_returns_only_new_text():
    from codex_island.cli import AnsiRenderer

    renderer = AnsiRenderer()
    first = renderer.note("one")
    second = renderer.note("two")

    assert "one" in first and "one" not in second and "two" in second


def test_the_ansi_renderer_can_be_resized():
    import re

    from codex_island.cli import AnsiRenderer

    renderer = AnsiRenderer(width=100)
    renderer.resize(40)
    divider = re.sub(r"\x1b\[[0-9;]*m", "", renderer.rule("x")).rstrip("\n")

    assert renderer.width == 40 and len(divider) == 40
    renderer.resize(5)
    assert renderer.width == AnsiRenderer.MIN_WIDTH
    renderer.resize(10**8)  # a bad width must not make every divider huge
    assert renderer.width == AnsiRenderer.MAX_WIDTH


# ----------------------------------------------------------------------
# Agent messages formatted as Markdown
# ----------------------------------------------------------------------

TABLE = "Ranked:\n\n| smiles | density |\n|---|---|\n| CCO | 0.79 |\n| CCN | 0.69 |"


def agent_message(text, item_id="m1", streamed=True):
    notes = []
    if streamed:
        notes.append(n("item/agentMessage/delta", threadId=TH, turnId=T, itemId=item_id, delta=text))
    notes.append(completed(item("agentMessage", id=item_id, text=text)))
    return notes


def rendered(notes, **kwargs):
    import re

    from codex_island.cli import AnsiRenderer

    renderer = AnsiRenderer(width=80, **kwargs)
    text = "".join(renderer.render(note) for note in notes)
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def test_a_streamed_table_is_shown_formatted_below_the_raw_text():
    plain = rendered(agent_message(TABLE))

    assert "| CCO | 0.79 |" in plain  # the raw text as it streamed in
    assert "─" in plain and "assistant" in plain  # then the formatted table in its panel
    assert any("CCO" in line and "|" not in line for line in plain.splitlines())


def test_streamed_plain_prose_is_not_shown_twice():
    plain = rendered(agent_message("All five candidates are valid."))

    assert plain.count("All five candidates are valid.") == 1
    assert "assistant" in plain  # the streamed line keeps its label
    assert "╭" not in plain  # no panel


def test_a_message_that_did_not_stream_is_formatted():
    plain = rendered(agent_message("# Plan\n\n- rank\n- report", streamed=False))

    assert "Plan" in plain and "# Plan" not in plain
    assert "• rank" in plain or "rank" in plain


def test_markdown_can_be_turned_off():
    plain = rendered(agent_message(TABLE, streamed=False), markdown=False)

    assert "| CCO | 0.79 |" in plain  # raw, in its panel
    assert plain.count("CCO") == 1


def test_streamed_markdown_is_not_formatted_when_turned_off():
    plain = rendered(agent_message(TABLE), markdown=False)

    assert plain.count("CCO") == 1  # raw only, no formatted copy


@pytest.mark.parametrize(
    "text, formatted",
    [
        ("All five candidates are valid.", False),
        ("Line one\nline two, a - b and 1/2.", False),
        ("| smiles | density |\n|---|---|\n| CCO | 0.79 |", True),
        ("smiles | density\n--- | ---\nCCO | 0.79", True),  # a table without outer pipes
        ("# Plan", True),
        ("- rank\n- report", True),
        ("1. rank", True),
        ("Use `rank.py` next.", True),  # inline code
        ("> quoted", True),
        ("**bold** text", True),
        ("see [docs](http://docs.example)", True),
        ("```\nx = 1\n```", True),
    ],
)
def test_markdown_is_recognised_as_rich_renders_it(text, formatted):
    from codex_island.cli import _looks_like_markdown

    assert _looks_like_markdown(text) is formatted


def test_the_markdown_parser_is_built_once():
    from codex_island.cli import _markdown_parser

    assert _markdown_parser() is _markdown_parser()


def test_the_prompt_names_the_user(monkeypatch):
    from codex_island import cli

    monkeypatch.setattr(cli.getpass, "getuser", lambda: "ada")
    assert cli._prompt_text(Console(no_color=True)) == "ada> "


def test_the_prompt_says_you_without_a_login_name(monkeypatch):
    from codex_island import cli

    def no_user():
        raise OSError("no login name")

    monkeypatch.setattr(cli.getpass, "getuser", no_user)
    assert cli._prompt_text(Console(no_color=True)) == "you> "
    monkeypatch.setattr(cli.getpass, "getuser", lambda: "\x1b\x07")
    assert cli._prompt_text(Console(no_color=True)) == "you> "


# ----------------------------------------------------------------------
# "!" lines in the interactive CLI
# ----------------------------------------------------------------------


def test_a_shell_line_is_refused_without_an_outer_sandbox(tmp_path, monkeypatch, capsys):
    """codex runs ! commands outside its own sandbox; without an outer one nothing confines them."""
    import asyncio
    from types import SimpleNamespace

    from rich.console import Console

    from codex_island import cli

    started = []

    class FakeSession(SimpleNamespace):
        async def open(self, **kwargs):
            return SimpleNamespace(close=_noop, metadata=None), SimpleNamespace(id="thr")

        def close_logs(self):
            pass

    async def _noop():
        pass

    logs = tmp_path / "logs"
    logs.mkdir()
    session = FakeSession(
        logs=logs,
        workspace=tmp_path,
        outer_sandbox=None,
        resuming=False,
        thread_id=None,
        spec=SimpleNamespace(gpu=False),
        gpu_devices=[],
    )
    monkeypatch.setattr(cli, "ShellCommand", lambda *a, **k: started.append(a) or pytest.fail("ran unconfined"))
    lines = iter(["!touch /tmp/pwned", "/quit"])
    monkeypatch.setattr(cli.InputHistory, "read", lambda self, prompt: next(lines))
    with (tmp_path / "out.txt").open("w") as out:
        console = Console(file=out, width=200)
        asyncio.run(cli._run(session, console, None, [], None, 60.0, False, True, splash=False, show_stderr=False))

    assert started == []
    assert " ".join(cli.SHELL_REFUSED.split()) in " ".join((logs / "transcript.log").read_text().split())
