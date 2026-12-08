# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""
A command-line interface for ``codex-island``.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import getpass
import inspect
import io
import json
import logging
import os
import queue
import shlex
import signal
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, Literal

import openai_codex
from cyclopts import App, Parameter
from markdown_it import MarkdownIt
from openai_codex.generated.v2_all import McpServerStartupState, McpToolCallStatus
from openai_codex.models import Notification
from openai_codex.types import ReasoningEffort, SandboxMode, TurnStatus
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.text import Text

from .history import InputHistory
from .images import ImageError, image_label, inline_image, path_text, read_image, terminal_shows_images, thumbnail
from .sandbox import (
    DEVELOPER_INSTRUCTIONS,
    EXPOSED_WARNING,
    NO_GPU_WARNING,
    Session,
    SessionChanged,
    SessionSpec,
    UnsandboxedRefused,
    deep_merge,
    load_session,
    new_session,
    parse_override,
)
from .skills import SkillError
from .turn import ShellCommand, Turn, TurnTimeout, jsonable
from .venv import venvs_read_roots

app = App(name="codex-island", help="A multi-tenant harness for parallel, sandboxed Codex sessions.")


def _default_codex_bin() -> Path | None:
    from importlib import resources
    from shutil import which

    with contextlib.suppress(ModuleNotFoundError, TypeError):
        bundled = Path(str(resources.files("codex_cli_bin") / "bin" / "codex"))
        if bundled.is_file():
            return bundled
    found = which("codex")
    return Path(found) if found else None


@app.default
def main(
    prompt: str | None = None,
    /,
    *,
    codex_bin: Annotated[
        Path | None,
        Parameter(help="The (pre-sandboxed) codex binary. Default: SDK-bundled or PATH."),
    ] = None,
    sessions_dir: Path = Path(".sessions"),
    model: Annotated[str | None, Parameter(name=["-m", "--model"])] = None,
    effort: Annotated[ReasoningEffort | None, Parameter(help="Reasoning effort (default: medium)")] = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    query_param: Annotated[list[str] | None, Parameter(negative="", help="k=v added to every model request")] = None,
    image: Annotated[
        list[Path] | None,
        Parameter(name=["-i", "--image"], negative="", help="Attach to the first prompt"),
    ] = None,
    allow_read: Annotated[
        list[Path] | None, Parameter(negative="", help="Extra read-only roots for the outer sandbox")
    ] = None,
    allow_write: Annotated[
        list[Path] | None, Parameter(negative="", help="Extra writable roots for the outer sandbox")
    ] = None,
    allow_ip: Annotated[
        list[str] | None,
        Parameter(
            negative="",
            help="Host name or IP address the outer sandbox may reach (repeatable); written as blackhole's "
            "network.allow_ips",
        ),
    ] = None,
    mount_venv: Annotated[
        Path | None,
        Parameter(help="Python venv mounted read-only and put first on the agent's PATH"),
    ] = None,
    sandbox_config: Annotated[
        Path | None,
        Parameter(help="Use this sandbox-config.yaml verbatim instead of generating one"),
    ] = None,
    codex_sandbox: Annotated[
        SandboxMode,
        Parameter(
            help="codex's own sandbox, also inside an outer sandbox such as blackhole. danger-full-access "
            "with no outer sandbox asks for confirmation first"
        ),
    ] = SandboxMode.workspace_write,
    dangerously_allow_unsandboxed: Annotated[
        bool,
        Parameter(
            negative="",
            help="Run danger-full-access without an outer sandbox and without asking: you accept that the "
            "agent's commands run with your full user permissions",
        ),
    ] = False,
    gpu: Annotated[
        bool,
        Parameter(
            negative="",
            help="Pass the GPUs the outer sandbox exposes into codex's own sandbox (workspace-write, the "
            "default, or read-only) with a bwrap shim",
        ),
    ] = False,
    skill: Annotated[
        list[Path] | None,
        Parameter(
            name=["-s", "--skill"],
            negative="",
            consume_multiple=True,
            help="SKILL.md files, skill directories, or directories of skills to install into the "
            "session's workspace .agents/skills/ (repeatable, takes several paths)",
        ),
    ] = None,
    user_skills: Annotated[
        bool,
        Parameter(
            negative="",
            help="Also install the user's skills (bundled with codex-island, ~/.codex/skills)",
        ),
    ] = False,
    project_skills: Annotated[
        bool,
        Parameter(negative="", help="Also install the project's skills (.codex/skills, .agents/skills)"),
    ] = False,
    config: Annotated[
        list[str] | None,
        Parameter(
            name=["-c", "--config"],
            negative="",
            help="key=value override for config.toml (like codex -c)",
        ),
    ] = None,
    instructions: Annotated[Path | None, Parameter(help="Developer instructions file (replaces the default)")] = None,
    timeout: Annotated[float, Parameter(help="Per-turn timeout in seconds")] = 1800.0,
    json_: Annotated[
        bool,
        Parameter(
            name="--json",
            negative="",
            help="Emit raw notifications as JSON lines instead of rendering",
        ),
    ] = False,
    no_reasoning: Annotated[bool, Parameter(negative="", help="Hide reasoning summaries")] = False,
    plain: Annotated[
        bool,
        Parameter(negative="", help="Show the agent's messages as raw text, without Markdown formatting"),
    ] = False,
    thumbnails: Annotated[
        Literal["auto", "on", "off"],
        Parameter(
            help="Show a thumbnail of each image the agent views or generates (iTerm2 inline images); "
            "auto: in iTerm2 and WezTerm"
        ),
    ] = "auto",
    verbose: Annotated[
        bool | Literal["stderr"],
        Parameter(
            name=["-v", "--verbose"],
            negative="",
            help='Show a startup banner and context left; "-v stderr" also mirrors the app-server\'s stderr',
        ),
    ] = False,
    rm: Annotated[bool, Parameter(negative="", help="Delete the session directory on exit")] = False,
    dry_run: Annotated[
        bool,
        Parameter(negative="", help="Create the session directory and print what would run, then exit"),
    ] = False,
    resume: Annotated[
        str | None,
        Parameter(help="Resume a session by id (sess_…) or 'last', keeping its binary, sandbox and config.toml as-is"),
    ] = None,
) -> None:
    image = image or []
    query_param = query_param or []
    allow_read = allow_read or []
    allow_write = allow_write or []
    allow_ip = allow_ip or []
    skill = skill or []
    config = config or []

    given = dict(locals())  # every option as passed, for _resume_conflicts
    for img in image:
        if not img.is_file():
            raise SystemExit(f"image not found: {img}")
    if resume is not None:
        conflicts = _resume_conflicts(given)
        if conflicts:
            raise SystemExit(f"--resume keeps the session's binary, sandbox and config; drop: {', '.join(conflicts)}")
        try:
            session = load_session(sessions_dir, resume)
        except (FileNotFoundError, SessionChanged) as exc:
            raise SystemExit(str(exc)) from exc
        if effort is not None:
            session.spec.effort = effort  # per turn only; recorded in the resumes entry
    else:
        session = _new_session(
            codex_bin,
            sessions_dir,
            model,
            effort,
            base_url,
            api_key_env,
            query_param,
            allow_read,
            allow_write,
            allow_ip,
            mount_venv,
            sandbox_config,
            codex_sandbox,
            gpu,
            skill,
            user_skills,
            project_skills,
            config,
            instructions,
        )
    session.invocation = list(sys.argv)  # recorded in logs/session.json
    console = Console(stderr=json_)
    if session.resuming:
        console.print(
            f"[bold]resumed session[/bold] {session.id} (thread {session.thread_id})  [dim]{session.root}[/dim]"
        )
    else:
        console.print(f"[bold]session[/bold] {session.id}  [dim]{session.root}[/dim]")
    if session.skills:
        console.print(f"[dim]skills: {', '.join(s.name for s in session.skills)}[/dim]")
    exposed = session.exposed_by()
    if exposed:
        console.print(
            Text("warning: ", style="bold red")
            + Text(f"{EXPOSED_WARNING}: {', '.join(map(str, exposed))}; the agent can read them"),
            soft_wrap=True,
        )
    if dry_run:
        bin_ = session.spec.codex_bin
        console.print(f"[dim]would run: {bin_} app-server  (cwd {session.root}, CODEX_HOME {session.codex_home})[/dim]")
        if session.resuming:
            console.print(
                f"[dim]would resume thread {session.thread_id}; sandbox {_val(session.sandbox_mode)} "
                f"(outer sandbox: {session.outer_sandbox or 'none'}); binary, sandbox policy and "
                f"config.toml verified unchanged[/dim]"
            )
        else:
            console.print(f"[dim]codex sandbox: {session.spec.codex_sandbox.value}[/dim]")
        console.print((session.codex_home / "config.toml").read_text(), markup=False)
        console.print(session.sandbox_config.read_text(), markup=False)
        return
    resumable = True
    try:
        asyncio.run(
            _run(
                session,
                console,
                prompt,
                [p.resolve() for p in image],
                effort,
                timeout,
                json_,
                not no_reasoning,
                splash=bool(verbose),
                show_stderr=verbose == "stderr",
                markdown=not plain,
                thumbnails=not json_ and (thumbnails == "on" or (thumbnails == "auto" and terminal_shows_images())),
                allow_unsandboxed=dangerously_allow_unsandboxed,
            )
        )
    except SessionChanged as exc:
        resumable = False  # the same command would be refused again
        raise SystemExit(str(exc)) from exc
    except UnsandboxedRefused as exc:
        raise SystemExit(str(exc)) from exc
    finally:
        if rm:
            session.destroy()
        else:
            console.print(
                f"[dim]logs: {session.logs}/events.jsonl, transcript.log, app-server.stderr.log, "
                "session.json, input_history[/dim]"
            )
            hint = _resume_command(session, sessions_dir) if resumable else None
            if hint is not None:
                console.print(
                    f"To continue this session, run [bold cyan]{hint}[/bold cyan]",
                    highlight=False,
                    soft_wrap=True,
                )  # one line, so it copies and pastes whole


def _drop_logged(logger: logging.Logger, prefix: str) -> None:
    """Filter the records starting with ``prefix`` out of ``logger`` (once per logger and prefix)."""
    if not any(getattr(f, "prefix", None) == prefix for f in logger.filters):
        drop = logging.Filter()
        drop.prefix = prefix  # type: ignore[attr-defined]
        drop.filter = lambda record: not record.getMessage().startswith(prefix)  # type: ignore[method-assign]
        logger.addFilter(drop)


#: Why a ``!`` line is not run: codex runs it outside its own sandbox, so only an outer one confines it.
SHELL_REFUSED = (
    "! commands run outside codex's own sandbox, so codex-island runs them only inside an outer sandbox "
    "(such as blackhole), which confines the whole app-server; none was detected. Ask the agent instead."
)


def _confirm_unsandboxed(console: Console, warning: str) -> bool:
    """Ask on the terminal whether to run unconfined; no terminal to ask on means no."""
    if not sys.stdin.isatty():
        console.print(Text("warning: ", style="bold red") + Text(warning), soft_wrap=True)
        console.print("[dim]stdin is not a terminal, so nobody can confirm; refusing[/dim]")
        return False
    console.print(Text("warning: ", style="bold red") + Text(warning), soft_wrap=True)
    try:
        answer = console.input(Text("Run unsandboxed anyway? [y/N] ", style="bold"))
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in ("y", "yes")


#: --sessions-dir as main() defaults it; the resume hint leaves it out when unchanged.
_DEFAULT_SESSIONS_DIR = Path(".sessions")


def _resume_command(session: Session, sessions_dir: Path) -> str | None:
    """The command that resumes ``session``, or None if it never got a thread to resume.

    ``sessions_dir`` is shown as given, so the command works from the directory the
    session was run in, like the session itself.
    """
    if not session.resuming:
        return None
    argv = ["codex-island"]
    if sessions_dir != _DEFAULT_SESSIONS_DIR:
        argv += ["--sessions-dir", str(sessions_dir)]
    argv += ["--resume", session.id]
    return shlex.join(argv)


#: Options for ``--resume``
_RESUME_OPTIONS = {
    "prompt",
    "sessions_dir",
    "image",
    "effort",
    "timeout",
    "json_",
    "no_reasoning",
    "plain",
    "thumbnails",
    "verbose",
    "rm",
    "dry_run",
    "resume",
    "dangerously_allow_unsandboxed",  # consent is given per launch, never recorded
}


def _resume_conflicts(given: dict[str, Any]) -> list[str]:
    """The flags in ``given`` (``main``'s arguments) that --resume refuses: set and not per turn."""
    defaults = inspect.signature(main).parameters

    def is_set(name: str, value: Any) -> bool:
        default = defaults[name].default
        # main() turns an absent list option (default None) into [] before recording it
        return value != default and not (default is None and value == [])

    return [
        f"--{name.rstrip('_').replace('_', '-')}"
        for name, value in given.items()
        if name not in _RESUME_OPTIONS and is_set(name, value)
    ]


def _new_session(
    codex_bin: Path | None,
    sessions_dir: Path,
    model: str | None,
    effort: ReasoningEffort | None,
    base_url: str | None,
    api_key_env: str | None,
    query_param: list[str],
    allow_read: list[Path],
    allow_write: list[Path],
    allow_ip: list[str],
    mount_venv: Path | None,
    sandbox_config: Path | None,
    codex_sandbox: SandboxMode,
    gpu: bool,
    skill: list[Path],
    user_skills: bool,
    project_skills: bool,
    config: list[str],
    instructions: Path | None,
) -> Session:
    bin_ = codex_bin or _default_codex_bin()
    if bin_ is None or not bin_.is_file():
        raise SystemExit("codex binary not found; pass --codex-bin")
    overrides: dict[str, Any] = {}
    for item in config:
        overrides = deep_merge(overrides, parse_override(item))
    spec = SessionSpec(
        codex_bin=bin_.resolve(),
        sessions_dir=sessions_dir,
        read_roots=list(allow_read),
        write_roots=list(allow_write),
        allow_ips=list(allow_ip),
        sandbox_config_file=sandbox_config,
        skills=list(skill),
        user_skills=user_skills,
        project_skills=project_skills,
        mount_venv=mount_venv,
        codex_sandbox=codex_sandbox,
        gpu=gpu,
        extra_config=overrides,
        instructions=instructions.read_text() if instructions else DEVELOPER_INSTRUCTIONS,
        model=model or "",
        base_url=base_url or os.getenv("BASE_URL", ""),
        api_key_env=api_key_env or "API_KEY",
    )
    if effort is not None:
        spec.effort = effort
    if query_param:
        spec.query_params = dict(kv.split("=", 1) for kv in query_param)
    try:
        return new_session(spec)
    except SkillError as exc:
        raise SystemExit(f"skill error: {exc}") from exc
    except ValueError as exc:  # e.g. --allow-ip or --gpu with --sandbox-config
        raise SystemExit(str(exc)) from exc


async def _run(
    session: Session,
    console: Console,
    prompt: str | None,
    images: list[Path],
    effort: ReasoningEffort | None,
    timeout: float,
    json_out: bool,
    show_reasoning: bool,
    *,
    splash: bool,
    show_stderr: bool,
    markdown: bool = True,
    thumbnails: bool = False,
    allow_unsandboxed: bool = False,
) -> None:
    resumed = session.resuming  # before open(), which makes every session "resuming" from then on
    recorder = Recorder(
        session.logs,
        console,
        json_out=json_out,
        show_reasoning=show_reasoning,
        verbose=splash,
        markdown=markdown,
        thumbnails=thumbnails,
        workspace=session.workspace,
    )
    if resumed:
        recorder.rule(f"resumed thread {session.thread_id}")
    # The tap runs on the SDK's stderr thread; lines wait here until the main loop prints them.
    stderr_lines: queue.SimpleQueue[str] = queue.SimpleQueue()
    # Likewise notifications sent outside turns (MCP server start-up, ...); the session logs them.
    thread_events: queue.SimpleQueue[Notification] = queue.SimpleQueue()
    # The CLI shows these warnings itself; keep the logged copies from doubling them.
    for prefix in (NO_GPU_WARNING, EXPOSED_WARNING):
        _drop_logged(logging.getLogger("codex_island.sandbox"), prefix)
    codex, thread = await session.open(
        on_stderr=stderr_lines.put if show_stderr else None,
        on_notification=thread_events.put,
        allow_unsandboxed=allow_unsandboxed,
        confirm_unsandboxed=lambda warning: _confirm_unsandboxed(console, warning),
    )
    if session.spec.gpu and not session.gpu_devices:  # shown here, with the transcript
        console.print(Text("warning: ", style="bold red") + Text(NO_GPU_WARNING), soft_wrap=True)
    if splash:
        # Older app-servers send no serverInfo; the SDK then reconstructs it from the userAgent
        # string, leaving platform/terminal noise after the version number - keep the first token.
        info = codex.metadata.serverInfo
        version = (info.version or "").split()[0] or "unknown" if info is not None else "unknown"
        body = Text()
        body.append(f">_ codex-island (codex v{version}, sdk v{openai_codex.__version__})\n\n", style="bold")
        body.append(f"model:     {session.spec.model} {session.spec.effort.value}\n", style="dim")
        body.append(f"directory: {session.workspace}\n", style="dim")
        body.append(f"thread:    {thread.id}{' (resumed)' if resumed else ''}\n", style="dim")
        outer = f" (inside {session.outer_sandbox})" if session.outer_sandbox else ""
        body.append(f"sandbox:   {_val(session.sandbox_mode)}{outer}", style="dim")
        if session.spec.gpu:
            body.append(f"\ngpus:      {', '.join(session.gpu_devices) or 'none visible'}", style="dim")
        console.print(Panel(body, expand=False, border_style="dim"))
    active: dict[str, Any] = {}
    loop = asyncio.get_running_loop()

    def drain_background() -> None:  # stderr lines and out-of-turn notifications
        while True:
            try:
                recorder.stderr(stderr_lines.get_nowait())
            except queue.Empty:
                break
        while True:
            try:
                recorder.emit(thread_events.get_nowait(), logged=True)
            except queue.Empty:
                return

    drain_background()

    def on_sigint() -> None:  # Ctrl-C: interrupt the running turn; at the prompt it ends the session
        handle = active.get("turn")
        if handle is not None:
            asyncio.ensure_future(handle.interrupt())
        else:
            raise KeyboardInterrupt

    loop.add_signal_handler(signal.SIGINT, on_sigint)

    async def shell(command: str) -> None:
        """A ``!`` line: run ``command`` in the thread's shell, without the model."""
        if session.outer_sandbox is None:
            recorder.note(SHELL_REFUSED)
            return
        handle = ShellCommand(codex, thread.id, command, timeout=timeout)
        active["turn"] = handle
        try:
            async for notification in handle.notifications():
                recorder.emit(notification)
                drain_background()
        except Exception as error:  # a failed ! command must not end the session
            recorder.note(f"! command failed: {error}")
        finally:
            active.pop("turn", None)
            drain_background()

    async def turn(text: str, imgs: list[Path]) -> None:
        handle = Turn(thread, text, images=imgs, effort=effort, timeout=timeout)
        active["turn"] = handle
        try:
            async for notification in handle.notifications():
                recorder.emit(notification)
                drain_background()
        except TurnTimeout as error:
            recorder.note(str(error))
        finally:
            active.pop("turn", None)
            drain_background()

    try:
        if prompt is not None:
            await turn(prompt, images)
        else:
            pending = images
            history = InputHistory(session.logs / "input_history")
            note = history.load()
            if note:
                recorder.note(note)
            keys = ", ↑/↓ recall earlier prompts" if history.enabled else ""
            console.print(
                "[dim]interactive session: Ctrl-C interrupts a turn, /quit or Ctrl-D exits, "
                f"/image PATH attaches, !CMD runs a shell command{keys}[/dim]"
            )
            you = _prompt_text(console)
            while True:
                try:
                    line = (await asyncio.to_thread(history.read, you)).strip()
                except (EOFError, KeyboardInterrupt):
                    break
                finally:
                    history.save()  # after every prompt, so an interrupted session keeps its history
                if line in {"/quit", "/exit", "/q"}:
                    break
                if line.startswith("/image "):
                    pending += [Path(p).expanduser().resolve() for p in line.split()[1:]]
                    continue
                if line.startswith("!"):
                    if line[1:].strip():
                        await shell(line[1:].strip())
                    continue
                if line:
                    await turn(line, pending)
                    pending = []
    finally:
        drain_background()
        recorder.close()
        await codex.close()
        session.close_logs()


def _prompt_text(console: Console) -> str:
    """The ``<username>>`` prompt (``you>`` when the user is unknown) as plain text with
    ANSI color codes when the console has color."""
    with console.capture() as captured:
        console.print(Text(f"{_prompt_name()}>", style="bold blue"), " ", end="", sep="")
    return captured.get()


def _prompt_name() -> str:
    """The user's login name for the input prompt, or ``you`` when it cannot be found."""
    try:
        name = getpass.getuser()
    except Exception:  # no login name in the environment or the password database
        return "you"
    return "".join(c for c in name if c.isprintable()) or "you"


# --------------------------------------------------------------------------------------
# Event capture and rendering
# --------------------------------------------------------------------------------------


def _val(obj: Any) -> Any:
    return getattr(obj, "value", obj)


def _short(value: Any, limit: int = 600) -> str:
    text = json.dumps(jsonable(value), default=str, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Recorder:
    """Writes every notification to ``events.jsonl`` and renders it to the terminal + ``transcript.log``.

    With ``logs=None`` nothing is written to disk and notifications are only rendered to
    ``console``: for a caller that logs the session itself (see ``AnsiRenderer``).

    With ``markdown`` (the default) a completed agent message that uses Markdown (a table, a
    heading, a list, ...) is also shown formatted, in an "assistant" panel below the text that
    streamed in as the agent wrote it; a terminal cannot reliably rewrite text that has
    scrolled. A message that did not stream is shown formatted only.

    With ``thumbnails`` each image the agent views or generates is also drawn as a thumbnail,
    as an iTerm2 inline image, on ``console`` only (never in ``transcript.log``). Relative
    image paths are taken from ``workspace``.
    """

    def __init__(
        self,
        logs: Path | None,
        console: Console,
        *,
        json_out: bool,
        show_reasoning: bool,
        verbose: bool = False,
        markdown: bool = True,
        thumbnails: bool = False,
        workspace: Path | None = None,
    ) -> None:
        self._events = (logs / "events.jsonl").open("a", encoding="utf-8") if logs is not None else None
        self._transcript = (logs / "transcript.log").open("a", encoding="utf-8") if logs is not None else None
        self._consoles = []
        if self._transcript is not None:
            self._consoles.append(Console(file=self._transcript, force_terminal=False, no_color=True, width=120))
        if not json_out:
            self._consoles.append(console)
        self._json_out = json_out
        self._show_reasoning = show_reasoning
        self._verbose = verbose
        self._markdown = markdown
        #: Where thumbnails are drawn: the terminal, when images are shown.
        self._image_console = console if thumbnails and not json_out else None
        self._workspace = workspace
        self._streaming: dict[str, str] = {}  # item id -> "message" | "reasoning" | "command"
        self._open_line = False

    def close(self) -> None:
        self._end_line()
        if self._events is not None:
            self._events.close()
        if self._transcript is not None:
            self._transcript.close()

    # -- output helpers ------------------------------------------------------------------
    def _print(self, *args: Any, **kw: Any) -> None:
        for c in self._consoles:
            c.print(*args, **kw)

    def _end_line(self) -> None:
        if self._open_line:
            self._print()
            self._open_line = False

    def _stream(self, item_id: str | None, kind: str, text: str | None, style: str = "") -> None:
        if not text:
            return
        key = item_id or kind
        if self._streaming.get(key) != kind:
            self._end_line()
            self._streaming[key] = kind
            label = {
                "reasoning": ("thinking: ", "dim italic"),
                "message": ("assistant: ", "bold green"),
            }.get(kind)
            if label:
                self._print(Text(*label), end="")
        self._print(Text(text, style=style), end="", soft_wrap=True)
        self._open_line = not text.endswith("\n")

    def _streamed(self, item_id: str | None, kind: str) -> bool:
        return self._streaming.pop(item_id or kind, None) == kind

    def note(self, text: str) -> None:
        self._end_line()
        self._print(Text(f"⚠ {text}", style="yellow"))

    def stderr(self, line: str) -> None:
        self._end_line()
        self._print(Text(f"[stderr] {line}", style="dim"))

    def rule(self, title: str) -> None:
        """A divider, e.g. where a resumed session continues the transcript."""
        self._end_line()
        self._print(Rule(title, style="magenta"))

    def _image(self, item: Any) -> None:
        """An image the agent viewed or generated: a line, then its thumbnail if shown."""
        verb, path = image_label(item) or ("viewed", "")
        self._end_line()
        self._print(Text(f"{'👁' if verb == 'viewed' else '🖼'} {verb} image {path}".rstrip(), style="magenta"))
        if self._image_console is None:
            return
        try:
            image = read_image(item, self._workspace)
        except ImageError as error:
            self._image_console.print(Text(f"   ({error})", style="dim"))
            return
        thumb = thumbnail(image.data) if image is not None else None
        if thumb is None:
            self._image_console.print(Text("   (no preview for this image)", style="dim"))
            return
        self._image_console.file.write(inline_image(thumb, image.name))
        self._image_console.file.flush()

    # -- the one entry point ----------------------------------------------------------------
    def emit(self, n: Notification, *, logged: bool = False) -> None:
        """Record and render ``n``; ``logged`` if it is already in ``events.jsonl``."""
        record = {"method": n.method, "payload": jsonable(n.payload)}
        if not logged and self._events is not None:
            self._events.write(json.dumps(record, default=str) + "\n")
            self._events.flush()
        if self._json_out:
            sys.stdout.write(json.dumps(record, default=str) + "\n")
            sys.stdout.flush()
        self._render(n.method, n.payload)

    def _render(self, method: str, p: Any) -> None:  # noqa: C901 - one flat dispatch is the clearest form
        if method == "turn/started":
            self._end_line()
            self._print(Rule(f"turn {getattr(p.turn, 'id', '')}", style="blue"))
        elif method == "turn/completed":
            self._end_line()
            self._streaming.clear()
            status = getattr(p.turn, "status", None)
            err = getattr(p.turn, "error", None)
            tail = f" — {getattr(err, 'message', err)}" if err else ""
            self._print(
                Rule(
                    f"turn {_val(status) or 'unknown'}{tail}",
                    style="green" if status is TurnStatus.completed else "red",
                )
            )
        elif method == "item/agentMessage/delta":
            self._stream(p.item_id, "message", p.delta)
        elif method in ("item/reasoning/summaryTextDelta", "item/reasoning/textDelta"):
            if self._show_reasoning:
                self._stream(p.item_id, "reasoning", p.delta, "dim italic")
        elif method == "item/commandExecution/outputDelta":
            self._stream(p.item_id, "command", p.delta, "dim")
        elif method in ("item/started", "item/completed"):
            item = getattr(p.item, "root", p.item)
            self._render_item(item, completed=method == "item/completed")
        elif method == "item/mcpToolCall/progress":
            self._end_line()
            self._print(Text(f"   … {p.message}", style="dim"))
        elif method == "thread/tokenUsage/updated":
            last = getattr(p.token_usage, "last", None)
            total = getattr(p.token_usage, "total", None)
            if last is not None:
                self._end_line()
                text = f"tokens: in={last.input_tokens} (cached {last.cached_input_tokens}) out={last.output_tokens}"
                if total is not None:
                    text += f" | session {total.input_tokens} in / {total.output_tokens} out"
                window = getattr(p.token_usage, "model_context_window", None)
                if self._verbose and window:  # the latest turn's input is the whole conversation context
                    context_left = max(0.0, 100.0 * (1 - (last.input_tokens + last.output_tokens) / window))
                    text += f" | context {context_left:.0f}% left"
                self._print(Text(text, style="dim"))
        elif method == "error":
            err = getattr(p, "error", None)
            msg = getattr(err, "message", None) or str(err)
            self._end_line()
            if getattr(p, "will_retry", False):
                self._print(Text(f"⚠ {msg} (retrying)", style="yellow"))
            else:
                self._print(Text(f"✗ {msg}", style="bold red"))
        elif method == "configWarning":
            self.note(f"{getattr(p, 'summary', 'config warning')}: {getattr(p, 'details', '') or ''}")
        elif method == "mcpServer/startupStatus/updated":
            status = getattr(p, "status", None)
            text = f"MCP server {getattr(p, 'name', '?')}: {_val(status)}"
            reason = getattr(getattr(p, "failure_reason", None), "root", None)
            if getattr(p, "error", None) or status is McpServerStartupState.failed:
                error = getattr(p, "error", None)
                self.note(" ".join(filter(None, [text, error, f"({reason})" if reason else ""])))
            else:
                self._end_line()
                self._print(Text(text, style="dim"))

    def _render_item(self, item: Any, *, completed: bool) -> None:
        kind = getattr(item, "type", None)
        item_id = getattr(item, "id", None)
        if kind == "commandExecution":
            if not completed:
                self._end_line()
                self._print(Text("$ ", style="bold cyan") + Text(item.command or "", style="cyan"))
                return
            streamed = self._streamed(item_id, "command")
            self._end_line()
            code = getattr(item, "exit_code", None)
            line = Text(f"→ exit {code}", style="green" if code == 0 else "red")
            if getattr(item, "duration_ms", None) is not None:
                line.append(f" ({item.duration_ms} ms)", style="dim")
            self._print(line)
            if not streamed and getattr(item, "aggregated_output", None):
                self._print(Text("\n".join(item.aggregated_output.rstrip().splitlines()[-40:]), style="dim"))
        elif kind == "mcpToolCall":
            self._end_line()
            head = f"{item.server}.{item.tool}"
            if not completed:
                self._print(Text(f"⚙ {head}({_short(getattr(item, 'arguments', None), 400)})", style="yellow"))
                return
            err = getattr(item, "error", None)
            status = getattr(item, "status", None)
            failed = err or status is McpToolCallStatus.failed
            self._print(Text(f"⚙ {head} → {_val(status)}", style="red" if failed else "green"))
            result = getattr(item, "result", None)
            body = (
                getattr(err, "message", err)
                if err
                else getattr(result, "structured_content", None) or getattr(result, "content", None)
            )
            if body:
                self._print(Text("   " + _short(body, 1200), style="dim"))
        elif not completed:
            return
        elif kind == "agentMessage":
            text = item.text or ""
            streamed = self._streamed(item_id, "message")
            if streamed:
                self._end_line()
            formatted = self._markdown and _looks_like_markdown(text)
            if not streamed or formatted:  # a streamed plain message is already on screen
                phase = _val(getattr(item, "phase", None))
                self._print(
                    Panel(
                        Markdown(text) if self._markdown else Text(text),
                        title=f"assistant{f' [{phase}]' if phase else ''}",
                        border_style="green",
                    )
                )
        elif kind == "plan":
            self._end_line()
            self._print(Panel(Text(item.text or ""), title="plan", border_style="blue"))
        elif kind == "reasoning":
            if self._streamed(item_id, "reasoning"):
                self._end_line()
            elif self._show_reasoning:
                parts = getattr(item, "summary", None) or getattr(item, "content", None) or []
                if parts:
                    self._print(Text("thinking: " + "\n".join(map(str, parts)), style="dim italic"))
        elif kind == "fileChange":
            self._end_line()
            paths = ", ".join(path_text(getattr(c, "path", c)) for c in getattr(item, "changes", None) or [])
            self._print(Text(f"✎ files: {paths} ({_val(getattr(item, 'status', ''))})", style="magenta"))
        elif kind in ("imageView", "imageGeneration"):
            self._image(item)
        elif kind == "collabAgentToolCall":
            self._end_line()
            self._print(
                Text(
                    f"⚙ subagent {_val(getattr(item, 'tool', ''))} → {_val(getattr(item, 'status', ''))}",
                    style="yellow",
                )
            )
        elif kind == "webSearch":
            self.note(f"web search attempted: {getattr(item, 'query', '')}")


#: Markdown token types that format as the text already reads: paragraphs of plain text and
#: line breaks. Any other token (a table, heading, list, code, emphasis, link, quote, ...)
#: makes the formatted message look different.
_PLAIN_TOKENS = frozenset({"paragraph_open", "paragraph_close", "inline", "text", "softbreak", "hardbreak"})


@functools.cache
def _markdown_parser() -> MarkdownIt:
    """The parser rich renders Markdown with (CommonMark plus tables), built on first use."""
    return MarkdownIt("commonmark").enable("table")


def _looks_like_markdown(text: str) -> bool:
    """Whether formatting ``text`` as Markdown would change how it looks."""
    for token in _markdown_parser().parse(text):
        if token.type not in _PLAIN_TOKENS:
            return True
        if any(child.type not in _PLAIN_TOKENS for child in token.children or []):
            return True
    return False


class AnsiRenderer:
    """Renders notifications as the CLI shows them, returned as ANSI text instead of printed.

    For a front end that draws its own terminal (a browser terminal, for instance) over a
    session it already logs: nothing is written to disk. ``render`` keeps the CLI's state
    across calls, so streamed deltas and their completions are shown once, as in the CLI.
    """

    #: Narrowest and widest width ``resize`` accepts: dividers and wrapping need some room,
    #: and a divider is as wide as the console, so the width also bounds its memory.
    MIN_WIDTH = 20
    MAX_WIDTH = 500

    def __init__(self, *, width: int = 100, show_reasoning: bool = True, markdown: bool = True) -> None:
        self._buffer = io.StringIO()
        self._console = Console(
            file=self._buffer,
            force_terminal=True,
            color_system="standard",
            width=width,
            legacy_windows=False,
        )
        self._recorder = Recorder(None, self._console, json_out=False, show_reasoning=show_reasoning, markdown=markdown)

    @property
    def width(self) -> int:
        return self._console.width

    def resize(self, width: int) -> None:
        """Render at ``width`` columns from now on (text already rendered keeps its width),
        kept between ``MIN_WIDTH`` and ``MAX_WIDTH``."""
        self._console.width = min(self.MAX_WIDTH, max(self.MIN_WIDTH, int(width)))

    def _take(self) -> str:
        text = self._buffer.getvalue()
        self._buffer.seek(0)
        self._buffer.truncate()
        return text

    def render(self, notification: Notification) -> str:
        """The ANSI text the CLI would print for ``notification`` (may be empty)."""
        self._recorder.emit(notification, logged=True)
        return self._take()

    def note(self, text: str) -> str:
        """A yellow note line, as the CLI prints warnings."""
        self._recorder.note(text)
        return self._take()

    def rule(self, title: str) -> str:
        """A divider line, as the CLI marks a resumed thread."""
        self._recorder.rule(title)
        return self._take()


@app.command(name="venv-mounts")
def venv_mounts(
    venv: Annotated[list[Path], Parameter(help="Python venvs to mount (several are combined)")],
    /,
    *,
    format: Annotated[
        Literal["yaml", "paths"],
        Parameter(help='"yaml": a blackhole config with the mounts; "paths": one directory per line'),
    ] = "yaml",
) -> None:
    """Print the read-only mounts a sandbox needs to run python from VENV, as --mount-venv grants
    them: each venv, its interpreter (symlink targets and base prefix) and its editable installs."""
    try:
        roots = venvs_read_roots(venv)
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"not a usable venv: {exc}") from exc
    if format == "paths":
        print("\n".join(str(root) for root in roots))
    else:
        import yaml

        print(yaml.safe_dump({"mounts": {"paths": [f"ro:{root}" for root in roots]}}, sort_keys=False), end="")


def cli() -> None:
    app()


if __name__ == "__main__":
    cli()
