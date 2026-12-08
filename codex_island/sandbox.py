# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Confine one codex session to a folder tree.

This is the entire isolation story. A session is a directory::

    <root>/
      sandbox-config.yaml   read by the pre-sandboxed codex binary (its process cwd is <root>)
      codex_home/           CODEX_HOME: config.toml, rollouts, sqlite (never inside the workspace)
      workspace/            the agent's cwd; the only project folder it should write
        .agents/skills/     installed SKILL.md packages, discovered by codex by name + description
      home/  tmp/           HOME and TMPDIR for the agent's shell commands (tmp/ is a tmpfs mount)
      logs/                 harness-owned event logs; hidden from the sandbox by an empty tmpfs
      bwrap-shim/           only with gpu: the bwrap shim that passes GPUs into codex's sandbox

The codex process is started with cwd=<root> so the binary finds ``sandbox-config.yaml``,
while the thread's cwd is ``<root>/workspace`` so the agent cannot rewrite that file.
Codex's *own* sandbox is ``workspace-write`` by default, inside an outer sandbox or not.
``danger-full-access`` without an outer sandbox runs the agent's commands with the user's
full permissions, so ``open`` refuses it unless confirmed or explicitly allowed.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import secrets
import shutil
import stat
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import tomli_w
import yaml
from openai_codex import ApprovalMode, AsyncCodex, CodexConfig
from openai_codex.api import AsyncThread
from openai_codex.types import ReasoningEffort, ReasoningSummary, SandboxMode

from . import __version__
from .gpu import SHIM_DIR, gpu_selection_env, toolkit_path, visible_gpu_devices, write_shim
from .notifications import EVENTS_LOG, NotificationLog, watch_notifications
from .outer_sandbox import outer_sandbox_engine
from .skills import SkillSpec, install_skills, resolve_skills
from .stderr import STDERR_LOG, StderrLog, tap_stderr
from .venv import venv_read_roots

log = logging.getLogger(__name__)

PROVIDER = "codex-island"
#: What actually ran (sandbox mode, versions, invocation), in the session's ``logs/``.
SESSION_RECORD = "session.json"
#: Directories added to the agent's PATH, ahead of the system ones, when codex runs inside
#: the named outer sandbox engine (see outer_sandbox). The engine mounts them.
OUTER_SANDBOX_PATHS: dict[str, list[str]] = {"blackhole": ["/usr/tce/bin"]}
#: The system directories every PATH codex-island sets ends with.
_SYSTEM_PATH = ["/usr/bin", "/bin"]

#: ``load_session`` id that picks the most recently launched or resumed session.
LAST_SESSION = "last"


class SessionChanged(RuntimeError):
    """A session cannot be resumed: its binary, sandbox or config differs from its first launch."""


#: Logged (and shown by the CLI) when a gpu session starts with no GPU device visible.
NO_GPU_WARNING = (
    "--gpu is set, but no GPU device (/dev/kfd, /dev/dri/renderD*, /dev/nvidia*) is visible: not on "
    "this node or allocation, or not exposed by the outer sandbox; the agent's commands will have no GPU"
)


#: Logged (and shown by the CLI) when a mount the session grants contains the sessions directory.
EXPOSED_WARNING = "the outer sandbox mounts a directory inside the sessions directory"


class UnsandboxedRefused(RuntimeError):
    """``danger-full-access`` with no outer sandbox was neither allowed nor confirmed."""


#: Why ``danger-full-access`` outside an outer sandbox needs the user's consent.
UNSANDBOXED_WARNING = (
    "codex's sandbox is danger-full-access and no outer sandbox (such as blackhole) was detected: "
    "the agent's commands would run with your full user permissions, unconfined"
)


DEVELOPER_INSTRUCTIONS = """You work inside an isolated per-session workspace.
- Your working directory, $HOME and $TMPDIR are the only writable places; everything else is
  read-only or unreadable by design. A "permission denied" means out of bounds, not broken.
- Never use /tmp or /var/tmp for scratch files; use $TMPDIR.
- There is no network access and no package installation.
- When the requested deliverable exists, stop and summarize: key results and the file paths.
"""

SKILLS_INSTRUCTIONS = """
- Skills: `.agents/skills/` in your working directory contains skills you may consult when
  their description matches the task:
{skills_list}
"""
VENV_INSTRUCTIONS = """
- Python: `python` on your PATH is a read-only environment. You cannot install
  packages and there is no network access; do not try `pip install` or downloads.
"""


@dataclass(slots=True, kw_only=True)
class SessionSpec:
    """Everything needed to create a session."""

    codex_bin: Path
    sessions_dir: Path = Path(".sessions")  # Root dir. Each session gets <sessions_dir>/<id>/
    # Model provider (Responses API).
    base_url: str
    api_key_env: str  # The key is read from this environment variable
    query_params: dict[str, str] = field(default_factory=lambda: {"api-version": "preview"})
    model: str
    effort: ReasoningEffort = ReasoningEffort.medium
    reasoning_summary: str = "auto"  # auto, concise, detailed, none
    # Outer sandbox: what the confined process may touch besides the session tree.
    read_roots: list[Path] = field(default_factory=list)
    write_roots: list[Path] = field(default_factory=list)
    # Hosts (names or addresses) the outer sandbox may reach.
    allow_ips: list[str] = field(default_factory=list)
    sandbox_config_file: Path | None = None  # copy this yaml verbatim instead of generating one
    # Skills: SKILL.md files, skill directories, or directories of skills installed into
    # <workspace>/.agents/skills, where codex discovers them. user_skills / project_skills
    # also install everything found in skills.USER_SKILL_DIRS / PROJECT_SKILL_DIRS.
    skills: list[Path] = field(default_factory=list)
    user_skills: bool = False
    project_skills: bool = False
    # Python venv: mounted read-only with the symlinked/pip-editable-installed folders needed to exec its
    # interpreter and the source dirs of its editable installs, and its bin/ put first
    # on the agent's PATH.
    mount_venv: Path | None = None
    # Codex's own sandbox mode (config.toml's sandbox_mode). danger-full-access without an outer
    # sandbox needs the user's consent at every launch (see Session.open).
    codex_sandbox: SandboxMode = SandboxMode.workspace_write
    # GPU access for the agent's commands: a bwrap shim passes the GPU device nodes the outer
    # sandbox exposes into codex's own sandbox (see gpu.py).
    gpu: bool = False
    max_subagents: int = 4
    instructions: str = DEVELOPER_INSTRUCTIONS
    extra_config: dict[str, Any] = field(default_factory=dict)  # merged last into config.toml

    def __post_init__(self) -> None:
        self.effort = ReasoningEffort(self.effort)
        ReasoningSummary.model_validate(self.reasoning_summary)
        self.codex_sandbox = SandboxMode(self.codex_sandbox)


@dataclass(slots=True)
class Session:
    id: str
    spec: SessionSpec
    skills: list[SkillSpec] = field(default_factory=list)  # resolved + installed by materialize()
    venv_real: Path | None = None  # resolved mount_venv; set by materialize()
    venv_roots: list[Path] = field(default_factory=list)  # ro mounts needed to exec its python
    stderr_log: StderrLog | None = None  # logs/app-server.stderr.log; set by open()
    #: logs/events.jsonl, for the notifications codex sends outside turns; set by open()
    notification_log: NotificationLog | None = None
    sandbox_mode: SandboxMode | None = None  # codex's sandbox mode in effect; set by open()
    outer_sandbox: str | None = None  # the outer sandbox engine found by open(), if any
    #: With gpu: the PATH, toolkit homes and GPU selection variables of the launch (codex-island's
    #: environment plus open()'s env), set by open(); empty means os.environ. Never recorded.
    gpu_environ: dict[str, str] = field(default_factory=dict)
    gpu_devices: list[str] = field(default_factory=list)  # GPU nodes visible at launch; set by open()
    #: The codex-island command line that created the session (set by the CLI); None when
    #: a library (not the CLI) opens it. Recorded in logs/session.json.
    invocation: list[str] | None = None
    thread_id: str | None = None  # the codex thread; set by open(), restored by load_session()
    #: logs/session.json as of the first launch. Set once a thread exists (by open() or
    #: load_session()); from then on open() resumes that thread instead of starting one.
    _record: dict[str, Any] | None = None

    @property
    def resuming(self) -> bool:
        return self._record is not None

    @property
    def root(self) -> Path:
        return (self.spec.sessions_dir / self.id).resolve()

    @property
    def codex_home(self) -> Path:
        return self.root / "codex_home"

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def tmp(self) -> Path:
        return self.root / "tmp"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def sandbox_config(self) -> Path:
        return self.root / "sandbox-config.yaml"

    @property
    def bwrap_shim(self) -> Path:
        return self.root / SHIM_DIR / "bwrap"

    @property
    def skills_dir(self) -> Path:
        return self.workspace / ".agents" / "skills"

    # -- what codex sees -----------------------------------------------------------------
    def codex_toml(self) -> dict[str, Any]:
        s = self.spec
        provider: dict[str, Any] = {
            "name": PROVIDER,
            "base_url": s.base_url,
            "env_key": s.api_key_env,
            "wire_api": "responses",
        }
        if s.query_params:
            provider["query_params"] = dict(s.query_params)
        config: dict[str, Any] = {
            "model": s.model,
            "model_provider": PROVIDER,
            "model_reasoning_effort": s.effort.value,
            "model_reasoning_summary": s.reasoning_summary,
            "approval_policy": "never",  # never re-run a failed command outside the sandbox
            "web_search": "disabled",
            "check_for_update_on_startup": False,
            "analytics": {"enabled": False},
            "feedback": {"enabled": False},
            "features": {
                "multi_agent": True,
                "memories": False,  # TODO: Figure out if we can enable memories
                # No start-up sync of Codex's curated plugins: codex-island does not use them.
                # `-c features.plugins=true` turns it back on.
                "plugins": False,
            },
            "agents": {"max_concurrent_threads_per_session": s.max_subagents},
            "model_providers": {PROVIDER: provider},
            "projects": {str(self.workspace): {"trust_level": "trusted"}},
            "shell_environment_policy": {
                "inherit": "core",
                "exclude": [s.api_key_env, "*KEY*", "*TOKEN*", "*SECRET*"],
                "set": {
                    "HOME": str(self.home),
                    "TMPDIR": str(self.tmp),
                    "PYTHONDONTWRITEBYTECODE": "1",
                },
            },
        }
        path = self.agent_path()
        if path is not None:
            config["shell_environment_policy"]["set"]["PATH"] = path
        if self.venv_real is not None:
            config["shell_environment_policy"]["set"].update(
                {
                    "VIRTUAL_ENV": str(self.venv_real),
                    "PYTHONNOUSERSITE": "1",  # never leak ~/.local site-packages into the venv
                    "PIP_NO_INDEX": "1",  # make an attempted pip install fail fast, not hang on no network
                }
            )
        config["sandbox_mode"] = s.codex_sandbox.value
        config = deep_merge(config, s.extra_config)
        if s.gpu and path is not None:  # the shim stays in front of an explicit PATH too
            config["shell_environment_policy"]["set"]["PATH"] = path
        return config

    def agent_path(self) -> str | None:
        """The PATH codex-island gives the agent's shell, or None to inherit codex's.

        With ``gpu``, the bwrap shim's directory comes first: codex looks ``bwrap`` up on this
        PATH (the shell's, not the app-server's), so without it the shim is never run. Then
        the mounted venv's ``bin``; with ``gpu``, the launch's GPU toolkit directories
        (``gpu.toolkit_path``: rocminfo, rocm-smi, nvidia-smi, ...); any directories the
        detected outer sandbox provides (``OUTER_SANDBOX_PATHS``); and the system ones. An
        explicit ``shell_environment_policy.set.PATH`` in ``extra_config`` is the caller's and
        wins, except that the shim is still put in front of it.
        """
        shim = [str(self.bwrap_shim.parent)] if self.spec.gpu else []
        explicit = _explicit_path(self.spec.extra_config)
        if explicit is not None:
            return ":".join([*shim, str(explicit)]) if shim else None
        venv = [str(self.venv_real / "bin")] if self.venv_real is not None else []
        tools = toolkit_path(self.gpu_environ or os.environ) if self.spec.gpu else []
        outer = OUTER_SANDBOX_PATHS.get(self.outer_sandbox or "", [])
        if not shim and not venv and not outer:
            return None  # nothing to add: codex's inherited PATH stands
        return ":".join(dict.fromkeys([*shim, *venv, *tools, *outer, *_SYSTEM_PATH]))

    def sandbox_yaml(self) -> dict[str, Any]:
        """The outer sandbox policy: ``mounts.paths`` entries prefixed ``ro:``, ``rw:`` or ``tmpfs:``,
        and ``network.allow_ips`` when the spec lists hosts.

        Only what is listed is visible. ``tmp/`` is a fresh tmpfs at every launch, so scratch
        files never reach the session tree. The session root itself is not mounted, and blackhole
        masks this yaml with /dev/null. ``logs/`` gets an empty tmpfs as well: codex-island writes
        the logs from outside.

        When a mount contains the sessions directory (an editable install's source tree under
        ``mount_venv``, a broad ``read_roots`` entry; see ``containing_mounts``), an empty tmpfs is
        mounted over the sessions directory right after it, and this session's own mounts after
        that, so no other session is visible. Blackhole mounts in this order (a later mount covers
        an earlier one at or under its path), which the order of the list relies on.
        """
        s = self.spec
        sessions = s.sessions_dir.resolve()
        codex_dir = Path(os.path.realpath(s.codex_bin)).parent
        venv_ro = [self.venv_real, *self.venv_roots] if self.venv_real is not None else []
        shim = [self.bwrap_shim.parent] if s.gpu else []
        ro = list(dict.fromkeys([codex_dir, *shim, *venv_ro, *(p.resolve() for p in s.read_roots)]))
        rw = list(dict.fromkeys([self.codex_home, self.workspace, self.home, *(p.resolve() for p in s.write_roots)]))
        # Everything outside the sessions directory first, then (if needed) the mask over it,
        # then what lies inside it, so the mask covers the former and never the latter.
        inside = lambda p: p.is_relative_to(sessions)  # noqa: E731
        paths = [f"ro:{p}" for p in ro if not inside(p)] + [f"rw:{p}" for p in rw if not inside(p)]
        if self.containing_mounts():
            paths.append(f"tmpfs:{sessions}")
        paths += [f"ro:{p}" for p in ro if inside(p)] + [f"rw:{p}" for p in rw if inside(p)]
        policy: dict[str, Any] = {"mounts": {"paths": [*paths, f"tmpfs:{self.tmp}", f"tmpfs:{self.logs}"]}}
        if s.allow_ips:  # absent otherwise, so a session without hosts is unchanged
            policy["network"] = {"allow_ips": list(dict.fromkeys(s.allow_ips))}
        return policy

    def _granted_roots(self) -> list[Path]:
        """The mounts the generated policy grants besides the session's own directories."""
        s = self.spec
        venv_ro = [self.venv_real, *self.venv_roots] if self.venv_real is not None else []
        roots = [Path(os.path.realpath(s.codex_bin)).parent, *venv_ro, *s.read_roots, *s.write_roots]
        return list(dict.fromkeys(Path(p).resolve() for p in roots))

    def containing_mounts(self) -> list[Path]:
        """The granted mounts that contain the sessions directory. ``sandbox_yaml`` masks the
        sessions directory with an empty tmpfs when there are any, so they show no session."""
        sessions = self.spec.sessions_dir.resolve()
        return [root for root in self._granted_roots() if sessions.is_relative_to(root)]

    def exposed_by(self) -> list[Path]:
        """The granted mounts inside the sessions directory but outside this session, such as an
        ``read_roots`` entry naming another session: an explicit request the mask cannot undo, so
        the sandbox sees what they hold. Empty for a verbatim ``sandbox_config_file``, whose
        mounts codex-island does not know."""
        if self.spec.sandbox_config_file:
            return []
        sessions = self.spec.sessions_dir.resolve()
        return [
            root
            for root in self._granted_roots()
            if root.is_relative_to(sessions) and root != sessions and not root.is_relative_to(self.root)
        ]

    def developer_instructions(self) -> str:
        instructions = self.spec.instructions
        if self.skills:
            skills_list = "\n".join(f"  - `{s.name}`: {s.description}" for s in self.skills)
            instructions += SKILLS_INSTRUCTIONS.format(skills_list=skills_list)
        if self.venv_real:
            instructions += VENV_INSTRUCTIONS
        return instructions

    def codex_config(self, env: dict[str, str] | None = None) -> CodexConfig:
        base = {
            "CODEX_HOME": str(self.codex_home),
            "HOME": str(self.home),
            "TMPDIR": str(self.tmp),
            "RUST_LOG": "warn",
            # Sandbox wrappers (codex-sandbox) mount their working directory read-write, by default
            # $PWD: the session root here, which would expose logs/ and override every read-only
            # or tmpfs mount under it. Point them at the workspace, already read-write.
            "SANDBOX_WORKDIR": str(self.workspace),
        }
        if self.spec.gpu:  # also first on the app-server's own PATH, for codex versions that use it
            inherited = (env or {}).get("PATH") or os.environ.get("PATH") or ":".join(_SYSTEM_PATH)
            base["PATH"] = f"{self.bwrap_shim.parent}:{inherited}"
        return CodexConfig(
            codex_bin=str(self.spec.codex_bin),
            cwd=str(self.root),
            env={**(env or {}), **base},
            client_name="codex-island",
        )

    # -- lifecycle -----------------------------------------------------------------------
    def materialize(self) -> Session:
        if self.spec.sandbox_config_file and self.spec.allow_ips:
            raise ValueError(
                "allow_ips cannot be combined with sandbox_config_file, which is copied "
                "verbatim; add the hosts to that file's network.allow_ips instead"
            )
        if self.spec.sandbox_config_file and self.spec.gpu:
            raise ValueError(
                "gpu cannot be combined with sandbox_config_file, which is copied verbatim "
                "and cannot know the session's bwrap shim path; the generated policy mounts it"
            )
        self.skills = resolve_skills(self.spec.skills, user=self.spec.user_skills, project=self.spec.project_skills)
        if self.spec.mount_venv is not None:  # a bad venv fails here, before anything is created
            self.venv_real, *self.venv_roots = venv_read_roots(self.spec.mount_venv)
        self.root.mkdir(parents=True, exist_ok=False)
        os.chmod(self.root, 0o700)
        for d in (self.codex_home, self.workspace, self.home, self.tmp, self.logs):
            d.mkdir()
        install_skills(self.skills, self.skills_dir)
        if self.spec.gpu:
            write_shim(self.bwrap_shim.parent)
        self._write_config()
        if self.spec.sandbox_config_file:
            shutil.copyfile(self.spec.sandbox_config_file, self.sandbox_config)
        else:
            self.sandbox_config.write_text(
                "# generated by codex-island; do not edit while the session runs\n"
                + yaml.safe_dump(self.sandbox_yaml(), sort_keys=False)
            )
        return self

    async def open(
        self,
        env: dict[str, str] | None = None,
        *,
        on_stderr: Callable[[str], None] | None = None,
        on_notification: Callable[[Any], None] | None = None,
        allow_unsandboxed: bool = False,
        confirm_unsandboxed: Callable[[str], bool] | None = None,
    ) -> tuple[AsyncCodex, AsyncThread]:
        """Start the app-server (sandboxed by the binary itself) and one thread in the workspace.

        A new session starts a thread. A session from ``load_session`` (or one already
        opened) resumes its thread instead, under the binary, sandbox and ``config.toml``
        of its first launch.``SessionChanged`` is raised if any of them differs.

        ``env`` is added to the app-server's environment only: a
        server hosting several users passes each user's API key and MCP tokens here so
        sessions never see each other's credentials. The session's own CODEX_HOME, HOME and
        TMPDIR always win over anything in ``env``.

        Everything the app-server writes to stderr is appended to
        ``logs/app-server.stderr.log``. ``on_stderr`` also receives each line, on a background
        thread (see ``stderr.tap_stderr``).

        Notifications codex sends outside any turn, such as each MCP server's start-up
        status, are appended to ``logs/events.jsonl`` and passed to ``on_notification``,
        also on a background thread (see ``notifications.watch_notifications``). A turn's
        own notifications come from its stream (see ``turn.Turn``).

        ``danger-full-access`` with no outer sandbox detected (checked at every launch,
        resumes included, before any thread starts) raises ``UnsandboxedRefused`` unless
        ``allow_unsandboxed`` is set or ``confirm_unsandboxed(UNSANDBOXED_WARNING)`` returns True.

        With ``gpu``, the agent's commands also get the launch's GPU selection variables
        (``ROCR_VISIBLE_DEVICES``, ``CUDA_VISIBLE_DEVICES``, ...; from ``env``, else this
        process) and GPU toolkit directories on PATH, applied per launch and never written to
        ``config.toml``, so a resume under a new allocation gets that allocation's GPUs. A warning
        is logged when no GPU device is visible (``gpu_devices`` lists those found).

        A warning is also logged when a mount lies inside another session (``exposed_by``).

        Call ``close_logs`` after closing codex.
        """
        if not (env or {}).get(self.spec.api_key_env) and not os.environ.get(self.spec.api_key_env):
            raise RuntimeError(f"model API key missing: export {self.spec.api_key_env}")
        if self.resuming:
            self.verify()
        if self.spec.gpu:
            self._check_gpus(env)
        exposed = self.exposed_by()
        if exposed:
            log.warning("%s: %s; the agent can read them", EXPOSED_WARNING, ", ".join(map(str, exposed)))
        codex = AsyncCodex(config=self.codex_config(env))
        await codex.__aenter__()
        # From here on, any failure must stop the app-server and close the log.
        try:
            self.close_logs()  # an earlier open()'s logs, if any
            stderr_log = self.stderr_log = StderrLog(self.logs / STDERR_LOG)
            notification_log = self.notification_log = NotificationLog(self.logs / EVENTS_LOG)

            def on_line(line: str) -> None:
                try:
                    stderr_log(line)
                finally:  # the caller still sees the line if the file write fails
                    if on_stderr is not None:
                        on_stderr(line)

            tap_stderr(codex, on_line)

            def on_event(notification: Any) -> None:
                try:
                    notification_log(notification)
                finally:  # the caller still sees it if the file write fails
                    if on_notification is not None:
                        on_notification(notification)

            watch_notifications(codex, on_event)  # before the thread starts its MCP servers
            if self.resuming:
                assert self.thread_id is not None
                # No model, provider, instructions or config overrides: codex takes them
                # from the unchanged config.toml and the thread's own history.
                thread = await codex.thread_resume(
                    self.thread_id,
                    approval_mode=ApprovalMode.deny_all,
                    cwd=str(self.workspace),
                    **self._thread_settings(codex, allow_unsandboxed, confirm_unsandboxed),
                )
            else:
                thread = await codex.thread_start(
                    approval_mode=ApprovalMode.deny_all,
                    cwd=str(self.workspace),
                    model=self.spec.model,
                    model_provider=PROVIDER,
                    developer_instructions=self.developer_instructions(),
                    **self._thread_settings(codex, allow_unsandboxed, confirm_unsandboxed),
                )
            self.thread_id = thread.id
            self._record_launch(codex)
        except BaseException:
            await codex.close()
            self.close_logs()
            raise
        return codex, thread

    def _check_gpus(self, env: dict[str, str] | None) -> None:
        """Take the launch's GPU environment and warn when no GPU device is visible.

        codex-island and the app-server share the outer sandbox's /dev, so a GPU missing here
        is missing for the agent too: not on this node or allocation, or not exposed by the sandbox.
        """
        merged = {**os.environ, **(env or {})}
        keep = {"PATH", "ROCM_PATH", "ROCM_HOME", "HIP_PATH", "CUDA_HOME", "CUDA_PATH"}
        self.gpu_environ = {k: v for k, v in merged.items() if k in keep} | gpu_selection_env(merged)
        self.gpu_devices = visible_gpu_devices()
        if not self.gpu_devices:
            log.warning(NO_GPU_WARNING)
        else:
            log.info("--gpu: devices %s", ", ".join(self.gpu_devices))

    def launch_overrides(self) -> dict[str, Any]:
        """The config codex-island applies per launch on top of ``config.toml`` (thread start
        and resume): the agent's PATH when it depends on the launch (an outer sandbox's
        directories, or the GPU shim and toolkits), and the GPU selection variables."""
        env: dict[str, str] = {}
        if OUTER_SANDBOX_PATHS.get(self.outer_sandbox or "") or self.spec.gpu:
            path = self.agent_path()
            if path is not None:
                env["PATH"] = path
        if self.spec.gpu:
            env.update(gpu_selection_env(self.gpu_environ or os.environ))
        return {"shell_environment_policy": {"set": env}} if env else {}

    def _thread_settings(
        self,
        codex: AsyncCodex,
        allow_unsandboxed: bool = False,
        confirm_unsandboxed: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        """Settle what depends on the outer sandbox; the thread arguments that apply it.

        Runs after the handshake, when a wrapper has exec'd its engine (see outer_sandbox).
        The per-launch overrides (``launch_overrides``): the agent's PATH, which depends on
        the engine and with ``gpu`` on the launch's toolkits, and the GPU selection variables.
        The engine is recorded at the first launch. A resume re-detects it only to refuse a
        different one. ``danger-full-access`` without an engine needs consent
        (see ``open``); the mode itself is in ``config.toml``.
        """
        engine = outer_sandbox_engine(codex)
        if self.resuming:
            if engine != self.outer_sandbox:
                raise SessionChanged(
                    f"session {self.id} ran in outer sandbox {self.outer_sandbox or 'none'}, "
                    f"but this process runs in {engine or 'none'}; the sandbox cannot change on resume"
                )
        else:
            self.outer_sandbox = engine
            self.sandbox_mode = self.spec.codex_sandbox
            log.info("codex sandbox: %s (outer sandbox: %s)", self.sandbox_mode.value, engine or "none")
        if self.sandbox_mode is SandboxMode.danger_full_access and engine is None:
            if not allow_unsandboxed and not (confirm_unsandboxed and confirm_unsandboxed(UNSANDBOXED_WARNING)):
                raise UnsandboxedRefused(
                    f"{UNSANDBOXED_WARNING}; refusing to start (confirm, or pass --dangerously-allow-unsandboxed)"
                )
            log.warning("%s; running anyway", UNSANDBOXED_WARNING)
        overrides = self.launch_overrides()
        return {"config": overrides} if overrides else {}

    def _write_config(self) -> None:
        """Write ``codex_home/config.toml``; at launch again, with the PATH of the detected engine.

        Only before a thread exists: a resumed session's config is never rewritten.
        """
        assert not self.resuming, "config.toml is fixed once the session has launched"
        (self.codex_home / "config.toml").write_text(tomli_w.dumps(self.codex_toml()))

    def _digests(self) -> dict[str, str]:
        """sha256 of everything that fixes the session's confinement; checked on resume."""
        return {name: _sha256(path) for name, path in self._confining_files().items()}

    def _confining_files(self) -> dict[str, Path]:
        files = {
            "config.toml": self.codex_home / "config.toml",
            "sandbox-config.yaml": self.sandbox_config,
            "codex_bin": self.spec.codex_bin,
        }
        if self.spec.gpu:
            files["bwrap_shim"] = self.bwrap_shim
        return files

    def verify(self) -> None:
        """Raise ``SessionChanged`` unless the binary, sandbox policy, config.toml and any bwrap shim are
        byte-identical to the first launch. ``codex_home/`` is writable by the agent, so
        the digests (kept in ``logs/``, which the agent cannot reach) are the check."""
        assert self._record is not None, "only a launched session can be verified"
        recorded = self._record["digests"]
        for name, path in self._confining_files().items():
            try:
                same = recorded.get(name) == _sha256(path)
            except OSError as exc:
                raise SessionChanged(
                    f"session {self.id}: cannot read {path} ({exc.strerror}); refusing to resume"
                ) from exc
            if not same:
                raise SessionChanged(
                    f"session {self.id}: {path} changed since the session launched; refusing to resume"
                )

    def _record_launch(self, codex: AsyncCodex) -> None:
        """Record what actually ran in ``logs/session.json``.

        First launch: config.toml gets the detected engine's PATH and is made read-only;
        the record holds the launch details, the thread id, the spec and the digests that
        a resume checks. Codex has already read its config, so both are records only;
        rerunning from them reproduces the session. A resume appends one ``resumes`` entry
        and touches nothing else.
        """
        # Older app-servers send no serverInfo; the SDK then rebuilds it from the userAgent,
        # leaving noise after the version number - keep the first token (as the CLI banner does).
        info = getattr(getattr(codex, "metadata", None), "serverInfo", None)
        version = (getattr(info, "version", None) or "").split()
        codex_version = version[0] if version else None
        if self._record is not None:
            record = dict(self._record)
            record["resumes"] = [
                *record.get("resumes", []),
                {
                    "time": datetime.now(UTC).isoformat(timespec="seconds"),
                    "invocation": self.invocation,
                    "codex_version": codex_version,
                    "effort": self.spec.effort.value,
                    **({"gpu_devices": self.gpu_devices} if self.spec.gpu else {}),
                },
            ]
        else:
            self._write_config()
            config_toml = self.codex_home / "config.toml"
            config_toml.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # 0o444: never edited again
            record = {
                "session": self.id,
                "thread_id": self.thread_id,
                "invocation": self.invocation,
                "codex_command": [str(self.spec.codex_bin), "app-server", "--listen", "stdio://"],
                "codex_version": codex_version,
                "codex_island_version": __version__,
                "model": self.spec.model,
                "effort": self.spec.effort.value,
                "base_url": self.spec.base_url,
                "codex_sandbox": self.spec.codex_sandbox.value,
                "sandbox_mode": self.sandbox_mode.value if self.sandbox_mode else None,
                "outer_sandbox": self.outer_sandbox,
                "mount_venv": str(self.venv_real) if self.venv_real else None,
                "gpu": self.spec.gpu,
                "gpu_devices": self.gpu_devices if self.spec.gpu else None,
                "spec": spec_to_json(self.spec),
                "digests": self._digests(),
            }
        (self.logs / SESSION_RECORD).write_text(json.dumps(record, indent=2) + "\n")
        self._record = record

    def close_stderr_log(self) -> None:
        """Close ``logs/app-server.stderr.log``; lines arriving later are dropped."""
        if self.stderr_log is not None:
            self.stderr_log.close()

    def close_logs(self) -> None:
        """Close the logs ``open()`` writes from background threads: the app-server's
        stderr and the notifications sent outside turns. Later arrivals are dropped."""
        self.close_stderr_log()
        if self.notification_log is not None:
            self.notification_log.close()

    def destroy(self) -> None:
        self.close_logs()
        shutil.rmtree(self.root, ignore_errors=True)


def new_session(spec: SessionSpec) -> Session:
    """Create ``<sessions_dir>/<session id>`` with config and sandbox policy written; nothing is started."""
    return Session("sess_" + secrets.token_hex(6), spec).materialize()


def load_session(sessions_dir: Path, session_id: str) -> Session:
    """Reload a launched session so that ``open()`` resumes its codex thread.

    ``session_id`` is a ``sess_...`` id or ``"last"`` for the most recently launched or
    resumed session in ``sessions_dir``. Nothing on disk is changed: the binary, sandbox
    policy and ``config.toml`` stay those of the first launch.
    """
    sessions_dir = Path(sessions_dir)
    if session_id == LAST_SESSION:
        records = [p for p in sessions_dir.glob(f"*/logs/{SESSION_RECORD}") if p.is_file()]
        if not records:
            raise FileNotFoundError(f"no launched sessions in {sessions_dir}")
        session_id = max(records, key=lambda p: p.stat().st_mtime).parent.parent.name
    record_path = sessions_dir / session_id / "logs" / SESSION_RECORD
    if not record_path.is_file():
        raise FileNotFoundError(
            f"no launched session {session_id!r} in {sessions_dir} (sessions run with --rm are gone)"
        )
    record = json.loads(record_path.read_text())
    missing = [key for key in ("thread_id", "spec", "digests") if not record.get(key)]
    if missing:
        raise SessionChanged(
            f"session {session_id} predates resume support (no {', '.join(missing)} recorded); it cannot be resumed"
        )
    spec = spec_from_json(record["spec"])
    spec.sessions_dir = sessions_dir  # the session may have been found under a different relative path
    session = Session(
        session_id,
        spec,
        venv_real=Path(record["mount_venv"]) if record.get("mount_venv") else None,
        sandbox_mode=SandboxMode(record["sandbox_mode"]) if record.get("sandbox_mode") else None,
        outer_sandbox=record.get("outer_sandbox"),
        thread_id=record["thread_id"],
        _record=record,
    )
    session.verify()
    return session


def spec_to_json(spec: SessionSpec) -> dict[str, Any]:
    """``spec`` as JSON-safe values (Paths as strings); ``spec_from_json`` inverts it."""

    def plain(value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, list):
            return [plain(v) for v in value]
        return value

    return {f.name: plain(getattr(spec, f.name)) for f in dataclasses.fields(SessionSpec)}


def spec_from_json(data: dict[str, Any]) -> SessionSpec:
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(SessionSpec):
        if f.name not in data:
            continue  # a field added since the session launched keeps its default
        value = data[f.name]
        if "Path" in str(f.type) and value is not None:  # annotations are strings here
            value = [Path(v) for v in value] if isinstance(value, list) else Path(value)
        kwargs[f.name] = value
    return SessionSpec(**kwargs)


def _explicit_path(extra_config: dict[str, Any]) -> Any:
    """``shell_environment_policy.set.PATH`` as the caller set it in ``extra_config``, if at all."""
    policy = extra_config.get("shell_environment_policy") or {}
    return (policy.get("set") or {}).get("PATH")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_override(item: str) -> dict[str, Any]:
    """``a.b=value`` (TOML value, bare strings allowed) -> nested dict, like ``codex -c``."""
    key, sep, raw = item.partition("=")
    if not sep or not key:
        raise ValueError(f"expected key=value, got {item!r}")
    try:
        value = tomllib.loads(f"v = {raw}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw
    out: dict[str, Any] = value
    for part in reversed(key.split(".")):
        out = {part: out}
    return out


def deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
