# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""Resuming a session: same thread, same binary, same sandbox, config.toml untouched."""

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai_codex.types import ReasoningEffort, SandboxMode

from codex_island import sandbox
from codex_island.cli import _resume_conflicts
from codex_island.sandbox import (
    SessionChanged,
    SessionSpec,
    load_session,
    new_session,
    spec_from_json,
    spec_to_json,
)

KEY = {"CODEX_ISLAND_TEST_KEY": "secret"}


def fake_codex(calls):
    """A FakeCodex recording every thread_start / thread_resume call in ``calls``."""

    class FakeCodex:
        def __init__(self, config):
            self.closed = False

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            calls.append(("start", kwargs))
            return SimpleNamespace(id="thr_1")

        async def thread_resume(self, thread_id, **kwargs):
            calls.append(("resume", {"thread_id": thread_id, **kwargs}))
            return SimpleNamespace(id=thread_id)

        async def close(self):
            calls.append(("close", {}))

    return FakeCodex


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """``launch(engine=..., **spec)``: a new session opened once inside outer sandbox ``engine``."""
    calls: list = []
    monkeypatch.setattr(sandbox, "AsyncCodex", fake_codex(calls))
    sessions = tmp_path / "sessions"
    codex_bin = tmp_path / "codex"
    codex_bin.write_text("#!/bin/sh\n")

    async def _launch(engine=None, **spec_kw):
        monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: engine)
        spec = SessionSpec(
            **{
                "codex_bin": codex_bin,
                "sessions_dir": sessions,
                "api_key_env": "CODEX_ISLAND_TEST_KEY",
                "base_url": "https://my.base.url/v1",
                "model": "test-model",
            }
            | spec_kw
        )
        session = new_session(spec)
        session.invocation = ["codex-island", "hello"]
        await session.open(env=KEY)
        session.close_stderr_log()
        return session

    _launch.calls = calls
    _launch.sessions = sessions
    _launch.engine = lambda engine: monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: engine)
    return _launch


def record(session):
    return json.loads((session.logs / "session.json").read_text())


async def test_first_launch_records_thread_spec_and_digests(launch):
    session = await launch()

    rec = record(session)
    assert rec["thread_id"] == session.thread_id == "thr_1"
    assert spec_from_json(rec["spec"]) == session.spec
    assert set(rec["digests"]) == {"config.toml", "sandbox-config.yaml", "codex_bin"}
    assert stat.S_IMODE((session.codex_home / "config.toml").stat().st_mode) == 0o444


def test_spec_round_trips(tmp_path):
    spec = SessionSpec(
        codex_bin=tmp_path / "codex",
        read_roots=[tmp_path / "a"],
        mount_venv=tmp_path / "venv",
        allow_ips=["tunnel.example"],
        extra_config={"mcp_servers": {"example": {"command": "example-mcp"}}},
        query_params={"k": "v"},
        base_url="https://my.base.url/v1",
        api_key_env="API_KEY",
        model="test-model",
    )
    data = json.loads(json.dumps(spec_to_json(spec)))
    assert spec_from_json(data) == spec
    assert (data["codex_sandbox"], data["effort"]) == (
        "workspace-write",
        "medium",
    )  # enums as codex spells them
    assert spec_from_json(data).effort is ReasoningEffort.medium  # and back to the SDK's enum


def test_specs_saved_with_plain_strings_still_load(tmp_path):
    data = spec_to_json(
        SessionSpec(
            codex_bin=tmp_path / "codex",
            base_url="https://my.base.url/v1",
            api_key_env="API_KEY",
            model="test-model",
        )
    )
    data.update(codex_sandbox="read-only", effort="high")
    loaded = spec_from_json(data)
    assert (loaded.codex_sandbox, loaded.effort) == (SandboxMode.read_only, ReasoningEffort.high)


async def test_resume_continues_the_thread_without_overrides(launch):
    first = await launch(engine="blackhole", codex_sandbox="danger-full-access")
    launch.calls.clear()

    resumed = load_session(launch.sessions, first.id)
    _, thread = await resumed.open(env=KEY)

    kinds = [kind for kind, _ in launch.calls]
    assert kinds == ["resume"]
    ((_, kwargs),) = launch.calls
    assert kwargs["thread_id"] == thread.id == "thr_1"
    assert kwargs["cwd"] == str(first.workspace)
    assert "sandbox" not in kwargs  # config.toml holds the mode
    # Only the PATH the engine adds, which config.toml (written before detection) cannot hold.
    assert kwargs["config"] == {"shell_environment_policy": {"set": {"PATH": "/usr/tce/bin:/usr/bin:/bin"}}}
    for override in ("model", "model_provider", "developer_instructions", "base_instructions"):
        assert override not in kwargs


async def test_resume_never_writes_config_toml(launch):
    first = await launch()
    config_toml = first.codex_home / "config.toml"
    before = (config_toml.read_bytes(), config_toml.stat().st_mtime_ns)

    resumed = load_session(launch.sessions, first.id)
    await resumed.open(env=KEY)
    await resumed.open(env=KEY)  # a second open of the same object resumes too

    assert (config_toml.read_bytes(), config_toml.stat().st_mtime_ns) == before


async def test_resume_keeps_the_record_and_appends_an_entry(launch):
    first = await launch()
    original = record(first)

    resumed = load_session(launch.sessions, first.id)
    resumed.invocation = ["codex-island", "--resume", first.id, "more"]
    await resumed.open(env=KEY)
    library = load_session(launch.sessions, first.id)  # no invocation: a library resume
    await library.open(env=KEY)

    rec = record(first)
    resumes = rec.pop("resumes")
    assert rec == original
    assert [r["invocation"] for r in resumes] == [
        ["codex-island", "--resume", first.id, "more"],
        None,
    ]


async def test_opening_a_launched_session_again_resumes(launch):
    session = await launch()
    launch.calls.clear()

    await session.open(env=KEY)

    assert [kind for kind, _ in launch.calls] == ["resume"]


@pytest.mark.parametrize("target", ["config.toml", "sandbox-config.yaml", "codex_bin"])
async def test_any_change_refuses_the_resume(launch, target):
    first = await launch()
    path = {
        "config.toml": first.codex_home / "config.toml",
        "sandbox-config.yaml": first.sandbox_config,
        "codex_bin": first.spec.codex_bin,
    }[target]
    os.chmod(path, 0o644)
    path.write_text(path.read_text() + "\n# edited\n")

    with pytest.raises(SessionChanged, match="changed since the session launched"):
        load_session(launch.sessions, first.id)


async def test_a_missing_binary_refuses_the_resume(launch):
    first = await launch()
    first.spec.codex_bin.unlink()

    with pytest.raises(SessionChanged, match="cannot read"):
        load_session(launch.sessions, first.id)


async def test_a_change_after_loading_is_caught_by_open(launch):
    first = await launch()
    resumed = load_session(launch.sessions, first.id)
    os.chmod(first.codex_home / "config.toml", 0o644)
    (first.codex_home / "config.toml").write_text("model = 'other'\n")

    with pytest.raises(SessionChanged):
        await resumed.open(env=KEY)


@pytest.mark.parametrize("codex_sandbox", ["read-only", "workspace-write"])
@pytest.mark.parametrize("before, after", [("blackhole", None), (None, "blackhole")])
async def test_a_different_outer_sandbox_refuses_the_resume(launch, codex_sandbox, before, after):
    first = await launch(engine=before, codex_sandbox=codex_sandbox)
    assert record(first)["outer_sandbox"] == before  # recorded in every mode
    original = (first.logs / "session.json").read_text()
    launch.calls.clear()
    launch.engine(after)

    resumed = load_session(launch.sessions, first.id)
    with pytest.raises(SessionChanged, match="sandbox cannot change"):
        await resumed.open(env=KEY)

    assert [kind for kind, _ in launch.calls] == ["close"]
    assert (first.logs / "session.json").read_text() == original


async def test_an_explicit_mode_resumes_without_a_thread_sandbox(launch):
    first = await launch(engine="blackhole", codex_sandbox="workspace-write")
    launch.calls.clear()

    await load_session(launch.sessions, first.id).open(env=KEY)

    ((_, kwargs),) = launch.calls
    assert "sandbox" not in kwargs  # config.toml already holds the mode


async def test_last_picks_the_most_recent_session(launch):
    older = await launch()
    newer = await launch()
    os.utime(older.logs / "session.json", (1, 1))

    assert load_session(launch.sessions, "last").id == newer.id


async def test_a_resume_makes_the_session_the_last_one(launch):
    older = await launch()
    newer = await launch()
    os.utime(newer.logs / "session.json", (1, 1))
    await load_session(launch.sessions, older.id).open(env=KEY)

    assert load_session(launch.sessions, "last").id == older.id


def test_missing_sessions_are_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no launched sessions"):
        load_session(tmp_path, "last")
    with pytest.raises(FileNotFoundError, match="--rm"):
        load_session(tmp_path, "sess_000000000000")


async def test_a_session_from_before_resume_support_is_refused(launch):
    first = await launch()
    rec = record(first)
    for key in ("thread_id", "spec", "digests"):
        rec.pop(key)
    (first.logs / "session.json").write_text(json.dumps(rec))

    with pytest.raises(SessionChanged, match="predates resume support"):
        load_session(launch.sessions, first.id)


def test_resume_refuses_options_that_shape_the_session():
    given = dict(
        prompt="go",
        codex_bin=Path("/other/codex"),
        model="other",
        config=["model=x"],
        skill=[Path("s")],
        mount_venv=Path("venv"),
        codex_sandbox="read-only",
        allow_read=[],
        user_skills=False,
        effort="high",
        image=[Path("a.png")],
        timeout=5.0,
        json_=True,
        verbose=True,
        rm=True,
        resume="last",
        sessions_dir=Path("elsewhere"),
    )
    assert _resume_conflicts(given) == [
        "--codex-bin",
        "--model",
        "--config",
        "--skill",
        "--mount-venv",
        "--codex-sandbox",
    ]


def test_resume_without_options_has_no_conflicts(tmp_path, monkeypatch):
    """Through the real CLI: absent list options reach main() as None and are recorded as []."""
    from codex_island import cli

    seen = {}
    monkeypatch.setattr(cli, "_resume_conflicts", lambda given: seen.setdefault("c", _resume_conflicts(given)))
    monkeypatch.setattr(cli, "load_session", lambda d, s: (_ for _ in ()).throw(FileNotFoundError("stop")))
    with pytest.raises(SystemExit, match="stop"):
        cli.app(["--resume", "sess_x", "--sessions-dir", str(tmp_path)])

    assert seen["c"] == []


def test_resume_refuses_new_network_hosts():
    """The allowlist is part of the sandbox, which a resume never changes."""
    given = dict(prompt="go", resume="last", allow_ip=["tunnel.example"])
    assert _resume_conflicts(given) == ["--allow-ip"]


def test_resume_allows_per_turn_options():
    given = dict(
        prompt="go",
        effort="high",
        image=[Path("a.png")],
        timeout=5.0,
        json_=True,
        no_reasoning=True,
        verbose="stderr",
        rm=True,
        dry_run=True,
        resume="sess_1",
        sessions_dir=Path("s"),
        codex_bin=None,
        model=None,
        codex_sandbox=SandboxMode.workspace_write,
        dangerously_allow_unsandboxed=True,  # consent is per launch
        config=[],
    )
    assert _resume_conflicts(given) == []


# ----------------------------------------------------------------------
# On exit the CLI prints the command that resumes the session
# ----------------------------------------------------------------------


async def test_the_exit_hint_resumes_the_session(launch):
    from codex_island.cli import _resume_command

    session = await launch()

    assert _resume_command(session, Path(".sessions")) == f"codex-island --resume {session.id}"
    assert _resume_command(session, Path("my runs")) == f"codex-island --sessions-dir 'my runs' --resume {session.id}"


def test_no_exit_hint_before_a_thread_exists(tmp_path):
    from codex_island.cli import _resume_command

    codex_bin = tmp_path / "codex"
    codex_bin.write_text("#!/bin/sh\n")
    session = new_session(
        SessionSpec(
            codex_bin=codex_bin,
            sessions_dir=tmp_path,
            base_url="https://my.base.url/v1",
            api_key_env="API_KEY",
            model="test-model",
        )
    )  # never opened

    assert _resume_command(session, tmp_path) is None


async def test_a_resume_asks_for_consent_again(tmp_path, monkeypatch):
    """Consent to run unconfined is never recorded: every launch needs it anew."""
    from codex_island.sandbox import UnsandboxedRefused

    calls: list = []
    monkeypatch.setattr(sandbox, "AsyncCodex", fake_codex(calls))
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)
    codex_bin = tmp_path / "codex"
    codex_bin.write_text("#!/bin/sh\n")
    spec = SessionSpec(
        codex_bin=codex_bin,
        sessions_dir=tmp_path / "sessions",
        api_key_env="CODEX_ISLAND_TEST_KEY",
        codex_sandbox="danger-full-access",
        base_url="https://my.base.url/v1",
        model="test-model",
    )
    first = new_session(spec)
    await first.open(env=KEY, allow_unsandboxed=True)
    first.close_logs()
    calls.clear()

    resumed = load_session(tmp_path / "sessions", first.id)
    with pytest.raises(UnsandboxedRefused):
        await resumed.open(env=KEY)

    assert [kind for kind, _ in calls] == ["close"]  # refused before the thread resumed
