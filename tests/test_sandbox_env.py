"""Session.open(env=...): secrets reach the app-server, never this process."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai_codex.types import ReasoningEffort, SandboxMode

from codex_island import sandbox
from codex_island.sandbox import SessionSpec, new_session

#: What the fakes' thread_start returns: open() records its id.
THREAD = SimpleNamespace(id="thr_test")


def fake_codex_bin(tmp_path: Path) -> Path:
    """A real file for the codex binary: a launch records its sha256."""
    path = tmp_path / "codex"
    path.write_text("#!/bin/sh\n")
    return path


@pytest.fixture
def session(tmp_path):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        api_key_env="CODEX_ISLAND_TEST_KEY",
        base_url="https://my.base.url/v1",
        model="test-model",
    )
    created = new_session(spec)
    yield created
    created.destroy()


def test_config_env_merges_caller_env_under_session_paths(session):
    config = session.codex_config({"CODEX_ISLAND_TEST_KEY": "secret", "HOME": "/attacker"})
    assert config.env["CODEX_ISLAND_TEST_KEY"] == "secret"
    assert config.env["HOME"] == str(session.home)  # session paths always win
    assert config.env["CODEX_HOME"] == str(session.codex_home)


def test_config_env_defaults_to_session_paths_only(session):
    assert set(session.codex_config().env) == {"CODEX_HOME", "HOME", "TMPDIR", "RUST_LOG"}


@pytest.mark.asyncio
async def test_open_passes_env_to_the_child_and_not_os_environ(session, monkeypatch):
    captured = {}

    class FakeCodex:
        def __init__(self, config):
            captured["env"] = dict(config.env)

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            return THREAD

        async def close(self):
            pass

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)
    monkeypatch.delenv("CODEX_ISLAND_TEST_KEY", raising=False)

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    assert captured["env"]["CODEX_ISLAND_TEST_KEY"] == "secret"
    assert "CODEX_ISLAND_TEST_KEY" not in os.environ


@pytest.mark.asyncio
async def test_open_taps_stderr_from_start_up(session, monkeypatch):
    from collections import deque
    from types import SimpleNamespace

    class FakeCodex:
        def __init__(self, config):
            self._client = SimpleNamespace(_sync=SimpleNamespace(_stderr_lines=deque(maxlen=400)))

        async def __aenter__(self):
            self._client._sync._stderr_lines.append("app-server starting")
            return self

        async def thread_start(self, **kwargs):
            self._client._sync._stderr_lines.append("thread started")
            return THREAD

        async def close(self):
            pass

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)
    lines = []

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"}, on_stderr=lines.append)

    assert lines == ["app-server starting", "thread started"]
    log = session.logs / "app-server.stderr.log"
    assert log.read_text().splitlines() == lines


@pytest.mark.asyncio
async def test_open_logs_stderr_without_a_callback(session, monkeypatch):
    """The CLI without -v stderr, or any library user, still gets the log file."""
    from collections import deque
    from types import SimpleNamespace

    class FakeCodex:
        def __init__(self, config):
            self._client = SimpleNamespace(_sync=SimpleNamespace(_stderr_lines=deque(maxlen=400)))

        async def __aenter__(self):
            self._client._sync._stderr_lines.append("WARN codex_core: slow tool")
            return self

        async def thread_start(self, **kwargs):
            return THREAD

        async def close(self):
            pass

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)

    codex, _ = await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})
    session.close_stderr_log()
    codex._client._sync._stderr_lines.append("after close")

    log = session.logs / "app-server.stderr.log"
    assert log.read_text().splitlines() == ["WARN codex_core: slow tool"]


@pytest.mark.asyncio
async def test_open_still_requires_a_key_somewhere(session, monkeypatch):
    monkeypatch.delenv("CODEX_ISLAND_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CODEX_ISLAND_TEST_KEY"):
        await session.open()


@pytest.mark.asyncio
async def test_open_accepts_a_key_from_os_environ(session, monkeypatch):
    class FakeCodex:
        def __init__(self, config):
            pass

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            return THREAD

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)
    monkeypatch.setenv("CODEX_ISLAND_TEST_KEY", "from-env")

    _, thread = await session.open()

    assert thread is THREAD


# ----------------------------------------------------------------------
# Codex's sandbox mode: "auto" decides at launch
# ----------------------------------------------------------------------


def opened_codex(engine):
    """A FakeCodex whose launched process does (or does not) report an outer sandbox."""
    started = {}

    class FakeCodex:
        def __init__(self, config):
            pass

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            started.update(kwargs)
            return THREAD

        async def close(self):
            pass

    return FakeCodex, started


@pytest.mark.parametrize(
    "engine, mode",
    [("blackhole", SandboxMode.danger_full_access), (None, SandboxMode.workspace_write)],
)
@pytest.mark.asyncio
async def test_auto_picks_the_mode_from_the_outer_sandbox(session, monkeypatch, engine, mode):
    from openai_codex import Sandbox

    fake, started = opened_codex(engine)
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: engine)

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    expected = Sandbox.full_access if engine else Sandbox.workspace_write
    assert started["sandbox"] == expected
    assert (session.sandbox_mode, session.outer_sandbox) == (mode, engine)


def test_auto_leaves_the_mode_out_of_config_toml(session):
    assert session.spec.codex_sandbox is None
    assert "sandbox_mode" not in session.codex_toml()


@pytest.mark.asyncio
async def test_an_explicit_mode_is_written_to_config_and_not_overridden(tmp_path, monkeypatch):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        api_key_env="CODEX_ISLAND_TEST_KEY",
        codex_sandbox="workspace-write",
        base_url="https://my.base.url/v1",
        model="test-model",
    )
    explicit = new_session(spec)
    fake, started = opened_codex("blackhole")
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: "blackhole")

    await explicit.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    assert explicit.codex_toml()["sandbox_mode"] == "workspace-write"
    assert "sandbox" not in started  # the explicit choice stands, even inside blackhole
    assert explicit.sandbox_mode is SandboxMode.workspace_write
    explicit.destroy()


# ----------------------------------------------------------------------
# Reproducibility: what actually ran is recorded in the session
# ----------------------------------------------------------------------


@pytest.mark.parametrize("engine, mode", [("blackhole", "danger-full-access"), (None, "workspace-write")])
@pytest.mark.asyncio
async def test_the_chosen_mode_is_written_into_config_toml(session, monkeypatch, engine, mode):
    import tomllib

    fake, _ = opened_codex(engine)
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: engine)

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    text = (session.codex_home / "config.toml").read_text()
    assert tomllib.loads(text)["sandbox_mode"] == mode
    assert text.startswith(f"# sandbox_mode chosen at launch (auto; outer sandbox: {engine or 'none'})")


@pytest.mark.asyncio
async def test_session_json_records_what_ran(session, monkeypatch):
    import json

    fake, _ = opened_codex("blackhole")
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: "blackhole")
    session.invocation = ["codex-island", "--verbose", "-m", "gpt-5.4"]

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    record = json.loads((session.logs / "session.json").read_text())
    assert record["invocation"] == ["codex-island", "--verbose", "-m", "gpt-5.4"]
    assert record["codex_command"] == [
        str(session.spec.codex_bin),
        "app-server",
        "--listen",
        "stdio://",
    ]
    assert (record["codex_sandbox"], record["sandbox_mode"], record["outer_sandbox"]) == (
        "auto",
        "danger-full-access",
        "blackhole",
    )
    assert record["session"] == session.id
    # The key's *name* is kept (a resume checks the key is set, as config.toml's env_key does);
    # its value never is.
    spec = record.pop("spec")
    assert spec["api_key_env"] == "CODEX_ISLAND_TEST_KEY"
    assert "secret" not in json.dumps(spec)
    assert "CODEX_ISLAND_TEST_KEY" not in json.dumps(record) and "secret" not in json.dumps(record)


@pytest.mark.asyncio
async def test_library_use_records_no_invocation(session, monkeypatch):
    """A library opens sessions directly: there is no codex-island command line to record."""
    import json

    fake, _ = opened_codex(None)
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    assert json.loads((session.logs / "session.json").read_text())["invocation"] is None


@pytest.mark.asyncio
async def test_a_failure_after_start_up_stops_codex_and_closes_the_log(session, monkeypatch):
    """Anything failing once the app-server runs (here, writing session.json) must not leak it."""
    closed = []

    class FakeCodex:
        def __init__(self, config):
            pass

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            from types import SimpleNamespace

            return SimpleNamespace(id="t1")

        async def close(self):
            closed.append(True)

    def broken_record(self, codex):
        raise OSError("disk full")

    monkeypatch.setattr(sandbox, "AsyncCodex", FakeCodex)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)
    monkeypatch.setattr(sandbox.Session, "_record_launch", broken_record)  # slots: patch the class

    with pytest.raises(OSError, match="disk full"):
        await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})

    assert closed == [True]
    assert session.stderr_log._file.closed


# ----------------------------------------------------------------------
# Network allowlist in sandbox-config.yaml
# ----------------------------------------------------------------------


def sandbox_policy(created):
    import yaml

    return yaml.safe_load(created.sandbox_config.read_text())


def test_allow_ips_are_written_as_the_network_block(tmp_path):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        allow_ips=["tunnel.example", "192.0.2.10", "tunnel.example"],  # reserved name/address
        base_url="https://my.base.url/v1",
        api_key_env="API_KEY",
        model="test-model",
    )
    created = new_session(spec)

    assert sandbox_policy(created)["network"] == {"allow_ips": ["tunnel.example", "192.0.2.10"]}  # in order, once each
    created.destroy()


def test_tmp_is_a_tmpfs_mount_not_a_writable_dir(session):
    paths = sandbox_policy(session)["mounts"]["paths"]

    assert paths[-1] == f"tmpfs:{session.tmp}"
    assert f"rw:{session.tmp}" not in paths
    assert session.tmp.is_dir()  # the mount point, and TMPDIR outside the outer sandbox


def test_no_allow_ips_means_no_network_block(session):
    """Sessions without hosts keep exactly the policy they had before."""
    assert set(sandbox_policy(session)) == {"mounts"}


def test_allow_ips_cannot_be_combined_with_a_verbatim_sandbox_config(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("mounts:\n  paths: []\n")
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path / "sessions",
        sandbox_config_file=custom,
        allow_ips=["tunnel.example"],
        base_url="https://my.base.url/v1",
        model="test-model",
        api_key_env="CODEX_ISLAND_TEST_KEY",
    )

    with pytest.raises(ValueError, match="network.allow_ips"):
        new_session(spec)
    assert not (tmp_path / "sessions").exists()  # refused before anything was created


def test_the_cli_passes_allow_ip_through(tmp_path, monkeypatch, capsys):
    import yaml

    from codex_island import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit) as exit_info:
        cli.app(
            [
                "--codex-bin",
                str(fake_codex_bin(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "sessions"),
                "--allow-ip",
                "tunnel.example",
                "--allow-ip",
                "192.0.2.10",
                "--dry-run",
            ]
        )
    assert exit_info.value.code in (0, None)
    [config] = (tmp_path / "sessions").glob("sess_*/sandbox-config.yaml")
    assert yaml.safe_load(config.read_text())["network"]["allow_ips"] == [
        "tunnel.example",
        "192.0.2.10",
    ]


# ----------------------------------------------------------------------
# The agent's PATH inside an outer sandbox
# ----------------------------------------------------------------------


async def open_in(session, monkeypatch, engine):
    fake, started = opened_codex(engine)
    monkeypatch.setattr(sandbox, "AsyncCodex", fake)
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: engine)
    await session.open(env={"CODEX_ISLAND_TEST_KEY": "secret"})
    return started


@pytest.mark.asyncio
async def test_blackhole_adds_its_tools_to_the_agent_path(session, monkeypatch):
    started = await open_in(session, monkeypatch, "blackhole")

    path = started["config"]["shell_environment_policy"]["set"]["PATH"]
    assert path == "/usr/tce/bin:/usr/bin:/bin"
    import tomllib

    recorded = tomllib.loads((session.codex_home / "config.toml").read_text())
    assert recorded["shell_environment_policy"]["set"]["PATH"] == path  # what applied


@pytest.mark.asyncio
async def test_without_an_outer_sandbox_the_path_is_inherited(session, monkeypatch):
    started = await open_in(session, monkeypatch, None)

    assert "config" not in started
    assert "PATH" not in session.codex_toml()["shell_environment_policy"]["set"]


@pytest.mark.asyncio
async def test_the_venv_stays_first_and_the_engine_s_tools_come_next(tmp_path, monkeypatch):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        api_key_env="CODEX_ISLAND_TEST_KEY",
        base_url="https://my.base.url/v1",
        model="test-model",
    )
    created = new_session(spec)
    created.venv_real = tmp_path / "venv"  # as materialize() sets it for --mount-venv

    started = await open_in(created, monkeypatch, "blackhole")

    path = started["config"]["shell_environment_policy"]["set"]["PATH"]
    assert path == f"{tmp_path / 'venv' / 'bin'}:/usr/tce/bin:/usr/bin:/bin"
    created.destroy()


@pytest.mark.asyncio
async def test_an_explicit_path_is_never_changed(tmp_path, monkeypatch):
    override = {"shell_environment_policy": {"set": {"PATH": "/opt/mine/bin:/bin"}}}
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        api_key_env="CODEX_ISLAND_TEST_KEY",
        base_url="https://my.base.url/v1",
        model="test-model",
        extra_config=override,
    )
    created = new_session(spec)

    started = await open_in(created, monkeypatch, "blackhole")

    assert "config" not in started
    assert created.codex_toml()["shell_environment_policy"]["set"]["PATH"] == "/opt/mine/bin:/bin"
    created.destroy()


# ----------------------------------------------------------------------
# The sandbox mode, effort and reasoning summary are checked values (the SDK's enums)
# ----------------------------------------------------------------------


def test_plain_strings_become_the_sdk_s_enums(tmp_path):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        base_url="https://my.base.url/v1",
        model="test-model",
        api_key_env="API_KEY",
        codex_sandbox="read-only",
        effort="high",
    )

    assert spec.codex_sandbox is SandboxMode.read_only
    assert spec.effort is ReasoningEffort.high


def test_auto_is_none(tmp_path):
    assert (
        SessionSpec(
            codex_bin=fake_codex_bin(tmp_path),
            sessions_dir=tmp_path,
            codex_sandbox="auto",
            base_url="https://my.base.url/v1",
            model="test-model",
            api_key_env="API_KEY",
        ).codex_sandbox
        is None
    )


@pytest.mark.parametrize(
    "field, value",
    [("codex_sandbox", "workspace_write"), ("reasoning_summary", "verbose")],
)
def test_an_unknown_value_is_refused_before_anything_is_written(tmp_path, field, value):
    with pytest.raises(ValueError, match=value):
        SessionSpec(codex_bin=fake_codex_bin(tmp_path), sessions_dir=tmp_path, **{field: value})


def test_an_effort_the_sdk_does_not_list_passes_through(tmp_path):
    """The SDK's ReasoningEffort is open: a newer model's level reaches codex unchanged."""
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        effort="extreme",
        base_url="https://my.base.url/v1",
        model="test-model",
        api_key_env="API_KEY",
    )
    assert isinstance(spec.effort, ReasoningEffort) and spec.effort.value == "extreme"


@pytest.mark.parametrize("summary", ["auto", "concise", "detailed", "none"])
def test_every_reasoning_summary_codex_accepts_is_accepted(tmp_path, summary):
    assert (
        SessionSpec(
            codex_bin=fake_codex_bin(tmp_path),
            sessions_dir=tmp_path,
            reasoning_summary=summary,
            base_url="https://my.base.url/v1",
            model="test-model",
            api_key_env="API_KEY",
        ).reasoning_summary
        == summary
    )


def test_config_toml_holds_codex_s_spellings(tmp_path):
    spec = SessionSpec(
        codex_bin=fake_codex_bin(tmp_path),
        sessions_dir=tmp_path,
        effort="xhigh",
        codex_sandbox="danger-full-access",
        base_url="https://my.base.url/v1",
        model="test-model",
        api_key_env="API_KEY",
    )
    config = new_session(spec).codex_toml()
    assert (config["model_reasoning_effort"], config["sandbox_mode"]) == (
        "xhigh",
        "danger-full-access",
    )


@pytest.mark.parametrize("option, value", [("--codex-sandbox", "sandboxed"), ("--effort", "extreme")])
def test_the_cli_rejects_an_unknown_value(tmp_path, monkeypatch, option, value):
    from codex_island import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit) as exit_info:
        cli.app(
            [
                "--codex-bin",
                str(fake_codex_bin(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "sessions"),
                option,
                value,
                "--dry-run",
            ]
        )
    assert exit_info.value.code not in (0, None)
    assert not (tmp_path / "sessions").exists()  # refused before a session was created


def test_the_cli_maps_auto_to_none(tmp_path, monkeypatch, capsys):
    from codex_island import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit) as exit_info:
        cli.app(
            [
                "--codex-bin",
                str(fake_codex_bin(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "sessions"),
                "--codex-sandbox",
                "auto",
                "--effort",
                "low",
                "--dry-run",
            ]
        )
    assert exit_info.value.code in (0, None)
    out = capsys.readouterr().out
    assert "codex sandbox: auto" in out and 'model_reasoning_effort = "low"' in out
