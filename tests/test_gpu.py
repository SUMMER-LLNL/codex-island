# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""gpu=True: the bwrap shim, its mount, the agent's PATH and GPU variables, the start-up check, resume
checks, and an integration test against a real codex sandbox."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from codex_island import gpu
from codex_island.sandbox import SessionChanged, SessionSpec, new_session

needs_sh = pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX sh")


def fake_codex_bin(tmp_path: Path) -> Path:
    path = tmp_path / "codex"
    path.write_text("#!/bin/sh\n")
    return path


def gpu_spec(tmp_path: Path, **overrides) -> SessionSpec:
    fields = {
        "codex_bin": fake_codex_bin(tmp_path),
        "sessions_dir": tmp_path / "sessions",
        "api_key_env": "CODEX_ISLAND_TEST_KEY",
        "base_url": "https://my.base.url/v1",
        "model": "test-model",
        "gpu": True,
    }
    return SessionSpec(**(fields | overrides))


# ----------------------------------------------------------------------
# The shim itself, run against a fake bwrap that prints its arguments
# ----------------------------------------------------------------------


@pytest.fixture
def shim(tmp_path, monkeypatch):
    """Run the shim with a fake bwrap behind it and a fake /dev holding the given nodes."""
    real = tmp_path / "real"
    real.mkdir()
    (real / "bwrap").write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    (real / "bwrap").chmod(0o755)
    dev = tmp_path / "dev"
    dev.mkdir()
    shim_path = gpu.write_shim(tmp_path / "shim", dev)

    def run(args, nodes=("kfd", "dri", "nvidia0"), path=None):
        for node in nodes:
            (dev / node).touch()
        env = {"PATH": path or f"{shim_path.parent}:{real}:/usr/bin:/bin"}
        done = subprocess.run([str(shim_path), *args], capture_output=True, text=True, env=env, timeout=10)
        return done, dev

    return run


@needs_sh
def test_the_shim_binds_present_gpus_right_after_dev(shim):
    done, dev = shim(["--ro-bind", "/", "/", "--dev", "/dev", "--unshare-net", "--", "python", "x.py"])

    assert done.returncode == 0, done.stderr
    binds = [arg for name in ("kfd", "dri", "nvidia0") for arg in ("--dev-bind-try", f"{dev}/{name}", f"{dev}/{name}")]
    assert done.stdout.split("\n")[:-1] == [
        "--ro-bind", "/", "/", "--dev", "/dev", *binds, "--unshare-net", "--", "python", "x.py",
    ]  # fmt: skip
    assert done.stderr == ""


@needs_sh
def test_the_shim_skips_absent_nodes(shim):
    done, dev = shim(["--dev", "/dev", "--", "true"], nodes=("dri",))

    assert done.stdout.split("\n")[:-1] == ["--dev", "/dev", "--dev-bind-try", f"{dev}/dri", f"{dev}/dri", "--", "true"]


@needs_sh
def test_the_shim_never_touches_the_command_after_the_separator(shim):
    args = ["--dev", "/dev", "--", "sh", "-c", "echo --dev", "--dev", "/dev"]
    done, dev = shim(args, nodes=("kfd",))

    out = done.stdout.split("\n")[:-1]
    assert out.count("--dev-bind-try") == 1
    assert out[out.index("--") :] == ["--", "sh", "-c", "echo --dev", "--dev", "/dev"]


@needs_sh
def test_the_shim_keeps_arguments_with_spaces_and_globs(shim):
    args = ["--dev", "/dev", "--", "sh", "-c", "ls * && echo 'a  b'", ""]
    done, _ = shim(args, nodes=())

    assert done.stdout.split("\n")[:-1] == args


@needs_sh
def test_the_shim_warns_when_codex_stops_using_dev(shim):
    done, _ = shim(["--ro-bind", "/", "/", "--", "true"])

    assert done.returncode == 0
    assert done.stdout.split("\n")[:-1] == ["--ro-bind", "/", "/", "--", "true"]
    assert "no --dev" in done.stderr


@needs_sh
def test_the_shim_fails_clearly_without_a_real_bwrap(shim, tmp_path):
    done, _ = shim(["--dev", "/dev"], path=f"{tmp_path / 'shim'}:/nonexistent")

    assert done.returncode == 127
    assert "no bwrap on PATH" in done.stderr


# ----------------------------------------------------------------------
# The session
# ----------------------------------------------------------------------


def test_a_gpu_session_mounts_the_shim_read_only(tmp_path):
    session = new_session(gpu_spec(tmp_path))
    policy = yaml.safe_load(session.sandbox_config.read_text())

    assert f"ro:{session.bwrap_shim.parent}" in policy["mounts"]["paths"]
    assert not any(p.startswith("rw:") and str(session.bwrap_shim.parent) in p for p in policy["mounts"]["paths"])
    assert "devices" not in policy["mounts"]  # blackhole already exposes the GPUs
    assert os.access(session.bwrap_shim, os.X_OK)
    assert not os.access(session.bwrap_shim, os.W_OK) or os.geteuid() == 0


def test_a_gpu_session_puts_the_shim_first_on_codex_s_path(tmp_path):
    session = new_session(gpu_spec(tmp_path))

    env = session.codex_config({"PATH": "/opt/x/bin:/usr/bin"}).env

    assert env["PATH"] == f"{session.bwrap_shim.parent}:/opt/x/bin:/usr/bin"


def test_the_shim_is_first_on_the_agent_s_shell_path(tmp_path):
    """Codex looks bwrap up on the PATH of the command's environment (shell_environment_policy),
    not the app-server's: without the shim there, it is never run (seen with codex 0.169)."""
    session = new_session(gpu_spec(tmp_path))

    session.gpu_environ = {"PATH": "/usr/bin"}  # no GPU toolkit on the launching PATH
    path = session.codex_toml()["shell_environment_policy"]["set"]["PATH"]

    assert path.split(":")[0] == str(session.bwrap_shim.parent)
    session.outer_sandbox = "blackhole"
    assert session.agent_path() == f"{session.bwrap_shim.parent}:/usr/tce/bin:/usr/bin:/bin"


def test_the_shim_stays_in_front_of_an_explicit_path(tmp_path):
    extra = {"shell_environment_policy": {"set": {"PATH": "/opt/mine/bin:/usr/bin"}}}
    session = new_session(gpu_spec(tmp_path, extra_config=extra))

    path = session.codex_toml()["shell_environment_policy"]["set"]["PATH"]

    assert path == f"{session.bwrap_shim.parent}:/opt/mine/bin:/usr/bin"


def test_without_gpu_nothing_changes(tmp_path):
    session = new_session(gpu_spec(tmp_path, gpu=False))
    policy = yaml.safe_load(session.sandbox_config.read_text())

    assert f"ro:{session.bwrap_shim.parent}" not in policy["mounts"]["paths"]
    assert not session.bwrap_shim.parent.exists()
    assert "PATH" not in session.codex_config().env
    assert "bwrap_shim" not in session._digests()


def test_gpu_cannot_be_combined_with_a_verbatim_sandbox_config(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("mounts:\n  paths: []\n")

    with pytest.raises(ValueError, match="gpu"):
        new_session(gpu_spec(tmp_path, sandbox_config_file=custom))
    assert not (tmp_path / "sessions").exists()


def test_a_changed_shim_refuses_to_resume(tmp_path):
    session = new_session(gpu_spec(tmp_path))
    session._record = {"digests": session._digests()}
    session.verify()  # unchanged: fine

    session.bwrap_shim.chmod(0o755)
    session.bwrap_shim.write_text('#!/bin/sh\nexec /usr/bin/bwrap "$@"\n')

    with pytest.raises(SessionChanged, match="bwrap"):
        session.verify()


def test_the_spec_round_trips_gpu(tmp_path):
    from codex_island.sandbox import spec_from_json, spec_to_json

    spec = gpu_spec(tmp_path)
    assert spec_from_json(json.loads(json.dumps(spec_to_json(spec)))).gpu is True
    data = spec_to_json(spec)
    del data["gpu"]  # sessions saved before the field existed
    assert spec_from_json(data).gpu is False


def test_the_cli_passes_gpu_through(tmp_path, monkeypatch):
    from codex_island import cli

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    with pytest.raises(SystemExit) as exit_info:
        cli.app(
            [
                "--codex-bin",
                str(fake_codex_bin(tmp_path)),
                "--sessions-dir",
                str(tmp_path / "sessions"),
                "--gpu",
                "--dry-run",
            ]
        )
    assert exit_info.value.code in (0, None)
    [root] = (tmp_path / "sessions").glob("sess_*")
    assert (root / gpu.SHIM_DIR / "bwrap").is_file()
    paths = yaml.safe_load((root / "sandbox-config.yaml").read_text())["mounts"]["paths"]
    assert f"ro:{root.resolve() / gpu.SHIM_DIR}" in paths


# ----------------------------------------------------------------------
# GPU tools on the agent's PATH, GPU selection variables, the start-up check
# ----------------------------------------------------------------------


def toolkit_dirs(tmp_path):
    rocm = tmp_path / "opt" / "rocm-7.2.1"
    cuda = tmp_path / "cuda-12.6.0"
    for d in (rocm / "bin", cuda / "bin", tmp_path / "other" / "bin"):
        d.mkdir(parents=True)
    return rocm, cuda


def test_toolkit_path_keeps_the_gpu_dirs_of_the_launch(tmp_path):
    # (no toolkit name in the test's own name: tmp_path contains it)
    rocm, cuda = toolkit_dirs(tmp_path)
    environ = {
        "ROCM_PATH": str(rocm),
        "PATH": f"{tmp_path / 'other' / 'bin'}:{cuda / 'bin'}:{tmp_path / 'missing-rocm'}:{rocm / 'bin'}",
    }

    assert gpu.toolkit_path(environ) == [str(rocm / "bin"), str(cuda / "bin")]  # homes first, once each


def test_the_agent_s_path_keeps_the_gpu_tools(tmp_path):
    rocm, cuda = toolkit_dirs(tmp_path)
    session = new_session(gpu_spec(tmp_path))
    session.gpu_environ = {"PATH": f"/usr/bin:{rocm / 'bin'}:{cuda / 'bin'}"}
    session.outer_sandbox = "blackhole"

    assert session.agent_path() == ":".join(
        [str(session.bwrap_shim.parent), str(rocm / "bin"), str(cuda / "bin"), "/usr/tce/bin", "/usr/bin", "/bin"]
    )


def test_without_gpu_the_toolkits_stay_off_the_path(tmp_path):
    rocm, _ = toolkit_dirs(tmp_path)
    session = new_session(gpu_spec(tmp_path, gpu=False))
    session.gpu_environ = {"PATH": str(rocm / "bin")}
    session.outer_sandbox = "blackhole"

    assert str(rocm) not in session.agent_path()


def test_gpu_selection_variables_are_picked_out(monkeypatch):
    environ = {"ROCR_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "2", "HOME": "/h", "SLURM_JOB_ID": "7"}

    assert gpu.gpu_selection_env(environ) == {"ROCR_VISIBLE_DEVICES": "0,1", "CUDA_VISIBLE_DEVICES": "2"}


def test_visible_gpu_devices(tmp_path):
    (tmp_path / "dri").mkdir()
    (tmp_path / "dri" / "card0").touch()  # a display node alone is not a usable GPU
    assert gpu.visible_gpu_devices(tmp_path) == []

    (tmp_path / "kfd").touch()
    (tmp_path / "dri" / "renderD128").touch()
    (tmp_path / "nvidia0").touch()
    (tmp_path / "nvidiactl").touch()

    assert gpu.visible_gpu_devices(tmp_path) == ["dri/renderD128", "kfd", "nvidia0"]


def opened(engine, calls):
    class FakeCodex:
        def __init__(self, config):
            pass

        async def __aenter__(self):
            return self

        async def thread_start(self, **kwargs):
            calls.append(("start", kwargs))
            return SimpleNamespace(id="thr_gpu")

        async def thread_resume(self, thread_id, **kwargs):
            calls.append(("resume", kwargs))
            return SimpleNamespace(id=thread_id)

        async def close(self):
            pass

    return FakeCodex


@pytest.mark.asyncio
async def test_each_launch_passes_its_own_gpu_selection(tmp_path, monkeypatch):
    """The selection is per launch: a resume under a new allocation gets the new GPUs, and
    config.toml (fixed at the first launch) never holds them."""
    from codex_island import sandbox
    from codex_island.sandbox import load_session

    calls: list = []
    monkeypatch.setattr(sandbox, "AsyncCodex", opened("blackhole", calls))
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: "blackhole")
    monkeypatch.setattr(sandbox, "visible_gpu_devices", lambda: ["kfd", "dri/renderD128"])
    session = new_session(gpu_spec(tmp_path))

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "k", "ROCR_VISIBLE_DEVICES": "0,1"})
    session.close_logs()
    resumed = load_session(tmp_path / "sessions", session.id)
    await resumed.open(env={"CODEX_ISLAND_TEST_KEY": "k", "ROCR_VISIBLE_DEVICES": "3"})
    resumed.close_logs()

    (_, started), (_, resumed_kw) = calls
    assert started["config"]["shell_environment_policy"]["set"]["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert resumed_kw["config"]["shell_environment_policy"]["set"]["ROCR_VISIBLE_DEVICES"] == "3"
    assert "VISIBLE" not in (session.codex_home / "config.toml").read_text()
    record = json.loads((session.logs / "session.json").read_text())
    assert record["gpu_devices"] == ["kfd", "dri/renderD128"]
    assert record["resumes"][0]["gpu_devices"] == ["kfd", "dri/renderD128"]


@pytest.mark.asyncio
async def test_no_visible_gpu_is_warned_about(tmp_path, monkeypatch, caplog):
    from codex_island import sandbox

    calls: list = []
    monkeypatch.setattr(sandbox, "AsyncCodex", opened(None, calls))
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)
    monkeypatch.setattr(sandbox, "visible_gpu_devices", lambda: [])
    session = new_session(gpu_spec(tmp_path))

    with caplog.at_level("WARNING", logger="codex_island.sandbox"):
        await session.open(env={"CODEX_ISLAND_TEST_KEY": "k"})
    session.close_logs()

    assert session.gpu_devices == []
    assert sandbox.NO_GPU_WARNING in caplog.text
    assert calls  # a warning, not a refusal: the session still starts


@pytest.mark.asyncio
async def test_a_session_without_gpu_never_checks(tmp_path, monkeypatch):
    from codex_island import sandbox

    calls: list = []
    monkeypatch.setattr(sandbox, "AsyncCodex", opened(None, calls))
    monkeypatch.setattr(sandbox, "outer_sandbox_engine", lambda codex: None)
    monkeypatch.setattr(sandbox, "visible_gpu_devices", lambda: pytest.fail("checked without --gpu"))
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    session = new_session(gpu_spec(tmp_path, gpu=False))

    await session.open(env={"CODEX_ISLAND_TEST_KEY": "k"})
    session.close_logs()

    ((_, kwargs),) = calls
    assert "ROCR_VISIBLE_DEVICES" not in json.dumps(kwargs.get("config", {}))


# ----------------------------------------------------------------------
# Integration: a real codex sandbox command sees the GPU (skipped where it cannot run)
# ----------------------------------------------------------------------


def _real_codex() -> Path | None:
    """A codex binary that can run ``codex sandbox``: $CODEX_ISLAND_TEST_CODEX, else the SDK's bundled one."""
    candidates = [os.environ.get("CODEX_ISLAND_TEST_CODEX")]
    try:
        from codex_cli_bin import bundled_codex_path

        candidates.append(str(bundled_codex_path()))
    except Exception:  # the SDK's binary package is optional
        pass
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate)
    return None


def _a_gpu_node() -> str | None:
    """A GPU device node to look for inside the sandbox: a compute node if any, else any DRI node."""
    devices = gpu.visible_gpu_devices()
    if devices:
        return devices[0]
    cards = sorted(Path("/dev/dri").glob("card*")) if Path("/dev/dri").is_dir() else []
    return str(cards[0].relative_to("/dev")) if cards else None


REAL_CODEX = _real_codex()
GPU_NODE = _a_gpu_node()


@pytest.mark.skipif(REAL_CODEX is None, reason="no codex binary (set CODEX_ISLAND_TEST_CODEX)")
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="no bwrap on PATH")
@pytest.mark.skipif(GPU_NODE is None, reason="no GPU device node on this host")
def test_a_real_codex_sandbox_command_sees_the_gpu(tmp_path, monkeypatch):
    """Runs the real ``codex sandbox`` under the session's config.toml and launch overrides, as the
    agent's commands run: the GPU node must be there (and absent without the shim's PATH), and the
    GPU selection variables must arrive."""
    import tomli_w

    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    session = new_session(gpu_spec(tmp_path, codex_bin=REAL_CODEX))
    session._check_gpus({})
    overrides = session.launch_overrides()
    # codex sandbox reads config.toml only: write the launch's overrides into a copy of it.
    config = session.codex_toml()
    config["shell_environment_policy"]["set"].update(overrides["shell_environment_policy"]["set"])

    def run(cfg) -> subprocess.CompletedProcess:
        home = tmp_path / f"codex_home_{len(list(tmp_path.glob('codex_home_*')))}"
        home.mkdir()
        (home / "config.toml").write_text(tomli_w.dumps(cfg))
        script = f'test -e /dev/{GPU_NODE} && echo FOUND; echo "R=$ROCR_VISIBLE_DEVICES C=$CUDA_VISIBLE_DEVICES"'
        return subprocess.run(
            [str(REAL_CODEX), "sandbox", "--", "sh", "-c", script],
            cwd=session.workspace,
            env={**os.environ, "CODEX_HOME": str(home)},
            capture_output=True,
            text=True,
            timeout=120,
        )

    done = run(config)
    assert done.returncode == 0, done.stderr
    assert "FOUND" in done.stdout, f"/dev/{GPU_NODE} missing in the sandbox:\n{done.stdout}\n{done.stderr}"
    assert "R=0 C=0" in done.stdout

    without = json.loads(json.dumps(config))
    without["shell_environment_policy"]["set"]["PATH"] = "/usr/bin:/bin"
    assert "FOUND" not in run(without).stdout  # the check itself works: no shim, no GPU
