"""gpu=True: the bwrap shim, its read-only mount, the app-server's PATH, resume checks."""

import json
import os
import shutil
import subprocess
from pathlib import Path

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
