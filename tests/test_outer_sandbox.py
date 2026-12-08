# Copyright (c) 2026, Lawrence Livermore National Security, LLC.
# Produced at the Lawrence Livermore National Laboratory.
# SPDX-License-Identifier: Apache-2.0

"""outer_sandbox: detect a wrapper such as blackhole from the launched process's environment."""

from types import SimpleNamespace

import pytest

from codex_island.outer_sandbox import environ_value, outer_sandbox_engine


@pytest.fixture(autouse=True)
def not_inside_a_sandbox(monkeypatch):
    """Tests decide whether codex-island itself runs inside an engine."""
    monkeypatch.delenv("SANDBOX_ENGINE", raising=False)


def fake_proc(tmp_path, pid, environ: bytes):
    (tmp_path / str(pid)).mkdir()
    (tmp_path / str(pid) / "environ").write_bytes(environ)
    return tmp_path


def fake_codex(pid):
    """An opened AsyncCodex as far as outer_sandbox can tell: the SDK's process, nested as in 0.163."""
    return SimpleNamespace(_client=SimpleNamespace(_sync=SimpleNamespace(_proc=SimpleNamespace(pid=pid))))


def test_the_engine_is_read_from_the_process_environment(tmp_path):
    proc = fake_proc(tmp_path, 42, b"HOME=/h\0SANDBOX_ENGINE=blackhole\0PATH=/bin\0")

    assert outer_sandbox_engine(fake_codex(42), proc) == "blackhole"


def test_no_engine_variable_means_no_outer_sandbox(tmp_path):
    proc = fake_proc(tmp_path, 42, b"HOME=/h\0PATH=/bin\0")

    assert outer_sandbox_engine(fake_codex(42), proc) is None


def test_an_empty_engine_variable_means_no_outer_sandbox(tmp_path):
    proc = fake_proc(tmp_path, 42, b"SANDBOX_ENGINE=\0")

    assert outer_sandbox_engine(fake_codex(42), proc) is None


def test_a_similar_variable_name_is_not_matched(tmp_path):
    proc = fake_proc(tmp_path, 42, b"SANDBOX_ENGINE_HINT=blackhole\0")

    assert environ_value(42, "SANDBOX_ENGINE", proc) is None


def test_no_proc_filesystem_means_no_outer_sandbox(tmp_path):
    """macOS has no /proc: codex keeps its own sandbox."""
    assert outer_sandbox_engine(fake_codex(42), tmp_path / "missing") is None


def test_an_sdk_without_the_process_is_reported(tmp_path):
    assert outer_sandbox_engine(SimpleNamespace(), tmp_path) is None


def test_without_the_process_codex_island_s_own_engine_is_used(tmp_path, monkeypatch):
    """If the SDK hides its process, inheriting the engine still avoids the hang."""
    monkeypatch.setenv("SANDBOX_ENGINE", "blackhole")

    assert outer_sandbox_engine(SimpleNamespace(), tmp_path) == "blackhole"


def test_codex_island_inside_an_engine_means_codex_is_too(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_ENGINE", "blackhole")
    proc = fake_proc(tmp_path, 42, b"HOME=/h\0")

    assert outer_sandbox_engine(fake_codex(42), proc) == "blackhole"
