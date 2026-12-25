"""Deployed snapshot path: `reuse deploy`, `--deployed` / REUSE_DEPLOYED, fallback, cost.

Nothing here reaches Modal: `modal_app` and `_deployed_cls` are replaced by
scriptable stand-ins, so the deployed path, the ephemeral fallback and the
startup accounting can be exercised without a GPU.
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                reason="ffmpeg not installed")


class NotFoundError(Exception):
    """Stands in for modal.exception.NotFoundError."""


def _wav(path: Path, seconds: float = 1.0) -> Path:
    raw = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(44100 * seconds)) / 44100)).astype(np.float32)
    tmp = path.with_suffix(".raw")
    raw.tofile(tmp)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", "1", "-ar", "44100",
                    "-i", str(tmp), str(path)], check=True)
    tmp.unlink()
    return path


def _payload(tmp_path: Path, name: str = "x.flac") -> bytes:
    out = tmp_path / name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(out)], check=True)
    return out.read_bytes()


def _folder(tmp_path: Path, *names: str, seconds: float = 1.0) -> Path:
    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    for name in names:
        _wav(folder / name, seconds)
    return folder


def _batch_ok(kw, payload: bytes, elapsed: float = 3.0, gpu_s: float = 2.0):
    for i, (name, _suffix, _data) in enumerate(kw["items"]):
        yield json.dumps({"stage": "enhancing", "file": name, "index": i,
                          "files": len(kw["items"]), "progress": 1.0,
                          "processed": 1.0, "duration": 1.0, "elapsed": elapsed})
        yield json.dumps({"stage": "done", "file": name, "index": i,
                          "files": len(kw["items"]), "duration": 1.0,
                          "size": len(payload), "format": "flac", "gpu_s": gpu_s})
        yield ("chunk", name, 0, 1, payload)


def _stream_ok(_a, _kw, payload: bytes, elapsed: float = 3.0):
    yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 1.0,
                      "duration": 1.0, "elapsed": elapsed})
    yield ("chunk", 0, 1, payload)


def _fake_modal(monkeypatch, payload: bytes, *, deployed_error=None,
                deployed_cls_error=None, batch=None, stream=None,
                deployed_stream=None, ephemeral_stream=None):
    """A `modal_app` + deployed Cls stand-in whose every entry point is scriptable."""
    backend = types.SimpleNamespace(
        app_runs=0,
        ephemeral_options=[], ephemeral_batch_calls=[], ephemeral_stream_calls=[],
        deployed_options=[], deployed_batch_calls=[], deployed_stream_calls=[],
        deployed_error=deployed_error, deployed_cls_error=deployed_cls_error,
    )

    class Handle:
        def __init__(self, kind, opts):
            self.kind = kind
            self.opts = opts
            self.run_batch = self
            self.run_stream = self

        def remote_gen(self, *a, **kw):
            if self.kind == "deployed" and backend.deployed_error is not None:
                raise backend.deployed_error
            if "items" in kw:
                calls = (backend.deployed_batch_calls if self.kind == "deployed"
                         else backend.ephemeral_batch_calls)
                calls.append((self.opts, kw))
                fn = batch or backend.batch
                return iter(fn(kw))
            calls = (backend.deployed_stream_calls if self.kind == "deployed"
                     else backend.ephemeral_stream_calls)
            calls.append((self.opts, a, kw))
            if self.kind == "deployed":
                fn = deployed_stream or stream or backend.stream
            else:
                fn = ephemeral_stream or stream or backend.stream
            return iter(fn(a, kw))

    class Pool:
        def __init__(self, kind, opts):
            self.kind = kind
            self.opts = opts

        def __call__(self):
            return Handle(self.kind, self.opts)

    class Enhance:
        @classmethod
        def with_options(cls, **opts):
            backend.ephemeral_options.append(opts)
            return Pool("ephemeral", opts)

    class DeployedCls:
        def __call__(self):
            backend.deployed_options.append({})
            return Handle("deployed", {})

        def with_options(self, **opts):
            backend.deployed_options.append(opts)
            return Pool("deployed", opts)

    def deployed_cls():
        if backend.deployed_cls_error is not None:
            raise backend.deployed_cls_error
        return DeployedCls()

    class App:
        def run(self):
            class Ctx:
                def __enter__(self):
                    backend.app_runs += 1

                def __exit__(self, *exc):
                    return False
            return Ctx()

    fake = types.ModuleType("modal_app")
    fake.Enhance = Enhance
    fake.app = App()
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    monkeypatch.setattr(cli, "_deployed_cls", deployed_cls)
    backend.batch = lambda kw: []
    backend.stream = lambda a, kw: [("chunk", 0, 1, payload)]
    return backend


def _json(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- deploy command
def test_deploy_runs_modal_deploy_and_prints_app_id_url_and_hint(monkeypatch, capsys):
    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    seen = {}

    class R:
        returncode = 0
        stdout = ("\u2713 Created objects.\nApp deployed in 2.961s! \U0001f389\n"
                  "View Deployment: https://modal.com/apps/timmy6942025/deployed/"
                  "ap-DNTjAphgObxNeoqVI5Zr3P\n")
        stderr = ""

    def fake_run(cmd, **k):
        seen["cmd"] = cmd
        seen["kwargs"] = k
        return R()

    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["deploy"])
    out = capsys.readouterr().out
    assert rc == 0
    assert seen["cmd"][:2] == ["modal", "deploy"]
    assert seen["cmd"][2].endswith("modal_app.py")
    assert "ap-DNTjAphgObxNeoqVI5Zr3P" in out
    assert "https://modal.com/apps/timmy6942025/deployed/ap-DNTjAphgObxNeoqVI5Zr3P" in out
    assert "--deployed" in out and "REUSE_DEPLOYED=1" in out
    assert "reuse deploy --stop" in out


def test_deploy_looks_up_the_app_id_when_modal_prints_only_the_url(monkeypatch, capsys):
    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []

    class R:
        def __init__(self, returncode, stdout="", stderr=""):
            self.returncode, self.stdout, self.stderr = returncode, stdout, stderr

    def fake_run(cmd, **k):
        calls.append(cmd)
        if cmd[1:3] == ["app", "list"]:
            return R(0, json.dumps([
                {"app_id": "ap-old", "description": "reuse-server", "state": "stopped",
                 "created_at": "2026-12-23 22:40:23+00:00"},
                {"app_id": "ap-new", "description": "reuse-server", "state": "deployed",
                 "created_at": "2026-12-23 23:18:16+00:00"},
            ]))
        return R(0, "App deployed in 3.086s!\n"
                    "View Deployment: https://modal.com/apps/timmy6942025/main/deployed/reuse-server\n")

    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["deploy"])
    out = capsys.readouterr().out
    assert rc == 0
    assert calls[0][:2] == ["modal", "deploy"]
    assert calls[1] == ["modal", "app", "list", "--json"]
    assert "ap-new" in out
    assert "https://modal.com/apps/timmy6942025/main/deployed/reuse-server" in out


def test_deploy_stop_runs_modal_app_stop(monkeypatch, capsys):
    monkeypatch.delenv("REUSE_ALLOW_DEPLOY", raising=False)
    seen = {}

    class R:
        returncode = 0
        stdout = "Stopped app ap-DNTjAphgObxNeoqVI5Zr3P\n"
        stderr = ""

    def fake_run(cmd, **k):
        seen["cmd"] = cmd
        return R()

    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["deploy", "--stop"])
    out = capsys.readouterr().out
    assert rc == 0
    assert seen["cmd"] == ["modal", "app", "stop", "reuse-server", "-y"]
    assert "Stopped app" in out


def test_deploy_failure_reports_the_modal_error(monkeypatch, capsys):
    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")

    class R:
        returncode = 1
        stdout = ""
        stderr = "not signed in to Modal - run modal setup"

    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: R())
    rc = cli.main(["deploy"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "not signed in" in err


def test_deploy_stop_failure_reports_the_modal_error(monkeypatch, capsys):
    monkeypatch.delenv("REUSE_ALLOW_DEPLOY", raising=False)

    class R:
        returncode = 2
        stdout = ""
        stderr = "no such app"

    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: R())
    rc = cli.main(["deploy", "--stop"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "no such app" in err


def test_deploy_without_a_checkout_explains(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "cli.py"))
    rc = cli.main(["deploy"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "checkout" in err


def test_deploy_refused_by_default_with_local_only_message(monkeypatch, capsys):
    calls = []
    monkeypatch.delenv("REUSE_ALLOW_DEPLOY", raising=False)
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: calls.append(a))
    rc = cli.main(["deploy"])
    err = capsys.readouterr().err
    assert rc == 2
    assert calls == []
    assert "local-only" in err
    assert "never meant to be deployed" in err
    assert "REUSE_ALLOW_DEPLOY=1" in err
    assert "reuse web" in err
    assert "modal run" in err
    assert "reuse deploy --stop" in err


def test_deploy_web_refused_by_default(monkeypatch, capsys):
    calls = []
    monkeypatch.delenv("REUSE_ALLOW_DEPLOY", raising=False)
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: calls.append(a))
    rc = cli.main(["deploy", "--web", "--token", "s3cret"])
    err = capsys.readouterr().err
    assert rc == 2
    assert calls == []
    assert "local-only" in err
    assert "REUSE_ALLOW_DEPLOY=1" in err


@pytest.mark.parametrize("value", ["0", "false", "no", ""])
def test_deploy_opt_in_rejects_falsey_values(monkeypatch, capsys, value):
    calls = []
    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", value)
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: calls.append(a))
    rc = cli.main(["deploy"])
    err = capsys.readouterr().err
    assert rc == 2
    assert calls == []
    assert "local-only" in err


def test_deploy_allowed_with_opt_in(monkeypatch, capsys):
    calls = []

    class R:
        returncode = 0
        stdout = "App deployed in 1.0s!\n"
        stderr = ""

    def fake_run(cmd, **k):
        calls.append(cmd)
        return R()

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", fake_run)
    rc = cli.main(["deploy"])
    out = capsys.readouterr().out
    assert rc == 0
    assert calls[0][:2] == ["modal", "deploy"]
    assert "deployed reuse-server" in out


def test_deploy_help_states_local_only(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["deploy", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "local-only" in out
    assert "REUSE_ALLOW_DEPLOY=1" in out


@pytest.mark.parametrize("shell", ["bash", "zsh", "fish"])
def test_completions_note_deploy_is_local_only(shell, capsys):
    rc = cli.main(["completion", shell])
    out = capsys.readouterr().out
    assert rc == 0
    assert "local-only" in out


def test_agents_md_states_local_only_rule():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "local-only" in text.lower()
    assert "never meant to be deployed" in text
    assert "reuse web" in text
    assert "modal run" in text
    assert "REUSE_ALLOW_DEPLOY=1" in text
    assert "reuse deploy --stop" in text


@pytest.mark.parametrize("doc", [
    "README.md",
    "docs/web-console.md",
    "docs/performance.md",
    "docs/engineering-log.md",
    "skills/reuse/SKILL.md",
    "skills/reuse-batch/SKILL.md",
])
def test_docs_state_local_only_rule(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert "local-only" in text.lower()
    assert "never meant to be deployed" in text
    assert "reuse web" in text
    assert "modal run" in text
    assert "REUSE_ALLOW_DEPLOY=1" in text


def test_modal_cli_prefers_the_binary_then_the_module(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which",
                        lambda name: "/usr/bin/modal" if name == "modal" else None)
    assert cli._modal_cli() == ["/usr/bin/modal"]
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli._modal_cli() == [sys.executable, "-m", "modal"]


# ---------------------------------------------------------------- deployed path
def test_deployed_batch_uses_the_deployed_cls_without_app_run(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(monkeypatch, payload,
                          batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    data = json.loads(captured.out)
    assert data["done"] == 2 and data["failed"] == 0
    assert data["deployed"] is True
    assert backend.app_runs == 0
    assert backend.ephemeral_batch_calls == [] and backend.ephemeral_options == []
    assert len(backend.deployed_batch_calls) == 1
    assert backend.deployed_options == [{}]  # base class: shares the snapshot
    assert data["gpu_seconds"] == 4.0
    assert data["container_seconds"] == pytest.approx(3.0 + cli.DEPLOYED_STARTUP_S, abs=0.5)
    assert data["cost_usd"] == pytest.approx(
        cli.price_seconds(data["container_seconds"], "L40S"), abs=1e-3)
    assert (out / "a.enhanced.flac").read_bytes() == payload
    assert (out / "b.enhanced.flac").read_bytes() == payload
    assert "deployed app 'reuse-server'" in captured.err
    assert "scaledown idle" in captured.err


def test_reuse_deployed_env_selects_the_deployed_path(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("REUSE_DEPLOYED", "1")
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(monkeypatch, payload,
                          batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["done"] == 1 and data["deployed"] is True
    assert backend.app_runs == 0
    assert len(backend.deployed_batch_calls) == 1
    assert backend.ephemeral_batch_calls == []


def test_deployed_parallel_uses_the_deployed_cls_with_max_containers(tmp_path, monkeypatch,
                                                                     capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    barrier = threading.Barrier(2)

    def stream(a, kw):
        barrier.wait(timeout=5)
        yield from _stream_ok(a, kw, payload, elapsed=3.0)

    backend = _fake_modal(monkeypatch, payload, stream=stream)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["done"] == 2 and data["deployed"] is True
    assert backend.app_runs == 0
    assert backend.ephemeral_stream_calls == []
    assert len(backend.deployed_stream_calls) == 2
    assert any(o.get("max_containers") == 2 for o in backend.deployed_options)
    assert data["container_seconds"] == pytest.approx(
        2 * (3.0 + cli.DEPLOYED_STARTUP_S), abs=0.5)


def test_deployed_single_file_uses_the_deployed_cls_without_app_run(tmp_path, monkeypatch,
                                                                    capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.wav"
    payload = b"RIFF-fake-wav"
    backend = _fake_modal(monkeypatch, payload, stream=lambda a, kw: [
        json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0, "duration": 2.0}),
        ("chunk", 0, 1, payload)])
    rc = cli.main(["enhance", str(src), str(dst), "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["deployed"] is True
    assert backend.app_runs == 0
    assert backend.ephemeral_stream_calls == []
    assert len(backend.deployed_stream_calls) == 1
    assert backend.deployed_options == [{}]  # base class: shares the snapshot
    assert dst.read_bytes() == payload


def test_deployed_single_file_retries_a_transient_error_without_a_variant(tmp_path, monkeypatch,
                                                                          capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.wav"
    payload = b"RIFF-fake-wav"
    calls = {"n": 0}

    def stream(a, kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("container died")
        return [json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0,
                            "duration": 2.0}),
                ("chunk", 0, 1, payload)]

    backend = _fake_modal(monkeypatch, payload, stream=stream)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    rc = cli.main(["enhance", str(src), str(dst), "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["deployed"] is True
    assert calls["n"] == 2
    assert backend.deployed_options == [{}]
    assert backend.app_runs == 0
    assert dst.read_bytes() == payload


def test_deployed_h100_uses_a_gpu_variant(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.wav"
    payload = b"RIFF-fake-wav"
    backend = _fake_modal(monkeypatch, payload, stream=lambda a, kw: [
        json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0, "duration": 2.0}),
        ("chunk", 0, 1, payload)])
    rc = cli.main(["enhance", str(src), str(dst), "--deployed", "--gpu", "H100", "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["deployed"] is True and data["gpu"] == "H100"
    assert backend.deployed_options == [{"gpu": "H100"}]


# ---------------------------------------------------------------- fallback
def test_deployed_batch_falls_back_to_ephemeral_on_not_found(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError(
            "Lookup failed for Cls 'Enhance' from the 'reuse-server' app: not found"),
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["done"] == 1 and data["failed"] == 0
    assert data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_batch_calls) == 1
    assert "falling back to ephemeral" in captured.err
    assert "local-only" in captured.err
    assert "deploy it with" not in captured.err
    assert data["containers"] == 1 and data["distinct_containers"] == 1
    assert data["container_seconds"] == pytest.approx(3.0 + cli.STARTUP_S, abs=0.5)
    assert (out / "a.enhanced.flac").read_bytes() == payload


def test_deployed_batch_falls_back_on_a_connection_error(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=ConnectionError("connection refused"),
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["done"] == 1 and data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_batch_calls) == 1
    assert "falling back to ephemeral" in captured.err


def test_deployed_lookup_failure_at_resolution_falls_back(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_cls_error=NotFoundError("Lookup failed for Cls 'Enhance' ... not found"),
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["done"] == 1 and data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_batch_calls) == 1
    assert "falling back to ephemeral" in captured.err


def test_deployed_parallel_falls_back_and_resets_counters(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    lock = threading.Lock()
    started = {"n": 0}
    both = threading.Event()

    def stream(a, kw):
        with lock:
            started["n"] += 1
            if started["n"] >= 2:
                both.set()
        if not both.wait(timeout=5.0):
            raise RuntimeError("tasks did not start together")
        yield from _stream_ok(a, kw, payload, elapsed=3.0)

    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError("Lookup failed for Cls 'Enhance' ... not found"),
        stream=stream)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["done"] == 2 and data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_stream_calls) == 2
    assert data["containers"] == 2 and data["distinct_containers"] == 2
    assert data["container_seconds"] == pytest.approx(
        2 * (3.0 + cli.STARTUP_S), abs=0.5)
    assert "falling back to ephemeral" in captured.err


def test_deployed_parallel_transient_error_does_not_fall_back_while_other_succeeds(
        tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    calls = {"deployed": 0, "ephemeral": 0}

    def deployed_stream(a, kw):
        calls["deployed"] += 1
        if calls["deployed"] == 1:
            raise ConnectionError("connection reset by peer")
        time.sleep(0.4)
        return _stream_ok(a, kw, payload, elapsed=3.0)

    def ephemeral_stream(a, kw):
        calls["ephemeral"] += 1
        return _stream_ok(a, kw, payload, elapsed=3.0)

    backend = _fake_modal(monkeypatch, payload,
                          deployed_stream=deployed_stream,
                          ephemeral_stream=ephemeral_stream)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["done"] == 2 and data["failed"] == 0
    assert data["deployed"] is True
    assert calls["ephemeral"] == 0
    assert backend.app_runs == 0
    assert backend.ephemeral_stream_calls == []
    assert calls["deployed"] == 3  # two initial calls + one retry of the transient error
    assert (out / "a.enhanced.flac").read_bytes() == payload
    assert (out / "b.enhanced.flac").read_bytes() == payload


def test_deployed_parallel_not_found_does_not_fall_back_after_a_success(
        tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    calls = {"deployed": 0, "ephemeral": 0}

    def deployed_stream(a, kw):
        calls["deployed"] += 1
        if calls["deployed"] == 1:
            raise NotFoundError("Lookup failed for Cls 'Enhance' ... not found")
        time.sleep(0.2)
        return _stream_ok(a, kw, payload, elapsed=3.0)

    def ephemeral_stream(a, kw):
        calls["ephemeral"] += 1
        return _stream_ok(a, kw, payload, elapsed=3.0)

    backend = _fake_modal(monkeypatch, payload,
                          deployed_stream=deployed_stream,
                          ephemeral_stream=ephemeral_stream)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 1
    assert data["done"] == 1 and data["failed"] == 1
    assert data["deployed"] is True
    assert calls["ephemeral"] == 0
    assert backend.app_runs == 0
    assert backend.ephemeral_stream_calls == []
    assert calls["deployed"] == 2  # NotFound is not retried


def test_deployed_fallback_never_reruns_a_completed_file(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    monkeypatch.setenv("REUSE_BATCH_MB", "0")
    calls = {"cls": 0, "deployed": 0, "ephemeral": 0}

    class Handle:
        def __init__(self):
            self.run_batch = self

        def remote_gen(self, *a, **kw):
            calls["deployed"] += 1
            return iter(_batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))

    class Cls:
        def __call__(self):
            return Handle()

        def with_options(self, **opts):
            return self

    def deployed_cls():
        calls["cls"] += 1
        if calls["cls"] == 2:
            raise NotFoundError("Lookup failed for Cls 'Enhance' ... not found")
        return Cls()

    backend = _fake_modal(monkeypatch, payload,
                          batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    monkeypatch.setattr(cli, "_deployed_cls", deployed_cls)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    data = _json(capsys)
    assert rc == 1
    assert data["done"] == 1 and data["failed"] == 1
    assert data["deployed"] is True
    assert calls["deployed"] == 1
    assert calls["ephemeral"] == 0
    assert backend.app_runs == 0
    assert backend.ephemeral_batch_calls == []
    assert (out / "a.enhanced.flac").read_bytes() == payload


def test_deployed_single_file_falls_back_to_ephemeral(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.wav"
    payload = b"RIFF-fake-wav"
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError("Lookup failed for Cls 'Enhance' ... not found"),
        stream=lambda a, kw: [
            json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0,
                        "duration": 2.0}),
            ("chunk", 0, 1, payload)])
    rc = cli.main(["enhance", str(src), str(dst), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 0
    assert data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_stream_calls) == 1
    assert "falling back to ephemeral" in captured.err
    assert dst.read_bytes() == payload


def test_deployed_auth_error_does_not_fall_back(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=RuntimeError("not signed in to Modal - token invalid"))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 1
    assert "not signed in" in captured.err
    assert backend.app_runs == 0
    assert backend.ephemeral_batch_calls == []
    assert data["deployed"] is True
    assert data["failed"] == 1


def test_deployed_missing_classification():
    assert cli._is_deployed_missing(NotFoundError("Lookup failed for Cls 'Enhance'"))
    assert cli._is_deployed_missing(ConnectionError("connection refused"))
    assert cli._is_deployed_missing(TimeoutError("timed out"))
    assert not cli._is_deployed_missing(RuntimeError("not signed in to Modal - token invalid"))
    assert not cli._is_deployed_missing(RuntimeError("boom"))


def test_env_flag_parses_truthy_values(monkeypatch):
    for val in ("1", "true", "YES", "on"):
        monkeypatch.setenv("REUSE_DEPLOYED", val)
        assert cli._env_flag("REUSE_DEPLOYED") is True
    for val in ("", "0", "false", "no"):
        monkeypatch.setenv("REUSE_DEPLOYED", val)
        assert cli._env_flag("REUSE_DEPLOYED") is False


# ---------------------------------------------------------------- cost accounting
def _dry(capsys, f: Path, deployed: bool | None) -> dict:
    kw = dict(json=True, mono=False, amp="bf16", gpu="L40S", parallel=1,
              start=0.0, end=0.0, out_ext="flac")
    if deployed is not None:
        kw["deployed"] = deployed
    args = argparse.Namespace(**kw)
    rc = cli._estimate([f], {"sr": 48000, "window": 0.0, "hop": 0.0}, args,
                       durations={f: 10.0}, single=True)
    assert rc == 0
    return json.loads(capsys.readouterr().out)


def test_dry_run_deployed_uses_the_snapshot_startup(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("REUSE_DEPLOYED", raising=False)
    f = _wav(tmp_path / "a.wav", 10.0)
    eph = _dry(capsys, f, False)
    dep = _dry(capsys, f, True)
    assert eph["deployed"] is False and dep["deployed"] is True
    assert eph["startup_seconds"] == cli.STARTUP_S
    assert dep["startup_seconds"] == cli.DEPLOYED_STARTUP_S
    assert dep["wall_seconds"] == pytest.approx(
        eph["wall_seconds"] - (cli.STARTUP_S - cli.DEPLOYED_STARTUP_S), abs=0.15)
    assert dep["cost_usd"] < eph["cost_usd"]
    expected_delta = cli.price_seconds(cli.STARTUP_S - cli.DEPLOYED_STARTUP_S, "L40S")
    assert eph["cost_usd"] - dep["cost_usd"] == pytest.approx(expected_delta, abs=0.003)


def test_dry_run_env_deployed_uses_the_snapshot_startup(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("REUSE_DEPLOYED", "1")
    f = _wav(tmp_path / "a.wav", 10.0)
    dep = _dry(capsys, f, None)
    assert dep["deployed"] is True
    assert dep["startup_seconds"] == cli.DEPLOYED_STARTUP_S


def test_dry_run_human_output_notes_deployed_startup_and_scaledown(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("REUSE_DEPLOYED", raising=False)
    f = _wav(tmp_path / "a.wav", 10.0)
    args = argparse.Namespace(json=False, mono=False, amp="bf16", gpu="L40S", parallel=1,
                              start=0.0, end=0.0, out_ext="flac", deployed=True)
    rc = cli._estimate([f], {"sr": 48000, "window": 0.0, "hop": 0.0}, args,
                       durations={f: 10.0}, single=True)
    out = capsys.readouterr().out
    assert rc == 0
    assert "startup: 4 s \u00d7 1 container(s)" in out
    assert "scaledown idle" in out


def test_deployed_and_ephemeral_batch_differ_only_in_startup(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    payload = _payload(tmp_path)
    results = {}
    for deployed in (False, True):
        out = tmp_path / ("out-dep" if deployed else "out-eph")
        _fake_modal(monkeypatch, payload,
                    batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
        argv = ["enhance", str(folder), "--out-dir", str(out), "--json"]
        if deployed:
            argv.append("--deployed")
        assert cli.main(argv) == 0
        results[deployed] = json.loads(capsys.readouterr().out)
    eph, dep = results[False], results[True]
    assert eph["deployed"] is False and dep["deployed"] is True
    assert eph["gpu_seconds"] == dep["gpu_seconds"] == 2.0
    assert dep["container_seconds"] == pytest.approx(
        eph["container_seconds"] - (cli.STARTUP_S - cli.DEPLOYED_STARTUP_S), abs=0.2)
    assert eph["cost_usd"] > dep["cost_usd"]


def test_single_file_upload_error_is_reported_without_a_job(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", 1.0)
    dst = tmp_path / "out.wav"
    payload = b"RIFF-fake-wav"
    backend = _fake_modal(monkeypatch, payload, stream=lambda a, kw: [
        ("chunk", 0, 1, payload)])

    def boom(path, ext="flac"):
        raise OSError("disk gone")

    monkeypatch.setattr(cli, "_upload_payload", boom)
    rc = cli.main(["enhance", str(src), str(dst), "--json"])
    captured = capsys.readouterr()
    assert rc == 1
    assert "cannot read" in captured.err
    assert backend.ephemeral_stream_calls == []
    assert not dst.exists()


def test_deployed_batch_falls_back_when_a_file_fails_preflight(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "good.wav")
    (folder / "bad.wav").write_bytes(b"not audio")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError(
            "Lookup failed for Cls 'Enhance' from the 'reuse-server' app: not found"),
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 1  # bad.wav failed locally; good.wav still ran
    assert data["done"] == 1 and data["failed"] == 1
    assert data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_batch_calls) == 1
    assert "falling back to ephemeral" in captured.err
    assert (out / "good.enhanced.flac").read_bytes() == payload
    failed = data["failed_files"]
    assert any(Path(p).name == "bad.wav" and "unreadable" in msg
               for p, msg in failed.items())


def test_deployed_parallel_falls_back_when_a_file_fails_preflight(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "good.wav")
    (folder / "bad.wav").write_bytes(b"not audio")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError(
            "Lookup failed for Cls 'Enhance' from the 'reuse-server' app: not found"),
        stream=lambda a, kw: _stream_ok(a, kw, payload, elapsed=3.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 1
    assert data["done"] == 1 and data["failed"] == 1
    assert data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_stream_calls) == 1
    assert "falling back to ephemeral" in captured.err
    assert (out / "good.enhanced.flac").read_bytes() == payload


def test_deployed_batch_falls_back_when_a_prefetch_fails(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "good.wav", "bad.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        deployed_error=NotFoundError(
            "Lookup failed for Cls 'Enhance' from the 'reuse-server' app: not found"),
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    real_upload = cli._upload_payload

    def upload(path, out_ext="flac"):
        if path.name == "bad.wav":
            raise OSError(5, "Input/output error", str(path))
        return real_upload(path, out_ext)

    monkeypatch.setattr(cli, "_upload_payload", upload)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed", "--json"])
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert rc == 1
    assert data["done"] == 1 and data["failed"] == 1
    assert data["deployed"] is False
    assert backend.app_runs == 1
    assert len(backend.ephemeral_batch_calls) == 1
    assert (out / "good.enhanced.flac").read_bytes() == payload
    assert any(Path(p).name == "bad.wav" and "unreadable" in msg
               for p, msg in data["failed_files"].items())


def test_deployed_lowercase_l40s_uses_the_base_class(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _fake_modal(
        monkeypatch, payload,
        batch=lambda kw: _batch_ok(kw, payload, elapsed=3.0, gpu_s=2.0))
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--deployed",
                   "--gpu", "l40s", "--json"])
    assert rc == 0
    assert backend.deployed_options == [{}]
    assert backend.deployed_batch_calls[0][0] == {}
