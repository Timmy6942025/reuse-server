"""web/dev_server.py as a library: probe fallback, bounded job store, HTTP API.

The stub backend is the module default (only main() sets MODAL_MODE from
--stub/--modal), so the server is instantiated directly in a thread and the
fake walker is made instant by replacing dev_server's time reference.
"""
import json
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

import dev_server as ds  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    """Each test gets an empty job store; the module's state is restored after."""
    with ds.LOCK:
        jobs, files = dict(ds.JOBS), dict(ds.FILES)
        ds.JOBS.clear()
        ds.FILES.clear()
    yield
    with ds.LOCK:
        ds.JOBS.clear()
        ds.JOBS.update(jobs)
        ds.FILES.clear()
        ds.FILES.update(files)


class _FastTime:
    """dev_server.time replacement: sleeps are no-ops, everything else is real."""

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, _seconds):
        pass


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setattr(ds, "time", _FastTime())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ds.Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _request(url, method="GET", data=None, headers=None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read(), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def _wav_bytes(seconds: float = 1.0, sr: int = 8000) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


# ---------------------------------------------------------------- _probe_duration
def test_probe_duration_falls_back_to_size_for_non_audio():
    assert ds._probe_duration(b"definitely not audio") == pytest.approx(2.0)
    assert ds._probe_duration(b"\x00" * 120000) == pytest.approx(10.0)


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_probe_duration_reads_real_audio():
    assert ds._probe_duration(_wav_bytes(seconds=1.0)) == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------- _evict_locked
def test_evict_keeps_the_job_count_bounded():
    for i in range(ds.MAX_JOBS + 5):
        ds.JOBS[f"j{i:03d}"] = {"stage": "done"}
        ds.FILES[f"j{i:03d}"] = b"x" * 10

    ds._evict_locked()

    assert len(ds.JOBS) == ds.MAX_JOBS
    assert "j000" not in ds.JOBS          # oldest finished jobs go first
    assert f"j{ds.MAX_JOBS + 4:03d}" in ds.JOBS
    assert len(ds.FILES) == ds.MAX_JOBS   # audio evicted with its job


def test_evict_never_drops_a_live_job(monkeypatch):
    monkeypatch.setattr(ds, "MAX_STORE", 10)
    ds.JOBS["live"] = {"stage": "enhancing"}
    ds.FILES["live"] = b"x" * 100
    ds.JOBS["done"] = {"stage": "done"}
    ds.FILES["done"] = b"y" * 100

    ds._evict_locked()

    assert "done" not in ds.JOBS
    assert ds.JOBS["live"] == {"stage": "enhancing"}


def test_evict_enforces_the_byte_budget(monkeypatch):
    monkeypatch.setattr(ds, "MAX_STORE", 100)
    ds.JOBS["big"] = {"stage": "done"}
    ds.FILES["big"] = b"x" * 200

    ds._evict_locked()

    assert ds.JOBS == {} and ds.FILES == {}


# ---------------------------------------------------------------- HTTP API (stub)
def test_http_stub_job_lifecycle(http_server):
    payload = b"not really audio" * 500

    status, body, _ = _request(http_server + "/enhance?fmt=wav", "POST", payload)
    assert status == 200
    submitted = json.loads(body)
    assert submitted["gpu"] == "stub"
    job = submitted["job"]

    status, body, _ = _request(f"{http_server}/jobs/{job}")
    assert status == 200
    st = json.loads(body)
    assert st["stage"] in ("submitted", "decoding", "enhancing", "encoding", "done")

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http_server}/jobs/{job}")[1])
        if st["stage"] == "done":
            break
        time.sleep(0.01)
    assert st["stage"] == "done", st
    assert st["size"] == len(payload)
    assert st["fmt"] == "wav"

    status, data, headers = _request(f"{http_server}/jobs/{job}/result")
    assert status == 200
    assert data == payload                 # stub echoes the uploaded bytes
    assert headers["Content-Type"] == "audio/wav"


def test_http_result_before_done_is_409(http_server):
    with ds.LOCK:
        ds.JOBS["pending"] = {"stage": "enhancing"}

    status, body, _ = _request(f"{http_server}/jobs/pending/result")

    assert status == 409
    assert json.loads(body)["detail"] == "job not finished"


def test_http_unknown_job(http_server):
    status, body, _ = _request(f"{http_server}/jobs/nope")
    assert status == 200
    assert json.loads(body) == {"stage": "unknown"}
    assert _request(f"{http_server}/jobs/nope/result")[0] == 409


@pytest.mark.parametrize("path", [
    "/media/../cli.py",          # parent traversal out of web/
    "/media//etc/passwd",        # absolute path override
    "/media/does-not-exist.wav",
    "/media/%2e%2e/cli.py",      # encoded traversal is not decoded: stays contained
])
def test_media_traversal_and_missing_files_are_404(http_server, path):
    assert _request(http_server + path)[0] == 404


def test_media_serves_files_inside_web_root_with_ranges(http_server):
    status, data, headers = _request(http_server + "/media/index.html")
    assert status == 200
    assert data == (ds.ROOT / "index.html").read_bytes()
    assert headers["Accept-Ranges"] == "bytes"

    status, part, headers = _request(http_server + "/media/index.html",
                                    headers={"Range": "bytes=0-9"})
    assert status == 206
    assert part == data[:10]
    assert headers["Content-Range"] == f"bytes 0-9/{len(data)}"


def test_modal_cmd_prefers_the_cli_binary(monkeypatch):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "web"))
    import dev_server

    monkeypatch.setattr(dev_server.shutil, "which", lambda name: "/usr/local/bin/modal")
    assert dev_server._modal_cmd("token", "new") == ["/usr/local/bin/modal", "token", "new"]

    monkeypatch.setattr(dev_server.shutil, "which", lambda name: None)
    cmd = dev_server._modal_cmd("token", "new")
    assert cmd[1:] == ["-m", "modal", "token", "new"]


def test_reuse_cmd_prefers_the_cli_binary(monkeypatch):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "web"))
    import dev_server

    monkeypatch.setattr(dev_server.shutil, "which", lambda name: "/usr/local/bin/reuse")
    assert dev_server._reuse_cmd("enhance") == ["/usr/local/bin/reuse", "enhance"]

    monkeypatch.setattr(dev_server.shutil, "which", lambda name: None)
    cmd = dev_server._reuse_cmd("enhance")
    assert cmd[1:] == ["-m", "cli", "enhance"]
