"""web/dev_server.py as a library: probe fallback, bounded job store, HTTP API.

The stub backend is the module default (only main() sets MODAL_MODE from
--stub/--modal), so the server is instantiated directly in a thread and the
fake walker is made instant by replacing dev_server's time reference.
"""
import concurrent.futures
import json
import io
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

import dev_server as ds  # noqa: E402


@pytest.fixture(autouse=True)
def clean_state():
    """Each test gets an empty job store; the module's state is restored after."""
    with ds.LOCK:
        jobs, files = dict(ds.JOBS), dict(ds.FILES)
        job_files = dict(ds.JOB_FILES)
        batches = dict(ds.BATCHES)
        ingests = dict(ds.INGESTS)
        canceled, procs, link = set(ds.CANCELED), dict(ds.PROCS), dict(ds.LINK)
        deleted, deleted_dirs = set(ds.DELETED), dict(ds.DELETED_BATCH_DIRS)
        fail_once = set(ds.STUB_FAIL_ONCE)
        yt_fail_once = set(ds.STUB_YT_FAIL_ONCE)
        ds.STUB_FAIL_ONCE.clear()
        ds.STUB_YT_FAIL_ONCE.clear()
        ds.JOBS.clear()
        ds.FILES.clear()
        ds.JOB_FILES.clear()
        ds.BATCHES.clear()
        ds.INGESTS.clear()
        ds.CANCELED.clear()
        ds.DELETED.clear()
        ds.DELETED_BATCH_DIRS.clear()
        ds.PROCS.clear()
        ds._RATE_BUCKETS.clear()
    yield
    with ds.LOCK:
        for b in ds.BATCHES.values():  # no temp dir left behind by a test batch
            if b.get("dir"):
                shutil.rmtree(b["dir"], ignore_errors=True)
        for r in ds.INGESTS.values():  # nor by a YouTube download
            if r.get("dir"):
                shutil.rmtree(r["dir"], ignore_errors=True)
        ds.BATCHES.clear()
        ds.BATCHES.update(batches)
        ds.INGESTS.clear()
        ds.INGESTS.update(ingests)
    with ds.LOCK:
        ds.JOBS.clear()
        ds.JOBS.update(jobs)
        ds.FILES.clear()
        ds.FILES.update(files)
        ds.JOB_FILES.clear()
        ds.JOB_FILES.update(job_files)
        ds.CANCELED.clear()
        ds.CANCELED.update(canceled)
        ds.DELETED.clear()
        ds.DELETED.update(deleted)
        ds.DELETED_BATCH_DIRS.clear()
        ds.DELETED_BATCH_DIRS.update(deleted_dirs)
        ds.PROCS.clear()
        ds.PROCS.update(procs)
        ds.LINK.clear()
        ds.LINK.update(link)
        ds.STUB_FAIL_ONCE.clear()
        ds.STUB_FAIL_ONCE.update(fail_once)
        ds.STUB_YT_FAIL_ONCE.clear()
        ds.STUB_YT_FAIL_ONCE.update(yt_fail_once)
        ds._RATE_BUCKETS.clear()


class _FastTime:
    """dev_server.time replacement: sleeps are no-ops, everything else is real."""

    def __getattr__(self, name):
        return getattr(time, name)

    def sleep(self, _seconds):
        pass


@pytest.fixture
def http_server(monkeypatch):
    monkeypatch.setattr(ds, "time", _FastTime())
    srv = ds._Server(("127.0.0.1", 0), ds.Handler)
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


def test_server_bind_skips_the_reverse_dns_lookup(monkeypatch):
    import socket as socket_mod

    def boom(*args, **kwargs):
        raise AssertionError("server_bind must not call socket.getfqdn")

    monkeypatch.setattr(socket_mod, "getfqdn", boom)
    srv = ds._Server(("127.0.0.1", 0), ds.Handler)
    try:
        assert srv.server_name == "127.0.0.1"
        assert srv.server_port == srv.server_address[1] > 0
    finally:
        srv.server_close()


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


def test_console_html_and_static_media_are_not_cached(http_server):
    for path in ("/", "/index.html", "/media/index.html"):
        status, body, headers = _request(http_server + path)
        assert status == 200, path
        assert headers.get("Cache-Control") == "no-store", (path, headers)
    status, _, headers = _request(http_server + "/", method="HEAD")
    assert status == 200 and headers.get("Cache-Control") == "no-store"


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


# ---------------------------------------------------------------- hardening
def test_job_sub_routes_are_exact(http_server):
    assert _request(http_server + "/jobs/abc/extra")[0] == 404
    assert _request(http_server + "/jobs/abc/result/extra")[0] == 404
    assert _request(http_server + "/jobs/nope")[0] == 200  # the exact route still answers


def test_short_body_is_rejected(http_server):
    import socket
    host, port = http_server.removeprefix("http://").split(":")
    with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as s:
        s.sendall(b"POST /enhance HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 10\r\n\r\nabc")
        s.shutdown(socket.SHUT_WR)
        resp = b""
        while chunk := s.recv(4096):
            resp += chunk
    assert b" 400 " in resp.split(b"\r\n")[0]
    assert ds.JOBS == {}  # the truncated job was never created


def test_cancel_before_the_process_exists_is_remembered(http_server):
    ds.JOBS["early"] = {"stage": "submitted"}
    code, body, _ = _request(http_server + "/jobs/early/cancel", method="POST", data=b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    assert "early" in ds.CANCELED  # the runner sees it once it spawns


def test_cancel_an_unknown_job_is_a_no_op(http_server):
    code, body, _ = _request(http_server + "/jobs/ghost/cancel", method="POST", data=b"")
    assert code == 200 and json.loads(body)["cancelled"] is False
    assert "ghost" not in ds.CANCELED


def test_cross_origin_requests_are_refused(http_server):
    import http.client
    host, port = http_server.removeprefix("http://").split(":")
    # DNS rebinding: a foreign Host on a connection to 127.0.0.1
    c = http.client.HTTPConnection(host, int(port), timeout=10)
    c.request("GET", "/jobs/nope", headers={"Host": "evil.example"})
    r = c.getresponse()
    assert r.status == 403
    r.read()
    c.close()
    # CSRF: a foreign page's Origin
    assert _request(http_server + "/jobs/nope", headers={"Origin": "http://evil.example"})[0] == 403
    # the console's own origin still works
    own = f"http://{host}:{port}"
    assert _request(http_server + "/jobs/nope", headers={"Origin": own})[0] == 200


def test_metadata_probe_failure_keeps_the_result(monkeypatch):
    cmd_seen = {}

    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            cmd_seen["cmd"] = cmd
            # dst follows "enhance": [reuse, enhance, src, dst, ...] or [python, -m, cli, enhance, src, dst, ...]
            i = cmd.index("enhance")
            Path(cmd[i + 2]).write_bytes(b"FLACDATA")  # what the CLI would have written
            self.stdout = io.StringIO("  [1/1] progress 100.0%\n")

        def poll(self):
            return 0

        def wait(self):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(ds, "_probe", lambda p: (_ for _ in ()).throw(KeyError("format")))
    ds.JOBS["j1"] = {"stage": "submitted"}

    ds._run_modal_job("j1", b"audio", ".wav", {})

    assert ds.JOBS["j1"]["stage"] == "done"   # ffprobe failing must not discard the audio
    assert ds.FILES["j1"] == b"FLACDATA"
    assert "--progress" in cmd_seen["cmd"]     # the console parses the bar


# ---------------------------------------------------------------- batch API
def _batch(http, names, payloads=None, **params):
    """Create a batch and upload its files; returns (batch id, status json)."""
    qs = "&".join(f"filename={n}" for n in names)
    for k, v in params.items():
        qs += f"&{k}={v}"
    code, body, _ = _request(f"{http}/batch?{qs}", "POST", b"")
    assert code == 200, body
    batch = json.loads(body)["batch"]
    for i, data in enumerate(payloads if payloads is not None else [_wav_bytes(0.2)] * len(names)):
        code, body, _ = _request(f"{http}/batch/{batch}/upload?index={i}", "POST", data)
        assert code == 200, body
    return batch


def _wait_stage(http, batch, want=("done", "error", "cancelled"), timeout=10):
    deadline = time.monotonic() + timeout
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http}/batch/{batch}")[1])
        if st["stage"] in want:
            return st
        time.sleep(0.01)
    raise AssertionError(f"batch never reached {want}: {st}")


def test_http_batch_stub_lifecycle(http_server):
    payloads = [_wav_bytes(0.3), _wav_bytes(0.2), _wav_bytes(0.1)]
    batch = _batch(http_server, ["a.wav", "b.wav", "c.wav"], payloads)
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200

    st = _wait_stage(http_server, batch)
    assert st["stage"] == "done" and st["total"] == 3 and st["done"] == 3 and st["failed"] == 0
    assert [f["status"] for f in st["files"]] == ["done"] * 3
    assert st["files"][0]["progress"] == 1.0
    assert st["elapsed"] >= 0 and st["audio"] > 0
    with ds.LOCK:
        assert all(f["data"] is None for f in ds.BATCHES[batch]["files"])

    status, data, headers = _request(f"{http_server}/batch/{batch}/file/1/result")
    assert status == 200 and data == payloads[1]      # the stub echoes each input
    assert headers["Content-Type"] == "audio/wav"
    status, part, headers = _request(f"{http_server}/batch/{batch}/file/1/result",
                                     headers={"Range": "bytes=0-9"})
    assert status == 206 and part == payloads[1][:10]


def test_batch_start_needs_every_upload(http_server):
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(body)["batch"]
    _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", _wav_bytes(0.1))

    code, body, _ = _request(f"{http_server}/batch/{batch}/start", "POST", b"")

    assert code == 409
    assert "still uploading" in json.loads(body)["detail"]
    assert json.loads(_request(f"{http_server}/batch/{batch}")[1])["stage"] == "collecting"


def test_batch_upload_validation(http_server):
    batch = _batch(http_server, ["a.wav", "b.wav"], [_wav_bytes(0.1), _wav_bytes(0.1)])

    assert _request(f"{http_server}/batch/{batch}/upload?index=7", "POST", b"x")[0] == 400
    assert _request(f"{http_server}/batch/{batch}/upload?index=nope", "POST", b"x")[0] == 400
    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"x")
    assert code == 409 and json.loads(body)["detail"] == "file already uploaded"

    _request(f"{http_server}/batch/{batch}/start", "POST", b"")
    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=1", "POST", b"x")
    assert code == 409 and json.loads(body)["detail"] == "batch already started"


def test_batch_creation_needs_filenames_and_is_capped(http_server):
    assert _request(f"{http_server}/batch", "POST", b"")[0] == 400
    names = "&".join(f"filename={i}.wav" for i in range(ds.MAX_BATCH_FILES + 1))
    code, body, _ = _request(f"{http_server}/batch?{names}", "POST", b"")
    assert code == 400 and "at most" in json.loads(body)["detail"]


def test_batch_unknown_id_is_404(http_server):
    assert _request(f"{http_server}/batch/nope")[0] == 404
    assert _request(f"{http_server}/batch/nope/file/0/result")[0] == 404
    assert _request(f"{http_server}/batch/nope/start", "POST", b"")[0] == 404


def test_batch_result_before_the_run_is_409(http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    assert _request(f"{http_server}/batch/{batch}/file/0/result")[0] == 409


def test_batch_cancel_before_the_runner_spawns(http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    code, body, _ = _request(f"{http_server}/batch/{batch}/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    st = json.loads(_request(f"{http_server}/batch/{batch}")[1])
    assert st["stage"] == "cancelled"
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 409


def test_batch_cancel_mid_run_sends_sigint(http_server):
    class FakeProc:
        def __init__(self):
            self.signals = []

        def poll(self):
            return None

        def send_signal(self, sig):
            self.signals.append(sig)

        def kill(self):
            pass

    proc = FakeProc()
    ds.JOBS.pop("x", None)
    with ds.LOCK:
        ds.BATCHES["busy"] = {"stage": "running", "files": [], "dir": "", "params": {},
                              "fmt": "flac", "gpu": "L40S"}
        ds.PROCS["busy"] = proc

    code, body, _ = _request(f"{http_server}/batch/busy/cancel", "POST", b"")

    assert code == 200 and json.loads(body)["cancelled"] is True
    assert proc.signals == [signal.SIGINT]
    assert "busy" in ds.CANCELED  # the runner sees it at its next tick


def test_batch_delete_frees_the_store_and_its_results(http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    _request(f"{http_server}/batch/{batch}/start", "POST", b"")
    _wait_stage(http_server, batch)
    out_dir = Path(ds.BATCHES[batch]["dir"])

    code, body, _ = _request(f"{http_server}/batch/{batch}", "DELETE")

    assert code == 200 and json.loads(body)["deleted"] is True
    assert batch not in ds.BATCHES and not out_dir.exists()
    assert _request(f"{http_server}/batch/{batch}")[0] == 404


def test_delete_job_frees_its_bytes(http_server):
    with ds.LOCK:
        ds.JOBS["gone"] = {"stage": "done"}
        ds.FILES["gone"] = b"x" * 10

    code, body, _ = _request(f"{http_server}/jobs/gone", "DELETE")

    assert code == 200 and json.loads(body)["deleted"] is True
    assert "gone" not in ds.JOBS and "gone" not in ds.FILES
    assert json.loads(_request(f"{http_server}/jobs/gone")[1]) == {"stage": "unknown"}


def test_store_clear_keeps_live_work(http_server):
    with ds.LOCK:
        ds.JOBS["old"] = {"stage": "done"}
        ds.FILES["old"] = b"x" * 10
        ds.JOBS["live"] = {"stage": "enhancing"}
        ds.FILES["live"] = b"y" * 10
        ds.BATCHES["b"] = {"stage": "done", "files": [], "dir": "", "params": {},
                           "fmt": "flac", "gpu": "L40S"}

    code, body, _ = _request(f"{http_server}/store/clear", "POST", b"")

    assert code == 200
    assert json.loads(body)["freed"] == 10
    assert "old" not in ds.JOBS and "b" not in ds.BATCHES
    assert ds.FILES.get("live") == b"y" * 10


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX pty and signals")
def test_serving_line_is_a_clickable_terminal_link():
    import os
    import pty
    import select as _select
    import signal as _signal
    import socket as _socket

    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    master, slave = pty.openpty()
    p = subprocess.Popen([sys.executable, str(ds.ROOT / "dev_server.py"), "--port", str(port)],
                         stdout=slave, stderr=slave, start_new_session=True)
    os.close(slave)
    try:
        buf = b""
        deadline = time.time() + 10
        while time.time() < deadline and b"serving" not in buf:
            r, _, _ = _select.select([master], [], [], 0.2)
            if r:
                try:
                    buf += os.read(master, 4096)
                except OSError:
                    break
        os.killpg(p.pid, _signal.SIGINT)
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            os.killpg(p.pid, _signal.SIGKILL)
            p.wait()
        os.close(master)
    text = buf.decode(errors="replace")
    assert f"\x1b]8;;http://127.0.0.1:{port}\x1b\\" in text
    assert "\x1b[4m" in text


@pytest.mark.skipif(sys.platform == "win32", reason="send_signal(SIGINT) is not supported on Windows")
def test_ctrl_c_shuts_down_without_a_traceback():
    import signal as _signal
    import socket as _socket

    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    exe = [sys.executable, str(ds.ROOT / "dev_server.py"), "--port", str(port)]
    p = subprocess.Popen(exe, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 10
        while time.time() < deadline and p.poll() is None:
            try:
                with _socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        p.send_signal(_signal.SIGINT)
        out, err = p.communicate(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
            p.communicate()
    assert p.returncode == 0, (p.returncode, out, err)
    assert "stopped" in out
    assert "Traceback" not in err and "KeyboardInterrupt" not in err


def test_store_view_reports_the_budget(monkeypatch, http_server):
    monkeypatch.setattr(ds, "MAX_STORE", 1234)
    with ds.LOCK:
        ds.FILES["j"] = b"x" * 10

    st = json.loads(_request(f"{http_server}/store")[1])

    assert st == {"bytes": 10, "max": 1234, "max_file": ds.MAX_BODY,
                  "jobs": 0, "batches": 0, "batch_bytes": 256 * 1048576}
    monkeypatch.setenv("REUSE_BATCH_MB", "0")
    assert json.loads(_request(f"{http_server}/store")[1])["batch_bytes"] == 0
    monkeypatch.setenv("REUSE_BATCH_MB", "64")
    assert json.loads(_request(f"{http_server}/store")[1])["batch_bytes"] == 64 * 1048576


def test_batch_upload_over_the_store_budget_is_507(monkeypatch, http_server):
    monkeypatch.setattr(ds, "MAX_STORE", 10)
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(body)["batch"]

    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"x" * 200)

    assert code == 507 and "storage is full" in json.loads(body)["detail"]


def test_eviction_keeps_a_just_finished_result(monkeypatch):
    monkeypatch.setattr(ds, "MAX_STORE", 10)
    with ds.LOCK:
        ds.JOBS["fresh"] = {"stage": "done", "finished": time.time()}
        ds.FILES["fresh"] = b"x" * 100
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600}
        ds.FILES["old"] = b"y" * 100

    ds._evict_locked()

    assert "fresh" in ds.JOBS                 # the page may still be fetching it
    assert "old" not in ds.JOBS and "old" not in ds.FILES


def test_evict_caps_finished_batches_and_removes_their_dirs(monkeypatch, http_server):
    monkeypatch.setattr(ds, "MAX_BATCHES", 3)
    dirs = {}
    with ds.LOCK:
        for i in range(3):
            d = tempfile.mkdtemp(prefix="reuse_test_batch_")
            (Path(d) / "out").mkdir()
            (Path(d) / "out" / "0001.enhanced.flac").write_bytes(b"x")
            dirs[f"old{i}"] = d
            ds.BATCHES[f"old{i}"] = {
                "stage": "done", "dir": d, "params": {}, "fmt": "flac", "gpu": "L40S",
                "created": time.time() - 100 + i, "started": time.time() - 100,
                "finished": time.time() - 3600, "elapsed": 1.0, "index": 0, "message": "",
                "log": [], "files": [{"name": "a.wav", "suffix": ".wav", "size": 1,
                                      "status": "done", "progress": 1.0, "error": "",
                                      "duration": 1.0, "data": None, "out_path": "",
                                      "out_size": 1, "fmt": "flac"}],
            }

    code, body, _ = _request(f"{http_server}/batch?filename=new.wav", "POST", b"")

    assert code == 200
    assert json.loads(body)["batch"] in ds.BATCHES
    assert len(ds.BATCHES) == 3                      # capped at MAX_BATCHES
    assert "old0" not in ds.BATCHES                  # oldest finished batch evicted first
    assert not Path(dirs["old0"]).exists()           # its temp dir went with it
    assert "old1" in ds.BATCHES and "old2" in ds.BATCHES
    assert Path(dirs["old1"]).exists()


def test_evict_keeps_a_just_finished_batch(monkeypatch):
    monkeypatch.setattr(ds, "MAX_BATCHES", 1)
    with ds.LOCK:
        ds.BATCHES["fresh"] = {"stage": "done", "finished": time.time(), "dir": "", "files": []}
        ds.BATCHES["old"] = {"stage": "done", "finished": time.time() - 3600, "dir": "", "files": []}

    ds._evict_locked()

    assert "fresh" in ds.BATCHES and "old" not in ds.BATCHES


# ---------------------------------------------------------------- batch runner
def test_parse_progress_reads_the_cli_bar():
    assert ds._parse_progress("  [3/12] ████░░░░ 45.0%   12.0/30.0 s   ") == (3, 0.45)
    # IMPL-ORCH may append fields after the percentage: order must still win
    assert ds._parse_progress("[2/9] ██ 12.5%  4.0/30.0 s · eta 1:20 · take.wav") == (2, 0.125)
    assert ds._parse_progress("[1/1] 100%") == (1, 1.0)
    assert ds._parse_progress("  take.wav -> /tmp/out/take.enhanced.flac") is None
    assert ds._parse_progress("batch done in 3 s: 2 enhanced, 0 failed") is None


def test_batch_deadline_scales_with_the_audio():
    short = ds._batch_deadline([1.0, 2.0])
    long = ds._batch_deadline([3600.0])
    assert short == 1800                       # never less than the old flat 30 min
    assert long > short and long <= 4 * 3600
    assert ds._batch_deadline([1e9]) == 4 * 3600


def _fake_batch(monkeypatch, writes):
    """A fake `reuse enhance …` process: `writes(cmd)` decides which outputs exist."""
    seen = {}

    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd
            seen["env"] = kw.get("env") or {}
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            writes(cmd, out_dir)
            self.stdout = io.StringIO(
                "\n[1/3] ████░░░░ 45.0%   12.0/30.0 s   \n"
                "[2/3] ██░░░░░░ 20.0%   3.0/15.0 s   \n")
            self.killed = False

        def poll(self):
            return 0

        def wait(self):
            return self.returncode

        def send_signal(self, sig):
            pass

        def kill(self):
            self.killed = True

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    return seen


def _make_batch(names, payloads, **params):
    with ds.LOCK:
        ds.BATCHES["b1"] = {
            "stage": "queued", "dir": tempfile.mkdtemp(prefix="reuse_test_batch_"),
            "params": params, "fmt": "flac", "gpu": "L40S", "created": time.time(),
            "started": time.time(), "elapsed": 0.0, "index": 0, "message": "", "log": [],
            "files": [{"name": n, "suffix": Path(n).suffix, "size": len(p), "status": "pending",
                       "progress": 0.0, "error": "", "duration": 1.0, "data": p,
                       "out_path": "", "out_size": 0, "fmt": "flac"}
                      for n, p in zip(names, payloads)],
        }
    return ds.BATCHES["b1"]


def test_modal_batch_runs_one_process_for_the_queue(monkeypatch):
    def writes(cmd, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in (1, 2, 3):  # the CLI names outputs after the staged inputs
            (out_dir / f"{i:04d}.enhanced.flac").write_bytes(b"FLAC" + bytes([i]))

    seen = _fake_batch(monkeypatch, writes)
    b = _make_batch(["a.wav", "b.wav", "c.wav"], [b"A", b"B", b"C"], sr=48000, gpu="L40S")
    batch_dir = b["dir"]

    ds._run_modal_batch("b1")

    cmd = seen["cmd"]
    assert cmd[cmd.index("enhance") + 1:cmd.index("enhance") + 4] == [
        str(Path(batch_dir) / "in" / "0001.wav"), str(Path(batch_dir) / "in" / "0002.wav"),
        str(Path(batch_dir) / "in" / "0003.wav")]
    assert "--out-dir" in cmd and "--progress" in cmd and "--out-ext" in cmd
    assert seen["env"].get("REUSE_CONSOLE_SYNC") == "0"  # the web owns its result row
    st = ds._batch_view(ds.BATCHES["b1"])
    assert st["stage"] == "done" and st["done"] == 3 and st["failed"] == 0
    assert b["files"][1]["out_path"].endswith("0002.enhanced.flac")
    assert b["files"][0]["data"] is None      # staged to disk, not held twice
    assert Path(b["files"][0]["out_path"]).read_bytes() == b"FLAC\x01"


def test_sr_arg_keeps_auto_rate_zero():
    assert ds._sr_arg({"sr": 0}) == "0"
    assert ds._sr_arg({"sr": "0"}) == "0"
    assert ds._sr_arg({"sr": "44100"}) == "44100"
    assert ds._sr_arg({"sr": None}) == "0"
    assert ds._sr_arg({"sr": ""}) == "0"
    assert ds._sr_arg({}) == "0"


def test_modal_batch_auto_rate_is_passed_through(monkeypatch):
    def writes(cmd, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "0001.enhanced.flac").write_bytes(b"OK")

    seen = _fake_batch(monkeypatch, writes)
    for params, want in (({"sr": 0}, "0"), ({"sr": "0"}, "0"), ({}, "0")):
        _make_batch(["a.wav"], [b"A"], gpu="L40S", **params)
        ds._run_modal_batch("b1")
        cmd = seen["cmd"]
        assert cmd[cmd.index("--sr") + 1] == want


def test_modal_job_auto_rate_is_passed_through(monkeypatch):
    seen = {}

    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd
            seen["env"] = kw.get("env") or {}
            i = cmd.index("enhance")
            Path(cmd[i + 2]).write_bytes(b"FLACDATA")
            self.stdout = io.StringIO("[1/1] 100%\n")

        def poll(self):
            return 0

        def wait(self):
            return 0

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(ds, "_probe", lambda p: (0.0, 0, 0))
    for params, want in (({"sr": 0}, "0"), ({"sr": "0"}, "0"), ({}, "0")):
        ds.JOBS["j1"] = {"stage": "submitted"}
        ds._run_modal_job("j1", b"audio", ".wav", params)
        cmd = seen["cmd"]
        assert cmd[cmd.index("--sr") + 1] == want
        assert seen["env"].get("REUSE_CONSOLE_SYNC") == "0"  # no duplicate result row


def test_modal_batch_progress_lines_update_per_file_state(monkeypatch):
    def writes(cmd, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)

    _fake_batch(monkeypatch, writes)
    b = _make_batch(["a.wav", "b.wav", "c.wav"], [b"A", b"B", b"C"])

    ds._run_modal_batch("b1")

    # the bar reported 45 % of file 1 then 20 % of file 2; with no outputs at all
    # nothing is done, so the batch is an error rather than a silent success
    assert b["files"][0]["progress"] == 0.45
    assert b["files"][1]["progress"] == 0.2
    assert [f["status"] for f in b["files"]] == ["error"] * 3
    assert ds._batch_view(b)["stage"] == "error"


def test_modal_batch_keeps_good_files_when_some_fail(monkeypatch):
    def writes(cmd, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "0001.enhanced.flac").write_bytes(b"OK")
        (out_dir / "0003.enhanced.flac").write_bytes(b"")  # empty output: not done

    _fake_batch(monkeypatch, writes)
    b = _make_batch(["a.wav", "b.wav", "c.wav"], [b"A", b"B", b"C"])

    ds._run_modal_batch("b1")
    st = ds._batch_view(b)

    assert st["stage"] == "done" and st["done"] == 1 and st["failed"] == 2
    assert b["files"][1]["error"] == "no output produced"


def test_modal_batch_reports_a_failed_run(monkeypatch):
    class FakeProc:
        returncode = 2
        stdout = io.StringIO("error: not signed in - run `modal setup`\n")

        def __init__(self, cmd, **kw):
            pass

        def poll(self):
            return 2

        def wait(self):
            return 2

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    b = _make_batch(["a.wav"], [b"A"])

    ds._run_modal_batch("b1")

    st = ds._batch_view(b)
    assert st["stage"] == "error"
    assert "not signed in" in st["message"]


def test_modal_batch_honours_a_cancel_before_spawn():
    b = _make_batch(["a.wav"], [b"A"])
    with ds.LOCK:
        ds.CANCELED.add("b1")

    ds._run_modal_batch("b1")

    assert b["stage"] == "cancelled"
    assert "b1" not in ds.CANCELED


def test_cancelled_batch_marks_unfinished_files_cancelled():
    b = _make_batch(["a.wav", "b.wav", "c.wav", "d.wav"], [b"A", b"B", b"C", b"D"])
    out_dir = Path(b["dir"]) / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "0001.enhanced.flac").write_bytes(b"OK")
    b["files"][0]["status"] = "done"
    b["files"][1]["status"] = "running"
    b["files"][2]["status"] = "pending"
    b["files"][3].update(status="error", error="decode failed")  # failed before the cancel

    ds._settle_outputs("b1", out_dir, cancelled=True)

    st = ds._batch_view(b)
    assert st["stage"] == "cancelled"
    assert [f["status"] for f in st["files"]] == ["done", "cancelled", "cancelled", "error"]
    assert [f["error"] for f in st["files"]] == ["", "", "", "decode failed"]


def test_modal_batch_cancel_mid_run_marks_unfinished_files_cancelled(monkeypatch):
    class FakeProc:
        returncode = 1

        def __init__(self, cmd, **kw):
            self.stdout = io.StringIO("[1/3] ████░░░░ 45.0%   12.0/30.0 s   \n")

        def poll(self):
            return 1

        def wait(self):
            with ds.LOCK:
                ds.CANCELED.add("b1")  # the cancel endpoint remembered the request
            return 1

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    b = _make_batch(["a.wav", "b.wav", "c.wav"], [b"A", b"B", b"C"])

    ds._run_modal_batch("b1")

    st = ds._batch_view(b)
    assert st["stage"] == "cancelled"
    assert [f["status"] for f in st["files"]] == ["cancelled"] * 3
    assert all(f["error"] == "" for f in st["files"])
    assert "b1" not in ds.CANCELED



@pytest.mark.parametrize("line,want", [
    ("  a.wav -> /tmp/out/0001.enhanced.flac  (15.0 s audio · 3.4 s gpu)",
     (0, "/tmp/out/0001.enhanced.flac")),
    ("b.wav -> /tmp/out/0002.enhanced.mp3", (1, "/tmp/out/0002.enhanced.mp3")),
    ("C:\\Users\\x\\a.wav -> C:\\Temp\\0003.enhanced.flac  (1.0 s audio · 0.1 s gpu)",
     (2, "C:\\Temp\\0003.enhanced.flac")),
    ("[1/2] ████ 50.0% 1.0/2.0 s", None),
    ("0001.wav: decode failed", None),
    ("batch done in 3 s: 2 enhanced, 0 failed", None),
])
def test_parse_done_reads_the_cli_completion_line(line, want):
    assert ds._parse_done(line) == want


def test_batch_note_marks_a_finished_file_done_before_the_batch_ends(http_server):
    b = _make_batch(["a.wav", "b.wav"], [b"A", b"B"])
    b["stage"] = "running"
    out_dir = Path(b["dir"]) / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "0001.enhanced.flac"
    out.write_bytes(b"FLAC-ONE")

    ds._batch_note("b1", f"  a.wav -> {out}  (15.0 s audio · 3.4 s gpu)")

    assert b["files"][0]["status"] == "done" and b["files"][0]["progress"] == 1.0
    assert b["files"][0]["out_path"] == str(out) and b["files"][0]["out_size"] == 8
    assert b["files"][1]["status"] == "pending"
    assert b["stage"] == "running"
    code, data, _ = _request(f"{http_server}/batch/b1/file/0/result")
    assert code == 200 and data == b"FLAC-ONE"      # downloadable before the batch ends
    assert _request(f"{http_server}/batch/b1/file/1/result")[0] == 409
    ds._batch_note("b1", "[1/2] ████ 100.0% 15.0/15.0 s")  # a late bar must not undo done
    assert b["files"][0]["status"] == "done"


def test_batch_note_ignores_a_done_line_without_an_output_file():
    b = _make_batch(["a.wav"], [b"A"])
    ds._batch_note("b1", "a.wav -> /nonexistent/0001.enhanced.flac  (1.0 s audio · 0.1 s gpu)")
    assert b["files"][0]["status"] == "pending"


@pytest.mark.parametrize("line,want", [
    ("/Users/x/modal/config.py:393: UserWarning: The Modal config file at `/Users/x/.modal.toml` "
     "can be accessed by other users", True),
    ("  warnings.warn(", True),
    ("DeprecationWarning: old thing", True),
    ("<modal-server>:0: ServerWarning: Enhance.run_batch, Enhance.run_stream: "
     "Generator Functions are deprecated and will be removed in a future release.", True),
    ("[1/2] ████ 50.0% 1.0/2.0 s", False),
    ("0001.wav: decode failed", False),
    ("batch done in 3 s: 2 enhanced, 0 failed", False),
])
def test_is_warning_line_filters_python_warnings(line, want):
    assert ds._is_warning_line(line) is want


def test_modal_batch_filters_python_warning_lines_from_the_log(monkeypatch):
    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            out_dir = Path(cmd[cmd.index("--out-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "0001.enhanced.flac").write_bytes(b"OK")
            self.stdout = io.StringIO(
                "/Users/x/modal/config.py:393: UserWarning: The Modal config file at "
                "`/Users/x/.modal.toml` can be accessed by other users on this machine.\n"
                "  warnings.warn(\n"
                "[1/1] ████░░░░ 50.0%   5.0/10.0 s   \n"
                f"  a.wav -> {out_dir / '0001.enhanced.flac'}  (10.0 s audio · 2.0 s gpu)\n")

        def poll(self):
            return 0

        def wait(self):
            return 0

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    b = _make_batch(["a.wav"], [b"A"])

    ds._run_modal_batch("b1")

    log = b["log"]
    assert not any("UserWarning" in ln or "warnings.warn" in ln for ln in log)
    assert any("[1/1]" in ln for ln in log)
    assert any("0001.enhanced.flac" in ln for ln in log)
    assert b["files"][0]["status"] == "done"


def test_failure_tail_ignores_warnings_and_progress_redraws():
    lines = [
        "/Users/x/modal/config.py:393: UserWarning: config permissions",
        "  warnings.warn(",
        "<modal-server>:0: ServerWarning: Generator Functions are deprecated",
        "████░░░░ 50.0%   5.0/10.0 s",
        "error: not signed in - run `modal setup`",
    ]
    assert ds._failure_tail(lines) == "error: not signed in - run `modal setup`"
    assert ds._failure_tail(lines[:3]) == ""  # warnings alone are not a failure cause
    assert "50.0%" in ds._failure_tail(lines[:4])  # a silent kill keeps progress


def test_modal_job_filters_warnings_and_reports_the_real_error(monkeypatch):
    class FakeProc:
        returncode = 2
        stdout = io.StringIO(
            "/Users/x/modal/config.py:393: UserWarning: config permissions\n"
            "  warnings.warn(\n"
            "<modal-server>:0: ServerWarning: Enhance.run_batch, Enhance.run_stream: "
            "Generator Functions are deprecated and will be removed in a future release.\n"
            "error: not signed in - run `modal setup`\n")

        def __init__(self, cmd, **kw):
            pass

        def poll(self):
            return 2

        def wait(self):
            return 2

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    ds.JOBS["j1"] = {"stage": "submitted"}

    ds._run_modal_job("j1", b"audio", ".wav", {})

    st = ds.JOBS["j1"]
    assert st["stage"] == "error"
    assert "not signed in" in st["message"]
    assert "ServerWarning" not in st["message"]
    assert "warnings.warn" not in st["message"]
    assert not any(ds._is_warning_line(ln) for ln in st["log"])


def test_batch_ingest_rounds_duration_to_two_decimals(http_server, tmp_path):
    src = tmp_path / "yt.wav"
    src.write_bytes(b"RIFF")
    code, raw, _ = _request(f"{http_server}/batch?filename=yt.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "yt", "duration": 19.005542, "size": 4,
                            "path": str(src), "error": "", "created": time.time(),
                            "finished": time.time(), "dir": str(tmp_path / "i1")}

    payload, code = ds._batch_ingest(batch, 0, "i1")

    assert code == 200 and payload["duration"] == 19.01
    assert ds.BATCHES[batch]["files"][0]["duration"] == 19.01


def _trailing_failures(cases):
    """Run the console's own trailingFailures() from web/index.html under node."""
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    m = re.search(r"function trailingFailures\(files\) \{.*?\n  \}", src, re.S)
    assert m, "trailingFailures() not found in web/index.html"
    script = (m.group(0) + "\nconst cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              "process.stdout.write(JSON.stringify(cases.map(trailingFailures)));\n")
    with tempfile.TemporaryDirectory() as td:  # a file, not -e: Windows caps the command line
        path = Path(td) / "trailing.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], input=json.dumps(cases),
                             capture_output=True, text=True, encoding="utf-8",
                             errors="replace", check=True)
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_failure_breaker_counts_only_settled_files():
    def files(*statuses):
        return [{"status": s} for s in statuses]

    cases = [
        files("error", "error", "error", "pending", "pending"),  # mid-batch: must trip
        files("done", "error", "error", "error", "pending"),     # trailing errors before pending
        files("error", "error", "done", "error", "running"),     # a success breaks the streak
        files("error", "error", "pending"),                      # only two so far
        files("done", "done"),
        files("error", "error", "error"),
    ]
    assert _trailing_failures(cases) == [3, 3, 1, 2, 0, 3]


def test_modal_job_releases_the_uploaded_input(monkeypatch):
    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            i = cmd.index("enhance")
            Path(cmd[i + 2]).write_bytes(b"FLACDATA")
            self.stdout = io.StringIO("[1/1] 100%\n")

        def poll(self):
            return 0

        def wait(self):
            return 0

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    ds.JOBS["j9"] = {"stage": "submitted"}

    ds._run_modal_job("j9", b"audio" * 1000, ".wav", {})

    assert ds.JOBS["j9"]["stage"] == "done"
    assert ds.FILES["j9"] == b"FLACDATA"       # only the result is held


# ---------------------------------------------------------------- youtube input
import youtube as yt  # noqa: E402  (web/ is on sys.path above)

_FAKE_YTDLP = r'''
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
cfg = json.loads(Path(os.environ["FAKE_YTDLP_CFG"]).read_text())
with open(os.environ["FAKE_YTDLP_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\n")


def opt(name):
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else ""
    return None


if "--version" in args:
    print(cfg.get("version", "2026.10.26"))
    sys.exit(0)
if "--dump-single-json" in args:
    if cfg.get("resolve_error"):
        print("ERROR: " + cfg["resolve_error"], file=sys.stderr)
        sys.exit(1)
    print(json.dumps(cfg["info"]))
    sys.exit(0)
if opt("-o"):
    time.sleep(cfg.get("sleep", 0))
    if cfg.get("download_error"):
        print("ERROR: " + cfg["download_error"], file=sys.stderr)
        sys.exit(1)
    for pct in cfg.get("progress", [12.5, 100.0]):
        print("[download] %5.1f%% of %d bytes at  1.23MiB/s ETA 00:01"
              % (pct, cfg.get("size", 4096)), flush=True)
    ext = "mp4" if "--merge-output-format" in args else "m4a"
    out = opt("-o").replace("%(id)s", "dQw4w9WgXcQ").replace("%(ext)s", ext)
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    if cfg.get("wav"):
        import wave
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
            w.writeframes(b"\x00\x00" * 3200)
    else:
        p.write_bytes(cfg.get("download_bytes", "RIFFfake").encode() * 8)
    print("[ExtractAudio] Destination: " + str(p), flush=True)
    sys.exit(0)
sys.exit(0)
'''

_VIDEO_INFO = {
    "_type": "video", "id": "dQw4w9WgXcQ", "title": "A single sermon",
    "duration": 212.0, "channel": "Some Church",
    "webpage_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
}

_PLAYLIST_INFO = {
    "_type": "playlist", "id": "PL123", "title": "Sunday series",
    "entries": [
        {"id": "aaaaaaaaaaa", "title": "Part 1", "duration": 600.0},
        {"id": "bbbbbbbbbbb", "title": "Part 2", "duration": 660.0},
        None,                                        # a deleted entry in the list
        {"id": "ccccccccccc", "title": "Part 3"},     # no duration reported
    ],
}


@pytest.fixture
def fake_ytdlp(tmp_path, monkeypatch):
    """A stand-in yt-dlp: prints canned JSON or writes a canned media file."""
    script = tmp_path / "yt-dlp-fake.py"
    script.write_text(_FAKE_YTDLP)
    cfg = tmp_path / "cfg.json"
    log = tmp_path / "argv.log"
    log.write_text("")
    cfg.write_text(json.dumps({"info": _VIDEO_INFO}))
    monkeypatch.setenv("FAKE_YTDLP_CFG", str(cfg))
    monkeypatch.setenv("FAKE_YTDLP_LOG", str(log))
    monkeypatch.setattr(yt, "command", lambda: [sys.executable, str(script)])
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    monkeypatch.setattr(yt, "_VERSION", None)

    class Fake:
        def configure(self, **kw):
            cfg.write_text(json.dumps({**{"info": _VIDEO_INFO}, **kw}))

        def calls(self):
            return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    return Fake()


def test_youtube_normalize_accepts_youtube_links_and_bare_ids():
    assert yt.normalize(" https://youtu.be/dQw4w9WgXcQ ") == "https://youtu.be/dQw4w9WgXcQ"
    assert yt.normalize("dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert yt.normalize("https://www.youtube.com/playlist?list=PL1") == \
        "https://www.youtube.com/playlist?list=PL1"
    for bad in ("", "vimeo.com/123", "https://vimeo.com/123", "https://example.com/x"):
        with pytest.raises(yt.YouTubeError) as e:
            yt.normalize(bad)
        assert e.value.kind == "invalid"


def test_youtube_summarize_shapes_a_single_video_as_a_one_entry_list():
    view = yt.summarize(_VIDEO_INFO)
    assert view["kind"] == "video" and view["count"] == 1 and not view["truncated"]
    assert view["entries"][0]["url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert view["entries"][0]["duration"] == pytest.approx(212.0)


def test_youtube_summarize_skips_entries_without_an_id():
    view = yt.summarize(_PLAYLIST_INFO)
    assert view["kind"] == "playlist" and view["count"] == 3
    assert [e["title"] for e in view["entries"]] == ["Part 1", "Part 2", "Part 3"]
    assert view["entries"][1]["duration"] == pytest.approx(660.0)
    assert view["entries"][2]["duration"] == 0.0        # missing duration, not a crash
    assert view["entries"][0]["url"].endswith("watch?v=aaaaaaaaaaa")


def test_youtube_resolve_uses_flat_playlist_for_a_list(fake_ytdlp):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    view = yt.resolve("https://www.youtube.com/playlist?list=PL123")
    assert view["kind"] == "playlist" and view["title"] == "Sunday series"
    args = fake_ytdlp.calls()[0]
    assert "--flat-playlist" in args and "--dump-single-json" in args
    assert args[-1] == "https://www.youtube.com/playlist?list=PL123"


def test_youtube_download_picks_audio_or_video_format(fake_ytdlp, tmp_path):
    audio = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "a", "audio")
    assert audio.suffix == ".m4a" and audio.read_bytes()          # native m4a, no transcode
    a_args = fake_ytdlp.calls()[-1]
    assert "-x" not in a_args and "--audio-format" not in a_args
    assert a_args[a_args.index("-f") + 1] == "bestaudio[ext=m4a]/bestaudio/best"

    video = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "v", "video")
    assert video.suffix == ".mp4"                                   # the picture survives
    v_args = fake_ytdlp.calls()[-1]
    assert v_args[v_args.index("--merge-output-format") + 1] == "mp4"
    assert "bv*[ext=mp4]" in v_args[v_args.index("-f") + 1]
    assert "--no-playlist" in v_args


def test_youtube_download_reports_progress(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(progress=[10.0, 55.5, 100.0])
    seen = []
    yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "a", "audio", on_progress=seen.append)
    assert seen[0] == pytest.approx(0.10) and seen[-1] == 1.0


def test_youtube_download_failure_names_the_reason(fake_ytdlp, tmp_path):
    fake_ytdlp.configure(download_error="[youtube] dQw4w9WgXcQ: Private video. Sign in if you've "
                                        "been granted access to this video")
    with pytest.raises(yt.YouTubeError) as e:
        yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "a", "audio")
    assert "private" in str(e.value).lower()


def test_youtube_resolve_failure_names_the_reason(fake_ytdlp):
    fake_ytdlp.configure(resolve_error="[youtube] PL1: The playlist does not exist.")
    with pytest.raises(yt.YouTubeError) as e:
        yt.resolve("https://www.youtube.com/playlist?list=PL1")
    assert "does not exist" in str(e.value)


@pytest.mark.parametrize("raw,want", [
    ("ERROR: [youtube] x: Private video. Sign in if you've been granted access", "private"),
    ("ERROR: [youtube] x: Video unavailable", "unavailable"),
    ("ERROR: [youtube] x: This video is age-restricted", "age-restricted"),
    ("ERROR: [youtube] x: Members-only content", "members-only"),
    ("ERROR: [youtube] x: The uploader has not made this video available in your country",
     "region-locked"),
    ("ERROR: [youtube] x: Sign in to confirm you're not a bot", "prove it is human"),
])
def test_youtube_failure_messages_are_actionable(raw, want):
    assert want in yt.failure_message(raw)


def test_youtube_failure_message_falls_back_to_the_error_line():
    assert yt.failure_message("noise\nERROR: something odd happened\nmore noise") == \
        "something odd happened"


def test_youtube_parse_progress_tolerates_ansi_and_garbage():
    assert yt.parse_progress("[download]  42.3% of 12.00MiB at 1.2MiB/s") == pytest.approx(0.423)
    assert yt.parse_progress("\x1b[0;94m[download]\x1b[0m 100% of 3MiB") == 1.0
    assert yt.parse_progress("[download] Destination: out.wav") is None
    assert yt.parse_progress("") is None


def test_youtube_missing_backend_explains_how_to_install(monkeypatch):
    monkeypatch.setattr(yt.shutil, "which", lambda name: None)
    monkeypatch.setattr(yt.importlib.util, "find_spec", lambda name: None)
    assert yt.available() is False
    with pytest.raises(yt.YouTubeError) as e:
        yt.command()
    assert e.value.kind == "missing" and "pip install" in str(e.value)


# ---------------------------------------------------------------- youtube API
def test_youtube_status_reports_the_backend_and_mp4_support(http_server, monkeypatch):
    monkeypatch.setattr(ds, "OUT_EXTS", ("flac", "wav", "mp3", "m4a", "mp4"))
    code, body, _ = _request(f"{http_server}/youtube/status")
    assert code == 200
    st = json.loads(body)
    assert st["mp4"] is True and "hint" in st and st["backend"] == "yt-dlp"
    assert st["download_available"] == (st["available"] or st["backend"] == "blood"
                                        or st["blood_available"])


def test_cli_out_exts_reads_the_help_choices(monkeypatch):
    class R:
        returncode = 0
        stdout = ("usage: reuse enhance ...\n  --out-ext {flac,wav,mp3,m4a,mp4}\n"
                  "                        batch output format\n")
        stderr = ""

    monkeypatch.setattr(ds, "OUT_EXTS", None)
    monkeypatch.setattr(ds.subprocess, "run", lambda *a, **k: R())
    assert ds._cli_out_exts() == ("flac", "wav", "mp3", "m4a", "mp4")
    assert ds._mp4_batch() is True


def test_cli_out_exts_keeps_the_safe_set_when_mp4_is_absent(monkeypatch):
    class R:
        returncode = 0
        stdout = "  --out-ext {flac,wav,mp3,m4a}\n"
        stderr = ""

    monkeypatch.setattr(ds, "OUT_EXTS", None)
    monkeypatch.setattr(ds.subprocess, "run", lambda *a, **k: R())
    assert ds._mp4_batch() is False


def test_youtube_resolve_endpoint(http_server, fake_ytdlp):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    body = json.dumps({"url": "https://www.youtube.com/playlist?list=PL123"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200
    view = json.loads(raw)
    assert view["kind"] == "playlist" and view["count"] == 3


def test_youtube_resolve_rejects_a_non_youtube_link(http_server, fake_ytdlp):
    body = json.dumps({"url": "https://vimeo.com/123"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 400 and "not YouTube" in json.loads(raw)["detail"]


def test_youtube_endpoints_explain_a_missing_backend(http_server, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode()
    for path in ("/youtube/download", "/youtube/resolve"):
        code, raw, _ = _request(f"{http_server}{path}", "POST", body,
                                headers={"Content-Type": "application/json"})
        body_json = json.loads(raw)
        assert code == 503 and "pip install" in body_json["hint"]
        assert body_json["setup"] == "reuse youtube-setup"


def test_youtube_download_lifecycle(http_server, fake_ytdlp):
    fake_ytdlp.configure(wav=True)
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ", "quality": "audio"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200
    ingest = json.loads(raw)["ingest"]

    deadline = time.monotonic() + 10
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http_server}/youtube/download/{ingest}")[1])
        if st["stage"] in ("done", "error"):
            break
        time.sleep(0.02)
    assert st["stage"] == "done", st
    assert st["size"] > 0 and st["progress"] == 1.0 and st["ext"] == "m4a"
    assert st["duration"] == pytest.approx(0.4, abs=0.05)   # ffprobe of the downloaded audio
    assert st["channels"] == 1   # the fake download writes a mono WAV
    code, src, headers = _request(f"{http_server}/youtube/download/{ingest}/source")
    assert code == 200 and src[:4] == b"RIFF" and headers["Content-Type"] == "audio/mp4"
    assert _request(f"{http_server}/youtube/download/{ingest}/nope")[0] == 404


def test_youtube_download_reports_a_private_video(http_server, fake_ytdlp):
    fake_ytdlp.configure(download_error="Private video. Sign in if you've been granted access")
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode()
    ingest = json.loads(_request(f"{http_server}/youtube/download", "POST", body,
                                 headers={"Content-Type": "application/json"})[1])["ingest"]
    deadline = time.monotonic() + 10
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http_server}/youtube/download/{ingest}")[1])
        if st["stage"] in ("done", "error"):
            break
        time.sleep(0.02)
    assert st["stage"] == "error" and "private" in st["error"].lower()


def test_youtube_download_cancel_kills_it_and_drops_the_record(http_server, fake_ytdlp):
    fake_ytdlp.configure(sleep=10)
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode()
    ingest = json.loads(_request(f"{http_server}/youtube/download", "POST", body,
                                 headers={"Content-Type": "application/json"})[1])["ingest"]
    code, raw, _ = _request(f"{http_server}/youtube/download/{ingest}", "DELETE")
    assert code == 200 and json.loads(raw)["cancelled"] is True
    assert _request(f"{http_server}/youtube/download/{ingest}")[0] == 404


def test_youtube_video_download_keeps_the_picture_even_without_mp4_batches(http_server, fake_ytdlp,
                                                                          monkeypatch):
    monkeypatch.setattr(ds, "OUT_EXTS", ("flac", "wav", "mp3", "m4a"))
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ", "quality": "video"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200 and json.loads(raw)["quality"] == "video"
    ingest = json.loads(raw)["ingest"]
    st = _ingest_done(http_server, ingest)
    assert st["stage"] == "done" and st["quality"] == "video"
    code, src, headers = _request(f"{http_server}/youtube/download/{ingest}/source")
    assert code == 200 and headers["Content-Type"] == "video/mp4"


def test_batch_accepts_mp4_only_when_the_cli_can_write_it(http_server, monkeypatch):
    monkeypatch.setattr(ds, "OUT_EXTS", ("flac", "wav", "mp3", "m4a"))
    code, raw, _ = _request(f"{http_server}/batch?filename=a.mp4&fmt=mp4", "POST", b"")
    assert code == 400 and "MP4 batches" in json.loads(raw)["detail"]

    monkeypatch.setattr(ds, "OUT_EXTS", ("flac", "wav", "mp3", "m4a", "mp4"))
    assert _request(f"{http_server}/batch?filename=a.mp4&fmt=mp4", "POST", b"")[0] == 200


def _ingest_done(http, ingest_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http}/youtube/download/{ingest_id}")[1])
        if st["stage"] in ("done", "error"):
            return st
        time.sleep(0.02)
    raise AssertionError("the download never finished")


def test_batch_ingest_runs_a_youtube_download_as_a_queue_item(http_server, fake_ytdlp):
    payload = _wav_bytes(0.3)
    fake_ytdlp.configure(download_bytes="x", progress=[50.0, 100.0])

    code, raw, _ = _request(f"{http_server}/youtube/download", "POST",
                            json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode(),
                            headers={"Content-Type": "application/json"})
    ingest = json.loads(raw)["ingest"]
    assert _ingest_done(http_server, ingest)["stage"] == "done"

    batch = _batch(http_server, ["A_sermon.wav", "B_sermon.wav"], [payload])
    code, raw, _ = _request(f"{http_server}/batch/{batch}/ingest?index=1", "POST",
                            json.dumps({"ingest": ingest}).encode(),
                            headers={"Content-Type": "application/json"})
    assert code == 200 and json.loads(raw)["index"] == 1
    assert _request(f"{http_server}/youtube/download/{ingest}")[0] == 404   # claimed once

    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    st = _wait_stage(http_server, batch)
    assert st["stage"] == "done" and st["done"] == 2, st

    source = _request(f"{http_server}/batch/{batch}/file/1/source")[1]
    assert source == b"x" * 8                       # the downloaded media, kept for the run
    assert _request(f"{http_server}/batch/{batch}/file/1/result")[1] == source


def test_batch_ingest_refuses_an_unfinished_or_unknown_download(http_server, fake_ytdlp):
    batch = json.loads(_request(f"{http_server}/batch?filename=a.wav", "POST", b"")[1])["batch"]
    code, raw, _ = _request(f"{http_server}/batch/{batch}/ingest?index=0", "POST",
                            json.dumps({"ingest": "nope"}).encode(),
                            headers={"Content-Type": "application/json"})
    assert code == 404

    fake_ytdlp.configure(sleep=5)
    ingest = json.loads(_request(f"{http_server}/youtube/download", "POST",
                                 json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode(),
                                 headers={"Content-Type": "application/json"})[1])["ingest"]
    code, raw, _ = _request(f"{http_server}/batch/{batch}/ingest?index=0", "POST",
                            json.dumps({"ingest": ingest}).encode(),
                            headers={"Content-Type": "application/json"})
    assert code == 409 and "not finished" in json.loads(raw)["detail"]
    _request(f"{http_server}/youtube/download/{ingest}", "DELETE")


def test_youtube_download_thread_reports_an_unexpected_failure(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("disk on fire")

    monkeypatch.setattr(yt, "download", boom)
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(), "finished": None,
                            "dir": str(tmp_path / "i1")}
    ds._youtube_download("i1")
    assert ds.INGESTS["i1"]["stage"] == "error"
    assert "disk on fire" in ds.INGESTS["i1"]["error"]


def test_ingest_eviction_drops_old_downloads_but_never_a_live_one(monkeypatch, tmp_path):
    monkeypatch.setattr(ds, "MAX_INGEST_ITEMS", 1)
    now = time.time()
    with ds.LOCK:
        ds.INGESTS["old"] = {"stage": "done", "path": str(tmp_path / "old.wav"), "size": 10,
                             "created": now - 100, "finished": now - 100, "dir": str(tmp_path / "o")}
        ds.INGESTS["live"] = {"stage": "downloading", "path": "", "size": 0,
                              "created": now, "finished": None, "dir": str(tmp_path / "l")}
        ds._ingest_evict_locked()
    assert "old" not in ds.INGESTS and "live" in ds.INGESTS


def test_youtube_summarize_picks_a_small_thumbnail():
    info = dict(_PLAYLIST_INFO)
    info["entries"] = [{"id": "aaaaaaaaaaa", "title": "Part 1", "duration": 600.0,
                        "thumbnails": [{"url": "https://i.ytimg.com/vi/a/hqdefault.jpg", "width": 480},
                                       {"url": "https://i.ytimg.com/vi/a/maxresdefault.jpg", "width": 1280},
                                       {"url": "https://i.ytimg.com/vi/a/default.jpg", "width": 120}]}]
    view = yt.summarize(info)
    assert view["entries"][0]["thumbnail"] == "https://i.ytimg.com/vi/a/hqdefault.jpg"
    assert yt.summarize(_VIDEO_INFO)["entries"][0]["thumbnail"] == ""


def test_youtube_resolve_keeps_the_link_it_was_given(fake_ytdlp):
    fake_ytdlp.configure(info=_PLAYLIST_INFO)
    view = yt.resolve("https://www.youtube.com/playlist?list=PL123")
    assert view["url"] == "https://www.youtube.com/playlist?list=PL123"


def test_mp4_batch_runs_video_items_when_the_cli_supports_it(monkeypatch, tmp_path):
    monkeypatch.setattr(ds, "OUT_EXTS", ("flac", "wav", "mp3", "m4a", "mp4"))
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"MP4DATA")
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                            "quality": "video", "title": "Clip", "duration": 2.0, "size": 7,
                            "path": str(src), "error": "", "created": time.time(),
                            "finished": time.time(), "dir": str(tmp_path / "d")}
        ds.BATCHES["b1"] = {
            "stage": "collecting", "dir": tempfile.mkdtemp(prefix="reuse_test_batch_"),
            "params": {}, "fmt": "mp4", "gpu": "L40S", "created": time.time(),
            "started": None, "elapsed": 0.0, "index": 0, "message": "", "log": [],
            "files": [{"name": "Clip.mp4", "suffix": ".mp4", "size": 0, "status": "pending",
                       "progress": 0.0, "error": "", "duration": 0.0, "data": None,
                       "out_path": "", "out_size": 0, "fmt": "mp4"}],
        }
    payload, code = ds._batch_ingest("b1", 0, "i1")
    assert code == 200 and payload["size"] == 7 and payload["duration"] == 2.0
    assert "i1" not in ds.INGESTS

    def writes(cmd, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "0001.enhanced.mp4").write_bytes(b"ENHANCEDMP4")

    seen = _fake_batch(monkeypatch, writes)
    ds._run_modal_batch("b1")

    cmd = seen["cmd"]
    assert cmd[cmd.index("--out-ext") + 1] == "mp4"
    assert cmd[cmd.index("enhance") + 1].endswith("0001.mp4")
    st = ds._batch_view(ds.BATCHES["b1"])
    assert st["stage"] == "done" and st["fmt"] == "mp4" and st["done"] == 1
    assert ds.BATCHES["b1"]["files"][0]["out_path"].endswith("0001.enhanced.mp4")


# ---------------------------------------------------------------- blood backend (opt-in)
_FAKE_BLOOD = r'''
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
cfg = json.loads(Path(os.environ["FAKE_BLOOD_CFG"]).read_text())
with open(os.environ["FAKE_BLOOD_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\n")
if "--list" in args:
    if cfg.get("list_exit"):
        print("blood-yt: playability UNPLAYABLE: This video is not available", file=sys.stderr)
        sys.exit(cfg["list_exit"])
    listing = cfg.get("listing")
    if listing is None:
        listing = {"ok": True, "kind": "playlist", "id": "PL1", "url": args[0],
                   "title": "Blood playlist", "duration": 0, "channel": "Some Church",
                   "thumbnail": "", "count": 2, "truncated": False,
                   "entries": [
                       {"id": "aaaaaaaaaaa", "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                        "title": "Part 1", "duration": 60, "channel": "Some Church", "thumbnail": ""},
                       {"id": "bbbbbbbbbbb", "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                        "title": "Part 2", "duration": 120, "channel": "Some Church", "thumbnail": ""},
                   ]}
    print(json.dumps(listing))
    sys.exit(0)
out = Path(args[args.index("--out") + 1])
mode = args[args.index("--mode") + 1]
if cfg.get("exit"):
    print("blood-yt: UNPLAYABLE: This video is not available", file=sys.stderr)
    sys.exit(cfg["exit"])
if cfg.get("summary") is not None:
    print(json.dumps(cfg["summary"]))
    sys.exit(0)
ext = "mp4" if mode == "video" else "m4a"
p = out / ("clip [dQw4w9WgXcQ]." + ext)
p.write_bytes(b"BLOOD" + ext.encode())
print(json.dumps({"ok": True, "mode": mode, "out_dir": str(out),
                  "downloaded": [{"id": "dQw4w9WgXcQ", "title": "Clip", "path": str(p), "kind": ext,
                                  "bytes": p.stat().st_size, "duration_s": 2.0}],
                  "failed": []}))
'''


@pytest.fixture
def fake_blood(tmp_path, monkeypatch):
    """A stand-in blood-yt: writes a file into --out and prints its JSON summary."""
    script = tmp_path / "blood-yt-fake.py"
    script.write_text(_FAKE_BLOOD)
    cfg = tmp_path / "blood.json"
    log = tmp_path / "blood.log"
    cfg.write_text("{}")
    log.write_text("")
    monkeypatch.setenv("FAKE_BLOOD_CFG", str(cfg))
    monkeypatch.setenv("FAKE_BLOOD_LOG", str(log))
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
    monkeypatch.setattr(yt, "blood_command", lambda: [sys.executable, str(script)])

    class Fake:
        def configure(self, **kw):
            cfg.write_text(json.dumps(kw))

        def calls(self):
            return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]

    return Fake()


def test_youtube_backend_defaults_to_ytdlp_and_switches_with_env(monkeypatch):
    monkeypatch.delenv("REUSE_YT_BACKEND", raising=False)
    assert yt.backend() == "yt-dlp"
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
    assert yt.backend() == "blood"
    monkeypatch.setenv("REUSE_YT_BACKEND", "nonsense")
    assert yt.backend() == "yt-dlp"


def test_youtube_blood_command_prefers_the_env_path_then_path(monkeypatch, tmp_path):
    exe = tmp_path / "blood-yt"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(yt, "blood_cache_path", lambda: tmp_path / "cache" / "blood-yt")
    monkeypatch.setenv("REUSE_BLOOD_YT", str(exe))
    assert yt.blood_command() == [str(exe)]
    monkeypatch.delenv("REUSE_BLOOD_YT")
    monkeypatch.setattr(yt.shutil, "which", lambda name: "/opt/bin/blood-yt" if name == "blood-yt" else None)
    assert yt.blood_command() == ["/opt/bin/blood-yt"]
    monkeypatch.setattr(yt.shutil, "which", lambda name: None)
    assert yt.blood_command() is None
    cached = tmp_path / "cache" / "blood-yt"
    cached.parent.mkdir(parents=True)
    cached.write_text("#!/bin/sh\n")
    cached.chmod(0o755)
    assert yt.blood_command() == [str(cached)]
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
    assert yt.effective_backend() == "blood"
    cached.unlink()
    assert yt.effective_backend() == "yt-dlp"  # asked for blood, but no binary: yt-dlp


def test_youtube_blood_download_parses_the_json_summary(fake_blood, tmp_path):
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.name == "clip [dQw4w9WgXcQ].m4a" and path.read_bytes() == b"BLOODm4a"
    assert info == {"backend": "blood"}
    args = fake_blood.calls()[0]
    assert args[args.index("--mode") + 1] == "audio"
    assert args[args.index("--out") + 1] == str(tmp_path / "d")
    assert "--json" in args and args[0] == "https://youtu.be/dQw4w9WgXcQ"


def test_youtube_blood_video_mode_asks_for_video(fake_blood, tmp_path):
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "video")
    assert path.suffix == ".mp4"
    args = fake_blood.calls()[0]
    assert args[args.index("--mode") + 1] == "video"


def test_youtube_blood_falls_back_to_ytdlp_when_the_binary_is_missing(fake_ytdlp, monkeypatch, tmp_path):
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".m4a" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_on_a_nonzero_exit(fake_blood, fake_ytdlp, tmp_path):
    fake_blood.configure(exit=1)
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".m4a" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_when_a_row_failed(fake_blood, fake_ytdlp, tmp_path):
    fake_blood.configure(summary={"ok": False, "mode": "audio", "out_dir": str(tmp_path),
                                  "downloaded": [], "failed": [{"id": "x", "error": "UNPLAYABLE"}]})
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".m4a" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_when_the_path_escapes_the_output_folder(fake_blood, fake_ytdlp,
                                                                        tmp_path):
    outside = tmp_path / "outside.m4a"
    outside.write_bytes(b"nope")
    fake_blood.configure(summary={"ok": True, "mode": "audio", "out_dir": str(tmp_path / "d"),
                                  "downloaded": [{"id": "x", "title": "x", "path": str(outside)}],
                                  "failed": []})
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".m4a" and info == {"backend": "yt-dlp"}


def test_youtube_status_and_ingest_report_the_blood_backend(http_server, fake_blood):
    code, body, _ = _request(f"{http_server}/youtube/status")
    assert code == 200 and json.loads(body)["backend"] == "blood"
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST",
                            json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode(),
                            headers={"Content-Type": "application/json"})
    ingest = json.loads(raw)["ingest"]
    st = _ingest_done(http_server, ingest)
    assert st["stage"] == "done" and st["backend"] == "blood" and st["ext"] == "m4a"
    code, src, headers = _request(f"{http_server}/youtube/download/{ingest}/source")
    assert code == 200 and src == b"BLOODm4a" and headers["Content-Type"] == "audio/mp4"


def test_youtube_download_runs_on_blood_without_ytdlp(http_server, fake_blood, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)  # no yt-dlp installed, blood-yt is here
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST",
                            json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode(),
                            headers={"Content-Type": "application/json"})
    assert code == 200, raw
    ingest = json.loads(raw)["ingest"]
    st = _ingest_done(http_server, ingest)
    assert st["stage"] == "done" and st["backend"] == "blood" and st["ext"] == "m4a"


def test_youtube_resolve_works_with_blood_without_ytdlp(http_server, fake_blood, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://www.youtube.com/playlist?list=PL1"}).encode(),
                            headers={"Content-Type": "application/json"})
    body = json.loads(raw)
    assert code == 200, raw
    assert body["kind"] == "playlist" and body["count"] == 2
    assert [e["title"] for e in body["entries"]] == ["Part 1", "Part 2"]
    assert fake_blood.calls()[0][-2:] == ["--list", "--json"]


def test_youtube_status_marks_downloads_available_with_blood_only(http_server, fake_blood,
                                                                 monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)  # no yt-dlp, blood-yt is here
    code, body, _ = _request(f"{http_server}/youtube/status")
    st = json.loads(body)
    assert code == 200
    assert st["available"] is False and st["backend"] == "blood"
    assert st["download_available"] is True and "pip install" in st["hint"]


def test_youtube_status_downloads_unavailable_without_ytdlp_or_blood(http_server, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)
    monkeypatch.setattr(yt, "effective_backend", lambda: "yt-dlp")
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    code, body, _ = _request(f"{http_server}/youtube/status")
    st = json.loads(body)
    assert code == 200 and st["available"] is False
    assert st["download_available"] is False and st["ready"] is False
    assert st["blood_available"] is False and st["setup_command"] == "reuse youtube-setup"

def test_youtube_status_reports_blood_and_setup_fields(http_server, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: True)
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    monkeypatch.setattr(yt, "setup_available", lambda: True)
    code, body, _ = _request(f"{http_server}/youtube/status")
    st = json.loads(body)
    assert code == 200 and st["ready"] is True and st["blood_available"] is False
    assert st["setup_available"] is True and st["setup_command"] == "reuse youtube-setup"
    assert st["setup_stage"] == "idle"


def test_youtube_setup_endpoint_builds_in_the_background(http_server, monkeypatch):
    state = {"built": False}
    monkeypatch.setattr(yt, "blood_command",
                        lambda: ["/tmp/blood-yt"] if state["built"] else None)
    monkeypatch.setattr(yt, "setup_available", lambda: True)

    def fake_setup(force=False, log=None):
        if log:
            log("building")
        state["built"] = True
        return {"ok": True, "path": "/tmp/blood-yt", "already": False, "error": "", "log": "built"}

    monkeypatch.setattr(yt, "setup_blood", fake_setup)
    with ds.LOCK:
        ds.YT_SETUP.update(stage="idle", error="", log="", path="", started=0.0, finished=0.0)
    code, raw, _ = _request(f"{http_server}/youtube/setup", "POST", b"{}",
                            headers={"Content-Type": "application/json"})
    assert code == 200
    deadline = time.monotonic() + 5
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http_server}/youtube/status")[1])
        if st["setup_stage"] == "done":
            break
        time.sleep(0.02)
    assert st["setup_stage"] == "done" and st["blood_available"] is True
    assert st["blood_path"] == "/tmp/blood-yt"
    assert "built" in ds.YT_SETUP["log"]


def test_youtube_setup_endpoint_reports_an_error(http_server, monkeypatch):
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    monkeypatch.setattr(yt, "setup_available", lambda: True)
    monkeypatch.setattr(yt, "setup_blood", lambda force=False, log=None: {
        "ok": False, "path": "", "already": False, "error": "blood build failed", "log": "boom"})
    with ds.LOCK:
        ds.YT_SETUP.update(stage="idle", error="", log="", path="", started=0.0, finished=0.0)
    code, raw, _ = _request(f"{http_server}/youtube/setup", "POST", b"{}",
                            headers={"Content-Type": "application/json"})
    assert code == 200
    deadline = time.monotonic() + 5
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http_server}/youtube/status")[1])
        if st["setup_stage"] == "error":
            break
        time.sleep(0.02)
    assert st["setup_stage"] == "error" and "blood build failed" in st["setup_error"]


def test_youtube_resolve_endpoint_falls_back_to_blood_on_bot_check(http_server, fake_ytdlp,
                                                                   fake_blood, monkeypatch):
    monkeypatch.delenv("REUSE_YT_BACKEND", raising=False)
    fake_ytdlp.configure(resolve_error="Sign in to confirm you're not a bot")
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://www.youtube.com/playlist?list=PL1"}).encode(),
                            headers={"Content-Type": "application/json"})
    assert code == 200, raw
    body = json.loads(raw)
    assert body["kind"] == "playlist" and body["count"] == 2
    assert [e["title"] for e in body["entries"]] == ["Part 1", "Part 2"]


def test_youtube_resolve_bot_check_without_blood_flags_setup(http_server, fake_ytdlp, monkeypatch):
    monkeypatch.setattr(yt, "blood_command", lambda: None)
    fake_ytdlp.configure(resolve_error="Sign in to confirm you're not a bot")
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode(),
                            headers={"Content-Type": "application/json"})
    body = json.loads(raw)
    assert code == 400 and body["needs_setup"] is True
    assert body["setup_command"] == "reuse youtube-setup"
    assert "reuse youtube-setup" in body["detail"]


def test_youtube_download_bot_check_without_blood_flags_setup(monkeypatch, tmp_path):
    monkeypatch.setattr(yt, "blood_command", lambda: None)

    def bot(*a, **k):
        raise yt.YouTubeError("YouTube asked this machine to prove it is human - "
                              "run `reuse youtube-setup`", "error", reason="bot_check")

    monkeypatch.setattr(yt, "download", bot)
    with ds.LOCK:
        ds.INGESTS["i2"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(), "finished": None,
                            "dir": str(tmp_path / "i2")}
    ds._youtube_download("i2")
    rec = ds.INGESTS["i2"]
    assert rec["stage"] == "error" and rec["needs_setup"] is True
    assert ds._ingest_view(rec)["needs_setup"] is True


# ---------------------------------------------------------------- audit fixes (web queue)
def test_batch_start_malformed_body_does_not_start(http_server):
    import socket
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    host, port = http_server.removeprefix("http://").split(":")
    with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as s:
        s.sendall(f"POST /batch/{batch}/start HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  f"Transfer-Encoding: chunked\r\n\r\n".encode())
        s.shutdown(socket.SHUT_WR)
        resp = b""
        while chunk := s.recv(4096):
            resp += chunk
    assert b" 411 " in resp.split(b"\r\n")[0]
    assert resp.count(b"HTTP/1.") == 1  # no second 200 response after the 411
    assert json.loads(_request(f"{http_server}/batch/{batch}")[1])["stage"] == "collecting"


def test_delete_live_job_cancels_it_and_never_resurrects(http_server):
    class FakeProc:
        def __init__(self):
            self.signals = []

        def poll(self):
            return None

        def send_signal(self, sig):
            self.signals.append(sig)

        def kill(self):
            pass

    proc = FakeProc()
    with ds.LOCK:
        ds.JOBS["live"] = {"stage": "enhancing"}
        ds.FILES["live"] = b"x" * 10
        ds.PROCS["live"] = proc

    code, body, _ = _request(f"{http_server}/jobs/live", "DELETE")

    assert code == 200 and json.loads(body)["deleted"] is True
    assert "live" not in ds.JOBS and "live" not in ds.FILES
    assert "live" in ds.CANCELED and "live" in ds.DELETED
    assert proc.signals == [signal.SIGINT]
    ds._walk_job("live", 1.0)  # the stub runner must not re-add the deleted job
    assert "live" not in ds.JOBS
    assert "live" not in ds.DELETED and "live" not in ds.CANCELED


def test_deleted_modal_job_never_writes_state():
    with ds.LOCK:
        ds.DELETED.add("gone")
    ds._run_modal_job("gone", b"audio", ".wav", {})
    assert "gone" not in ds.JOBS and "gone" not in ds.DELETED


def test_stub_batch_write_error_marks_file_and_finishes(monkeypatch, http_server):
    batch = _batch(http_server, ["a.wav", "b.wav"], [_wav_bytes(0.1), _wav_bytes(0.1)])
    orig = Path.write_bytes

    def boom(self, data):
        if self.name.startswith("0001.enhanced"):
            raise OSError("disk full")
        return orig(self, data)

    monkeypatch.setattr(Path, "write_bytes", boom)
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    st = _wait_stage(http_server, batch)

    assert st["stage"] == "done" and st["done"] == 1 and st["failed"] == 1
    assert st["files"][0]["status"] == "error" and "disk full" in st["files"][0]["error"]
    assert st["files"][1]["status"] == "done"


def test_batch_ingest_reserves_the_slot_before_moving(monkeypatch, tmp_path, http_server):
    src1 = tmp_path / "one.wav"
    src1.write_bytes(b"ONE")
    src2 = tmp_path / "two.wav"
    src2.write_bytes(b"TWO")
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        for iid, src in (("i1", src1), ("i2", src2)):
            ds.INGESTS[iid] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                               "quality": "audio", "title": iid, "duration": 1.0, "size": 3,
                               "path": str(src), "error": "", "created": time.time(),
                               "finished": time.time(), "dir": str(tmp_path / iid)}
    entered = threading.Event()
    release = threading.Event()
    orig_move = ds.shutil.move

    def slow_move(src, dest):
        entered.set()
        assert release.wait(5)
        return orig_move(src, dest)

    monkeypatch.setattr(ds.shutil, "move", slow_move)
    out = {}
    first = threading.Thread(target=lambda: out.setdefault("first", ds._batch_ingest(batch, 0, "i1")))
    first.start()
    assert entered.wait(5)

    second = ds._batch_ingest(batch, 0, "i2")
    assert second[1] == 409 and "already uploaded" in second[0]["detail"]
    code, raw, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"x")
    assert code == 409 and json.loads(raw)["detail"] == "file already uploaded"

    release.set()
    first.join(5)
    assert out["first"][1] == 200
    entry = ds.BATCHES[batch]["files"][0]
    assert Path(entry["staged"]).read_bytes() == b"ONE"
    assert "staging" not in entry
    assert "i1" not in ds.INGESTS and "i2" in ds.INGESTS


def test_delete_live_batch_lets_the_runner_clean_its_dir(monkeypatch, http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    batch_dir = Path(ds.BATCHES[batch]["dir"])
    entered = threading.Event()
    release = threading.Event()

    def slow_sleep(_seconds):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(ds.time, "sleep", slow_sleep)
    runner = threading.Thread(target=ds._walk_batch, args=(batch,), daemon=True)
    runner.start()
    assert entered.wait(5)

    code, body, _ = _request(f"{http_server}/batch/{batch}", "DELETE")
    assert code == 200 and json.loads(body)["deleted"] is True
    assert batch not in ds.BATCHES
    assert batch in ds.DELETED_BATCH_DIRS
    assert batch_dir.exists()  # the runner still owns it

    release.set()
    runner.join(5)
    assert not runner.is_alive()
    assert not batch_dir.exists()
    assert batch not in ds.DELETED_BATCH_DIRS and batch not in ds.CANCELED


def test_delete_collecting_batch_removes_its_dir(http_server):
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(body)["batch"]
    batch_dir = Path(ds.BATCHES[batch]["dir"])
    assert batch_dir.exists()
    code, body, _ = _request(f"{http_server}/batch/{batch}", "DELETE")
    assert code == 200 and json.loads(body)["deleted"] is True
    assert batch not in ds.BATCHES and not batch_dir.exists()


def test_modal_batch_deleted_before_start_cleans_its_dir():
    d = tempfile.mkdtemp(prefix="reuse_test_deleted_")
    with ds.LOCK:
        ds.DELETED_BATCH_DIRS["b1"] = d
    ds._run_modal_batch("b1")
    assert not Path(d).exists() and "b1" not in ds.DELETED_BATCH_DIRS


@pytest.mark.parametrize("raw", [b"[]", b'"x"', b"1"])
def test_batch_ingest_rejects_a_non_object_json_body(http_server, raw):
    batch = json.loads(_request(f"{http_server}/batch?filename=a.wav", "POST", b"")[1])["batch"]
    code, body, _ = _request(f"{http_server}/batch/{batch}/ingest?index=0", "POST", raw,
                             headers={"Content-Type": "application/json"})
    assert code == 400 and json.loads(body)["detail"] == "invalid JSON"
    assert _request(f"{http_server}/batch/{batch}")[0] == 200  # the handler stays healthy


def test_stub_batch_source_is_available(http_server):
    payload = _wav_bytes(0.2)
    batch = _batch(http_server, ["a.wav"], [payload])
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    _wait_stage(http_server, batch)
    code, data, _ = _request(f"{http_server}/batch/{batch}/file/0/source")
    assert code == 200 and data == payload


def test_stub_batch_cancel_clears_uploaded_data(monkeypatch, http_server):
    batch = _batch(http_server, ["a.wav", "b.wav"], [_wav_bytes(0.1), _wav_bytes(0.1)])
    entered = threading.Event()
    release = threading.Event()

    def slow_sleep(_seconds):
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(ds.time, "sleep", slow_sleep)
    runner = threading.Thread(target=ds._walk_batch, args=(batch,), daemon=True)
    runner.start()
    assert entered.wait(5)

    code, body, _ = _request(f"{http_server}/batch/{batch}/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    release.set()
    runner.join(5)
    assert not runner.is_alive()
    with ds.LOCK:
        b = ds.BATCHES[batch]
        assert b["stage"] == "cancelled"
        assert all(f["data"] is None for f in b["files"])


def test_stub_batch_cancel_before_runner_clears_uploaded_data(http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    with ds.LOCK:
        ds.CANCELED.add(batch)
        ds.BATCHES[batch]["stage"] = "queued"
    ds._walk_batch(batch)
    with ds.LOCK:
        b = ds.BATCHES[batch]
        assert b["stage"] == "cancelled"
        assert b["files"][0]["data"] is None


def test_stub_youtube_resolves_and_downloads_without_network(monkeypatch, http_server):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    code, body, _ = _request(f"{http_server}/youtube/status")
    st = json.loads(body)
    assert code == 200 and st["available"] is True and st["backend"] == "stub"
    assert st["download_available"] is True

    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}).encode(),
                            headers={"Content-Type": "application/json"})
    view = json.loads(raw)
    assert code == 200 and view["kind"] == "video" and view["count"] == 1
    assert view["entries"][0]["title"] == "Stub video dQw4w9WgXcQ"

    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://www.youtube.com/playlist?list=PL1"}).encode(),
                            headers={"Content-Type": "application/json"})
    view = json.loads(raw)
    assert code == 200 and view["kind"] == "playlist" and view["count"] == 3
    assert [e["title"] for e in view["entries"]] == ["Stub track 1", "Stub track 2", "Stub track 3"]

    for quality, ext, magic in (("audio", "wav", b"RIFF"), ("video", "mp4", b"\x00\x00\x00\x18ftyp")):
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST",
                                json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ",
                                            "quality": quality}).encode(),
                                headers={"Content-Type": "application/json"})
        ingest = json.loads(raw)["ingest"]
        deadline = time.monotonic() + 5
        st = {}
        while time.monotonic() < deadline:
            st = json.loads(_request(f"{http_server}/youtube/download/{ingest}")[1])
            if st["stage"] in ("done", "error"):
                break
            time.sleep(0.01)
        assert st["stage"] == "done" and st["ext"] == ext, st
        code, data, _ = _request(f"{http_server}/youtube/download/{ingest}/source")
        assert code == 200 and data.startswith(magic)


def test_stub_batch_fails_a_fail_named_file_once_then_succeeds(http_server):
    batch = _batch(http_server, ["fail-1.wav", "ok.wav"], [_wav_bytes(0.1), _wav_bytes(0.1)])
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    st = _wait_stage(http_server, batch)
    assert st["stage"] == "done" and st["done"] == 1 and st["failed"] == 1
    assert st["files"][0]["status"] == "error" and "simulated failure" in st["files"][0]["error"]
    assert st["files"][1]["status"] == "done"

    retry = _batch(http_server, ["fail-1.wav"], [_wav_bytes(0.1)])
    assert _request(f"{http_server}/batch/{retry}/start", "POST", b"")[0] == 200
    st2 = _wait_stage(http_server, retry)
    assert st2["stage"] == "done" and st2["done"] == 1 and st2["failed"] == 0


# ---------------------------------------------------------------- console queue (node)
_CONSOLE_PRELUDE = r'''
const __log = { toasts: [], notices: [], logs: [], fetches: [], jobs: [], results: [], errors: [] };
function __fakeEl() {
  return {
    hidden: false, textContent: '', innerHTML: '', value: '', disabled: false,
    style: {}, dataset: {},
    classList: { add(){}, remove(){}, toggle(){}, contains(){ return false; } },
    setAttribute(){}, getAttribute(){ return null; }, removeAttribute(){},
    addEventListener(){}, querySelector(){ return __fakeEl(); }, querySelectorAll(){ return []; },
    appendChild(){}, focus(){}, click(){}, closest(){ return null; }, contains(){ return false; },
  };
}
const __els = new Map();
function $(sel) { if (!__els.has(sel)) __els.set(sel, __fakeEl()); return __els.get(sel); }
const document = { title: '', activeElement: null, querySelector(){ return __fakeEl(); }, querySelectorAll(){ return []; }, createElement(){ return __fakeEl(); } };
const window = { addEventListener(){} };
const location = { search: '' };
const __store = new Map();
const lsGet = (k) => __store.has(k) ? __store.get(k) : null;
const lsSet = (k, v) => { __store.set(k, v); return true; };
const lsDel = (k) => { __store.delete(k); };
const __idb = new Map();
const idbGet = async (k) => __idb.has(k) ? __idb.get(k) : null;
const idbPut = (k, v) => { __idb.set(k, v); };
const idbDel = async (k) => { __idb.delete(k); };
const storageWarn = () => {};
const esc = (t) => String(t);
const fmtBytes = (n) => String(n) + ' B';
const fmtClock = (s) => String(s);
const stripMediaExt = (s) => String(s || '').replace(/\.(wav|wave|mp3|m4a|mp4|m4v|mov|flac|ogg|opus|webm|mkv|avi|mpe?g|aac|aiff?)$/i, '');
const toast = (m) => { __log.toasts.push(m); };
const notice = (m) => { __log.notices.push(m); };
const recordError = (...a) => { __log.errors.push(a); };
const errText = (err, fallback) => (err && err.name === 'TypeError')
  ? 'Could not reach the server - is it still running?'
  : ((err && err.message) || fallback);
const flashApiError = () => {};
const logLine = (m) => { __log.logs.push(m); };
const safeName = (t) => String(t || 'YouTube').replace(/[^a-zA-Z0-9._-]+/g, ' ').trim().slice(0, 80) || 'YouTube';
let queue = [];
let file = null, runGen = 0, busy = false, starting = false, previewBusy = false;
let runAbort = new AbortController();
let lastApiBase = '', activeRunId = null, lastKey = '', stubNoticeShown = false;
let runs = [];
const downloadAllBtn = __fakeEl();
const runBtn = __fakeEl();
const apiState = __fakeEl();
const stageEl = __fakeEl(), elapsedEl = __fakeEl();
const meterPctEl = __fakeEl(), stageDetailEl = __fakeEl(), runWaitEl = __fakeEl();
const receipt = __fakeEl(), copyReceipt = __fakeEl();
let receiptText = '';
const audio = { duration: 0, pause(){}, removeAttribute(){}, load(){} };
let inInfo = {}, inPeaks = null, inURL = null, active = 'in';
const slot = __fakeEl(), fname = __fakeEl(), fspecs = __fakeEl();
const outfmtSel = { value: 'flac', options: [] };
const gpuSel = { value: 'L40S' };
const srSel = { value: '48000' };
const winIn = { value: '' }, hopIn = { value: '' };
const ampSel = { value: 'bf16' }, chanSel = { value: 'stereo' };
const endpointIn = { value: '' };
const cropStartIn = { value: '' }, cropEndIn = { value: '' };
const STARTUP_S = 16, FIXED_FILE_S = 2.5, BYTES_PER_SEC = 12000;
const GPU_RTF = { L40S: 0.033, H100: 0.036 };
let costOf = (gpu, s) => (s / 3600) * 1.99;
let estimateFor = (gpu, s) => 20 + s;
let jobSecs = () => 1;
let cropInfo = () => ({ ok: true, cs: 0, ce: 0, dur: 1, end: 1 });
let confirmCost = async () => true;
let updateEstimate = () => {};
let resetResult = () => {};
let setBusy = (on) => { busy = on; };
let tabAnnounceBusy = () => {};
let pick = async (f) => { file = f; return true; };
let serverError = async (res) => 'HTTP ' + res.status;
let upsertRun = (r) => { __log.results.push(r); };
let saveBatchRun = () => null;
let applyResult = async (job, state, blob, name) => { __log.results.push({ job, state, blob, name }); };
let trackJob = async (job, apiBase, gen) => {
  __log.jobs.push(job);
  return { state: { stage: 'done', fmt: 'flac', elapsed: 1, duration: 1, gpu: 'stub', size: 1 }, blob: new Blob(['x']) };
};
let downloadYouTube = async (q) => {};
let zipStore = () => new Blob([]);
let __fetchHandler = async (url, opts) => ({ ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) });
let fetch = async (url, opts = {}) => {
  __log.fetches.push({ url: String(url), method: (opts.method || 'GET').toUpperCase() });
  return __fetchHandler(String(url), opts);
};
const __deferred = () => { let resolve, reject; const promise = new Promise((res, rej) => { resolve = res; reject = rej; }); return { promise, resolve, reject }; };
const __realSetTimeout = globalThis.setTimeout;
const setTimeout = (fn, ms, ...args) => __realSetTimeout(fn, Math.min(Number(ms) || 0, 2), ...args);
const clearTimeout = globalThis.clearTimeout;
const syncWorkspaceUI = () => {};
const updateSessionMeta = () => {};
const updateEmptyStates = () => {};
const renderReceiptPlaceholder = () => {};
const updateEqPlayLabel = () => {};
const loadInputPreview = async () => true;
const releaseInURL = () => {};
const applyLiveEq = () => {};
const markDoneTitle = () => {};
const downloadableRuns = () => runs.filter((r) => r.state && (!r.server || (r.files || []).some((f) => f.url)));
if (!URL.createObjectURL) URL.createObjectURL = () => 'blob:fake';
if (!URL.revokeObjectURL) URL.revokeObjectURL = () => {};
'''


def _run_console(driver):
    """Run a driver against the console's own queue block from web/index.html under node."""
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    start = src.index("  const QUEUE_KEY = 'reuseQueue';")
    end = src.index("  /* ---------- youtube input: resolve a link, pick entries, download into the queue ---------- */")
    script = _CONSOLE_PRELUDE + "\n" + src[start:end] + "\n" + driver
    with tempfile.TemporaryDirectory() as td:  # a file, not -e: Windows caps the command line
        path = Path(td) / "console.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    return json.loads(out.stdout)


_MULTITAB_PRELUDE = r'''
const __intervals = [];
const __win = {};
const __els = new Map();
function __fakeEl() { return { hidden: true, textContent: '', innerHTML: '' }; }
function $(sel) { if (!__els.has(sel)) __els.set(sel, __fakeEl()); return __els.get(sel); }
const __store = new Map();
const lsGet = (k) => __store.has(k) ? __store.get(k) : null;
const lsSet = (k, v) => { __store.set(k, v); return true; };
const lsDel = (k) => { __store.delete(k); };
let busy = false, starting = false, queuePaused = false, pendingDrive = false;
let otherTabBusy = null;
let batch = null, activeRunId = null, lastApiBase = '';
let drives = 0;
let driveQueue = () => { drives++; };
let showBatchResult = async () => true;
let __stage = 'running';
let __batchFetches = 0;
let fetch = async (url, opts = {}) => {
  if (String(url).startsWith('/batch/')) {
    __batchFetches++;
    return { ok: true, status: 200, json: async () => ({ stage: __stage, total: 2,
      done: __stage === 'done' ? 2 : 0, files: [] }) };
  }
  return { ok: true, status: 200, json: async () => ({ stage: 'done' }) };
};
const fetchBatch = async (base, id) => { const r = await fetch(`${base}/batch/${id}`); return r.ok ? r.json() : null; };
const BroadcastChannel = undefined;
const sessionStorage = { getItem: () => 'tabB', setItem() {} };
const window = { addEventListener(type, fn) { (__win[type] = __win[type] || []).push(fn); } };
const setInterval = (fn, ms) => { __intervals.push(fn); return __intervals.length; };
const clearInterval = () => {};
__store.set('reuseActiveTab', JSON.stringify({
  tab: 'tabA', label: 'batch', at: Date.now() - 10000, detached: true,
  run: { kind: 'batch', id: 'b1', apiBase: '' },
}));
'''


def _run_multitab_console(driver):
    """Run a driver against the console's own multi-tab block from web/index.html under node."""
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    start = src.index("  /* ---------- multi-tab awareness: one running batch across tabs ---------- */")
    end = src.index("  /* ---------- run ---------- */")
    script = _MULTITAB_PRELUDE + "\n" + src[start:end] + "\n" + driver
    with tempfile.TemporaryDirectory() as td:  # a file, not -e: Windows caps the command line
        path = Path(td) / "multitab.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_batch_404_or_405_falls_back_to_single_jobs():
    out = _run_console(r'''
probeDuration = async () => 1;
async function runCase(status) {
  mp4Batch = false; batchUnsupported = false; batch = null; queueDone = false;
  busy = false; starting = false; file = null; __log.notices.length = 0;
  queue = [
    { id: 'a', file: { name: 'a.wav', size: 100 }, status: 'queued', progress: 0 },
    { id: 'b', file: { name: 'b.wav', size: 100 }, status: 'queued', progress: 0 },
  ];
  let batchPosts = 0, enhancePosts = [], jobN = 0;
  __fetchHandler = async (url, opts = {}) => {
    if (url.startsWith('/batch?')) {
      batchPosts++;
      return { ok: false, status, json: async () => ({}), text: async () => 'no batch here' };
    }
    if (url.startsWith('/enhance?')) {
      enhancePosts.push(new URLSearchParams(url.split('?')[1]).get('filename'));
      jobN++;
      return { ok: true, status: 200, json: async () => ({ job: 'j' + jobN }), text: async () => '' };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
  };
  driveQueue();
  await new Promise((r) => globalThis.setTimeout(r, 100));
  return { status, batchPosts, enhancePosts, statuses: queue.map((q) => q.status),
           batchUnsupported, busy, starting, notices: __log.notices.slice() };
}
process.stdout.write(JSON.stringify([await runCase(404), await runCase(405)]));
''')
    for case in out:
        assert case["batchPosts"] == 1, case
        assert case["enhancePosts"] == ["a.wav", "b.wav"], case
        assert case["statuses"] == ["done", "done"], case
        assert case["batchUnsupported"] is True and case["busy"] is False and case["starting"] is False
        assert any("no batch endpoint" in n for n in case["notices"])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_queue_runs_every_item_in_order():
    out = _run_console(r'''
probeDuration = async () => 1;
async function runCase(mp4, items) {
  mp4Batch = mp4; batchUnsupported = false; batch = null; queueDone = false;
  busy = false; starting = false; file = null; outfmtSel.value = 'flac';
  queue = items;
  let enhancePosts = [], jobN = 0;
  __fetchHandler = async (url, opts = {}) => {
    if (url.startsWith('/enhance?')) {
      enhancePosts.push(new URLSearchParams(url.split('?')[1]).get('filename'));
      jobN++;
      return { ok: true, status: 200, json: async () => ({ job: 'j' + jobN }), text: async () => '' };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
  };
  driveQueue();
  await new Promise((r) => globalThis.setTimeout(r, 100));
  return { enhancePosts, statuses: queue.map((q) => q.status), busy, starting };
}
const audioItem = { id: 'a', file: { name: 'a.wav', size: 100 }, status: 'queued', progress: 0 };
const video = (id, name) => ({ id, yt: { url: 'https://youtu.be/' + id, title: id, quality: 'video', duration: 10 },
                               file: { name, size: 200 }, status: 'queued', progress: 0 });
const mixed = await runCase(true, [audioItem, video('b', 'b.mp4')]);
const twoVideos = await runCase(false, [video('a', 'a.mp4'), video('b', 'b.mp4')]);
const threeVideos = await runCase(false, [video('a', 'a.mp4'), video('b', 'b.mp4'), video('c', 'c.mp4')]);
process.stdout.write(JSON.stringify({ mixed, twoVideos, threeVideos }));
''')
    assert out["mixed"]["enhancePosts"] == ["a.wav", "b.mp4"], out
    assert out["mixed"]["statuses"] == ["done", "done"], out
    assert out["twoVideos"]["enhancePosts"] == ["a.mp4", "b.mp4"], out
    assert out["twoVideos"]["statuses"] == ["done", "done"], out
    assert out["threeVideos"]["enhancePosts"] == ["a.mp4", "b.mp4", "c.mp4"], out
    assert out["threeVideos"]["statuses"] == ["done", "done", "done"], out
    for case in out.values():
        assert case["busy"] is False and case["starting"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_batch_start_is_single_flight():
    out = _run_console(r'''
function reset() {
  mp4Batch = false; batchUnsupported = false; batch = null; queueDone = false;
  busy = false; starting = false; file = null; outfmtSel.value = 'flac';
  estimateFor = (gpu, s) => 20 + s; confirmCost = async () => true; probeDuration = async () => 1;
}
function batchHandler(counters) {
  return async (url, opts = {}) => {
    if (url.startsWith('/batch?')) {
      counters.batchPosts++;
      return { ok: true, status: 200, json: async () => ({ batch: 'b1' }), text: async () => '' };
    }
    if (url.includes('/upload?')) {
      counters.uploads++;
      return { ok: true, status: 200, json: async () => ({ ok: true }), text: async () => '' };
    }
    if (url.endsWith('/start')) {
      counters.starts++;
      return { ok: true, status: 200, json: async () => ({ batch: 'b1', stage: 'queued' }), text: async () => '' };
    }
    if (url === '/batch/b1') {
      return { ok: true, status: 200, json: async () => ({
        stage: 'done', total: 2, done: 2, failed: 0, elapsed: 1, gpu: 'stub', fmt: 'flac', index: 0,
        files: [{ status: 'done', progress: 1, duration: 1, fmt: 'flac' },
                { status: 'done', progress: 1, duration: 1, fmt: 'flac' }] }), text: async () => '' };
    }
    if (url.includes('/file/') && url.endsWith('/result')) {
      return { ok: true, status: 200, blob: async () => new Blob(['x']), text: async () => '' };
    }
    if (url.startsWith('/enhance?')) {
      counters.enhancePosts++;
      return { ok: true, status: 200, json: async () => ({ job: 'j' + counters.enhancePosts }), text: async () => '' };
    }
    return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
  };
}
async function runProbe() {
  reset();
  const counters = { batchPosts: 0, uploads: 0, starts: 0, enhancePosts: 0 };
  __fetchHandler = batchHandler(counters);
  queue = [
    { id: 'a', file: { name: 'a.wav', size: 100 }, status: 'queued', progress: 0 },
    { id: 'b', file: { name: 'b.wav', size: 100 }, status: 'queued', progress: 0 },
  ];
  const gate = __deferred();
  probeDuration = async () => { await gate.promise; return 1; };
  driveQueue();
  driveQueue();
  enqueue([{ name: 'c.wav', size: 100 }]);
  gate.resolve();
  await new Promise((r) => globalThis.setTimeout(r, 150));
  return { ...counters, statuses: queue.map((q) => q.status), names: queue.map((q) => qName(q)),
           busy, starting };
}
async function runConfirm() {
  reset();
  estimateFor = (gpu, s) => 1000;
  const counters = { batchPosts: 0, uploads: 0, starts: 0, enhancePosts: 0, confirmCalls: 0 };
  __fetchHandler = batchHandler(counters);
  queue = [
    { id: 'a', file: { name: 'a.wav', size: 100 }, status: 'queued', progress: 0 },
    { id: 'b', file: { name: 'b.wav', size: 100 }, status: 'queued', progress: 0 },
  ];
  const gate = __deferred();
  confirmCost = async () => { counters.confirmCalls++; await gate.promise; return true; };
  driveQueue();
  driveQueue();
  enqueue([{ name: 'c.wav', size: 100 }]);
  gate.resolve();
  await new Promise((r) => globalThis.setTimeout(r, 150));
  return { ...counters, statuses: queue.map((q) => q.status), names: queue.map((q) => qName(q)),
           busy, starting };
}
process.stdout.write(JSON.stringify({ probe: await runProbe(), confirm: await runConfirm() }));
''')
    for case in out.values():
        assert case["batchPosts"] == 1, case
        assert case["uploads"] == 2 and case["starts"] == 1, case
        assert case["enhancePosts"] == 1, case
        assert case["statuses"] == ["done", "done", "done"], case
        assert case["names"] == ["a.wav", "b.wav", "c.wav"], case
        assert case["busy"] is False and case["starting"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_collecting_batch_is_retired_and_requeued():
    out = _run_console(r'''
__store.set('reuseQueue', JSON.stringify({
  v: 2,
  items: [
    { id: 'a', name: 'a.wav', status: 'running' },
    { id: 'b', name: 'b.wav', status: 'running', yt: { url: 'https://youtu.be/b', title: 'b', quality: 'audio' } },
  ],
  batch: { id: 'b1', apiBase: '' },
}));
__idb.set('q:a', { name: 'a.wav', size: 10 });
let gets = 0, deletes = 0, downloads = 0;
downloadYouTube = async () => { downloads++; };
__fetchHandler = async (url, opts = {}) => {
  const method = (opts.method || 'GET').toUpperCase();
  if (url === '/batch/b1' && method === 'GET') {
    gets++;
    return { ok: true, status: 200, json: async () => ({ stage: 'collecting', total: 2, done: 0, failed: 0,
      files: [{ status: 'pending' }, { status: 'pending' }] }), text: async () => '' };
  }
  if (url === '/batch/b1' && method === 'DELETE') {
    deletes++;
    return { ok: true, status: 200, json: async () => ({ deleted: true }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
const ok = await restoreQueue();
await new Promise((r) => globalThis.setTimeout(r, 20));
process.stdout.write(JSON.stringify({ ok, gets, deletes, downloads,
  statuses: queue.map((q) => q.status), batch, busy, starting,
  saved: JSON.parse(__store.get('reuseQueue') || 'null'), notices: __log.notices }));
''')
    assert out["ok"] is True and out["gets"] == 1 and out["deletes"] == 1 and out["downloads"] == 1, out
    assert out["statuses"] == ["queued", "resolving"], out
    assert out["batch"] is None and out["busy"] is False and out["starting"] is False
    assert "batch" not in out["saved"] and [i["status"] for i in out["saved"]["items"]] == ["queued", "resolving"]
    assert any("unfinished upload" in n for n in out["notices"])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_reattach_keeps_placeholder_rows_aligned():
    out = _run_console(r'''
__store.set('reuseQueue', JSON.stringify({
  v: 2,
  items: [
    { id: 'a', name: 'a.wav', status: 'running' },
    { id: 'b', name: 'b.wav', status: 'running' },
    { id: 'c', name: 'c.wav', status: 'running' },
  ],
  batch: { id: 'b1', apiBase: '' },
}));
__idb.set('q:a', { name: 'a.wav', size: 10 });
__idb.set('q:c', { name: 'c.wav', size: 10 });
__fetchHandler = async (url, opts = {}) => {
  if (url === '/batch/b1') {
    return { ok: true, status: 200, json: async () => ({ stage: 'running', total: 3, done: 1, failed: 1,
      elapsed: 2, gpu: 'stub', fmt: 'flac', index: 2,
      files: [{ status: 'done', progress: 1, duration: 1, fmt: 'flac' },
              { status: 'error', error: 'decode failed', progress: 1 },
              { status: 'running', progress: 0.5 }] }), text: async () => '' };
  }
  if (url.includes('/file/1/result')) {
    return { ok: true, status: 200, blob: async () => new Blob(['B']), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
pollBatch = async () => {};
const ok = await restoreQueue();
await new Promise((r) => globalThis.setTimeout(r, 20));
const before = { ok, len: queue.length, names: queue.map((q) => qName(q)),
  files: queue.map((q) => q.file ? q.file.name : null), statuses: queue.map((q) => q.status),
  errors: queue.map((q) => q.error), itemsMatch: batch ? batch.items.map((q, i) => q === queue[i]) : null };
await collectBatchResult(1, { fmt: 'flac' }, batch);
const after = { results: [...batch.results.keys()], outName: outName(queue[1], { fmt: 'flac' }),
                busy, starting };
process.stdout.write(JSON.stringify({ before, after }));
''')
    b = out["before"]
    assert b["ok"] is True and b["len"] == 3, out
    assert b["names"] == ["a.wav", "b.wav", "c.wav"], out
    assert b["files"] == ["a.wav", None, "c.wav"], out
    assert b["statuses"] == ["done", "error", "running"], out
    assert b["errors"] == ["", "decode failed", ""], out
    assert b["itemsMatch"] == [True, True, True], out
    assert out["after"]["results"] == ["b"], out
    assert out["after"]["outName"] == "b.enhanced.flac", out
    assert out["after"]["busy"] is False and out["after"]["starting"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_cancelled_rows_are_not_failed_or_retried():
    out = _run_console(r'''
let driveCalls = 0;
driveQueue = () => { driveCalls++; };
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'c', file: { name: 'c.wav', size: 10 }, status: 'queued', progress: 0 },
];
batch = { id: 'b1', apiBase: '', items: queue, results: new Map(), fetching: new Set(),
          started: Date.now(), summary: '' };
__fetchHandler = async (url, opts = {}) => {
  if (url.includes('/file/0/result')) {
    return { ok: true, status: 200, blob: async () => new Blob(['A']), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
await applyBatch({ stage: 'running', total: 3, elapsed: 1, gpu: 'stub', files: [
  { status: 'done', progress: 1, duration: 1, fmt: 'flac' },
  { status: 'error', error: 'boom', progress: 1 },
  { status: 'cancelled', progress: 0.5 },
] });
await new Promise((r) => globalThis.setTimeout(r, 20));
renderBatchStrip();
const strip = { retryHidden: $('#batchRetry').hidden, retryText: $('#batchRetry').textContent,
                meta: $('#batchMeta').textContent };
const statusesBefore = queue.map((q) => q.status);
const errorsBefore = queue.map((q) => q.error);
retryFailed();
const statusesAfter = queue.map((q) => q.status);
process.stdout.write(JSON.stringify({ strip, statusesBefore, errorsBefore, statusesAfter, driveCalls }));
''')
    assert out["statusesBefore"] == ["done", "error", "cancelled"], out
    assert out["errorsBefore"] == [None, "boom", ""], out
    assert out["strip"]["retryHidden"] is False and out["strip"]["retryText"] == "Retry failed (1)", out
    assert "1 failed" in out["strip"]["meta"] and "1 cancelled" in out["strip"]["meta"], out
    assert "2 failed" not in out["strip"]["meta"], out
    assert out["statusesAfter"] == ["done", "queued", "cancelled"], out
    assert out["driveCalls"] == 1


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_collect_result_ignores_a_superseded_batch():
    out = _run_console(r'''
queue = [{ id: 'a', file: { name: 'a.wav', size: 10 }, status: 'running', progress: 0 }];
const q1 = queue[0];
const b1 = { id: 'b1', apiBase: '', items: [q1], results: new Map(), fetching: new Set(),
             started: Date.now(), summary: '' };
const b2 = { id: 'b2', apiBase: '', items: [], results: new Map(), fetching: new Set(),
             started: Date.now(), summary: '' };
batch = b1;
const gate = __deferred();
__fetchHandler = async (url, opts = {}) => {
  if (url.includes('/file/0/result')) {
    return { ok: true, status: 200, blob: async () => { await gate.promise; return new Blob(['OLD']); },
             text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
const p = collectBatchResult(0, { fmt: 'flac' }, b1);
await new Promise((r) => globalThis.setTimeout(r, 5));
batch = b2;
gate.resolve();
await p;
const cross = { b1: b1.results.size, b2: b2.results.size };
batch = b1;
__fetchHandler = async () => ({ ok: true, status: 200, blob: async () => new Blob(['NEW']), text: async () => '' });
await collectBatchResult(0, { fmt: 'flac' }, b1);
const normal = { b1: b1.results.size, has: b1.results.has('a') };
process.stdout.write(JSON.stringify({ cross, normal }));
''')
    assert out["cross"] == {"b1": 0, "b2": 0}, out
    assert out["normal"] == {"b1": 1, "has": True}, out


# ---------------------------------------------------------------- youtube console (node)
_YT_PRELUDE = r'''
const __log = { focus: [], fetches: [], downloads: [] };
function __fakeEl(id) {
  return {
    id: id || '', hidden: false, disabled: false, inert: false, value: '', checked: false,
    textContent: '', innerHTML: '', dataset: {}, __on: {}, __attrs: {}, style: {},
    classList: {
      __set: new Set(),
      add(c) { this.__set.add(c); }, remove(c) { this.__set.delete(c); },
      contains(c) { return this.__set.has(c); },
      toggle(c, force) {
        if (force === undefined) force = !this.__set.has(c);
        if (force) this.__set.add(c); else this.__set.delete(c);
        return force;
      },
    },
    setAttribute(k, v) { this.__attrs[k] = String(v); },
    getAttribute(k) { return k in this.__attrs ? this.__attrs[k] : null; },
    removeAttribute(k) { delete this.__attrs[k]; },
    addEventListener(type, fn) { (this.__on[type] = this.__on[type] || []).push(fn); },
    querySelector() { return __fakeEl(); },
    querySelectorAll() { return []; },
    getBoundingClientRect() { return { top: 0, left: 0, right: 0, bottom: 0, width: 0, height: 0 }; },
    closest(sel) { return sel === 'button[data-q]' && this.dataset.q ? this : null; },
    focus() { document.activeElement = this; __log.focus.push(this.id); },
    click() { (this.__on.click || []).forEach((fn) => fn({ target: this, preventDefault(){} })); },
    contains() { return false; },
  };
}
const __els = new Map();
function $(sel) {
  if (!__els.has(sel)) __els.set(sel, __fakeEl(sel.startsWith('#') ? sel.slice(1) : sel));
  return __els.get(sel);
}
const document = { activeElement: null, querySelector(sel) { return $(sel); }, querySelectorAll() { return []; } };
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtBytes = (n) => String(n) + ' B';
const stripMediaExt = (s) => String(s || '').replace(/\.(wav|wave|mp3|m4a|mp4|m4v|mov|flac|ogg|opus|webm|mkv|avi|mpe?g|aac|aiff?)$/i, '');
const toast = () => {};
let ytInfo = { available: true, hint: '', mp4: true, version: '' };
let mp4Batch = false;
let queue = [], busy = false, queueDone = false, batch = null, file = null;
const outfmtSel = { value: 'flac' };
const lsGet = () => '', lsSet = () => {};
const navigator = { userAgent: '' };
let renderQueue = () => {}, saveQueue = () => {}, updateEstimate = () => {};
const qid = () => 'q' + Math.random().toString(36).slice(2, 8);
let selectGen = 0, selectAbort = null, pickSeq = 0, activeRunId = null;
let inPeaks = null, inInfo = {}, active = 'in', inURL = null;
const slot = __fakeEl('fileslot'), fname = __fakeEl(), fspecs = __fakeEl();
const releaseInURL = () => {};
const releaseOutURL = () => {};
const resetResult = () => {};
const updateFileNav = () => {};
const syncWorkspaceUI = () => {};
const updateEmptyStates = () => {};
const renderReceiptPlaceholder = () => {};
const updateSessionMeta = () => {};
const applyLiveEq = () => {};
const loadInputPreview = async () => true;
const recordError = () => {};
const errText = (err, fallback) => (err && err.name === 'TypeError')
  ? 'Could not reach the server - is it still running?'
  : ((err && err.message) || fallback);
const sleep = (ms) => new Promise((r) => setTimeout(r, 0));
const transientStatus = (s) => s === 408 || s === 429 || s >= 500;
async function fetchWithRetry(url, opts = {}, { tries = 4, baseMs = 400, maxMs = 8000, onRetry = null } = {}) {
  return fetch(url, opts);
}
let queueAutoStart = false, ytActive = 0;
const YT_DL_CONCURRENCY = 3;
const pendingDownloads = () => queue.filter((q) => q.yt && !q.file && (q.status === 'resolving' || q.status === 'downloading'));
function pumpDownloads() {
  for (const q of pendingDownloads()) {
    if (!q._dl) { q._dl = true; downloadYouTube(q); }
  }
}
let __fetchHandler = async (url, opts) => ({ ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) });
let fetch = async (url, opts = {}) => {
  __log.fetches.push({ url: String(url), method: (opts.method || 'GET').toUpperCase(), body: opts.body || '' });
  return __fetchHandler(String(url), opts);
};
const __deferred = () => { let resolve, reject; const promise = new Promise((res, rej) => { resolve = res; reject = rej; }); return { promise, resolve, reject }; };
function fire(el, type, ev = {}) {
  ev.preventDefault = ev.preventDefault || (() => {});
  (el.__on[type] || []).forEach((fn) => fn(ev));
}
$('#ytVideo').dataset.q = 'video';
$('#ytAudio').dataset.q = 'audio';
$('#ytChoice').querySelectorAll = (sel) => sel === 'button[data-q]' ? [$('#ytVideo'), $('#ytAudio')] : [];
const __ytBoxes = [];
const __ytList = $('#ytList');
Object.defineProperty(__ytList, 'innerHTML', {
  get() { return this.__html || ''; },
  set(v) {
    this.__html = String(v);
    __ytBoxes.length = 0;
    for (const m of String(v).matchAll(/data-i="(\d+)"/g)) {
      const cb = __fakeEl('cb' + m[1]);
      cb.dataset.i = m[1]; cb.checked = true;
      __ytBoxes.push(cb);
    }
  },
});
__ytList.querySelectorAll = (sel) => sel === 'input[type="checkbox"]' ? __ytBoxes : [];
'''


def _run_youtube_console(driver):
    """Run a driver against the console's own YouTube block from web/index.html under node."""
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    start = src.index("  /* ---------- youtube input: resolve a link, pick entries, download into the queue ---------- */")
    end = src.index("  function clearFile() {")
    script = _YT_PRELUDE + "\n" + src[start:end] + "\n" + driver
    with tempfile.TemporaryDirectory() as td:  # a file, not -e: Windows caps the command line
        path = Path(td) / "youtube.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_youtube_input_splits_into_quality_buttons_and_adds_single_video():
    out = _run_youtube_console(r'''
downloadYouTube = async (q) => { __log.downloads.push(q); };
const out = {};
fire($('#ytToggle'), 'click');
out.open = { open: $('#ytWrap').dataset.open, stage: $('#ytPanel').dataset.stage,
  focus: document.activeElement && document.activeElement.id,
  choiceInert: $('#ytChoice').inert, rowInert: $('#ytInputRow').inert,
  listHidden: $('#ytListWrap').hidden };
$('#ytUrl').value = '   ';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
out.empty = { stage: $('#ytPanel').dataset.stage, status: $('#ytStatus').innerHTML,
  err: $('#ytStatus').classList.contains('err'), invalid: $('#ytUrl').getAttribute('aria-invalid'),
  focus: document.activeElement && document.activeElement.id };
$('#ytUrl').value = 'https://example.com/watch?v=abc';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
out.invalid = { stage: $('#ytPanel').dataset.stage, status: $('#ytStatus').innerHTML,
  err: $('#ytStatus').classList.contains('err'), invalid: $('#ytUrl').getAttribute('aria-invalid') };
$('#ytUrl').value = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
out.choice = { stage: $('#ytPanel').dataset.stage, rowInert: $('#ytInputRow').inert,
  choiceInert: $('#ytChoice').inert, focus: document.activeElement && document.activeElement.id,
  status: $('#ytStatus').innerHTML, invalid: $('#ytUrl').getAttribute('aria-invalid') };
fire($('#ytChoice'), 'keydown', { key: 'ArrowRight' });
out.arrowRight = document.activeElement && document.activeElement.id;
fire($('#ytChoice'), 'keydown', { key: 'ArrowLeft' });
out.arrowLeft = document.activeElement && document.activeElement.id;
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/resolve') {
    return { ok: true, status: 200, json: async () => ({ kind: 'video', entries: [
      { url: 'https://www.youtube.com/watch?v=dQw4w9WgXcQ', title: 'Song', duration: 65, thumbnail: '' }] }),
      text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
fire($('#ytChoice'), 'click', { target: $('#ytAudio') });
await new Promise((r) => globalThis.setTimeout(r, 10));
out.audio = { stage: $('#ytPanel').dataset.stage, status: $('#ytStatus').innerHTML,
  value: $('#ytUrl').value, focus: document.activeElement && document.activeElement.id,
  queue: queue.map((q) => ({ title: q.yt.title, quality: q.yt.quality })),
  downloads: __log.downloads.map((q) => ({ title: q.yt.title, quality: q.yt.quality })),
  resolveBody: JSON.parse(__log.fetches.filter((f) => f.url === '/youtube/resolve').pop().body) };
$('#ytUrl').value = 'dQw4w9WgXcQ';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
fire($('#ytChoice'), 'click', { target: $('#ytVideo') });
await new Promise((r) => globalThis.setTimeout(r, 10));
out.video = { stage: $('#ytPanel').dataset.stage, status: $('#ytStatus').innerHTML,
  queue: queue.map((q) => ({ title: q.yt.title, quality: q.yt.quality })),
  downloads: __log.downloads.map((q) => ({ title: q.yt.title, quality: q.yt.quality })) };
$('#ytUrl').value = 'https://youtu.be/dQw4w9WgXcQ';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
fire($('#ytPanel'), 'keydown', { key: 'Escape' });
out.escape = { open: $('#ytWrap').dataset.open, expanded: $('#ytToggle').getAttribute('aria-expanded'),
  stage: $('#ytPanel').dataset.stage, focus: document.activeElement && document.activeElement.id,
  status: $('#ytStatus').innerHTML };
process.stdout.write(JSON.stringify(out));
''')
    assert out["open"] == {"open": "true", "stage": "input", "focus": "ytUrl",
                           "choiceInert": True, "rowInert": False, "listHidden": True}, out
    assert out["empty"]["stage"] == "input" and out["empty"]["err"] is True, out
    assert out["empty"]["status"] == "paste a YouTube link first", out
    assert out["empty"]["invalid"] == "true" and out["empty"]["focus"] == "ytUrl", out
    assert out["invalid"]["stage"] == "input" and out["invalid"]["err"] is True, out
    assert "not YouTube" in out["invalid"]["status"] and out["invalid"]["invalid"] == "true", out
    assert out["choice"] == {"stage": "choice", "rowInert": True, "choiceInert": False,
                             "focus": "ytVideo", "status": "", "invalid": "false"}, out
    assert out["arrowRight"] == "ytAudio" and out["arrowLeft"] == "ytVideo", out
    assert out["audio"]["stage"] == "input" and out["audio"]["value"] == "", out
    assert out["audio"]["focus"] == "ytToggle", out
    assert "added" in out["audio"]["status"] and "audio only" in out["audio"]["status"], out
    assert out["audio"]["queue"] == [{"title": "Song", "quality": "audio"}], out
    assert out["audio"]["downloads"] == [{"title": "Song", "quality": "audio"}], out
    assert out["audio"]["resolveBody"] == {
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "cookies_from_browser": None}, out
    assert out["video"]["stage"] == "input" and "video · MP4" in out["video"]["status"], out
    assert out["video"]["queue"] == [{"title": "Song", "quality": "audio"},
                                     {"title": "Song", "quality": "video"}], out
    assert out["video"]["downloads"] == out["video"]["queue"], out
    assert out["escape"] == {"open": "false", "expanded": "false", "stage": "input",
                             "focus": "ytToggle", "status": ""}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_youtube_playlist_resolves_and_adds_with_chosen_quality():
    out = _run_youtube_console(r'''
downloadYouTube = async (q) => { __log.downloads.push(q); };
fire($('#ytToggle'), 'click');
$('#ytUrl').value = 'https://www.youtube.com/playlist?list=PL123';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/resolve') {
    return { ok: true, status: 200, json: async () => ({ kind: 'playlist', title: 'Mix', count: 2, truncated: false,
      entries: [
        { url: 'https://www.youtube.com/watch?v=a', title: 'One', duration: 60, thumbnail: '' },
        { url: 'https://www.youtube.com/watch?v=b', title: 'Two', duration: 120, thumbnail: '' },
      ] }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
fire($('#ytChoice'), 'click', { target: $('#ytVideo') });
await new Promise((r) => globalThis.setTimeout(r, 10));
const out = {};
out.list = { stage: $('#ytPanel').dataset.stage, listHidden: $('#ytListWrap').hidden,
  rowInert: $('#ytInputRow').inert, choiceInert: $('#ytChoice').inert,
  status: $('#ytStatus').innerHTML, focus: document.activeElement && document.activeElement.id,
  count: $('#ytCount').textContent, queueText: $('#ytQueue').textContent, queueDisabled: $('#ytQueue').disabled,
  boxes: __ytBoxes.length };
__ytBoxes[1].checked = false;
fire(__ytBoxes[1], 'change');
out.partial = { count: $('#ytCount').textContent, queueText: $('#ytQueue').textContent,
  all: $('#ytAll').checked };
fire($('#ytQueue'), 'click');
out.added = { stage: $('#ytPanel').dataset.stage, listHidden: $('#ytListWrap').hidden,
  status: $('#ytStatus').innerHTML, value: $('#ytUrl').value,
  focus: document.activeElement && document.activeElement.id,
  queue: queue.map((q) => ({ title: q.yt.title, quality: q.yt.quality })),
  downloads: __log.downloads.map((q) => ({ title: q.yt.title, quality: q.yt.quality })) };
$('#ytUrl').value = 'https://www.youtube.com/playlist?list=PL123';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
fire($('#ytChoice'), 'click', { target: $('#ytAudio') });
await new Promise((r) => globalThis.setTimeout(r, 10));
out.reopened = { stage: $('#ytPanel').dataset.stage, listHidden: $('#ytListWrap').hidden };
fire($('#ytCancel'), 'click');
out.cancelled = { stage: $('#ytPanel').dataset.stage, listHidden: $('#ytListWrap').hidden,
  status: $('#ytStatus').innerHTML, focus: document.activeElement && document.activeElement.id };
process.stdout.write(JSON.stringify(out));
''')
    assert out["list"]["stage"] == "list" and out["list"]["listHidden"] is False, out
    assert out["list"]["rowInert"] is True and out["list"]["choiceInert"] is True, out
    assert "Mix" in out["list"]["status"] and "2 entries" in out["list"]["status"], out
    assert out["list"]["focus"] == "cb0" and out["list"]["boxes"] == 2, out
    assert out["list"]["count"] == "2 of 2 selected · 3:00", out
    assert out["list"]["queueText"] == "Add 2 to queue" and out["list"]["queueDisabled"] is False, out
    assert out["partial"] == {"count": "1 of 2 selected · 1:00", "queueText": "Add 1 to queue",
                              "all": False}, out
    assert out["added"]["stage"] == "input" and out["added"]["listHidden"] is True, out
    assert out["added"]["status"] == "added <b>1</b> from <b>Mix</b> to the queue", out
    assert out["added"]["value"] == "" and out["added"]["focus"] == "ytToggle", out
    assert out["added"]["queue"] == [{"title": "One", "quality": "video"}], out
    assert out["added"]["downloads"] == out["added"]["queue"], out
    assert out["reopened"] == {"stage": "list", "listHidden": False}, out
    assert out["cancelled"] == {"stage": "input", "listHidden": True, "status": "",
                                "focus": "ytUrl"}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_youtube_resolve_error_returns_to_input_and_late_answer_is_ignored():
    out = _run_youtube_console(r'''
downloadYouTube = async (q) => { __log.downloads.push(q); };
fire($('#ytToggle'), 'click');
$('#ytUrl').value = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ';
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/resolve') {
    return { ok: false, status: 400, json: async () => ({ detail: 'not YouTube' }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '' };
};
fire($('#ytChoice'), 'click', { target: $('#ytAudio') });
await new Promise((r) => globalThis.setTimeout(r, 10));
const out = {};
out.error = { stage: $('#ytPanel').dataset.stage, status: $('#ytStatus').innerHTML,
  err: $('#ytStatus').classList.contains('err'), invalid: $('#ytUrl').getAttribute('aria-invalid'),
  value: $('#ytUrl').value, focus: document.activeElement && document.activeElement.id,
  queue: queue.length, videoDisabled: $('#ytVideo').disabled, audioDisabled: $('#ytAudio').disabled };
const gate = __deferred();
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/resolve') {
    return { ok: true, status: 200, json: async () => { await gate.promise; return { kind: 'video', entries: [
      { url: 'https://www.youtube.com/watch?v=dQw4w9WgXcQ', title: 'Late', duration: 10, thumbnail: '' }] }; },
      text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '' };
};
fire($('#ytUrl'), 'keydown', { key: 'Enter' });
fire($('#ytChoice'), 'click', { target: $('#ytVideo') });
fire($('#ytPanel'), 'keydown', { key: 'Escape' });
gate.resolve();
await new Promise((r) => globalThis.setTimeout(r, 10));
out.late = { open: $('#ytWrap').dataset.open, stage: $('#ytPanel').dataset.stage,
  queue: queue.length, downloads: __log.downloads.length, status: $('#ytStatus').innerHTML };
process.stdout.write(JSON.stringify(out));
''')
    assert out["error"] == {"stage": "input", "status": "not YouTube", "err": True, "invalid": "true",
                            "value": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "focus": "ytUrl",
                            "queue": 0, "videoDisabled": False, "audioDisabled": False}, out
    assert out["late"] == {"open": "false", "stage": "input", "queue": 0, "downloads": 0,
                           "status": ""}, out


def test_console_youtube_markup_is_one_paste_box_then_two_quality_buttons():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    assert "or select a whole folder" not in html
    assert 'id="pickFolder"' not in html and 'id="folder"' not in html
    assert "folderInput" not in html and "AUDIO_RE" not in html
    assert 'id="ytAdd"' not in html and 'id="ytMode"' not in html and 'id="ytHint"' not in html
    assert 'id="ytUrl"' in html and 'id="ytChoice"' in html and 'class="yt-box"' in html
    assert ">Video · MP4</button>" in html and ">Audio only</button>" in html
    assert html.index('id="ytVideo"') < html.index('id="ytAudio"')
    assert "yt-head" not in html and "yt-foot" not in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_reorder_queued_items_swaps_and_saves():
    out = _run_console(r'''
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'c', file: { name: 'c.wav', size: 10 }, status: 'queued', progress: 0 },
];
renderQueue();
const html = $('#queueList').innerHTML;
const names = () => queue.map((q) => qName(q));
const saved = () => JSON.parse(__store.get('reuseQueue')).items.map((i) => i.name);
moveQueueItem(0, 1);
const afterDown = { names: names(), saved: saved() };
moveQueueItem(0, -1);  // already first: no-op
const afterNoop = names();
moveQueueItem(2, 1);  // already last: no-op
const afterLast = names();
busy = true;
renderQueue();
const busyHtml = $('#queueList').innerHTML;
moveQueueItem(0, 1);
const afterBusy = names();
busy = false;
process.stdout.write(JSON.stringify({ html, afterDown, afterNoop, afterLast, busyHtml, afterBusy }));
''')
    assert 'aria-label="Move a.wav up"' in out["html"] and 'aria-label="Move a.wav down"' in out["html"]
    assert 'data-move="0" data-dir="-1" aria-label="Move a.wav up" disabled' in out["html"]
    assert 'data-move="2" data-dir="1" aria-label="Move c.wav down" disabled' in out["html"]
    assert out["afterDown"]["names"] == ["b.wav", "a.wav", "c.wav"]
    assert out["afterDown"]["saved"] == ["b.wav", "a.wav", "c.wav"]
    assert out["afterNoop"] == ["b.wav", "a.wav", "c.wav"]
    assert out["afterLast"] == ["b.wav", "a.wav", "c.wav"]
    assert "q-move" not in out["busyHtml"]
    assert out["afterBusy"] == ["b.wav", "a.wav", "c.wav"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_pause_stops_after_current_file_and_resume_continues():
    out = _run_console(r'''
probeDuration = async () => 1;
const cancels = [];
__fetchHandler = async (url, opts = {}) => {
  const method = (opts.method || 'GET').toUpperCase();
  if (url.endsWith('/cancel')) {
    cancels.push(url);
    return { ok: true, status: 200, json: async () => ({}), text: async () => '' };
  }
  if (url.includes('/file/0/result')) {
    return { ok: true, status: 200, blob: async () => new Blob(['A']), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'running', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'running', progress: 0 },
  { id: 'c', file: { name: 'c.wav', size: 10 }, status: 'running', progress: 0 },
];
batch = { id: 'b1', apiBase: '', gen: 1, items: queue, results: new Map(), fetching: new Set(),
          started: Date.now(), summary: '' };
busy = true;
pauseQueue();
const paused = { queuePaused, pauseAt: batch.pauseAt, btn: $('#queuePause').textContent,
                 tag: $('#queuePausedTag').textContent };
await applyBatch({ stage: 'running', total: 3, elapsed: 1, gpu: 'stub', files: [
  { status: 'running', progress: 0.5 }, { status: 'pending' }, { status: 'pending' }] });
const whileRunning = { cancels: cancels.length, pauseSent: !!batch.pauseSent };
await applyBatch({ stage: 'running', total: 3, elapsed: 2, gpu: 'stub', files: [
  { status: 'done', progress: 1, duration: 1, fmt: 'flac' }, { status: 'running', progress: 0.2 },
  { status: 'pending' }] });
const afterCurrent = { cancels: cancels.length, pauseSent: !!batch.pauseSent, paused: !!batch.paused };
await new Promise((r) => globalThis.setTimeout(r, 20));
await finishBatch({ stage: 'cancelled', total: 3, elapsed: 2, gpu: 'stub', files: [
  { status: 'done', progress: 1, duration: 1, fmt: 'flac' }, { status: 'cancelled' }, { status: 'cancelled' }] });
busy = false;
renderQueue();
const stopped = { statuses: queue.map((q) => q.status), summary: batch.summary, queueDone,
                  queuePaused, btn: $('#queuePause').textContent, tag: $('#queuePausedTag').textContent,
                  meta: $('#batchMeta').textContent, results: [...batch.results.keys()],
                  saved: JSON.parse(__store.get('reuseQueue')) };
let drives = 0;
driveQueue = () => { drives++; };
resumeQueue();
const resumed = { queuePaused, drives, summary: batch.summary, btn: $('#queuePause').textContent,
                  tag: $('#queuePausedTag').textContent };
process.stdout.write(JSON.stringify({ paused, whileRunning, afterCurrent, stopped, resumed }));
''')
    assert out["paused"] == {"queuePaused": True, "pauseAt": 0, "btn": "resume",
                             "tag": "pausing…"}, out
    assert out["whileRunning"] == {"cancels": 0, "pauseSent": False}, out
    assert out["afterCurrent"] == {"cancels": 1, "pauseSent": True, "paused": True}, out
    s = out["stopped"]
    assert s["statuses"] == ["done", "queued", "queued"], out
    assert s["summary"] == "paused" and s["queueDone"] is False and s["queuePaused"] is True, out
    assert s["btn"] == "resume" and s["tag"] == "paused", out
    assert "paused" in s["meta"] and "2 queued" in s["meta"], out
    assert s["results"] == ["a"], out
    assert s["saved"]["paused"] is True and [i["status"] for i in s["saved"]["items"]] == ["done", "queued", "queued"]
    assert out["resumed"] == {"queuePaused": False, "drives": 1, "summary": "",
                              "btn": "pause", "tag": ""}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_pause_and_other_tab_block_drive_queue():
    out = _run_console(r'''
let starts = 0;
startBatch = async () => { starts++; };
startNext = async () => { starts++; };
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'queued', progress: 0 },
];
queuePaused = true;
renderQueue();
driveQueue();
const paused = { starts, btn: $('#queuePause').textContent, tag: $('#queuePausedTag').textContent };
queuePaused = false;
otherTabBusy = { tab: 'other', label: 'batch', at: Date.now() };
driveQueue();
const blocked = { starts };
otherTabBusy = null;
driveQueue();
const free = { starts };
queue = [{ id: 'c', file: { name: 'c.wav', size: 10 }, status: 'done', progress: 100 }];
queuePaused = true;
renderQueue();
const cleared = { queuePaused, btnHidden: $('#queuePause').hidden };
process.stdout.write(JSON.stringify({ paused, blocked, free, cleared }));
''')
    assert out["paused"] == {"starts": 0, "btn": "resume", "tag": "paused"}, out
    assert out["blocked"] == {"starts": 0}, out
    assert out["free"] == {"starts": 1}, out
    assert out["cleared"] == {"queuePaused": False, "btnHidden": True}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_restore_keeps_paused_state():
    out = _run_console(r'''
__store.set('reuseQueue', JSON.stringify({ v: 2, paused: true, items: [
  { id: 'a', name: 'a.wav', status: 'queued' }] }));
__idb.set('q:a', { name: 'a.wav', size: 10 });
const ok = await restoreQueue();
process.stdout.write(JSON.stringify({ ok, queuePaused, statuses: queue.map((q) => q.status),
  btn: $('#queuePause').textContent, tag: $('#queuePausedTag').textContent }));
''')
    assert out == {"ok": True, "queuePaused": True, "statuses": ["queued"],
                   "btn": "resume", "tag": "paused"}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_restore_paused_batch_after_terminal_cancel():
    out = _run_console(r'''
__store.set('reuseQueue', JSON.stringify({
  v: 2, paused: true,
  items: [
    { id: 'a', name: 'a.wav', status: 'done' },
    { id: 'b', name: 'b.wav', status: 'done' },
    { id: 'c', name: 'c.wav', status: 'queued' },
    { id: 'd', name: 'd.wav', status: 'queued' },
  ],
  batch: { id: 'b1', apiBase: '' },
}));
__idb.set('q:c', { name: 'c.wav', size: 10 });
__idb.set('q:d', { name: 'd.wav', size: 10 });
let gets = 0;
__fetchHandler = async (url, opts = {}) => {
  if (url === '/batch/b1') {
    gets++;
    return { ok: true, status: 200, json: async () => ({ stage: 'cancelled', total: 4, done: 2, failed: 0,
      files: [{ status: 'done' }, { status: 'done' }, { status: 'cancelled' }, { status: 'cancelled' }] }),
      text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
const ok = await restoreQueue();
const restored = { ok, gets, queuePaused, statuses: queue.map((q) => q.status), names: queue.map((q) => qName(q)),
  btn: $('#queuePause').textContent, tag: $('#queuePausedTag').textContent,
  saved: JSON.parse(__store.get('reuseQueue') || 'null') };
let drives = 0;
driveQueue = () => { drives++; };
resumeQueue();
const resumed = { queuePaused, drives, btn: $('#queuePause').textContent, tag: $('#queuePausedTag').textContent };
process.stdout.write(JSON.stringify({ restored, resumed }));
''')
    r = out["restored"]
    assert r["ok"] is True and r["gets"] == 1, out
    assert r["queuePaused"] is True and r["statuses"] == ["queued", "queued"], out
    assert r["names"] == ["c.wav", "d.wav"], out
    assert r["btn"] == "resume" and r["tag"] == "paused", out
    assert r["saved"]["paused"] is True and "batch" not in r["saved"], out
    assert [i["status"] for i in r["saved"]["items"]] == ["queued", "queued"], out
    assert out["resumed"] == {"queuePaused": False, "drives": 1, "btn": "pause", "tag": ""}, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_single_resume_result_joins_batch_results():
    out = _run_console(r'''
probeDuration = async () => 1;
const entries = [];
zipStore = (list) => { entries.push(...list); return new Blob([]); };
let zipName = '';
document.createElement = () => {
  const el = __fakeEl();
  el.click = () => { zipName = el.download; };
  return el;
};
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'done', progress: 100 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'done', progress: 100 },
  { id: 'c', file: { name: 'c.wav', size: 10 }, status: 'queued', progress: 0 },
];
batch = { id: 'b1', apiBase: '', gen: 1, items: queue.slice(0, 2), results: new Map([
  ['a', { blob: new Blob(['A']), fmt: 'flac' }],
  ['b', { blob: new Blob(['B']), fmt: 'flac' }],
]), fetching: new Set(), started: Date.now(), summary: 'paused' };
__fetchHandler = async (url, opts = {}) => {
  if (url.startsWith('/enhance?')) {
    return { ok: true, status: 200, json: async () => ({ job: 'j3' }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
await startNext();
renderQueue();
const html = $('#queueList').innerHTML;
const after = { statuses: queue.map((q) => q.status), results: [...batch.results.keys()],
  summary: batch.summary, meta: $('#batchMeta').textContent, hasRow: !!rowResult(queue[2]),
  dl: (html.match(/class="q-dl"/g) || []).length };
await downloadBatch();
process.stdout.write(JSON.stringify({ after, entries: entries.map((e) => e.name), zipName }));
''')
    a = out["after"]
    assert a["statuses"] == ["done", "done", "done"], out
    assert a["results"] == ["a", "b", "c"], out
    assert a["summary"] == "" and a["meta"] == "3/3 done", out
    assert a["hasRow"] is True and a["dl"] == 3, out
    assert out["entries"] == ["a.enhanced.flac", "b.enhanced.flac", "c.enhanced.flac"], out
    assert out["zipName"] == "reuse-batch-b1.zip", out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_single_resume_after_paused_reload_joins_batch_results():
    out = _run_console(r'''
probeDuration = async () => 1;
const entries = [];
zipStore = (list) => { entries.push(...list); return new Blob([]); };
let zipName = '';
document.createElement = () => {
  const el = __fakeEl();
  el.click = () => { zipName = el.download; };
  return el;
};
__store.set('reuseQueue', JSON.stringify({ v: 2, paused: true, items: [
  { id: 'c', name: 'c.wav', status: 'queued' }] }));
__idb.set('q:c', { name: 'c.wav', size: 10 });
__fetchHandler = async (url, opts = {}) => {
  if (url.startsWith('/enhance?')) {
    return { ok: true, status: 200, json: async () => ({ job: 'j3' }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
const restored = await restoreQueue();
const before = { restored, batch: batch, queuePaused, statuses: queue.map((q) => q.status) };
resumeQueue();
await new Promise((r) => setTimeout(r, 20));
renderQueue();
const html = $('#queueList').innerHTML;
const after = { statuses: queue.map((q) => q.status), results: batch ? [...batch.results.keys()] : null,
  summary: batch ? batch.summary : null, meta: $('#batchMeta').textContent,
  stripHidden: $('#batchStrip').hidden, hasRow: !!rowResult(queue[0]),
  dl: (html.match(/class="q-dl"/g) || []).length };
await downloadBatch();
process.stdout.write(JSON.stringify({ before, after, entries: entries.map((e) => e.name), zipName }));
''')
    assert out["before"]["restored"] is True and out["before"]["batch"] is None, out
    assert out["before"]["queuePaused"] is True and out["before"]["statuses"] == ["queued"], out
    a = out["after"]
    assert a["statuses"] == ["done"], out
    assert a["results"] == ["c"], out
    assert a["summary"] == "" and a["meta"] == "1/1 done", out
    assert a["stripHidden"] is False, out
    assert a["hasRow"] is True and a["dl"] == 1, out
    assert out["entries"] == ["c.enhanced.flac"], out
    assert out["zipName"] == "reuse-batch-result.zip", out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_multitab_guard_survives_closed_tab_until_server_batch_ends():
    out = _run_multitab_console(r'''
await new Promise((r) => setTimeout(r, 20));
const first = { hidden: $('#tabNotice').hidden, text: $('#tabNotice').innerHTML, busy: !!otherTabBusy,
  fetches: __batchFetches, drives };
pendingDrive = true;
__stage = 'done';
__intervals.forEach((fn) => fn());
await new Promise((r) => setTimeout(r, 20));
const cleared = { hidden: $('#tabNotice').hidden, busy: !!otherTabBusy, drives, pendingDrive };
busy = true; batch = { id: 'b2', apiBase: '' }; activeRunId = null;
__win.pagehide.forEach((fn) => fn());
const detached = JSON.parse(__store.get('reuseActiveTab') || 'null');
busy = true; batch = null; activeRunId = 'j9'; lastApiBase = '';
__win.pagehide.forEach((fn) => fn());
const job = JSON.parse(__store.get('reuseActiveTab') || 'null');
busy = true; batch = null; activeRunId = null;
__win.pagehide.forEach((fn) => fn());
const retired = __store.get('reuseActiveTab') || null;
process.stdout.write(JSON.stringify({ first, cleared, detached, job, retired }));
''')
    assert out["first"]["hidden"] is False and out["first"]["busy"] is True, out
    assert "Another tab is running a batch" in out["first"]["text"], out
    assert out["first"]["fetches"] == 1 and out["first"]["drives"] == 0, out
    assert out["cleared"] == {"hidden": True, "busy": False, "drives": 1, "pendingDrive": False}, out
    assert out["detached"]["tab"] == "tabB" and out["detached"]["detached"] is True, out
    assert out["detached"]["run"] == {"kind": "batch", "id": "b2", "apiBase": ""}, out
    assert out["job"]["run"] == {"kind": "job", "id": "j9", "apiBase": ""}, out
    assert out["retired"] is None, out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_multitab_stale_record_retired_after_run_finishes():
    out = _run_multitab_console(r'''
await new Promise((r) => setTimeout(r, 20));
const first = { hidden: $('#tabNotice').hidden, busy: !!otherTabBusy, fetches: __batchFetches };
__stage = 'done';
__intervals.forEach((fn) => fn());
await new Promise((r) => setTimeout(r, 20));
const cleared = { hidden: $('#tabNotice').hidden, busy: !!otherTabBusy, fetches: __batchFetches,
  stored: __store.get('reuseActiveTab') || null };
__intervals.forEach((fn) => fn());
await new Promise((r) => setTimeout(r, 20));
const after = { hidden: $('#tabNotice').hidden, busy: !!otherTabBusy, fetches: __batchFetches };
const stale = { tab: 'tabA', label: 'batch', at: Date.now() - 10000, detached: true,
  run: { kind: 'batch', id: 'b1', apiBase: '' } };
__store.set('reuseActiveTab', JSON.stringify({ ...stale, tab: 'tabC' }));
tabRetireRecord(stale);
const otherTab = JSON.parse(__store.get('reuseActiveTab') || 'null');
__store.set('reuseActiveTab', JSON.stringify({ ...stale, run: { kind: 'batch', id: 'b2', apiBase: '' } }));
tabRetireRecord(stale);
const otherRun = JSON.parse(__store.get('reuseActiveTab') || 'null');
__store.set('reuseActiveTab', JSON.stringify(stale));
tabRetireRecord(stale);
const retired = __store.get('reuseActiveTab') || null;
process.stdout.write(JSON.stringify({ first, cleared, after, otherTab, otherRun, retired }));
''')
    assert out["first"]["hidden"] is False and out["first"]["busy"] is True, out
    assert out["first"]["fetches"] == 1, out
    assert out["cleared"] == {"hidden": True, "busy": False, "fetches": 2, "stored": None}, out
    assert out["after"] == {"hidden": True, "busy": False, "fetches": 2}, out
    assert out["otherTab"]["tab"] == "tabC", out
    assert out["otherRun"]["run"]["id"] == "b2", out
    assert out["retired"] is None, out


# ---------------------------------------------------------------- console a11y / UX
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_queue_rows_expose_status_to_screen_readers():
    out = _run_console(r'''
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'running', progress: 42 },
  { id: 'c', file: { name: 'c.wav', size: 10 }, status: 'done', progress: 100 },
  { id: 'd', file: { name: 'd.wav', size: 10 }, status: 'error', progress: 0, error: 'decode failed' },
  { id: 'e', file: { name: 'e.wav', size: 10 }, status: 'cancelled', progress: 0 },
  { id: 'f', yt: { url: 'https://youtu.be/x', title: 'YT clip', quality: 'audio' }, status: 'queued', progress: 0 },
  { id: 'g', yt: { url: 'https://youtu.be/y', title: 'YT bad', quality: 'audio' }, status: 'error', progress: 0, error: 'download failed' },
];
queuePaused = true;
renderQueue();
process.stdout.write(JSON.stringify({ html: $('#queueList').innerHTML }));
''')
    html = out["html"]
    assert 'aria-label="a.wav:' not in html  # status is real text, not a listitem label
    assert '<span class="sr-only">queued (paused)</span>' in html
    assert '<span class="sr-only">processing</span>' in html
    assert '<span class="sr-only">done</span>' in html
    assert '<span class="sr-only">failed</span>' in html
    assert '<span class="sr-only">cancelled</span>' in html
    assert '<span class="q-state">queued</span>' in html  # YouTube rows keep their visible state
    assert 'decode failed' in html and 'download failed' in html
    assert 'role="progressbar" aria-label="b.wav progress"' in html


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_render_queue_preserves_focus_across_poll_rerenders():
    out = _run_console(r'''
const focused = [];
function fakeBtn(label) {
  const b = __fakeEl();
  b.__attrs = { 'aria-label': label };
  b.setAttribute = (k, v) => { b.__attrs[k] = String(v); };
  b.getAttribute = (k) => (k in b.__attrs ? b.__attrs[k] : null);
  b.focus = () => { document.activeElement = b; focused.push(label); };
  return b;
}
queue = [
  { id: 'a', file: { name: 'a.wav', size: 10 }, status: 'queued', progress: 0 },
  { id: 'b', file: { name: 'b.wav', size: 10 }, status: 'queued', progress: 0 },
];
const removeB = fakeBtn('Remove b.wav from queue');
document.activeElement = removeB;
const ql = $('#queueList');
ql.contains = (el) => el === removeB;
ql.querySelectorAll = (sel) => sel === 'button, a' ? [removeB] : [];
renderQueue();
const kept = document.activeElement === removeB;
queue[1].status = 'running';  // the focused row's remove button disappears
ql.querySelectorAll = () => [];
const clearBtn = $('#queueClear');
clearBtn.focus = () => { document.activeElement = clearBtn; focused.push('queueClear'); };
const runEl = $('#run');
runEl.focus = () => { document.activeElement = runEl; focused.push('run'); };
renderQueue();
const fallback = document.activeElement === clearBtn ? 'queueClear' : (document.activeElement === runEl ? 'run' : null);
const pauseBtn = $('#queuePause');
pauseBtn.focus = () => { document.activeElement = pauseBtn; focused.push('pause'); };
queue = []; queuePaused = false; batch = null;
document.activeElement = pauseBtn;
renderPause();
const pauseFallback = document.activeElement === runEl ? 'run' : null;
process.stdout.write(JSON.stringify({ kept, fallback, pauseFallback, focused }));
''')
    assert out["kept"] is True, out
    assert out["fallback"] == "run", out
    assert out["pauseFallback"] == "run", out


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_job_progress_meter_reports_aria_valuenow():
    out = _run_console(r'''
const meter = $('#jobMeter');
const inner = __fakeEl();
meter.__attrs = {};
meter.setAttribute = (k, v) => { meter.__attrs[k] = String(v); };
meter.getAttribute = (k) => (k in meter.__attrs ? meter.__attrs[k] : null);
meter.querySelector = () => inner;
const snap = () => ({ now: meter.getAttribute('aria-valuenow'), width: inner.style.width });
setJobProgress(42); const mid = snap();
setJobProgress(0); const zero = snap();
setJobProgress(150); const high = snap();
setJobProgress(-5); const low = snap();
process.stdout.write(JSON.stringify({ mid, zero, high, low }));
''')
    assert out["mid"] == {"now": "42", "width": "42%"}, out
    assert out["zero"] == {"now": "0", "width": "0%"}, out
    assert out["high"] == {"now": "100", "width": "100%"}, out
    assert out["low"] == {"now": "0", "width": "0%"}, out


def _theme_block(html: str, selector: str) -> str:
    m = re.search(re.escape(selector) + r"\s*\{(.*?)\}", html, re.S)
    assert m, f"missing {selector} block"
    return m.group(1)


def _theme_vars(html: str, selector: str) -> dict[str, str]:
    block = _theme_block(html, selector)
    keys = re.findall(r"(--[a-z0-9-]+)\s*:", block)
    assert len(keys) == len(set(keys)), f"duplicate CSS variables in {selector}: {keys}"
    return dict(re.findall(r"(--[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})", block))


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))

    def f(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _contrast(a: str, b: str) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_console_theme_contrast_meets_wcag():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    themes = {
        "light": _theme_vars(html, ":root"),
        'dark': _theme_vars(html, '[data-theme="dark"]'),
    }
    surfaces = ("--bg", "--bg-2", "--panel", "--panel-2", "--raise")
    for name, v in themes.items():
        assert len(v) >= 20, name
        for fg in ("--text", "--text-2", "--muted", "--faint", "--amber", "--red"):
            for bg in surfaces:
                ratio = _contrast(v[fg], v[bg])
                assert ratio >= 4.5, f"{name} {fg} on {bg}: {ratio:.2f}"
        for bg in surfaces:
            ratio = _contrast(v["--control-line"], v[bg])
            assert ratio >= 3.0, f"{name} --control-line on {bg}: {ratio:.2f}"
            ratio = _contrast(v["--amber-border"], v[bg])
            assert ratio >= 3.0, f"{name} --amber-border on {bg}: {ratio:.2f}"
        assert _contrast(v["--on-amber"], v["--amber-hi"]) >= 4.5, name
        assert _contrast(v["--amber-deep"], v["--panel"]) >= 3.0, name
        assert _contrast(v["--ok"], v["--panel"]) >= 3.0, name


def test_console_markup_accessibility_and_shortcuts():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    assert '<a class="skip-link" href="#main">' in html
    assert 'id="main" tabindex="-1"' in html
    assert 'id="apiState" role="status"' in html
    assert 'id="modalLinkStatus" role="status"' in html
    assert 'id="ytCount" aria-live="polite"' in html
    assert 'id="copyLabel" aria-live="polite"' in html
    assert 'id="zoomLabel" aria-live="polite"' in html
    assert 'id="jobMeter" role="progressbar" aria-label="Job progress"' in html
    assert 'id="ytUrl"' in html and 'aria-describedby="ytStatus"' in html
    assert 'id="sr" aria-describedby="srHint"' in html
    assert '<span class="label" id="computeLabel">Compute</span>' in html
    assert 'id="copyReceipt" type="button"' in html
    assert 'id="play" type="button"' in html
    assert 'id="downloadAll"' in html and 'aria-label="Download all stored results as zip"' in html
    assert 'id="confirmDlg" aria-labelledby="confirmTitle" aria-describedby="confirmText"' in html
    assert 'id="keysDlg"' in html and 'id="keysHelp"' in html
    assert 'aria-keyshortcuts="Meta+Enter Control+Enter"' in html
    assert 'aria-keyshortcuts="Space"' in html
    assert html.count('aria-keyshortcuts="A"') == 1
    assert html.count('aria-keyshortcuts="B"') == 1
    assert 'id="newRun"' in html and 'New run' in html
    assert 'role="progressbar" aria-label="Batch progress"' in html
    assert 'id="toast" role="alert"' in html
    assert 'id="stage" role="status"' in html
    assert 'id="tabNotice" role="status"' in html
    assert 'id="queuePausedTag" role="status"' in html
    assert 'id="ytStatus" role="status"' in html
    assert 'id="receipt" aria-live="polite"' in html
    assert 'class="sr-only"' in html
    assert '@keyframes pulse { 50%' in html


def test_console_motion_system_tokens_and_reduced_motion():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    root = _theme_block(html, ":root")
    for token in ("--dur-1:", "--dur-2:", "--dur-3:", "--ease-out:", "--ease-in:", "--ease-spring:", "--ease-io:", "--focus-halo:"):
        assert token in root, token
    assert "transition: all" not in html
    for keyframe in ("rise-in", "fade-in", "pop-in", "q-in", "tick-pop", "bump", "spin", "shimmer",
                     "indeterminate", "dot-pulse", "dot-pop", "dot-shake", "check-pop", "stop-pulse",
                     "led-pulse", "scope-in", "scope-swap", "trace-draw", "shake", "log-in", "badge-in",
                     "panel-in", "wait-pulse"):
        assert f"@keyframes {keyframe} " in html, keyframe
    # entrances/exits and micro-interactions
    assert "@starting-style { .confirm[open]" in html
    assert "::details-content" in html and "interpolate-size: allow-keywords" in html
    assert ".seg::before" in html and ".seg:has(button:nth-child(2).on)::before" in html
    assert ".q-item.q-enter" in html and ".q-item.q-leave" in html
    assert ".drawer.open .run-list > *" in html
    assert ".receipt-grid > *" in html
    assert ".yt-list-wrap:not([hidden])" in html
    assert ".tab-notice:not([hidden])" in html
    assert ".batch-strip:not([hidden])" in html
    assert ".drop.drag .drop-icon" in html
    assert ".scope.swap #wave" in html
    assert "html.theme-anim body" in html
    assert ".btn.busy::before" in html
    assert ".fileslot.loading .specs::before" in html
    assert ".yt-panel[aria-busy=\"true\"] .yt-status::before" in html
    assert ".console.busy .meter[aria-valuenow=\"0\"]::after" in html
    assert ".q-item.running .q-bar i::after" in html
    # reduced motion: global kill switch plus explicit stops for the new motion
    rm = html[html.index("@media (prefers-reduced-motion: reduce) {"):]
    assert "animation-duration: .001ms !important" in rm
    assert "transition-duration: .001ms !important" in rm
    assert ".q-item.q-enter" in rm and ".confirm, .confirm::backdrop { transition: none !important; }" in rm
    assert ".meter::after, .meter i::after, .q-bar i::after, .batch-bar i::after { content: none !important; }" in rm
    assert ".theme-toggle svg { transition: none !important; }" in rm
    assert "details.adv::details-content, details.link-more::details-content {" in rm
    assert "transition: none !important; animation: none !important;" in rm
    # JS side: motion preference is checked before scripted animation
    assert "function reduceMotion()" in html
    assert "root.classList.add('theme-anim')" in html
    assert "function reconcileQueueRows(" in html
    assert "li.animate([{ transform:" in html
    assert "function setText(" in html and "function bump(" in html
    assert "scope.classList.add('swap')" in html
    assert "slot.classList.add('loading')" in html
    assert "copyReceipt.classList.add('copied')" in html


# ---------------------------------------------------------------- robustness sweep
def test_empty_uploads_are_rejected(http_server):
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"")
    assert code == 400 and json.loads(body)["detail"] == "empty upload"
    assert ds.JOBS == {}

    code, body, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(body)["batch"]
    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"")
    assert code == 400 and json.loads(body)["detail"] == "empty upload"
    assert ds.BATCHES[batch]["files"][0]["data"] is None
    code, body, _ = _request(f"{http_server}/batch/{batch}/start", "POST", b"")
    assert code == 409 and "still uploading" in json.loads(body)["detail"]


def test_modal_token_rejects_non_object_json(http_server):
    for raw in (b"[]", b'"x"', b"null", b"123"):
        code, body, _ = _request(f"{http_server}/modal/token", "POST", raw)
        assert code == 400 and json.loads(body)["detail"] == "invalid JSON"


def test_cancelled_collecting_batch_frees_uploaded_bytes(http_server):
    batch = _batch(http_server, ["a.wav"], [_wav_bytes(0.1)])
    with ds.LOCK:
        assert ds._store_bytes() > 0
    code, body, _ = _request(f"{http_server}/batch/{batch}/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    with ds.LOCK:
        assert ds.BATCHES[batch]["files"][0]["data"] is None
        assert ds._store_bytes() == 0


def test_modal_batch_cancel_before_spawn_clears_uploaded_data():
    b = _make_batch(["a.wav"], [b"A"])
    with ds.LOCK:
        ds.CANCELED.add("b1")
    ds._run_modal_batch("b1")
    assert b["stage"] == "cancelled" and b["files"][0]["data"] is None


def test_stub_batch_mkdir_failure_finishes_as_error(monkeypatch):
    b = _make_batch(["a.wav"], [b"A"])
    orig = Path.mkdir

    def boom(self, *a, **k):
        if self.name == "out":
            raise OSError("disk full")
        return orig(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", boom)
    ds._walk_batch("b1")
    st = ds._batch_view(b)
    assert st["stage"] == "error"
    assert "disk full" in st["message"]
    assert b["files"][0]["data"] is None


def test_batch_ingest_rejects_an_empty_download(http_server, tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "i1", "duration": 1.0, "size": 0,
                            "path": str(empty), "error": "", "created": time.time(),
                            "finished": time.time(), "dir": str(tmp_path / "i1")}
    code, raw, _ = _request(f"{http_server}/batch/{batch}/ingest?index=0", "POST",
                            json.dumps({"ingest": "i1"}).encode())
    assert code == 409 and "empty" in json.loads(raw)["detail"]
    assert ds.BATCHES[batch]["files"][0].get("staged") is None


def test_youtube_download_thread_rejects_an_empty_file(monkeypatch, tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    monkeypatch.setattr(yt, "download", lambda *a, **k: empty)
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(), "finished": None,
                            "dir": str(tmp_path / "i1")}
    ds._youtube_download("i1")
    assert ds.INGESTS["i1"]["stage"] == "error"
    assert "no media file" in ds.INGESTS["i1"]["error"]


def test_youtube_endpoints_reject_a_malformed_url(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    for path in ("/youtube/resolve", "/youtube/download"):
        code, raw, _ = _request(f"{http_server}{path}", "POST",
                                json.dumps({"url": "http://[::1"}).encode(),
                                headers={"Content-Type": "application/json"})
        assert code == 400 and "not a link" in json.loads(raw)["detail"]


def test_youtube_blood_falls_back_on_a_malformed_summary(fake_blood, fake_ytdlp, tmp_path):
    fake_blood.configure(summary={"downloaded": "notalist"})
    p = yt.download("https://www.youtube.com/watch?v=dQw4w9WgXcQ", tmp_path / "d")
    assert p.is_file() and p.stat().st_size > 0


def test_youtube_blood_falls_back_when_the_file_is_empty(fake_blood, fake_ytdlp, tmp_path):
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "empty.wav").write_bytes(b"")
    fake_blood.configure(summary={"downloaded": [{"path": "empty.wav"}]})
    p = yt.download("https://www.youtube.com/watch?v=dQw4w9WgXcQ", dest)
    assert p.is_file() and p.stat().st_size > 0


def test_send_range_swallows_a_client_disconnect():
    class Sink:
        def write(self, data):
            raise BrokenPipeError

    h = object.__new__(ds.Handler)
    h.headers = {"Range": ""}
    h.wfile = Sink()
    h.command = "GET"
    h.close_connection = False
    h.send_response = lambda code: None
    h.send_header = lambda k, v: None
    h.end_headers = lambda: None
    h._send_range(10, "audio/wav", lambda a, b: b"x" * (b - a))
    assert h.close_connection is True


def test_batch_note_ignores_a_done_line_pointing_at_a_folder():
    b = _make_batch(["a.wav"], [b"A"])
    out_dir = Path(b["dir"]) / "out"
    out_dir.mkdir(parents=True)
    (out_dir / "0001.enhanced.flac").mkdir()
    ds._batch_note("b1", f"a.wav -> {out_dir / '0001.enhanced.flac'}")
    assert b["files"][0]["status"] == "pending"


# ---------------------------------------------------------------- results library + TTL
def _wait_job(http, job, want=("done", "error", "cancelled"), timeout=5):
    deadline = time.monotonic() + timeout
    st = {}
    while time.monotonic() < deadline:
        st = json.loads(_request(f"{http}/jobs/{job}")[1])
        if st.get("stage") in want:
            return st
        time.sleep(0.01)
    raise AssertionError(f"job never reached {want}: {st}")


def test_history_route_redirects_to_runs_view(http_server):
    import http.client
    import urllib.parse
    u = urllib.parse.urlparse(http_server)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=5)
    try:
        conn.request("GET", "/history")
        resp = conn.getresponse()
        assert resp.status == 302
        assert resp.getheader("Location") == "/?runs=1"
        resp.read()
        conn.request("GET", "/runs")
        resp = conn.getresponse()
        assert resp.status == 302 and resp.getheader("Location") == "/?runs=1"
        resp.read()
    finally:
        conn.close()


def test_results_library_lists_and_deletes_jobs_and_batches(http_server):
    payload = _wav_bytes(0.1)
    code, body, _ = _request(f"{http_server}/enhance?filename=clip.wav", "POST", payload)
    assert code == 200
    job = json.loads(body)["job"]
    _wait_job(http_server, job)
    batch = _batch(http_server, ["a.wav", "b.wav"], [_wav_bytes(0.1), _wav_bytes(0.1)])
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    _wait_stage(http_server, batch)

    code, body, _ = _request(f"{http_server}/results")
    assert code == 200
    data = json.loads(body)
    assert data["ttl_hours"] == 24.0
    jobs = {j["id"]: j for j in data["jobs"]}
    assert jobs[job]["kind"] == "job" and jobs[job]["status"] == "done"
    assert jobs[job]["filename"] == "clip.wav" and jobs[job]["size"] == len(payload)
    assert jobs[job]["download_url"] == f"/jobs/{job}/result"
    batches = {b["id"]: b for b in data["batches"]}
    b = batches[batch]
    assert b["kind"] == "batch" and b["status"] == "done" and b["total"] == 2
    assert b["size"] == 2 * len(_wav_bytes(0.1))
    assert {"elapsed", "gpu", "audio", "duration", "source"} <= set(jobs[job])
    assert {"elapsed", "gpu", "audio", "duration", "source"} <= set(b)
    assert {"duration", "channels"} <= set(b["files"][0])
    assert [f["url"] for f in b["files"]] == [
        f"/batch/{batch}/file/0/result", f"/batch/{batch}/file/1/result"]
    assert _request(f"{http_server}{jobs[job]['download_url']}")[0] == 200
    assert _request(f"{http_server}{b['files'][0]['url']}")[0] == 200

    code, body, _ = _request(f"{http_server}/results/{job}", "DELETE")
    assert code == 200 and json.loads(body) == {"deleted": True, "kind": "job"}
    assert job not in ds.JOBS
    code, body, _ = _request(f"{http_server}/results/{batch}", "DELETE")
    assert code == 200 and json.loads(body) == {"deleted": True, "kind": "batch"}
    assert batch not in ds.BATCHES
    code, body, _ = _request(f"{http_server}/results/nope", "DELETE")
    assert code == 200 and json.loads(body) == {"deleted": False}


def test_result_ttl_cleanup_dev_server(http_server, monkeypatch):
    old = time.time() - 2 * 3600
    with ds.LOCK:
        ds.JOBS["oldjob"] = {"stage": "done", "finished": old, "created": old, "fmt": "flac"}
        ds.FILES["oldjob"] = b"old"
        ds.JOBS["livejob"] = {"stage": "enhancing", "created": old}
        ds.BATCHES["oldbatch"] = {"stage": "done", "finished": old, "created": old,
                                  "fmt": "flac", "files": [], "dir": tempfile.mkdtemp()}
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "1")
    code, body, _ = _request(f"{http_server}/results")
    assert code == 200
    with ds.LOCK:
        assert "oldjob" not in ds.JOBS and "oldjob" not in ds.FILES
        assert "livejob" in ds.JOBS
        assert "oldbatch" not in ds.BATCHES
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "0")
    with ds.LOCK:
        ds.JOBS["oldjob2"] = {"stage": "done", "finished": old, "created": old}
    _request(f"{http_server}/results")
    with ds.LOCK:
        assert "oldjob2" in ds.JOBS  # TTL disabled: listing does not expire it
    _request(f"{http_server}/store/clear", "POST", b"")
    with ds.LOCK:
        assert "oldjob2" not in ds.JOBS  # store/clear still clears finished jobs


# ---------------------------------------------------------------- ops hardening
def test_upload_caps_are_configurable_dev_server(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "0.01")
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"x" * 20000)
    assert code == 413 and "audio too large (0.01 MB max)" in json.loads(body)["detail"]
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(body)["batch"]
    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"x" * 20000)
    assert code == 413 and "audio too large (0.01 MB max)" in json.loads(body)["detail"]

    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(body)["batch"]
    assert _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"x" * 15000)[0] == 200
    code, body, _ = _request(f"{http_server}/batch/{batch}/upload?index=1", "POST", b"y" * 15000)
    assert code == 413 and "batch upload too large (0.02 MB max)" in json.loads(body)["detail"]
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"x" * 30000)
    assert code == 413 and "audio too large (0.02 MB max)" in json.loads(body)["detail"]

    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.01")
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"x" * 20000)
    assert code == 507 and "storage is full" in json.loads(body)["detail"]
    assert json.loads(_request(f"{http_server}/store")[1])["max"] == int(0.01 * 1048576)

    monkeypatch.setenv("REUSE_MAX_BATCH_FILES", "2")
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav&filename=c.wav",
                             "POST", b"")
    assert code == 400 and "at most 2 files per batch" in json.loads(body)["detail"]


def test_rate_limit_dev_server(http_server, monkeypatch):
    ds._RATE_BUCKETS.clear()
    try:
        for _ in range(5):
            assert _request(f"{http_server}/store")[0] == 200  # off by default
        monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "60")
        monkeypatch.setenv("REUSE_RATE_LIMIT_BURST", "1")
        assert _request(f"{http_server}/store")[0] == 200
        code, body, headers = _request(f"{http_server}/store")
        assert code == 429 and json.loads(body)["detail"] == "rate limit exceeded"
        assert int(headers["Retry-After"]) >= 1
    finally:
        ds._RATE_BUCKETS.clear()


def test_cors_dev_server(http_server, monkeypatch):
    code, _, _ = _request(f"{http_server}/store", headers={"Origin": "https://evil.example"})
    assert code == 403
    code, _, _ = _request(f"{http_server}/store",
                          headers={"Origin": f"http://127.0.0.1:{http_server.rsplit(':', 1)[1]}"})
    assert code == 200
    monkeypatch.setenv("REUSE_CORS_ORIGINS", "https://app.example.com")
    code, _, headers = _request(f"{http_server}/store",
                                headers={"Origin": "https://app.example.com"})
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "https://app.example.com"
    code, _, headers = _request(f"{http_server}/store", "OPTIONS", None,
                                headers={"Origin": "https://app.example.com",
                                         "Access-Control-Request-Method": "GET"})
    assert code == 204 and "GET" in headers["Access-Control-Allow-Methods"]
    code, _, _ = _request(f"{http_server}/store", headers={"Origin": "https://other.example"})
    assert code == 403


# ---------------------------------------------------------------- callbacks
class _CallbackServer:
    def __init__(self, statuses=None):
        self.requests = []
        self.statuses = list(statuses or [200])
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n)
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": body})
                code = outer.statuses.pop(0) if len(outer.statuses) > 1 else outer.statuses[0]
                self.send_response(code)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.srv.server_address[1]}/hook"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def callback_server(monkeypatch):
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    srv = _CallbackServer()
    try:
        yield srv
    finally:
        srv.close()


def _wait_for(pred, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_callback_url_validation_dev_server(http_server, monkeypatch):
    import socket

    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if host in ("example.com", "public.example"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    for bad in ("ftp://example.com/hook", "javascript:alert(1)", "http://",
                "http://user:pass@example.com/hook", "https://example.com/a%20b",
                "http://127.0.0.1:1234/hook", "http://localhost:1234/hook",
                "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/hook",
                "http://[::1]:1234/hook", "http://[::ffff:127.0.0.1]:1234/hook",
                "http://192.168.1.5/hook", "http://0.0.0.0/hook",
                "http://224.0.0.1/hook", "http://100.64.0.1/hook",
                "http://[fc00::1]/hook", "http://[fe80::1]/hook"):
        code, body, _ = _request(f"{http_server}/enhance?filename=a.wav&callback_url={bad}",
                                 "POST", b"audio")
        assert code == 400, bad
        code, body, _ = _request(f"{http_server}/batch?filename=a.wav&callback_url={bad}",
                                 "POST", b"")
        assert code == 400, bad
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    assert ds._validate_callback_url("http://127.0.0.1:1234/hook") == "http://127.0.0.1:1234/hook"
    monkeypatch.delenv("REUSE_ALLOW_LOOPBACK_CALLBACKS")
    for bad in ("http://127.0.0.1:1234/hook", "http://localhost:1234/hook",
                "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/hook",
                "http://[::1]:1234/hook"):
        with pytest.raises(ValueError):
            ds._validate_callback_url(bad)


def test_single_job_callback_dev_server(http_server, callback_server):
    payload = _wav_bytes(0.1)
    code, body, _ = _request(
        f"{http_server}/enhance?filename=a.wav&callback_url={callback_server.url}",
        "POST", payload)
    assert code == 200
    job = json.loads(body)["job"]
    _wait_job(http_server, job)
    assert _wait_for(lambda: len(callback_server.requests) >= 1)
    body = json.loads(callback_server.requests[0]["body"])
    assert body["kind"] == "job" and body["id"] == job and body["status"] == "done"
    assert body["result_url"] == f"{http_server}/jobs/{job}/result"
    assert body["size"] == len(payload) and body["error"] == ""
    _request(f"{http_server}/jobs/{job}")
    assert len(callback_server.requests) == 1


def test_batch_callback_dev_server(http_server, callback_server, monkeypatch):
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    payload = _wav_bytes(0.1)
    batch = _batch(http_server, ["a.wav"], [payload], callback_url=callback_server.url)
    assert _request(f"{http_server}/batch/{batch}/start", "POST", b"")[0] == 200
    _wait_stage(http_server, batch)
    assert _wait_for(lambda: len(callback_server.requests) >= 1)
    body = json.loads(callback_server.requests[0]["body"])
    assert body["kind"] == "batch" and body["id"] == batch and body["status"] == "done"
    assert body["files"][0]["url"] == f"{http_server}/batch/{batch}/file/0/result"
    assert body["size"] == len(payload) and body["error"] == ""
    _request(f"{http_server}/batch/{batch}")
    assert len(callback_server.requests) == 1

    # failure callback with one retry
    retry_srv = _CallbackServer(statuses=[500, 200])
    try:
        batch2 = _batch(http_server, ["fail.wav"], [_wav_bytes(0.1)],
                        callback_url=retry_srv.url)
        assert _request(f"{http_server}/batch/{batch2}/start", "POST", b"")[0] == 200
        st = _wait_stage(http_server, batch2)
        assert st["stage"] == "error"
        assert _wait_for(lambda: len(retry_srv.requests) >= 2)
        body = json.loads(retry_srv.requests[-1]["body"])
        assert body["status"] == "error" and "simulated failure" in body["error"]
    finally:
        retry_srv.close()


# ---------------------------------------------------------------- console history drawer
_HISTORY_PRELUDE = r'''
const __log = { fetches: [], results: [], toasts: [], notices: [] };
const __els = new Map();
function __fakeEl() {
  return { hidden: false, textContent: '', innerHTML: '', value: '', disabled: false, dataset: {},
    classList: { add(){}, remove(){}, toggle(){}, contains(){ return false; } },
    setAttribute(){}, getAttribute(){ return null; }, removeAttribute(){},
    addEventListener(){}, querySelector(){ return __fakeEl(); }, querySelectorAll(){ return []; },
    appendChild(){}, focus(){}, click(){}, closest(){ return null; }, contains(){ return false; },
  };
}
function $(sel) { if (!__els.has(sel)) __els.set(sel, __fakeEl()); return __els.get(sel); }
const document = { title: '', activeElement: null, querySelector(){ return __fakeEl(); }, querySelectorAll(){ return []; }, createElement(){ return __fakeEl(); } };
const window = { addEventListener(){} };
const location = { search: '' };
const __store = new Map();
const lsGet = (k) => __store.has(k) ? __store.get(k) : null;
const lsSet = (k, v) => { __store.set(k, v); return true; };
const lsDel = (k) => { __store.delete(k); };
const idbGet = async (k) => null;
const idbPut = () => {};
const idbDel = async () => {};
const storageWarn = () => {};
const esc = (t) => String(t);
const fmtBytes = (n) => String(n) + ' B';
const fmtClock = (s) => String(s);
const stripMediaExt = (s) => String(s || '').replace(/\.(wav|wave|mp3|m4a|mp4|m4v|mov|flac|ogg|opus|webm|mkv|avi|mpe?g|aac|aiff?)$/i, '');
const stageEl = __fakeEl(), elapsedEl = __fakeEl(), telemetry = __fakeEl();
const receipt = __fakeEl(), copyReceipt = __fakeEl();
let receiptText = '';
const qName = (q) => (q.yt ? q.yt.title : (q.file ? q.file.name : (q.name || 'audio')));
const outfmtSel = { value: 'flac' };
const gpuSel = { value: 'L40S' };
const setJobProgress = () => {};
const logLine = () => {};
const toast = (m) => { __log.toasts.push(m); };
const notice = (m) => { __log.notices.push(m); };
const setText = (el, t) => { el.textContent = t; };
const costOf = (gpu, s) => (s / 3600) * 1.99;
const downloadAllBtn = __fakeEl();
const protectedRuns = new Set();
let busy = false, runGen = 0;
let runAbort = new AbortController();
let lastApiBase = '';
let file = null, inPeaks = null, inInfo = {};
const slot = { classList: { add() {}, remove() {} } };
const fname = { textContent: '', title: '' }, fspecs = { textContent: '' };
const syncWorkspaceUI = () => {};
const updateFileNav = () => {};
const hydrateBatchView = async () => {};
const releaseInURL = () => {};
const loadInputPreview = async () => true;
const detachFinishedQueue = () => true;
const cancelSelection = () => {};
const queueHasWork = () => false;
const busySeq = 0;
const endpointIn = { value: '' };
let pick = async (f) => { file = f; return true; };
let serverError = async (res) => 'HTTP ' + res.status;
let applyResult = async (job, state, blob, name) => { __log.results.push({ job, state, size: blob.size, name }); };
let trackJob = async (job, apiBase, gen) => ({ state: { stage: 'done', fmt: 'flac' }, blob: new Blob(['x']) });
let clearFile = () => { __log.cleared = (__log.cleared || 0) + 1; };
let closeDrawer = () => {};
let setBusy = (on) => { busy = on; };
let __fetchHandler = async (url, opts = {}) => ({ ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) });
let fetch = async (url, opts = {}) => {
  __log.fetches.push({ url: String(url), method: (opts.method || 'GET').toUpperCase() });
  return __fetchHandler(String(url), opts);
};
'''


def _run_history_console(driver):
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    start = src.index("  const HISTORY_KEY = 'reuseHistory', ACTIVE_KEY = 'reuseActive';")
    mid = src.index("  async function trackJob(job, apiBase, gen) {")
    start2 = src.index("  function saveRuns() {")
    end2 = src.index("  /* one-time migration from the single last-run storage */")
    script = _HISTORY_PRELUDE + "\n" + src[start:mid] + "\n" + src[start2:end2] + "\n" + driver
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "history.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    return json.loads(out.stdout)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_history_drawer_uses_server_history_when_deployed():
    out = _run_history_console(r'''
__fetchHandler = async (url, opts = {}) => {
  if (url === '/results') return { ok: true, status: 200, json: async () => ({
    jobs: [{ id: 'j1', kind: 'job', status: 'done', created: 1000, filename: 'a.wav', size: 10,
             files: [{ name: 'a.wav', size: 10, status: 'done', fmt: 'flac', url: '/jobs/j1/result' }],
             download_url: '/jobs/j1/result' }],
    batches: [{ id: 'b1', kind: 'batch', status: 'done', created: 2000, filename: 'batch b1', size: 20,
                files: [{ name: 'x.wav', size: 20, status: 'done', fmt: 'flac', url: '/batch/b1/file/0/result' }],
                download_url: '/batch/b1/file/0/result' }],
    ttl_hours: 12 }) };
  if (url === '/jobs/j1/result') return { ok: true, status: 200, blob: async () => new Blob(['abc']) };
  return { ok: true, status: 200, json: async () => ({}), blob: async () => new Blob(['x']) };
};
serverHistory = true;
await refreshServerRuns();
const afterRefresh = { ids: runs.map((r) => r.id), kinds: runs.map((r) => r.kind),
  foot: $('#drawerFoot').textContent, count: $('#runCount').textContent,
  html: $('#runList').innerHTML };
deleteRun('j1');
await new Promise((r) => globalThis.setTimeout(r, 10));
const deletes = __log.fetches.filter((f) => f.method === 'DELETE').map((f) => f.url);
await openRun(runs.find((r) => r.id === 'b1'));
process.stdout.write(JSON.stringify({ afterRefresh, deletes, opened: __log.results, busy }));
''')
    assert out["afterRefresh"]["ids"] == ["b1", "j1"]
    assert out["afterRefresh"]["kinds"] == ["batch", "job"]
    assert out["afterRefresh"]["foot"] == "stored on the server · expires after 12 h"
    assert out["afterRefresh"]["count"] == "2 runs"
    assert "batch b1" in out["afterRefresh"]["html"]
    assert out["deletes"] == ["/results/j1"]
    assert out["opened"][0]["job"] == "b1" and out["opened"][0]["size"] == 1
    assert out["busy"] is False


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_history_drawer_keeps_local_history_for_dev_server():
    out = _run_history_console(r'''
serverHistory = false;
runs = [{ id: 'l1', job: 'l1', apiBase: '', endpoint: '/enhance', filename: 'local.wav',
          savedAt: Date.now(), state: { stage: 'done', fmt: 'flac' } }];
saveRuns();
const storedBefore = JSON.parse(lsGet('reuseHistory') || '[]').map((x) => x.id);
deleteRun('l1');
const storedAfter = JSON.parse(lsGet('reuseHistory') || '[]').map((x) => x.id);
await refreshServerRuns();
process.stdout.write(JSON.stringify({
  storedBefore, storedAfter, foot: $('#drawerFoot').textContent,
  deletes: __log.fetches.filter((f) => f.method === 'DELETE'),
  resultsFetches: __log.fetches.filter((f) => f.url === '/results'),
}));
''')
    assert out["storedBefore"] == ["l1"]
    assert out["storedAfter"] == []
    assert out["foot"] == "stays in this browser · up to 8 runs"
    assert out["deletes"] == [] and out["resultsFetches"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_history_migrates_old_per_file_batch_rows_into_one():
    out = _run_history_console(r'''
const old = [
  { id: 'b1:0', batchId: 'b1', index: 0, filename: 'one.wav', savedAt: 1000,
    state: { stage: 'done', fmt: 'flac', size: 10, duration: 2, elapsed: 4, gpu: 'L40S' } },
  { id: 'b1:1', batchId: 'b1', index: 1, filename: 'two.wav', savedAt: 1001,
    state: { stage: 'done', fmt: 'flac', size: 20, duration: 3, elapsed: 4, gpu: 'L40S' } },
  { id: 's1', job: 's1', filename: 'single.wav', savedAt: 1500,
    state: { stage: 'done', fmt: 'flac' } },
];
const got = normalizeLocalRuns(old);
process.stdout.write(JSON.stringify(got));
''')
    assert len(out) == 2
    batch = [r for r in out if r.get("kind") == "batch"][0]
    assert batch["id"] == "b1" and batch["batchId"] == "b1"
    assert [f["name"] for f in batch["files"]] == ["one.wav", "two.wav"]
    assert [f["index"] for f in batch["files"]] == [0, 1]
    assert batch["state"]["size"] == 30 and batch["state"]["done"] == 2
    assert batch["filename"] == "2 files · one.wav"
    single = [r for r in out if r["id"] == "s1"][0]
    assert single["filename"] == "single.wav"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_history_hides_old_duplicate_cli_job_for_a_browser_batch():
    out = _run_history_console(r'''
serverHistory = false;
hasServerResults = true;
runs = [{
  id: 'b1', kind: 'batch', batchId: 'b1', filename: '3 files · one.wav',
  files: [{ index: 0, name: 'one.wav', status: 'done', fmt: 'mp4', size: 10, duration: 1, stored: true },
          { index: 1, name: 'two.wav', status: 'done', fmt: 'mp4', size: 20, duration: 1, stored: true },
          { index: 2, name: 'three.wav', status: 'done', fmt: 'mp4', size: 30, duration: 1, stored: true }],
  savedAt: 1330000, startedAt: 1000000,
  state: { stage: 'done', fmt: 'mp4', size: 60, duration: 3, elapsed: 330, gpu: 'L40S' },
}];
__fetchHandler = async (url) => {
  if (url === '/results') return { ok: true, status: 200, json: async () => ({
    jobs: [
      { id: 'dup', kind: 'job', status: 'done', source: 'cli', created: 1000, finished: 1330,
        filename: '0001.mp4 +2 more', fmt: 'mp4', size: 10, elapsed: 330, gpu: 'L40S', audio: 3,
        files: [{ name: '0001.mp4 +2 more', size: 10, status: 'done', fmt: 'mp4', url: '/jobs/dup/result' }] },
      { id: 'cli2', kind: 'job', status: 'done', source: 'cli', created: 5000, finished: 5001,
        filename: 'other.wav', fmt: 'flac', size: 5, elapsed: 1, gpu: 'L40S',
        files: [{ name: 'other.wav', size: 5, status: 'done', fmt: 'flac', url: '/jobs/cli2/result' }] },
    ],
    batches: [{ id: 'b1', kind: 'batch', status: 'done', created: 1000, finished: 1330,
                filename: 'batch b1', fmt: 'mp4', size: 60, files: [], elapsed: 330, gpu: 'L40S' }],
    ttl_hours: 24 }) };
  return { ok: true, status: 200, json: async () => ({}), blob: async () => new Blob(['x']) };
};
await refreshServerRuns();
process.stdout.write(JSON.stringify({ ids: runs.map((r) => r.id), kinds: runs.map((r) => r.kind) }));
''')
    assert out["ids"] == ["cli2", "b1"], out
    assert out["kinds"] == ["job", "batch"], out


def test_console_history_drawer_wiring_in_markup():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    assert "if (st.mode === 'deployed') { serverHistory = true; return; }" in html
    assert "await modalLinkStatus();" in html
    assert "await refreshServerRuns();" in html
    assert 'id="drawerFoot"' in html
    assert 'fetch(`/results/${encodeURIComponent(serverId)}`, { method: \'DELETE\' })' in html


# ---------------------------------------------------------------- audit regressions
class _RedirectServer:
    def __init__(self, location):
        self.location = location
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                self.rfile.read(n)
                outer.requests.append(self.path)
                self.send_response(302)
                self.send_header("Location", outer.location)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                outer.requests.append(self.path)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self.srv.server_address[1]}/hook"

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=5)


def test_callback_delivery_refuses_redirects_and_private_targets_dev_server(monkeypatch):
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    target = _CallbackServer()
    try:
        res = ds._deliver_callback(target.url, {"x": 1}, timeout=1.0, retries=0)
        assert res["ok"] is False and res["attempts"] == 0
        assert "public address" in res["error"] and target.requests == []
    finally:
        target.close()
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    target = _CallbackServer()
    redirect = _RedirectServer(target.url)
    try:
        res = ds._deliver_callback(redirect.url, {"x": 1}, timeout=2.0, retries=0)
        assert res["ok"] is False and res["status"] == 302
        assert target.requests == []
        assert redirect.requests == ["/hook"]
    finally:
        redirect.close()
        target.close()


def test_callback_failure_retries_on_terminal_get_dev_server(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    srv = _CallbackServer(statuses=[500, 500, 200])
    try:
        payload = _wav_bytes(0.1)
        code, body, _ = _request(
            f"{http_server}/enhance?filename=a.wav&callback_url={srv.url}", "POST", payload)
        assert code == 200
        job = json.loads(body)["job"]
        _wait_job(http_server, job)
        assert _wait_for(lambda: len(srv.requests) >= 2)
        assert _wait_for(lambda: ds.JOBS.get(job, {}).get("callback_ok") is not None)
        with ds.LOCK:
            assert ds.JOBS[job].get("callback_sent") is not True
            assert ds.JOBS[job].get("callback_ok") is False
            assert ds.JOBS[job].get("callback_attempts") == 2
        code, body, _ = _request(f"{http_server}/jobs/{job}")
        assert code == 200 and json.loads(body)["callback_sent"] is True
        assert len(srv.requests) == 3
    finally:
        srv.close()


def test_batch_ingest_enforces_caps_dev_server(http_server, tmp_path, monkeypatch):
    code, raw, _ = _request(f"{http_server}/batch?filename=clip.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    src = tmp_path / "clip.wav"
    src.write_bytes(b"x" * 10000)
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "clip", "duration": 1.0,
                            "size": 10000, "path": str(src), "error": "",
                            "created": time.time(), "finished": time.time(),
                            "dir": str(tmp_path / "i1")}
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")  # ~1 KB
    payload, code = ds._batch_ingest(batch, 0, "i1")
    assert code == 413 and "batch upload too large" in payload["detail"]
    assert "i1" in ds.INGESTS and src.exists()
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")
    payload, code = ds._batch_ingest(batch, 0, "i1")
    assert code == 507 and "storage is full" in payload["detail"]
    assert "i1" in ds.INGESTS and src.exists()


def test_youtube_download_reports_probed_channels_in_the_ingest_view(monkeypatch, tmp_path):
    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cookies_from_browser=None, cancelled=None):
        p = Path(dest) / "clip.m4a"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 100)
        return p

    monkeypatch.setattr(ds.yt, "download", fake_download)
    monkeypatch.setattr(ds, "_probe", lambda p: (12.5, 48000, 2))
    d = tmp_path / "i1"
    d.mkdir()
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(),
                            "finished": None, "dir": str(d)}
    ds._youtube_download("i1")
    rec = ds.INGESTS["i1"]
    assert rec["stage"] == "done" and rec["channels"] == 2
    view = ds._ingest_view(rec)
    assert view["channels"] == 2 and view["duration"] == pytest.approx(12.5)


def test_batch_ingest_carries_channels_into_the_batch_view(http_server, tmp_path):
    src = tmp_path / "yt.wav"
    src.write_bytes(b"RIFF")
    code, raw, _ = _request(f"{http_server}/batch?filename=yt.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "yt", "duration": 19.0, "channels": 2,
                            "size": 4, "path": str(src), "error": "", "created": time.time(),
                            "finished": time.time(), "dir": str(tmp_path / "i1")}
    payload, code = ds._batch_ingest(batch, 0, "i1")
    assert code == 200 and payload["channels"] == 2
    with ds.LOCK:
        view = ds._batch_view(ds.BATCHES[batch])
    assert view["files"][0]["channels"] == 2


def test_youtube_download_enforces_caps_dev_server(monkeypatch, tmp_path):
    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cookies_from_browser=None, cancelled=None):
        p = Path(dest) / "clip.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10000)
        return p

    monkeypatch.setattr(ds.yt, "download", fake_download)
    monkeypatch.setattr(ds, "_probe", lambda p: (1.0, 8000, 1))
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")
    d1 = tmp_path / "i1"
    d1.mkdir()
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(),
                            "finished": None, "dir": str(d1)}
    ds._youtube_download("i1")
    rec = ds.INGESTS["i1"]
    assert rec["stage"] == "error" and "download too large" in rec["error"]
    assert not d1.exists()

    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")
    d2 = tmp_path / "i2"
    d2.mkdir()
    with ds.LOCK:
        ds.INGESTS["i2"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(),
                            "finished": None, "dir": str(d2)}
    ds._youtube_download("i2")
    rec = ds.INGESTS["i2"]
    assert rec["stage"] == "error" and "storage is full" in rec["error"]
    assert not d2.exists()


def test_concurrent_batch_uploads_dev_server(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")  # ~20 KB
    code, raw, _ = _request(
        f"{http_server}/batch?filename=a.wav&filename=b.wav&filename=c.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    barrier = threading.Barrier(3)
    codes = {}

    def upload(i):
        barrier.wait(5)
        code, _, _ = _request(f"{http_server}/batch/{batch}/upload?index={i}",
                              "POST", b"x" * 15000)
        codes[i] = code

    threads = [threading.Thread(target=upload, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(codes.values()) == [200, 413, 413]
    with ds.LOCK:
        rec = ds.BATCHES[batch]
        assert sum(int(f.get("size") or 0) for f in rec["files"]) <= int(0.02 * 1048576)


def test_single_job_cancel_sets_cancelled_stage_dev_server(monkeypatch):
    class FakeProc:
        returncode = 1

        def __init__(self, cmd, **kw):
            self.stdout = io.StringIO("")

        def poll(self):
            return 1

        def wait(self):
            return 1

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    with ds.LOCK:
        ds.JOBS["jc"] = {"stage": "submitted", "created": time.time(),
                         "filename": "a.wav"}
        ds.CANCELED.add("jc")
    ds._run_modal_job("jc", b"audio", ".wav", {})
    assert ds.JOBS["jc"]["stage"] == "cancelled"
    assert ds.JOBS["jc"]["message"] == "cancelled"


def test_stub_job_cancel_sets_cancelled_stage_dev_server(monkeypatch):
    monkeypatch.setattr(ds, "STUB_TICK", 0.001)
    with ds.LOCK:
        ds.JOBS["js"] = {"stage": "submitted", "created": time.time(),
                         "filename": "a.wav"}
        ds.CANCELED.add("js")
    ds._walk_job("js", 1.0)
    assert ds.JOBS["js"]["stage"] == "cancelled"


def test_rate_limit_ignores_xff_dev_server(http_server, monkeypatch):
    ds._RATE_BUCKETS.clear()
    try:
        monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "60")
        monkeypatch.setenv("REUSE_RATE_LIMIT_BURST", "1")
        codes = []
        for i in range(3):
            code, _, _ = _request(f"{http_server}/store",
                                  headers={"X-Forwarded-For": f"10.0.0.{i}"})
            codes.append(code)
        assert codes == [200, 429, 429]
        # with trusted proxy hops configured, the rightmost hop is the key
        ds._RATE_BUCKETS.clear()
        monkeypatch.setenv("REUSE_TRUSTED_PROXY_HOPS", "1")
        codes = []
        for xff in ("10.0.0.1, 203.0.113.5", "10.0.0.2, 203.0.113.5",
                    "10.0.0.1, 203.0.113.6"):
            code, _, _ = _request(f"{http_server}/store", headers={"X-Forwarded-For": xff})
            codes.append(code)
        assert codes == [200, 429, 200]
    finally:
        ds._RATE_BUCKETS.clear()


def test_dev_server_timeout_env_vars(http_server, monkeypatch):
    import socket

    assert ds._upload_timeout_s() == 300.0
    assert ds._request_timeout_s() == 300.0
    monkeypatch.setenv("REUSE_UPLOAD_TIMEOUT_S", "0.05")
    monkeypatch.setenv("REUSE_REQUEST_TIMEOUT_S", "0")
    assert ds._upload_timeout_s() == 0.05
    assert ds._request_timeout_s() == 0.0
    port = int(http_server.rsplit(":", 1)[1])
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(b"POST /enhance HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  b"Content-Length: 10\r\n\r\nabc")
        s.settimeout(5)
        resp = b""
        while True:
            chunk = s.recv(4096)
            if not chunk:
                break
            resp += chunk
    assert b" 408 " in resp.split(b"\r\n")[0]
    assert b"upload timed out" in resp


# ---------------------------------------------------------------- re-audit regressions
def test_callback_delivery_refuses_dns_rebinding_to_loopback_dev_server(monkeypatch):
    import socket

    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    srv = _CallbackServer()
    real = socket.getaddrinfo
    calls = []

    def rebind(host, port, *args, **kwargs):
        if host == "rebind.example":
            calls.append((host, port))
            if len(calls) == 1:
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                         ("93.184.216.34", port or 80))]
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                     ("127.0.0.1", port or 80))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", rebind)
    try:
        port = srv.srv.server_address[1]
        res = ds._deliver_callback(f"http://rebind.example:{port}/hook", {"x": 1},
                                   timeout=0.5, retries=0)
        assert res["ok"] is False and res["attempts"] == 1
        assert srv.requests == []
        assert len(calls) == 1
    finally:
        srv.close()


def test_callback_delivery_pins_validated_ip_and_preserves_host_dev_server(monkeypatch):
    import socket

    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    srv = _CallbackServer()
    real = socket.getaddrinfo
    calls = []

    def fake(host, port, *args, **kwargs):
        if host == "public.example":
            calls.append((host, port))
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "",
                     ("127.0.0.1", port or 80))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    try:
        port = srv.srv.server_address[1]
        res = ds._deliver_callback(f"http://public.example:{port}/hook?x=1", {"x": 1},
                                   timeout=2.0, retries=0)
        assert res == {"ok": True, "status": 200, "attempts": 1, "error": ""}
        assert len(calls) == 1
        assert len(srv.requests) == 1
        assert srv.requests[0]["path"] == "/hook?x=1"
        assert srv.requests[0]["headers"]["Host"] == f"public.example:{port}"
    finally:
        srv.close()


def test_callback_delivery_supports_ipv6_loopback_dev_server(monkeypatch):
    import socket

    if not socket.has_ipv6:
        pytest.skip("IPv6 unavailable")
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")

    class V6Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6

    requests = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

    try:
        srv = V6Server(("::1", 0), H)
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        res = ds._deliver_callback(f"http://[::1]:{port}/hook", {"x": 1},
                                   timeout=2.0, retries=0)
        assert res["ok"] is True and res["status"] == 200
        assert requests == ["/hook"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def _ingest_fixture(tmp_path, name, size=15000):
    d = tmp_path / name
    d.mkdir()
    src = d / "clip.wav"
    src.write_bytes(b"x" * size)
    return {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
            "quality": "audio", "title": name, "duration": 1.0, "size": size,
            "path": str(src), "error": "", "created": time.time(),
            "finished": time.time(), "dir": str(d)}


def test_concurrent_batch_ingests_cannot_exceed_total_cap_dev_server(http_server, tmp_path,
                                                                     monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")  # ~20 KB
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "1024")
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["ing0"] = _ingest_fixture(tmp_path, "ing0")
        ds.INGESTS["ing1"] = _ingest_fixture(tmp_path, "ing1")
    entered = threading.Event()
    release = threading.Event()
    orig_move = ds.shutil.move

    def slow_move(src, dest):
        entered.set()
        assert release.wait(5)
        return orig_move(src, dest)

    monkeypatch.setattr(ds.shutil, "move", slow_move)
    out = {}
    first = threading.Thread(target=lambda: out.setdefault("first",
                                                           ds._batch_ingest(batch, 0, "ing0")))
    first.start()
    assert entered.wait(5)
    second = ds._batch_ingest(batch, 1, "ing1")
    assert second[1] == 413 and "batch upload too large" in second[0]["detail"]
    release.set()
    first.join(10)
    assert out["first"][1] == 200
    with ds.LOCK:
        rec = ds.BATCHES[batch]
        assert sum(int(f.get("size") or 0) for f in rec["files"]) <= int(0.02 * 1048576)
        assert sum(1 for f in rec["files"] if f.get("staged")) == 1
        assert "ing0" not in ds.INGESTS and "ing1" in ds.INGESTS


def test_concurrent_batch_ingests_cannot_exceed_store_cap_dev_server(http_server, tmp_path,
                                                                     monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.02")  # ~20 KB
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["ing0"] = _ingest_fixture(tmp_path, "ing0")
        ds.INGESTS["ing1"] = _ingest_fixture(tmp_path, "ing1")
    entered = threading.Event()
    release = threading.Event()
    orig_move = ds.shutil.move

    def slow_move(src, dest):
        entered.set()
        assert release.wait(5)
        return orig_move(src, dest)

    monkeypatch.setattr(ds.shutil, "move", slow_move)
    out = {}
    first = threading.Thread(target=lambda: out.setdefault("first",
                                                           ds._batch_ingest(batch, 0, "ing0")))
    first.start()
    assert entered.wait(5)
    second = ds._batch_ingest(batch, 1, "ing1")
    assert second[1] == 507 and "storage is full" in second[0]["detail"]
    release.set()
    first.join(10)
    assert out["first"][1] == 200
    with ds.LOCK:
        rec = ds.BATCHES[batch]
        assert sum(int(f.get("size") or 0) for f in rec["files"]) <= int(0.02 * 1048576)


def test_batch_ingest_failure_releases_reserved_bytes_dev_server(http_server, tmp_path,
                                                                 monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "1024")
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.INGESTS["ing0"] = _ingest_fixture(tmp_path, "ing0")
    orig_move = ds.shutil.move

    def boom(src, dest):
        raise OSError("disk full")

    monkeypatch.setattr(ds.shutil, "move", boom)
    payload, code = ds._batch_ingest(batch, 0, "ing0")
    assert code == 409 and "could not stage" in payload["detail"]
    with ds.LOCK:
        entry = ds.BATCHES[batch]["files"][0]
        assert "staging" not in entry and entry["size"] == 0
        assert ds._store_bytes() == 0
        assert "ing0" in ds.INGESTS
    monkeypatch.setattr(ds.shutil, "move", orig_move)
    payload, code = ds._batch_ingest(batch, 0, "ing0")
    assert code == 200 and payload["size"] == 15000


def test_mb_label_never_rounds_small_caps_to_zero_dev_server():
    assert ds._mb_label(1024) == "0.001"
    assert ds._mb_label(1048) == "0.001"
    assert ds._mb_label(10485) == "0.01"
    assert ds._mb_label(20971) == "0.02"
    assert ds._mb_label(1048576) == "1"
    assert ds._mb_label(1024 * 1048576) == "1024"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_batch_estimate_is_labelled_total():
    out = _run_console(r'''
queue = [
  { id: 'q1', file: { name: 'a.wav', size: 12000 }, status: 'queued', dur: 10 },
  { id: 'q2', file: { name: 'b.wav', size: 12000 }, status: 'queued', dur: 10 },
];
renderBatchEstimate();
process.stdout.write(JSON.stringify({ html: $('#estimate').innerHTML }));
''')
    assert "total" in out["html"]
    assert "2 files" in out["html"]
    assert "one container" in out["html"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_batch_estimate_prices_youtube_items_as_stereo():
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    consts = src[src.index("  const GPU_RTF ="):src.index("  const WAVE_IN =")]
    estfn = src[src.index("  function estimateFor("):src.index("  function updateEstimate() {")]
    batchfn = src[src.index("  let batchGroupBytes ="):src.index("  function batchEstimate(items) {")]
    prelude = """
const srSel = { value: '0' };
const chanSel = { value: 'stereo' };
const ampSel = { value: 'bf16' };
const winIn = { value: '' }, hopIn = { value: '' };
const outfmtSel = { value: 'flac' };
const gpuSel = { value: 'L40S' };
let inInfo = {};
"""
    driver = """
const items = Array.from({ length: 13 }, (_, i) => ({
  id: 'q' + i, status: 'queued', dur: 60 * (i + 1), yt: { quality: 'audio' } }));
const unknown = batchEstimatePlan(items);
items.forEach((q) => { q.yt.ch = 2; });
const stereo = batchEstimatePlan(items);
items.forEach((q) => { q.yt.ch = 1; });
const mono = batchEstimatePlan(items);
const uploaded = [
  { id: 'u1', file: { name: 'a.wav', size: 10 }, dur: 10 },
  { id: 'u2', file: { name: 'b.wav', size: 10 }, dur: 10 }];
inInfo = { ch: 1 };
const uploadMono = batchEstimatePlan(uploaded);
process.stdout.write(JSON.stringify({ unknown, stereo, mono, uploadMono }));
"""
    script = prelude + consts + "\n" + estfn + "\n" + batchfn + "\n" + driver
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "batch-estimate.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    data = json.loads(out.stdout)
    durs = [60 * i for i in range(1, 14)]
    stereo_expected = max(16 + 1.2, sum(16 + 1.2 + d * 0.033 * 2 for d in durs) - 12 * 16)
    mono_expected = max(16 + 1.2, sum(16 + 1.2 + d * 0.033 * 1 for d in durs) - 12 * 16)
    assert data["stereo"]["seconds"] == pytest.approx(stereo_expected, rel=1e-9)
    assert data["unknown"]["seconds"] == pytest.approx(stereo_expected, rel=1e-9)
    assert data["mono"]["seconds"] == pytest.approx(mono_expected, rel=1e-9)
    assert data["stereo"]["seconds"] > 1.5 * data["mono"]["seconds"]
    for label in ("stereo", "unknown", "mono"):
        assert data[label]["containers"] == 1
    assert data["uploadMono"]["seconds"] == pytest.approx(
        max(16 + 1.2, sum(16 + 1.2 + d * 0.033 * 1 for d in (10, 10)) - 16), rel=1e-9)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_estimate_constants_match_the_measured_production_numbers():
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    c0 = src.index("  const GPU_RTF =")
    c1 = src.index("  const WAVE_IN =")
    f0 = src.index("  function estimateFor(gpu, secs, channels) {")
    f1 = src.index("  function updateEstimate() {")
    prelude = """
const srSel = { value: '48000' };
const chanSel = { value: 'stereo' };
const ampSel = { value: 'bf16' };
const winIn = { value: '' }, hopIn = { value: '' };
const outfmtSel = { value: 'flac' };
let inInfo = { ch: 1 };
"""
    driver = """
function est(gpu, secs, opts) {
  srSel.value = opts.sr || '48000';
  chanSel.value = opts.chan || 'stereo';
  ampSel.value = opts.amp || 'bf16';
  winIn.value = opts.win || ''; hopIn.value = opts.hop || '';
  inInfo = { ch: opts.inCh || opts.ch || 1 };
  const seconds = estimateFor(gpu, secs, opts.argCh);
  return { seconds, cost: costOf(gpu, seconds) };
}
process.stdout.write(JSON.stringify({
  mono: est('L40S', 600, { ch: 1 }),
  stereo: est('L40S', 600, { ch: 2 }),
  override: est('L40S', 600, { inCh: 1, argCh: 2 }),
  short: est('L40S', 20, { ch: 1 }),
  hop: est('L40S', 600, { ch: 1, win: '30', hop: '15' }),
  auto: est('L40S', 600, { ch: 1, sr: '0' }),
  h100: est('H100', 600, { ch: 2 }),
}));
"""
    script = prelude + src[c0:c1] + "\n" + src[f0:f1] + "\n" + driver
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "estimate.js"
        path.write_text(script, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    data = json.loads(out.stdout)
    assert data["mono"]["seconds"] == pytest.approx(37.6, rel=0.05)
    assert data["mono"]["cost"] == pytest.approx(0.02045, rel=0.05)
    assert data["stereo"]["seconds"] == pytest.approx(56.8, rel=0.10)
    assert data["stereo"]["cost"] == pytest.approx(0.0315, rel=0.15)
    assert data["override"]["seconds"] == pytest.approx(data["stereo"]["seconds"], rel=1e-9)
    assert data["short"]["seconds"] == pytest.approx(17.86, rel=0.05)
    assert data["short"]["cost"] == pytest.approx(0.0099, rel=0.05)
    assert data["hop"]["seconds"] == pytest.approx(46.2, rel=0.05)
    assert data["auto"]["seconds"] == pytest.approx(data["mono"]["seconds"], rel=1e-9)
    assert data["h100"]["seconds"] > data["stereo"]["seconds"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_preview_rate_for_large_compressed_files():
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    start = src.index("  const DECODE_CAP = 96 * 1048576;")
    end = src.index("  function parseWavHeader(buf) {")
    driver = """
process.stdout.write(JSON.stringify({
  short: previewRateFor(60, 2),
  long: previewRateFor(847.5, 2),
  mono: previewRateFor(847.5, 1),
  huge: previewRateFor(7200, 2),
  multich: previewRateFor(600, 6),
}));
"""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "preview.js"
        path.write_text(src[start:end] + "\n" + driver, encoding="utf-8")
        out = subprocess.run(["node", str(path)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30)
    assert out.returncode == 0, f"node failed: {out.stderr}\n{out.stdout}"
    data = json.loads(out.stdout)
    assert data["short"] == 48000
    assert data["long"] == 12000
    assert data["mono"] == 24000
    assert data["huge"] == 0
    assert data["multich"] == 0


def test_history_toggle_uses_hamburger_icon():
    html = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    assert 'class="brand-mark" id="historyToggle"' in html
    assert 'aria-label="Runs and results"' in html
    assert 'aria-expanded="false"' in html
    assert 'aria-controls="drawerHistory"' in html
    assert 'title="Runs and results"' in html
    assert '<path d="M4 7h16M4 12h16M4 17h16"/>' in html
    assert 'M4 12a8 8 0 0 1 13.7-5.6L20 8.7' not in html


# ---------------------------------------------------------------- big playlists / bounded downloads
def test_server_backlog_and_thread_flags():
    srv = ds._Server(("127.0.0.1", 0), ds.Handler)
    try:
        assert srv.request_queue_size >= 128
        assert srv.daemon_threads is True
        assert srv.allow_reuse_address is True
    finally:
        srv.server_close()


def test_server_accepts_a_burst_of_120_connections(http_server):
    def one(_):
        code, _, _ = _request(f"{http_server}/store")
        return code

    with concurrent.futures.ThreadPoolExecutor(max_workers=120) as pool:
        codes = list(pool.map(one, range(120)))
    assert codes == [200] * 120


def test_ingest_item_cap_defaults_cover_a_full_playlist(monkeypatch):
    monkeypatch.delenv("REUSE_MAX_INGEST_ITEMS", raising=False)
    assert ds.MAX_INGEST_ITEMS >= 120
    assert ds._max_ingest_items() == ds.MAX_INGEST_ITEMS
    monkeypatch.setenv("REUSE_MAX_INGEST_ITEMS", "7")
    assert ds._max_ingest_items() == 7
    monkeypatch.setenv("REUSE_MAX_INGEST_ITEMS", "0")
    assert ds._max_ingest_items() == ds.MAX_INGEST_ITEMS


def test_youtube_download_burst_of_120_is_accepted_and_bounded(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    monkeypatch.setattr(ds, "time", time)  # real sleeps so overlap is observable
    monkeypatch.setattr(ds, "STUB_TICK", 0.01)
    real_stub = ds._stub_youtube_download
    lock = threading.Lock()
    active = peak = 0

    def tracked(ingest_id):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            real_stub(ingest_id)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ds, "_stub_youtube_download", tracked)

    def post(i):
        body = json.dumps({"url": f"https://youtu.be/bulk{i}", "quality": "audio"}).encode()
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                                headers={"Content-Type": "application/json"})
        return code, json.loads(raw).get("ingest")

    with concurrent.futures.ThreadPoolExecutor(max_workers=120) as pool:
        results = list(pool.map(post, range(120)))
    assert all(code == 200 for code, _ in results), results
    ids = [ingest for _, ingest in results]
    assert len(set(ids)) == 120
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with ds.LOCK:
            stages = [ds.INGESTS.get(i, {}).get("stage") for i in ids]
        if all(s == "done" for s in stages):
            break
        time.sleep(0.02)
    else:
        raise AssertionError(f"downloads did not finish: {stages[:10]}")
    assert peak <= ds.YT_DOWNLOAD_CONCURRENCY == 3
    assert peak >= 1
    with ds.LOCK:
        assert all(ds.INGESTS[i]["stage"] == "done" for i in ids)
        assert all(ds.INGESTS[i]["size"] > 0 for i in ids)


def test_youtube_download_cap_returns_429(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    monkeypatch.setattr(ds, "_stub_youtube_download", lambda ingest_id: None)
    monkeypatch.setenv("REUSE_MAX_INGEST_ITEMS", "1")
    body = json.dumps({"url": "https://youtu.be/one"}).encode()
    headers = {"Content-Type": "application/json"}
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body, headers=headers)
    assert code == 200, raw
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body, headers=headers)
    assert code == 429 and "too many downloads" in json.loads(raw)["detail"]


def test_cancelled_queued_download_never_starts(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    called = []
    monkeypatch.setattr(ds, "_stub_youtube_download", lambda ingest_id: called.append(ingest_id))
    for _ in range(ds.YT_DOWNLOAD_CONCURRENCY):
        assert ds.YT_DL_SEM.acquire(timeout=1)
    try:
        body = json.dumps({"url": "https://youtu.be/cancelme"}).encode()
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                                headers={"Content-Type": "application/json"})
        assert code == 200, raw
        ingest = json.loads(raw)["ingest"]
        code, raw, _ = _request(f"{http_server}/youtube/download/{ingest}", "DELETE")
        assert code == 200 and json.loads(raw)["cancelled"] is True
    finally:
        for _ in range(ds.YT_DOWNLOAD_CONCURRENCY):
            ds.YT_DL_SEM.release()
    time.sleep(0.1)
    assert called == []


def test_stub_youtube_download_fails_and_flaky_recovers(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)

    def post(url):
        body = json.dumps({"url": url, "quality": "audio"}).encode()
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                                headers={"Content-Type": "application/json"})
        assert code == 200, raw
        return json.loads(raw)["ingest"]

    fail = post("https://youtu.be/fail-one")
    st = _ingest_done(http_server, fail)
    assert st["stage"] == "error" and "simulated download failure" in st["error"]
    flaky = post("https://youtu.be/flaky-one")
    st = _ingest_done(http_server, flaky)
    assert st["stage"] == "error" and "transient" in st["error"]
    again = post("https://youtu.be/flaky-one")
    st = _ingest_done(http_server, again)
    assert st["stage"] == "done" and st["size"] > 0 and st["channels"] == 1


def test_playlist_of_120_downloads_ingests_and_batches(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    monkeypatch.setattr(ds, "_probe_duration", lambda payload: 0.2)

    def post(i):
        body = json.dumps({"url": f"https://youtu.be/sermon{i}", "quality": "audio"}).encode()
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                                headers={"Content-Type": "application/json"})
        assert code == 200, raw
        return json.loads(raw)["ingest"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=120) as pool:
        ids = list(pool.map(post, range(120)))
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        with ds.LOCK:
            stages = [ds.INGESTS.get(i, {}).get("stage") for i in ids]
        if all(s == "done" for s in stages):
            break
        time.sleep(0.02)
    else:
        raise AssertionError(f"downloads did not finish: {stages[:10]}")
    names = "&".join(f"filename=sermon{i}.wav" for i in range(120))
    code, raw, _ = _request(f"{http_server}/batch?{names}", "POST", b"")
    assert code == 200, raw
    batch = json.loads(raw)["batch"]
    for i, ingest in enumerate(ids):
        body = json.dumps({"ingest": ingest}).encode()
        code, raw, _ = _request(f"{http_server}/batch/{batch}/ingest?index={i}", "POST", body,
                                headers={"Content-Type": "application/json"})
        assert code == 200, (i, raw)
    code, raw, _ = _request(f"{http_server}/batch/{batch}/start", "POST", b"")
    assert code == 200, raw
    st = _wait_stage(http_server, batch, timeout=20)
    assert st["stage"] == "done" and st["total"] == 120 and st["done"] == 120 and st["failed"] == 0
    assert len(st["files"]) == 120 and all(f["status"] == "done" for f in st["files"])
    status, data, _ = _request(f"{http_server}/batch/{batch}/file/119/result")
    assert status == 200 and data.startswith(b"RIFF")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_youtube_bot_check_offers_native_setup_and_builds_it():
    out = _run_youtube_console(r"""
let setupDone = false;
const status = () => setupDone
  ? { available: true, ready: true, mp4: true, blood_available: true, setup_available: true,
      setup_stage: 'done', setup_error: '', hint: '', setup_command: 'reuse youtube-setup' }
  : { available: true, ready: true, mp4: true, blood_available: false, setup_available: true,
      setup_stage: 'idle', setup_error: '', hint: '', setup_command: 'reuse youtube-setup' };
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/status') {
    return { ok: true, status: 200, json: async () => status(), text: async () => '' };
  }
  if (url === '/youtube/resolve') {
    return { ok: false, status: 400, json: async () => ({
      detail: 'YouTube asked this machine to prove it is human - run `reuse youtube-setup`',
      kind: 'error', needs_setup: true, setup_available: true,
      setup_command: 'reuse youtube-setup' }), text: async () => '' };
  }
  if (url === '/youtube/setup') {
    setupDone = true;
    return { ok: true, status: 200, json: async () => ({ stage: 'done', error: '', path: '/tmp/blood-yt' }),
             text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '', blob: async () => new Blob(['x']) };
};
const out = {};
ytOpen(true);
await new Promise((r) => globalThis.setTimeout(r, 10));
out.before = { setupHidden: $('#ytSetup').hidden };
$('#ytUrl').value = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ';
ytSubmit();
ytChoose('audio');
await new Promise((r) => globalThis.setTimeout(r, 20));
out.afterError = { setupHidden: $('#ytSetup').hidden, note: $('#ytSetupNote').textContent,
  status: $('#ytStatus').innerHTML, err: $('#ytStatus').classList.contains('err') };
$('#ytSetupBtn').click();
await new Promise((r) => globalThis.setTimeout(r, 20));
out.afterSetup = { setupHidden: $('#ytSetup').hidden, status: $('#ytStatus').innerHTML,
  setupPosts: __log.fetches.filter((f) => f.url === '/youtube/setup').length };
process.stdout.write(JSON.stringify(out));
""")
    assert out["before"]["setupHidden"] is True
    assert out["afterError"]["setupHidden"] is False
    assert "one click" in out["afterError"]["note"]
    assert "prove it is human" in out["afterError"]["status"]
    assert out["afterError"]["err"] is True
    assert out["afterSetup"]["setupHidden"] is True
    assert out["afterSetup"]["setupPosts"] == 1
    assert "native YouTube downloader ready" in out["afterSetup"]["status"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_console_youtube_missing_backend_offers_native_setup():
    out = _run_youtube_console(r"""
__fetchHandler = async (url, opts = {}) => {
  if (url === '/youtube/status') {
    return { ok: true, status: 200, json: async () => ({
      available: false, ready: false, mp4: true, blood_available: false, setup_available: true,
      setup_stage: 'idle', setup_error: '', hint: 'pip install yt-dlp',
      setup_command: 'reuse youtube-setup' }), text: async () => '' };
  }
  return { ok: true, status: 200, json: async () => ({}), text: async () => '' };
};
await checkYouTube();
process.stdout.write(JSON.stringify({
  setupHidden: $('#ytSetup').hidden, note: $('#ytSetupNote').textContent,
  urlDisabled: $('#ytUrl').disabled, status: $('#ytStatus').innerHTML,
}));
""")
    assert out["setupHidden"] is False
    assert "one click" in out["note"]
    assert out["urlDisabled"] is True
    assert "native downloader" in out["status"]


# ---------------------------------------------------------------- bug sweep regressions
class _WinProc:
    """A Popen stand-in that behaves like Windows: SIGINT is unsupported."""

    def __init__(self):
        self.terminated = False
        self.killed = False
        self.signals = []

    def poll(self):
        return None

    def send_signal(self, sig):
        raise ValueError(f"Unsupported signal: {sig}")

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


def test_cancel_and_delete_stop_a_windows_like_process(http_server):
    proc = _WinProc()
    with ds.LOCK:
        ds.JOBS["wj"] = {"stage": "running"}
        ds.PROCS["wj"] = proc
    code, body, _ = _request(f"{http_server}/jobs/wj/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    assert proc.terminated is True

    proc = _WinProc()
    with ds.LOCK:
        ds.BATCHES["wb"] = {"stage": "running", "files": [], "dir": "", "params": {},
                            "fmt": "flac", "gpu": "L40S"}
        ds.PROCS["wb"] = proc
    code, body, _ = _request(f"{http_server}/batch/wb/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    assert proc.terminated is True

    proc = _WinProc()
    with ds.LOCK:
        ds.JOBS["wj2"] = {"stage": "running"}
        ds.PROCS["wj2"] = proc
    code, body, _ = _request(f"{http_server}/jobs/wj2", "DELETE")
    assert code == 200 and json.loads(body)["deleted"] is True
    assert proc.terminated is True

    proc = _WinProc()
    with ds.LOCK:
        ds.BATCHES["wb2"] = {"stage": "running", "files": [], "dir": "", "params": {},
                             "fmt": "flac", "gpu": "L40S"}
        ds.PROCS["wb2"] = proc
    code, body, _ = _request(f"{http_server}/batch/wb2", "DELETE")
    assert code == 200 and json.loads(body)["deleted"] is True
    assert proc.terminated is True


def test_early_cancel_stops_a_windows_like_process(monkeypatch):
    procs = []

    class WinProc:
        returncode = 1

        def __init__(self, cmd, **kw):
            self.terminated = False
            self.stdout = io.StringIO("")
            procs.append(self)

        def poll(self):
            return None

        def wait(self):
            return 1

        def send_signal(self, sig):
            raise ValueError(f"Unsupported signal: {sig}")

        def terminate(self):
            self.terminated = True

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", WinProc)
    with ds.LOCK:
        ds.JOBS["jc"] = {"stage": "submitted", "created": time.time(), "filename": "a.wav"}
        ds.CANCELED.add("jc")
    ds._run_modal_job("jc", b"audio", ".wav", {})
    assert ds.JOBS["jc"]["stage"] == "cancelled"
    assert procs and procs[0].terminated is True


def test_early_cancel_batch_stops_a_windows_like_process(monkeypatch):
    procs = []

    class WinProc:
        returncode = 1

        def __init__(self, cmd, **kw):
            self.terminated = False
            self.stdout = io.StringIO("")
            procs.append(self)
            with ds.LOCK:
                ds.CANCELED.add("b1")  # the cancel endpoint ran while Popen was starting

        def poll(self):
            return None

        def wait(self):
            return 1

        def send_signal(self, sig):
            raise ValueError(f"Unsupported signal: {sig}")

        def terminate(self):
            self.terminated = True

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", WinProc)
    b = _make_batch(["a.wav"], [b"A"])
    ds._run_modal_batch("b1")
    assert b["stage"] == "cancelled"
    assert procs and procs[0].terminated is True


def test_stop_proc_arms_a_kill_backstop(monkeypatch):
    class FakeProc:
        def __init__(self):
            self.signals = []
            self.killed = False

        def poll(self):
            return None

        def send_signal(self, sig):
            self.signals.append(sig)

        def kill(self):
            self.killed = True

    timers = []

    class FakeTimer:
        def __init__(self, delay, fn):
            self.delay = delay
            self.fn = fn
            self.daemon = False
            self.started = False
            timers.append(self)

        def start(self):
            self.started = True

        def cancel(self):
            pass

    monkeypatch.setattr(ds.threading, "Timer", FakeTimer)
    proc = FakeProc()
    ds._stop_proc(proc)
    assert proc.signals == [signal.SIGINT]
    assert len(timers) == 1 and timers[0].delay == 10.0 and timers[0].daemon is True
    timers[0].fn()
    assert proc.killed is True


def test_failed_downloads_do_not_block_new_ones(http_server, monkeypatch):
    monkeypatch.setattr(ds, "STUB_YOUTUBE", True)
    monkeypatch.setenv("REUSE_MAX_INGEST_ITEMS", "2")

    def post(url):
        body = json.dumps({"url": url}).encode()
        code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                                headers={"Content-Type": "application/json"})
        return code, json.loads(raw)

    for i in range(2):
        code, data = post(f"https://youtu.be/fail-{i}")
        assert code == 200, data
        st = _ingest_done(http_server, data["ingest"])
        assert st["stage"] == "error"
    code, data = post("https://youtu.be/ok")
    assert code == 200, data
    st = _ingest_done(http_server, data["ingest"])
    assert st["stage"] == "done"


def test_ingest_eviction_prefers_failed_downloads_over_finished_ones(monkeypatch, tmp_path):
    monkeypatch.setattr(ds, "MAX_INGEST_ITEMS", 2)
    now = time.time()
    with ds.LOCK:
        ds.INGESTS["done"] = {"stage": "done", "path": str(tmp_path / "done.wav"), "size": 10,
                              "created": now - 100, "finished": now - 100,
                              "dir": str(tmp_path / "d")}
        ds.INGESTS["err"] = {"stage": "error", "path": "", "size": 0,
                             "created": now - 50, "finished": now - 50, "dir": ""}
        ds._ingest_evict_locked()
    assert "err" not in ds.INGESTS and "done" in ds.INGESTS


def test_rejected_enhance_does_not_evict_finished_results(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")
    with ds.LOCK:
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 2000
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"x" * 5000)
    assert code == 413
    assert "old" in ds.JOBS and "old" in ds.FILES


def test_store_full_enhance_does_not_evict_finished_results(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    with ds.LOCK:
        ds.JOBS["live"] = {"stage": "enhancing", "created": time.time()}
        ds.FILES["live"] = b"L" * 1500
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 1000
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"y" * 1000)
    assert code == 507
    assert "old" in ds.JOBS and "old" in ds.FILES


def test_rejected_batch_upload_does_not_evict_finished_results(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 2000
    code, raw, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"y" * 5000)
    assert code == 413
    assert "old" in ds.JOBS and "old" in ds.FILES


def test_store_full_batch_upload_does_not_evict_finished_results(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.JOBS["live"] = {"stage": "enhancing", "created": time.time()}
        ds.FILES["live"] = b"L" * 1500
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 1000
    code, raw, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", b"y" * 1000)
    assert code == 507
    assert "old" in ds.JOBS and "old" in ds.FILES


def test_batch_upload_evicts_finished_jobs_to_make_room(http_server, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav&filename=b.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 600
        ds.BATCHES[batch]["files"][0].update(data=b"A" * 300, size=300)
    code, raw, _ = _request(f"{http_server}/batch/{batch}/upload?index=1", "POST", b"y" * 500)
    assert code == 200, raw
    assert "old" not in ds.JOBS and "old" not in ds.FILES
    assert ds.BATCHES[batch]["files"][1]["size"] == 500


def test_batch_ingest_evicts_finished_jobs_to_make_room(http_server, tmp_path, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")  # ~1048 bytes
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    with ds.LOCK:
        ds.JOBS["old"] = {"stage": "done", "finished": time.time() - 3600,
                          "created": time.time() - 3600}
        ds.FILES["old"] = b"x" * 900
        ds.INGESTS["i1"] = _ingest_fixture(tmp_path, "i1", size=500)
    payload, code = ds._batch_ingest(batch, 0, "i1")
    assert code == 200, payload
    assert "old" not in ds.JOBS and "old" not in ds.FILES


def test_evict_keeps_finished_batches_when_live_bytes_are_over_budget(monkeypatch):
    monkeypatch.setattr(ds, "MAX_STORE", 1048)
    d = tempfile.mkdtemp(prefix="reuse_test_fin_")
    try:
        with ds.LOCK:
            ds.BATCHES["fin"] = {"stage": "done", "dir": d, "files": [],
                                 "finished": time.time() - 3600}
            ds.JOBS["live"] = {"stage": "enhancing", "created": time.time()}
            ds.FILES["live"] = b"L" * 600
            ds.BATCHES["liveb"] = {"stage": "collecting", "dir": "", "files": [
                {"name": "b.wav", "size": 600, "data": b"B" * 600, "status": "pending"}]}
        ds._evict_locked()
        assert "fin" in ds.BATCHES
    finally:
        with ds.LOCK:
            ds.BATCHES.clear()
        shutil.rmtree(d, ignore_errors=True)


def test_enhance_keeps_the_job_count_bounded(http_server):
    with ds.LOCK:
        for i in range(ds.MAX_JOBS):
            ds.JOBS[f"j{i:03d}"] = {"stage": "done", "finished": time.time() - 3600,
                                    "created": time.time() - 3600}
            ds.FILES[f"j{i:03d}"] = b"x" * 10
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav", "POST", b"y" * 10)
    assert code == 200
    assert len(ds.JOBS) == ds.MAX_JOBS
    assert "j000" not in ds.JOBS


def test_upload_to_a_deleted_batch_is_404(http_server):
    import socket

    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    host, port = http_server.removeprefix("http://").split(":")
    body = b"x" * 1000
    s = socket.create_connection((host, int(port)), timeout=10)
    try:
        s.sendall(f"POST /batch/{batch}/upload?index=0 HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                  f"Content-Length: {len(body)}\r\n\r\n".encode() + body[:10])
        time.sleep(0.1)
        code, raw, _ = _request(f"{http_server}/batch/{batch}", "DELETE")
        assert code == 200
        s.sendall(body[10:])
        resp = b""
        s.settimeout(5)
        while True:
            try:
                chunk = s.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            resp += chunk
    finally:
        s.close()
    assert b" 404 " in resp.split(b"\r\n")[0]


def test_batch_ingest_racing_delete_leaves_no_orphan_dir(http_server, tmp_path, monkeypatch):
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    batch_dir = Path(ds.BATCHES[batch]["dir"])
    with ds.LOCK:
        ds.INGESTS["i1"] = _ingest_fixture(tmp_path, "i1")
    orig_mkdir = Path.mkdir

    def mkdir_then_delete(self, *a, **k):
        if self.name == "src" and self.parent == batch_dir:
            ds.Handler._delete_batch(None, batch)
        return orig_mkdir(self, *a, **k)

    monkeypatch.setattr(Path, "mkdir", mkdir_then_delete)
    payload, code = ds._batch_ingest(batch, 0, "i1")
    assert code == 404
    assert not batch_dir.exists()
    assert (tmp_path / "i1" / "clip.wav").exists()


def test_youtube_download_kills_the_process_when_the_record_is_gone(monkeypatch, tmp_path):
    class FakeProc:
        def __init__(self):
            self.killed = False

        def kill(self):
            self.killed = True

        def poll(self):
            return None

    proc = FakeProc()

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cookies_from_browser=None, cancelled=None):
        with ds.LOCK:
            ds.INGESTS.pop("i1", None)
        register(proc)
        p = Path(dest) / "clip.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * 10)
        return p

    monkeypatch.setattr(ds.yt, "download", fake_download)
    monkeypatch.setattr(ds, "_probe", lambda p: (1.0, 8000, 1))
    d = tmp_path / "i1"
    d.mkdir()
    with ds.LOCK:
        ds.INGESTS["i1"] = {"stage": "queued", "progress": 0.0, "url": "https://youtu.be/x",
                            "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                            "path": "", "error": "", "created": time.time(), "finished": None,
                            "dir": str(d)}
    ds._youtube_download("i1")
    assert proc.killed is True
    assert "i1" not in ds.INGESTS


def test_stub_batch_reports_the_stub_gpu(http_server):
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    code, raw, _ = _request(f"{http_server}/batch/{batch}/upload?index=0", "POST", _wav_bytes(0.1))
    assert code == 200
    code, raw, _ = _request(f"{http_server}/batch/{batch}/start", "POST", b"")
    assert code == 200
    st = _wait_stage(http_server, batch)
    assert st["gpu"] == "stub"


@pytest.mark.parametrize("query", [
    "sr=abc", "sr=-1", "sr=48000.0", "window=abc", "window=-1", "window=nan",
    "window=inf", "hop=-0.5", "start=abc", "end=inf", "amp=fp16",
])
def test_invalid_enhance_params_are_400(http_server, query):
    code, body, _ = _request(f"{http_server}/batch?filename=a.wav&{query}", "POST", b"")
    assert code == 400, (query, body)
    assert "detail" in json.loads(body)
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav&{query}", "POST", b"x" * 10)
    assert code == 400, (query, body)
    assert "detail" in json.loads(body)


def test_valid_enhance_params_are_accepted(http_server):
    code, body, _ = _request(
        f"{http_server}/batch?filename=a.wav&sr=0&window=30&hop=15&amp=none&mono=true"
        f"&start=0&end=10&gpu=H100&fmt=flac", "POST", b"")
    assert code == 200, body


def test_enhance_reports_the_gpu_it_will_use(http_server, monkeypatch):
    monkeypatch.setattr(ds, "MODAL_MODE", True)
    monkeypatch.setattr(ds, "_run_modal_job", lambda *a, **k: None)
    code, body, _ = _request(f"{http_server}/enhance?filename=a.wav&gpu=A100", "POST", b"x" * 10)
    assert code == 200 and json.loads(body)["gpu"] == "L40S"


def test_stub_job_keeps_its_metadata_while_running(monkeypatch):
    monkeypatch.setattr(ds, "STUB_TICK", 0.02)
    with ds.LOCK:
        ds.JOBS["j1"] = {"stage": "submitted", "elapsed": 0.0, "created": 123.0,
                         "filename": "clip.wav", "callback_url": "https://example.com/hook",
                         "base_url": "http://127.0.0.1:8765"}
        ds.FILES["j1"] = b"x" * 100
    th = threading.Thread(target=ds._walk_job, args=("j1", 1.0, "wav"), daemon=True)
    th.start()
    try:
        deadline = time.monotonic() + 5
        st = {}
        while time.monotonic() < deadline:
            with ds.LOCK:
                st = dict(ds.JOBS.get("j1") or {})
            if st.get("stage") in ("decoding", "enhancing", "encoding"):
                break
            time.sleep(0.01)
        assert st.get("stage") in ("decoding", "enhancing", "encoding"), st
        assert st.get("filename") == "clip.wav"
        assert st.get("created") == 123.0
        assert st.get("callback_url") == "https://example.com/hook"
        assert st.get("base_url") == "http://127.0.0.1:8765"
    finally:
        th.join(5)


def test_modal_job_keeps_its_log_when_done(monkeypatch):
    class FakeProc:
        returncode = 0

        def __init__(self, cmd, **kw):
            i = cmd.index("enhance")
            Path(cmd[i + 2]).write_bytes(b"FLACDATA")
            self.stdout = io.StringIO("decoding audio\n[1/1] ████ 100.0%\n")

        def poll(self):
            return 0

        def wait(self):
            return 0

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(ds.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(ds, "_probe", lambda p: (1.0, 48000, 2))
    with ds.LOCK:
        ds.JOBS["j1"] = {"stage": "submitted", "created": time.time(), "filename": "a.wav"}
    ds._run_modal_job("j1", b"audio", ".wav", {})
    st = ds.JOBS["j1"]
    assert st["stage"] == "done"
    assert any("decoding audio" in line for line in st.get("log", []))


def test_result_ttl_cleanup_removes_expired_downloads(http_server, tmp_path):
    old = time.time() - 7 * 3600
    d = tmp_path / "old_ingest"
    d.mkdir()
    (d / "clip.wav").write_bytes(b"x")
    with ds.LOCK:
        ds.INGESTS["old"] = {"stage": "done", "progress": 1.0, "url": "https://youtu.be/x",
                             "quality": "audio", "title": "", "duration": 1.0, "size": 1,
                             "path": str(d / "clip.wav"), "error": "", "created": old,
                             "finished": old, "dir": str(d)}
        ds.INGESTS["live"] = {"stage": "downloading", "progress": 0.5, "url": "https://youtu.be/y",
                              "quality": "audio", "title": "", "duration": 0.0, "size": 0,
                              "path": "", "error": "", "created": old, "finished": None,
                              "dir": str(tmp_path / "live")}
    code, body, _ = _request(f"{http_server}/results")
    assert code == 200
    with ds.LOCK:
        assert "old" not in ds.INGESTS and "live" in ds.INGESTS
    assert not d.exists()


def test_cancelled_collecting_batch_leaves_no_cancel_marker(http_server):
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    code, body, _ = _request(f"{http_server}/batch/{batch}/cancel", "POST", b"")
    assert code == 200 and json.loads(body)["cancelled"] is True
    assert batch not in ds.CANCELED
    assert ds.BATCHES[batch]["stage"] == "cancelled"


def test_cancelled_batch_reports_cancelled_message(http_server):
    code, raw, _ = _request(f"{http_server}/batch?filename=a.wav", "POST", b"")
    batch = json.loads(raw)["batch"]
    _request(f"{http_server}/batch/{batch}/cancel", "POST", b"")
    st = json.loads(_request(f"{http_server}/batch/{batch}")[1])
    assert st["stage"] == "cancelled" and st["message"] == "cancelled"
    results = json.loads(_request(f"{http_server}/results")[1])
    entry = next(b for b in results["batches"] if b["id"] == batch)
    assert entry["error"] == "cancelled"


def test_cli_sync_copies_result_and_never_deletes_the_users_file(http_server, tmp_path):
    folder = tmp_path / "Desktop"
    folder.mkdir()
    src = folder / "out.flac"
    src.write_bytes(b"USER OUTPUT" * 100)
    body = json.dumps({"job": "clijob1", "stage": "done", "filename": "a.wav",
                       "result_path": str(src), "size": src.stat().st_size}).encode()
    code, raw, _ = _request(f"{http_server}/cli/sync", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200, raw
    with ds.LOCK:
        assert "clijob1" in ds.JOB_FILES
        copy = ds.JOB_FILES["clijob1"]
        assert copy != src and copy.read_bytes() == src.read_bytes()
    # fetching the result from the console works
    code, data, _ = _request(f"{http_server}/jobs/clijob1/result")
    assert code == 200 and data == src.read_bytes()
    # clearing/deleting the job must not touch the user's original folder or file
    code, raw, _ = _request(f"{http_server}/results/clijob1", "DELETE")
    assert code == 200, raw
    assert src.is_file() and src.read_bytes() == b"USER OUTPUT" * 100
    assert folder.is_dir()


def test_cli_sync_marks_source_and_can_be_merged_into_history(http_server):
    body = json.dumps({"job": "clijob2", "stage": "done", "filename": "batch.wav",
                       "size": 1234}).encode()
    code, raw, _ = _request(f"{http_server}/cli/sync", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200, raw
    code, raw, _ = _request(f"{http_server}/results")
    assert code == 200
    jobs = json.loads(raw)["jobs"]
    hit = next(j for j in jobs if j["id"] == "clijob2")
    assert hit["source"] == "cli" and hit["status"] == "done"


def test_origin_same_host_different_port_is_refused(http_server):
    port = http_server.rsplit(":", 1)[1]
    assert _request(http_server + "/store", headers={
        "Origin": f"http://127.0.0.1:{int(port) + 1}"})[0] == 403
    assert _request(http_server + "/store", headers={
        "Origin": f"http://127.0.0.1:{port}"})[0] == 200


def test_cli_sync_ignores_bad_field_types(http_server):
    body = json.dumps({"job": "badsync", "stage": "done", "size": "not-a-number",
                       "created": "yesterday", "progress": "nope"}).encode()
    code, raw, _ = _request(f"{http_server}/cli/sync", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200, raw
    with ds.LOCK:
        st = ds.JOBS["badsync"]
    assert st["source"] == "cli" and "size" not in st and "progress" not in st
    assert isinstance(st["created"], (int, float))


def test_youtube_cookie_upload_validates_and_can_be_cleared(http_server, tmp_path, monkeypatch):
    monkeypatch.setattr(ds.yt, "COOKIES_CACHE", tmp_path / "cookies.txt")
    bad = b"not\ta\tcookie\tfile\n"
    code, raw, _ = _request(f"{http_server}/youtube/cookies", "POST", b"hello world",
                            headers={"Content-Type": "text/plain"})
    text = raw.decode() if isinstance(raw, bytes) else raw
    assert code == 400 and "cookies.txt" in text
    good = (b"# Netscape HTTP Cookie File\n.google.com\tTRUE\t/\tTRUE\t0\tSID\tabc\n"
            b".youtube.com\tTRUE\t/\tTRUE\t0\tSAPISID\tdef\n")
    code, raw, _ = _request(f"{http_server}/youtube/cookies", "POST", good,
                            headers={"Content-Type": "text/plain"})
    assert code == 200, raw
    assert (tmp_path / "cookies.txt").read_text() == good.decode()
    code, raw, _ = _request(f"{http_server}/youtube/cookies", "DELETE")
    assert code == 200 and not (tmp_path / "cookies.txt").exists()


def test_youtube_unsafe_cookie_browser_is_rejected(http_server, monkeypatch):
    seen = {}

    def fake_resolve(url, timeout=120, cookies_from_browser=None):
        seen["browser"] = cookies_from_browser
        return {"kind": "video", "id": "x", "url": url, "title": "t", "duration": 1.0,
                "channel": "", "thumbnail": "", "entries": [], "count": 1, "truncated": False}

    monkeypatch.setattr(ds.yt, "resolve", fake_resolve)
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ",
                       "cookies_from_browser": "chrome; rm -rf /"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200 and seen["browser"] is None
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ",
                       "cookies_from_browser": "chrome"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 200 and seen["browser"] == "chrome"


def test_body_rejects_oversized_control_requests(http_server):
    big = b"x" * (5 * 1048576)
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST", big,
                            headers={"Content-Type": "application/json"})
    assert code == 413


def test_sigterm_shuts_down_without_orphans():
    import signal as _signal
    import socket as _socket

    with _socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(ds.ROOT / "dev_server.py"), "--port", str(port)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 10
        while time.time() < deadline and p.poll() is None:
            try:
                with _socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    break
            except OSError:
                time.sleep(0.05)
        p.send_signal(_signal.SIGTERM)
        out, err = p.communicate(timeout=15)
    finally:
        if p.poll() is None:
            p.kill()
            p.communicate()
    assert p.returncode == 0, (p.returncode, out, err)
    assert "stopped" in out and "Traceback" not in err
