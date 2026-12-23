"""web/dev_server.py as a library: probe fallback, bounded job store, HTTP API.

The stub backend is the module default (only main() sets MODAL_MODE from
--stub/--modal), so the server is instantiated directly in a thread and the
fake walker is made instant by replacing dev_server's time reference.
"""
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
        batches = dict(ds.BATCHES)
        canceled, procs, link = set(ds.CANCELED), dict(ds.PROCS), dict(ds.LINK)
        ds.JOBS.clear()
        ds.FILES.clear()
        ds.BATCHES.clear()
        ds.CANCELED.clear()
        ds.PROCS.clear()
    yield
    with ds.LOCK:
        for b in ds.BATCHES.values():  # no temp dir left behind by a test batch
            if b.get("dir"):
                shutil.rmtree(b["dir"], ignore_errors=True)
        ds.BATCHES.clear()
        ds.BATCHES.update(batches)
    with ds.LOCK:
        ds.JOBS.clear()
        ds.JOBS.update(jobs)
        ds.FILES.clear()
        ds.FILES.update(files)
        ds.CANCELED.clear()
        ds.CANCELED.update(canceled)
        ds.PROCS.clear()
        ds.PROCS.update(procs)
        ds.LINK.clear()
        ds.LINK.update(link)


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


def test_store_view_reports_the_budget(monkeypatch, http_server):
    monkeypatch.setattr(ds, "MAX_STORE", 1234)
    with ds.LOCK:
        ds.FILES["j"] = b"x" * 10

    st = json.loads(_request(f"{http_server}/store")[1])

    assert st == {"bytes": 10, "max": 1234, "jobs": 0, "batches": 0}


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
    st = ds._batch_view(ds.BATCHES["b1"])
    assert st["stage"] == "done" and st["done"] == 3 and st["failed"] == 0
    assert b["files"][1]["out_path"].endswith("0002.enhanced.flac")
    assert b["files"][0]["data"] is None      # staged to disk, not held twice
    assert Path(b["files"][0]["out_path"]).read_bytes() == b"FLAC\x01"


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


def _trailing_failures(cases):
    """Run the console's own trailingFailures() from web/index.html under node."""
    src = (ds.ROOT / "index.html").read_text(encoding="utf-8")
    m = re.search(r"function trailingFailures\(files\) \{.*?\n  \}", src, re.S)
    assert m, "trailingFailures() not found in web/index.html"
    script = (m.group(0) + "\nconst cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              "process.stdout.write(JSON.stringify(cases.map(trailingFailures)));\n")
    out = subprocess.run(["node", "-e", script], input=json.dumps(cases),
                         capture_output=True, text=True, check=True)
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
