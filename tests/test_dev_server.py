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
        ingests = dict(ds.INGESTS)
        canceled, procs, link = set(ds.CANCELED), dict(ds.PROCS), dict(ds.LINK)
        ds.JOBS.clear()
        ds.FILES.clear()
        ds.BATCHES.clear()
        ds.INGESTS.clear()
        ds.CANCELED.clear()
        ds.PROCS.clear()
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
    ext = "mp4" if "--merge-output-format" in args else "wav"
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
    assert audio.suffix == ".wav" and audio.read_bytes()           # decoded for a lossless hand-off
    a_args = fake_ytdlp.calls()[-1]
    assert "-x" in a_args and a_args[a_args.index("--audio-format") + 1] == "wav"
    assert "-f" in a_args and "bestaudio" in a_args[a_args.index("-f") + 1]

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
    body = json.dumps({"url": "https://youtu.be/dQw4w9WgXcQ"}).encode()
    code, raw, _ = _request(f"{http_server}/youtube/download", "POST", body,
                            headers={"Content-Type": "application/json"})
    assert code == 503 and "pip install" in json.loads(raw)["hint"]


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
    assert st["size"] > 0 and st["progress"] == 1.0
    assert st["duration"] == pytest.approx(0.4, abs=0.05)   # ffprobe of the downloaded wav
    code, src, headers = _request(f"{http_server}/youtube/download/{ingest}/source")
    assert code == 200 and src[:4] == b"RIFF" and headers["Content-Type"] == "audio/wav"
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
out = Path(args[args.index("--out") + 1])
mode = args[args.index("--mode") + 1]
cfg = json.loads(Path(os.environ["FAKE_BLOOD_CFG"]).read_text())
with open(os.environ["FAKE_BLOOD_LOG"], "a") as fh:
    fh.write(json.dumps(args) + "\n")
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
    monkeypatch.setenv("REUSE_BLOOD_YT", str(exe))
    assert yt.blood_command() == [str(exe)]
    monkeypatch.delenv("REUSE_BLOOD_YT")
    monkeypatch.setattr(yt.shutil, "which", lambda name: "/opt/bin/blood-yt" if name == "blood-yt" else None)
    assert yt.blood_command() == ["/opt/bin/blood-yt"]
    monkeypatch.setattr(yt.shutil, "which", lambda name: None)
    assert yt.blood_command() is None
    monkeypatch.setenv("REUSE_YT_BACKEND", "blood")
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
    assert path.suffix == ".wav" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_on_a_nonzero_exit(fake_blood, fake_ytdlp, tmp_path):
    fake_blood.configure(exit=1)
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".wav" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_when_a_row_failed(fake_blood, fake_ytdlp, tmp_path):
    fake_blood.configure(summary={"ok": False, "mode": "audio", "out_dir": str(tmp_path),
                                  "downloaded": [], "failed": [{"id": "x", "error": "UNPLAYABLE"}]})
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".wav" and info == {"backend": "yt-dlp"}


def test_youtube_blood_falls_back_when_the_path_escapes_the_output_folder(fake_blood, fake_ytdlp,
                                                                        tmp_path):
    outside = tmp_path / "outside.m4a"
    outside.write_bytes(b"nope")
    fake_blood.configure(summary={"ok": True, "mode": "audio", "out_dir": str(tmp_path / "d"),
                                  "downloaded": [{"id": "x", "title": "x", "path": str(outside)}],
                                  "failed": []})
    info = {}
    path = yt.download("https://youtu.be/dQw4w9WgXcQ", tmp_path / "d", "audio", info=info)
    assert path.suffix == ".wav" and info == {"backend": "yt-dlp"}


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


def test_youtube_resolve_needs_ytdlp_even_with_blood(http_server, fake_blood, monkeypatch):
    monkeypatch.setattr(yt, "available", lambda: False)
    code, raw, _ = _request(f"{http_server}/youtube/resolve", "POST",
                            json.dumps({"url": "https://www.youtube.com/playlist?list=PL1"}).encode(),
                            headers={"Content-Type": "application/json"})
    body = json.loads(raw)
    assert code == 503 and "list playlists and channels" in body["detail"]
    assert "pip install" in body["hint"]
