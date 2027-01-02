"""Deployed web console (modal_app.py::_web_api): auth, persistence, batch, YouTube.

Everything runs against plain dicts and a temp directory standing in for the
Modal Dicts and the /results volume, so no request reaches Modal or a GPU.
"""
import importlib
import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

pytest.importorskip("modal")
pytest.importorskip("reuse_core")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AUTH = {"X-Reuse-Token": "test-token"}


class FakeVolume:
    def __init__(self, root: Path):
        self.root = root
        self.commits = 0
        self.reloads = 0

    def reload(self):
        self.reloads += 1

    def commit(self):
        self.commits += 1


class StubProcess:
    """Stand-in for process_audio: writes payload to out_path, reports progress."""

    def __init__(self, payload=b"OUT", fail_if=None):
        self.payload = payload
        self.fail_if = fail_if
        self.calls = []

    def __call__(self, enh, audio, suffix, sr, window, hop, silence_skip, report=None,
                 out_fmt="flac", mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
        self.calls.append({"audio": audio, "suffix": suffix, "out_path": out_path,
                           "out_fmt": out_fmt, "enh": enh, "mono": mono, "sr": sr})
        if report:
            report("enhancing", progress=0.5, duration=1.5, channels=1)
        if self.fail_if and self.fail_if(audio):
            raise ValueError("boom")
        Path(out_path).write_bytes(self.payload)
        return out_path


def _fake_enhance(monkeypatch, ma):
    calls = {"run": [], "batch": []}

    class Pool:
        def __init__(self, opts):
            self.opts = opts

        def __call__(self):
            return self

        @property
        def run(self):
            opts = self.opts

            class R:
                def spawn(self, **kw):
                    calls["run"].append((opts, kw))
            return R()

        @property
        def run_web_batch(self):
            opts = self.opts

            class B:
                def spawn(self, **kw):
                    calls["batch"].append((opts, kw))
            return B()

    class Enhance:
        @classmethod
        def with_options(cls, **opts):
            return Pool(opts)

    monkeypatch.setattr(ma, "Enhance", Enhance)
    return calls


def _fake_yt(monkeypatch, ma, *, available=True, resolve_result=None, download=None):
    class FakeYouTubeError(RuntimeError):
        def __init__(self, message, kind="error"):
            super().__init__(message)
            self.kind = kind

    resolves = []

    def _resolve(link):
        resolves.append(link)
        if isinstance(resolve_result, Exception):
            raise resolve_result
        return resolve_result or {"kind": "video", "id": "abc", "url": link,
                                  "title": "A video", "duration": 12.0, "count": 1,
                                  "entries": []}

    def _normalize(url):
        url = (url or "").strip()
        if not url.startswith("http"):
            raise FakeYouTubeError("that is not a link", "invalid")
        return url

    yt = types.SimpleNamespace(
        INSTALL_HINT="pip install yt-dlp",
        YouTubeError=FakeYouTubeError,
        available=lambda: available,
        effective_backend=lambda: "yt-dlp",
        version=lambda: "2026.01.01",
        normalize=_normalize,
        resolve=_resolve,
        download=download,
    )
    monkeypatch.setattr(ma, "_youtube_adapter", lambda: yt)
    monkeypatch.setattr(ma, "_fake_yt", yt, raising=False)
    yt.resolves = resolves
    return yt


@pytest.fixture
def ma(tmp_path, monkeypatch):
    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "model.safetensors").write_bytes(b"")
    (wd / "config.json").write_text("{}")
    monkeypatch.setenv("REUSE_CACHE", str(tmp_path))
    monkeypatch.delenv("REUSE_WEB_TOKEN", raising=False)
    sys.modules.pop("modal_app", None)
    mod = importlib.import_module("modal_app")
    root = tmp_path / "results"
    root.mkdir()
    mod.jobs = {}
    mod.batches = {}
    mod.ingests = {}
    mod.results = FakeVolume(root)
    mod.RESULTS_ROOT = str(root)
    mod._test_root = root
    mod._test_index = tmp_path / "index.html"
    mod._test_index.write_text("<!doctype html><title>RE-USE</title>")
    yield mod
    sys.modules.pop("modal_app", None)


def _client(ma, token="test-token", **kw):
    from fastapi.testclient import TestClient

    return TestClient(ma._web_api(token=token, index_path=str(ma._test_index), **kw))


# ---------------------------------------------------------------- auth
def test_server_refuses_to_serve_without_a_token(ma):
    client = _client(ma, token="")
    for resp in (client.get("/health"), client.get("/"), client.post("/enhance", content=b"x")):
        assert resp.status_code == 503
        assert "REUSE_WEB_TOKEN" in resp.json()["detail"]


def test_auth_rejects_missing_and_wrong_tokens(ma):
    client = _client(ma)
    assert client.get("/health").status_code == 200  # public health only
    assert client.get("/").status_code == 401
    assert client.get("/jobs/x").status_code == 401
    assert client.post("/batch?filename=a.wav").status_code == 401
    assert client.get("/jobs/x", headers={"X-Reuse-Token": "wrong"}).status_code == 401
    assert client.get("/jobs/x", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/jobs/x?token=wrong").status_code == 401
    bad_cookie = _client(ma)
    bad_cookie.cookies.set("reuse_token", "wrong")
    assert bad_cookie.get("/jobs/x").status_code == 401
    r = client.get("/")
    assert r.status_code == 401
    assert "Bearer" in r.headers.get("www-authenticate", "")


def test_auth_accepts_header_query_and_cookie(ma):
    client = _client(ma)
    assert client.get("/", headers={"X-Reuse-Token": "test-token"}).status_code == 200
    assert client.get("/jobs/x", headers={"Authorization": "Bearer test-token"}).json() == {
        "stage": "unknown"}
    assert client.get("/jobs/x?token=test-token").json() == {"stage": "unknown"}
    cookie_client = _client(ma)
    cookie_client.cookies.set("reuse_token", "test-token")
    assert cookie_client.get("/").status_code == 200
    # the page itself accepts ?token= once, sets a cookie and drops the token from the URL
    r = client.get("/?token=test-token", follow_redirects=False)
    assert r.status_code == 303
    assert r.headers["location"] == "/"
    assert "reuse_token=test-token" in r.headers.get("set-cookie", "")
    r = client.get("/?token=test-token")  # follows the redirect with the cookie jar
    assert r.status_code == 200
    assert "RE-USE" in r.text
    # an API call with ?token= also plants the cookie for later browser requests
    r = client.get("/modal/status?token=test-token")
    assert r.status_code == 200
    assert "reuse_token=test-token" in r.headers.get("set-cookie", "")


def test_token_defaults_to_environment_and_secrets_only_when_set(ma, monkeypatch):
    assert ma._web_secrets() == []
    client = _client(ma, token=None)  # no env token -> disabled
    assert client.get("/health").status_code == 503
    monkeypatch.setenv("REUSE_WEB_TOKEN", "env-token")
    secrets = ma._web_secrets()
    assert len(secrets) == 1
    client = _client(ma, token=None)
    assert client.get("/health").status_code == 200
    assert client.get("/jobs/x", headers={"X-Reuse-Token": "env-token"}).status_code == 200


def test_health_and_modal_status(ma):
    client = _client(ma)
    assert client.get("/health").json() == {"ok": True, "service": "reuse-web",
                                            "auth_required": True}
    st = client.get("/modal/status", headers=AUTH).json()
    assert st["mode"] == "deployed" and st["connected"] is True


# ---------------------------------------------------------------- single jobs
def test_single_job_result_persists_on_volume_across_restarts(ma, monkeypatch):
    calls = _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    r = client.post("/enhance?filename=a.wav&fmt=flac&gpu=L40S&amp=bf16",
                    content=b"audio bytes", headers=AUTH)
    assert r.status_code == 200
    job_id = r.json()["job"]
    opts, kw = calls["run"][0]
    assert opts == {"gpu": "L40S"}
    assert kw["audio"] == b"audio bytes" and kw["suffix"] == ".wav"
    assert kw["out_fmt"] == "flac" and kw["job_id"] == job_id

    # what the GPU container's run() does: write /results/{job}.{ext}, report done
    out = ma._test_root / f"{job_id}.flac"
    out.write_bytes(b"enhanced-result")
    ma.jobs[job_id] = {"stage": "done", "fmt": "flac", "size": 15, "updated_at": time.time()}

    r = client.get(f"/jobs/{job_id}/result", headers=AUTH)
    assert r.status_code == 200
    assert r.content == b"enhanced-result"
    assert r.headers["content-type"].startswith("audio/flac")
    assert ma.results.reloads >= 1

    # a fresh web container (same Dict + volume) still serves the result
    restarted = _client(ma)
    r = restarted.get(f"/jobs/{job_id}/result", headers=AUTH)
    assert r.status_code == 200 and r.content == b"enhanced-result"

    out.unlink()
    assert restarted.get(f"/jobs/{job_id}/result", headers=AUTH).status_code == 404

    assert restarted.delete(f"/jobs/{job_id}", headers=AUTH).json() == {"deleted": True}
    assert restarted.get(f"/jobs/{job_id}", headers=AUTH).json() == {"stage": "unknown"}


def test_delete_job_unknown_and_traversal_are_safe(ma):
    root = ma._test_root
    (root / "keep.flac").write_bytes(b"keep")
    (root / "keep.txt").write_bytes(b"keep")
    client = _client(ma)
    for path in ("/jobs/%2E%2E", "/jobs/%2E", "/jobs/..%2Fkeep", "/jobs/%2E%2E%2Fkeep",
                 "/jobs/%2E%2E%2F..%2Fkeep", "/jobs/not-a-job-id"):
        r = client.delete(path, headers=AUTH)
        assert r.status_code in (200, 404)
        if r.status_code == 200:
            assert r.json() == {"deleted": False}
    assert (root / "keep.flac").read_bytes() == b"keep"
    assert (root / "keep.txt").read_bytes() == b"keep"
    # an empty record returns early without touching the volume
    ma.jobs["deadbeefdeadbeef"] = {}
    assert client.delete("/jobs/deadbeefdeadbeef", headers=AUTH).json() == {"deleted": False}
    # an injected unsafe key is dropped without unlinking anything
    ma.jobs[".."] = {"stage": "done", "fmt": "flac"}
    assert client.delete("/jobs/%2E%2E", headers=AUTH).json() == {"deleted": True}
    assert ".." not in ma.jobs
    assert (root / "keep.flac").read_bytes() == b"keep"


# ---------------------------------------------------------------- batch
def test_batch_upload_start_run_and_result_persist(ma, monkeypatch):
    calls = _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    r = client.post("/batch?filename=a.wav&filename=b.wav&fmt=flac&gpu=L40S&sr=48000"
                    "&amp=bf16&mono=false", headers=AUTH)
    assert r.status_code == 200
    batch_id = r.json()["batch"]
    assert r.json()["total"] == 2 and r.json()["gpu"] == "L40S"

    r = client.post(f"/batch/{batch_id}/upload?index=0", content=b"first", headers=AUTH)
    assert r.status_code == 200 and r.json()["received"] == 5
    r = client.post(f"/batch/{batch_id}/upload?index=1", content=b"second", headers=AUTH)
    assert r.status_code == 200 and r.json()["received"] == 6
    assert (ma._test_root / "batches" / batch_id / "in" / "0001.wav").read_bytes() == b"first"
    assert (ma._test_root / "batches" / batch_id / "in" / "0002.wav").read_bytes() == b"second"
    assert ma.results.commits >= 2

    r = client.post(f"/batch/{batch_id}/upload?index=0", content=b"again", headers=AUTH)
    assert r.status_code == 409

    r = client.post(f"/batch/{batch_id}/start", headers=AUTH)
    assert r.status_code == 200 and r.json()["stage"] == "queued"
    assert calls["batch"][0] == ({"gpu": "L40S"}, {"batch_id": batch_id})

    view = client.get(f"/batch/{batch_id}", headers=AUTH).json()
    assert view["stage"] == "queued" and view["total"] == 2
    assert [f["status"] for f in view["files"]] == ["pending", "pending"]

    # the GPU container executes the batch against the same /results tree
    stub = StubProcess(payload=b"FLACDATA")
    ma._run_web_batch(lambda amp: ("enh", amp), batch_id, process=stub,
                      root=str(ma._test_root))
    assert [c["audio"] for c in stub.calls] == [b"first", b"second"]
    assert Path(stub.calls[0]["out_path"]).parts[-4:] == ("batches", batch_id, "out", "0001.flac")
    assert (ma._test_root / "batches" / batch_id / "out" / "0002.flac").read_bytes() == b"FLACDATA"

    view = client.get(f"/batch/{batch_id}", headers=AUTH).json()
    assert view["stage"] == "done" and view["done"] == 2 and view["failed"] == 0
    assert all(f["status"] == "done" and f["progress"] == 1.0 for f in view["files"])
    assert all(f["out_size"] == 8 and f["duration"] == 1.5 for f in view["files"])

    r = client.get(f"/batch/{batch_id}/file/0/result", headers=AUTH)
    assert r.status_code == 200 and r.content == b"FLACDATA"
    assert r.headers["content-type"].startswith("audio/flac")
    r = client.get(f"/batch/{batch_id}/file/1/source", headers=AUTH)
    assert r.status_code == 200 and r.content == b"second"

    # a fresh web container still sees the batch record and the volume results
    restarted = _client(ma)
    view = restarted.get(f"/batch/{batch_id}", headers=AUTH).json()
    assert view["stage"] == "done" and view["done"] == 2
    assert restarted.get(f"/batch/{batch_id}/file/0/result", headers=AUTH).content == b"FLACDATA"

    assert restarted.delete(f"/batch/{batch_id}", headers=AUTH).json() == {"deleted": True}
    assert not (ma._test_root / "batches" / batch_id).exists()
    assert restarted.get(f"/batch/{batch_id}", headers=AUTH).status_code == 404


def test_batch_validation_errors(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    assert client.post("/batch", headers=AUTH).status_code == 400
    assert client.post("/batch?filename=a.wav", headers=AUTH).json()["total"] == 1
    batch_id = client.post("/batch?filename=a.wav&filename=b.wav", headers=AUTH).json()["batch"]
    assert client.post(f"/batch/nope/upload?index=0", content=b"x", headers=AUTH).status_code == 404
    assert client.post(f"/batch/{batch_id}/upload?index=5", content=b"x", headers=AUTH).status_code == 400
    assert client.post(f"/batch/{batch_id}/start", headers=AUTH).status_code == 409  # missing uploads
    assert client.post("/batch/nope/start", headers=AUTH).status_code == 404
    assert client.post("/batch/nope/cancel", headers=AUTH).status_code == 404
    assert client.get("/batch/nope", headers=AUTH).status_code == 404
    client.post(f"/batch/{batch_id}/upload?index=0", content=b"x", headers=AUTH)
    client.post(f"/batch/{batch_id}/upload?index=1", content=b"y", headers=AUTH)
    client.post(f"/batch/{batch_id}/start", headers=AUTH)
    assert client.post(f"/batch/{batch_id}/start", headers=AUTH).status_code == 409
    assert client.post(f"/batch/{batch_id}/upload?index=0", content=b"z", headers=AUTH).status_code == 409


def test_batch_cancel_collecting_and_running(ma, monkeypatch):
    calls = _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    # collecting: settled immediately
    b1 = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    assert client.post(f"/batch/{b1}/cancel", headers=AUTH).json() == {"cancelled": True}
    assert client.get(f"/batch/{b1}", headers=AUTH).json()["stage"] == "cancelled"
    assert client.post(f"/batch/{b1}/cancel", headers=AUTH).json() == {"cancelled": False}

    # queued: cancel flag set and files settle as cancelled
    b2 = client.post("/batch?filename=b.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b2}/upload?index=0", content=b"audio", headers=AUTH)
    client.post(f"/batch/{b2}/start", headers=AUTH)
    assert client.post(f"/batch/{b2}/cancel", headers=AUTH).json() == {"cancelled": True}
    view = client.get(f"/batch/{b2}", headers=AUTH).json()
    assert view["stage"] == "cancelled" and view["files"][0]["status"] == "cancelled"
    assert calls["batch"][-1][1] == {"batch_id": b2}

    # a cancelled batch never runs its files
    stub = StubProcess()
    ma._run_web_batch(lambda amp: amp, b2, process=stub, root=str(ma._test_root))
    assert stub.calls == []


def test_batch_cancel_during_run_stops_and_marks_cancelled(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=a.wav&filename=b.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"a", headers=AUTH)
    client.post(f"/batch/{b}/upload?index=1", content=b"b", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)
    calls = []

    def process(enh, audio, suffix, sr, window, hop, silence_skip, report=None, out_fmt="flac",
                mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
        calls.append(audio)
        ma.batches["cancel:" + b] = {"updated_at": time.time()}
        report("enhancing", progress=0.2)  # sees the cancel flag and raises

    ma._run_web_batch(lambda amp: amp, b, process=process, root=str(ma._test_root))
    assert calls == [b"a"]
    view = client.get(f"/batch/{b}", headers=AUTH).json()
    assert view["stage"] == "cancelled"
    assert [f["status"] for f in view["files"]] == ["cancelled", "cancelled"]


def test_batch_error_isolation_keeps_other_files(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=bad.wav&filename=good.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"bad", headers=AUTH)
    client.post(f"/batch/{b}/upload?index=1", content=b"good", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)
    stub = StubProcess(payload=b"OK", fail_if=lambda audio: audio == b"bad")
    ma._run_web_batch(lambda amp: amp, b, process=stub, root=str(ma._test_root))
    view = client.get(f"/batch/{b}", headers=AUTH).json()
    assert view["stage"] == "done" and view["done"] == 1 and view["failed"] == 1
    assert view["files"][0]["status"] == "error" and "boom" in view["files"][0]["error"]
    assert view["files"][1]["status"] == "done"
    assert client.get(f"/batch/{b}/file/0/result", headers=AUTH).status_code == 409
    assert client.get(f"/batch/{b}/file/1/result", headers=AUTH).content == b"OK"


def test_batch_missing_input_is_per_file_error(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    rec = ma.batches[b]
    rec["files"][0].update(uploaded=True, size=5, duration=1.0)
    rec.update(stage="queued")
    ma.batches[b] = rec
    stub = StubProcess()
    ma._run_web_batch(lambda amp: amp, b, process=stub, root=str(ma._test_root))
    assert stub.calls == []
    view = client.get(f"/batch/{b}", headers=AUTH).json()
    assert view["stage"] == "error" and "missing" in view["files"][0]["error"]


def test_delete_batch_traversal_and_unknown_ids_are_safe(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    root = ma._test_root
    (root / "keep.txt").write_text("keep")
    (root / "batches").mkdir(exist_ok=True)
    (root / "batches" / "keepbatch").mkdir(exist_ok=True)
    (root / "batches" / "keepbatch" / "x.txt").write_text("x")
    client = _client(ma)
    for path in ("/batch/..", "/batch/%2E%2E", "/batch/.", "/batch/%2E",
                 "/batch/..%2F..", "/batch/%2E%2E%2Fyt", "/batch/not-a-batch-id",
                 "/batch/deadbeef0000"):
        r = client.delete(path, headers=AUTH)
        assert r.status_code in (200, 404, 405)
        if r.status_code == 200:
            assert r.json() == {"deleted": False}
    assert (root / "keep.txt").read_text() == "keep"
    assert (root / "batches" / "keepbatch" / "x.txt").read_text() == "x"
    # an injected unsafe key is dropped without removing anything on disk
    ma.batches[".."] = {"stage": "done", "files": []}
    assert client.delete("/batch/%2E%2E", headers=AUTH).json() == {"deleted": True}
    assert ".." not in ma.batches
    assert (root / "keep.txt").read_text() == "keep"
    assert (root / "batches" / "keepbatch" / "x.txt").read_text() == "x"
    # a real batch still deletes its directory
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    assert (root / "batches" / b / "in" / "0001.wav").is_file()
    assert client.delete(f"/batch/{b}", headers=AUTH).json() == {"deleted": True}
    assert not (root / "batches" / b).exists()
    assert (root / "keep.txt").read_text() == "keep"


def test_batch_auto_rate_reaches_the_pipeline(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    assert ma._sr_param({"sr": 0}) == 0
    assert ma._sr_param({"sr": "0"}) == 0
    assert ma._sr_param({"sr": ""}) == 48000
    assert ma._sr_param({}) == 48000
    b = client.post("/batch?filename=a.wav&sr=0", headers=AUTH).json()["batch"]
    assert ma.batches[b]["params"]["sr"] == 0
    client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)
    stub = StubProcess()
    ma._run_web_batch(lambda amp: amp, b, process=stub, root=str(ma._test_root))
    assert stub.calls[0]["sr"] == 0
    b2 = client.post("/batch?filename=b.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b2}/upload?index=0", content=b"audio", headers=AUTH)
    client.post(f"/batch/{b2}/start", headers=AUTH)
    stub2 = StubProcess()
    ma._run_web_batch(lambda amp: amp, b2, process=stub2, root=str(ma._test_root))
    assert stub2.calls[0]["sr"] == 48000


def test_batch_empty_upload_is_rejected(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    r = client.post(f"/batch/{b}/upload?index=0", content=b"", headers=AUTH)
    assert r.status_code == 400 and r.json()["detail"] == "empty upload"
    assert ma.batches[b]["files"][0]["uploaded"] is False
    assert not (ma._test_root / "batches" / b / "in" / "0001.wav").exists()
    r = client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    assert r.status_code == 200 and r.json()["received"] == 5


def test_batch_volume_mkdir_error_settles_as_error(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)
    (ma._test_root / "batches" / b / "out").write_bytes(b"not a directory")
    stub = StubProcess()
    ma._run_web_batch(lambda amp: amp, b, process=stub, root=str(ma._test_root))
    assert stub.calls == []
    view = client.get(f"/batch/{b}", headers=AUTH).json()
    assert view["stage"] == "error"
    assert view["files"][0]["status"] == "error"
    assert "FileExistsError" in view["files"][0]["error"]
    assert "FileExistsError" in view["message"]


# ---------------------------------------------------------------- YouTube
def test_youtube_status_resolve_and_download_lifecycle(ma, monkeypatch):
    calls = _fake_enhance(monkeypatch, ma)
    spawned = []

    class FakeYtFetch:
        def spawn(self, **kw):
            spawned.append(kw)

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cancelled=None):
        class P:
            def poll(self):
                return 0
        if register:
            register(P())
        if on_progress:
            on_progress(0.5)
        path = Path(dest) / ("clip.wav" if quality == "audio" else "clip.mp4")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFFfake-wav")
        if info is not None:
            info["backend"] = "yt-dlp"
        return path

    yt = _fake_yt(monkeypatch, ma, download=fake_download)
    client = _client(ma)
    st = client.get("/youtube/status", headers=AUTH).json()
    assert st["available"] is True and st["backend"] == "yt-dlp"
    assert st["mp4"] is True and st["download_available"] is True

    r = client.post("/youtube/resolve", json={"url": "https://www.youtube.com/watch?v=abc"},
                    headers=AUTH)
    assert r.status_code == 200 and r.json()["kind"] == "video"
    assert yt.resolves == ["https://www.youtube.com/watch?v=abc"]
    assert client.post("/youtube/resolve", json={"url": ""}, headers=AUTH).status_code == 400
    assert client.post("/youtube/resolve", json={"url": "not-a-link"}, headers=AUTH).status_code == 400

    r = client.post("/youtube/download", json={"url": "https://www.youtube.com/watch?v=abc",
                                               "quality": "audio", "title": "Clip"}, headers=AUTH)
    assert r.status_code == 200
    ingest_id = r.json()["ingest"]
    assert spawned == [{"ingest_id": ingest_id, "url": "https://www.youtube.com/watch?v=abc",
                        "quality": "audio", "title": "Clip"}]
    assert client.get(f"/youtube/download/{ingest_id}", headers=AUTH).json()["stage"] == "queued"

    # the GPU/CPU fetch function writes into /results/yt/{id} and commits
    ma._run_yt_fetch(ingest_id, "https://www.youtube.com/watch?v=abc", "audio", "Clip",
                     root=str(ma._test_root))
    view = client.get(f"/youtube/download/{ingest_id}", headers=AUTH).json()
    assert view["stage"] == "done" and view["progress"] == 1.0
    assert view["size"] == len(b"RIFFfake-wav") and view["ext"] == "wav"
    assert view["backend"] == "yt-dlp"
    r = client.get(f"/youtube/download/{ingest_id}/source", headers=AUTH)
    assert r.status_code == 200 and r.content == b"RIFFfake-wav"
    assert client.delete(f"/youtube/download/{ingest_id}", headers=AUTH).json() == {
        "cancelled": False}
    assert client.get(f"/youtube/download/{ingest_id}", headers=AUTH).status_code == 404


def test_youtube_download_error_and_cancel(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)

    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())

    def failing_download(url, dest, quality="audio", on_progress=None, register=None, info=None):
        raise RuntimeError("network blew up")

    _fake_yt(monkeypatch, ma, download=failing_download)
    client = _client(ma)
    ingest_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                            headers=AUTH).json()["ingest"]
    ma._run_yt_fetch(ingest_id, "https://youtu.be/abc", root=str(ma._test_root))
    view = client.get(f"/youtube/download/{ingest_id}", headers=AUTH).json()
    assert view["stage"] == "error" and "network blew up" in view["error"]

    # cancelling a live download removes it and reports it was live
    live_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                          headers=AUTH).json()["ingest"]
    ma.ingests[live_id] = {**ma.ingests[live_id], "stage": "downloading"}
    assert client.delete(f"/youtube/download/{live_id}", headers=AUTH).json() == {
        "cancelled": True}
    assert client.get(f"/youtube/download/{live_id}", headers=AUTH).status_code == 404


def test_youtube_volume_mkdir_error_settles_as_error(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    _fake_yt(monkeypatch, ma)

    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())
    client = _client(ma)
    ingest_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                            headers=AUTH).json()["ingest"]
    yt_dir = ma._test_root / "yt"
    yt_dir.mkdir(parents=True, exist_ok=True)
    (yt_dir / ingest_id).write_bytes(b"not a directory")
    ma._run_yt_fetch(ingest_id, "https://youtu.be/abc", root=str(ma._test_root))
    view = client.get(f"/youtube/download/{ingest_id}", headers=AUTH).json()
    assert view["stage"] == "error" and "FileExistsError" in view["error"]
    assert ma.ingests[ingest_id]["finished"]


def test_youtube_adapter_prefers_the_top_level_module(ma):
    yt = ma._youtube_adapter()
    assert Path(yt.__file__).resolve() == (ROOT / "youtube.py").resolve()
    assert callable(yt.download) and callable(yt.resolve)


def test_youtube_missing_adapter_is_503(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)

    def missing():
        raise ImportError("no youtube module")

    monkeypatch.setattr(ma, "_youtube_adapter", missing)
    client = _client(ma)
    st = client.get("/youtube/status", headers=AUTH).json()
    assert st["available"] is False and st["download_available"] is False
    assert client.post("/youtube/resolve", json={"url": "https://youtu.be/abc"},
                       headers=AUTH).status_code == 503
    assert client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                       headers=AUTH).status_code == 503


def test_batch_ingest_moves_a_finished_youtube_download(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=clip.wav", headers=AUTH).json()["batch"]
    yt_dir = ma._test_root / "yt" / "ing1"
    yt_dir.mkdir(parents=True)
    src = yt_dir / "clip.wav"
    src.write_bytes(b"youtube-bytes")
    ma.ingests["ing1"] = {"stage": "done", "path": str(src), "size": 13,
                          "duration": 2.5, "quality": "audio", "title": "Clip",
                          "progress": 1.0, "backend": "yt-dlp", "created": time.time(),
                          "finished": time.time(), "error": ""}
    r = client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing1"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["ok"] is True
    assert r.json()["size"] == 13 and r.json()["duration"] == 2.5
    dest = ma._test_root / "batches" / b / "in" / "0001.wav"
    assert dest.read_bytes() == b"youtube-bytes"
    assert "ing1" not in ma.ingests
    assert not yt_dir.exists()
    rec = ma.batches[b]
    assert rec["files"][0]["uploaded"] is True and rec["files"][0]["duration"] == 2.5
    # a second ingest into the occupied slot is refused
    assert client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing1"},
                       headers=AUTH).status_code == 409
    # an unfinished or unknown download is refused
    b2 = client.post("/batch?filename=clip.wav", headers=AUTH).json()["batch"]
    ma.ingests["ing2"] = {"stage": "downloading", "path": "", "duration": 0.0}
    assert client.post(f"/batch/{b2}/ingest?index=0", json={"ingest": "ing2"},
                       headers=AUTH).status_code == 409
    assert client.post(f"/batch/{b2}/ingest?index=0", json={"ingest": "nope"},
                       headers=AUTH).status_code == 404


# ---------------------------------------------------------------- store
def test_store_view_and_clear_keep_live_work(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    # finished job + result file
    ma.jobs["jdone"] = {"stage": "done", "fmt": "flac", "size": 10, "updated_at": time.time()}
    (ma._test_root / "jdone.flac").write_bytes(b"0123456789")
    # live job
    ma.jobs["jlive"] = {"stage": "enhancing", "size": 5, "updated_at": time.time()}
    # finished batch + dir, and a live batch
    bdone = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    rec = ma.batches[bdone]
    rec.update(stage="done")
    rec["files"][0].update(status="done", size=4, out_size=6)
    ma.batches[bdone] = rec
    bdir = ma._test_root / "batches" / bdone
    bdir.mkdir(parents=True)
    (bdir / "out.flac").write_bytes(b"OUTPUT")
    blive = client.post("/batch?filename=b.wav", headers=AUTH).json()["batch"]

    view = client.get("/store", headers=AUTH).json()
    assert view["bytes"] >= 10 + 4 + 6
    assert view["max"] == ma.MAX_STORE
    assert view["jobs"] == 2 and view["batches"] == 2

    r = client.post("/store/clear", headers=AUTH).json()
    assert r["freed"] >= 10 + 4 + 6
    assert "jdone" not in ma.jobs and "jlive" in ma.jobs
    assert bdone not in ma.batches and blive in ma.batches
    assert not (ma._test_root / "jdone.flac").exists()
    assert not bdir.exists()


# ---------------------------------------------------------------- volume retry
def test_volume_commit_retries_after_a_concurrent_commit(ma, monkeypatch):
    class FlakyVolume:
        def __init__(self):
            self.calls = 0
            self.reloads = 0

        def commit(self):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("commit conflict")

        def reload(self):
            self.reloads += 1

    vol = FlakyVolume()
    monkeypatch.setattr(ma, "results", vol)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    ma._volume_commit()
    assert vol.calls == 2 and vol.reloads == 1


# ---------------------------------------------------------------- deploy CLI
def _deploy_fake_run(calls, stdout):
    class R:
        returncode = 0
        stderr = ""

    def fake_run(cmd, **k):
        calls.append({"cmd": cmd, "kwargs": k})
        R.stdout = stdout
        return R()
    return fake_run


def test_deploy_web_requires_a_token(monkeypatch, capsys):
    import cli

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: calls.append(a))
    monkeypatch.delenv("REUSE_WEB_TOKEN", raising=False)
    rc = cli.main(["deploy", "--web"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "--token" in err and "REUSE_WEB_TOKEN" in err
    assert calls == []


def test_deploy_web_passes_the_token_and_prints_the_console(monkeypatch, capsys):
    import cli

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []
    out = ("App deployed in 3.0s!\n"
           "View Deployment: https://modal.com/apps/timmy6942025/main/deployed/ap-ABC123\n"
           "Web endpoints:\n  https://timmy6942025--reuse-server-web.modal.run\n")
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", _deploy_fake_run(calls, out))
    rc = cli.main(["deploy", "--web", "--token", "s3cret"])
    printed = capsys.readouterr().out
    assert rc == 0
    env = calls[0]["kwargs"]["env"]
    assert env["REUSE_WEB_TOKEN"] == "s3cret"
    assert calls[0]["cmd"][:2] == ["modal", "deploy"]
    assert "console: https://timmy6942025--reuse-server-web.modal.run" in printed
    assert "s3cret" in printed
    assert "reuse deploy --stop" in printed


def test_deploy_web_reads_token_from_environment(monkeypatch, capsys):
    import cli

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []
    out = "Web endpoints:\n  https://x--reuse-server-web.modal.run\nApp deployed!\n"
    monkeypatch.setenv("REUSE_WEB_TOKEN", "envtok")
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", _deploy_fake_run(calls, out))
    rc = cli.main(["deploy", "--web"])
    assert rc == 0
    assert calls[0]["kwargs"]["env"]["REUSE_WEB_TOKEN"] == "envtok"
    assert "envtok" in capsys.readouterr().out


def test_deploy_without_web_token_keeps_the_console_disabled(monkeypatch, capsys):
    import cli

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []
    out = "View Deployment: https://modal.com/apps/x/deployed/ap-ABC123\n"
    monkeypatch.delenv("REUSE_WEB_TOKEN", raising=False)
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", _deploy_fake_run(calls, out))
    rc = cli.main(["deploy"])
    printed = capsys.readouterr().out
    assert rc == 0
    assert calls[0]["kwargs"]["env"] is None
    assert "web console disabled" in printed
    assert "reuse deploy --web" in printed


def test_deploy_with_env_token_enables_web_without_the_flag(monkeypatch, capsys):
    import cli

    monkeypatch.setenv("REUSE_ALLOW_DEPLOY", "1")
    calls = []
    out = "Web endpoints:\n  https://x--reuse-server-web.modal.run\n"
    monkeypatch.setenv("REUSE_WEB_TOKEN", "envtok")
    monkeypatch.setattr(cli, "_modal_cli", lambda: ["modal"])
    monkeypatch.setattr(cli.subprocess, "run", _deploy_fake_run(calls, out))
    rc = cli.main(["deploy"])
    printed = capsys.readouterr().out
    assert rc == 0
    assert calls[0]["kwargs"]["env"]["REUSE_WEB_TOKEN"] == "envtok"
    assert "web console enabled" in printed


# ---------------------------------------------------------------- results library + TTL
def test_results_library_lists_downloads_and_deletes(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    now = time.time()
    job_id = "a" * 16
    ma.jobs[job_id] = {"stage": "done", "fmt": "flac", "size": 12, "created": now - 5,
                       "updated_at": now - 5, "finished": now - 5, "filename": "clip.wav"}
    (ma._test_root / f"{job_id}.flac").write_bytes(b"0123456789ab")
    live_id = "b" * 16
    ma.jobs[live_id] = {"stage": "enhancing", "created": now, "updated_at": now}

    batch_id = client.post("/batch?filename=a.wav&filename=b.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{batch_id}/upload?index=0", content=b"first", headers=AUTH)
    client.post(f"/batch/{batch_id}/upload?index=1", content=b"second", headers=AUTH)
    client.post(f"/batch/{batch_id}/start", headers=AUTH)
    ma._run_web_batch(lambda amp: amp, batch_id, process=StubProcess(payload=b"OUTPUT"),
                      root=str(ma._test_root))

    data = client.get("/results", headers=AUTH).json()
    assert data["ttl_hours"] == 24.0
    jobs = {j["id"]: j for j in data["jobs"]}
    assert jobs[job_id]["kind"] == "job" and jobs[job_id]["status"] == "done"
    assert jobs[job_id]["size"] == 12 and jobs[job_id]["filename"] == "clip.wav"
    assert jobs[job_id]["files"][0]["url"] == f"/jobs/{job_id}/result"
    assert jobs[job_id]["download_url"] == f"/jobs/{job_id}/result"
    assert jobs[live_id]["status"] == "enhancing" and jobs[live_id]["download_url"] == ""
    batches = {b["id"]: b for b in data["batches"]}
    b = batches[batch_id]
    assert b["kind"] == "batch" and b["status"] == "done" and b["total"] == 2
    assert b["size"] == 12 and b["done"] == 2 and b["failed"] == 0
    assert [f["url"] for f in b["files"]] == [
        f"/batch/{batch_id}/file/0/result", f"/batch/{batch_id}/file/1/result"]
    assert b["download_url"] == f"/batch/{batch_id}/file/0/result"
    assert client.get(jobs[job_id]["download_url"], headers=AUTH).content == b"0123456789ab"
    assert client.get(b["files"][1]["url"], headers=AUTH).content == b"OUTPUT"

    assert client.delete(f"/results/{job_id}", headers=AUTH).json() == {
        "deleted": True, "kind": "job"}
    assert job_id not in ma.jobs and not (ma._test_root / f"{job_id}.flac").exists()
    assert client.delete(f"/results/{batch_id}", headers=AUTH).json() == {
        "deleted": True, "kind": "batch"}
    assert batch_id not in ma.batches
    assert not (ma._test_root / "batches" / batch_id).exists()
    assert client.delete("/results/nope", headers=AUTH).json() == {"deleted": False}


def test_result_ttl_cleanup_removes_old_finished_results(ma, monkeypatch):
    now = time.time()
    old = now - 2 * 3600
    old_job = "c" * 16
    ma.jobs[old_job] = {"stage": "done", "fmt": "flac", "size": 5, "created": old,
                        "updated_at": old, "finished": old}
    (ma._test_root / f"{old_job}.flac").write_bytes(b"old!!")
    recent_job = "d" * 16
    ma.jobs[recent_job] = {"stage": "done", "fmt": "flac", "size": 5, "created": now,
                           "updated_at": now, "finished": now}
    (ma._test_root / f"{recent_job}.flac").write_bytes(b"new!!")
    live_job = "e" * 16
    ma.jobs[live_job] = {"stage": "enhancing", "created": old, "updated_at": old}
    old_batch = "a1b2c3d4e5f6"
    ma.batches[old_batch] = {"stage": "done", "fmt": "flac", "created": old,
                             "finished": old, "files": []}
    bdir = ma._test_root / "batches" / old_batch
    bdir.mkdir(parents=True)
    (bdir / "out.flac").write_bytes(b"x")
    live_batch = "f6e5d4c3b2a1"
    ma.batches[live_batch] = {"stage": "collecting", "fmt": "flac", "created": old,
                              "files": []}
    orphan = ma._test_root / "orphan.flac"
    orphan.write_bytes(b"orphan")
    import os
    os.utime(orphan, (old, old))

    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "1")
    removed = ma._cleanup_expired(now=now)
    assert removed["jobs"] == 1 and removed["batches"] == 1
    assert old_job not in ma.jobs and recent_job in ma.jobs and live_job in ma.jobs
    assert old_batch not in ma.batches and live_batch in ma.batches
    assert not (ma._test_root / f"{old_job}.flac").exists()
    assert (ma._test_root / f"{recent_job}.flac").exists()
    assert not bdir.exists() and not orphan.exists()

    # TTL 0 disables expiry
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "0")
    ma.jobs["f" * 16] = {"stage": "done", "fmt": "flac", "created": old, "finished": old}
    assert ma._cleanup_expired(now=now)["disabled"] is True
    assert "f" * 16 in ma.jobs


def test_result_ttl_cleanup_runs_on_new_job_and_store_clear(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "1")
    client = _client(ma)
    old = time.time() - 2 * 3600
    old_job = "1" * 16
    ma.jobs[old_job] = {"stage": "done", "fmt": "flac", "size": 3, "created": old,
                        "updated_at": old, "finished": old}
    (ma._test_root / f"{old_job}.flac").write_bytes(b"old")
    r = client.post("/enhance?filename=a.wav", content=b"audio", headers=AUTH)
    assert r.status_code == 200
    assert old_job not in ma.jobs and not (ma._test_root / f"{old_job}.flac").exists()

    old_job2 = "2" * 16
    ma.jobs[old_job2] = {"stage": "done", "fmt": "flac", "size": 3, "created": old,
                         "updated_at": old, "finished": old}
    (ma._test_root / f"{old_job2}.flac").write_bytes(b"old")
    assert client.post("/store/clear", headers=AUTH).status_code == 200
    assert old_job2 not in ma.jobs and not (ma._test_root / f"{old_job2}.flac").exists()


# ---------------------------------------------------------------- ops hardening
def test_rate_limit_token_bucket_per_token_and_ip(ma, monkeypatch):
    bucket = ma._TokenBucket(60, 1)
    assert bucket.take("k", now=0.0)[0] is True
    ok, remaining, wait = bucket.take("k", now=0.0)
    assert ok is False and remaining < 1 and wait > 0
    assert bucket.take("k", now=1.1)[0] is True
    assert bucket.take("other", now=0.0)[0] is True

    monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "60")
    monkeypatch.setenv("REUSE_RATE_LIMIT_BURST", "2")
    client = _client(ma)
    assert client.get("/jobs/x", headers=AUTH).status_code == 200
    r = client.get("/jobs/x", headers=AUTH)
    assert r.status_code == 200 and r.headers["x-ratelimit-limit"] == "60"
    r = client.get("/jobs/x", headers=AUTH)
    assert r.status_code == 429 and r.json()["detail"] == "rate limit exceeded"
    assert int(r.headers["retry-after"]) >= 1
    # invalid tokens are limited per IP, not per token string
    bad = _client(ma)
    assert bad.get("/jobs/x", headers={"X-Reuse-Token": "wrong"}).status_code == 401
    assert bad.get("/jobs/x", headers={"X-Reuse-Token": "wrong2"}).status_code == 401
    assert bad.get("/jobs/x", headers={"X-Reuse-Token": "wrong3"}).status_code == 429

    monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "0")
    unlimited = _client(ma)
    for _ in range(10):
        assert unlimited.get("/jobs/x", headers=AUTH).status_code == 200


def test_upload_size_caps_are_configurable(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "0.01")  # ~10 KB per file
    client = _client(ma)
    r = client.post("/enhance?filename=a.wav", content=b"x" * 20000, headers=AUTH)
    assert r.status_code == 413 and "audio too large (0.01 MB max)" in r.json()["detail"]
    batch = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    r = client.post(f"/batch/{batch}/upload?index=0", content=b"x" * 20000, headers=AUTH)
    assert r.status_code == 413 and "audio too large (0.01 MB max)" in r.json()["detail"]

    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")  # ~20 KB per batch
    client = _client(ma)
    batch = client.post("/batch?filename=a.wav&filename=b.wav", headers=AUTH).json()["batch"]
    assert client.post(f"/batch/{batch}/upload?index=0", content=b"x" * 15000,
                       headers=AUTH).status_code == 200
    r = client.post(f"/batch/{batch}/upload?index=1", content=b"x" * 15000, headers=AUTH)
    assert r.status_code == 413 and "batch upload too large (0.02 MB max)" in r.json()["detail"]
    r = client.post("/enhance?filename=a.wav", content=b"x" * 30000, headers=AUTH)
    assert r.status_code == 413 and "audio too large (0.02 MB max)" in r.json()["detail"]

    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.01")
    client = _client(ma)
    r = client.post("/enhance?filename=a.wav", content=b"x" * 20000, headers=AUTH)
    assert r.status_code == 507 and "storage is full" in r.json()["detail"]
    assert client.get("/store", headers=AUTH).json()["max"] == int(0.01 * 1048576)

    monkeypatch.setenv("REUSE_MAX_BATCH_FILES", "2")
    client = _client(ma)
    r = client.post("/batch?filename=a.wav&filename=b.wav&filename=c.wav", headers=AUTH)
    assert r.status_code == 400 and "at most 2 files per batch" in r.json()["detail"]


def test_non_finite_env_limits_fall_back_to_defaults(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "nan")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "inf")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "nan")
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "nan")
    monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "nan")
    assert ma._max_file_bytes() == ma.MAX_BODY
    assert ma._max_total_bytes() == 1024 * 1048576
    assert ma._max_store_bytes() == ma.MAX_STORE
    assert ma._result_ttl_hours() == ma.DEFAULT_RESULT_TTL_HOURS
    assert ma._rate_limit_settings()[0] == ma.DEFAULT_RATE_LIMIT_RPM
    client = _client(ma)
    r = client.post("/enhance?filename=a.wav", content=b"x" * 100, headers=AUTH)
    assert r.status_code == 200


def test_cors_same_origin_default_and_configurable(ma, monkeypatch):
    client = _client(ma)
    assert client.get("/jobs/x", headers={**AUTH, "Origin": "http://testserver"}).status_code == 200
    r = client.get("/jobs/x", headers={**AUTH, "Origin": "https://evil.example"})
    assert r.status_code == 403 and r.json()["detail"] == "cross-origin request refused"
    r = client.options("/enhance", headers={"Origin": "https://evil.example",
                                           "Access-Control-Request-Method": "POST"})
    assert r.status_code == 403

    monkeypatch.setenv("REUSE_CORS_ORIGINS", "https://app.example.com")
    client = _client(ma)
    r = client.get("/jobs/x", headers={**AUTH, "Origin": "https://app.example.com"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "https://app.example.com"
    assert r.headers["access-control-allow-credentials"] == "true"
    assert "Origin" in r.headers.get("vary", "")
    r = client.options("/enhance", headers={"Origin": "https://app.example.com",
                                           "Access-Control-Request-Method": "POST"})
    assert r.status_code == 204
    assert "POST" in r.headers["access-control-allow-methods"]
    assert "X-Reuse-Token" in r.headers["access-control-allow-headers"]
    assert client.get("/jobs/x", headers={**AUTH, "Origin": "https://other.example"}).status_code == 403

    monkeypatch.setenv("REUSE_CORS_ORIGINS", "*")
    client = _client(ma)
    r = client.get("/jobs/x", headers={**AUTH, "Origin": "https://anything.example"})
    assert r.status_code == 200
    assert r.headers["access-control-allow-origin"] == "https://anything.example"


def test_upload_stream_timeout_and_request_timeout(ma, monkeypatch):
    import asyncio

    async def slow_stream():
        yield b"a"
        await asyncio.sleep(0.2)
        yield b"b"

    async def fast_stream():
        yield b"abcd"

    with pytest.raises(TimeoutError):
        asyncio.run(ma._read_stream_limited(slow_stream(), 100, timeout=0.05))
    with pytest.raises(OverflowError):
        asyncio.run(ma._read_stream_limited(fast_stream(), 3, timeout=1.0))
    assert asyncio.run(ma._read_stream_limited(fast_stream(), 10, timeout=1.0)) == b"abcd"

    from fastapi.testclient import TestClient

    monkeypatch.setenv("REUSE_REQUEST_TIMEOUT_S", "0.05")
    api = ma._web_api(token="test-token", index_path=str(ma._test_index))

    @api.get("/slow")
    async def slow():
        await asyncio.sleep(0.2)
        return {"ok": True}

    client = TestClient(api)
    r = client.get("/slow", headers=AUTH)
    assert r.status_code == 504 and r.json()["detail"] == "request timed out"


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


def _fake_public_dns(monkeypatch):
    import socket

    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if host in ("example.com", "public.example"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port or 443))]
        return real(host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", fake)


def test_callback_url_validation(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    _fake_public_dns(monkeypatch)
    client = _client(ma)
    for bad in ("ftp://example.com/hook", "javascript:alert(1)", "http://",
                "http://user:pass@example.com/hook", "https://example.com/a b",
                "http://127.0.0.1:1234/hook", "http://localhost:1234/hook",
                "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/hook",
                "http://[::1]:1234/hook", "http://[::ffff:127.0.0.1]:1234/hook",
                "http://[::ffff:10.0.0.5]/hook", "http://192.168.1.5/hook",
                "http://0.0.0.0/hook", "http://224.0.0.1/hook",
                "http://100.64.0.1/hook", "http://[fc00::1]/hook",
                "http://[fe80::1]/hook"):
        r = client.post(f"/enhance?filename=a.wav&callback_url={bad}", content=b"audio",
                        headers=AUTH)
        assert r.status_code == 400, bad
        r = client.post(f"/batch?filename=a.wav&callback_url={bad}", headers=AUTH)
        assert r.status_code == 400, bad
    r = client.post("/enhance?filename=a.wav&callback_url=https://example.com/hook",
                    content=b"audio", headers=AUTH)
    assert r.status_code == 200
    # loopback is allowed only with the explicit local-test opt-in
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    assert ma._validate_callback_url("http://127.0.0.1:1234/hook") == "http://127.0.0.1:1234/hook"
    assert ma._validate_callback_url("http://localhost:1234/hook") == "http://localhost:1234/hook"
    monkeypatch.delenv("REUSE_ALLOW_LOOPBACK_CALLBACKS")
    for bad in ("http://127.0.0.1:1234/hook", "http://localhost:1234/hook",
                "http://169.254.169.254/latest/meta-data/", "http://10.0.0.5/hook",
                "http://[::1]:1234/hook"):
        with pytest.raises(ValueError):
            ma._validate_callback_url(bad)


def test_single_job_callback_posts_once_on_done_and_error(ma, monkeypatch, callback_server):
    calls = _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    r = client.post(f"/enhance?filename=a.wav&callback_url={callback_server.url}",
                    content=b"audio", headers=AUTH)
    assert r.status_code == 200
    job_id = r.json()["job"]
    assert calls["run"][0][1]["callback_url"] == callback_server.url
    ma.jobs[job_id] = {**ma.jobs[job_id], "stage": "done", "size": 123, "fmt": "flac",
                       "updated_at": time.time()}
    (ma._test_root / f"{job_id}.flac").write_bytes(b"x" * 123)
    r = client.get(f"/jobs/{job_id}", headers=AUTH)
    assert r.status_code == 200 and r.json()["callback_sent"] is True
    assert len(callback_server.requests) == 1
    body = json.loads(callback_server.requests[0]["body"])
    assert body["kind"] == "job" and body["id"] == job_id and body["status"] == "done"
    assert body["result_url"] == f"http://testserver/jobs/{job_id}/result"
    assert body["size"] == 123 and body["error"] == ""
    assert callback_server.requests[0]["headers"]["Content-Type"] == "application/json"
    client.get(f"/jobs/{job_id}", headers=AUTH)
    assert len(callback_server.requests) == 1  # never delivered twice

    r = client.post(f"/enhance?filename=b.wav&callback_url={callback_server.url}",
                    content=b"audio", headers=AUTH)
    err_id = r.json()["job"]
    ma.jobs[err_id] = {**ma.jobs[err_id], "stage": "error", "message": "boom",
                       "updated_at": time.time()}
    client.get(f"/jobs/{err_id}", headers=AUTH)
    assert len(callback_server.requests) == 2
    body = json.loads(callback_server.requests[1]["body"])
    assert body["status"] == "error" and body["error"] == "boom" and body["result_url"] == ""


def test_batch_callback_posts_on_completion_and_failure(ma, monkeypatch, callback_server):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post(f"/batch?filename=a.wav&filename=b.wav&callback_url={callback_server.url}",
                    headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"a", headers=AUTH)
    client.post(f"/batch/{b}/upload?index=1", content=b"b", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)
    ma._run_web_batch(lambda amp: amp, b, process=StubProcess(payload=b"OUT"),
                      root=str(ma._test_root))
    assert len(callback_server.requests) == 1
    body = json.loads(callback_server.requests[0]["body"])
    assert body["kind"] == "batch" and body["id"] == b and body["status"] == "done"
    assert body["done"] == 2 and body["failed"] == 0 and body["size"] == 6
    assert body["files"][0]["url"] == f"http://testserver/batch/{b}/file/0/result"
    assert body["result_url"] == body["files"][0]["url"]
    assert ma.batches[b]["callback_sent"] is True
    client.get(f"/batch/{b}", headers=AUTH)
    assert len(callback_server.requests) == 1

    b2 = client.post(f"/batch?filename=bad.wav&callback_url={callback_server.url}",
                     headers=AUTH).json()["batch"]
    client.post(f"/batch/{b2}/upload?index=0", content=b"bad", headers=AUTH)
    client.post(f"/batch/{b2}/start", headers=AUTH)
    ma._run_web_batch(lambda amp: amp, b2,
                      process=StubProcess(fail_if=lambda audio: True),
                      root=str(ma._test_root))
    assert len(callback_server.requests) == 2
    body = json.loads(callback_server.requests[1]["body"])
    assert body["status"] == "error" and "boom" in body["error"]
    assert body["failed"] == 1 and body["result_url"] == ""


def test_callback_delivery_retries_at_most_once_and_bounds_timeout(ma, monkeypatch):
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    srv = _CallbackServer(statuses=[500, 200])
    try:
        res = ma._deliver_callback(srv.url, {"x": 1}, timeout=2.0)
        assert res == {"ok": True, "status": 200, "attempts": 2, "error": ""}
        assert len(srv.requests) == 2
    finally:
        srv.close()
    srv = _CallbackServer(statuses=[500, 500])
    try:
        res = ma._deliver_callback(srv.url, {"x": 1}, timeout=2.0)
        assert res["ok"] is False and res["attempts"] == 2 and res["status"] == 500
        assert len(srv.requests) == 2
    finally:
        srv.close()
    srv = _CallbackServer(statuses=[200])
    try:
        res = ma._deliver_callback(srv.url, {"x": 1}, timeout=2.0)
        assert res["ok"] is True and res["attempts"] == 1
        assert len(srv.requests) == 1
    finally:
        srv.close()
    # an unreachable endpoint fails fast with a bounded timeout
    res = ma._deliver_callback("http://127.0.0.1:1/hook", {"x": 1}, timeout=0.2, retries=0)
    assert res["ok"] is False and res["attempts"] == 1 and res["error"]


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


def test_callback_delivery_refuses_redirects_and_private_targets(ma, monkeypatch):
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    # without the local-test opt-in, loopback is rejected before any request
    target = _CallbackServer()
    try:
        res = ma._deliver_callback(target.url, {"x": 1}, timeout=1.0, retries=0)
        assert res["ok"] is False and res["attempts"] == 0
        assert "public address" in res["error"]
        assert target.requests == []
    finally:
        target.close()
    # with loopback allowed, a 302 is not followed to another local target
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    target = _CallbackServer()
    redirect = _RedirectServer(target.url)
    try:
        res = ma._deliver_callback(redirect.url, {"x": 1}, timeout=2.0, retries=0)
        assert res["ok"] is False and res["status"] == 302
        assert target.requests == []
        assert redirect.requests == ["/hook"]
    finally:
        redirect.close()
        target.close()


def test_callback_delivery_state_retries_after_failure_and_claims_concurrent(ma, monkeypatch):
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    client = _client(ma)
    srv = _CallbackServer(statuses=[500, 500, 200])
    try:
        job_id = "a" * 16
        ma.jobs[job_id] = {"stage": "done", "fmt": "flac", "size": 3,
                           "created": time.time(), "updated_at": time.time(),
                           "finished": time.time(), "callback_url": srv.url}
        r = client.get(f"/jobs/{job_id}", headers=AUTH)
        assert r.status_code == 200
        assert r.json()["callback_sent"] is False
        assert ma.jobs[job_id]["callback_ok"] is False
        assert ma.jobs[job_id]["callback_attempts"] == 2
        assert len(srv.requests) == 2
        # a later terminal GET retries the failed delivery and marks it sent
        r = client.get(f"/jobs/{job_id}", headers=AUTH)
        assert r.json()["callback_sent"] is True
        assert len(srv.requests) == 3
        client.get(f"/jobs/{job_id}", headers=AUTH)
        assert len(srv.requests) == 3
    finally:
        srv.close()

    # concurrent terminal GETs deliver once
    srv = _CallbackServer()
    try:
        job_id = "b" * 16
        ma.jobs[job_id] = {"stage": "done", "fmt": "flac", "size": 3,
                           "created": time.time(), "updated_at": time.time(),
                           "finished": time.time(), "callback_url": srv.url}
        barrier = threading.Barrier(4)
        results = []

        def hit():
            c = _client(ma)
            barrier.wait(5)
            results.append(c.get(f"/jobs/{job_id}", headers=AUTH).status_code)

        threads = [threading.Thread(target=hit) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert results == [200] * 4
        assert len(srv.requests) == 1
        assert ma.jobs[job_id]["callback_sent"] is True
    finally:
        srv.close()


# ---------------------------------------------------------------- audit regressions
def test_concurrent_batch_uploads_cannot_exceed_total_cap(ma, monkeypatch):
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")  # ~20 KB
    client = _client(ma)
    b = client.post("/batch?filename=a.wav&filename=b.wav&filename=c.wav",
                    headers=AUTH).json()["batch"]
    barrier = threading.Barrier(3)
    codes = {}

    def upload(i):
        c = _client(ma)
        barrier.wait(5)
        r = c.post(f"/batch/{b}/upload?index={i}", content=b"x" * 15000, headers=AUTH)
        codes[i] = r.status_code

    threads = [threading.Thread(target=upload, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(codes.values()) == [200, 413, 413]
    rec = ma.batches[b]
    assert sum(int(f.get("size") or 0) for f in rec["files"]) <= int(0.02 * 1048576)
    assert sum(1 for f in rec["files"] if f.get("uploaded")) == 1


def test_concurrent_jobs_cannot_exceed_store_cap(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.02")  # ~20 KB
    barrier = threading.Barrier(3)
    codes = {}

    def submit(i):
        c = _client(ma)
        barrier.wait(5)
        r = c.post(f"/enhance?filename={i}.wav", content=b"x" * 15000, headers=AUTH)
        codes[i] = r.status_code

    threads = [threading.Thread(target=submit, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(codes.values()) == [200, 507, 507]
    assert ma._store_bytes() <= int(0.02 * 1048576)


def test_batch_ingest_enforces_total_and_store_caps(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    client = _client(ma)
    b = client.post("/batch?filename=clip.wav", headers=AUTH).json()["batch"]
    yt_dir = ma._test_root / "yt" / "ing1"
    yt_dir.mkdir(parents=True)
    src = yt_dir / "clip.wav"
    src.write_bytes(b"x" * 10000)
    ma.ingests["ing1"] = {"stage": "done", "path": str(src), "size": 10000,
                          "duration": 2.5, "quality": "audio", "title": "Clip",
                          "progress": 1.0, "backend": "yt-dlp", "created": time.time(),
                          "finished": time.time(), "error": ""}
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")  # ~1 KB
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")
    r = client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing1"}, headers=AUTH)
    assert r.status_code == 413 and "batch upload too large" in r.json()["detail"]
    assert "ing1" in ma.ingests and src.exists()
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    r = client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing1"}, headers=AUTH)
    assert r.status_code == 507 and "storage is full" in r.json()["detail"]
    assert "ing1" in ma.ingests and src.exists()
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "1024")
    r = client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing1"}, headers=AUTH)
    assert r.status_code == 200 and r.json()["size"] == 10000
    assert "ing1" not in ma.ingests


def test_concurrent_ingests_cannot_exceed_total_cap(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_MAX_FILE_MB", "1")
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.02")  # ~20 KB
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "1024")
    client = _client(ma)
    b = client.post("/batch?filename=a.wav&filename=b.wav", headers=AUTH).json()["batch"]
    for i in range(2):
        yt_dir = ma._test_root / "yt" / f"ing{i}"
        yt_dir.mkdir(parents=True)
        src = yt_dir / "clip.wav"
        src.write_bytes(b"x" * 15000)
        ma.ingests[f"ing{i}"] = {"stage": "done", "path": str(src), "size": 15000,
                                 "duration": 1.0, "created": time.time(),
                                 "finished": time.time()}
    barrier = threading.Barrier(2)
    codes = {}

    def ingest(i):
        c = _client(ma)
        barrier.wait(5)
        r = c.post(f"/batch/{b}/ingest?index={i}", json={"ingest": f"ing{i}"}, headers=AUTH)
        codes[i] = r.status_code

    threads = [threading.Thread(target=ingest, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sorted(codes.values()) == [200, 413]
    rec = ma.batches[b]
    assert sum(int(f.get("size") or 0) for f in rec["files"]) <= int(0.02 * 1048576)


def test_yt_fetch_enforces_size_caps(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)

    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cancelled=None):
        path = Path(dest) / "clip.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 10000)
        return path

    _fake_yt(monkeypatch, ma, download=fake_download)
    client = _client(ma)
    ingest_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                            headers=AUTH).json()["ingest"]
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "0.001")  # ~1 KB
    ma._run_yt_fetch(ingest_id, "https://youtu.be/abc", root=str(ma._test_root))
    view = client.get(f"/youtube/download/{ingest_id}", headers=AUTH).json()
    assert view["stage"] == "error" and "download too large" in view["error"]
    assert view["size"] == 0
    assert not (ma._test_root / "yt" / ingest_id).exists()

    ingest_id2 = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                             headers=AUTH).json()["ingest"]
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1024")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.001")
    ma._run_yt_fetch(ingest_id2, "https://youtu.be/abc", root=str(ma._test_root))
    view = client.get(f"/youtube/download/{ingest_id2}", headers=AUTH).json()
    assert view["stage"] == "error" and "storage is full" in view["error"]
    assert view["size"] == 0
    assert not (ma._test_root / "yt" / ingest_id2).exists()


def test_concurrent_yt_fetches_respect_store_cap(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)

    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())
    barrier = threading.Barrier(2)

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cancelled=None):
        barrier.wait(5)
        path = Path(dest) / "clip.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 15000)
        return path

    _fake_yt(monkeypatch, ma, download=fake_download)
    monkeypatch.setenv("REUSE_MAX_TOTAL_MB", "1")
    monkeypatch.setenv("REUSE_MAX_STORE_MB", "0.02")  # ~20 KB
    client = _client(ma)
    ids = [client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                       headers=AUTH).json()["ingest"] for _ in range(2)]
    threads = [threading.Thread(target=ma._run_yt_fetch,
                                args=(i, "https://youtu.be/abc"),
                                kwargs={"root": str(ma._test_root)}) for i in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    views = [client.get(f"/youtube/download/{i}", headers=AUTH).json() for i in ids]
    assert sorted(v["stage"] for v in views) == ["done", "error"]
    err = next(v for v in views if v["stage"] == "error")
    assert "storage is full" in err["error"] and err["size"] == 0


def test_rate_limit_ignores_untrusted_xff(ma, monkeypatch):
    monkeypatch.setenv("REUSE_RATE_LIMIT_RPM", "60")
    monkeypatch.setenv("REUSE_RATE_LIMIT_BURST", "1")
    client = _client(ma)
    codes = []
    for i in range(4):
        r = client.get("/jobs/x", headers={"X-Reuse-Token": "wrong",
                                           "X-Forwarded-For": f"10.0.0.{i}"})
        codes.append(r.status_code)
    assert codes == [401, 429, 429, 429]

    # with trusted proxy hops configured, the rightmost hop is the client key
    monkeypatch.setenv("REUSE_TRUSTED_PROXY_HOPS", "1")
    client2 = _client(ma)
    r1 = client2.get("/jobs/x", headers={"X-Reuse-Token": "wrong",
                                         "X-Forwarded-For": "10.0.0.1, 203.0.113.5"})
    r2 = client2.get("/jobs/x", headers={"X-Reuse-Token": "wrong",
                                         "X-Forwarded-For": "10.0.0.2, 203.0.113.5"})
    r3 = client2.get("/jobs/x", headers={"X-Reuse-Token": "wrong",
                                         "X-Forwarded-For": "10.0.0.1, 203.0.113.6"})
    assert [r1.status_code, r2.status_code, r3.status_code] == [401, 429, 401]


def test_single_job_cancel_sets_cancelled_stage_and_callback(ma, monkeypatch):
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    srv = _CallbackServer()
    try:
        def process(enh, audio, suffix, sr, window, hop, silence_skip, report=None,
                    out_fmt="flac", mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
            report("enhancing", progress=0.5)
            ma.jobs["cancel:j1"] = {"updated_at": time.time()}
            report("enhancing", progress=0.6)

        monkeypatch.setattr(ma, "process_audio", process)
        ma.jobs["j1"] = {"stage": "submitted", "created": time.time(),
                         "filename": "a.wav", "fmt": "flac", "size": 5,
                         "callback_url": srv.url, "base_url": "http://x"}
        with pytest.raises(ma._JobCancelled):
            ma._run_job(object(), "j1", b"audio", ".wav", 48000, 0.0, 0.0)
        rec = ma.jobs["j1"]
        assert rec["stage"] == "cancelled" and rec["message"] == "cancelled"
        assert rec["size"] == 0
        assert len(srv.requests) == 1
        body = json.loads(srv.requests[0]["body"])
        assert body["status"] == "cancelled" and body["error"] == "cancelled"
    finally:
        srv.close()


def test_deleted_live_job_is_not_resurrected_by_run(ma, monkeypatch):
    def process(enh, audio, suffix, sr, window, hop, silence_skip, report=None,
                out_fmt="flac", mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
        report("enhancing", progress=0.5)
        ma.jobs["cancel:j2"] = {"updated_at": time.time()}
        ma.jobs["deleted:j2"] = {"updated_at": time.time()}
        ma.jobs.pop("j2", None)
        report("enhancing", progress=0.6)

    monkeypatch.setattr(ma, "process_audio", process)
    ma.jobs["j2"] = {"stage": "submitted", "created": time.time(),
                     "filename": "a.wav", "fmt": "flac", "size": 5}
    ma._run_job(object(), "j2", b"audio", ".wav", 48000, 0.0, 0.0)
    assert "j2" not in ma.jobs
    assert "cancel:j2" not in ma.jobs


def test_delete_live_job_sets_tombstone_and_hides_meta_keys(ma):
    client = _client(ma)
    ma.jobs["j3"] = {"stage": "enhancing", "created": time.time(), "fmt": "flac"}
    assert client.delete("/jobs/j3", headers=AUTH).json() == {"deleted": True}
    assert "j3" not in ma.jobs
    assert "deleted:j3" in ma.jobs and "cancel:j3" in ma.jobs
    data = client.get("/results", headers=AUTH).json()
    assert all(j["id"] != "deleted:j3" for j in data["jobs"])
    assert client.get("/store", headers=AUTH).json()["jobs"] == 0


def test_result_ttl_cleanup_removes_expired_ingests_and_yt_dirs(ma, monkeypatch):
    import os

    now = time.time()
    old = now - 2 * 3600
    ma.ingests["old123456789"] = {"stage": "done", "size": 5, "created": old,
                                  "finished": old}
    old_dir = ma._test_root / "yt" / "old123456789"
    old_dir.mkdir(parents=True)
    (old_dir / "clip.wav").write_bytes(b"old")
    ma.ingests["live12345678"] = {"stage": "downloading", "size": 0, "created": old}
    live_dir = ma._test_root / "yt" / "live12345678"
    live_dir.mkdir(parents=True)
    (live_dir / "clip.wav").write_bytes(b"live")
    orphan_dir = ma._test_root / "yt" / "orphan123456"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "x.wav").write_bytes(b"x")
    os.utime(orphan_dir, (old, old))
    ma.jobs["deleted:oldjob"] = {"updated_at": old}
    ma.jobs["cancel:oldjob"] = {"updated_at": old}
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "1")
    removed = ma._cleanup_expired(now=now)
    assert removed["ingests"] == 1
    assert "old123456789" not in ma.ingests and "live12345678" in ma.ingests
    assert not old_dir.exists() and live_dir.exists() and not orphan_dir.exists()
    assert "deleted:oldjob" not in ma.jobs and "cancel:oldjob" not in ma.jobs


def test_upload_deleted_batch_mid_upload_is_not_resurrected(ma, monkeypatch):
    client = _client(ma)
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]

    def probe(path):
        ma.batches.pop(b, None)
        return 1.0

    monkeypatch.setattr(ma, "_probe_duration_file", probe)
    r = client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    assert r.status_code == 404
    assert b not in ma.batches
    assert not (ma._test_root / "batches" / b).exists()


def test_ingest_deleted_batch_mid_move_is_not_resurrected(ma, monkeypatch):
    client = _client(ma)
    b = client.post("/batch?filename=clip.wav", headers=AUTH).json()["batch"]
    yt_dir = ma._test_root / "yt" / "ing9"
    yt_dir.mkdir(parents=True)
    src = yt_dir / "clip.wav"
    src.write_bytes(b"youtube-bytes")
    ma.ingests["ing9"] = {"stage": "done", "path": str(src), "size": 13,
                          "duration": 1.0, "created": time.time(),
                          "finished": time.time()}
    orig_move = ma.shutil.move

    def move(s, d):
        ma.batches.pop(b, None)
        return orig_move(s, d)

    monkeypatch.setattr(ma.shutil, "move", move)
    r = client.post(f"/batch/{b}/ingest?index=0", json={"ingest": "ing9"}, headers=AUTH)
    assert r.status_code == 404
    assert b not in ma.batches
    assert ma.ingests["ing9"]["stage"] == "done"


def test_batch_callback_failure_retries_on_terminal_get(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    monkeypatch.setenv("REUSE_ALLOW_LOOPBACK_CALLBACKS", "1")
    monkeypatch.setenv("REUSE_CALLBACK_RETRY_S", "0")
    srv = _CallbackServer(statuses=[500, 500, 200])
    try:
        client = _client(ma)
        b = client.post(f"/batch?filename=a.wav&callback_url={srv.url}",
                        headers=AUTH).json()["batch"]
        client.post(f"/batch/{b}/upload?index=0", content=b"a", headers=AUTH)
        client.post(f"/batch/{b}/start", headers=AUTH)
        ma._run_web_batch(lambda amp: amp, b, process=StubProcess(payload=b"OUT"),
                          root=str(ma._test_root))
        assert len(srv.requests) == 2
        assert ma.batches[b]["callback_sent"] is False
        assert ma.batches[b]["callback_ok"] is False
        r = client.get(f"/batch/{b}", headers=AUTH)
        assert r.status_code == 200
        assert ma.batches[b]["callback_sent"] is True
        assert len(srv.requests) == 3
    finally:
        srv.close()


# ---------------------------------------------------------------- re-audit regressions
def test_callback_delivery_refuses_dns_rebinding_to_loopback(ma, monkeypatch):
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
        res = ma._deliver_callback(f"http://rebind.example:{port}/hook", {"x": 1},
                                   timeout=0.5, retries=0)
        assert res["ok"] is False and res["attempts"] == 1
        assert srv.requests == []
        assert len(calls) == 1  # validation resolved once; the connection used that IP
    finally:
        srv.close()


def test_callback_delivery_pins_validated_ip_and_preserves_host(ma, monkeypatch):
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
        res = ma._deliver_callback(f"http://public.example:{port}/hook?x=1", {"x": 1},
                                   timeout=2.0, retries=0)
        assert res == {"ok": True, "status": 200, "attempts": 1, "error": ""}
        assert len(calls) == 1
        assert len(srv.requests) == 1
        assert srv.requests[0]["path"] == "/hook?x=1"
        assert srv.requests[0]["headers"]["Host"] == f"public.example:{port}"
    finally:
        srv.close()


def test_callback_delivery_supports_ipv6_loopback(ma, monkeypatch):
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
        res = ma._deliver_callback(f"http://[::1]:{port}/hook", {"x": 1},
                                   timeout=2.0, retries=0)
        assert res["ok"] is True and res["status"] == 200
        assert requests == ["/hook"]
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


class _SlowGetDict(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.got = threading.Event()
        self.release = threading.Event()
        self.armed_key = None

    def get(self, key, default=None):
        value = super().get(key, default)
        if self.armed_key is not None and key == self.armed_key:
            self.armed_key = None
            self.got.set()
            self.release.wait(5)
        return value


def test_callback_claim_does_not_resurrect_deleted_job(ma, monkeypatch):
    store = _SlowGetDict()
    job_id = "a" * 16
    store[job_id] = {"stage": "done", "fmt": "flac", "size": 1,
                     "created": time.time(), "updated_at": time.time(),
                     "finished": time.time(), "callback_url": "http://example.com/hook"}
    store.armed_key = job_id
    monkeypatch.setattr(ma, "jobs", store)
    delivered = []
    monkeypatch.setattr(ma, "_deliver_callback",
                        lambda *a, **k: delivered.append(a) or {
                            "ok": True, "status": 200, "attempts": 1, "error": ""})
    result = {}

    def run():
        result["value"] = ma._maybe_callback_job(job_id)

    thread = threading.Thread(target=run)
    thread.start()
    assert store.got.wait(5)
    # simulate a delete from another container while the get is in flight
    store["deleted:" + job_id] = {"updated_at": round(time.time())}
    store.pop(job_id, None)
    store.release.set()
    thread.join(10)
    assert result["value"] is None
    assert job_id not in store
    assert delivered == []


def test_callback_finish_does_not_resurrect_deleted_job(ma):
    store = _SlowGetDict()
    job_id = "b" * 16
    store[job_id] = {"stage": "done", "fmt": "flac", "size": 1,
                     "created": time.time(), "updated_at": time.time(),
                     "finished": time.time(), "callback_url": "http://example.com/hook"}
    store.armed_key = job_id
    thread = threading.Thread(
        target=ma._finish_callback,
        args=(store, job_id, {"ok": True, "status": 200, "attempts": 1, "error": ""},
              time.time()))
    thread.start()
    assert store.got.wait(5)
    store["deleted:" + job_id] = {"updated_at": round(time.time())}
    store.pop(job_id, None)
    store.release.set()
    thread.join(10)
    assert job_id not in store
    assert "callback_sent" not in store["deleted:" + job_id]


def test_batch_settle_does_not_resurrect_deleted_batch(ma, monkeypatch):
    store = _SlowGetDict()
    batch_id = "c" * 12
    store[batch_id] = {"stage": "running", "created": time.time(),
                       "started": time.time(),
                       "files": [{"name": "a.wav", "status": "running"}]}
    store.armed_key = batch_id
    monkeypatch.setattr(ma, "batches", store)
    result = {}

    def run():
        result["value"] = ma._settle_web_batch(batch_id, False)

    thread = threading.Thread(target=run)
    thread.start()
    assert store.got.wait(5)
    store["deleted:" + batch_id] = {"updated_at": round(time.time())}
    store.pop(batch_id, None)
    store.release.set()
    thread.join(10)
    assert result["value"] is None
    assert batch_id not in store


def test_yt_progress_does_not_resurrect_deleted_ingest(ma, monkeypatch):
    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None, cancelled=None):
        ma.ingests["deleted:" + ingest_id] = {"updated_at": round(time.time())}
        ma.ingests.pop(ingest_id, None)
        on_progress(0.5)
        path = Path(dest) / "clip.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 10)
        return path

    _fake_yt(monkeypatch, ma, download=fake_download)
    client = _client(ma)
    ingest_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                            headers=AUTH).json()["ingest"]
    ma._run_yt_fetch(ingest_id, "https://youtu.be/abc", root=str(ma._test_root))
    assert ingest_id not in ma.ingests
    assert "deleted:" + ingest_id in ma.ingests


def test_delete_terminal_job_batch_and_ingest_leave_tombstones(ma, monkeypatch):
    _fake_enhance(monkeypatch, ma)
    _fake_yt(monkeypatch, ma)

    class FakeYtFetch:
        def spawn(self, **kw):
            pass

    monkeypatch.setattr(ma, "yt_fetch", FakeYtFetch())
    client = _client(ma)
    job_id = "d" * 16
    ma.jobs[job_id] = {"stage": "done", "fmt": "flac", "size": 1,
                       "updated_at": time.time()}
    assert client.delete(f"/jobs/{job_id}", headers=AUTH).json() == {"deleted": True}
    assert "deleted:" + job_id in ma.jobs
    batch_id = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    assert client.delete(f"/batch/{batch_id}", headers=AUTH).json() == {"deleted": True}
    assert "deleted:" + batch_id in ma.batches
    ingest_id = client.post("/youtube/download", json={"url": "https://youtu.be/abc"},
                            headers=AUTH).json()["ingest"]
    assert client.delete(f"/youtube/download/{ingest_id}", headers=AUTH).json() == {
        "cancelled": True}
    assert "deleted:" + ingest_id in ma.ingests


def test_run_web_batch_deleted_mid_run_is_not_resurrected(ma):
    client = _client(ma)
    b = client.post("/batch?filename=a.wav", headers=AUTH).json()["batch"]
    client.post(f"/batch/{b}/upload?index=0", content=b"audio", headers=AUTH)
    client.post(f"/batch/{b}/start", headers=AUTH)

    def process(enh, audio, suffix, sr, window, hop, silence_skip, report=None,
                out_fmt="flac", mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
        report("enhancing", progress=0.5)
        _client(ma).delete(f"/batch/{b}", headers=AUTH)
        report("enhancing", progress=0.6)
        Path(out_path).write_bytes(b"OUT")
        return out_path

    ma._run_web_batch(lambda amp: amp, b, process=process, root=str(ma._test_root))
    assert b not in ma.batches
    assert "deleted:" + b in ma.batches


def test_mb_label_never_rounds_small_caps_to_zero(ma):
    assert ma._mb_label(1024) == "0.001"
    assert ma._mb_label(1048) == "0.001"
    assert ma._mb_label(10485) == "0.01"
    assert ma._mb_label(20971) == "0.02"
    assert ma._mb_label(1048576) == "1"
    assert ma._mb_label(1024 * 1048576) == "1024"


def test_result_ttl_cleanup_sweeps_stray_root_dirs(ma, monkeypatch):
    import os

    now = time.time()
    old = now - 2 * 3600
    stray = ma._test_root / "stray-dir"
    stray.mkdir()
    (stray / "x.bin").write_bytes(b"x")
    os.utime(stray, (old, old))
    recent = ma._test_root / "recent-dir"
    recent.mkdir()
    (recent / "y.bin").write_bytes(b"y")
    monkeypatch.setenv("REUSE_RESULT_TTL_HOURS", "1")
    removed = ma._cleanup_expired(now=now)
    assert not stray.exists()
    assert recent.exists()
    assert removed["files"] >= 1
