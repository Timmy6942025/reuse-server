"""Deployed web console (modal_app.py::_web_api): auth, persistence, batch, YouTube.

Everything runs against plain dicts and a temp directory standing in for the
Modal Dicts and the /results volume, so no request reaches Modal or a GPU.
"""
import importlib
import json
import sys
import time
import types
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

    def fake_download(url, dest, quality="audio", on_progress=None, register=None, info=None):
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
