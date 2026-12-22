"""modal_app.py without a GPU: only the parts that run outside a container.

Importing it builds the Modal app definition but launches nothing; the
`jobs` Dict and `results` Volume are lazy proxies, so tests swap them for
plain objects.
"""
import importlib
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("modal")
pytest.importorskip("reusemac")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def ma(tmp_path, monkeypatch):
    """A freshly imported modal_app whose weight lookup stays offline."""
    wd = tmp_path / "weights"
    wd.mkdir()
    (wd / "model.safetensors").write_bytes(b"")
    (wd / "config.json").write_text("{}")
    monkeypatch.setenv("REUSE_CACHE", str(tmp_path))
    sys.modules.pop("modal_app", None)
    mod = importlib.import_module("modal_app")
    yield mod
    sys.modules.pop("modal_app", None)


def test_gc_expires_only_old_jobs(ma, monkeypatch):
    now = time.time()
    store = {"old": {"updated_at": now - 8 * 24 * 3600},   # a week old
             "fresh": {"updated_at": now}}

    class FakeResults:
        def reload(self):
            raise RuntimeError("no volume here")  # the file pass must not break gc

    monkeypatch.setattr(ma, "jobs", store)
    monkeypatch.setattr(ma, "results", FakeResults())

    ma._gc()

    assert "old" not in store      # expired
    assert "fresh" in store       # untouched


def test_gc_treats_a_missing_timestamp_as_old(ma, monkeypatch):
    store = {"a": {"updated_at": time.time()}, "b": {}}
    monkeypatch.setattr(ma, "jobs", store)
    ma._gc()
    assert set(store) == {"a"}  # every job record carries updated_at; a bare one is stale


# ---------------------------------------------------------------- web API
def test_web_api_job_lifecycle(ma, monkeypatch):
    from fastapi.testclient import TestClient

    store = {}
    monkeypatch.setattr(ma, "jobs", store)

    class FakeCall:
        def spawn(self, **kw):
            store[kw["job_id"]] = {"stage": "submitted", "updated_at": 0}

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run(self):
            return FakeCall()

    monkeypatch.setattr(ma, "Enhance", FakeEnhance)
    client = TestClient(ma._web_api())

    r = client.post("/enhance", content=b"fake audio", params={"filename": "a.wav"})
    assert r.status_code == 200
    job_id = r.json()["job"]
    assert store[job_id]["stage"] == "submitted"

    assert client.get(f"/jobs/{job_id}").json()["stage"] == "submitted"
    assert client.get("/jobs/nope").json() == {"stage": "unknown"}
    assert client.get(f"/jobs/{job_id}/result").status_code == 409   # not finished
    assert client.get("/jobs/nope/result").status_code == 404        # not just "not finished"

    assert client.post(f"/jobs/{job_id}/cancel").json() == {"cancelled": True}
    assert "cancel:" + job_id in store


def test_web_api_marks_an_expired_job_dead(ma, monkeypatch):
    from fastapi.testclient import TestClient

    store = {"j1": {"stage": "enhancing", "deadline": 1, "updated_at": 0}}
    monkeypatch.setattr(ma, "jobs", store)
    st = TestClient(ma._web_api()).get("/jobs/j1").json()
    assert st["stage"] == "error"
    assert "expired" in st["message"]  # never "running" forever
