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
