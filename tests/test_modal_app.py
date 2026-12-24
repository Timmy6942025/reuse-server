"""modal_app.py without a GPU: only the parts that run outside a container.

Importing it builds the Modal app definition but launches nothing; the
`jobs` Dict and `results` Volume are lazy proxies, so tests swap them for
plain objects.
"""
import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("modal")
pytest.importorskip("reuse_core")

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

    class FakeVolume:
        def reload(self):
            pass

        def commit(self):
            pass

    results_root = tmp_path / "results"
    results_root.mkdir()
    mod.jobs = {}
    mod.batches = {}
    mod.ingests = {}
    mod.results = FakeVolume()
    mod.RESULTS_ROOT = str(results_root)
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
    client = TestClient(ma._web_api(token="test-token"))
    auth = {"X-Reuse-Token": "test-token"}

    r = client.post("/enhance", content=b"fake audio", params={"filename": "a.wav"},
                    headers=auth)
    assert r.status_code == 200
    job_id = r.json()["job"]
    assert store[job_id]["stage"] == "submitted"

    assert client.get(f"/jobs/{job_id}", headers=auth).json()["stage"] == "submitted"
    assert client.get("/jobs/nope", headers=auth).json() == {"stage": "unknown"}
    assert client.get(f"/jobs/{job_id}/result", headers=auth).status_code == 409   # not finished
    assert client.get("/jobs/nope/result", headers=auth).status_code == 404        # not just "not finished"

    assert client.post(f"/jobs/{job_id}/cancel", headers=auth).json() == {"cancelled": True}
    assert "cancel:" + job_id in store


def test_web_api_marks_an_expired_job_dead(ma, monkeypatch):
    from fastapi.testclient import TestClient

    store = {"j1": {"stage": "enhancing", "deadline": 1, "updated_at": 0}}
    monkeypatch.setattr(ma, "jobs", store)
    st = TestClient(ma._web_api(token="test-token")).get(
        "/jobs/j1", headers={"X-Reuse-Token": "test-token"}).json()
    assert st["stage"] == "error"
    assert "expired" in st["message"]  # never "running" forever


# ------------------------------------------------------- batch transport
class FakeEnhanceSelf:
    """What run_batch needs from the Modal class instance: the shared enhancer."""

    def _enh(self, amp):
        return ("enh", amp)


def _raw_run_batch(mod):
    """The plain generator body behind the @modal.method wrapper."""
    fn = mod.Enhance._get_partial_functions()["run_batch"]._get_raw_f()
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


class StubProcess:
    """Stand-in for process_audio: writes `payload` to out_path like the real one."""

    def __init__(self, payload=b"", fail=None, delay=0.0, report_first=True):
        self.payload = payload
        self.fail = fail
        self.delay = delay
        self.report_first = report_first
        self.calls = []
        self.cancelled = False

    def __call__(self, enh, audio, suffix, sr, window, hop, silence_skip, report=None,
                 out_fmt="flac", mono=False, start=0.0, end=0.0, out_path=None, cancel=None):
        self.calls.append({"audio": audio, "suffix": suffix, "out_path": out_path,
                           "out_fmt": out_fmt, "enh": enh})
        if callable(self.fail):
            self.fail(cancel)
            return out_path
        if report and self.report_first:
            report("enhancing", duration=1.0, progress=0.0)
        if self.delay:
            time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        Path(out_path).write_bytes(self.payload)
        return out_path


def _run_events(mod, items, process, **kw):
    kw.setdefault("sr", 48000)
    kw.setdefault("window", 0.0)
    kw.setdefault("hop", 0.0)
    return [e for e in mod._batch_events(lambda amp: ("enh", amp), items, process=process, **kw)]


def _events(stream):
    return [json.loads(e) for e in stream if not isinstance(e, tuple)]


def _chunked(stream):
    return [e for e in stream if isinstance(e, tuple)]


def test_chunks_split_bytes_into_a_known_number_of_pieces(ma, monkeypatch):
    monkeypatch.setattr(ma, "CHUNK", 4)
    assert list(ma._chunks(b"abcdefgh")) == [(0, 2, b"abcd"), (1, 2, b"efgh")]
    assert list(ma._chunks(b"abc")) == [(0, 1, b"abc")]
    # an empty result is still one (empty) chunk: the client writes an empty part
    # and reports the failure rather than hanging on a missing chunk
    assert list(ma._chunks(b"")) == [(0, 1, b"")]


def test_file_chunks_stream_from_disk_with_the_same_tuple_shape(ma, tmp_path, monkeypatch):
    monkeypatch.setattr(ma, "CHUNK", 4)
    f = tmp_path / "r.flac"
    f.write_bytes(b"abcdefghij")
    pieces = list(ma._file_chunks(str(f)))
    assert [(i, t) for i, t, _ in pieces] == [(0, 3), (1, 3), (2, 3)]
    assert b"".join(d for _, _, d in pieces) == b"abcdefghij"


def test_batch_streams_progress_done_and_chunks_in_order(ma, monkeypatch):
    monkeypatch.setattr(ma, "CHUNK", 4)
    stub = StubProcess(payload=b"abcdefgh")
    stream = _run_events(ma, [("a.wav", ".wav", b"one"), ("b.wav", ".wav", b"two")], stub)

    events = _events(stream)
    assert [e["stage"] for e in events] == ["enhancing", "done", "enhancing", "done"]
    assert [e["file"] for e in events] == ["a.wav", "a.wav", "b.wav", "b.wav"]
    assert [e["index"] for e in events] == [0, 0, 1, 1]
    assert all(e["files"] == 2 for e in events)

    done = events[1]
    assert done["size"] == 8 and done["format"] == "flac"
    assert isinstance(done["gpu_s"], (int, float))

    chunks = _chunked(stream)
    assert [c[1] for c in chunks] == ["a.wav"] * 2 + ["b.wav"] * 2
    assert b"".join(c[4] for c in chunks) == b"abcdefgh" * 2


def test_batch_reads_chunks_back_from_the_encoders_file(ma, monkeypatch):
    """Results stream from disk, so the stub's payload is never held in RAM."""
    monkeypatch.setattr(ma, "CHUNK", 3)
    stub = StubProcess(payload=b"0123456789")
    stream = _run_events(ma, [("x.flac", ".flac", b"audio")], stub)
    assert b"".join(c[4] for c in _chunked(stream)) == b"0123456789"
    assert stub.calls[0]["out_path"].endswith("file_0.flac")


def test_one_failing_file_does_not_stop_the_next(ma, monkeypatch):
    def fail_on_first(audio):
        return ValueError("decoder exploded") if audio == b"bad" else None

    class Stub(StubProcess):
        def __call__(self, *a, **kw):
            self.calls.append(kw)
            err = fail_on_first(a[1])
            if err:
                raise err
            Path(kw["out_path"]).write_bytes(b"ok")
            return kw["out_path"]

    stub = Stub()
    stream = _run_events(ma, [("bad.wav", ".wav", b"bad"), ("good.wav", ".wav", b"fine")], stub)
    events = _events(stream)
    assert [e["stage"] for e in events] == ["error", "done"]

    err = events[0]
    assert err["file"] == "bad.wav" and err["index"] == 0 and err["files"] == 2
    assert err["type"] == "ValueError"
    assert "decoder exploded" in err["message"]
    assert isinstance(err["elapsed"], (int, float))
    assert b"".join(c[4] for c in _chunked(stream)) == b"ok"


def test_a_non_exception_error_still_becomes_an_error_event(ma):
    class Boom(BaseException):
        pass

    stub = StubProcess(fail=Boom("kernel died"), report_first=False)
    events = _events(_run_events(ma, [("a.wav", ".wav", b"x")], stub))
    assert [e["stage"] for e in events] == ["error"]
    assert events[0]["type"] == "Boom"
    assert "kernel died" in events[0]["message"]


def test_a_zero_byte_encode_is_an_error_not_a_chunk(ma):
    stub = StubProcess(payload=b"", report_first=False)
    stream = _run_events(ma, [("a.wav", ".wav", b"x")], stub)
    events = _events(stream)
    assert [e["stage"] for e in events] == ["error"]
    assert "no output" in events[0]["message"]
    assert _chunked(stream) == []


def test_error_messages_keep_more_than_300_characters(ma):
    stub = StubProcess(fail=RuntimeError("e" * 900), report_first=False)
    events = _events(_run_events(ma, [("a.wav", ".wav", b"x")], stub))
    assert len(events[0]["message"]) > 300


def test_index_offset_and_files_total_report_a_shards_place(ma):
    stub = StubProcess(payload=b"z")
    events = _events(_run_events(ma, [("a.wav", ".wav", b"x")], stub,
                                 index_offset=5, files_total=20))
    assert {e["index"] for e in events} == {5}
    assert {e["files"] for e in events} == {20}


def test_consumed_items_are_released(ma):
    items = [("a.wav", ".wav", b"x"), ("b.wav", ".wav", b"y")]
    stub = StubProcess(payload=b"z")
    for _ in _run_events(ma, items, stub):
        pass
    assert items == [None, None]  # a group's payload does not stay resident


def test_cancel_stops_the_worker_when_the_client_disconnects(ma):
    seen = {}

    def wait_for_cancel(cancel):
        while True:
            if cancel is not None and cancel.is_set():
                seen["cancelled"] = True
                raise RuntimeError("cancelled")
            time.sleep(0.005)

    stub = StubProcess(fail=wait_for_cancel)
    stream = ma._batch_events(lambda amp: amp, [("a.wav", ".wav", b"x")], 48000, 0.0, 0.0,
                              process=stub)
    next(stream)  # nothing yet: the worker is still running
    stream.close()  # client vanished
    assert seen.get("cancelled") is True


def test_a_quiet_worker_emits_a_heartbeat(ma):
    stub = StubProcess(payload=b"z", delay=0.3, report_first=False)
    stream = ma._batch_events(lambda amp: amp, [("a.wav", ".wav", b"x")], 48000, 0.0, 0.0,
                              process=stub, stall_s=0.05)
    stages = [json.loads(e)["stage"] for e in stream if not isinstance(e, tuple)]
    assert "waiting" in stages
    assert stages[-1] == "done"  # the heartbeat precedes the completion, never replaces it


def test_run_batch_method_delegates_to_the_batch_generator(ma):
    """The @modal.method wrapper is a thin pass-through, so the tests above cover it."""
    stub = StubProcess(payload=b"hi")
    ma.process_audio = stub  # _batch_events resolves the module global at call time
    try:
        out = list(_raw_run_batch(ma)(FakeEnhanceSelf(), [("a.wav", ".wav", b"x")],
                                      sr=48000, window=0.0, hop=0.0))
    finally:
        del ma.process_audio
    stages = [json.loads(e)["stage"] for e in out if not isinstance(e, tuple)]
    assert stages == ["enhancing", "done"]
    assert out[-1] == ("chunk", "a.wav", 0, 1, b"hi")


def _raw_run_stream(mod):
    fn = mod.Enhance._get_partial_functions()["run_stream"]._get_raw_f()
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def test_run_stream_keeps_its_chunk_tuple_shape(ma, monkeypatch):
    monkeypatch.setattr(ma, "CHUNK", 3)
    stub = StubProcess(payload=b"abcdefg")
    ma.process_audio = stub
    try:
        out = list(_raw_run_stream(ma)(FakeEnhanceSelf(), audio=b"x", suffix=".wav", sr=48000,
                                       window=0.0, hop=0.0))
    finally:
        del ma.process_audio
    assert [json.loads(e)["stage"] for e in out if not isinstance(e, tuple)] == ["enhancing"]
    chunks = [e for e in out if isinstance(e, tuple)]
    assert [c[:3] for c in chunks] == [("chunk", 0, 3), ("chunk", 1, 3), ("chunk", 2, 3)]
    assert b"".join(c[3] for c in chunks) == b"abcdefg"
    assert stub.calls[0]["out_path"]  # streamed from the encoder's file, not from RAM


def test_run_stream_reports_an_empty_encode_as_an_error(ma):
    stub = StubProcess(payload=b"", report_first=False)
    ma.process_audio = stub
    try:
        out = list(_raw_run_stream(ma)(FakeEnhanceSelf(), audio=b"x", suffix=".wav", sr=48000,
                                       window=0.0, hop=0.0))
    finally:
        del ma.process_audio
    assert [e for e in out if isinstance(e, tuple)] == []
    err = json.loads(out[0])
    assert err["stage"] == "error" and "no output" in err["message"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                    reason="ffmpeg/ffprobe not installed")
def test_batch_end_to_end_with_the_real_pipeline(ma, tmp_path, monkeypatch):
    """The encoder's file, the chunk stream and the done event agree - for real."""
    import wave

    import numpy as np

    monkeypatch.setattr(ma, "CHUNK", 4096)  # several chunks per small result

    def make(name, seconds=1.0):
        path = tmp_path / name
        x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(16000 * seconds)) / 16000)).astype(np.float32)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(np.repeat(np.clip(np.round(x * 32767), -32768, 32767)
                                    .astype("<i2")[:, None], 2, axis=1).tobytes())
        return path

    class Passthrough:
        def __call__(self, wav, sr):
            return wav

    items = [(f"{n}.wav", ".wav", make(f"{n}.wav").read_bytes()) for n in "ab"]
    stream = list(ma._batch_events(lambda amp: Passthrough(), items, 16000, 0.5, 0.25,
                                   out_fmt="flac"))
    events = [json.loads(e) for e in stream if not isinstance(e, tuple)]
    chunks = [e for e in stream if isinstance(e, tuple)]

    done = [e for e in events if e["stage"] == "done"]
    assert [d["file"] for d in done] == ["a.wav", "b.wav"]
    for name, d in zip("ab", done):
        data = b"".join(c[4] for c in chunks if c[1] == f"{name}.wav")
        assert len(data) == d["size"]
        assert data[:4] == b"fLaC"
