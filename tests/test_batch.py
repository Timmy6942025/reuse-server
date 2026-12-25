"""Batch-mode tests: manifest, resume, naming, locking, retry and failure recording.

Nothing here reaches Modal: `modal_app` is replaced by a scriptable stand-in, so
every transport path (run_batch, run_stream) can be made to fail, truncate or
hang without a GPU.
"""
import argparse
import base64
import contextlib
import json
import os
import re
import shutil
import socket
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


def _wav(path: Path, seconds: float = 1.0) -> Path:
    raw = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(44100 * seconds)) / 44100)).astype(np.float32)
    tmp = path.with_suffix(".raw")
    raw.tofile(tmp)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", "1", "-ar", "44100",
                    "-i", str(tmp), str(path)], check=True)
    tmp.unlink()
    return path


def _args(**kw):
    base = dict(amp="bf16", mono=False, start=0.0, end=0.0, no_silence_skip=False)
    base.update(kw)
    return argparse.Namespace(**base)


def _payload(tmp_path: Path, name: str = "x.flac") -> bytes:
    out = tmp_path / name
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(out)], check=True)
    return out.read_bytes()


def _video(path: Path, video_s: float = 1.0, audio_s: float = 1.0) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", f"testsrc=duration={video_s}:size=64x64:rate=5",
                    "-f", "lavfi", "-i", f"sine=duration={audio_s}",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
                   check=True)
    return path


def _folder(tmp_path: Path, *names: str, seconds: float = 1.0) -> Path:
    folder = tmp_path / "in"
    folder.mkdir(exist_ok=True)
    for name in names:
        _wav(folder / name, seconds)
    return folder


def _backend(monkeypatch, payload: bytes, accepts_cancel: bool = False,
             accepts_stream: bool = False):
    """A `modal_app` stand-in whose every entry point a test can script."""

    class Handle:
        def __init__(self, data):
            self.data = data

        def get(self):
            return self.data

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            backend.options.append(k)
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        @property
        def run_stream(self):
            return self

        @property
        def run_sync(self):
            return self

        def _remote_gen(self, *a, **kw):
            if "items" in kw:  # the batch path
                backend.batch_calls.append(kw)
                return iter(backend.batch(kw))
            backend.stream_calls.append((a, kw))  # parallel / retry pass
            if backend.stream_with_audio is not None:
                return iter(backend.stream_with_audio(a, kw))
            return iter(backend.stream(kw))

        if accepts_cancel and accepts_stream:
            def remote_gen(self, *a, cancel=None, stream=False, **kw):
                if stream:
                    kw["stream"] = True
                if "items" not in kw:
                    kw = {**kw, "cancel": cancel}
                return self._remote_gen(*a, **kw)
        elif accepts_cancel:
            def remote_gen(self, *a, cancel=None, **kw):
                if "items" not in kw:
                    kw = {**kw, "cancel": cancel}
                return self._remote_gen(*a, **kw)
        elif accepts_stream:
            def remote_gen(self, *a, stream=False, **kw):
                if stream:
                    kw["stream"] = True
                return self._remote_gen(*a, **kw)
        else:
            def remote_gen(self, *a, **kw):
                return self._remote_gen(*a, **kw)

        def spawn(self, data, suffix, **kw):
            backend.sync_calls.append((data, suffix, kw))
            return backend.sync(data, suffix, kw)

    backend = types.SimpleNamespace(batch_calls=[], stream_calls=[], sync_calls=[], options=[],
                                    stream_with_audio=None)
    backend.batch = lambda kw: []
    backend.stream = lambda kw: [("chunk", 0, 1, payload)]
    backend.sync = lambda data, suffix, kw: Handle(payload)
    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: contextlib.nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    return backend


def _json(capsys) -> dict:
    return json.loads(capsys.readouterr().out)


def _parts(out: Path) -> list[Path]:
    return list(out.rglob("*.part*"))


# ---------------------------------------------------------------- manifest
def test_manifest_round_trip(tmp_path):
    man = cli._load_manifest(tmp_path)  # missing file -> empty
    assert man["files"] == {}
    man["files"]["x"] = {"status": "done"}
    cli._save_manifest(tmp_path, man)
    assert cli._load_manifest(tmp_path)["files"]["x"]["status"] == "done"


def test_corrupt_manifest_is_kept_aside(tmp_path, capsys):
    (tmp_path / cli.MANIFEST).write_text("not json")
    assert cli._load_manifest(tmp_path)["files"] == {}  # empty, no crash
    assert (tmp_path / (cli.MANIFEST + ".bad")).read_text() == "not json"  # never lost
    assert "unreadable" in capsys.readouterr().err


def test_manifest_keys_are_resolved_and_unprovable_entries_kept(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    live = tmp_path / "live.wav"
    live.write_bytes(b"x")
    dead = tmp_path / "gone.wav"
    cli._save_manifest(out, {"version": 1, "files": {
        str(live): {"input": str(live), "status": "done"},       # legacy key, same file
        str(dead): {"input": str(dead), "status": "done"},       # input is gone
        "stale.wav": {"input": "stale.wav"},                     # relative legacy key
    }})

    writer = cli._ManifestWriter(out, {live: "live.enhanced.flac"}, "sh")
    assert writer.entry(live)["status"] == "done"  # legacy key still readable
    writer.done(live, out_size=5)
    writer.flush()

    man = cli._load_manifest(out)["files"]
    assert str(dead) not in man  # the input is gone: pruned
    assert "stale.wav" in man    # a relative legacy key cannot be judged, so it is kept
    assert man[str(live.resolve())]["out_size"] == 5
    assert man[str(live.resolve())]["output"] == "live.enhanced.flac"


def test_manifest_drops_entries_whose_output_name_changed(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    cli._save_manifest(out, {"version": 1, "files": {str(f.resolve()): {
        "input": str(f), "output": "sub/a.enhanced.flac", "status": "done"}}})  # --preserve-tree

    writer = cli._ManifestWriter(out, {f: "a.enhanced.flac"}, "sh")  # now a flat run
    writer.flush()
    assert cli._load_manifest(out)["files"] == {}  # the stale name cannot be trusted


def test_manifest_flushes_at_boundaries_not_per_file(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    files = []
    for i in range(5):
        f = tmp_path / f"f{i}.wav"
        f.write_bytes(b"x")
        files.append(f)
    writer = cli._ManifestWriter(out, cli._batch_names(files, "flac"), "sh")
    for f in files:
        writer.done(f)
    assert not (out / cli.MANIFEST).exists()  # ten files do not cost ten rewrites
    writer.flush()
    assert len(cli._load_manifest(out)["files"]) == 5


def test_manifest_flush_merges_a_concurrent_write(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    mine, theirs = tmp_path / "a.wav", tmp_path / "b.wav"
    for f in (mine, theirs):
        f.write_bytes(b"x")
    writer = cli._ManifestWriter(out, {}, "sh")
    writer.done(mine)
    cli._save_manifest(out, {"version": 1, "files": {
        str(theirs.resolve()): {"input": str(theirs), "status": "done"}}})
    writer.flush()
    man = cli._load_manifest(out)["files"]
    assert {str(mine.resolve()), str(theirs.resolve())} <= set(man)


def test_settings_hash_tracks_every_input():
    a = _args()
    base = cli._settings_hash({"sr": 48000, "window": 0.0, "hop": 0.0}, a, "flac")
    assert base == cli._settings_hash({"sr": 48000, "window": 0.0, "hop": 0.0}, _args(), "flac")
    for changed in (_args(amp="none"), _args(mono=True), _args(start=1.0),
                    _args(no_silence_skip=True)):
        assert cli._settings_hash({"sr": 48000, "window": 0.0, "hop": 0.0}, changed, "flac") != base
    assert cli._settings_hash({"sr": 32000, "window": 0.0, "hop": 0.0}, a, "flac") != base
    assert cli._settings_hash({"sr": 48000, "window": 24.0, "hop": 12.0}, a, "flac") != base
    assert cli._settings_hash({"sr": 48000, "window": 0.0, "hop": 0.0}, a, "mp3") != base


def test_settings_hash_tracks_the_build(monkeypatch):
    cfg = {"sr": 48000, "window": 0.0, "hop": 0.0}
    before = cli._settings_hash(cfg, _args(), "flac")
    monkeypatch.setattr(cli, "_pipeline_version", lambda: "9.9.9+deadbee")
    assert cli._settings_hash(cfg, _args(), "flac") != before  # an upgrade re-runs


# ---------------------------------------------------------------- resume
def test_skip_existing_trusts_only_a_matching_manifest(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    f = folder / "a.wav"
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: calls.append(a) or 0)
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, _args(), "flac")

    def write_manifest(settings, **over):
        st = f.stat()
        entry = {"status": "done", "settings": settings, "size": st.st_size,
                 "mtime": int(st.st_mtime), "output": "a.enhanced.flac"}
        entry.update(over)
        cli._save_manifest(out, {"version": 1, "files": {str(f): entry}})

    write_manifest(sh)
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"]) == 0
    assert calls == []  # current result: skipped

    write_manifest("stale-hash")  # made with other settings
    cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"])
    assert len(calls) == 1  # must re-run


def test_skip_existing_ignores_a_short_output(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    f = folder / "a.wav"
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"x" * 3)
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: calls.append(a) or 0)
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, _args(), "flac")
    st = f.stat()
    cli._save_manifest(out, {"version": 1, "files": {str(f): {
        "status": "done", "settings": sh, "size": st.st_size, "mtime": int(st.st_mtime),
        "output": "a.enhanced.flac", "out_size": 99}}})

    cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"])
    assert len(calls) == 1  # a result shorter than recorded is not "finished"


def test_batch_records_a_finished_file_with_its_output_size(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    _backend(monkeypatch, payload)

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    entry = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert entry["out_size"] == len(payload)


# ---------------------------------------------------------------- completeness
def test_a_truncated_stream_is_retried_then_saved(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    name = str(folder / "a.wav")
    backend.batch = lambda kw: [("chunk", name, 0, 2, payload[:100])]  # 1 of 2 chunks

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    assert len(backend.stream_calls) == 1  # the retry pass finished the file
    assert (out / "a.enhanced.flac").read_bytes() == payload
    data = _json(capsys)
    assert data["done"] == 1 and data["failed"] == 0 and data["retried"] == 1
    assert not _parts(out)


def test_a_truncated_stream_never_marks_the_file_done(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    name = str(folder / "a.wav")
    backend.batch = lambda kw: [("chunk", name, 0, 2, payload[:100])]
    backend.stream = lambda kw: [("chunk", 0, 2, payload[:100])]  # truncated again

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1
    entry = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert entry["status"] == "failed" and "incomplete" in entry["error"]
    assert not (out / "a.enhanced.flac").exists()
    assert _json(capsys)["failed"] == 1
    assert not _parts(out)


def test_a_stream_that_ends_early_fails_the_rest_of_its_group(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    first = str(folder / "a.wav")
    backend.batch = lambda kw: [("chunk", first, 0, 1, payload)]  # b.wav never arrives

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0  # b recovered by the retry pass
    man = cli._load_manifest(out)["files"]
    assert man[str((folder / "b.wav").resolve())]["status"] == "done"
    assert (out / "b.enhanced.flac").exists()
    assert _json(capsys)["retried"] == 1


def test_a_retry_that_returns_no_chunks_does_not_abandon_the_queue(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):
        raise RuntimeError("container died")

    backend.batch = batch
    calls = {"n": 0}

    def retry(kw):
        calls["n"] += 1
        if calls["n"] == 1:
            return [json.dumps({"stage": "enhancing", "duration": 1.0, "elapsed": 1.0})]
        return [("chunk", 0, 1, payload)]

    backend.stream = retry
    monkeypatch.setenv("REUSE_BATCH_MB", "0")  # one file per group

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1  # a stayed failed, b was recovered
    man = cli._load_manifest(out)["files"]
    assert man[str((folder / "a.wav").resolve())]["status"] == "failed"
    assert man[str((folder / "b.wav").resolve())]["status"] == "done"
    assert (out / "b.enhanced.flac").exists()
    data = _json(capsys)
    assert data["done"] == 1 and data["failed"] == 1


# ---------------------------------------------------------------- naming
def test_case_only_collisions_get_their_own_file(tmp_path, monkeypatch):
    a = tmp_path / "SetA"
    b = tmp_path / "SetB"
    a.mkdir()
    b.mkdir()
    _wav(a / "Episode.wav")
    _wav(b / "episode.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    _backend(monkeypatch, payload)

    assert cli.main(["enhance", str(a), str(b), "--out-dir", str(out)]) == 0
    assert (out / "Episode.enhanced.flac").exists()
    assert (out / "episode.enhanced-1.flac").exists()  # not the same file on any filesystem
    assert len(cli._load_manifest(out)["files"]) == 2


# ---------------------------------------------------------------- locking
def test_a_second_writer_is_refused(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / cli.LOCK).write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 2
    assert backend.batch_calls == []  # nothing was launched
    assert "another batch" in _json(capsys)["error"]


def test_a_dead_holders_lock_is_broken(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / cli.LOCK).write_text(json.dumps({"pid": 999999, "host": socket.gethostname()}))
    _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    assert not (out / cli.LOCK).exists()  # released at the end


def test_an_old_lock_is_broken(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    lock.write_text("")
    old = cli.time.time() - cli._LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0


# ---------------------------------------------------------------- retry policy
def test_a_local_write_error_is_not_retried(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    (out / "a.enhanced.flac").mkdir(parents=True)  # a folder squats on the output name
    backend = _backend(monkeypatch, _payload(tmp_path))
    name = str(folder / "a.wav")
    backend.batch = lambda kw: [("chunk", name, 0, 1, b"RIFF")]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1
    assert backend.stream_calls == []  # retrying a local error would only burn GPU time
    data = _json(capsys)
    assert "cannot write output" in data["failed_files"][name]


def test_a_save_error_in_parallel_mode_isolates_that_file(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "f0.wav", "f1.wav", "f2.wav")
    out = tmp_path / "out"
    (out / "f0.enhanced.flac").mkdir(parents=True)
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 1
    assert len(backend.stream_calls) == 3  # every file was still attempted
    assert backend.sync_calls == []  # parallel mode streams, never buffers a whole result
    assert (out / "f1.enhanced.flac").exists() and (out / "f2.enhanced.flac").exists()
    man = cli._load_manifest(out)["files"]
    assert man[str((folder / "f0.wav").resolve())]["status"] == "failed"
    data = _json(capsys)
    assert data["done"] == 2 and data["failed"] == 1 and data["containers"] == 3


def test_an_auth_error_stops_the_batch_without_a_retry(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    def batch(kw):
        raise RuntimeError("Workspace not found - invalid modal token")

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1
    assert "modal setup" in capsys.readouterr().err
    assert backend.stream_calls == []


def test_a_failed_group_is_retried_once(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "one.wav", "two.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):
        raise RuntimeError("container died")

    backend.batch = batch
    half = len(payload) // 2
    backend.stream = lambda kw: [("chunk", 0, 2, payload[:half]), ("chunk", 1, 2, payload[half:])]
    monkeypatch.setenv("REUSE_BATCH_MB", "0")

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out)])
    assert rc == 0  # both recovered by the retry pass
    assert len(backend.stream_calls) == 2
    man = cli._load_manifest(out)["files"]
    assert man[str((folder / "one.wav").resolve())]["status"] == "done"
    assert (out / "one.enhanced.flac").exists() and (out / "two.enhanced.flac").exists()


def test_a_crashed_group_does_not_abandon_the_batch(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "one.wav", "two.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    calls = {"n": 0}

    def batch(kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("container died")
        return [("chunk", name, 0, 1, payload) for name, _s, _d in kw["items"]]

    backend.batch = batch
    backend.stream = lambda kw: (_ for _ in ()).throw(AttributeError("no run_stream"))
    monkeypatch.setenv("REUSE_BATCH_MB", "0")  # one file per group

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out)])
    assert rc == 1  # one file failed, the batch went on
    man = cli._load_manifest(out)["files"]
    assert man[str((folder / "one.wav").resolve())]["status"] == "failed"
    assert "container died" in man[str((folder / "one.wav").resolve())]["error"]
    assert man[str((folder / "two.wav").resolve())]["status"] == "done"
    assert (out / "two.enhanced.flac").exists()


# ---------------------------------------------------------------- pre-flight
def test_an_impossible_crop_costs_no_container(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--start", "5", "--json"])
    assert rc == 2  # every file is unenhanceable: say so before spending anything
    assert backend.batch_calls == []
    data = _json(capsys)
    assert data["failed"] == 2 and "empty crop" in data["failed_files"].popitem()[1]


def test_a_mixed_crop_only_skips_the_impossible_files(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "long.wav", 4.0)
    _wav(folder / "short.wav", 1.0)
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--start", "2", "--json"])
    assert rc == 1
    assert len(backend.batch_calls) == 1
    data = _json(capsys)
    assert data["done"] == 1
    assert "empty crop" in data["failed_files"][str(folder / "short.wav")]


def test_a_too_long_output_name_fails_locally(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "ok.wav")
    _wav(folder / ("n" * 248 + ".wav"))  # fine as an input, not as .enhanced.flac
    backend_payload = _payload(tmp_path)
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))
    backend.batch = lambda kw: [("chunk", name, 0, 1, backend_payload) for name, _s, _d in kw["items"]]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1
    assert len(backend.batch_calls) == 1 and backend.stream_calls == []
    data = _json(capsys)
    assert any("too long" in err for err in data["failed_files"].values())


def test_all_inputs_inside_the_output_folder_is_reported(tmp_path, capsys):
    folder = _folder(tmp_path, "a.wav")
    rc = cli.main(["enhance", str(folder), "--out-dir", str(folder), "--json"])
    assert rc == 2
    assert "inside the output folder" in _json(capsys)["error"]


def test_previous_outputs_are_not_re_enhanced(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    _wav(folder / "a.enhanced.flac")  # a previous run's output
    previous = folder / "old"
    previous.mkdir()
    _wav(previous / "b.wav")
    (previous / cli.MANIFEST).write_text('{"version": 1, "files": {}}')
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    sent = [name for name, _s, _d in (backend.batch_calls[0]["items"])]
    assert sent == [str(folder / "a.wav")]
    assert "previous output" in capsys.readouterr().err


def test_reuse_batch_mb_rejects_nonsense(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    _backend(monkeypatch, _payload(tmp_path))
    monkeypatch.setenv("REUSE_BATCH_MB", "-5")

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 2
    assert "REUSE_BATCH_MB" in _json(capsys)["error"]


def test_reuse_batch_mb_accepts_a_fraction_and_warns_about_startups(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))
    monkeypatch.setenv("REUSE_BATCH_MB", "0.001")

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    assert len(backend.batch_calls) == 2  # one container per group, as asked
    assert "starts one container per file" in capsys.readouterr().err


def test_the_retry_pass_runs_inside_the_app_context(tmp_path, monkeypatch):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    state = {"in_app": False, "retry_in_app": None}

    class App:
        def run(self):
            class Ctx:
                def __enter__(self):
                    state["in_app"] = True

                def __exit__(self, *exc):
                    state["in_app"] = False
            return Ctx()

    sys.modules["modal_app"].app = App()

    def batch(kw):
        raise RuntimeError("container died")

    def retry(kw):
        state["retry_in_app"] = state["in_app"]  # a Modal call needs the app context
        return [("chunk", 0, 1, payload)]

    backend.batch, backend.stream = batch, retry
    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    assert state["retry_in_app"] is True


def test_gpu_seconds_are_per_file_not_cumulative(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):  # `elapsed` is cumulative for the call, as the server reports it
        for i, (name, _s, _d) in enumerate(kw["items"]):
            yield json.dumps({"stage": "enhancing", "file": name, "index": i, "files": 2,
                              "progress": 1.0, "processed": 1.0, "duration": 1.0,
                              "elapsed": 5.0 if i == 0 else 12.0})
            yield ("chunk", name, 0, 1, payload)

    backend.batch = batch
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"]) == 0
    assert _json(capsys)["gpu_seconds"] == 12.0  # 5 s + 7 s, not 5 s + 12 s


def test_done_event_gpu_seconds_win_over_elapsed(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    name = str(folder / "a.wav")

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": name, "index": 0, "files": 1,
                          "progress": 1.0, "processed": 1.0, "duration": 2.0, "elapsed": 20.0})
        yield json.dumps({"stage": "done", "file": name, "index": 0, "files": 1,
                          "duration": 2.0, "size": len(payload), "format": "flac", "gpu_s": 3.5})
        yield ("chunk", name, 0, 1, payload)

    backend.batch = batch
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"]) == 0
    data = _json(capsys)
    assert data["gpu_seconds"] == 3.5 and data["audio_seconds"] == 2.0


def test_manifest_flush_keeps_a_relative_legacy_input_path(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    cli._save_manifest(out, {"version": 1, "files": {str(f.resolve()): {
        "input": "in/a.wav",  # recorded relative to whatever cwd produced it
        "output": "a.enhanced.flac", "status": "done"}}})
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)  # a flush from another directory must not prune it

    writer = cli._ManifestWriter(out, {}, "sh")
    writer.flush()
    assert str(f.resolve()) in cli._load_manifest(out)["files"]


# ---------------------------------------------------------------- progress & json
def test_batch_json_reports_throughput_failures_and_cost(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    good = str(folder / "a.wav")

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": good, "index": 0, "files": 2,
                          "progress": 1.0, "processed": 30.0, "duration": 30.0,
                          "elapsed": 12.0})
        yield ("chunk", good, 0, 1, payload)
        yield json.dumps({"stage": "error", "file": str(folder / "b.wav"), "message": "boom"})

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 1
    data = _json(capsys)
    assert data["done"] == 1 and data["failed"] == 1
    assert data["audio_seconds"] == 30.0 and data["gpu_seconds"] == 12.0
    assert data["throughput"] > 0
    assert data["failed_files"] == {str(folder / "b.wav"): "boom"}
    assert data["skipped"] == 0 and data["retried"] == 0 and data["containers"] == 1
    assert data["cancelled"] is False and data["cost_usd"] > 0


def test_retried_files_count_towards_audio_seconds(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", seconds=2.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):
        raise RuntimeError("container died")

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    data = _json(capsys)  # no duration events on the retry pass: the local probe counts
    assert data["retried"] == 1 and data["audio_seconds"] == pytest.approx(2.0, abs=0.2)


def test_progress_shows_overall_progress_and_keeps_the_parseable_prefix(tmp_path, monkeypatch,
                                                                      capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):
        for i, (name, _suffix, _data) in enumerate(kw["items"]):
            yield json.dumps({"stage": "enhancing", "file": name, "index": i, "files": 2,
                              "progress": 0.5, "processed": 0.5, "duration": 1.0})
            yield ("chunk", name, 0, 1, payload)

    backend.batch = batch
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--progress"]) == 0
    err = capsys.readouterr().err
    assert "[1/2]" in err and "[2/2]" in err
    assert "50.0%" in err          # the per-file bar the console parses
    assert "files" in err and "audio" in err  # plus the overall picture


def test_ctrl_c_cleans_up_and_reports_cancelled(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    name = str(folder / "a.wav")

    def batch(kw):
        yield ("chunk", name, 0, 2, payload[:50])
        raise KeyboardInterrupt

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 130
    data = _json(capsys)
    assert data["cancelled"] is True and data["done"] == 0
    assert not _parts(out)  # no .part litter for the next run to trip over
    assert not (out / "a.enhanced.flac").exists()


def test_parallel_over_ten_is_capped_with_a_note(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, *[f"f{i}.wav" for i in range(12)])
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "25"]) == 0
    assert any(opt.get("max_containers") == 10 for opt in backend.options)
    assert "capping --parallel at 10" in capsys.readouterr().err


# ---------------------------------------------------------------- parallel streaming
def test_parallel_runs_files_concurrently_and_streams_each(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, *[f"f{i}.wav" for i in range(4)])
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    lock = threading.Lock()
    active = {"now": 0, "max": 0}
    release = threading.Event()

    def stream(a, kw):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
            if active["now"] >= 2:
                release.set()
        try:
            release.wait(timeout=2.0)
            yield ("chunk", 0, 2, payload[:10])
            yield ("chunk", 1, 2, payload[10:])
        finally:
            with lock:
                active["now"] -= 1

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    assert active["max"] == 2  # both lanes were busy at once
    assert len(backend.stream_calls) == 4
    assert backend.batch_calls == [] and backend.sync_calls == []
    assert all("cancel" not in kw for _a, kw in backend.stream_calls)
    data = _json(capsys)
    assert data["done"] == 4 and data["containers"] == 4
    for i in range(4):
        assert (out / f"f{i}.enhanced.flac").read_bytes() == payload


def test_parallel_slow_file_does_not_block_short_files(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "long.wav", 4.0)
    for name in ("s1.wav", "s2.wav", "s3.wav"):
        _wav(folder / name, 1.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    long_bytes = (folder / "long.wav").read_bytes()
    short_done = threading.Event()
    lock = threading.Lock()
    shorts = {"n": 0, "timed_out": False}

    def stream(a, kw):
        if a[0] == long_bytes:
            if not short_done.wait(timeout=5.0):
                shorts["timed_out"] = True
            yield ("chunk", 0, 1, payload)
            return
        with lock:
            shorts["n"] += 1
            if shorts["n"] == 3:
                short_done.set()
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    assert shorts["timed_out"] is False  # short files ran while long.wav was still streaming
    assert shorts["n"] == 3
    assert _json(capsys)["done"] == 4


def test_parallel_progress_lines_keep_the_parseable_prefix_and_overall_eta(tmp_path, monkeypatch,
                                                                          capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav", 1.0)
    _wav(folder / "b.wav", 1.5)
    _wav(folder / "c.wav", 2.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a_bytes = (folder / "a.wav").read_bytes()

    def stream(a, kw):
        if a[0] == a_bytes:
            yield ("chunk", 0, 1, payload)
            return
        deadline = time.time() + 5.0
        while not (out / "a.enhanced.flac").exists() and time.time() < deadline:
            time.sleep(0.01)
        for frac in (0.25, 0.5, 1.0):
            yield json.dumps({"stage": "enhancing", "progress": frac,
                              "processed": frac * 2.0, "duration": 2.0, "elapsed": 1.0})
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2",
                   "--progress", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    lines = [ln.strip() for ln in re.split(r"[\r\n]+", captured.err) if ln.strip()]
    progress_lines = [ln for ln in lines if re.search(r"\[\d+/\d+\]", ln)]
    assert progress_lines
    for ln in progress_lines:
        assert re.search(r"\[\d+/3\].*?\d+(?:\.\d+)?\s*%", ln)
    assert any("25.0%" in ln for ln in progress_lines)
    assert any("50.0%" in ln for ln in progress_lines)
    assert any("files" in ln and "audio" in ln for ln in progress_lines)
    assert any("eta" in ln for ln in progress_lines)
    assert captured.err.count(" -> ") >= 3  # a clear completion line per file
    data = json.loads(captured.out)  # stdout stays one clean JSON object
    assert data["done"] == 3


def test_parallel_accounting_uses_probe_audio_and_container_seconds(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav", 2.0)
    _wav(folder / "b.wav", 3.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    lock = threading.Lock()
    started = {"n": 0}
    both = threading.Event()

    def stream(a, kw):
        # hold both lanes open so both calls start a container before either ends
        with lock:
            started["n"] += 1
            if started["n"] >= 2:
                both.set()
        if not both.wait(timeout=5.0):
            raise RuntimeError("tasks did not start together")
        # no duration event: audio_seconds must come from the local probe
        yield json.dumps({"stage": "enhancing", "progress": 0.5, "processed": 1.0,
                          "elapsed": 4.0})
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["audio_seconds"] == pytest.approx(5.0, abs=0.2)  # 2 s + 3 s local probe
    assert data["gpu_seconds"] == pytest.approx(8.0, abs=0.2)    # 4 s elapsed per call
    assert data["containers"] == 2 and data["distinct_containers"] == 2
    assert data["container_seconds"] == pytest.approx(2 * (4.0 + cli.STARTUP_S), abs=0.5)
    assert data["cost_usd"] == pytest.approx(
        cli.price_seconds(data["container_seconds"], "L40S"), abs=1e-3)
    assert data["rtf"] == pytest.approx(data["gpu_seconds"] / data["audio_seconds"], abs=0.01)
    assert data["throughput"] > 0
    assert "x realtime" in captured.err and "~$" in captured.err


def test_parallel_warm_container_reuse_is_not_billed_a_second_startup(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav", "c.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    lock = threading.Lock()
    started = {"n": 0}
    both = threading.Event()

    def stream(a, kw):
        with lock:
            started["n"] += 1
            n = started["n"]
            if n >= 2:
                both.set()
        if n <= 2 and not both.wait(timeout=5.0):
            raise RuntimeError("tasks did not start together")
        yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 1.0,
                          "duration": 1.0, "elapsed": 4.0})
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    data = _json(capsys)
    assert data["done"] == 3
    assert data["containers"] == 3           # calls
    assert data["distinct_containers"] == 2  # containers started (matches dry-run)
    # two cold calls pay STARTUP_S; the third reuses a warm container and bills its wall
    assert data["container_seconds"] == pytest.approx(
        2 * (4.0 + cli.STARTUP_S) + 4.0, abs=0.5)


def test_parallel_retry_counts_audio_gpu_and_cost_once(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav", 2.0)
    _wav(folder / "b.wav", 3.0)
    _wav(folder / "c.wav", 4.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a_bytes = (folder / "a.wav").read_bytes()
    b_bytes = (folder / "b.wav").read_bytes()
    lock = threading.Lock()
    attempts = {"a": 0}
    started = {"n": 0}
    both = threading.Event()

    def stream(a, kw):
        with lock:
            started["n"] += 1
            first_two = started["n"] <= 2
            if started["n"] >= 2:
                both.set()
        if first_two and not both.wait(timeout=5.0):
            raise RuntimeError("tasks did not start together")
        if a[0] == a_bytes:
            with lock:
                attempts["a"] += 1
                n = attempts["a"]
            if n == 1:
                yield ("chunk", 0, 2, payload[:10])  # truncated: retryable
                return
            yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0,
                              "duration": 2.0, "elapsed": 3.0})
            yield ("chunk", 0, 1, payload)
            return
        if a[0] == b_bytes:
            yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 3.0,
                              "duration": 3.0, "elapsed": 2.0})
            yield ("chunk", 0, 1, payload)
            return
        yield ("chunk", 0, 2, payload[:10])  # always truncated

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 1
    data = _json(capsys)
    assert data["done"] == 2 and data["failed"] == 1 and data["retried"] == 1
    assert data["audio_seconds"] == pytest.approx(5.0, abs=0.2)  # a + b, c excluded
    assert data["gpu_seconds"] == pytest.approx(5.0, abs=0.2)    # b 2 s + a retry 3 s
    # a failed parallel 16 s + b 18 s + c reuses a's warm container (~0 s)
    # + a retry 19 s + c retry 16 s
    assert data["containers"] == 5 and data["distinct_containers"] == 4
    assert data["container_seconds"] == pytest.approx(69.0, abs=1.0)
    assert data["cost_usd"] == pytest.approx(
        cli.price_seconds(data["container_seconds"], "L40S"), abs=1e-3)
    assert data["rtf"] == pytest.approx(1.0, abs=0.05)
    assert "incomplete" in data["failed_files"][str(folder / "c.wav")]


def test_parallel_ctrl_c_sets_cancel_cleans_parts_and_reports_cancelled(tmp_path, monkeypatch,
                                                                        capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_cancel=True)
    seen_cancel = []
    closed = []
    lock = threading.Lock()

    def stream(a, kw):
        with lock:
            seen_cancel.append(kw.get("cancel"))
        try:
            yield ("chunk", 0, 2, payload[:10])
            raise KeyboardInterrupt
        finally:
            with lock:
                closed.append(True)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 130
    data = _json(capsys)
    assert data["cancelled"] is True and data["done"] == 0
    assert seen_cancel and all(isinstance(ev, threading.Event) for ev in seen_cancel)
    assert any(ev.is_set() and ev() for ev in seen_cancel)  # Ctrl-C wired to the server's cancel
    assert closed  # streams were closed
    assert not _parts(out)
    assert not (out / "a.enhanced.flac").exists()


def test_parallel_reads_each_file_inside_its_task(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, *[f"f{i}.wav" for i in range(4)])
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    reads = []
    lock = threading.Lock()
    orig_read_bytes = Path.read_bytes

    def counting_read_bytes(self):
        data = orig_read_bytes(self)
        with lock:
            reads.append(self.name)
        return data

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)
    reads_at_first_call = []

    def stream(a, kw):
        with lock:
            if not reads_at_first_call:
                reads_at_first_call.append(list(reads))
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    assert len(backend.stream_calls) == 4
    assert len(reads_at_first_call) == 1
    assert len(reads_at_first_call[0]) <= 2  # at most `parallel` files read at once
    assert len(reads_at_first_call[0]) < 4   # not the whole group up front
    assert len(reads) == 4                   # every file read exactly once, inside its task


def test_parallel_server_error_is_not_retried(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav", 1.0)
    _wav(folder / "b.wav", 2.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a_bytes = (folder / "a.wav").read_bytes()

    def stream(a, kw):
        if a[0] == a_bytes:
            yield json.dumps({"stage": "error", "message": "boom"})
            return
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 1
    data = _json(capsys)
    assert data["done"] == 1 and data["failed"] == 1 and data["retried"] == 0
    assert data["failed_files"][str(folder / "a.wav")] == "boom"
    assert len(backend.stream_calls) == 2  # no retry for a server-side error


def test_parallel_auth_error_stops_without_a_retry(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    def stream(a, kw):
        raise RuntimeError("Workspace not found - invalid modal token")
        yield  # pragma: no cover

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "modal setup" in captured.err
    data = json.loads(captured.out)
    assert data["retried"] == 0 and data["failed"] == 2
    assert len(backend.stream_calls) <= 2  # no retry pass after an auth error


def test_mp4_is_an_allowed_output_extension(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    _video(folder / "clip.mp4")
    out = tmp_path / "out"
    _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp4"]) == 0
    assert (out / "clip.enhanced.mp4").exists()


def test_a_video_input_warns_before_dropping_the_picture(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "clip.mp4")  # probe-able audio under a video name
    out = tmp_path / "out"
    _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
    assert "use --out-ext mp4 to keep the picture" in capsys.readouterr().err


# ---------------------------------------------------------------- single file
def test_single_file_refuses_to_overwrite(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = _wav(tmp_path / "out.wav")
    backend = _backend(monkeypatch, b"RIFF-fake-wav")

    assert cli.main(["enhance", str(src), str(dst)]) == 2
    assert "already exists" in capsys.readouterr().err
    assert backend.stream_calls == []

    assert cli.main(["enhance", str(src), str(dst), "--force"]) == 0
    assert dst.read_bytes() == b"RIFF-fake-wav"


def test_single_file_refuses_to_overwrite_its_input(tmp_path, capsys):
    src = _wav(tmp_path / "in.wav")
    assert cli.main(["enhance", str(src), str(src)]) == 2
    assert "refusing to overwrite the input" in capsys.readouterr().err


def test_single_file_json_cost_comes_from_the_priced_seconds(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.wav"
    backend = _backend(monkeypatch, b"RIFF-fake-wav")
    backend.stream = lambda kw: [
        json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0, "duration": 2.0}),
        ("chunk", 0, 1, b"RIFF-fake-wav")]

    assert cli.main(["enhance", str(src), str(dst), "--json"]) == 0
    data = _json(capsys)
    assert data["output"] == str(dst) and data["cost_usd"] >= 0
    assert data["audio_seconds"] == 2.0


def test_single_file_streaming_protocol_patches_header_and_reports_gpu_pass(
        tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav", 2.0)
    dst = tmp_path / "out.flac"
    backend = _backend(monkeypatch, b"x", accepts_stream=True)
    hdr = b"HDR!"

    def stream(kw):
        assert kw.get("stream") is True
        yield ("chunk", 0, 0, b"abc")
        yield ("chunk", 1, 0, b"def")
        yield json.dumps({"stage": "done", "chunks": 2, "gpu_s": 1.5, "gpu_pass_s": 1.2,
                          "header": base64.b64encode(hdr).decode()})

    backend.stream = stream
    assert cli.main(["enhance", str(src), str(dst), "--json"]) == 0
    assert dst.read_bytes() == b"HDR!ef"
    data = _json(capsys)
    assert data["gpu_pass_s"] == 1.2


# ---------------------------------------------------------------- audit edge fixes
def test_hop_larger_than_the_auto_window_costs_no_container(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "short.wav", 10.0)
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--hop", "20", "--json"])
    assert rc == 2
    assert backend.batch_calls == []
    data = _json(capsys)
    assert data["failed"] == 1
    assert "automatic window" in data["failed_files"][str(folder / "short.wav")]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--hop", "20",
                   "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "automatic window" in json.loads(captured.out)["error"]


def test_video_crop_preflight_uses_the_audio_duration(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _video(folder / "clip.mp4", video_s=10.0, audio_s=2.0)
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--start", "5", "--json"])
    assert rc == 2
    assert backend.batch_calls == []
    data = _json(capsys)
    assert "empty crop" in data["failed_files"][str(folder / "clip.mp4")]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--start", "5",
                   "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "0 s of estimated audio" in captured.err


def test_single_file_video_crop_uses_the_audio_duration(tmp_path, capsys):
    clip = _video(tmp_path / "clip.mp4", video_s=10.0, audio_s=2.0)
    rc = cli.main(["enhance", str(clip), str(tmp_path / "out.mp4"), "--start", "5"])
    assert rc == 2
    assert "invalid crop" in capsys.readouterr().err


def test_mp4_output_rejects_audio_only_inputs_before_launch(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp4", "--json"])
    assert rc == 2
    assert backend.batch_calls == []
    data = _json(capsys)
    assert data["failed"] == 1
    assert "MP4 output needs a video input" in data["failed_files"][str(folder / "a.wav")]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp4",
                   "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "audio-only" in json.loads(captured.out)["error"]


def test_mp4_dry_run_accepts_a_video_input(tmp_path, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _video(folder / "clip.mp4", video_s=2.0, audio_s=2.0)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(tmp_path / "out"),
                   "--out-ext", "mp4", "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    assert json.loads(captured.out)["settings"]["out_ext"] == "mp4"


def test_manifest_prunes_another_inputs_output_claim(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    wav = _wav(folder / "a.wav")
    flac = _wav(folder / "a.flac")
    out = tmp_path / "out"
    _backend(monkeypatch, _payload(tmp_path))

    assert cli.main(["enhance", str(wav), "--out-dir", str(out)]) == 0
    assert str(wav.resolve()) in cli._load_manifest(out)["files"]
    assert cli.main(["enhance", str(flac), "--out-dir", str(out)]) == 0
    man = cli._load_manifest(out)["files"]
    assert str(flac.resolve()) in man
    assert str(wav.resolve()) not in man  # a.wav no longer owns a.enhanced.flac

    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: calls.append(a) or 0)
    assert cli.main(["enhance", str(wav), "--out-dir", str(out), "--skip-existing"]) == 0
    assert len(calls) == 1  # a.wav must re-run, not trust a.flac's output


def test_skip_existing_does_not_trust_an_output_claimed_by_another_input(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    wav = _wav(folder / "a.wav")
    flac = _wav(folder / "a.flac")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, _args(), "flac")
    st_w, st_f = wav.stat(), flac.stat()
    cli._save_manifest(out, {"version": 1, "files": {
        str(wav.resolve()): {"status": "done", "settings": sh, "size": st_w.st_size,
                             "mtime": int(st_w.st_mtime), "output": "a.enhanced.flac",
                             "out_size": 4},
        str(flac.resolve()): {"status": "done", "settings": sh, "size": st_f.st_size,
                              "mtime": int(st_f.st_mtime), "output": "a.enhanced.flac",
                              "out_size": 4},
    }})
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: calls.append(a) or 0)
    assert cli.main(["enhance", str(wav), "--out-dir", str(out), "--skip-existing"]) == 0
    assert len(calls) == 1


def test_a_live_holders_old_lock_is_not_broken(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    lock.write_text(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}))
    old = cli.time.time() - cli._LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 2
    assert backend.batch_calls == []
    assert "another batch" in _json(capsys)["error"]
    assert lock.exists()


def test_a_lock_from_another_host_is_broken_only_when_old(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    lock.write_text(json.dumps({"pid": 999999, "host": "some-other-host"}))

    assert cli._break_stale_lock(lock) is False  # fresh: cannot prove it gone
    old = cli.time.time() - cli._LOCK_STALE_S - 60
    os.utime(lock, (old, old))
    assert cli._break_stale_lock(lock) is True
    assert not lock.exists()


def test_an_empty_or_corrupt_lock_is_broken_after_a_short_grace(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    backend = _backend(monkeypatch, _payload(tmp_path))

    for content in ("", "{not json", json.dumps({"pid": 0, "host": socket.gethostname()})):
        lock.write_text(content)
        assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"]) == 2
        assert backend.batch_calls == []
        capsys.readouterr()
        old = cli.time.time() - cli._LOCK_CORRUPT_GRACE_S - 5
        os.utime(lock, (old, old))
        assert cli.main(["enhance", str(folder), "--out-dir", str(out)]) == 0
        assert len(backend.batch_calls) == 1
        backend.batch_calls.clear()


def test_cancelled_files_are_not_counted_as_failed(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav", "c.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a = str(folder / "a.wav")

    def batch(kw):
        yield ("chunk", a, 0, 1, payload)
        raise KeyboardInterrupt

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 130
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["cancelled"] is True
    assert data["done"] == 1
    assert data["failed"] == 0
    assert data["cancelled_files"] == 2
    assert data["failed_files"] == {str(folder / "b.wav"): "cancelled",
                                    str(folder / "c.wav"): "cancelled"}
    assert "2 cancelled, 0 failed" in captured.err


def test_overall_progress_excludes_failed_files_from_the_denominator(tmp_path, monkeypatch,
                                                                    capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / "a.wav", 1.0)
    _wav(folder / "b.wav", 1.0)
    _wav(folder / "c.wav", 1.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a, b, c = (str(folder / n) for n in ("a.wav", "b.wav", "c.wav"))

    def batch(kw):
        yield ("chunk", a, 0, 1, payload)
        yield json.dumps({"stage": "error", "file": b, "message": "boom"})
        yield json.dumps({"stage": "enhancing", "file": c, "index": 2, "files": 3,
                          "progress": 0.5, "processed": 0.5, "duration": 1.0})
        yield ("chunk", c, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--progress", "--json"])
    assert rc == 1
    captured = capsys.readouterr()
    # a is done (1.0 s) and c is half-way (0.5 s) over the 2.0 s non-failed
    # denominator -> 75%; including failed b would read 50%
    assert "audio 75%" in captured.err
    assert "audio 50%" not in captured.err
    assert "audio 33%" not in captured.err
    data = json.loads(captured.out)
    assert data["done"] == 2 and data["failed"] == 1


def test_summary_reports_a_manifest_flush_error(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a = str(folder / "a.wav")

    def batch(kw):
        yield ("chunk", a, 0, 1, payload)
        raise KeyboardInterrupt

    backend.batch = batch

    def broken_save(out_dir, man):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "_save_manifest", broken_save)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 130
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["cancelled"] is True and data["done"] == 1
    assert "No space left on device" in data["error"]
    assert "cannot write the manifest" in captured.err
    assert "cancelled after" in captured.err


def test_parallel_ctrl_c_counts_in_flight_containers(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_cancel=True)
    a_bytes = (folder / "a.wav").read_bytes()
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
        if a[0] == a_bytes:
            raise KeyboardInterrupt
        cancel = kw.get("cancel")
        if cancel is not None:
            cancel.wait(timeout=5.0)
        return
        yield  # pragma: no cover

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 130
    data = _json(capsys)
    assert data["cancelled"] is True
    assert data["containers"] == 2
    assert data["container_seconds"] >= 2 * cli.STARTUP_S


def test_parallel_auth_abort_counts_in_flight_containers(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_cancel=True)
    a_bytes = (folder / "a.wav").read_bytes()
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
        if a[0] == a_bytes:
            raise RuntimeError("Workspace not found - invalid modal token")
        cancel = kw.get("cancel")
        if cancel is not None:
            cancel.wait(timeout=5.0)
        return
        yield  # pragma: no cover

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 1
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["containers"] == 2
    assert data["container_seconds"] >= 2 * cli.STARTUP_S
    assert "modal setup" in captured.err


def test_missing_engine_still_emits_batch_json(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    monkeypatch.setitem(sys.modules, "reuse_core", None)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    data = json.loads(captured.out)
    assert "reuse_core" in data["error"]
    assert "reuse_core" in captured.err


# ---------------------------------------------------------------- calibration actuals
def test_manifest_records_per_file_actuals(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    f = tmp_path / "a.wav"
    f.write_bytes(b"x")
    writer = cli._ManifestWriter(out, {f: "a.enhanced.flac"}, "sh")
    writer.done(f, out_size=5, gpu_s=3.4567, audio_s=10.0, rate=48000,
                channels=2, amp="bf16", overlap=0.5, cpu_s=1.225)
    writer.flush()
    ent = cli._load_manifest(out)["files"][str(f.resolve())]
    assert ent["gpu_s"] == 3.457 and ent["audio_s"] == 10.0
    assert ent["rate"] == 48000 and ent["channels"] == 2 and ent["amp"] == "bf16"
    assert ent["overlap"] == 0.5 and ent["cpu_s"] == 1.225
    # an old manifest without actuals still reads
    old = {"version": 1, "files": {str(f.resolve()): {"input": str(f), "status": "done"}}}
    assert cli._manifest_entry(old, f)["status"] == "done"


def test_batch_manifest_records_measured_gpu_and_audio(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a, b = (str(folder / n) for n in ("a.wav", "b.wav"))

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 2,
                          "progress": 1.0, "processed": 1.0, "duration": 1.0,
                          "elapsed": 5.0, "sample_rate": 48000, "channels": 1})
        yield ("chunk", a, 0, 1, payload)
        yield json.dumps({"stage": "enhancing", "file": b, "index": 1, "files": 2,
                          "progress": 1.0, "processed": 1.0, "duration": 1.0,
                          "elapsed": 12.0, "sample_rate": 48000, "channels": 1})
        yield ("chunk", b, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    data = _json(capsys)
    assert data["gpu_seconds"] == 12.0
    man = cli._load_manifest(out)["files"]
    ea = man[str((folder / "a.wav").resolve())]
    eb = man[str((folder / "b.wav").resolve())]
    assert ea["gpu_s"] == 5.0 and ea["audio_s"] == 1.0
    assert eb["gpu_s"] == 7.0 and eb["audio_s"] == 1.0
    assert ea["rate"] == 48000 and ea["channels"] == 1 and ea["amp"] == "bf16"
    assert ea["overlap"] == 0.5 and ea["cpu_s"] > 0


def test_parallel_manifest_records_actuals(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def stream(a, kw):
        yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 1.0,
                          "duration": 1.0, "elapsed": 3.0, "sample_rate": 48000,
                          "channels": 2})
        yield ("chunk", 0, 1, payload)

    backend.stream_with_audio = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--parallel", "2", "--json"])
    assert rc == 0
    _json(capsys)
    man = cli._load_manifest(out)["files"]
    for name in ("a.wav", "b.wav"):
        ent = man[str((folder / name).resolve())]
        assert ent["gpu_s"] == 3.0 and ent["audio_s"] == 1.0
        assert ent["rate"] == 48000 and ent["channels"] == 2 and ent["amp"] == "bf16"


def test_retry_manifest_records_actuals(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", seconds=2.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def batch(kw):
        raise RuntimeError("container died")

    def retry(kw):
        yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 2.0,
                          "duration": 2.0, "elapsed": 3.0, "sample_rate": 32000,
                          "channels": 1})
        yield ("chunk", 0, 1, payload)

    backend.batch, backend.stream = batch, retry
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    _json(capsys)
    ent = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert ent["gpu_s"] == 3.0 and ent["audio_s"] == 2.0
    assert ent["rate"] == 32000 and ent["channels"] == 1


def test_batch_json_reports_estimated_gpu_seconds_and_ratio(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav", seconds=30.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    a, b = (str(folder / n) for n in ("a.wav", "b.wav"))

    def batch(kw):
        yield json.dumps({"stage": "enhancing", "file": a, "index": 0, "files": 2,
                          "progress": 1.0, "processed": 30.0, "duration": 30.0,
                          "elapsed": 2.0, "sample_rate": 48000, "channels": 1})
        yield ("chunk", a, 0, 1, payload)
        yield json.dumps({"stage": "enhancing", "file": b, "index": 1, "files": 2,
                          "progress": 1.0, "processed": 30.0, "duration": 30.0,
                          "elapsed": 4.0, "sample_rate": 48000, "channels": 1})
        yield ("chunk", b, 0, 1, payload)

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    data = _json(capsys)
    assert data["estimated_gpu_seconds"] > 0
    assert data["estimate_ratio"] == pytest.approx(
        data["gpu_seconds"] / data["estimated_gpu_seconds"], rel=0.03)
    for key in ("out_dir", "done", "failed", "seconds", "gpu", "cost_usd",
                "audio_seconds", "gpu_seconds", "container_seconds", "throughput",
                "rtf", "failed_files", "skipped", "retried", "containers",
                "cancelled", "cancelled_files"):
        assert key in data


def test_batch_json_estimate_ratio_is_zero_when_estimate_unknown(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)

    def boom(*a, **k):
        raise RuntimeError("no estimate")

    monkeypatch.setattr(cli, "_estimate_plan", boom)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    data = _json(capsys)
    assert data["estimated_gpu_seconds"] == 0.0 and data["estimate_ratio"] == 0.0


# ---------------------------------------------------------------- robustness sweep
def _multi_wav(path: Path, channels: int = 6, seconds: float = 0.5) -> Path:
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=duration={seconds}:sample_rate=48000", "-ac", str(channels), str(path)],
                   check=True)
    return path


def test_mp4_output_does_not_warn_about_dropping_the_picture(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _video(folder / "clip.mp4", video_s=2.0, audio_s=2.0)
    out = tmp_path / "out"
    _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp4"])

    assert rc == 0
    assert "keeps the enhanced audio only" not in capsys.readouterr().err


def test_single_file_read_only_output_dir_is_refused_before_launch(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    out_dir = tmp_path / "ro"
    out_dir.mkdir()
    backend = _backend(monkeypatch, b"RIFF-fake-wav")

    def deny(*a, **k):
        raise PermissionError(13, "Permission denied", str(out_dir))

    monkeypatch.setattr(cli.tempfile, "NamedTemporaryFile", deny)
    rc = cli.main(["enhance", str(src), str(out_dir / "out.flac")])

    assert rc == 2
    assert "cannot write to" in capsys.readouterr().err
    assert backend.stream_calls == []


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX directory permissions")
def test_single_file_read_only_output_dir_reports_not_writable(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    out_dir = tmp_path / "ro"
    out_dir.mkdir()
    out_dir.chmod(0o555)
    backend = _backend(monkeypatch, b"RIFF-fake-wav")
    try:
        rc = cli.main(["enhance", str(src), str(out_dir / "out.flac")])
    finally:
        out_dir.chmod(0o755)

    assert rc == 2
    assert "not writable" in capsys.readouterr().err
    assert backend.stream_calls == []


def test_single_file_failed_conversion_keeps_existing_output_and_cleans_up(
        tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.ogg"
    dst.write_bytes(b"ORIGINAL")
    _backend(monkeypatch, b"not audio data")

    rc = cli.main(["enhance", str(src), str(dst), "--force"])

    assert rc == 1
    assert dst.read_bytes() == b"ORIGINAL"
    assert not list(tmp_path.glob(".reuse-*"))
    assert "ffmpeg could not write" in capsys.readouterr().err

    fresh = tmp_path / "fresh.ogg"
    rc = cli.main(["enhance", str(src), str(fresh)])
    assert rc == 1
    assert not fresh.exists()
    assert not list(tmp_path.glob(".reuse-*"))


def test_single_file_final_write_error_is_reported_without_a_traceback(
        tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.flac"
    dst.write_bytes(b"ORIGINAL")
    _backend(monkeypatch, b"RIFF-fake-wav")

    def deny(a, b):
        raise OSError("disk full")

    monkeypatch.setattr(cli.shutil, "copyfile", deny)
    rc = cli.main(["enhance", str(src), str(dst), "--force"])

    assert rc == 1
    assert dst.read_bytes() == b"ORIGINAL"
    assert "cannot write" in capsys.readouterr().err
    assert not list(tmp_path.glob(".reuse-*"))


def test_mp3_output_rejects_multichannel_input_before_launch(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    wav = _multi_wav(folder / "six.wav")
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp3", "--json"])
    assert rc == 2
    assert backend.batch_calls == []
    data = _json(capsys)
    assert "mp3 supports at most 2 channels" in data["failed_files"][str(wav)]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp3",
                   "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "mp3 supports at most 2 channels" in json.loads(captured.out)["error"]

    rc = cli.main(["enhance", str(wav), str(tmp_path / "o.mp3")])
    assert rc == 2
    assert "mp3 supports at most 2 channels" in capsys.readouterr().err
    assert backend.stream_calls == []

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp3", "--mono"])
    assert rc == 0
    assert len(backend.batch_calls) == 1


def test_skip_existing_does_not_trust_a_directory_output(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    dst = out / "a.enhanced.flac"
    dst.mkdir()
    src = folder / "a.wav"
    st = src.stat()
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, _args(), "flac")
    man = {"version": 1, "files": {str(src.resolve()): {
        "input": str(src), "output": "a.enhanced.flac", "settings": sh, "status": "done",
        "size": st.st_size, "mtime": int(st.st_mtime), "out_size": dst.stat().st_size}}}
    (out / ".reuse-batch.json").write_text(json.dumps(man))
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing", "--json"])

    assert rc == 1
    assert len(backend.batch_calls) == 1
    data = _json(capsys)
    assert "cannot write output" in data["failed_files"][str(src)]


def test_stale_parts_and_manifest_temps_from_a_killed_run_are_cleaned(
        tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    stale = out / f"a.enhanced.flac.part.{dead.pid}"
    stale.write_bytes(b"partial")
    legacy = out / "a.enhanced.flac.part"
    legacy.write_bytes(b"old")
    tmp_man = out / f".reuse-batch.json.{dead.pid}.tmp"
    tmp_man.write_text("{}")
    user = out / "notes.part"
    user.write_bytes(b"mine")
    huge = out / "a.enhanced.flac.part.999999999999999999999"
    huge.write_bytes(b"huge")
    odd = out / "a.enhanced.flac.part.\u00b2"
    odd.write_bytes(b"odd")
    _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out)])

    assert rc == 0
    assert not stale.exists() and not legacy.exists() and not tmp_man.exists()
    assert not huge.exists()
    assert odd.exists() and user.exists()  # not a pid part file: never touched


def test_a_lock_with_an_impossible_pid_is_broken(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    lock.write_text(json.dumps({"pid": 10 ** 20, "host": socket.gethostname()}))
    assert cli._break_stale_lock(lock) is True
    assert cli._pid_alive(10 ** 20) is False


def test_a_lock_with_a_non_integer_pid_waits_for_the_corrupt_grace(tmp_path, monkeypatch):
    out = tmp_path / "out"
    out.mkdir()
    lock = out / cli.LOCK
    lock.write_text(json.dumps({"pid": 1.5, "host": socket.gethostname()}))
    assert cli._break_stale_lock(lock) is False  # fresh: not stolen mid-write
    old = time.time() - cli._LOCK_CORRUPT_GRACE_S - 5
    os.utime(lock, (old, old))
    assert cli._break_stale_lock(lock) is True


def test_skip_existing_manifest_write_error_warns_without_a_traceback(
        tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")

    def deny(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr(cli, "_save_manifest", deny)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out),
                   "--skip-existing", "--trust-existing"])

    assert rc == 0
    err = capsys.readouterr().err
    assert "cannot write the manifest" in err and "Traceback" not in err


# ---------------------------------------------------------------- streaming protocol
def test_batch_streaming_protocol_patches_header_and_restarts(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_stream=True)
    name = str(folder / "a.wav")
    hdr = b"HDR!"

    def batch(kw):
        assert kw.get("stream") is True
        yield ("chunk", name, 0, 0, b"old0")
        yield ("chunk", name, 1, 0, b"old1")
        yield json.dumps({"stage": "restart", "file": name, "index": 0, "files": 1})
        yield ("chunk", name, 0, 0, b"new0")
        yield ("chunk", name, 1, 0, b"new1")
        yield json.dumps({"stage": "done", "file": name, "index": 0, "files": 1,
                          "chunks": 2, "size": 9, "format": "flac",
                          "header": base64.b64encode(hdr).decode(),
                          "gpu_s": 2.0, "gpu_pass_s": 1.5, "elapsed": 2.0})

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    assert (out / "a.enhanced.flac").read_bytes() == b"HDR!new1"
    data = _json(capsys)
    assert data["done"] == 1
    assert data["gpu_seconds"] == 2.0
    assert data["gpu_only_seconds"] == pytest.approx(1.5, abs=0.01)
    ent = cli._load_manifest(out)["files"][str((folder / "a.wav").resolve())]
    assert ent["gpu_pass_s"] == pytest.approx(1.5, abs=0.01)
    assert ent["gpu_only_s"] == pytest.approx(1.5, abs=0.01)


def test_batch_streaming_done_event_finishes_and_patches_header(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_stream=True)
    name = str(folder / "a.wav")
    hdr = b"HDR!"

    def batch(kw):
        yield ("chunk", name, 0, 0, b"abc")
        yield ("chunk", name, 1, 0, b"def")
        yield json.dumps({"stage": "done", "file": name, "index": 0, "files": 1,
                          "chunks": 2, "size": 6,
                          "header": base64.b64encode(hdr).decode(),
                          "gpu_s": 1.0, "gpu_pass_s": 0.8, "elapsed": 1.0})

    backend.batch = batch
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    assert (out / "a.enhanced.flac").read_bytes() == b"HDR!ef"
    assert _json(capsys)["done"] == 1


def test_batch_streaming_incomplete_chunks_fail_and_retry(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_stream=True)
    name = str(folder / "a.wav")

    def batch(kw):
        yield ("chunk", name, 0, 0, b"abc")
        yield json.dumps({"stage": "done", "file": name, "index": 0, "files": 1,
                          "chunks": 2, "size": 6, "header": "", "gpu_s": 1.0})

    backend.batch = batch
    backend.stream = lambda kw: [("chunk", 0, 1, payload)]
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    assert (out / "a.enhanced.flac").read_bytes() == payload
    data = _json(capsys)
    assert data["retried"] == 1 and data["done"] == 1


def test_parallel_streaming_passes_stream_and_uses_gpu_pass(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_stream=True)
    hdr = b"HDR!"

    def stream(kw):
        assert kw.get("stream") is True
        yield ("chunk", 0, 0, b"abc")
        yield ("chunk", 1, 0, b"def")
        yield json.dumps({"stage": "done", "chunks": 2, "size": 6,
                          "header": base64.b64encode(hdr).decode(),
                          "gpu_s": 2.0, "gpu_pass_s": 1.5, "elapsed": 2.0})

    backend.stream = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out),
                   "--parallel", "2", "--json"])
    assert rc == 0
    for n in ("a", "b"):
        assert (out / f"{n}.enhanced.flac").read_bytes() == b"HDR!ef"
    data = _json(capsys)
    assert data["done"] == 2
    assert data["gpu_only_seconds"] == pytest.approx(3.0, abs=0.2)


def test_retry_pass_streams_and_uses_gpu_pass(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload, accepts_stream=True)

    def batch(kw):
        raise RuntimeError("container died")

    backend.batch = batch
    hdr = b"HDR!"

    def stream(kw):
        assert kw.get("stream") is True
        yield ("chunk", 0, 0, b"abc")
        yield ("chunk", 1, 0, b"def")
        yield json.dumps({"stage": "done", "chunks": 2, "size": 6,
                          "header": base64.b64encode(hdr).decode(),
                          "gpu_s": 2.0, "gpu_pass_s": 1.5, "elapsed": 2.0})

    backend.stream = stream
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    assert rc == 0
    assert (out / "a.enhanced.flac").read_bytes() == b"HDR!ef"
    data = _json(capsys)
    assert data["retried"] == 1
    assert data["gpu_only_seconds"] == pytest.approx(1.5, abs=0.1)


# ---------------------------------------------------------------- audit regressions
def test_a_serial_chunk_write_error_only_fails_that_file(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav", "b.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / f"a.enhanced.flac.part.{os.getpid()}").mkdir()  # squats on a's part path
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    backend.batch = lambda kw: [("chunk", name, 0, 1, payload)
                                for name, _s, _d in kw["items"]]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    data = _json(capsys)
    assert rc == 1
    assert data["done"] == 1 and data["failed"] == 1
    assert (out / "b.enhanced.flac").read_bytes() == payload
    assert any(Path(p).name == "a.wav" and "cannot write output" in msg
               for p, msg in data["failed_files"].items())


def test_a_too_long_part_name_fails_preflight(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _wav(folder / ("n" * 239 + ".wav"))  # output name fits, its .part.<pid> does not
    out = tmp_path / "out"
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--json"])
    data = _json(capsys)
    assert rc == 2
    assert backend.batch_calls == []
    assert any("too long" in msg for msg in data["failed_files"].values())


def test_case_only_output_collision_is_not_trusted_by_skip_existing(tmp_path, monkeypatch,
                                                                    capsys):
    a = tmp_path / "SetA"
    b = tmp_path / "SetB"
    a.mkdir()
    b.mkdir()
    _wav(a / "Episode.wav")
    _wav(b / "episode.wav")
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    backend.batch = lambda kw: [("chunk", name, 0, 1, payload)
                                for name, _s, _d in kw["items"]]
    assert cli.main(["enhance", str(a), "--out-dir", str(out), "--out-ext", "wav"]) == 0
    capsys.readouterr()
    assert cli.main(["enhance", str(b), "--out-dir", str(out), "--out-ext", "wav"]) == 0
    capsys.readouterr()
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *args, **kw: calls.append(args) or 0)
    rc = cli.main(["enhance", str(a), "--out-dir", str(out), "--out-ext", "wav",
                   "--skip-existing", "--json"])
    capsys.readouterr()
    assert rc == 0
    assert len(calls) == 1  # SetB's output does not vouch for SetA's input


def test_dry_run_trust_existing_does_not_write_a_manifest(tmp_path, monkeypatch, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *args, **kw: calls.append(args) or 0)
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing",
                   "--trust-existing", "--dry-run", "--json"])
    capsys.readouterr()
    assert rc == 0
    assert calls == []
    assert not (out / cli.MANIFEST).exists()


def test_dry_run_does_not_write_a_bad_manifest_copy(tmp_path, capsys):
    folder = _folder(tmp_path, "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / cli.MANIFEST).write_text("not json")
    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing",
                   "--dry-run", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "unreadable" in captured.err
    assert not (out / (cli.MANIFEST + ".bad")).exists()
    assert (out / cli.MANIFEST).read_text() == "not json"


def test_preserve_tree_parent_is_a_file_fails_preflight(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    _wav(folder / "sub" / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "sub").write_bytes(b"not a folder")
    backend = _backend(monkeypatch, _payload(tmp_path))

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--preserve-tree", "--json"])
    data = _json(capsys)
    assert rc == 2
    assert backend.batch_calls == []
    assert any("not a folder" in msg for msg in data["failed_files"].values())


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX directory permissions")
def test_preserve_tree_read_only_parent_fails_preflight(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    (folder / "sub").mkdir(parents=True)
    _wav(folder / "sub" / "a.wav")
    out = tmp_path / "out"
    (out / "sub").mkdir(parents=True)
    (out / "sub").chmod(0o555)
    backend = _backend(monkeypatch, _payload(tmp_path))
    try:
        rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--preserve-tree",
                       "--json"])
    finally:
        (out / "sub").chmod(0o755)
    data = _json(capsys)
    assert rc == 2
    assert backend.batch_calls == []
    assert any("not writable" in msg for msg in data["failed_files"].values())


def test_folder_collection_includes_every_video_container_but_not_typescript(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for name in ("clip.m4v", "clip.avi", "clip.mp4", "notes.txt", "code.ts"):
        (folder / name).write_bytes(b"x")
    found = [p.name for p in cli._collect([str(folder)])]
    assert found == ["clip.avi", "clip.m4v", "clip.mp4"]


def test_mp4_output_accepts_an_m4v_input(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    _video(folder / "clip.m4v", video_s=1.0, audio_s=1.0)
    out = tmp_path / "out"
    payload = _payload(tmp_path)
    backend = _backend(monkeypatch, payload)
    backend.batch = lambda kw: [("chunk", name, 0, 1, payload)
                                for name, _s, _d in kw["items"]]

    rc = cli.main(["enhance", str(folder), "--out-dir", str(out), "--out-ext", "mp4",
                   "--json"])
    data = _json(capsys)
    assert rc == 0
    assert data["done"] == 1 and data["failed"] == 0
    assert (out / "clip.enhanced.mp4").read_bytes() == payload
