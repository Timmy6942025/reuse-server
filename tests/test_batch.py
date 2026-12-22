"""Batch-mode tests: manifest, resume and failure recording (no GPU, no Modal)."""
import argparse
import json
import shutil
import subprocess
import sys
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


def test_manifest_round_trip(tmp_path):
    man = cli._load_manifest(tmp_path)  # missing file -> empty
    assert man["files"] == {}
    man["files"]["x"] = {"status": "done"}
    cli._save_manifest(tmp_path, man)
    assert cli._load_manifest(tmp_path)["files"]["x"]["status"] == "done"
    (tmp_path / cli.MANIFEST).write_text("not json")
    assert cli._load_manifest(tmp_path)["files"] == {}  # corrupt -> empty, no crash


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


def test_skip_existing_trusts_only_a_matching_manifest(tmp_path, monkeypatch):
    folder = tmp_path / "in"
    folder.mkdir()
    f = _wav(folder / "a.wav")
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.enhanced.flac").write_bytes(b"done")
    calls = []
    monkeypatch.setattr(cli, "_run_batch", lambda *a, **k: calls.append(a) or 0)
    sh = cli._settings_hash({"sr": 0, "window": 0.0, "hop": 0.0}, _args(), "flac")

    def write_manifest(settings):
        st = f.stat()
        cli._save_manifest(out, {"version": 1, "files": {str(f): {
            "status": "done", "settings": settings, "size": st.st_size,
            "mtime": int(st.st_mtime), "output": "a.enhanced.flac"}}})

    write_manifest(sh)
    assert cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"]) == 0
    assert calls == []  # current result: skipped

    write_manifest("stale-hash")  # made with other settings
    cli.main(["enhance", str(folder), "--out-dir", str(out), "--skip-existing"])
    assert len(calls) == 1  # must re-run


def test_real_batch_records_done_and_failed(tmp_path, monkeypatch, capsys):
    good = _wav(tmp_path / "good.wav")
    bad = _wav(tmp_path / "bad.wav")
    out = tmp_path / "out"
    flac = tmp_path / "x.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(flac)], check=True)
    payload = flac.read_bytes()

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        def remote_gen(self, **kw):
            for name, _suffix, _data in kw["items"]:
                if "bad" in name:
                    yield json.dumps({"stage": "error", "file": name, "message": "boom"})
                else:
                    yield json.dumps({"stage": "enhancing", "file": name, "index": 0, "files": 2,
                                      "progress": 1.0, "processed": 30.0, "duration": 30.0})
                    yield ("chunk", name, 0, 1, payload)

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)

    rc = cli.main(["enhance", str(good), str(bad), "--out-dir", str(out)])
    assert rc == 1  # one file failed
    man = cli._load_manifest(out)["files"]
    assert man[str(good)]["status"] == "done"
    assert man[str(bad)]["status"] == "failed"
    assert man[str(bad)]["error"] == "boom"
    assert (out / "good.enhanced.flac").exists()
    assert not (out / "bad.enhanced.flac").exists()
    err = capsys.readouterr().err
    assert "boom" in err
    assert "realtime" in err and "L40S" in err  # the summary reports real throughput + cost
    assert "\u2588" not in err  # not a terminal: no progress bar, just result lines


def test_a_crashed_group_does_not_abandon_the_batch(tmp_path, monkeypatch):
    f1 = _wav(tmp_path / "one.wav")
    f2 = _wav(tmp_path / "two.wav")
    out = tmp_path / "out"
    flac = tmp_path / "x.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(flac)], check=True)
    payload = flac.read_bytes()
    calls = {"n": 0}

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        def remote_gen(self, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("container died")
            for name, _suffix, _data in kw["items"]:
                yield ("chunk", name, 0, 1, payload)

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    monkeypatch.setenv("REUSE_BATCH_MB", "0")  # one file per group

    rc = cli.main(["enhance", str(f1), str(f2), "--out-dir", str(out)])
    assert rc == 1  # one file failed, the batch went on
    man = cli._load_manifest(out)["files"]
    assert man[str(f1)]["status"] == "failed"
    assert "container died" in man[str(f1)]["error"]
    assert man[str(f2)]["status"] == "done"
    assert (out / "two.enhanced.flac").exists()


def test_a_failed_group_is_retried_once(tmp_path, monkeypatch):
    f1 = _wav(tmp_path / "one.wav")
    f2 = _wav(tmp_path / "two.wav")
    out = tmp_path / "out"
    flac = tmp_path / "x.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(flac)], check=True)
    payload = flac.read_bytes()
    retried = []

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        @property
        def run_stream(self):
            return self

        def remote_gen(self, *a, **kw):
            if "items" in kw:  # run_batch: the container dies
                raise RuntimeError("container died")
            retried.append(kw)  # the retry pass streams its result back
            half = len(payload) // 2  # two chunks: the CLI must reassemble them
            yield ("chunk", 0, 2, payload[:half])
            yield ("chunk", 1, 2, payload[half:])

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)
    monkeypatch.setenv("REUSE_BATCH_MB", "0")

    rc = cli.main(["enhance", str(f1), str(f2), "--out-dir", str(out)])
    assert rc == 0  # both recovered by the retry pass
    assert len(retried) == 2
    man = cli._load_manifest(out)["files"]
    assert man[str(f1)]["status"] == "done" and man[str(f2)]["status"] == "done"
    assert (out / "one.enhanced.flac").exists() and (out / "two.enhanced.flac").exists()


def test_preserve_tree_mirrors_the_input_folders(tmp_path, monkeypatch):
    a = tmp_path / "in" / "a"
    b = tmp_path / "in" / "b"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    fa = _wav(a / "same.wav")
    fb = _wav(b / "same.wav")
    out = tmp_path / "out"
    flac = tmp_path / "x.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(flac)], check=True)
    payload = flac.read_bytes()

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_batch(self):
            return self

        def remote_gen(self, **kw):
            for name, _suffix, _data in kw["items"]:
                yield ("chunk", name, 0, 1, payload)

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)

    rc = cli.main(["enhance", str(tmp_path / "in"), "--out-dir", str(out), "--preserve-tree"])
    assert rc == 0
    assert (out / "a" / "same.enhanced.flac").exists()
    assert (out / "b" / "same.enhanced.flac").exists()
    assert not (out / "same.enhanced-1.flac").exists()


def test_parallel_path_spawns_each_file_and_saves_results(tmp_path, monkeypatch):
    files = [_wav(tmp_path / f"f{i}.wav") for i in range(3)]
    out = tmp_path / "out"
    flac = tmp_path / "x.flac"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1",
                    str(flac)], check=True)
    payload = flac.read_bytes()
    spawned, opts, seq = [], {}, []

    class Handle:
        def __init__(self, name):
            self.name = name

        def get(self):
            seq.append("get")
            if self.name.endswith("f1.wav"):
                raise RuntimeError("container died")
            return payload

    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            opts.update(k)
            return cls

        def __call__(self):
            return self

        @property
        def run_sync(self):
            return self

        def spawn(self, data, suffix, **kw):
            seq.append("spawn")
            spawned.append(suffix)
            return Handle(next(n for n in ["f0.wav", "f1.wav", "f2.wav"]
                               if len(spawned) - 1 == int(n[1])))

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)

    rc = cli.main(["enhance", *[str(f) for f in files], "--out-dir", str(out), "--parallel", "2"])
    assert rc == 1  # f1 failed, the rest went on
    assert len(spawned) == 3 and opts.get("max_containers") == 2
    # sliding window: only `parallel` spawns are in flight before the first get
    assert seq == ["spawn", "spawn", "get", "spawn", "get", "get"], seq
    assert (out / "f0.enhanced.flac").exists()
    assert not (out / "f1.enhanced.flac").exists()
    assert (out / "f2.enhanced.flac").exists()
    man = cli._load_manifest(out)["files"]
    assert man[str(files[1])]["status"] == "failed"
    assert man[str(files[2])]["status"] == "done"


def _fake_stream_backend(monkeypatch, payload=b"RIFF-fake-wav"):
    """modal_app stand-in whose run_stream yields progress events, then bytes."""
    class FakeEnhance:
        @classmethod
        def with_options(cls, **k):
            return cls

        def __call__(self):
            return self

        @property
        def run_stream(self):
            return self

        def remote_gen(self, **kw):
            yield json.dumps({"stage": "analyzing", "sample_rate": 32000, "reason": "band-limited"})
            yield json.dumps({"stage": "decoding", "channels": 1})
            yield json.dumps({"stage": "enhancing", "progress": 0.5, "processed": 0.5,
                              "duration": 1.0, "sample_rate": 44100})
            yield json.dumps({"stage": "enhancing", "progress": 1.0, "processed": 1.0,
                              "duration": 1.0, "sample_rate": 44100})
            yield ("chunk", 0, 1, payload)

    fake = types.ModuleType("modal_app")
    fake.Enhance = FakeEnhance
    fake.app = types.SimpleNamespace(run=lambda: __import__("contextlib").nullcontext())
    monkeypatch.setitem(sys.modules, "modal_app", fake)


def test_single_file_json_result(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    dst = tmp_path / "out.wav"
    _fake_stream_backend(monkeypatch)

    rc = cli.main(["enhance", str(src), str(dst), "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["output"] == str(dst)
    assert data["audio_seconds"] == 1.0
    assert data["gpu"] == "L40S" and data["cost_usd"] >= 0
    assert dst.read_bytes() == b"RIFF-fake-wav"


def test_progress_flag_keeps_the_bar_without_a_tty(tmp_path, monkeypatch, capsys):
    src = _wav(tmp_path / "in.wav")
    _fake_stream_backend(monkeypatch)

    rc = cli.main(["enhance", str(src), str(tmp_path / "out.wav"), "--progress"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "\u2588" in err                 # forced: the console parses the bar
    assert "auto rate 32000 Hz" in err     # and the automatic choice is explained
