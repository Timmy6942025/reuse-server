"""The batch pre-flight audit script (skills/reuse-batch/scripts/audit.py)."""
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
AUDIT = ROOT / "skills" / "reuse-batch" / "scripts" / "audit.py"

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed")


def _load():
    spec = importlib.util.spec_from_file_location("batch_audit", AUDIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _wav(path: Path, secs: float = 1.0, ch: int = 1, sr: int = 16000, dual: bool = False):
    import soundfile as sf
    t = np.arange(int(sr * secs)) / sr
    x = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    if ch == 1:
        sf.write(path, x, sr)
    else:
        second = x if dual else 0.2 * np.sin(2 * np.pi * 330 * t).astype(np.float32)
        sf.write(path, np.stack([x, second], axis=1), sr)


def test_collect_dedupes_and_filters(tmp_path):
    m = _load()
    _wav(tmp_path / "a.wav")
    _wav(tmp_path / "b.wav")
    (tmp_path / "notes.txt").write_text("not media")
    files, skipped = m.collect([str(tmp_path), str(tmp_path / "a.wav")])
    names = sorted(f.name for f in files)
    assert names == ["a.wav", "b.wav"]  # txt filtered, a.wav not duplicated
    assert skipped == 0


def test_probe_and_buckets(tmp_path):
    m = _load()
    _wav(tmp_path / "mono.wav", sr=16000)
    _wav(tmp_path / "dual.wav", ch=2, sr=48000, dual=True)
    _wav(tmp_path / "stereo.wav", ch=2, sr=48000, dual=False)
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    r = subprocess.run([sys.executable, str(AUDIT), str(tmp_path), "--json"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = json.loads(r.stdout)
    assert data["files"] == 4  # 3 readable + broken.wav (reported in failed)
    assert any("broken.wav" in p for p in data["failed"])  # unreadable is reported, not fatal
    assert data["seconds"] > 0
    chans = {b["ch"] for b in data["buckets"]}
    assert 1 in chans and 2 in chans
    assert any(b["dual_mono"] for b in data["buckets"])
    assert any((not b["dual_mono"]) and b["ch"] == 2 for b in data["buckets"])


def _json_report(path):
    r = subprocess.run([sys.executable, str(AUDIT), str(path), "--json"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_previous_outputs_are_skipped(tmp_path):
    m = _load()
    _wav(tmp_path / "a.wav")
    _wav(tmp_path / "a.enhanced.flac", secs=1.0)
    _wav(tmp_path / "a.enhanced-1.flac", secs=1.0)
    done = tmp_path / "enhanced"
    done.mkdir()
    (done / ".reuse-batch.json").write_text('{"files": {}}')
    _wav(done / "old.wav")
    files, skipped = m.collect([str(tmp_path)])
    assert [f.name for f in files] == ["a.wav"]
    assert skipped == 3  # *.enhanced.* files and everything a manifest folder holds
    kept, _ = m.collect([str(tmp_path)], include_enhanced=True)
    assert len(kept) == 4


def test_video_is_priced_for_its_audio_track(tmp_path):
    clip = tmp_path / "clip.mp4"
    r = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=10",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest",
         "-c:v", "libx264", "-c:a", "aac", str(clip)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    data = _json_report(tmp_path)
    assert data["seconds"] == pytest.approx(2.0, abs=0.2)  # not the 10 s of picture


def test_identical_multichannel_channels_are_one_pass(tmp_path):
    m = _load()
    import soundfile as sf
    sr, secs, ch = 48000, 1.0, 6
    t = np.arange(int(sr * secs)) / sr
    x = 0.2 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    same = np.stack([x] * ch, axis=1)
    sf.write(tmp_path / "multi_same.flac", same, sr)
    diff = np.stack([x if i % 2 == 0 else 0.2 * np.sin(2 * np.pi * 660 * t).astype(np.float32)
                     for i in range(ch)], axis=1)
    sf.write(tmp_path / "multi_differ.flac", diff, sr)
    data = _json_report(tmp_path)
    by_name_ch = {b["ch"]: b for b in data["buckets"]} if len(data["buckets"]) == 1 else None
    assert by_name_ch is None  # two 6-channel buckets: one pass, six passes
    same_b = next(b for b in data["buckets"] if b["dual_mono"])
    diff_b = next(b for b in data["buckets"] if not b["dual_mono"] and b["ch"] == 6)
    assert same_b["one_pass"] is True
    assert diff_b["one_pass"] is False
    # six different channels cost three stereo passes; identical ones cost 0.59
    assert diff_b["gpu_seconds"] == pytest.approx(
        3 * same_b["gpu_seconds"] / m.C.MONO_FACTOR, rel=0.15)


def test_cost_fields_price_the_archive(tmp_path):
    m = _load()
    _wav(tmp_path / "a.wav", secs=30.0, sr=48000, ch=1)
    data = _json_report(tmp_path)
    for key in ("estimated_gpu_seconds", "estimated_cost_usd", "output_gb",
                "estimated_startup_seconds", "estimated_wall_seconds"):
        assert key in data
    assert data["estimated_gpu_seconds"] > 0
    assert data["estimated_cost_usd"] > 0
    assert data["output_gb"] > 0
    # 2 s of mono 48 kHz: one pass at the 16 kHz row only if the file were 16 k
    assert data["buckets"][0]["rate"] == 48000
    assert data["estimated_gpu_seconds"] == pytest.approx(
        30.0 * m.C.RTF_48K[48000] * m.C.MONO_FACTOR, abs=0.06)


def test_corrupt_stream_without_rate_or_channels_is_unreadable(tmp_path, monkeypatch):
    m = _load()
    bad = tmp_path / "ghost.wav"
    bad.write_bytes(b"RIFF....WAVE")

    class R:
        returncode = 0
        stdout = json.dumps({"streams": [{"codec_name": "pcm_s16le", "sample_rate": "0",
                                          "channels": "0"}],
                             "format": {"duration": "0.000000"}})
        stderr = ""

    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: R())
    assert m.probe(bad) is None


def test_embedded_constants_match_the_cli_model():
    import batch_cost
    m = _load()
    fb = m._Fallback
    for name in ("GPU_PRICE", "STARTUP_S", "CPU_RAM_FACTOR", "RTF_48K", "MONO_FACTOR",
                 "PER_FILE_CPU_S", "CPU_S_PER_AUDIO_S", "GB_PER_HOUR"):
        assert getattr(fb, name) == getattr(batch_cost, name), name
