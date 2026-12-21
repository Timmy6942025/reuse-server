"""The batch pre-flight audit script (skills/reuse-batch/scripts/audit.py)."""
import importlib.util
import json
import shutil
import subprocess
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
    files = m.collect([str(tmp_path), str(tmp_path / "a.wav")])
    names = sorted(f.name for f in files)
    assert names == ["a.wav", "b.wav"]  # txt filtered, a.wav not duplicated


def test_probe_and_buckets(tmp_path):
    m = _load()
    _wav(tmp_path / "mono.wav", sr=16000)
    _wav(tmp_path / "dual.wav", ch=2, sr=48000, dual=True)
    _wav(tmp_path / "stereo.wav", ch=2, sr=48000, dual=False)
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    r = subprocess.run([shutil.which("python3") or "python3", str(AUDIT), str(tmp_path), "--json"],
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
