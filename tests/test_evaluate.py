"""The evaluation harness (experiments/eval/evaluate.py): metric math and the
scoring flow, with the Modal call replaced by a local fake."""
import importlib.util
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "experiments" / "eval" / "evaluate.py"

pytestmark = pytest.mark.skipif(subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
                                reason="ffmpeg not installed")


def _load():
    spec = importlib.util.spec_from_file_location("evaluate", EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_wav(path: Path, x: np.ndarray, sr: int = 48000) -> None:
    pcm = np.clip(x * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def test_metric_math():
    m = _load()
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))[:, None]
    assert m.si_sdr(x, x) > 100                      # identical: effectively infinite
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    assert 30 < m.si_sdr(noisy, x) < 50              # ~40 dB for this noise
    assert m.si_sdr(x, x) > m.si_sdr(noisy, x)       # clean beats noisy
    assert abs(m.hf_db(x, x, 16000)) < 1e-9


def _make_clips(tmp_path: Path) -> list[Path]:
    """Generate the benchmark clips instead of relying on gitignored MP3s."""
    clips = []
    for i, secs in enumerate((2.0, 1.5)):
        p = tmp_path / f"clip{i}.wav"
        t = np.arange(int(48000 * secs)) / 48000
        x = (0.2 * np.sin(2 * np.pi * (220 + 110 * i) * t))[:, None].astype(np.float32)
        _write_wav(p, x)
        clips.append(p)
    return clips


def test_run_scores_each_config(tmp_path, monkeypatch, capsys):
    m = _load()
    clips = _make_clips(tmp_path)
    monkeypatch.setattr(m, "CLIPS", clips)

    def fake_enhance(flags, out_dir, clips=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        noisy = flags != m.REFERENCE  # the reference is clean, candidates are not
        for c in m.CLIPS:
            x = m._decode(c)
            mid = len(x) // 2
            x = x[mid:mid + 48000]  # the clips start with silence; use a real segment
            if noisy:
                x = x + 0.002 * np.random.default_rng(1).standard_normal(x.shape)
            _write_wav(out_dir / f"{c.stem}.enhanced.wav", x)
        return {"out_dir": str(out_dir), "done": len(m.CLIPS), "failed": 0,
                "seconds": 60.0, "gpu": "L40S", "cost_usd": 0.03}

    monkeypatch.setattr(m, "_enhance", fake_enhance)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--clips", *map(str, clips),
                 "--configs", "48 kHz bf16"])
    out = capsys.readouterr().out
    assert rc == 0
    row = json.loads([ln for ln in out.splitlines() if ln.startswith('{"name"')][-1])
    assert row["name"] == "48 kHz bf16"
    assert row["gpu_s"] == 60.0 and row["audio_s"] > 0
    assert 0 < row["si_sdr"] < 60          # scored against the clean reference
    assert "REX" in out                    # the REX table came along


def test_repeat_reports_the_median_time(tmp_path, monkeypatch, capsys):
    m = _load()
    clips = _make_clips(tmp_path)
    monkeypatch.setattr(m, "CLIPS", clips)
    durations = iter([99.0, 10.0, 30.0, 20.0])  # reference first; config median must be 20
    calls = []

    def fake_enhance(flags, out_dir, clips=None):
        calls.append(flags)
        out_dir.mkdir(parents=True, exist_ok=True)
        for c in m.CLIPS:
            x = m._decode(c)
            _write_wav(out_dir / f"{c.stem}.enhanced.wav", x[len(x) // 2:len(x) // 2 + 4800])
        return {"out_dir": str(out_dir), "done": len(m.CLIPS), "failed": 0,
                "seconds": next(durations), "gpu": "L40S", "cost_usd": 0.01}

    monkeypatch.setattr(m, "_enhance", fake_enhance)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--clips", *map(str, clips),
                 "--configs", "no overlap", "--repeat", "3"])
    assert rc == 0
    row = json.loads([ln for ln in capsys.readouterr().out.splitlines()
                      if ln.startswith('{"name"')][-1])
    assert row["gpu_s"] == 20.0
    assert len(calls) == 1 + 3             # the reference once, then the config three times
