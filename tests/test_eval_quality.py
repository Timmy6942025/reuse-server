"""The quality eval harness (scripts/eval_quality.py): metric math, the fixed
reference set, the gate and REX output, with the Modal call replaced by a
local fake."""
import importlib.util
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_quality.py"

pytestmark = pytest.mark.skipif(subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
                                reason="ffmpeg not installed")


def _load():
    spec = importlib.util.spec_from_file_location("eval_quality", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        channels, sr = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, "<i2").astype(np.float64).reshape(-1, channels) / 32768.0
    return x, sr


def _write_wav(path: Path, x: np.ndarray, sr: int = 48000) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _fake_enhance(m, noise_amp: float, seconds: float = 60.0, gpu: str = "L40S",
                  cost: float = 0.03, write_candidate: bool = True,
                  gpu_seconds: float | None = None):
    calls = []

    def fake(flags, out_dir, clips):
        calls.append((list(flags), Path(out_dir), list(clips)))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_ref = list(flags) == list(m.EVALUATE.REFERENCE)
        for c in clips:
            x, sr = _read_wav(c)
            if not is_ref:
                if not write_candidate:
                    continue
                x = x + noise_amp * np.random.default_rng(1).standard_normal(x.shape)
            _write_wav(out_dir / f"{Path(c).stem}.enhanced.wav", x, sr)
        return {"out_dir": str(out_dir), "done": len(clips), "failed": 0,
                "seconds": seconds,
                "gpu_seconds": seconds * 0.75 if gpu_seconds is None else gpu_seconds,
                "gpu": gpu, "cost_usd": cost}

    return fake, calls


def _json_line(out: str) -> dict:
    return json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])


def test_metric_math():
    m = _load()
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000))[:, None]
    assert m.EVALUATE.si_sdr(x, x) > 100
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    assert 30 < m.EVALUATE.si_sdr(noisy, x) < 50
    assert m.lsd(x, x) < 1e-6
    d = m.lsd(noisy, x)
    assert 0 < d < 60
    louder = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape)
    assert m.lsd(noisy, x) < m.lsd(louder, x)
    stereo = np.repeat(x, 2, axis=1)
    assert abs(m.lsd(stereo, stereo)) < 1e-6
    assert m.lsd(x[:10], x[:10]) == 120.0


def test_reference_set_is_fixed_and_valid(tmp_path):
    m = _load()
    a = m.write_reference_set(tmp_path / "a")
    b = m.write_reference_set(tmp_path / "b")
    assert [p.name for p in a] == [p.name for p in b] == [f"{s}.wav" for s, *_ in m.REFERENCE_SET]
    for pa, pb, (_, secs, channels, _) in zip(a, b, m.REFERENCE_SET):
        assert pa.read_bytes() == pb.read_bytes()
        x, sr = _read_wav(pa)
        assert sr == m.SR
        assert x.shape == (int(round(secs * m.SR)), channels)
        assert np.max(np.abs(x)) > 0.05


def test_selftest_and_list(capsys):
    m = _load()
    assert m.main(["--selftest"]) == 0
    assert "selftest ok" in capsys.readouterr().out
    assert m.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "48 kHz bf16" in out and "gate" in out and "40" in out
    assert m.main([]) == 0  # no --run prints the list, spends nothing


def test_run_passes_gate_and_prints_rex(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, calls = _fake_enhance(m, noise_amp=0.0005, seconds=60.0, cost=0.03)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS quality gate" in out
    assert "REX" in out
    assert "SI-SDR" in out and "LSD" in out
    res = _json_line(out)
    assert res["config"] == "48 kHz bf16"
    assert res["passed"] is True
    assert res["si_sdr"] >= 40.0
    assert res["lsd"] > 0
    assert len(res["per_clip"]) == len(m.REFERENCE_SET)
    assert res["gpu_s"] == 45.0 and res["audio_s"] == 5.5
    assert res["seconds"] == 120.0
    assert res["gpu"] == "L40S"
    assert res["cost_usd"] == 0.06
    expected_rex = m.REX.rex(res["audio_s"], 45.0, m.REX.quality(res["si_sdr"]), m.REX.PRICE["L40S"])
    assert abs(res["rex"] - round(expected_rex, 2)) < 0.02
    assert len(calls) == 2
    assert calls[0][0] == list(m.EVALUATE.REFERENCE)
    assert calls[1][0] == list(m.EVALUATE.CONFIGS["48 kHz bf16"])
    assert [c.name for c in calls[0][2]] == [f"{s}.wav" for s, *_ in m.REFERENCE_SET]


def test_rex_uses_gpu_seconds_not_wall_seconds(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, _ = _fake_enhance(m, noise_amp=0.0005, seconds=60.0, gpu_seconds=20.0)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert res["gpu_s"] == 20.0
    assert res["seconds"] == 120.0
    expected = m.REX.rex(res["audio_s"], 20.0, m.REX.quality(res["si_sdr"]),
                         m.REX.PRICE["L40S"])
    assert abs(res["rex"] - round(expected, 2)) < 0.02
    assert "20.0 s GPU" in out


def test_rex_falls_back_to_wall_seconds_without_gpu_seconds(tmp_path, monkeypatch, capsys):
    m = _load()

    def fake(flags, out_dir, clips):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_ref = list(flags) == list(m.EVALUATE.REFERENCE)
        for c in clips:
            x, sr = _read_wav(c)
            if not is_ref:
                x = x + 0.0005 * np.random.default_rng(1).standard_normal(x.shape)
            _write_wav(out_dir / f"{Path(c).stem}.enhanced.wav", x, sr)
        return {"out_dir": str(out_dir), "done": len(clips), "failed": 0,
                "seconds": 60.0, "gpu": "L40S", "cost_usd": 0.03}

    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert res["gpu_s"] == 60.0
    assert res["seconds"] == 120.0


def test_run_fails_gate(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, _ = _fake_enhance(m, noise_amp=0.05)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL quality gate" in out
    res = _json_line(out)
    assert res["passed"] is False and res["si_sdr"] < 40.0


def test_gate_override(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, _ = _fake_enhance(m, noise_amp=0.05)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path), "--gate", "0"])
    assert rc == 0
    assert "PASS quality gate" in capsys.readouterr().out


def test_custom_clips_and_config(tmp_path, monkeypatch, capsys):
    m = _load()
    clip = tmp_path / "speech.wav"
    t = np.arange(48000) / 48000
    _write_wav(clip, (0.2 * np.sin(2 * np.pi * 220 * t))[:, None])
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path / "work"), "--clips", str(clip),
                 "--config", "32 kHz bf16", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert res["clips"] == ["speech.wav"]
    assert res["config"] == "32 kHz bf16"
    assert calls[1][0] == ["--sr", "32000"]
    assert res["audio_s"] == 1.0


def test_unknown_config_and_missing_clip(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    assert m.main(["--run", "--workdir", str(tmp_path), "--config", "nope"]) == 2
    assert "unknown config" in capsys.readouterr().err
    assert m.main(["--run", "--workdir", str(tmp_path), "--clips", str(tmp_path / "missing.wav")]) == 2
    assert "missing clip" in capsys.readouterr().err
    assert calls == []


def test_missing_output_is_an_error(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, _ = _fake_enhance(m, noise_amp=0.0005, write_candidate=False)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--workdir", str(tmp_path)])
    assert rc == 2
    assert "candidate output missing" in capsys.readouterr().err


def test_enhance_wrapper_runs_from_repo_root(monkeypatch, tmp_path):
    m = _load()
    seen = {}

    def fake_eval(flags, out_dir, clips):
        seen["cwd"] = Path.cwd()
        seen["out_dir"] = out_dir
        seen["clips"] = clips
        return {"seconds": 1.0, "cost_usd": 0.0, "gpu": "L40S"}

    monkeypatch.setattr(m.EVALUATE, "_enhance", fake_eval)
    m._enhance(["--sr", "48000"], Path("out"), [Path("clip.wav")])
    assert seen["cwd"] == m.ROOT
    assert seen["out_dir"] == (Path.cwd() / "out").resolve()
    assert seen["clips"] == [(Path.cwd() / "clip.wav").resolve()]
