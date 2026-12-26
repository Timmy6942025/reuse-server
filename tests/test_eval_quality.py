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


def _real_suite(tmp_path, names=("clean-a", "noisy-b", "clipped-c"), sr=16000, secs=1.0):
    clips_dir = tmp_path / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(sr * secs)) / sr
    cats = {"clean-a": "clean", "noisy-b": "noisy", "clipped-c": "clipped"}
    clips = []
    for i, name in enumerate(names):
        x = (0.2 * np.sin(2 * np.pi * (220 + 40 * i) * t))[:, None]
        _write_wav(clips_dir / f"{name}.wav", x, sr)
        clips.append({
            "name": name, "category": cats.get(name, "clean"), "description": "test",
            "duration_s": secs, "channels": 1, "sample_rate": sr,
            "source": {"kind": "url", "url": f"https://example.com/{name}.wav",
                       "sha256": "0" * 64, "dataset_name": "test source",
                       "license": "CC0", "attribution": "test fixture"},
            "transform": {"type": "trim", "start_s": 0.0, "duration_s": secs},
        })
    manifest = {"version": 1, "name": "test real suite", "clip_dir": str(clips_dir),
                "normalize_peak": 0.9, "gate_db": 40.0,
                "categories": ["clean", "noisy", "reverberant", "clipped",
                               "multilingual", "wideband"],
                "clips": clips}
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path, clips_dir


def _fake_enhance_by_config(m, amps):
    calls = []

    def fake(flags, out_dir, clips):
        calls.append(list(flags))
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_ref = list(flags) == list(m.EVALUATE.REFERENCE)
        amp = 0.0 if is_ref else amps.get(tuple(flags), 0.001)
        for c in clips:
            x, sr = _read_wav(c)
            if amp:
                x = x + amp * np.random.default_rng(1).standard_normal(x.shape)
            _write_wav(out_dir / f"{Path(c).stem}.enhanced.wav", x, sr)
        return {"out_dir": str(out_dir), "done": len(clips), "failed": 0,
                "seconds": 30.0, "gpu_seconds": 20.0, "gpu": "L40S", "cost_usd": 0.02}

    return fake, calls


def test_real_suite_run_with_fake_enhance(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, clips_dir = _real_suite(tmp_path)
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS quality gate" in out
    assert "worst by category" in out
    assert "comparison: candidate" in out
    res = _json_line(out)
    assert res["suite"] == "real"
    assert res["manifest"] == str(manifest)
    assert res["clips"] == ["clean-a.wav", "noisy-b.wav", "clipped-c.wav"]
    assert len(res["per_clip"]) == 3
    assert {r["category"] for r in res["per_clip"]} == {"clean", "noisy", "clipped"}
    assert set(res["worst_by_category"]) == {"clean", "noisy", "clipped"}
    for cat, info in res["worst_by_category"].items():
        assert info["clips"] == 1
        assert info["worst_si_sdr"] == info["mean_si_sdr"]
        assert info["worst_clip"].endswith(".wav")
    assert res["worst_clip"] in res["clips"]
    assert res["comparison"]["reference"].startswith("fp32 reference output")
    assert "not clean speech" in res["comparison"]["ground_truth"]
    assert res["comparison"]["production"] == "48 kHz bf16"
    assert res["production"] is None and res["samples_dir"] is None
    assert res["audio_s"] == 3.0
    assert len(calls) == 2


def test_real_suite_missing_clips_hint(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, clips_dir = _real_suite(tmp_path)
    for p in clips_dir.glob("*.wav"):
        p.unlink()
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--workdir", str(tmp_path / "work")])
    err = capsys.readouterr().err
    assert rc == 2
    assert "missing real-suite clip" in err
    assert "fetch_eval_suite.py" in err
    assert calls == []


def test_real_suite_fetch_flag_and_fetch_only(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, clips_dir = _real_suite(tmp_path)
    for p in clips_dir.glob("*.wav"):
        p.unlink()
    fetched = []

    def fake_fetch(manifest_path=None, out_dir=None, force=False, quiet=False):
        fetched.append((manifest_path, out_dir, force))
        clips_dir.mkdir(parents=True, exist_ok=True)
        t = np.arange(16000) / 16000
        for name in ("clean-a", "noisy-b", "clipped-c"):
            _write_wav(clips_dir / f"{name}.wav", (0.2 * np.sin(2 * np.pi * 220 * t))[:, None], 16000)
        return sorted(clips_dir.glob("*.wav"))

    monkeypatch.setattr(m.FETCH, "fetch_suite", fake_fetch)
    rc = m.main(["--suite", "real", "--fetch", "--manifest", str(manifest)])
    assert rc == 0
    assert "built 3 clips" in capsys.readouterr().out
    assert fetched and fetched[-1][0] == str(manifest)
    for p in clips_dir.glob("*.wav"):
        p.unlink()
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--fetch", "--manifest", str(manifest),
                 "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert len(fetched) == 2
    assert _json_line(out)["suite"] == "real"
    assert len(calls) == 2


def test_real_suite_fetch_runtime_error_is_reported(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    for p in (tmp_path / "clips").glob("*.wav"):
        p.unlink()

    def boom(manifest_path=None, out_dir=None, force=False, quiet=False):
        raise RuntimeError("download failed: https://example.com/x.wav")

    monkeypatch.setattr(m.FETCH, "fetch_suite", boom)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest), "--fetch"])
    assert rc == 2
    assert "download failed" in capsys.readouterr().err


def test_real_suite_gate_fail(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    fake, _ = _fake_enhance(m, noise_amp=0.05)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL quality gate" in out
    res = _json_line(out)
    assert res["passed"] is False and res["si_sdr"] < 40.0
    assert all(info["worst_si_sdr"] < 40.0 for info in res["worst_by_category"].values())


def test_compare_production_runs_third_config(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    fake, calls = _fake_enhance_by_config(m, {
        ("--sr", "32000"): 0.0005,
        ("--sr", "48000"): 0.002,
    })
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--config", "32 kHz bf16", "--compare-production",
                 "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "vs production" in out
    res = _json_line(out)
    assert len(calls) == 3
    assert calls[0] == list(m.EVALUATE.REFERENCE)
    assert calls[1] == ["--sr", "32000"]
    assert calls[2] == ["--sr", "48000"]
    prod = res["production"]
    assert prod["config"] == "48 kHz bf16" and prod["same_as_candidate"] is False
    assert prod["worst_vs_production_si_sdr"] > 30
    assert prod["worst_vs_production_lsd"] > 0
    assert prod["worst_production_si_sdr"] > 30
    for r in res["per_clip"]:
        assert "vs_production_si_sdr" in r and "production_si_sdr" in r
    assert res["cost_usd"] == 0.06
    assert res["seconds"] == 90.0


def test_compare_production_same_config_skips_extra_run(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--compare-production", "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert len(calls) == 2
    assert res["production"]["same_as_candidate"] is True
    assert res["production"]["per_clip"] == []
    assert "vs production" not in out


def test_save_samples_writes_listening_files(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    fake, calls = _fake_enhance_by_config(m, {
        ("--sr", "32000"): 0.0005,
        ("--sr", "48000"): 0.002,
    })
    monkeypatch.setattr(m, "_enhance", fake)
    samples = tmp_path / "samples"
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--config", "32 kHz bf16", "--save-samples", str(samples),
                 "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert res["samples_dir"] == str(samples)
    assert len(calls) == 3
    for name in ("clean-a", "noisy-b", "clipped-c"):
        d = samples / name
        assert (d / "input.wav").is_file()
        assert (d / "reference_fp32.wav").is_file()
        assert (d / "candidate_32-khz-bf16.wav").is_file()
        assert (d / "production_48-khz-bf16.wav").is_file()
    md = (samples / "listening.md").read_text(encoding="utf-8")
    assert "Listening comparison" in md
    assert "clean-a" in md and "clipped-c" in md
    assert "fp32 reference output" in md
    assert "vs production" in md
    data = json.loads((samples / "samples.json").read_text(encoding="utf-8"))
    assert data["candidate"] == "32 kHz bf16" and data["production"] == "48 kHz bf16"
    assert len(data["clips"]) == 3


def test_save_samples_same_config_has_no_production_copy(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    samples = tmp_path / "samples"
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--save-samples", str(samples), "--workdir", str(tmp_path / "work")])
    assert rc == 0
    assert len(calls) == 2
    d = samples / "clean-a"
    assert (d / "candidate_48-khz-bf16.wav").is_file()
    assert not (d / "production_48-khz-bf16.wav").exists()
    md = (samples / "listening.md").read_text(encoding="utf-8")
    assert "candidate_48-khz-bf16.wav" in md
    assert "production_48-khz-bf16.wav" not in md


def test_list_real_suite(capsys):
    m = _load()
    assert m.main(["--list", "--suite", "real"]) == 0
    out = capsys.readouterr().out
    for cat in ("clean", "noisy", "reverberant", "clipped", "multilingual", "wideband"):
        assert cat in out
    assert "CC BY 4.0" in out and "LibriVox" in out and "gate" in out
    assert "clean-librispeech-1272" in out


def test_manifest_errors_in_run(tmp_path, monkeypatch, capsys):
    m = _load()
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    assert m.main(["--run", "--suite", "real", "--manifest", str(tmp_path / "nope.json")]) == 2
    assert "manifest not found" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 1}), encoding="utf-8")
    assert m.main(["--run", "--suite", "real", "--manifest", str(bad)]) == 2
    assert "clips" in capsys.readouterr().err
    assert calls == []


def test_clips_override_real_suite(tmp_path, monkeypatch, capsys):
    m = _load()
    manifest, _ = _real_suite(tmp_path)
    clip = tmp_path / "single.wav"
    t = np.arange(16000) / 16000
    _write_wav(clip, (0.2 * np.sin(2 * np.pi * 220 * t))[:, None], 16000)
    fake, calls = _fake_enhance(m, noise_amp=0.0005)
    monkeypatch.setattr(m, "_enhance", fake)
    rc = m.main(["--run", "--suite", "real", "--manifest", str(manifest),
                 "--clips", str(clip), "--workdir", str(tmp_path / "work"), "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = _json_line(out)
    assert res["suite"] == "clips"
    assert res["clips"] == ["single.wav"]
    assert len(calls) == 2


def test_evaluate_gate_and_categories():
    m = _load()
    rows = [
        {"name": "a.wav", "category": "clean", "si_sdr": 46.0, "lsd": 0.05},
        {"name": "b.wav", "category": "noisy", "si_sdr": 41.0, "lsd": 0.20},
        {"name": "c.wav", "category": "noisy", "si_sdr": 39.99, "lsd": 0.30},
    ]
    g = m.evaluate_gate(rows, 40.0)
    assert g["passed"] is False
    assert g["si_sdr"] == 39.99 and g["worst_clip"] == "c.wav"
    assert g["lsd"] == 0.3 and g["worst_lsd_clip"] == "c.wav"
    assert m.evaluate_gate(rows, 39.0)["passed"] is True
    assert m.evaluate_gate(rows[:2], 40.0)["passed"] is True
    with pytest.raises(ValueError, match="no clips"):
        m.evaluate_gate([], 40.0)
    cats = m.summarize_categories(rows)
    assert cats["clean"]["worst_si_sdr"] == 46.0
    assert cats["noisy"]["worst_si_sdr"] == 39.99 and cats["noisy"]["worst_clip"] == "c.wav"
    assert cats["noisy"]["mean_si_sdr"] == 40.5
    assert cats["noisy"]["worst_lsd"] == 0.3 and cats["noisy"]["clips"] == 2
