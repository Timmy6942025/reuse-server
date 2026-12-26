"""The objective metric library and CLI (scripts/eval_metrics.py)."""
import importlib.util
import json
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "eval_metrics.py"

pytestmark = pytest.mark.skipif(
    subprocess.run(["ffmpeg", "-version"], capture_output=True).returncode != 0,
    reason="ffmpeg not installed")


def _load():
    spec = importlib.util.spec_from_file_location("eval_metrics", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_wav(path: Path, x: np.ndarray, sr: int = 48000) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _speech(n: int, sr: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    f0 = 130.0 + 12.0 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = np.zeros(n)
    for k in range(1, 25):
        x += np.sin(k * phase + 0.3 * k) / k ** 1.1
    env = 0.15 + 0.85 * np.clip(np.sin(2 * np.pi * 3.5 * t) ** 2, 0, 1) ** 0.7
    x = x * env + 0.01 * rng.standard_normal(n)
    return x / max(np.max(np.abs(x)), 1e-9) * 0.3


def test_metric_math():
    m = _load()
    sr = 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr))[:, None]
    assert m.si_sdr(x, x) > 100
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    assert 30 < m.si_sdr(noisy, x) < 50
    assert m.lsd(x, x) < 1e-6
    assert 0 < m.lsd(noisy, x) < 60
    louder = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape)
    assert m.lsd(noisy, x) < m.lsd(louder, x)
    assert abs(m.hf_db(x, x, sr)) < 1e-9
    assert m.max_abs_diff(x, x) == 0.0
    assert m.snr_db(x, x) > 100
    assert m.snr_db(noisy, x) < m.snr_db(x, x)


def test_stoi_and_pesq_behaviour():
    m = _load()
    sr = 16000
    speech = _speech(sr, sr)
    assert m.stoi(speech, speech, sr) > 0.99
    noisy = speech + 0.05 * np.random.default_rng(2).standard_normal(len(speech))
    assert m.stoi(noisy, speech, sr) < m.stoi(speech, speech, sr)
    p_clean, err = m.pesq_score(speech, speech, sr)
    assert err is None and p_clean > 4.0
    p_noisy, err = m.pesq_score(speech, noisy, sr)
    assert err is None and p_noisy < p_clean
    # 48 kHz inputs are resampled to 16 kHz for PESQ and 10 kHz for STOI
    sr48 = 48000
    s48 = _speech(sr48, sr48)
    p48, err = m.pesq_score(s48, s48, sr48)
    assert err is None and p48 > 4.0
    assert m.stoi(s48, s48, sr48) > 0.99


def test_stoi_short_signals_return_sentinel_instead_of_raising():
    m = _load()
    for n in (1, 10, 64, 100, 256, 300, 400):
        x = 0.1 * np.ones(n)
        for sr in (10000, 16000, 48000):
            assert m.stoi(x, x, sr) == 1e-5, (n, sr)
    res = m.score_pair(0.1 * np.ones(100), 0.1 * np.ones(100), 16000, "clean", ["stoi"])
    assert res["stoi"]["value"] == 1e-5
    assert res["stoi"]["error"] is None


def test_score_pair_labels_reference_and_applicability():
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    noisy = x + 0.01 * np.random.default_rng(3).standard_normal(len(x))
    clean = m.score_pair(noisy, x, sr, "clean")
    assert set(clean) == {"si_sdr", "lsd", "stoi", "pesq", "hf_db", "snr_db"}
    assert all(v["reference"] == "clean" for v in clean.values())
    assert "max_abs" not in clean
    fp32 = m.score_pair(noisy, x, sr, "fp32")
    assert set(fp32) == {"si_sdr", "lsd", "stoi", "pesq", "hf_db", "max_abs"}
    assert all(v["reference"] == "fp32" for v in fp32.values())
    assert "snr_db" not in fp32
    prod = m.score_pair(noisy, x, sr, "production")
    assert all(v["reference"] == "production" for v in prod.values())
    with pytest.raises(ValueError):
        m.score_pair(noisy, x, sr, "nope")


def test_decode_and_probe_round_trip(tmp_path):
    m = _load()
    sr = 48000
    x = _speech(sr // 2, sr)
    p = tmp_path / "clip.wav"
    _write_wav(p, x, sr)
    y, sr2 = m.decode(p)
    assert sr2 == sr and y.shape == (len(x), 1)
    assert np.max(np.abs(y[:, 0] - x)) < 1e-3
    dur, ch = m.probe(p)
    assert abs(dur - 0.5) < 0.02 and ch == 1


def test_cli_list_and_selftest(capsys):
    m = _load()
    assert m.main(["--selftest"]) == 0
    assert "selftest ok" in capsys.readouterr().out
    assert m.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert "clean" in out and "fp32" in out and "production" in out
    assert "si_sdr" in out and "pesq" in out and "stoi" in out
    assert m.main([]) == 0  # no scoring args prints the list, spends nothing


def test_cli_scores_pair_and_dirs(tmp_path, capsys):
    m = _load()
    sr = 16000
    clean = _speech(sr, sr)
    noisy = clean + 0.01 * np.random.default_rng(4).standard_normal(len(clean))
    cand = tmp_path / "cand.wav"
    ref = tmp_path / "clean.wav"
    _write_wav(cand, noisy, sr)
    _write_wav(ref, clean, sr)
    rc = m.main(["--cand", str(cand), "--ref", str(ref), "--ref-kind", "clean", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])
    assert res["ref_kind"] == "clean"
    assert res["metrics"]["si_sdr"]["reference"] == "clean"
    assert res["metrics"]["si_sdr"]["value"] > 0
    assert "vs clean" in out

    cdir, rdir = tmp_path / "cand_dir", tmp_path / "ref_dir"
    cdir.mkdir()
    rdir.mkdir()
    _write_wav(cdir / "a.enhanced.wav", noisy, sr)
    _write_wav(rdir / "a.wav", clean, sr)
    rc = m.main(["--cand-dir", str(cdir), "--ref-dir", str(rdir), "--ref-kind", "clean",
                 "--metrics", "si_sdr,lsd", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])
    assert len(res["rows"]) == 1 and res["rows"][0]["name"] == "a.enhanced.wav"
    assert set(res["rows"][0]["metrics"]) == {"si_sdr", "lsd"}


def test_cli_dir_mode_ignores_non_audio_and_reports_mismatch(tmp_path, capsys):
    m = _load()
    sr = 16000
    clean = _speech(sr, sr)
    noisy = clean + 0.01 * np.random.default_rng(5).standard_normal(len(clean))
    cdir, rdir = tmp_path / "cand_dir", tmp_path / "ref_dir"
    cdir.mkdir()
    rdir.mkdir()
    _write_wav(cdir / "a.enhanced.wav", noisy, sr)
    _write_wav(rdir / "a.wav", clean, sr)
    for d in (cdir, rdir):
        (d / "manifest.json").write_text("{}")
        (d / ".DS_Store").write_bytes(b"\x00")
    rc = m.main(["--cand-dir", str(cdir), "--ref-dir", str(rdir), "--ref-kind", "clean",
                 "--metrics", "si_sdr", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    res = json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])
    assert [r["name"] for r in res["rows"]] == ["a.enhanced.wav"]

    bad_dir = tmp_path / "bad_dir"
    bad_dir.mkdir()
    _write_wav(bad_dir / "b.enhanced.wav", noisy, 48000)
    _write_wav(rdir / "b.wav", clean, sr)
    rc = m.main(["--cand-dir", str(bad_dir), "--ref-dir", str(rdir), "--ref-kind", "clean",
                 "--metrics", "si_sdr"])
    assert rc == 2
    assert "sample rate mismatch" in capsys.readouterr().err


def test_cli_errors(tmp_path, capsys):
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    p = tmp_path / "a.wav"
    _write_wav(p, x, sr)
    assert m.main(["--cand", str(p), "--ref", str(p), "--ref-kind", "clean",
                   "--metrics", "nope"]) == 2
    assert "unknown metric" in capsys.readouterr().err
    assert m.main(["--cand", str(p), "--ref", str(p)]) == 2
    assert "--ref-kind" in capsys.readouterr().err
    assert m.main(["--cand", str(tmp_path / "missing.wav"), "--ref", str(p),
                   "--ref-kind", "clean"]) == 2
    assert m.main(["--cand-dir", str(tmp_path), "--ref-dir", str(tmp_path / "empty"),
                   "--ref-kind", "clean"]) == 2
