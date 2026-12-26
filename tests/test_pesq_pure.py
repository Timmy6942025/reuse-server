"""The bundled pure-NumPy PESQ implementation (scripts/pesq_pure.py).

Checks the metric behavior (clean > noisy, delay alignment, gain invariance,
narrowband mode, error handling) and, when the reference ``pesq`` package is
installed, agreement with it.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "pesq_pure.py"


def _load():
    spec = importlib.util.spec_from_file_location("pesq_pure", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def test_clean_scores_high_and_noise_lowers_it():
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    clean = m.pesq(x, x, sr, "wb")
    assert clean > 4.0, clean
    noisy = x + 0.05 * np.random.default_rng(1).standard_normal(len(x))
    assert m.pesq(x, noisy, sr, "wb") < clean - 0.5


def test_delay_is_aligned():
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    delayed = np.concatenate([np.zeros(160), x[:-160]])
    score = m.pesq(x, delayed, sr, "wb")
    assert score > 4.0, score


def test_gain_is_normalised():
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    noisy = x + 0.02 * np.random.default_rng(2).standard_normal(len(x))
    a = m.pesq(x, noisy, sr, "wb")
    b = m.pesq(x, 0.4 * noisy, sr, "wb")
    assert abs(a - b) < 0.02, (a, b)


def test_narrowband_mode():
    m = _load()
    sr = 8000
    x = _speech(sr, sr)
    clean = m.pesq(x, x, sr, "nb")
    assert clean > 4.0, clean
    noisy = x + 0.05 * np.random.default_rng(3).standard_normal(len(x))
    assert m.pesq(x, noisy, sr, "nb") < clean - 0.5


def test_errors():
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    with pytest.raises(m.PesqError):
        m.pesq(x[:1000], x[:1000], sr, "wb")  # < 0.25 s
    with pytest.raises(m.PesqError):
        m.pesq(x, x[:-10], sr, "wb")  # length mismatch
    with pytest.raises(m.PesqError):
        m.pesq(np.zeros(sr), np.zeros(sr), sr, "wb")  # silent
    with pytest.raises(m.PesqError):
        m.pesq(x, x, 8000, "wb")  # wideband needs 16 kHz
    with pytest.raises(m.PesqError):
        m.pesq(x, x, 44100, "wb")  # unsupported rate


def test_dc_block_removes_interior_dc_offset():
    m = _load()
    p = m._Params(16000, "wb")
    info = m._new_signal(np.ones(16000), p)
    data = info["data"].copy()
    nsamples = info["Nsamples"]
    data[:] = 1.0
    m._dc_block(data, nsamples, p)
    interior = data[p.sb:nsamples - p.sb]
    assert abs(float(interior.mean())) < 1e-9, float(interior.mean())


def test_matches_reference_package_when_installed():
    pesq_pkg = pytest.importorskip("pesq")
    m = _load()
    sr = 16000
    x = _speech(sr, sr)
    rng = np.random.default_rng(4)
    cases = {
        "clean": x.copy(),
        "noise": x + 0.03 * rng.standard_normal(len(x)),
        "lowpass": np.convolve(x, np.hanning(31) / np.hanning(31).sum(), "same"),
        "delay": np.concatenate([np.zeros(160), x[:-160]]),
    }
    for name, deg in cases.items():
        ours = m.pesq(x, deg, sr, "wb")
        ref = float(pesq_pkg.pesq(sr, x.astype(np.float32), deg.astype(np.float32), "wb"))
        assert abs(ours - ref) < 0.05, (name, ours, ref)
