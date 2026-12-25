"""Objective quality metrics for the overlap/OLA experiments (REUS-66).

Every metric is computed against an explicitly named reference; callers must
label which reference each number uses:

- `si_sdr(cand, ref)`      scale-invariant SDR, dB, higher is better
- `lsd(cand, ref)`         log-spectral distance, dB, lower is better
- `pesq_wb(cand, ref, sr)` PESQ wideband (16 kHz) / narrowband (8 kHz), higher
- `stoi(cand, ref, sr)`    short-time objective intelligibility, higher
- `hf_db(cand, ref, sr)`   high-band (>= 12 kHz) energy difference, dB
- `frame_si_sdr(...)`      worst / mean 1 s and 0.25 s frame SI-SDR, dB
- `boundary_discontinuity` max |sample diff| at chunk seams vs the signal's
                           own 99.9th-percentile |diff|

`score_pair(cand, ref, sr, boundaries=...)` returns all of them in one dict.
Run `python experiments/overlap/metrics_exp.py --selftest` (free, CPU only).
"""
from __future__ import annotations

import argparse
import math
import sys
from math import gcd
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=1) if x.ndim > 1 else x


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float64)
    from scipy.signal import resample_poly
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(x, dtype=np.float64), sr_out // g, sr_in // g)


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB (higher is better)."""
    r = np.asarray(ref, np.float64).ravel()
    c = np.asarray(cand, np.float64).ravel()
    n = min(len(r), len(c))
    if n == 0:
        return -120.0
    r, c = r[:n], c[:n]
    alpha = float(np.dot(c, r)) / max(float(np.dot(r, r)), 1e-12)
    target = alpha * r
    err = c - target
    return float(10 * np.log10(max(np.sum(target ** 2), 1e-12) / max(np.sum(err ** 2), 1e-12)))


def lsd(cand: np.ndarray, ref: np.ndarray, n_fft: int = 2048, hop: int = 512,
        floor_db: float = -60.0) -> float:
    """Log-spectral distance in dB (lower is better), mono mix."""
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n < 64:
        return 120.0
    c, r = c[:n], r[:n]
    if n < n_fft:
        n_fft = max(64, 1 << int(np.floor(np.log2(n))))
        hop = max(1, n_fft // 4)
    win = np.hanning(n_fft)
    fc = np.lib.stride_tricks.sliding_window_view(c, n_fft)[::hop]
    fr = np.lib.stride_tricks.sliding_window_view(r, n_fft)[::hop]
    if len(fc) == 0:
        return 120.0
    mc = np.abs(np.fft.rfft(fc * win, axis=1))
    mr = np.abs(np.fft.rfft(fr * win, axis=1))
    scale = 10 ** (floor_db / 20)
    floor_c = np.maximum(mc.max(axis=1, keepdims=True) * scale, 1e-12)
    floor_r = np.maximum(mr.max(axis=1, keepdims=True) * scale, 1e-12)
    diff = 20.0 * np.log10(np.maximum(mc, floor_c)) - 20.0 * np.log10(np.maximum(mr, floor_r))
    return float(np.mean(np.sqrt(np.mean(diff ** 2, axis=1))))


def pesq_wb(cand: np.ndarray, ref: np.ndarray, sr: int) -> float:
    """PESQ (WB at 16 kHz, NB at 8 kHz) on the mono mix; NaN if unavailable."""
    try:
        from pesq import pesq
    except Exception:
        return float("nan")
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n < sr // 2:
        return float("nan")
    c, r = c[:n], r[:n]
    try:
        if sr <= 8000:
            c8 = _resample(c, sr, 8000)
            r8 = _resample(r, sr, 8000)
            return float(pesq(8000, r8, c8, "nb"))
        c16 = _resample(c, sr, 16000)
        r16 = _resample(r, sr, 16000)
        return float(pesq(16000, r16, c16, "wb"))
    except Exception:
        return float("nan")


def stoi_score(cand: np.ndarray, ref: np.ndarray, sr: int) -> float:
    """STOI on the mono mix at 10 kHz; NaN if unavailable."""
    try:
        from pystoi import stoi
    except Exception:
        return float("nan")
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n < sr // 2:
        return float("nan")
    c, r = c[:n], r[:n]
    try:
        c10 = _resample(c, sr, 10000)
        r10 = _resample(r, sr, 10000)
        return float(stoi(r10, c10, 10000, extended=False))
    except Exception:
        return float("nan")


def hf_db(cand: np.ndarray, ref: np.ndarray, sr: int, lo: float = 12000.0) -> float:
    """High-band energy difference vs reference (dB); catches a lost top end."""
    def band(x):
        m = _mono(x)
        if len(m) < 4096:
            return -120.0
        spec = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
        freqs = np.fft.rfftfreq(len(m), 1 / sr)
        return float(10 * np.log10(max(spec[freqs >= lo].sum(), 1e-12)))
    return band(cand) - band(ref)


def frame_si_sdr(cand: np.ndarray, ref: np.ndarray, sr: int,
                 frame_s: float = 1.0, floor_dbfs: float = -60.0) -> dict:
    """Worst / mean frame SI-SDR over frames where the reference is not silent."""
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    c, r = c[:n], r[:n]
    fl = max(1, int(round(frame_s * sr)))
    thr = 10 ** (floor_dbfs / 20.0)
    vals = []
    for s0 in range(0, n - fl + 1, fl):
        rf = r[s0:s0 + fl]
        if float(np.sqrt(np.mean(rf ** 2))) < thr:
            continue
        vals.append(si_sdr(c[s0:s0 + fl], rf))
    if not vals:
        return {"min": float("nan"), "mean": float("nan"), "n": 0}
    return {"min": float(min(vals)), "mean": float(np.mean(vals)), "n": len(vals)}


def seam_si_sdr(cand: np.ndarray, ref: np.ndarray, sr: int,
                boundaries: list[int], half_s: float = 0.5) -> dict:
    """Worst SI-SDR over a window centred on each chunk seam."""
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    c, r = c[:n], r[:n]
    h = max(1, int(round(half_s * sr)))
    vals = []
    for b in boundaries:
        a, z = max(0, b - h), min(n, b + h)
        if z - a > 1:
            vals.append(si_sdr(c[a:z], r[a:z]))
    if not vals:
        return {"min": float("nan"), "mean": float("nan"), "n": 0}
    return {"min": float(min(vals)), "mean": float(np.mean(vals)), "n": len(vals)}


def boundary_discontinuity(x: np.ndarray, sr: int, boundaries: list[int]) -> dict:
    """Max |sample diff| at chunk seams vs the signal's own 99.9th percentile."""
    m = _mono(x)
    if len(m) < 2:
        return {"ratio": 0.0, "max_diff": 0.0, "p999": 0.0}
    d = np.abs(np.diff(m))
    p999 = float(np.percentile(d, 99.9))
    seam = [float(d[b - 1]) for b in boundaries if 0 < b < len(m)]
    if not seam:
        return {"ratio": 0.0, "max_diff": 0.0, "p999": p999}
    md = max(seam)
    return {"ratio": float(md / max(p999, 1e-12)), "max_diff": float(md), "p999": p999}


def score_pair(cand: np.ndarray, ref: np.ndarray, sr: int,
               boundaries: list[int] | None = None) -> dict:
    """All metrics of `cand` against `ref` (same length, mono or [n, ch])."""
    c = np.asarray(cand, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if c.ndim == 1:
        c = c[:, None]
    if r.ndim == 1:
        r = r[:, None]
    n = min(len(c), len(r))
    c, r = c[:n], r[:n]
    ch = min(c.shape[1], r.shape[1])
    per_ch = [si_sdr(c[:, i], r[:, i]) for i in range(ch)]
    f1 = frame_si_sdr(c, r, sr, 1.0)
    f025 = frame_si_sdr(c, r, sr, 0.25)
    out = {
        "si_sdr_db": float(min(per_ch)),
        "si_sdr_ch_db": [round(v, 3) for v in per_ch],
        "lsd_db": lsd(c, r),
        "pesq_wb": pesq_wb(c, r, sr),
        "stoi": stoi_score(c, r, sr),
        "hf_db": hf_db(c, r, sr),
        "frame1s_min_db": f1["min"],
        "frame1s_mean_db": f1["mean"],
        "frame025s_min_db": f025["min"],
        "max_abs_diff": float(np.max(np.abs(c - r))) if n else 0.0,
    }
    if boundaries:
        out["boundary"] = boundary_discontinuity(c, sr, boundaries)
        out["seam"] = seam_si_sdr(c, r, sr, boundaries)
    return out


def selftest() -> int:
    sr = 16000
    t = np.arange(sr * 3) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t))[:, None]
    assert si_sdr(x, x) > 100, si_sdr(x, x)
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    s = si_sdr(noisy, x)
    assert 30 < s < 50, s
    assert lsd(x, x) < 1e-6, lsd(x, x)
    assert 0 < lsd(noisy, x) < 60, lsd(noisy, x)
    p = pesq_wb(x, x, sr)
    assert p > 4.0, p
    st = stoi_score(x, x, sr)
    assert st > 0.99, st
    assert abs(hf_db(x, x, sr)) < 1e-9
    f = frame_si_sdr(noisy, x, sr, 1.0)
    assert f["n"] == 3 and f["min"] > 30, f
    b = boundary_discontinuity(np.concatenate([x[:sr], x[sr:] + 0.5]), sr, [sr])
    assert b["ratio"] > 10, b
    sc = score_pair(noisy, x, sr, boundaries=[sr])
    assert sc["si_sdr_db"] > 30 and "boundary" in sc, sc
    print("metrics_exp selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the free CPU self-test")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
