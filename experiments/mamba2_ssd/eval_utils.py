"""Metrics and audio helpers for the Mamba-2/SSD evaluation (no torch needed)."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np


def decode_bytes(raw: bytes, suffix: str = ".wav", sr: int = 48000) -> np.ndarray:
    """Decode compressed/float audio bytes to mono float32 at `sr` via ffmpeg."""
    with tempfile.TemporaryDirectory(prefix="reuse_dec_") as d:
        p = Path(d) / f"in{suffix}"
        p.write_bytes(raw)
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
            capture_output=True, check=True, timeout=600).stdout
    return np.frombuffer(out, np.float32).astype(np.float64)


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR (dB): candidate vs reference."""
    ref = np.asarray(ref, np.float64).ravel()
    cand = np.asarray(cand, np.float64).ravel()
    n = min(len(ref), len(cand))
    if n == 0:
        return -120.0
    ref, cand = ref[:n], cand[:n]
    alpha = float(np.dot(cand, ref)) / max(float(np.dot(ref, ref)), 1e-12)
    target = alpha * ref
    err = cand - target
    return float(10 * np.log10(max(np.sum(target ** 2), 1e-12) / max(np.sum(err ** 2), 1e-12)))


def lsd(cand: np.ndarray, ref: np.ndarray, n_fft: int = 2048, hop: int = 512,
        floor_db: float = -60.0) -> float:
    """Log-spectral distance (dB, lower is better), same definition as eval_quality.py."""
    c = np.asarray(cand, np.float64)
    r = np.asarray(ref, np.float64)
    if c.ndim > 1:
        c = c.mean(axis=1)
    if r.ndim > 1:
        r = r.mean(axis=1)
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


def hf_db(cand: np.ndarray, ref: np.ndarray, sr: int = 48000, lo: float = 12000.0) -> float:
    """High-band energy difference vs reference (dB); catches a lost top end."""
    def band(x):
        mono = x.mean(axis=1) if x.ndim > 1 else x
        if len(mono) < 4096:
            return -120.0
        spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
        freqs = np.fft.rfftfreq(len(mono), 1 / sr)
        return float(10 * np.log10(max(spec[freqs >= lo].sum(), 1e-12)))
    return band(cand) - band(ref)


def compare(cand: np.ndarray, ref: np.ndarray, sr: int = 48000) -> dict:
    """All objective comparisons of `cand` against `ref` (same length)."""
    n = min(len(cand), len(ref))
    c, r = np.asarray(cand[:n], np.float64), np.asarray(ref[:n], np.float64)
    return {
        "si_sdr_db": round(si_sdr(c, r), 2),
        "lsd_db": round(lsd(c, r), 2),
        "hf_db": round(hf_db(c, r, sr), 2),
        "max_abs": round(float(np.max(np.abs(c - r))) if n else 0.0, 5),
        "rms_ratio_db": round(float(20 * np.log10((np.sqrt(np.mean(c ** 2)) + 1e-12) /
                                                  (np.sqrt(np.mean(r ** 2)) + 1e-12))), 2),
    }
