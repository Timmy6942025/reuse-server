#!/usr/bin/env python3
"""Objective metrics for the architecture/distillation lane.

All metrics take explicit (candidate, reference) arrays; the caller records
what the reference is (clean ground truth, production output, ...).

- SI-SDR (dB, higher better): scale-invariant SDR, 48 kHz waveform.
- LSD (dB, lower better): log-spectral distance, 48 kHz mono, n_fft 2048.
- PESQ-WB (higher better, ~1-4.5): ITU-T P.862.2 wideband at 16 kHz.
- STOI (higher better, 0-1): short-time objective intelligibility at 16 kHz.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

SR = 48000


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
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


def _to16k(x: np.ndarray, sr: int = SR) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr == 16000:
        return x
    g = np.gcd(int(sr), 16000)
    return signal.resample_poly(x, 16000 // g, int(sr) // g)


def pesq_wb(cand: np.ndarray, ref: np.ndarray, sr: int = SR) -> float:
    from pesq import pesq
    c = _to16k(cand, sr)
    r = _to16k(ref, sr)
    n = min(len(c), len(r))
    if n < 1600:
        return float("nan")
    try:
        return float(pesq(16000, r[:n], c[:n], "wb"))
    except Exception:
        return float("nan")


def stoi_score(cand: np.ndarray, ref: np.ndarray, sr: int = SR) -> float:
    from pystoi import stoi
    c = _to16k(cand, sr)
    r = _to16k(ref, sr)
    n = min(len(c), len(r))
    if n < 1600:
        return float("nan")
    try:
        return float(stoi(r[:n], c[:n], 16000, extended=False))
    except Exception:
        return float("nan")


def all_metrics(cand: np.ndarray, ref: np.ndarray, sr: int = SR) -> dict:
    return {
        "si_sdr": round(si_sdr(cand, ref), 3),
        "lsd": round(lsd(cand, ref), 3),
        "pesq": round(pesq_wb(cand, ref, sr), 3),
        "stoi": round(stoi_score(cand, ref, sr), 4),
    }
