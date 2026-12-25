#!/usr/bin/env python3
"""Local quality metrics for the ssm_alt listening WAVs (CPU, no GPU).

Reads the WAVs saved by bench_ssm_alt.bench_windows from the Modal volume:
  <dir>/<clip>.fp32.wav          fp32 reference output (amp=none, same settings)
  <dir>/<clip>.production.wav    current production bf16 output
  <dir>/<clip>.<mode>.wav        candidate output

For every candidate (and production itself, as context) it reports, with the
reference named next to every number:
  SI-SDR vs fp32 output, SI-SDR vs production bf16 output
  LSD    vs fp32 output, LSD    vs production bf16 output
  PESQ-WB (16 kHz) vs fp32 output, vs production bf16 output
  STOI (16 kHz)    vs fp32 output, vs production bf16 output

Run with the PESQ venv:
  ~/.capy/work/reus71-pesq-venv/bin/python experiments/ssm_alt/eval_local.py DIR
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, x = wavfile.read(str(path))
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / 32768.0
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.astype(np.float32), int(sr)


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


def _resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    from math import gcd
    g = gcd(sr, target)
    return resample_poly(x, target // g, sr // g).astype(np.float32)


def pesq_wb(cand: np.ndarray, ref: np.ndarray, sr: int) -> float:
    from pesq import pesq
    c = _resample(cand, sr, 16000)
    r = _resample(ref, sr, 16000)
    n = min(len(c), len(r))
    return float(pesq(16000, r[:n], c[:n], "wb"))


def stoi_16k(cand: np.ndarray, ref: np.ndarray, sr: int) -> float:
    from pystoi import stoi
    c = _resample(cand, sr, 16000)
    r = _resample(ref, sr, 16000)
    n = min(len(c), len(r))
    return float(stoi(r[:n], c[:n], 16000, extended=False))


def evaluate_dir(d: Path) -> dict:
    clips = sorted(p.name[:-len(".fp32.wav")] for p in d.glob("*.fp32.wav"))
    res = {"clips": {}, "modes": []}
    for clip in clips:
        ref, sr = read_wav(d / f"{clip}.fp32.wav")
        prod, _ = read_wav(d / f"{clip}.production.wav")
        modes = sorted(p.name[len(clip) + 1:-4] for p in d.glob(f"{clip}.*.wav")
                       if p.name not in (f"{clip}.fp32.wav", f"{clip}.production.wav"))
        entry = {
            "sr": sr,
            "seconds": round(len(ref) / sr, 2),
            "production": {
                "vs_fp32": {
                    "si_sdr": round(si_sdr(prod, ref), 2),
                    "lsd": round(lsd(prod, ref), 3),
                    "pesq_wb": round(pesq_wb(prod, ref, sr), 3),
                    "stoi": round(stoi_16k(prod, ref, sr), 4),
                },
            },
            "modes": {},
        }
        for m in modes:
            y, _ = read_wav(d / f"{clip}.{m}.wav")
            entry["modes"][m] = {
                "vs_fp32": {
                    "si_sdr": round(si_sdr(y, ref), 2),
                    "lsd": round(lsd(y, ref), 3),
                    "pesq_wb": round(pesq_wb(y, ref, sr), 3),
                    "stoi": round(stoi_16k(y, ref, sr), 4),
                },
                "vs_prod": {
                    "si_sdr": round(si_sdr(y, prod), 2),
                    "lsd": round(lsd(y, prod), 3),
                    "pesq_wb": round(pesq_wb(y, prod, sr), 3),
                    "stoi": round(stoi_16k(y, prod, sr), 4),
                },
            }
        res["clips"][clip] = entry
        for m in modes:
            v = entry["modes"][m]
            print(f"{clip:<22} {m:<14} vs_fp32 SI-SDR {v['vs_fp32']['si_sdr']:6.2f} LSD {v['vs_fp32']['lsd']:.3f} "
                  f"PESQ {v['vs_fp32']['pesq_wb']:.3f} STOI {v['vs_fp32']['stoi']:.4f} | "
                  f"vs_prod SI-SDR {v['vs_prod']['si_sdr']:6.2f} LSD {v['vs_prod']['lsd']:.3f} "
                  f"PESQ {v['vs_prod']['pesq_wb']:.3f} STOI {v['vs_prod']['stoi']:.4f}")
    # worst-case summary per mode (min SI-SDR/STOI/PESQ, max LSD across clips)
    summary = {}
    for m in res["modes"] or sorted({m for e in res["clips"].values() for m in e["modes"]}):
        rows = [e["modes"][m] for e in res["clips"].values() if m in e["modes"]]
        if not rows:
            continue
        summary[m] = {
            "worst_vs_fp32": {
                "si_sdr": min(r["vs_fp32"]["si_sdr"] for r in rows),
                "lsd": max(r["vs_fp32"]["lsd"] for r in rows),
                "pesq_wb": min(r["vs_fp32"]["pesq_wb"] for r in rows),
                "stoi": min(r["vs_fp32"]["stoi"] for r in rows),
            },
            "worst_vs_prod": {
                "si_sdr": min(r["vs_prod"]["si_sdr"] for r in rows),
                "lsd": max(r["vs_prod"]["lsd"] for r in rows),
                "pesq_wb": min(r["vs_prod"]["pesq_wb"] for r in rows),
                "stoi": min(r["vs_prod"]["stoi"] for r in rows),
            },
        }
    res["summary"] = summary
    return res


if __name__ == "__main__":
    d = Path(sys.argv[1])
    out = evaluate_dir(d)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(out, indent=2))
    print(json.dumps(out["summary"], indent=2))
