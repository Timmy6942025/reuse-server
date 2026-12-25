#!/usr/bin/env python3
"""In-container benchmark for the alternative SSM scan-path prototypes.

Runs on the L40S GPU image (same as modal_app.py / modal_kernel.py). Loads the
production CudaEnhancer (ship kernels, bf16, pad_mode=3), then compares the
production path against the prototype modes from prototype.py on the same
clips, saving every output as a 16-bit WAV for listening and returning timing
and quality metrics as JSON.

Quality metrics are always labelled with what they compare against:
  vs_fp32  : candidate output vs the fp32 reference output (amp=none, same
             window/hop/sr; the production quality ceiling)
  vs_prod  : candidate output vs the current production bf16 output
  prod_vs_fp32 : production bf16 output vs the fp32 reference (context)
"""
from __future__ import annotations

import io
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/root")
from prototype import patch_model, unpatch_model  # noqa: E402


def decode_wav(raw: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(raw), "rb") as w:
        assert w.getsampwidth() == 2, "16-bit PCM expected"
        ch = w.getnchannels()
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return data, sr


def encode_wav(x: np.ndarray, sr: int) -> bytes:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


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


def _run_enh(enh, wav, sr):
    """CudaEnhancer takes one mono channel; process stereo per channel."""
    if wav.ndim == 1:
        return enh(wav, sr)
    cols = [enh(np.ascontiguousarray(wav[:, c]), sr) for c in range(wav.shape[1])]
    return np.stack(cols, axis=1)


def _set_mode(enh, mode: str):
    unpatch_model(enh.model)
    for blk in enh.model.TSMamba:
        blk.pad_mode = 0 if mode == "cl" else 3
    if mode != "production":
        patch_model(enh.model, mode)


def bench_windows(clips: dict[str, bytes], modes: list[str], repeats: int = 5,
                  out_dir: str = "/out/windows") -> dict:
    from server_cuda import CudaEnhancer

    os.makedirs(out_dir, exist_ok=True)
    prod = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    variants = ["production"] + [m for m in modes if m != "production"]
    decoded = {name: decode_wav(raw) for name, raw in clips.items()}

    # fp32 reference outputs (not timed)
    fp32 = {}
    for name, (wav, sr) in decoded.items():
        fp32[name] = _run_enh(ref, wav, sr)
        Path(out_dir, f"{name}.fp32.wav").write_bytes(encode_wav(fp32[name], sr))

    # warmup every variant on the first clip (30 s shape)
    first_name = next(iter(decoded))
    wav0, sr0 = decoded[first_name]
    for v in variants:
        _set_mode(prod, v)
        _run_enh(prod, wav0, sr0)
    torch.cuda.synchronize()

    times: dict[str, dict[str, list[float]]] = {n: {v: [] for v in variants} for n in decoded}
    outs: dict[str, dict[str, np.ndarray]] = {n: {} for n in decoded}
    for r in range(repeats):
        for name, (wav, sr) in decoded.items():
            for v in variants:
                _set_mode(prod, v)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = _run_enh(prod, wav, sr)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times[name][v].append(round(dt, 4))
                if r == 0:
                    outs[name][v] = y
                    Path(out_dir, f"{name}.{v}.wav").write_bytes(encode_wav(y, sr))
    _set_mode(prod, "production")

    # determinism check: production twice on the first clip
    y_a = _run_enh(prod, wav0, sr0)
    y_b = _run_enh(prod, wav0, sr0)
    det = float(np.max(np.abs(y_a - y_b)))

    res = {"clips": {}, "determinism_max_abs": det, "variants": variants}
    for name, (wav, sr) in decoded.items():
        ref_y = fp32[name]
        prod_y = outs[name]["production"]
        entry = {
            "seconds": round(len(wav) / sr, 2),
            "channels": 1 if wav.ndim == 1 else wav.shape[1],
            "prod_vs_fp32": {
                "si_sdr": round(si_sdr(prod_y, ref_y), 2),
                "lsd": round(lsd(prod_y, ref_y), 3),
            },
            "variants": {},
        }
        for v in variants:
            y = outs[name][v]
            t = times[name][v]
            entry["variants"][v] = {
                "median_s": round(statistics.median(t), 4),
                "runs_s": t,
                "vs_fp32": {
                    "si_sdr": round(si_sdr(y, ref_y), 2),
                    "lsd": round(lsd(y, ref_y), 3),
                },
                "vs_prod": {
                    "si_sdr": round(si_sdr(y, prod_y), 2),
                    "lsd": round(lsd(y, prod_y), 3),
                    "max_abs": float(np.max(np.abs(y - prod_y))),
                },
            }
        res["clips"][name] = entry
        print(f"[win] {name}: " + "  ".join(
            f"{v} {entry['variants'][v]['median_s']:.3f}s "
            f"vs_fp32 {entry['variants'][v]['vs_fp32']['si_sdr']:.2f}dB "
            f"vs_prod {entry['variants'][v]['vs_prod']['si_sdr']:.2f}dB"
            for v in variants), flush=True)
    return res


class _TimedEnh:
    def __init__(self, enh):
        self.enh = enh
        self.gpu_s = 0.0
        self.calls = 0

    def __call__(self, wav, sr):
        t0 = time.perf_counter()
        y = self.enh(wav, sr)
        torch.cuda.synchronize()
        self.gpu_s += time.perf_counter() - t0
        self.calls += 1
        return y


def bench_e2e(clips: dict[str, bytes], modes: list[str], out_dir: str = "/out/e2e") -> dict:
    """Full process_audio path (decode -> OLA/GPU -> encode) per variant."""
    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    os.makedirs(out_dir, exist_ok=True)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    variants = ["production"] + [m for m in modes if m != "production"]
    res = {}
    for name, raw in clips.items():
        res[name] = {}
        for v in variants:
            _set_mode(enh, v)
            # warmup once on a short slice so cuDNN/allocator state is warm
            enh(np.zeros(48000, np.float32), 48000)
            torch.cuda.synchronize()
            timed = _TimedEnh(enh)
            t0 = time.perf_counter()
            out = process_audio(timed, raw, ".wav", 48000, 30.0, 15.0, True,
                                out_fmt="flac", out_path=os.path.join(out_dir, f"{name}.{v}.flac"))
            wall = time.perf_counter() - t0
            size = os.path.getsize(out)
            res[name][v] = {
                "container_wall_s": round(wall, 2),
                "gpu_pass_s": round(timed.gpu_s, 2),
                "windows": timed.calls,
                "out_bytes": size,
            }
            print(f"[e2e] {name} {v}: wall {wall:.2f}s gpu {timed.gpu_s:.2f}s "
                  f"windows {timed.calls} out {size}B", flush=True)
    _set_mode(enh, "production")
    return res


def bench_real(clips: dict[str, bytes]) -> dict:
    """Same-container production vs cl vs fp32 through process_audio (48 kHz).

    Mirrors the CLI path (decode/resample to 48 kHz, 30 s window / 15 s hop,
    16-bit WAV output) so the candidate-vs-production difference is measured
    without cross-container cuDNN autotune noise.
    """
    import subprocess
    import tempfile

    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    def decode_ff(path):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=channels", "-of", "csv=p=0", path],
                           capture_output=True, text=True, check=True)
        ch = int(r.stdout.strip().splitlines()[0])
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32).reshape(-1, ch).astype(np.float32)

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    res = {"clips": {}}
    with tempfile.TemporaryDirectory() as td:
        for name, raw in clips.items():
            outs = {}
            for v in ("production", "cl", "fp32"):
                if v == "fp32":
                    e = ref
                else:
                    _set_mode(enh, v)
                    e = enh
                p = os.path.join(td, f"{name}.{v}.wav")
                process_audio(e, raw, ".wav", 48000, 30.0, 15.0, True,
                              out_fmt="wav", out_path=p)
                outs[v] = decode_ff(p)
            _set_mode(enh, "production")
            prod, cl, fp32 = outs["production"], outs["cl"], outs["fp32"]
            res["clips"][name] = {
                "prod_vs_fp32": {"si_sdr": round(si_sdr(prod, fp32), 2), "lsd": round(lsd(prod, fp32), 3)},
                "cl_vs_fp32": {"si_sdr": round(si_sdr(cl, fp32), 2), "lsd": round(lsd(cl, fp32), 3)},
                "cl_vs_prod": {"si_sdr": round(si_sdr(cl, prod), 2), "lsd": round(lsd(cl, prod), 3),
                               "max_abs": float(np.max(np.abs(cl - prod)))},
            }
            print(f"[real] {name}: prod {res['clips'][name]['prod_vs_fp32']['si_sdr']:.2f} "
                  f"cl {res['clips'][name]['cl_vs_fp32']['si_sdr']:.2f} "
                  f"cl_vs_prod {res['clips'][name]['cl_vs_prod']['si_sdr']:.2f}", flush=True)
    return res
