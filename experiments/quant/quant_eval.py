#!/usr/bin/env python3
"""Evaluation harness for quantization/precision candidates (REUS-67).

Compares a candidate scan extension (half2-state) directly against the
production bf16 path (shipped kernels) on the same clips, settings and GPU:

  - numeric check of the candidate scan kernel vs the shipped one
  - isolated scan timing at the two padded shapes
  - full 30 s window A/B (interleaved, median), stage breakdown
  - quality vs the fp32 reference output and vs the production bf16 output
    (SI-SDR, LSD, max abs), with outputs saved as WAV for listening
  - in-container pipeline timing (decode + GPU + encode) for a long file
"""
from __future__ import annotations

import importlib.util
import io
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import torch

SR = 48000
SHIP_SO = "/kernel/ship/selective_scan_cuda_patched.so"
HALF_SO = "/kernel/quant/ship_half/sscan_ship_half.so"


def _load_so(path: str, name: str | None = None):
    name = name or Path(path).stem
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sync() -> None:
    torch.cuda.synchronize()


def time_cuda(fn, n: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(n):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        _sync()
        ts.append(s.elapsed_time(e))
    return round(float(statistics.median(ts)), 3)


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


def _decode_wav(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as w:
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return x.reshape(-1, ch)


def _encode_wav(x: np.ndarray) -> bytes:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def _set_kernel(ship, half, which: str):
    import mamba_ssm.ops.selective_scan_interface as ssi
    import reuse_core.fused_scan as fs
    mod = ship if which == "ship" else half
    ssi.selective_scan_cuda = mod
    fs._ext = mod


def _enhance(enh, wav: np.ndarray) -> np.ndarray:
    return enh(wav, SR)


def verify_half(wav_raw: bytes, repeats: int = 4, cand_so: str | None = None) -> dict:
    from server_cuda import CudaEnhancer

    ship = _load_so(SHIP_SO)
    half = _load_so(cand_so or HALF_SO)
    out: dict = {"ship_has_fwd_dt": hasattr(ship, "fwd_dt"), "half_has_fwd_dt": hasattr(half, "fwd_dt")}

    # 1) direct numeric check on random inputs at the real shapes
    checks = {}
    torch.manual_seed(0)
    for (B, D, L, N, R) in [(1, 256, 481, 16, 4), (1, 256, 512, 16, 4),
                            (2, 256, 1501, 16, 4), (2, 256, 1536, 16, 4)]:
        dtype = torch.bfloat16
        x = torch.randn(B, D, L, device="cuda", dtype=dtype)
        xp_w = (torch.randn(R + 2 * N, D, device="cuda") * 0.1).to(dtype)
        dt_w = (torch.randn(D, R, device="cuda") * 0.1).to(dtype)
        A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
        Dv = torch.randn(D, device="cuda")
        db = torch.randn(D, device="cuda") * 0.1
        z = torch.randn(B, D, L, device="cuda", dtype=dtype)
        x_dbl = torch.matmul(xp_w, x)
        dt_x = x_dbl[:, :R].contiguous()
        Bv = x_dbl[:, R:R + N].unsqueeze(1).contiguous()
        Cv = x_dbl[:, -N:].unsqueeze(1).contiguous()
        ys = ship.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True)[0]
        yh = half.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True)[0]
        d = (ys.float() - yh.float()).abs()
        checks[f"B{B}_D{D}_L{L}"] = {
            "max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "si_sdr": round(si_sdr(yh.float().cpu().numpy(), ys.float().cpu().numpy()), 2),
            "finite": bool(torch.isfinite(yh).all()),
        }
        del x, xp_w, dt_w, A, Dv, db, z, x_dbl, dt_x, Bv, Cv, ys, yh
        torch.cuda.empty_cache()
    out["numeric"] = checks

    # 2) isolated scan timing at the padded shapes (interleaved)
    shapes = {"time_481x1536": (481, 256, 1536, 16, 4), "freq_1501x512": (1501, 256, 512, 16, 4)}
    timing = {}
    for name, (B, D, L, N, R) in shapes.items():
        dtype = torch.bfloat16
        x = torch.randn(B, D, L, device="cuda", dtype=dtype)
        xp_w = (torch.randn(R + 2 * N, D, device="cuda") * 0.1).to(dtype)
        dt_w = (torch.randn(D, R, device="cuda") * 0.1).to(dtype)
        A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
        Dv = torch.randn(D, device="cuda")
        db = torch.randn(D, device="cuda") * 0.1
        z = torch.randn(B, D, L, device="cuda", dtype=dtype)
        x_dbl = torch.matmul(xp_w, x)
        dt_x = x_dbl[:, :R].contiguous()
        Bv = x_dbl[:, R:R + N].unsqueeze(1).contiguous()
        Cv = x_dbl[:, -N:].unsqueeze(1).contiguous()
        rec = {}
        for tag, mod in (("ship", ship), ("half", half)):
            rec[tag] = time_cuda(lambda m=mod: m.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True), n=7, warmup=3)
        rec["speedup"] = round(rec["ship"] / rec["half"], 3)
        timing[name] = rec
        del x, xp_w, dt_w, A, Dv, db, z, x_dbl, dt_x, Bv, Cv
        torch.cuda.empty_cache()
    out["scan_ms"] = timing

    # 3) full-window A/B on the real clip
    wav = _decode_wav(wav_raw)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, SR)
    del fp32
    torch.cuda.empty_cache()
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out["patched_scan"] = enh.patched_scan
    out["pad_mode"] = enh.pad_mode
    out["fused_ln"] = enh.fused_ln is not None
    out["fused_conv"] = enh.fused_conv is not None
    _set_kernel(ship, half, "ship")
    enh(wav, SR)
    _sync()
    ab = {"ship": [], "half": []}
    ys = {}
    for r in range(repeats):
        order = ["ship", "half"] if r % 2 == 0 else ["half", "ship"]
        for which in order:
            _set_kernel(ship, half, which)
            _sync()
            t0 = time.perf_counter()
            y = enh(wav, SR)
            _sync()
            ab[which].append(round(time.perf_counter() - t0, 4))
            ys[which] = y
    out["e2e_s"] = {k: {"median": round(statistics.median(v), 4), "runs": v} for k, v in ab.items()}
    out["e2e_speedup"] = round(statistics.median(ab["ship"]) / statistics.median(ab["half"]), 4)
    out["quality"] = {
        k: {
            "si_sdr_vs_fp32": round(si_sdr(ys[k], y_fp32), 2),
            "si_sdr_vs_ship": round(si_sdr(ys[k], ys["ship"]), 2),
            "lsd_vs_ship": round(lsd(ys[k], ys["ship"]), 3),
            "max_abs_vs_ship": float(np.abs(ys[k] - ys["ship"]).max()),
        }
        for k in ("ship", "half")
    }
    # stage timing (blocks) for ship vs half
    from reuse_core.stft import mag_phase_stft
    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F_ = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F_ + 2, device=x.device, dtype=x.dtype)], dim=-2)
        x = x.to(memory_format=torch.channels_last)
        xe = enh.model.dense_encoder(x)
        stages = {}
        for which in ("ship", "half"):
            _set_kernel(ship, half, which)
            stages[which] = {
                "blocks_ms": time_cuda(lambda: enh.model._forward_fused(xe, enh.fused_ln), n=3, warmup=1),
            }
        out["stage_ms"] = stages
    _set_kernel(ship, half, "ship")
    return out


def eval_clips(clips: dict[str, bytes], save_dir: str = "eval", cand_so: str | None = None) -> dict:
    """Run fp32 reference, production (ship) and candidate (half) on each clip.

    Saves WAVs to the reuse-quant-results volume at /results/<save_dir>/ and
    returns metrics + timings.
    """
    import modal
    from server_cuda import CudaEnhancer

    vol = modal.Volume.from_name("reuse-quant-results", create_if_missing=True)
    ship = _load_so(SHIP_SO)
    half = _load_so(cand_so or HALF_SO)
    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out_dir = Path("/results") / save_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, raw in clips.items():
        wav = _decode_wav(raw)
        mono = wav.mean(axis=1) if wav.ndim > 1 else wav
        t0 = time.perf_counter()
        y_fp32 = fp32(mono, SR)
        t_fp32 = time.perf_counter() - t0
        _set_kernel(ship, half, "ship")
        enh(mono, SR)
        _sync()
        t0 = time.perf_counter()
        y_prod = enh(mono, SR)
        _sync()
        t_prod = time.perf_counter() - t0
        _set_kernel(ship, half, "half")
        enh(mono, SR)
        _sync()
        t0 = time.perf_counter()
        y_cand = enh(mono, SR)
        _sync()
        t_cand = time.perf_counter() - t0
        _set_kernel(ship, half, "ship")
        for tag, y in (("fp32", y_fp32), ("prod", y_prod), ("cand", y_cand)):
            (out_dir / f"{name}.{tag}.wav").write_bytes(_encode_wav(y))
        res[name] = {
            "audio_s": round(len(mono) / SR, 2),
            "prod_s": round(t_prod, 3),
            "cand_s": round(t_cand, 3),
            "speedup": round(t_prod / t_cand, 4) if t_cand > 0 else 0,
            "prod_vs_fp32": {"si_sdr": round(si_sdr(y_prod, y_fp32), 2),
                             "lsd": round(lsd(y_prod, y_fp32), 3)},
            "cand_vs_fp32": {"si_sdr": round(si_sdr(y_cand, y_fp32), 2),
                             "lsd": round(lsd(y_cand, y_fp32), 3)},
            "cand_vs_prod": {"si_sdr": round(si_sdr(y_cand, y_prod), 2),
                             "lsd": round(lsd(y_cand, y_prod), 3),
                             "max_abs": float(np.abs(y_cand - y_prod).max())},
        }
        torch.cuda.empty_cache()
    vol.commit()
    return res


def pipeline_eval(audio_raw: bytes, suffix: str = ".wav", save_dir: str = "pipeline",
                  cand_so: str | None = None) -> dict:
    """In-container end-to-end pipeline timing (decode + GPU + encode), ship vs half."""
    import modal
    import pipeline
    from server_cuda import CudaEnhancer

    vol = modal.Volume.from_name("reuse-quant-results", create_if_missing=True)
    ship = _load_so(SHIP_SO)
    half = _load_so(cand_so or HALF_SO)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out: dict = {"runs": {"ship": [], "half": []}}
    for r in range(2):
        for which in (("ship", "half") if r % 2 == 0 else ("half", "ship")):
            _set_kernel(ship, half, which)
            enh.amp = "bf16"
            enh(np.zeros(48000, np.float32), SR)  # warmup
            _sync()
            t0 = time.perf_counter()
            data = pipeline.process_audio(enh, audio_raw, suffix, 48000, 30.0, 15.0,
                                          silence_skip=True, mono=False, out_fmt="flac")
            dt = time.perf_counter() - t0
            out["runs"][which].append(round(dt, 3))
            out.setdefault("out_bytes", {})[which] = len(data)
            (Path("/results") / save_dir).mkdir(parents=True, exist_ok=True)
            (Path("/results") / save_dir / f"out.{which}.flac").write_bytes(data)
    vol.commit()
    for which in ("ship", "half"):
        out[which] = {"pipeline_s": round(statistics.median(out["runs"][which]), 3),
                      "runs": out["runs"][which]}
    out["speedup"] = round(out["ship"]["pipeline_s"] / out["half"]["pipeline_s"], 4)
    return out
