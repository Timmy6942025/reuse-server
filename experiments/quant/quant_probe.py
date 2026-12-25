#!/usr/bin/env python3
"""Probe FP8/INT8 support and isolated op timings on the L40S (SM89).

Measures, at the real RE-USE shapes (30 s / 48 kHz window: M = 481*1500 =
721,500 rows per Mamba branch):
  - bf16 F.linear (production baseline)
  - FP8 E4M3 torch._scaled_mm (per-tensor scale; per-row if supported)
  - INT8 torch._int_mm (per-tensor / per-row dequant)
  - the production scan (patched fwd_dt) at the padded shapes
  - the production full-window path and its stage/op breakdown

Also checks numeric agreement of each quantized GEMM against the bf16 result.
"""
from __future__ import annotations

import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

SR = 48000
M = 481 * 1500  # rows per Mamba branch at 30 s / 48 kHz after the encoder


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


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> dict:
    d = (a.float() - b.float()).abs()
    ref = b.float().abs().max().clamp_min(1e-6)
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "max_rel": float(d.max() / ref)}


def _fp8_quant(x: torch.Tensor, dtype=torch.float8_e4m3fn):
    """Per-tensor symmetric FP8 quant: returns (q, scale) with x ~= q * scale."""
    amax = x.float().abs().max().clamp_min(1e-12)
    fmax = torch.finfo(dtype).max
    scale = (amax / fmax).to(torch.float32)
    q = (x.float() / scale).clamp(-fmax, fmax).to(dtype)
    return q, scale


def _int8_quant(x: torch.Tensor):
    amax = x.float().abs().max().clamp_min(1e-12)
    scale = (amax / 127.0).to(torch.float32)
    q = (x.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def _int8_quant_row(x: torch.Tensor):
    """Per-row symmetric INT8 quant along the last dim."""
    amax = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (amax / 127.0).to(torch.float32)
    q = (x.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale


def gemm_probe() -> dict:
    out: dict = {"torch": torch.__version__, "cuda": torch.version.cuda,
                 "device": torch.cuda.get_device_name(0),
                 "capability": list(torch.cuda.get_device_capability(0))}
    torch.manual_seed(0)
    shapes = {
        "in_proj": (M, 64, 512),
        "x_proj": (M, 256, 36),
        "out_proj": (M, 256, 64),
        "output_proj": (M, 128, 64),
    }
    res = {}
    for name, (m, k, n) in shapes.items():
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * (1.0 / k ** 0.5)
        ref = F.linear(a, w)
        rec: dict = {}
        rec["bf16_ms"] = time_cuda(lambda: F.linear(a, w))
        # bf16 with fp32 weights under autocast (what nn.Linear does)
        wf = w.float()
        def bf16_ac():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return F.linear(a, wf)
        rec["bf16_autocast_ms"] = time_cuda(bf16_ac)
        # FP8 per-tensor (mat2 must be column-major: wq.t() of row-major [N, K])
        try:
            npad16 = (n + 15) // 16 * 16
            wpad = torch.zeros(npad16, k, device="cuda", dtype=torch.bfloat16)
            wpad[:n] = w
            aq, sa = _fp8_quant(a)
            wq, sw = _fp8_quant(wpad)
            wt = wq.t()
            def fp8_mm():
                return torch._scaled_mm(aq, wt, scale_a=sa, scale_b=sw,
                                        out_dtype=torch.bfloat16)
            y = fp8_mm()
            rec["fp8_ms"] = time_cuda(fp8_mm)
            rec["fp8_err"] = _rel_err(y[:, :n], ref)
            # conversion cost (bf16 -> fp8 with scale)
            rec["fp8_quant_a_ms"] = time_cuda(lambda: _fp8_quant(a))
            # per-row scale if supported
            try:
                amax = a.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
                sa_row = (amax / torch.finfo(torch.float8_e4m3fn).max).to(torch.float32)
                aq_row = (a.float() / sa_row).clamp(-448, 448).to(torch.float8_e4m3fn)
                def fp8_row_mm():
                    return torch._scaled_mm(aq_row, wt, scale_a=sa_row, scale_b=sw,
                                            out_dtype=torch.bfloat16)
                y_row = fp8_row_mm()
                rec["fp8_row_ms"] = time_cuda(fp8_row_mm)
                rec["fp8_row_err"] = _rel_err(y_row[:, :n], ref)
            except Exception as e:
                rec["fp8_row_error"] = f"{type(e).__name__}: {str(e)[:160]}"
            # fast accum
            try:
                def fp8_fast():
                    return torch._scaled_mm(aq, wt, scale_a=sa, scale_b=sw,
                                            out_dtype=torch.bfloat16, use_fast_accum=True)
                y_fast = fp8_fast()
                rec["fp8_fast_ms"] = time_cuda(fp8_fast)
                rec["fp8_fast_err"] = _rel_err(y_fast[:, :n], ref)
            except Exception as e:
                rec["fp8_fast_error"] = f"{type(e).__name__}: {str(e)[:160]}"
            # FP8 with fp32 output
            try:
                def fp8_f32():
                    return torch._scaled_mm(aq, wt, scale_a=sa, scale_b=sw,
                                            out_dtype=torch.float32)
                y_f32 = fp8_f32()
                rec["fp8_f32out_ms"] = time_cuda(fp8_f32)
                rec["fp8_f32out_err"] = _rel_err(y_f32[:, :n], ref)
            except Exception as e:
                rec["fp8_f32out_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        except Exception as e:
            rec["fp8_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        # INT8 (pad N to a multiple of 8)
        try:
            npad = (n + 7) // 8 * 8
            wpad = torch.zeros(npad, k, device="cuda", dtype=torch.bfloat16)
            wpad[:n] = w
            aq, sa = _int8_quant(a)
            wq, sw = _int8_quant(wpad)
            wt = wq.t().contiguous()
            def int8_mm():
                return torch._int_mm(aq, wt)
            yi = int8_mm()
            rec["int8_ms"] = time_cuda(int8_mm)
            def int8_deq():
                return (yi.float() * (sa * sw))[:, :n].to(torch.bfloat16)
            rec["int8_deq_ms"] = time_cuda(int8_deq)
            rec["int8_err"] = _rel_err(int8_deq(), ref)
            rec["int8_quant_a_ms"] = time_cuda(lambda: _int8_quant(a))
            # per-row activation scale
            aqr, sar = _int8_quant_row(a)
            def int8_row_mm():
                return torch._int_mm(aqr, wt)
            yir = int8_row_mm()
            def int8_row_deq():
                return (yir.float() * (sar * sw))[:, :n].to(torch.bfloat16)
            rec["int8_row_ms"] = time_cuda(int8_row_mm)
            rec["int8_row_deq_ms"] = time_cuda(int8_row_deq)
            rec["int8_row_err"] = _rel_err(int8_row_deq(), ref)
        except Exception as e:
            rec["int8_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        res[name] = rec
        del a, w, wf, ref
        torch.cuda.empty_cache()
    out["gemm"] = res
    return out


def scan_probe() -> dict:
    """Production patched scan (fwd_dt) at the padded shapes, plus precision/size variants."""
    import importlib.util
    from mamba_ssm.ops import selective_scan_interface as ssi
    stock = ssi.selective_scan_cuda
    spec = importlib.util.spec_from_file_location(
        "selective_scan_cuda_patched", "/kernel/ship/selective_scan_cuda_patched.so")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    torch.manual_seed(0)
    cases = {
        "time_481x1536": (481, 256, 1536, 16, 4),
        "freq_1501x512": (1501, 256, 512, 16, 4),
        "time_halfD_481x1536": (481, 128, 1536, 16, 4),
        "time_halfL_481x768": (481, 256, 768, 16, 4),
    }
    for name, (B, D, L, N, R) in cases.items():
        rec = {}
        dts = (torch.bfloat16, torch.float16, torch.float32) if name == "time_481x1536" else (torch.bfloat16,)
        for dt in dts:
            x = torch.randn(B, D, L, device="cuda", dtype=dt)
            xp_w = (torch.randn(R + 2 * N, D, device="cuda") * 0.1).to(dt)
            dt_w = (torch.randn(D, R, device="cuda") * 0.1).to(dt)
            A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
            Dv = torch.randn(D, device="cuda")
            db = torch.randn(D, device="cuda") * 0.1
            z = torch.randn(B, D, L, device="cuda", dtype=dt)
            x_dbl = torch.matmul(xp_w, x)
            dt_x = x_dbl[:, :R].contiguous()
            Bv = x_dbl[:, R:R + N].unsqueeze(1).contiguous()
            Cv = x_dbl[:, -N:].unsqueeze(1).contiguous()
            try:
                y = mod.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True)[0]
                rec[str(dt).replace("torch.", "")] = {
                    "ms": time_cuda(lambda: mod.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True), n=5, warmup=2),
                    "finite": bool(torch.isfinite(y).all()),
                }
                if name == "time_481x1536" and dt == torch.bfloat16:
                    rec["no_z_ms"] = time_cuda(
                        lambda: mod.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, None, db, True), n=5, warmup=2)
            except Exception as e:
                rec[str(dt).replace("torch.", "")] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            del x, xp_w, dt_w, A, Dv, db, z, x_dbl, dt_x, Bv, Cv
            torch.cuda.empty_cache()
        out[name] = rec
    return out


def production_profile(wav: np.ndarray) -> dict:
    """Stage + op breakdown of the shipped bf16 path on one 30 s window."""
    from server_cuda import CudaEnhancer
    from reuse_core.stft import mag_phase_stft

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    m = enh.model
    enh(wav, SR)
    _sync()
    out = {"fused_ln": enh.fused_ln is not None, "fused_conv": enh.fused_conv is not None,
           "patched_scan": enh.patched_scan, "pad_mode": enh.pad_mode,
           "has_mamba_pre": getattr(enh.fused_ln, "has_mamba_pre", False)}
    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.no_grad(), ac():
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F_ = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F_ + 2, device=x.device, dtype=x.dtype)], dim=-2)
        x = x.to(memory_format=torch.channels_last)
        xe = m.dense_encoder(x)
        xb = m._forward_fused(xe, enh.fused_ln)
        out["shapes"] = {"encoder_in": list(x.shape), "encoder_out": list(xe.shape),
                         "blocks_out": list(xb.shape)}
        out["stage_ms"] = {
            "encoder": time_cuda(lambda: m.dense_encoder(x)),
            "blocks": time_cuda(lambda: m._forward_fused(xe, enh.fused_ln), n=3, warmup=1),
            "decoders": time_cuda(lambda: (m.mask_decoder(xb), m.phase_decoder(xb))),
        }
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            m._forward_fused(xe, enh.fused_ln)
            _sync()
        rows = []
        for evt in prof.key_averages():
            us = getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0)
            if us <= 0:
                continue
            rows.append({"name": evt.key[:150], "count": evt.count, "cuda_ms": round(us / 1000.0, 2)})
        rows.sort(key=lambda r: -r["cuda_ms"])
        out["prof_blocks"] = rows[:30]
    out["e2e_s"] = time_cuda(lambda: enh(wav, SR), n=3, warmup=1) / 1000.0
    return out


def run(wav_raw: bytes | None = None) -> dict:
    out = {"gemm": gemm_probe(), "scan": scan_probe()}
    if wav_raw:
        import io
        import wave
        with wave.open(io.BytesIO(wav_raw), "rb") as w:
            data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
        out["production"] = production_profile(data)
    return out
