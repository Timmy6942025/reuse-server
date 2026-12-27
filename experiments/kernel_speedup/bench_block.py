#!/usr/bin/env python3
"""GPU profile/benchmark for the non-scan ops of one Mamba block (30 s / 48 kHz).

Profiles the shipped bf16 path (patched warp-per-row scan + fused LayerNorm
kernels + pad_mode=3) at the op level: torch.profiler over the 30-block loop
and manual CUDA-event timers around every op inside one TFMambaBlock
(in_proj, causal_conv1d+silu, x_proj, dt_proj, B/C copies, scan, out_proj,
branch_add_cat, output_proj, norm_residual, prep_input).

`verify_mamba_pre` checks the fused pre-scan kernel (in_proj GEMM + conv+silu
+ z copy + x_proj in one kernel, emitting x_dbl for the patched scan's fwd_dt
entry) against the pure-torch reference and A/Bs it against the stock
mamba_ssm path on L40S.
"""
from __future__ import annotations

import io
import json
import math
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import torch

SR = 48000


def decode_wav(raw: bytes) -> np.ndarray:
    """16-bit mono PCM WAV -> float32 [-1, 1]."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"expected 16-bit mono wav, got {w.getsampwidth() * 8}-bit {w.getnchannels()}ch")
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return data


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


def _sync() -> None:
    torch.cuda.synchronize()


def time_cuda(fn, n: int = 5, warmup: int = 2) -> float:
    """Median CUDA-event time of fn() in ms."""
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


def time_wall(fn, n: int = 3, warmup: int = 1) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(n):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append(round(time.perf_counter() - t0, 4))
    return ts


def _model_input(wav: np.ndarray):
    from reuse_core.stft import mag_phase_stft

    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    return t, mag, pha


def _encoder_input(mag, pha):
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, F = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)], dim=-2)
    if x.is_cuda:
        x = x.to(memory_format=torch.channels_last)
    return x


def _prof_entries(fn, ac, limit: int = 40) -> list[dict]:
    with torch.no_grad(), ac():
        fn()
        _sync()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            _sync()
    rows = []
    for evt in prof.key_averages():
        us = getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0)
        if us <= 0:
            continue
        rows.append({"name": evt.key[:170], "count": evt.count, "cuda_ms": round(us / 1000.0, 2)})
    rows.sort(key=lambda r: -r["cuda_ms"])
    return rows[:limit]


def _op_profile(blk, xt, xf, s_fp32, res_f, fused, b, t, f) -> dict:
    """Manual CUDA-event timers around every stock op of one TFMambaBlock."""
    import torch.nn.functional as F
    from einops import rearrange
    from mamba_ssm.ops import selective_scan_interface as ssi

    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, mb, x, res in (("time", blk.time_mamba, xt, s_fp32), ("freq", blk.freq_mamba, xf, res_f)):
            fw = mb.forward_blocks
            L = x.shape[1]
            delta_rank = fw.dt_proj.weight.shape[1]
            N = fw.d_state
            cw = rearrange(fw.conv1d.weight, "d 1 w -> d w")
            cb = fw.conv1d.bias

            def in_proj():
                return rearrange(fw.in_proj.weight @ rearrange(x, "b l d -> d (b l)"), "d (b l) -> b d l", l=L)

            xz = in_proj()
            x_, z_ = xz.chunk(2, dim=1)

            def conv():
                return ssi.causal_conv1d_fwd_function(x_, cw, cb, None, None, None, True)

            conv_out = conv()

            def x_proj():
                return F.linear(rearrange(conv_out, "b d l -> (b l) d"), fw.x_proj.weight)

            x_dbl = x_proj()

            def dt_proj():
                return rearrange(fw.dt_proj.weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=L)

            delta = dt_proj()

            def bc():
                Bm = rearrange(x_dbl[:, delta_rank:delta_rank + N], "(b l) dstate -> b 1 dstate l", l=L).contiguous()
                Cm = rearrange(x_dbl[:, -N:], "(b l) dstate -> b 1 dstate l", l=L).contiguous()
                return Bm, Cm

            Bm, Cm = bc()
            A = -torch.exp(fw.A_log.float())
            Dv = fw.D.float()
            db = fw.dt_proj.bias.float()

            def scan():
                return ssi.selective_scan_cuda.fwd(conv_out, delta, A, Bm, Cm, Dv, z_, db, True)

            out_, xscan, out_z = scan()

            def out_proj():
                return F.linear(rearrange(out_z, "b d l -> b l d"), fw.out_proj.weight, fw.out_proj.bias)

            y = out_proj()
            out[name] = {
                "L": L,
                "batch": x.shape[0],
                "in_proj": time_cuda(in_proj),
                "conv_silu": time_cuda(conv),
                "x_proj": time_cuda(x_proj),
                "dt_proj": time_cuda(dt_proj),
                "bc": time_cuda(bc),
                "scan": time_cuda(scan),
                "out_proj": time_cuda(out_proj),
                "mamba_forward": time_cuda(lambda: fw(x)),
                "mamba_block_fwd": time_cuda(lambda: mb.forward_fused(x, x, res, fused)),
            }
            del xz, x_, z_, conv_out, x_dbl, delta, Bm, Cm, out_, xscan, out_z, y
            torch.cuda.empty_cache()

        mb = blk.time_mamba
        out_fw = mb.forward_blocks(xt)
        out_bw = mb.backward_blocks(xt)
        cat = fused.branch_add_cat(out_fw, out_bw, s_fp32, b, t, xt.shape[1])
        outp = mb.output_proj(cat)
        out["glue"] = {
            "branch_add_cat": time_cuda(lambda: fused.branch_add_cat(out_fw, out_bw, s_fp32, b, t, xt.shape[1])),
            "output_proj": time_cuda(lambda: mb.output_proj(cat)),
            "norm_residual_transpose": time_cuda(lambda: fused.norm_residual(
                outp.view(b * f, t, 64), s_fp32, mb.norm.weight, mb.norm.bias, mb.norm.eps,
                b, t, f, 512, True, True, True, True)),
            "norm_residual_plain": time_cuda(lambda: fused.norm_residual(
                outp.view(b * f, t, 64), s_fp32, mb.norm.weight, mb.norm.bias, mb.norm.eps,
                b, t, f, 0, False, False, True, False)),
            "time_mamba_forward_fused": time_cuda(lambda: blk.time_mamba.forward_fused(xt, xt, s_fp32, fused)),
            "freq_mamba_forward_fused": time_cuda(lambda: blk.freq_mamba.forward_fused(xf, xf, res_f, fused)),
            "block_forward_fused": time_cuda(lambda: blk.forward_fused(s_fp32, xt, xt, fused, b, t, f, is_last=False)),
        }
    return out


def profile(wav_raw: bytes) -> dict:
    """Op-level profile of the shipped path on one 30 s / 48 kHz window."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    m = enh.model
    enh(wav, SR)
    _sync()
    t, mag, pha = _model_input(wav)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out = {
        "fused_ln": enh.fused_ln is not None,
        "has_mamba_pre": getattr(enh.fused_ln, "has_mamba_pre", False),
        "patched_scan": enh.patched_scan,
        "pad_mode": enh.pad_mode,
        "gpu": torch.cuda.get_device_name(0),
    }
    with torch.no_grad(), ac():
        x = _encoder_input(mag, pha)
        xe = m.dense_encoder(x)
        xb = m._forward_fused(xe, enh.fused_ln)
        out["shapes"] = {"encoder_in": list(x.shape), "encoder_out": list(xe.shape), "blocks_out": list(xb.shape)}
        out["stage_ms"] = {
            "encoder": time_cuda(lambda: m.dense_encoder(x)),
            "blocks": time_cuda(lambda: m._forward_fused(xe, enh.fused_ln), n=3, warmup=1),
            "decoders": time_cuda(lambda: (m.mask_decoder(xb), m.phase_decoder(xb))),
        }
        out["prof_blocks"] = _prof_entries(lambda: m._forward_fused(xe, enh.fused_ln), ac, limit=45)
        blk = m.TSMamba[0]
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        pad_t = blk._pad_to(tt) if blk.pad_mode >= 2 else tt
        s_fp32, s_bf16, s_flip = enh.fused_ln.prep_input(xe, tt, ff, pad_t)
        xf = torch.nn.functional.pad(
            s_fp32.view(b, ff, tt, c).transpose(1, 2).contiguous().view(b * tt, ff, c).to(torch.bfloat16),
            (0, 0, 0, blk._pad_to(ff) - ff))
        res_f = s_fp32.view(b, ff, tt, c).transpose(1, 2).contiguous().view(b * tt, ff, c)
        out["prep_input"] = time_cuda(lambda: enh.fused_ln.prep_input(xe, tt, ff, pad_t))
        out["ops"] = _op_profile(blk, s_bf16, xf, s_fp32, res_f, enh.fused_ln, b, tt, ff)
        out["prof_one_block"] = _prof_entries(
            lambda: blk.forward_fused(s_fp32, s_bf16, s_flip, enh.fused_ln, b, tt, ff, is_last=False), ac, limit=45)
    out["e2e_s"] = time_wall(lambda: enh(wav, SR), n=3, warmup=1)
    return out


def verify_mamba_pre(wav_raw: bytes, repeats: int = 4) -> dict:
    """Kernel-level and end-to-end A/B of the fused pre-scan kernel."""
    from server_cuda import CudaEnhancer
    from reuse_core.fused_ln import TorchFusedLN

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    fused = enh.fused_ln
    out: dict = {"fused_ln": fused is not None, "has_mamba_pre": getattr(fused, "has_mamba_pre", False),
                 "patched_scan": enh.patched_scan, "pad_mode": enh.pad_mode}
    if not out["has_mamba_pre"]:
        return out

    # isolated kernel timing on the real shapes
    shapes = {"time_481x1536": (481, 1536), "freq_1501x512": (1501, 512)}
    torch.manual_seed(0)
    in_w = torch.randn(512, 64, device="cuda") * 0.1
    conv_w = torch.randn(256, 4, device="cuda") * 0.2
    conv_b = torch.randn(256, device="cuda") * 0.1
    xp_w = torch.randn(36, 256, device="cuda") * 0.1
    in_w_bf16 = in_w.to(torch.bfloat16)
    out["kernel_ms"] = {}
    for name, (B, L) in shapes.items():
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        out["kernel_ms"][name] = {
            "mamba_pre": time_cuda(lambda: fused.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L), n=5, warmup=2),
            "in_proj": time_cuda(lambda: in_w_bf16 @ x.view(B * L, 64).t(), n=5, warmup=2),
        }
        del x
        torch.cuda.empty_cache()

    # 1) kernel-level check against the pure-torch reference
    ref = TorchFusedLN()
    checks = {}
    for (B, L) in [(2, 64), (2, 65), (3, 130), (2, 512)]:
        torch.manual_seed(B * 1000 + L)
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        c = fused.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L)
        r = ref.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L)
        rec = {}
        for name, a, b in zip(("conv_out", "z", "x_dbl"), c, r):
            d = (a.float() - b.float()).abs()
            rec[name] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                         "shape": list(a.shape), "stride": list(a.stride())}
        checks[f"B{B}_L{L}"] = rec
    out["kernel_checks"] = checks

    # 1b) real fp32 checkpoint weights vs the stock ops (causal_conv1d + linear)
    from causal_conv1d import causal_conv1d_fn
    fw = enh.model.TSMamba[0].time_mamba.forward_blocks
    torch.manual_seed(7)
    B, L = 2, 70
    xr = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
    c, z, xd = fused.mamba_pre(xr, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                               fw.conv1d.bias, fw.x_proj.weight, B, L)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        xz = torch.nn.functional.linear(xr, fw.in_proj.weight).transpose(1, 2).contiguous()
        xp, zp = xz[:, :256], xz[:, 256:]
        co = causal_conv1d_fn(xp, fw.conv1d.weight.view(256, 4), fw.conv1d.bias, activation="silu")
        xdb = torch.nn.functional.linear(co.transpose(1, 2), fw.x_proj.weight).transpose(1, 2).contiguous()
    rec = {}
    for name, a, b in zip(("conv_out", "z", "x_dbl"), (c, z, xd), (co, zp, xdb)):
        d = (a.float() - b.float()).abs()
        rec[name] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                     "num_diff": int((a != b).sum()), "numel": a.numel()}
    out["checkpoint_weights_check"] = rec

    # 2) one real mamba branch: stock mamba_ssm.Mamba.forward vs fused
    m = enh.model
    blk = m.TSMamba[0]
    t, mag, pha = _model_input(wav)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.no_grad(), ac():
        x = _encoder_input(mag, pha)
        xe = m.dense_encoder(x)
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        xtp = torch.nn.functional.pad(xt, (0, 0, 0, blk._pad_to(tt) - tt))
        xf = xe.permute(0, 2, 1, 3).reshape(b * tt, ff, c)
        xfp = torch.nn.functional.pad(xf, (0, 0, 0, blk._pad_to(ff) - ff))
        branch = {}
        for name, mb, xin in (("time", blk.time_mamba, xtp), ("freq", blk.freq_mamba, xfp)):
            fw = mb.forward_blocks
            y_stock = fw(xin)
            fused.use_mamba_pre = False
            y_base = mb._mamba_fused(fw, xin, fused)
            fused.use_mamba_pre = True
            y_mp = mb._mamba_fused(fw, xin, fused)
            rec = {}
            for tag, y in (("base", y_base), ("mamba_pre", y_mp)):
                d = (y_stock.float() - y.float()).abs()
                rec[tag] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                            "rel": float(d.max() / y_stock.float().abs().max().clamp_min(1e-6))}
            rec["stock_ms"] = time_cuda(lambda: fw(xin), n=5, warmup=2)
            fused.use_mamba_pre = False
            rec["base_ms"] = time_cuda(lambda: mb._mamba_fused(fw, xin, fused), n=5, warmup=2)
            fused.use_mamba_pre = True
            rec["mamba_pre_ms"] = time_cuda(lambda: mb._mamba_fused(fw, xin, fused), n=5, warmup=2)
            branch[name] = rec
        out["branch"] = branch

    # 3) full window A/B: mamba_pre on vs off (same .so, same LN kernels)
    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, SR)
    del fp32
    torch.cuda.empty_cache()
    enh(wav, SR)
    _sync()
    ab = {"base": [], "mamba_pre": []}
    ys = {}
    for r in range(repeats):
        order = [("base", False), ("mamba_pre", True)] if r % 2 == 0 else [("mamba_pre", True), ("base", False)]
        for name, flag in order:
            fused.use_mamba_pre = flag
            _sync()
            t0 = time.perf_counter()
            y = enh(wav, SR)
            _sync()
            ab[name].append(round(time.perf_counter() - t0, 4))
            ys[name] = y
    out["e2e_s"] = {n: {"median": round(statistics.median(v), 4), "runs": v} for n, v in ab.items()}
    out["speedup"] = round(statistics.median(ab["base"]) / statistics.median(ab["mamba_pre"]), 4)
    out["quality"] = {
        n: {"si_sdr_vs_fp32": round(si_sdr(ys[n], y_fp32), 2),
            "si_sdr_vs_base": round(si_sdr(ys[n], ys["base"]), 2),
            "max_abs_vs_base": float(np.abs(ys[n] - ys["base"]).max())}
        for n in ("base", "mamba_pre")
    }
    with torch.no_grad(), ac():
        x = _encoder_input(mag, pha)
        xe = m.dense_encoder(x)
        st = {"base": [], "mamba_pre": []}
        for _ in range(3):
            for name, flag in (("base", False), ("mamba_pre", True)):
                fused.use_mamba_pre = flag
                _sync()
                t0 = time.perf_counter()
                m._forward_fused(xe, fused)
                _sync()
                st[name].append(round(time.perf_counter() - t0, 4))
    out["blocks_s"] = {n: {"median": round(statistics.median(v), 4), "runs": v} for n, v in st.items()}
    fused.use_mamba_pre = True
    return out


def load_ext(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("reuse_fused_ln", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def kernel_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """mamba_pre WMMA x_proj + flip_x checks against the reference and stock ops."""
    from reuse_core.fused_ln import CudaFusedLN, TorchFusedLN

    ext = load_ext(so_path)
    out: dict = {"so_path": so_path, "has_mamba_pre": hasattr(ext, "mamba_pre"),
                 "has_mamba_pre_ex": hasattr(ext, "mamba_pre_ex")}
    if not out["has_mamba_pre_ex"]:
        return out
    cuda = CudaFusedLN(ext)
    ref = TorchFusedLN()
    torch.manual_seed(0)
    in_w = torch.randn(512, 64, device="cuda") * 0.1
    conv_w = torch.randn(256, 4, device="cuda") * 0.2
    conv_b = torch.randn(256, device="cuda") * 0.1
    xp_w = torch.randn(36, 256, device="cuda") * 0.1

    checks = {}
    for (B, L) in [(2, 64), (2, 65), (3, 130), (2, 512)]:
        for flip in (False, True):
            torch.manual_seed(B * 1000 + L)
            x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
            c = cuda.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L, flip_x=flip)
            r = ref.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L, flip_x=flip)
            rec = {}
            for name, a, b in zip(("conv_out", "z", "x_dbl"), c, r):
                d = (a.float() - b.float()).abs()
                rec[name] = {"max_abs": float(d.max()), "num_diff": int((a != b).sum()),
                             "numel": a.numel()}
            checks[f"B{B}_L{L}_flip{int(flip)}"] = rec
    out["vs_reference"] = checks

    eq = {}
    for (B, L) in [(2, 70), (3, 130)]:
        torch.manual_seed(B * 7 + L)
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        Lp = L + 37
        xp = torch.nn.functional.pad(x, (0, 0, 0, 37))
        xf = torch.nn.functional.pad(torch.flip(x, dims=[1]), (0, 0, 0, 37))
        a = cuda.mamba_pre(xp, in_w, conv_w, conv_b, xp_w, B, Lp, flip_x=True, src_len=L)
        b = cuda.mamba_pre(xf, in_w, conv_w, conv_b, xp_w, B, Lp)
        eq[f"B{B}_L{L}"] = all(torch.equal(i, j) for i, j in zip(a, b))
    out["flip_equals_explicit"] = eq

    from server_cuda import CudaEnhancer

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    fw = enh.model.TSMamba[0].time_mamba.forward_blocks
    from causal_conv1d import causal_conv1d_fn

    stock = {}
    for flip in (False, True):
        torch.manual_seed(7)
        B, L = 2, 70
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        c, z, xd = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                  fw.conv1d.bias, fw.x_proj.weight, B, L, flip_x=flip,
                                  src_len=L if flip else 0)
        xin = torch.flip(x, dims=[1]).contiguous() if flip else x
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xz = torch.nn.functional.linear(xin, fw.in_proj.weight).transpose(1, 2).contiguous()
            xpart, zpart = xz[:, :256], xz[:, 256:]
            co = causal_conv1d_fn(xpart, fw.conv1d.weight.view(256, 4), fw.conv1d.bias,
                                  activation="silu")
            xdb = torch.nn.functional.linear(
                co.transpose(1, 2), fw.x_proj.weight).transpose(1, 2).contiguous()
        rec = {}
        for name, a, b in zip(("conv_out", "z", "x_dbl"), (c, z, xd), (co, zpart, xdb)):
            d = (a.float() - b.float()).abs()
            rec[name] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                         "num_diff": int((a != b).sum()), "numel": a.numel()}
        stock[f"flip{int(flip)}"] = rec
    out["vs_stock"] = stock

    ms = {}
    for name, (B, L) in {"time_481x1536": (481, 1536), "freq_1501x512": (1501, 512)}.items():
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        ms[name] = {f"flip{int(f)}": time_cuda(
            lambda: cuda.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L, flip_x=f), n=5, warmup=2)
            for f in (False, True)}
        del x
        torch.cuda.empty_cache()
    out["kernel_ms"] = ms
    return out


_AB_SUBPROC = r'''
import json, os, sys, time
sys.path.insert(0, "/root")
import numpy as np, torch
from server_cuda import CudaEnhancer
wav = np.load("/tmp/ab_wav.npy")
enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
enh(wav, 48000)
torch.cuda.synchronize()
ts = []
y = None
for _ in range(3):
    torch.cuda.synchronize()
    t0 = time.time()
    y = enh(wav, 48000)
    torch.cuda.synchronize()
    ts.append(round(time.time() - t0, 4))
np.save("/tmp/ab_out_%s.npy" % os.environ["AB_TAG"], y)
prof = {}
with torch.no_grad():
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as pr:
        enh(wav, 48000)
        torch.cuda.synchronize()
for evt in pr.key_averages():
    us = getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0)
    if us > 0:
        prof[evt.key[:90]] = [evt.count, round(us / 1000.0, 2)]
print(json.dumps({"tag": os.environ["AB_TAG"], "ts": ts, "median": sorted(ts)[1],
                  "flags": {"pre": getattr(enh.fused_ln, "has_mamba_pre", False),
                            "flip": getattr(enh.fused_ln, "has_mamba_pre_flip", False),
                            "post": getattr(enh.fused_ln, "has_mamba_post", False),
                            "proj": getattr(enh.fused_ln, "has_scan_proj", False),
                            "use_proj": getattr(enh.fused_ln, "use_scan_proj", None)},
                  "prof": prof}))
'''


def scan_proj_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """scan_proj / mamba_post_proj kernel checks vs the fwd_dt + out_proj path."""
    from reuse_core.fused_ln import CudaFusedLN, TorchFusedLN

    ext = load_ext(so_path)
    out: dict = {"so_path": so_path, "has_scan_proj": hasattr(ext, "scan_proj"),
                 "has_mamba_post_proj": hasattr(ext, "mamba_post_proj")}
    if not out["has_scan_proj"]:
        return out
    cuda = CudaFusedLN(ext)
    from server_cuda import CudaEnhancer
    from mamba_ssm.ops import selective_scan_interface as ssi

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    scan = ssi.selective_scan_cuda
    tmb = enh.model.TSMamba[0].time_mamba
    fmb = enh.model.TSMamba[0].freq_mamba

    checks = {}
    torch.manual_seed(0)
    for tag, fw, (B, L) in (
            ("time_4x256", tmb.forward_blocks, (4, 256)),
            ("freq_4x256", fmb.backward_blocks, (4, 256)),
            ("time_3x512", tmb.backward_blocks, (3, 512)),
            ("freq_2x128", fmb.forward_blocks, (2, 128))):
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        conv_out, z, x_dbl = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                            fw.conv1d.bias, fw.x_proj.weight, B, L)
        up, zp, x_dbl_p = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                         fw.conv1d.bias, fw.x_proj.weight, B, L, pos_major=True)
        A, Dv, dt_bias, dt_w = cuda.scan_params(fw)
        # base path: fwd_dt scan then the strided double-rounded out_proj
        out_z = scan.fwd_dt(conv_out, x_dbl[:, :4], dt_w, A, x_dbl[:, 4:20].unsqueeze(1),
                            x_dbl[:, 20:36].unsqueeze(1), Dv, z, dt_bias, True)[0]
        wb = fw.out_proj.weight.to(torch.bfloat16)
        with torch.no_grad():
            yb = (out_z.float().transpose(1, 2) @ wb.float().t()).to(torch.bfloat16)
            if fw.out_proj.bias is not None:
                yb = (yb.float() + fw.out_proj.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
            yb = yb.transpose(1, 2)
            yc = cuda.scan_proj(up, zp, x_dbl_p, dt_w, A, Dv, dt_bias, fw.out_proj.weight,
                                fw.out_proj.bias, B, L)
        rec = {"shape": list(yc.shape), "strides": list(yc.stride()),
               "pos_major_pm_eq": bool(torch.equal(up.transpose(1, 2), conv_out)
                                       and torch.equal(zp.transpose(1, 2), z)),
               "num_diff_vs_fwd_dt_linear": int((yc != yb).sum()), "numel": yc.numel(),
               "max_abs_vs_fwd_dt_linear": float((yc.float() - yb.float()).abs().max())}
        del x, conv_out, z, x_dbl, up, zp, x_dbl_p, out_z, yb, yc
        torch.cuda.empty_cache()
        checks[tag] = rec
    out["scan_proj_vs_fwd_dt_out_proj"] = checks

    # fp32 reference (pure torch scan) on a small shape
    rec = {}
    for tag, fw, (B, L) in (("time_2x128", tmb.forward_blocks, (2, 128)),
                            ("freq_2x192", fmb.backward_blocks, (2, 192))):
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        up, zp, x_dbl = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                       fw.conv1d.bias, fw.x_proj.weight, B, L, pos_major=True)
        A, Dv, dt_bias, dt_w = cuda.scan_params(fw)
        yc = cuda.scan_proj(up, zp, x_dbl, dt_w, A, Dv, dt_bias, fw.out_proj.weight,
                            fw.out_proj.bias, B, L)
        with torch.no_grad():
            yr = TorchFusedLN().scan_proj(up, zp, x_dbl, dt_w, A, Dv, dt_bias,
                                          fw.out_proj.weight, fw.out_proj.bias, B, L).cuda()
        d = (yc.float() - yr.float()).abs()
        a = yc.detach().float().cpu().numpy().ravel()
        b = yr.detach().float().cpu().numpy().ravel()
        sig = float((b * b).sum())
        noise = float(((a - b) ** 2).sum())
        rec[tag] = {"max_abs": float(d.max()), "num_diff": int((yc != yr).sum()),
                    "numel": yc.numel(),
                    "si_sdr_db": round(10 * math.log10(sig / max(noise, 1e-30)), 2)}
        del x, up, zp, x_dbl, yc, yr
        torch.cuda.empty_cache()
    out["scan_proj_vs_fp32_reference"] = rec

    # mamba_post_proj vs mamba_post on identical branch outputs
    post = {}
    B, J, L, D = 1, 4, 192, 64
    yf = (torch.randn(D, B * J, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
    yb2 = (torch.randn(D, B * J, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
    residual = torch.randn(B * J, L, 64, device="cuda")
    for name, mb in (("time", tmb), ("freq", fmb)):
        zf = (torch.randn(256, B * J, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        zb = (torch.randn(256, B * J, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        wf = mb.forward_blocks.out_proj.weight.to(torch.bfloat16)
        wb_ = mb.backward_blocks.out_proj.weight.to(torch.bfloat16)
        bf_ = mb.forward_blocks.out_proj.bias
        bb_ = mb.backward_blocks.out_proj.bias
        cf = (zf.float().transpose(1, 2) @ wf.float().t()).to(torch.bfloat16)
        if bf_ is not None:
            cf = (cf.float() + bf_.to(torch.bfloat16).float()).to(torch.bfloat16)
        cb = (zb.float().transpose(1, 2) @ wb_.float().t()).to(torch.bfloat16)
        if bb_ is not None:
            cb = (cb.float() + bb_.to(torch.bfloat16).float()).to(torch.bfloat16)
        cf = cf.transpose(1, 2).contiguous()
        cb = cb.transpose(1, 2).contiguous()
        with torch.no_grad():
            r0 = cuda.mamba_post(zf, zb, residual, mb, B, L, J, L, L, True, True, True, True)
            r1 = cuda.mamba_post_proj(cf, cb, residual, mb, B, L, J, L, L, True, True, True, True)
        post[name] = [{"num_diff": int((a != b).sum()), "numel": a.numel(),
                       "max_abs": float((a.float() - b.float()).abs().max())}
                      for a, b in zip(r0, r1)]
        del zf, zb, r0, r1
        torch.cuda.empty_cache()
    out["mamba_post_proj_vs_mamba_post"] = post

    # timing at the production shapes (kernel only)
    ms = {}
    for tag, fw, (B, L) in (("time_481x1536", tmb.forward_blocks, (481, 1536)),
                            ("freq_1501x512", fmb.backward_blocks, (1501, 512))):
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16)
        conv_out, z, x_dbl = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                            fw.conv1d.bias, fw.x_proj.weight, B, L)
        up, zp, x_dbl_p = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                         fw.conv1d.bias, fw.x_proj.weight, B, L, pos_major=True)
        A, Dv, dt_bias, dt_w = cuda.scan_params(fw)
        with torch.no_grad():
            t_pre = time_cuda(lambda: cuda.mamba_pre(x, fw.in_proj.weight,
                                                     fw.conv1d.weight.view(256, 4),
                                                     fw.conv1d.bias, fw.x_proj.weight, B, L,
                                                     pos_major=True), n=5, warmup=2)
            t_new = time_cuda(lambda: cuda.scan_proj(up, zp, x_dbl_p, dt_w, A, Dv, dt_bias,
                                                     fw.out_proj.weight, fw.out_proj.bias, B, L),
                              n=5, warmup=2)
            t_scan = time_cuda(lambda: scan.fwd_dt(conv_out, x_dbl[:, :4], dt_w, A,
                                                   x_dbl[:, 4:20].unsqueeze(1),
                                                   x_dbl[:, 20:36].unsqueeze(1), Dv, z, dt_bias, True),
                               n=5, warmup=2)
        mm = enh.model.TSMamba[0].time_mamba if tag.startswith("time") else enh.model.TSMamba[0].freq_mamba
        up, zp, x_dbl_p = cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                         fw.conv1d.bias, fw.x_proj.weight, B, L, pos_major=True)
        with torch.no_grad():
            t_pre = time_cuda(lambda: cuda.mamba_pre(x, fw.in_proj.weight, fw.conv1d.weight.view(256, 4),
                                                     fw.conv1d.bias, fw.x_proj.weight, B, L,
                                                     pos_major=True), n=5, warmup=2)
        zf = (torch.randn(256, B, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        zb = (torch.randn(256, B, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        cf = (torch.randn(64, B, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        cb = (torch.randn(64, B, L, device="cuda") * 0.5).to(torch.bfloat16).permute(1, 0, 2)
        res = torch.randn(B, L, 64, device="cuda")
        with torch.no_grad():
            t_post = time_cuda(lambda: cuda.mamba_post(zf, zb, res, mm, 1, L, B, L, B,
                                                       True, True, True, False), n=5, warmup=2)
            t_postp = time_cuda(lambda: cuda.mamba_post_proj(cf, cb, res, mm, 1, L, B, L, B,
                                                             True, True, True, False), n=5, warmup=2)
        ms[tag] = {"scan_proj_ms": round(t_new, 3), "fwd_dt_ms": round(t_scan, 3),
                   "mamba_pre_pm_ms": round(t_pre, 3),
                   "mamba_post_ms": round(t_post, 3), "mamba_post_proj_ms": round(t_postp, 3)}
        del zf, zb, cf, cb, res
        torch.cuda.empty_cache()
        del x, conv_out, z, x_dbl, up, zp, x_dbl_p
        torch.cuda.empty_cache()
    out["kernel_ms"] = ms
    return out


_LONG_SUBPROC = r'''
import json, os, sys, time
sys.path.insert(0, "/root")
import numpy as np, torch
from server_cuda import CudaEnhancer
wav = np.load("/tmp/long_wav.npy")
enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
W, HOP = 30 * 48000, 22 * 48000
def run_channel(c):
    n = len(c)
    y = np.zeros(n, dtype=np.float32)
    for i0 in range(0, max(n - W, 0) + 1, HOP):
        seg = c[i0:i0 + W]
        if len(seg) < W:
            seg = np.pad(seg, (0, W - len(seg)))
        out = enh(seg, 48000)
        end = min(i0 + W, n)
        y[i0:end] = out[:end - i0]
    return y
def run(x):
    if x.ndim == 1:
        return run_channel(x)
    return np.stack([run_channel(x[:, c]) for c in range(x.shape[1])], axis=1)
enh(wav[:W] if wav.ndim == 1 else wav[:W, 0], 48000)
torch.cuda.synchronize()
t0 = time.time()
y = run(wav)
torch.cuda.synchronize()
dt = round(time.time() - t0, 3)
np.save("/tmp/long_out_%s.npy" % os.environ["AB_TAG"], y)
print(json.dumps({"tag": os.environ["AB_TAG"], "seconds": dt, "dur": round(len(wav) / 48000.0, 1),
                  "proj": getattr(enh.fused_ln, "has_scan_proj", False),
                  "use_proj": getattr(enh.fused_ln, "use_scan_proj", None)}))
'''


def long_ab(wav_raw: bytes, base_so: str = "/kernel/ship/reuse_fused_ln.so",
            cand_so: str = "/kernel/test/reuse_fused_ln.so", seconds: int = 600) -> dict:
    """600 s GPU-pass A/B: mono and stereo, base vs cand extension, fresh processes."""
    import os
    import subprocess
    import sys

    wav = decode_wav(wav_raw)
    n = seconds * SR
    mono = np.tile(wav, int(np.ceil(n / len(wav))))[:n].astype(np.float32)
    rng = np.random.default_rng(0)
    st2 = np.roll(mono, 4800) * 0.9 + rng.standard_normal(n).astype(np.float32) * 0.005
    script = "/tmp/long_sub.py"
    with open(script, "w") as f:
        f.write(_LONG_SUBPROC)
    env0 = dict(os.environ)
    env0.pop("REUSE_MAMBA_POST", None)
    env0.pop("REUSE_MAMBA_PRE", None)
    env0.pop("REUSE_SCAN_PROJ", None)
    out = {}
    for tag, arr in (("mono", mono.reshape(-1, 1)), ("stereo", np.stack([mono, st2], axis=1))):
        np.save("/tmp/long_wav.npy", arr)
        rec = {}
        for name, so in (("base", base_so), ("cand", cand_so)):
            env = dict(env0)
            env["REUSE_FUSED_LN_SO"] = so
            env["AB_TAG"] = f"{tag}_{name}"
            p = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env,
                               timeout=1200)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            rec[name] = json.loads(line[-1]) if line else {"error": (p.stderr or p.stdout)[-600:]}
        if "seconds" not in rec.get("base", {}) or "seconds" not in rec.get("cand", {}):
            out[tag] = rec
            continue
        yb = np.load(f"/tmp/long_out_{tag}_base.npy")
        yc = np.load(f"/tmp/long_out_{tag}_cand.npy")
        rec["speedup"] = round(rec["base"]["seconds"] / rec["cand"]["seconds"], 4)
        rec["si_sdr_cand_vs_base"] = round(si_sdr(yc, yb), 2)
        rec["max_abs_cand_vs_base"] = float(np.abs(np.asarray(yc) - np.asarray(yb)).max())
        out[tag] = rec
    return out


def ab_fresh(wav_raw: bytes, base_so: str = "/kernel/ship/reuse_fused_ln.so",
             cand_so: str = "/kernel/test/reuse_fused_ln.so", runs: int = 2) -> dict:
    """Fresh-process A/B of two extensions through the production bf16 path."""
    import os
    import subprocess
    import sys

    wav = decode_wav(wav_raw)
    np.save("/tmp/ab_wav.npy", wav)
    script = "/tmp/ab_sub.py"
    with open(script, "w") as f:
        f.write(_AB_SUBPROC)
    env0 = dict(os.environ)
    env0.pop("REUSE_MAMBA_POST", None)
    env0.pop("REUSE_MAMBA_PRE", None)
    res = {"base": [], "cand": []}
    for r in range(runs):
        order = [("base", base_so), ("cand", cand_so)] if r % 2 == 0 else [("cand", cand_so),
                                                                           ("base", base_so)]
        for name, so in order:
            env = dict(env0)
            env["REUSE_FUSED_LN_SO"] = so
            env["AB_TAG"] = f"{name}_{r}"
            p = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env,
                               timeout=600)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            if not line:
                res[name].append({"error": (p.stderr or p.stdout)[-800:]})
                continue
            res[name].append(json.loads(line[-1]))
    out = {"runs": res}
    for name in ("base", "cand"):
        meds = [r["median"] for r in res[name] if "median" in r]
        if meds:
            out[f"{name}_medians"] = meds
            out[f"{name}_mean"] = round(sum(meds) / len(meds), 4)
    if "base_mean" in out and "cand_mean" in out:
        out["speedup"] = round(out["base_mean"] / out["cand_mean"], 4)
        yb = np.load("/tmp/ab_out_base_0.npy")
        yc = np.load("/tmp/ab_out_cand_0.npy")
        out["si_sdr_cand_vs_base"] = round(si_sdr(yc, yb), 2)
        out["max_abs_cand_vs_base"] = float(np.abs(yc - yb).max())
        out["byte_identical"] = bool(np.array_equal(yb, yc))
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["profile", "verify", "checks"])
    ap.add_argument("--wav", required=True)
    a = ap.parse_args()
    if a.mode == "checks":
        print(json.dumps(kernel_checks(), indent=1))
        raise SystemExit(0)
    raw = Path(a.wav).read_bytes()
    fn = {"profile": profile, "verify": verify_mamba_pre}[a.mode]
    print(json.dumps(fn(raw), indent=1))
