#!/usr/bin/env python3
"""GPU benchmark for patched mamba_ssm selective_scan kernels (runs in Modal).

Loads the stock wheel extension plus any number of patched extensions built by
build_ext.py (each under its own module name `sscan_<variant>`), checks their
output against the stock kernel and the reference scan, then measures:

  * scan-only time at RE-USE's 30 s / 48 kHz shapes (time 481x1501, freq
    1501x481 and padded 1501x512), interleaved across variants;
  * one MambaBlock (time_mamba / freq_mamba) per variant;
  * the full 30 s window through CudaEnhancer (bf16, pad_mode=1), interleaved;
  * quality: SI-SDR of each variant's bf16 output against the fp32 reference
    and against the stock bf16 output.

All timing loops interleave variants so clock/thermal drift hits every variant
equally; medians are reported alongside the raw runs.
"""
from __future__ import annotations

import importlib.util
import io
import json
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch

D_MODEL = 256
D_STATE = 16
TIME_SHAPE = (481, 1501)     # (batch, seqlen) at 30 s / 48 kHz
FREQ_SHAPE = (1501, 481)
FREQ_PAD_SHAPE = (1501, 512)


def load_ext(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def make_inputs(B: int, L: int, dtype=torch.bfloat16, seed: int = 0, model_strides: bool = True):
    """Scan inputs shaped like the model's (u contiguous, delta/z strided views)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    D, N = D_MODEL, D_STATE
    u = torch.randn(B, D, L, device="cuda", dtype=dtype, generator=g)
    if model_strides:
        # delta: rearrange("d (b l) -> b d l") of a contiguous [D, B*L]
        delta = torch.randn(D, B, L, device="cuda", dtype=dtype, generator=g).permute(1, 0, 2)
        # z: chunk(2, dim=1) of a contiguous [B, 2D, L]
        z = torch.randn(B, 2 * D, L, device="cuda", dtype=dtype, generator=g)[:, :D, :]
    else:
        delta = torch.randn(B, D, L, device="cuda", dtype=dtype, generator=g)
        z = torch.randn(B, D, L, device="cuda", dtype=dtype, generator=g)
    A = -torch.exp(torch.randn(D, N, device="cuda", generator=g) * 0.1)
    Bm = torch.randn(B, 1, N, L, device="cuda", dtype=dtype, generator=g)
    Cm = torch.randn(B, 1, N, L, device="cuda", dtype=dtype, generator=g)
    Dv = torch.randn(D, device="cuda", generator=g)
    db = torch.randn(D, device="cuda", generator=g) * 0.1
    return u, delta, A, Bm, Cm, Dv, z, db


def run_fwd(mod, inp):
    u, delta, A, Bm, Cm, Dv, z, db = inp
    return mod.fwd(u, delta, A, Bm, Cm, Dv, z, db, True)


def check_variant(mod, stock, ref_fn, shapes) -> dict:
    out = {}
    for (B, L, dtype) in shapes:
        inp = make_inputs(B, L, dtype=dtype, seed=7)
        o, x, oz = run_fwd(mod, inp)
        ro, rx, roz = run_fwd(stock, inp)
        d = (oz.float() - roz.float()).abs()
        denom = roz.float().abs().max().clamp_min(1e-6)
        rec = {
            "max_abs": float(d.max()),
            "max_rel": float(d.max() / denom),
            "mean_abs": float(d.mean()),
        }
        if B * L <= 200_000:
            ref = ref_fn(*inp, delta_softplus=True)
            rec["vs_ref_max_abs"] = float((oz.float() - ref.float()).abs().max())
        out[f"B{B}_L{L}_{str(dtype).split('.')[-1]}"] = rec
        del inp, o, x, oz, ro, rx, roz
        torch.cuda.empty_cache()
    return out


def time_scan(mod, inp, iters: int = 8, warmup: int = 3) -> float:
    for _ in range(warmup):
        run_fwd(mod, inp)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        run_fwd(mod, inp)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def make_dt_inputs(B: int, L: int, dtype=torch.bfloat16, seed: int = 0):
    """Inputs for fwd_dt: x_dbl [B, 4 + 2*N, L] with dt_x/B/C as views."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    D, N = D_MODEL, D_STATE
    u = torch.randn(B, D, L, device="cuda", dtype=dtype, generator=g)
    x_dbl = torch.randn(B, 4 + 2 * N, L, device="cuda", dtype=dtype, generator=g)
    dt_x = x_dbl[:, :4]
    Bm = x_dbl[:, 4:4 + N].unsqueeze(1)
    Cm = x_dbl[:, 4 + N:].unsqueeze(1)
    dt_w = torch.randn(D, 4, device="cuda", dtype=dtype, generator=g)
    A = -torch.exp(torch.randn(D, N, device="cuda", generator=g) * 0.1)
    Dv = torch.randn(D, device="cuda", generator=g)
    z = torch.randn(B, 2 * D, L, device="cuda", dtype=dtype, generator=g)[:, :D, :]
    db = torch.randn(D, device="cuda", generator=g) * 0.1
    return u, dt_x, dt_w, A, Bm, Cm, Dv, z, db


def time_scan_dt(mod, inp, iters: int = 8, warmup: int = 3) -> float:
    u, dt_x, dt_w, A, Bm, Cm, Dv, z, db = inp
    for _ in range(warmup):
        mod.fwd_dt(u, dt_x, dt_w, A, Bm, Cm, Dv, z, db, True)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        mod.fwd_dt(u, dt_x, dt_w, A, Bm, Cm, Dv, z, db, True)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def debug_warp(variant: str = "w4i16", build_root: str = "/builds") -> dict:
    """Tiny-shape numeric comparison of a warp variant vs stock and the reference."""
    from mamba_ssm.ops import selective_scan_interface as ssi
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    stock = ssi.selective_scan_cuda
    mod = load_ext(f"sscan_{variant}", str(Path(build_root) / variant / f"sscan_{variant}.so"))
    out = {}
    for (B, D, L, N) in [(1, 4, 512, 1), (1, 4, 512, 16), (1, 8, 1501, 16), (1, 8, 1536, 16)]:
        torch.manual_seed(0)
        u = torch.randn(B, D, L, device="cuda", dtype=torch.bfloat16)
        delta = torch.randn(B, D, L, device="cuda", dtype=torch.bfloat16) * 0.5
        A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
        Bm = torch.randn(B, 1, N, L, device="cuda", dtype=torch.bfloat16)
        Cm = torch.randn(B, 1, N, L, device="cuda", dtype=torch.bfloat16)
        Dv = torch.zeros(D, device="cuda")
        db = torch.zeros(D, device="cuda")
        res = mod.fwd(u, delta, A, Bm, Cm, Dv, None, db, True)
        rres = stock.fwd(u, delta, A, Bm, Cm, Dv, None, db, True)
        o, x = res[0], res[1]
        ro, rx = rres[0], rres[1]
        ref = selective_scan_ref(u, delta, A, Bm, Cm, Dv, None, db, delta_softplus=True)
        torch.cuda.synchronize()
        key = f"B{B}_D{D}_L{L}_N{N}"
        out[key] = {
            "warp_vs_stock": float((o.float() - ro.float()).abs().max()),
            "stock_vs_ref": float((ro.float() - ref.float()).abs().max()),
            "warp_vs_ref": float((o.float() - ref.float()).abs().max()),
            "warp_head": [round(v, 4) for v in o[0, 0, :6].float().tolist()],
            "stock_head": [round(v, 4) for v in ro[0, 0, :6].float().tolist()],
            "ref_head": [round(v, 4) for v in ref[0, 0, :6].float().tolist()],
            "per_dim": [float((o[0, d].float() - ro[0, d].float()).abs().max()) for d in range(D)],
            "x_vs_stock": float((x.float() - rx.float()).abs().max()),
        }
        print(f"[debug] {key}: {json.dumps(out[key])}", flush=True)
        del u, delta, A, Bm, Cm, Dv, db, o, x, ro, rx, ref
        torch.cuda.empty_cache()
    return out


def scan_only(variants: list[str], repeats: int = 3, scan_iters: int = 8,
              build_root: str = "/builds") -> dict:
    """Scan-only microbenchmark (no model load) for quick screening."""
    from mamba_ssm.ops import selective_scan_interface as ssi

    mods = {"wheel": ssi.selective_scan_cuda}
    for v in variants:
        mods[v] = load_ext(f"sscan_{v}", str(Path(build_root) / v / f"sscan_{v}.so"))
    names = ["wheel"] + [v for v in variants if v != "wheel"]
    shapes = {"time_481x1501": (481, 1501), "freq_1501x512": (1501, 512), "freq_1501x481": (1501, 481)}
    res = {}
    for key, (B, L) in shapes.items():
        inp = make_inputs(B, L, dtype=torch.bfloat16, seed=11)
        times = {v: [] for v in names}
        for _ in range(repeats):
            for v in names:
                times[v].append(time_scan(mods[v], inp, iters=scan_iters))
        del inp
        torch.cuda.empty_cache()
        res[key] = {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
                    for v, ts in times.items()}
        base = res[key]["wheel"]["median"]
        print(f"[scan] {key}: " + "  ".join(
            f"{v} {x['median']:.2f}ms ({base / x['median']:.2f}x)" for v, x in res[key].items()), flush=True)
    return res


def smoke(variants: list[str], build_root: str = "/builds") -> dict:
    """Fast correctness smoke test on small shapes (catches hangs/bad output)."""
    from mamba_ssm.ops import selective_scan_interface as ssi

    stock = ssi.selective_scan_cuda
    out = {}
    for v in variants:
        mod = load_ext(f"sscan_{v}", str(Path(build_root) / v / f"sscan_{v}.so"))
        for (B, L) in [(2, 100), (2, 512), (2, 1501), (4, 481), (4, 1536)]:
            inp = make_inputs(B, L, dtype=torch.bfloat16, seed=3)
            o, x, oz = run_fwd(mod, inp)
            ro, rx, roz = run_fwd(stock, inp)
            torch.cuda.synchronize()
            d = float((oz.float() - roz.float()).abs().max())
            out[f"{v}_B{B}_L{L}"] = d
            print(f"[smoke] {v} B={B} L={L} max_abs={d:.3e}", flush=True)
            del inp, o, x, oz, ro, rx, roz
            torch.cuda.empty_cache()
    return out


def run(variants: list[str], wav_raw: bytes, repeats: int = 3, scan_iters: int = 8,
        build_root: str = "/builds") -> dict:
    from mamba_ssm.ops import selective_scan_interface as ssi
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    stock = ssi.selective_scan_cuda
    mods = {"wheel": stock}
    for v in variants:
        if v == "wheel":
            continue
        path = Path(build_root) / v / f"sscan_{v}.so"
        mods[v] = load_ext(f"sscan_{v}", str(path))
    names = ["wheel"] + [v for v in variants if v != "wheel"]
    print(f"[bench] variants: {names}", flush=True)

    result: dict = {"variants": names}

    # ---- correctness
    shapes = [
        (2, 100, torch.bfloat16),
        (2, 1501, torch.bfloat16),
        (4, 481, torch.bfloat16),
        (4, 512, torch.bfloat16),
        (2, 1501, torch.float32),
        (4, 512, torch.float32),
    ]
    corr = {}
    for v in names:
        if v == "wheel":
            continue
        corr[v] = check_variant(mods[v], stock, selective_scan_ref, shapes)
        print(f"[check] {v}: {json.dumps(corr[v])}", flush=True)
    result["correctness"] = corr

    # ---- scan-only microbenchmark at the real shapes
    scan_shapes = {
        "time_481x1501": (TIME_SHAPE[0], TIME_SHAPE[1]),
        "freq_1501x481": (FREQ_SHAPE[0], FREQ_SHAPE[1]),
        "freq_1501x512": (FREQ_PAD_SHAPE[0], FREQ_PAD_SHAPE[1]),
    }
    scan_times: dict[str, dict[str, list[float]]] = {k: {v: [] for v in names} for k in scan_shapes}
    for key, (B, L) in scan_shapes.items():
        inp = make_inputs(B, L, dtype=torch.bfloat16, seed=11)
        for _ in range(repeats):
            for v in names:
                scan_times[key][v].append(time_scan(mods[v], inp, iters=scan_iters))
        del inp
        torch.cuda.empty_cache()
    result["scan_ms"] = {
        k: {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
            for v, ts in d.items()}
        for k, d in scan_times.items()
    }
    for k, d in result["scan_ms"].items():
        base = d["wheel"]["median"]
        print(f"[scan] {k}: " + "  ".join(
            f"{v} {x['median']:.2f}ms ({base / x['median']:.2f}x)" for v, x in d.items()), flush=True)

    # ---- end-to-end on one 30 s window
    from reuse_core.stft import mag_phase_stft
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=1)
    ssi.selective_scan_cuda = stock
    enh(wav[:48000], 48000)
    torch.cuda.synchronize()

    # what dtype flows between blocks? (nn.LayerNorm under autocast returns fp32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t = torch.tensor(wav[None, :], device="cuda")
        mag, pha = mag_phase_stft(t, 48000)
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda")], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device="cuda")], dim=-2)
        x = enh.model.dense_encoder(x)
        dtypes = [str(x.dtype)]
        for blk in enh.model.TSMamba[:2]:
            x = blk(x)
            dtypes.append(str(x.dtype))
    result["block_dtypes"] = dtypes
    print("[dtypes] " + " -> ".join(dtypes), flush=True)

    enh.amp = "none"
    ref_out = enh(wav, 48000)
    enh.amp = "bf16"
    stock_out = enh(wav, 48000)
    torch.cuda.synchronize()

    def run_e2e(tag: str, mods_: dict, names_: list[str]):
        e2e: dict[str, list[float]] = {v: [] for v in names_}
        outs: dict[str, np.ndarray] = {}
        for _ in range(repeats):
            for v in names_:
                ssi.selective_scan_cuda = mods_[v]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = enh(wav, 48000)
                torch.cuda.synchronize()
                e2e[v].append(time.perf_counter() - t0)
                outs[v] = out
        res = {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
               for v, ts in e2e.items()}
        base = res["wheel"]["median"] if "wheel" in res else min(x["median"] for x in res.values())
        print(f"[e2e:{tag}] " + "  ".join(
            f"{v} {x['median']:.3f}s ({base / x['median']:.3f}x)" for v, x in res.items()), flush=True)
        qual = {}
        for v in names_:
            d = np.abs(outs[v] - stock_out)
            qual[v] = {
                "si_sdr_vs_fp32": round(si_sdr(outs[v], ref_out), 2),
                "si_sdr_vs_stock_bf16": round(si_sdr(outs[v], stock_out), 2),
                "max_abs_vs_stock": float(d.max()),
            }
        print(f"[quality:{tag}] " + json.dumps(qual), flush=True)
        return res, qual, outs

    e2e_res, qual, outs = run_e2e("base", mods, names)
    result["e2e_s"] = e2e_res
    result["quality"] = qual

    # ---- one MambaBlock breakdown (time_mamba / freq_mamba)
    m = enh.model
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t = torch.tensor(wav[None, :], device="cuda")
        mag, pha = mag_phase_stft(t, 48000)
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda")], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device="cuda")], dim=-2)
        xe = m.dense_encoder(x)
        blk = m.TSMamba[0]
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        xf = xe.permute(0, 2, 1, 3).reshape(b * tt, ff, c)
        xfp = torch.nn.functional.pad(xf, (0, 0, 0, 512 - ff))
        blk_times = {"time_mamba": {v: [] for v in names}, "freq_mamba": {v: [] for v in names}}
        for _ in range(repeats):
            for v in names:
                ssi.selective_scan_cuda = mods[v]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                blk.time_mamba(xt)
                torch.cuda.synchronize()
                blk_times["time_mamba"][v].append(time.perf_counter() - t0)
                t0 = time.perf_counter()
                blk.freq_mamba(xfp)
                torch.cuda.synchronize()
                blk_times["freq_mamba"][v].append(time.perf_counter() - t0)
    result["block_ms"] = {
        k: {v: round(statistics.median(ts) * 1000, 1) for v, ts in d.items()}
        for k, d in blk_times.items()
    }
    print("[block] " + json.dumps(result["block_ms"]), flush=True)

    # ---- where the non-scan time goes inside one MambaBlock (stock kernel)
    result["profile_ms"] = profile_block(enh, xt, xf, xfp, stock)
    print("[profile] " + json.dumps(result["profile_ms"]), flush=True)

    # ---- pad both scans to multiples of 512 (freq 481->512, time 1501->1536):
    # the warp kernel's chunk is 512, so an even length enables vectorized loads.
    for blk in enh.model.TSMamba:
        blk.pad_mode = 2
        blk._chunk_for = lambda L, pad_mode=0: 512 if L <= 1536 else 2048
    enh(wav[:48000], 48000)
    torch.cuda.synchronize()
    e2e_res_pad, qual_pad, _ = run_e2e("pad1536", mods, names)
    result["e2e_pad1536_s"] = e2e_res_pad
    result["quality_pad1536"] = qual_pad

    # ---- bf16 LayerNorm: nn.LayerNorm under autocast promotes to fp32 and
    # makes the whole inter-block glue run in fp32; F.layer_norm on bf16 keeps
    # fp32 accumulation but returns bf16.
    import torch.nn.functional as F

    class _Bf16Norm(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm

        def forward(self, x):
            if x.dtype in (torch.bfloat16, torch.float16):
                with torch.autocast(device_type=x.device.type, enabled=False):
                    return F.layer_norm(x, self.norm.normalized_shape,
                                        self.norm.weight.to(x.dtype), self.norm.bias.to(x.dtype),
                                        self.norm.eps)
            return self.norm(x)

    for blk in enh.model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            mb.norm = _Bf16Norm(mb.norm)
    enh(wav[:48000], 48000)
    torch.cuda.synchronize()
    e2e_res2, qual2, _ = run_e2e("bf16norm+pad1536", mods, names)
    result["e2e_bf16norm_pad_s"] = e2e_res2
    result["quality_bf16norm_pad"] = qual2

    # ---- diagnostic: stock fp32 LayerNorm with bf16-rounded affine params.
    # Isolates how much of the bf16-norm quality drop is the weight/bias rounding.
    class _Fp32NormBf16W(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.norm = norm.norm if hasattr(norm, "norm") else norm
            self.register_buffer("w16", self.norm.weight.detach().to(torch.bfloat16).float())
            self.register_buffer("b16", self.norm.bias.detach().to(torch.bfloat16).float())

        def forward(self, x):
            return F.layer_norm(x, self.norm.normalized_shape, self.w16, self.b16, self.norm.eps)

    for blk in enh.model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            mb.norm = _Fp32NormBf16W(mb.norm)
    enh(wav[:48000], 48000)
    torch.cuda.synchronize()
    e2e_res5, qual5, _ = run_e2e("fp32norm_bf16w+pad1536", mods, names)
    result["e2e_fp32norm_bf16w_s"] = e2e_res5
    result["quality_fp32norm_bf16w"] = qual5
    return result


def run_variants(variants: list[str], wav_raw: bytes, repeats: int = 3, scan_iters: int = 8,
                 build_root: str = "/builds", base: str = "w4i16") -> dict:
    """Compare scan variants on the shipped padded path (pad_mode=3).

    Scan-only at the padded shapes (time 481x1536, freq 1501x512) and the
    unpadded shapes, then the full 30 s window through CudaEnhancer with
    pad_mode=3, interleaved across variants; SI-SDR vs the fp32 reference and
    vs the base variant's bf16 output.
    """
    import os
    from mamba_ssm.ops import selective_scan_interface as ssi
    from server_cuda import CudaEnhancer

    stock = ssi.selective_scan_cuda
    mods = {}
    for v in variants:
        mods[v] = stock if v == "wheel" else load_ext(
            f"sscan_{v}", str(Path(build_root) / v / f"sscan_{v}.so"))
    names = list(variants)
    result: dict = {"variants": names}

    scan_shapes = {
        "time_481x1536": (481, 1536),
        "freq_1501x512": (1501, 512),
        "time_481x1501": (481, 1501),
        "freq_1501x481": (1501, 481),
    }
    scan_times: dict[str, dict[str, list[float]]] = {k: {v: [] for v in names} for k in scan_shapes}
    for key, (B, L) in scan_shapes.items():
        inp = make_inputs(B, L, dtype=torch.bfloat16, seed=11)
        for _ in range(repeats):
            for v in names:
                scan_times[key][v].append(time_scan(mods[v], inp, iters=scan_iters))
        del inp
        torch.cuda.empty_cache()
    result["scan_ms"] = {
        k: {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
            for v, ts in d.items()}
        for k, d in scan_times.items()
    }
    for k, d in result["scan_ms"].items():
        b = d[base]["median"] if base in d else d[names[0]]["median"]
        print(f"[scan] {k}: " + "  ".join(
            f"{v} {x['median']:.2f}ms ({b / x['median']:.2f}x)" for v, x in d.items()), flush=True)

    dt_mods = [v for v in names if hasattr(mods[v], "fwd_dt")]
    if dt_mods:
        dt_times: dict[str, dict[str, list[float]]] = {k: {v: [] for v in dt_mods} for k in ("time_481x1536", "freq_1501x512")}
        for key, (B, L) in (("time_481x1536", (481, 1536)), ("freq_1501x512", (1501, 512))):
            inp = make_inputs(B, L, dtype=torch.bfloat16, seed=11)
            dinp = make_dt_inputs(B, L, dtype=torch.bfloat16, seed=11)
            for _ in range(repeats):
                for v in dt_mods:
                    dt_times[key][v].append(time_scan_dt(mods[v], dinp, iters=scan_iters))
            del inp, dinp
            torch.cuda.empty_cache()
        result["dt_scan_ms"] = {
            k: {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
                for v, ts in d.items()}
            for k, d in dt_times.items()
        }
        for k, d in result["dt_scan_ms"].items():
            print(f"[scan_dt] {k}: " + "  ".join(f"{v} {x['median']:.2f}ms" for v, x in d.items()), flush=True)

    wav = decode_wav(wav_raw)
    # build the enhancer with the stock extension, then swap in the variants and
    # force pad_mode=3 (the shipped padded path) on every block
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=1)
    enh.pad_mode = 3
    for blk in enh.model.TSMamba:
        blk.pad_mode = 3
    result["pad_mode"] = enh.pad_mode
    result["block_pad_modes"] = [blk.pad_mode for blk in enh.model.TSMamba[:3]]
    enh(wav, 48000)
    torch.cuda.synchronize()
    enh.amp = "none"
    ref_out = enh(wav, 48000)
    enh.amp = "bf16"
    torch.cuda.synchronize()

    from reuse_core.fused_scan import install_fused_mamba_inner, uninstall_fused_mamba_inner
    e2e: dict[str, list[float]] = {v: [] for v in names}
    outs: dict[str, np.ndarray] = {}
    for _ in range(repeats):
        for v in names:
            ssi.selective_scan_cuda = mods[v]
            uninstall_fused_mamba_inner()
            if hasattr(mods[v], "fwd_dt"):
                install_fused_mamba_inner(mods[v])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = enh(wav, 48000)
            torch.cuda.synchronize()
            e2e[v].append(time.perf_counter() - t0)
            outs[v] = out
    uninstall_fused_mamba_inner()
    res = {v: {"median": round(statistics.median(ts), 3), "runs": [round(t, 3) for t in ts]}
           for v, ts in e2e.items()}
    b = res[base]["median"] if base in res else min(x["median"] for x in res.values())
    print(f"[e2e] " + "  ".join(
        f"{v} {x['median']:.3f}s ({b / x['median']:.3f}x)" for v, x in res.items()), flush=True)
    qual = {}
    for v in names:
        d = np.abs(outs[v] - outs[base]) if base in outs else np.abs(outs[v])
        qual[v] = {
            "si_sdr_vs_fp32": round(si_sdr(outs[v], ref_out), 2),
            "si_sdr_vs_base": round(si_sdr(outs[v], outs[base]), 2) if base in outs else None,
            "max_abs_vs_base": float(d.max()),
        }
    print(f"[quality] " + json.dumps(qual), flush=True)
    result["e2e_s"] = res
    result["quality"] = qual
    return result


def glue_probe(wav_raw: bytes, build_root: str = "/builds") -> dict:
    """Time the MambaBlock glue ops (flip/cat/output_proj/norm/add) with the shipped kernel."""
    import os
    from reuse_core.stft import mag_phase_stft
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    os.environ["REUSE_SCAN_SO"] = str(Path(build_root) / "ship" / "selective_scan_cuda_patched.so")
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    props = torch.cuda.get_device_properties(0)
    out: dict = {"patched": enh.patched_scan, "pad_mode": enh.pad_mode,
                 "device": torch.cuda.get_device_name(0),
                 "sm_count": props.multi_processor_count,
                 "mem_clock_mhz": getattr(props, "memory_clock_rate", None),
                 "mem_bus_width": getattr(props, "memory_bus_width", None)}
    enh(wav, 48000)
    torch.cuda.synchronize()
    m = enh.model
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        t = torch.tensor(wav[None, :], device="cuda")
        mag, pha = mag_phase_stft(t, 48000)
        x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda")], dim=-1)
        x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device="cuda")], dim=-2)
        xe = m.dense_encoder(x)
        b, c, tt, ff = xe.size()
        xt = xe.permute(0, 3, 2, 1).contiguous().view(b * ff, tt, c)
        xf = xe.permute(0, 2, 1, 3).reshape(b * tt, ff, c)
        xfp = torch.nn.functional.pad(xf, (0, 0, 0, 512 - ff))
        blk = m.TSMamba[0]
        mb = blk.time_mamba

        def tm(fn, n=5):
            fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(n):
                fn()
            e.record()
            torch.cuda.synchronize()
            return round(s.elapsed_time(e) / n, 2)

        big = torch.empty(256 * 1024 * 1024, dtype=torch.bfloat16, device="cuda")  # 512 MB
        big2 = torch.empty_like(big)
        out["copy_512mb_ms"] = tm(lambda: big2.copy_(big), n=10)
        out["copy_gbps"] = round(2 * big.numel() * 2 / (out["copy_512mb_ms"] * 1e-3) / 1e9, 1)
        del big, big2
        out["time_block_ms"] = tm(lambda: blk.time_mamba(xt))
        out["freq_block_ms"] = tm(lambda: blk.freq_mamba(xfp))
        xp = torch.nn.functional.pad(xt, (0, 0, 0, 1536 - tt))
        out["time_block_pad_ms"] = tm(lambda: blk.time_mamba(xp))
        out_fw = mb.forward_blocks(xp)[:, :tt] + xt
        xb = torch.flip(xt, dims=[1])
        out_bw = torch.flip(mb.backward_blocks(xb)[:, :tt], dims=[1]) + xt
        out["flip_ms"] = tm(lambda: torch.flip(xt, dims=[1]))
        out["cat_ms"] = tm(lambda: torch.cat([out_fw, out_bw], dim=-1))
        cat = torch.cat([out_fw, out_bw], dim=-1)
        out["output_proj_ms"] = tm(lambda: mb.output_proj(cat))
        out["norm_ms"] = tm(lambda: mb.norm(out_fw))
        out["add_ms"] = tm(lambda: out_fw + xt)
        W = mb.output_proj.weight
        bias = mb.output_proj.bias
        W1, W2 = W[:, :c].to(torch.bfloat16), W[:, c:].to(torch.bfloat16)
        b16 = bias.to(torch.bfloat16)
        c_out = W.shape[0]

        def fused():
            y = torch.nn.functional.linear(out_fw, W1, b16)
            y.view(-1, c_out).addmm_(out_bw.view(-1, c), W2.t())
            return y

        out["fused_proj_ms"] = tm(fused)
        y_ref = mb.output_proj(cat)
        y_fus = fused()
        out["fused_max_abs"] = float((y_ref.float() - y_fus.float()).abs().max())
        out["fused_si_sdr"] = round(si_sdr(y_fus.float().cpu().numpy(), y_ref.float().cpu().numpy()), 2)
    return out


def profile_block(enh, xt, xf, xfp, stock_mod) -> dict:
    """Time each op of one time_mamba / freq_mamba block (stock kernel, bf16)."""
    import torch.nn.functional as F
    from einops import rearrange
    from mamba_ssm.ops import selective_scan_interface as ssi

    ssi.selective_scan_cuda = stock_mod
    blk = enh.model.TSMamba[0]

    def tm(fn, n=3):
        fn()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(n):
            fn()
        e.record()
        torch.cuda.synchronize()
        return round(s.elapsed_time(e) / n, 2)

    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, mb, x in (("time", blk.time_mamba, xt), ("freq", blk.freq_mamba, xfp)):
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
                B = rearrange(x_dbl[:, delta_rank:delta_rank + N], "(b l) dstate -> b 1 dstate l", l=L).contiguous()
                C = rearrange(x_dbl[:, -N:], "(b l) dstate -> b 1 dstate l", l=L).contiguous()
                return B, C

            B, C = bc()
            A = -torch.exp(fw.A_log.float())
            Dv = fw.D.float()
            db = fw.dt_proj.bias.float()

            def scan():
                return stock_mod.fwd(conv_out, delta, A, B, C, Dv, z_, db, True)

            out_, xscan, out_z = scan()

            def out_proj():
                return F.linear(rearrange(out_z, "b d l -> b l d"), fw.out_proj.weight, fw.out_proj.bias)

            y = out_proj()
            out[name] = {
                "in_proj": tm(in_proj),
                "conv": tm(conv),
                "x_proj": tm(x_proj),
                "dt_proj": tm(dt_proj),
                "bc": tm(bc),
                "scan": tm(scan),
                "out_proj": tm(out_proj),
                "mamba_total": tm(lambda: fw(x)),
                "block_total": tm(lambda: mb(x)),
            }
        # block-level glue (flip / add / cat / output_proj / norm) on the time block
        mb = blk.time_mamba
        x = xt
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out_fw = mb.forward_blocks(x) + x
            xb = torch.flip(x, dims=[1])
            out_bw = torch.flip(mb.backward_blocks(xb) + xb, dims=[1])
            cat = torch.cat([out_fw, out_bw], dim=-1)
            outp = mb.output_proj(cat)
            out["glue"] = {
                "flip": tm(lambda: torch.flip(x, dims=[1])),
                "cat": tm(lambda: torch.cat([out_fw, out_bw], dim=-1)),
                "output_proj": tm(lambda: mb.output_proj(cat)),
                "norm": tm(lambda: mb.norm(outp)),
            }
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--wav", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--build-root", default="/builds")
    a = ap.parse_args()
    raw = Path(a.wav).read_bytes()
    res = run(a.variants, raw, repeats=a.repeats, build_root=a.build_root)
    print("RESULT_JSON " + json.dumps(res), flush=True)
