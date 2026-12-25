#!/usr/bin/env python3
"""Kernel checks and A/B for the fused post-scan kernel (mamba_post).

Runs on an L40S with the production image (prebuilt wheels) and the
reuse-kernel-builds volume mounted at /kernel. The candidate extension is
loaded from ``so_path`` (default /kernel/test/reuse_fused_ln.so) so the
shipped /kernel/ship/reuse_fused_ln.so stays untouched until verified.
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F

import bench_kernel

SR = 48000


def load_ext(path: str):
    spec = importlib.util.spec_from_file_location("reuse_fused_ln", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _MB:
    """Minimal MambaBlock-like holder for the mamba_post wrapper."""

    def __init__(self, seed: int = 0, device: str = "cuda"):
        g = torch.Generator(device=device).manual_seed(seed)

        def mk_lin(out_f, in_f, bias=True):
            m = torch.nn.Linear(in_f, out_f, bias=bias).to(device)
            with torch.no_grad():
                m.weight.copy_(torch.randn(out_f, in_f, device=device, generator=g) * 0.1)
                if bias:
                    m.bias.copy_(torch.randn(out_f, device=device, generator=g) * 0.05)
            return m

        # the checkpoint's mamba_ssm.Mamba out_proj has no bias; output_proj does
        self.forward_blocks = torch.nn.Module()
        self.forward_blocks.out_proj = mk_lin(64, 256, bias=False)
        self.backward_blocks = torch.nn.Module()
        self.backward_blocks.out_proj = mk_lin(64, 256, bias=False)
        self.output_proj = mk_lin(64, 128)
        self.norm = torch.nn.LayerNorm(64).to(device)
        with torch.no_grad():
            self.norm.weight.copy_(1.0 + 0.1 * torch.randn(64, device=device, generator=g))
            self.norm.bias.copy_(0.1 * torch.randn(64, device=device, generator=g))


def _make_z(B, J, Lp, seed, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    # same layout as mamba_pre's z_out: [256, B*J, Lp] permuted to [B*J, 256, Lp]
    z = torch.randn(256, B * J, Lp, device=device, dtype=torch.bfloat16, generator=g).permute(1, 0, 2)
    return z


def stock_post(z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next,
               transpose_out, write_fp32, write_bf16, write_flip):
    """The current production path: F.linear x2 + branch_add_cat + output_proj + norm_residual."""
    from reuse_core.fused_ln import TorchFusedLN

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fw = F.linear(z_fw.transpose(1, 2), mb.forward_blocks.out_proj.weight,
                          mb.forward_blocks.out_proj.bias)
        out_bw = F.linear(z_bw.transpose(1, 2), mb.backward_blocks.out_proj.weight,
                          mb.backward_blocks.out_proj.bias)
        fw = out_fw[:, :L, :].float() + residual
        bw = torch.flip(out_bw[:, :L, :], dims=[1]).float() + residual
        cat = torch.cat([fw, bw], dim=-1).to(torch.bfloat16).reshape(B * J * L, 128)
        out = mb.output_proj(cat)
    return TorchFusedLN().norm_residual(
        out.view(B * J, L, 64), residual, mb.norm.weight, mb.norm.bias, mb.norm.eps,
        B, L, J, Lp_next, transpose_out, write_fp32, write_bf16, write_flip)


def _diff(a, b):
    a_empty = a is None or a.numel() == 0
    b_empty = b is None or b.numel() == 0
    if a_empty or b_empty:
        return {"empty": True} if (a_empty and b_empty) else {"empty_mismatch": True}
    d = (a.float() - b.float()).abs()
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "num_diff": int((a != b).sum()), "numel": a.numel()}


def kernel_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    from reuse_core.fused_ln import CudaFusedLN, TorchFusedLN

    ext = load_ext(so_path)
    out = {"has_mamba_post": hasattr(ext, "mamba_post")}
    if not out["has_mamba_post"]:
        return out
    cuda = CudaFusedLN(ext)
    ref = TorchFusedLN()
    mb = _MB(seed=3)
    cases = [
        ("small", 1, 5, 3, 8, 4, True, True, True, True),
        ("small_plain", 1, 5, 3, 8, 0, False, False, True, False),
        ("mid", 2, 70, 5, 128, 8, True, True, True, True),
        ("mid_plain", 2, 70, 5, 128, 0, False, False, True, False),
        ("time", 1, 1501, 481, 1536, 512, True, True, True, True),
        ("freq", 1, 481, 1501, 512, 1536, True, True, True, True),
        ("freq_plain", 1, 481, 1501, 512, 0, False, False, True, False),
    ]
    checks = {}
    for name, B, L, J, Lp, Lp_next, tr, wf, wb, wfl in cases:
        torch.manual_seed(11)
        z_fw = _make_z(B, J, Lp, 100 + L)
        z_bw = _make_z(B, J, Lp, 200 + L)
        residual = torch.randn(B * J, L, 64, device="cuda", dtype=torch.float32)
        args = (z_fw, z_bw, residual, mb, B, L, J, Lp, Lp_next, tr, wf, wb, wfl)
        c = cuda.mamba_post(*args)
        s = stock_post(*args)
        r = ref.mamba_post(*args)
        rec = {}
        for tag, ci, si, ri in zip(("y_fp32", "y_bf16", "y_flip"), c, s, r):
            rec[tag] = {
                "cuda_vs_stock": _diff(ci, si),
                "cuda_vs_ref": _diff(ci, ri),
                "stock_vs_ref": _diff(si, ri),
                "shape": None if ci is None else list(ci.shape),
            }
        checks[name] = rec
        del z_fw, z_bw, residual, c, s, r
        torch.cuda.empty_cache()
    out["checks"] = checks

    # bias rounding probe: does autocast F.linear cast the bias to bf16?
    g = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(4096, 256, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(64, 256, device="cuda", generator=g) * 0.1
    b = torch.randn(64, device="cuda", generator=g) * 0.05
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_auto = F.linear(x, w, b)
    y_bf16b = (x.float() @ w.to(torch.bfloat16).float().t() + b.to(torch.bfloat16).float()).to(torch.bfloat16)
    y_fp32b = (x.float() @ w.to(torch.bfloat16).float().t() + b.float()).to(torch.bfloat16)
    out["bias_probe"] = {
        "auto_vs_bf16bias": _diff(y_auto, y_bf16b),
        "auto_vs_fp32bias": _diff(y_auto, y_fp32b),
    }
    return out


def time_cuda(fn, n: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return round(float(statistics.median(ts)), 3)


def _profile_entries(fn, ac, limit: int = 30):
    with torch.no_grad(), ac():
        fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
    rows = []
    for evt in prof.key_averages():
        us = getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_cuda_time_total", 0.0)
        if us <= 0:
            continue
        rows.append({"name": evt.key[:150], "count": evt.count, "cuda_ms": round(us / 1000.0, 2)})
    rows.sort(key=lambda r: -r["cuda_ms"])
    return rows[:limit]


def ab(wav_raw: bytes, repeats: int = 4, so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    os.environ["REUSE_FUSED_LN_SO"] = so_path
    out: dict = {"so_path": so_path}

    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, SR)
    del fp32
    torch.cuda.empty_cache()

    os.environ["REUSE_MAMBA_POST"] = "0"
    base = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    os.environ["REUSE_MAMBA_POST"] = "1"
    cand = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out["base_flags"] = {"patched_scan": base.patched_scan, "pad_mode": base.pad_mode,
                         "has_mamba_pre": getattr(base.fused_ln, "has_mamba_pre", False),
                         "has_mamba_post": getattr(base.fused_ln, "has_mamba_post", False),
                         "use_mamba_post": getattr(base.fused_ln, "use_mamba_post", None)}
    out["cand_flags"] = {"patched_scan": cand.patched_scan, "pad_mode": cand.pad_mode,
                         "has_mamba_pre": getattr(cand.fused_ln, "has_mamba_pre", False),
                         "has_mamba_post": getattr(cand.fused_ln, "has_mamba_post", False),
                         "use_mamba_post": getattr(cand.fused_ln, "use_mamba_post", None)}

    base(wav, SR)
    cand(wav, SR)
    torch.cuda.synchronize()
    ts = {"base": [], "cand": []}
    ys = {}
    for r in range(repeats):
        order = [("base", base), ("cand", cand)] if r % 2 == 0 else [("cand", cand), ("base", base)]
        for name, enh in order:
            torch.cuda.synchronize()
            t0 = time.time()
            y = enh(wav, SR)
            torch.cuda.synchronize()
            ts[name].append(round(time.time() - t0, 4))
            ys[name] = y
    out["base_s"] = ts["base"]
    out["cand_s"] = ts["cand"]
    out["base_median_s"] = round(statistics.median(ts["base"]), 4)
    out["cand_median_s"] = round(statistics.median(ts["cand"]), 4)
    out["speedup"] = round(statistics.median(ts["base"]) / statistics.median(ts["cand"]), 4)
    out["si_sdr_base_vs_fp32"] = round(bench_kernel.si_sdr(ys["base"], y_fp32), 2)
    out["si_sdr_cand_vs_fp32"] = round(bench_kernel.si_sdr(ys["cand"], y_fp32), 2)
    out["si_sdr_cand_vs_base"] = round(bench_kernel.si_sdr(ys["cand"], ys["base"]), 2)
    out["max_abs_cand_vs_base"] = float(np.abs(ys["cand"] - ys["base"]).max())

    # stage profile of both paths (same container)
    from reuse_core.stft import mag_phase_stft

    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    for name, enh in (("base", base), ("cand", cand)):
        m = enh.model
        with torch.no_grad(), ac():
            x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
            B, C, T, Fq = x.shape
            x = torch.cat([x, torch.zeros(B, C, T, 2, device="cuda", dtype=x.dtype)], dim=-1)
            x = torch.cat([x, torch.zeros(B, C, 2, Fq + 2, device="cuda", dtype=x.dtype)], dim=-2)
            x = x.to(memory_format=torch.channels_last)
            xe = m.dense_encoder(x)
            xb = m._forward_fused(xe, enh.fused_ln)
            out[f"stage_ms_{name}"] = {
                "encoder": time_cuda(lambda: m.dense_encoder(x)),
                "blocks": time_cuda(lambda: m._forward_fused(xe, enh.fused_ln), n=3, warmup=1),
                "decoders": time_cuda(lambda: (m.mask_decoder(xb), m.phase_decoder(xb))),
            }
            out[f"prof_blocks_{name}"] = _profile_entries(lambda: m._forward_fused(xe, enh.fused_ln), ac, limit=30)
    return out


def debug_chain() -> dict:
    """Locate where the stock path diverges from the reference on the small case."""
    from reuse_core.fused_ln import TorchFusedLN

    B, L, J, Lp, Lp_next = 1, 5, 3, 8, 4
    torch.manual_seed(11)
    z_fw = _make_z(B, J, Lp, 105)
    z_bw = _make_z(B, J, Lp, 205)
    residual = torch.randn(B * J, L, 64, device="cuda", dtype=torch.float32)
    mb = _MB(seed=3)
    fw, bw = mb.forward_blocks.out_proj, mb.backward_blocks.out_proj
    D = 64
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fw = F.linear(z_fw.transpose(1, 2), fw.weight, fw.bias)
        out_bw = F.linear(z_bw.transpose(1, 2), bw.weight, bw.bias)
    y_fw = (z_fw.float().transpose(1, 2) @ fw.weight.to(torch.bfloat16).float().t()
            + fw.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    y_bw = (z_bw.float().transpose(1, 2) @ bw.weight.to(torch.bfloat16).float().t()
            + bw.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    res = residual.view(B, J, L, D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fw_s = out_fw[:, :L, :].float() + residual
        bw_s = torch.flip(out_bw[:, :L, :], dims=[1]).float() + residual
        cat_s = torch.cat([fw_s, bw_s], dim=-1).to(torch.bfloat16).reshape(B * J * L, 128)
        out_s = mb.output_proj(cat_s)
    y_fw_r = y_fw.view(B, J, Lp, D)[:, :, :L, :]
    y_bw_r = torch.flip(y_bw.view(B, J, Lp, D)[:, :, :L, :], dims=[2])
    cat_r = torch.cat([y_fw_r.float() + res, y_bw_r.float() + res], dim=-1).to(torch.bfloat16)
    out_r = (cat_r.float() @ mb.output_proj.weight.to(torch.bfloat16).float().t()
             + mb.output_proj.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_r2 = F.linear(cat_r.reshape(B * J * L, 128), mb.output_proj.weight, mb.output_proj.bias)
    return {
        "out_fw": _diff(out_fw, y_fw),
        "out_bw": _diff(out_bw, y_bw),
        "cat": _diff(cat_s, cat_r.reshape(B * J * L, 128)),
        "out": _diff(out_s, out_r.reshape(B * J * L, 64)),
        "out_auto_vs_manual": _diff(out_s, out_r2),
        "out_fw_dtype": str(out_fw.dtype),
        "cat_dtype": str(cat_s.dtype),
    }


def probe_cublas_order() -> dict:
    """Identify cuBLAS bf16 GEMM's K accumulation order vs manual fp32 splits."""
    torch.manual_seed(0)
    M, K, N = 8192, 256, 64
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    W = (torch.randn(N, K, device="cuda") * 0.1).to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = F.linear(A, W.float(), None)
    Af, Wf = A.float(), W.float()
    full = (Af @ Wf.t()).to(torch.bfloat16)
    out = {"full": _diff(y, full)}
    for parts in (2, 4, 8, 16):
        step = K // parts
        acc = torch.zeros(M, N, device="cuda")
        for i in range(parts):
            acc += Af[:, i * step:(i + 1) * step] @ Wf[:, i * step:(i + 1) * step].t()
        out[f"split{parts}"] = _diff(y, acc.to(torch.bfloat16))
    # pairwise tree over 16 chunks of 16
    chunks = [Af[:, i * 16:(i + 1) * 16] @ Wf[:, i * 16:(i + 1) * 16].t() for i in range(16)]
    while len(chunks) > 1:
        chunks = [chunks[i] + chunks[i + 1] for i in range(0, len(chunks), 2)]
    out["tree16"] = _diff(y, chunks[0].to(torch.bfloat16))
    # reversed k
    rev = (Af.flip(1) @ Wf.flip(1).t()).to(torch.bfloat16)
    out["rev"] = _diff(y, rev)
    # fp32 matmul with tf32 off/on
    out["tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    return out


def probe_cublas_layouts() -> dict:
    """Compare cuBLAS bf16 GEMM vs fp32 reference for the real model layouts."""
    torch.manual_seed(0)
    out = {}
    # out_proj: z [B*J, 256, Lp] strided (Lp, B*J*Lp, 1) -> transpose(1,2) [B*J, Lp, 256]
    for (BJ, Lp) in ((481, 1536), (16, 1536), (1501, 512)):
        z = torch.randn(256, BJ, Lp, device="cuda", dtype=torch.bfloat16).permute(1, 0, 2)
        W = (torch.randn(64, 256, device="cuda") * 0.1).to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = F.linear(z.transpose(1, 2), W.float(), None)
        ref = (z.float().transpose(1, 2) @ W.float().t()).to(torch.bfloat16)
        zc = z.transpose(1, 2).contiguous()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yc = F.linear(zc, W.float(), None)
        out[f"outproj_BJ{BJ}_Lp{Lp}"] = {
            "strided_vs_ref": _diff(y, ref),
            "contig_vs_ref": _diff(yc, ref),
            "strided_vs_contig": _diff(y, yc),
        }
        del z, zc, y, ref, yc
        torch.cuda.empty_cache()
    # output_proj: cat [M, 128] contiguous @ W_out^T [128, 64]
    for M in (481 * 1501, 4096, 64):
        cat = torch.randn(M, 128, device="cuda", dtype=torch.bfloat16)
        W = (torch.randn(64, 128, device="cuda") * 0.1).to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = F.linear(cat, W.float(), None)
        ref = (cat.float() @ W.float().t()).to(torch.bfloat16)
        out[f"outproj2_M{M}"] = _diff(y, ref)
        del cat, y, ref
        torch.cuda.empty_cache()
    return out


def debug_chain_big() -> dict:
    """Step-by-step stock vs reference comparison on the real time-mamba shape."""
    B, L, J, Lp, Lp_next = 1, 1501, 481, 1536, 512
    torch.manual_seed(11)
    z_fw = _make_z(B, J, Lp, 100 + L)
    z_bw = _make_z(B, J, Lp, 200 + L)
    residual = torch.randn(B * J, L, 64, device="cuda", dtype=torch.float32)
    mb = _MB(seed=3)
    fw, bw = mb.forward_blocks.out_proj, mb.backward_blocks.out_proj
    D = 64
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fw = F.linear(z_fw.transpose(1, 2), fw.weight, fw.bias)
        out_bw = F.linear(z_bw.transpose(1, 2), bw.weight, bw.bias)
    y_fw = (z_fw.float().transpose(1, 2) @ fw.weight.to(torch.bfloat16).float().t()
            + fw.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    y_bw = (z_bw.float().transpose(1, 2) @ bw.weight.to(torch.bfloat16).float().t()
            + bw.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    res = residual.view(B, J, L, D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fw_s = out_fw[:, :L, :].float() + residual
        bw_s = torch.flip(out_bw[:, :L, :], dims=[1]).float() + residual
        cat_s = torch.cat([fw_s, bw_s], dim=-1).to(torch.bfloat16).reshape(B * J * L, 128)
        out_s = mb.output_proj(cat_s)
    y_fw_r = y_fw.view(B, J, Lp, D)[:, :, :L, :]
    y_bw_r = torch.flip(y_bw.view(B, J, Lp, D)[:, :, :L, :], dims=[2])
    cat_r = torch.cat([y_fw_r.float() + res, y_bw_r.float() + res], dim=-1).to(torch.bfloat16)
    out_r = (cat_r.float() @ mb.output_proj.weight.to(torch.bfloat16).float().t()
             + mb.output_proj.bias.to(torch.bfloat16).float()).to(torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_r2 = F.linear(cat_r.reshape(B * J * L, 128), mb.output_proj.weight, mb.output_proj.bias)
    # also: out_proj with bias vs without
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_fw_nb = F.linear(z_fw.transpose(1, 2), fw.weight, None)
    y_fw_nb = (z_fw.float().transpose(1, 2) @ fw.weight.to(torch.bfloat16).float().t()).to(torch.bfloat16)
    return {
        "out_fw": _diff(out_fw, y_fw),
        "out_fw_nobias": _diff(out_fw_nb, y_fw_nb),
        "out_fw_bias_add": _diff(out_fw, (out_fw_nb.float() + fw.bias.to(torch.bfloat16).float()).to(torch.bfloat16)),
        "cat": _diff(cat_s, cat_r.reshape(B * J * L, 128)),
        "out": _diff(out_s, out_r.reshape(B * J * L, 64)),
        "out_auto_vs_manual": _diff(out_s, out_r2),
        "out_r2_vs_r": _diff(out_r2, out_r.reshape(B * J * L, 64)),
    }


def probe_bias_rounding() -> dict:
    """Single vs double bias rounding for F.linear under autocast, by layout."""
    torch.manual_seed(0)
    out = {}
    def check(name, A, W, b):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = F.linear(A, W, b)
        Af = A.float()
        Wb = W.to(torch.bfloat16).float()
        bb = b.to(torch.bfloat16).float()
        gemm = Af @ Wb.t()
        single = (gemm + bb).to(torch.bfloat16)
        double = (gemm.to(torch.bfloat16).float() + bb).to(torch.bfloat16)
        out[name] = {"single": _diff(y, single), "double": _diff(y, double)}
    M, K, N = 8192, 256, 64
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    W = torch.randn(N, K, device="cuda") * 0.1
    b = torch.randn(N, device="cuda") * 0.05
    check("contig_K256", A, W, b)
    # strided like out_z.transpose(1,2): [BJ, Lp, 256] with strides (Lp, 1, BJ*Lp)
    BJ, Lp = 481, 1536
    z = torch.randn(256, BJ, Lp, device="cuda", dtype=torch.bfloat16).permute(1, 0, 2)
    check("strided_K256", z.transpose(1, 2), W, b)
    # output_proj layout: [M, 128] contiguous
    A2 = torch.randn(8192, 128, device="cuda", dtype=torch.bfloat16)
    W2 = torch.randn(64, 128, device="cuda") * 0.1
    check("contig_K128", A2, W2, b)
    # strided K128
    z2 = torch.randn(128, BJ, Lp, device="cuda", dtype=torch.bfloat16).permute(1, 0, 2)
    check("strided_K128", z2.transpose(1, 2), W2, b)
    return out


def probe_mamba_pre(wav_raw: bytes, so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """Isolate mamba_pre timing in the base vs cand enhancer (same inputs)."""
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    os.environ["REUSE_FUSED_LN_SO"] = so_path
    os.environ["REUSE_MAMBA_POST"] = "0"
    base = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    os.environ["REUSE_MAMBA_POST"] = "1"
    cand = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    base(wav, SR)
    cand(wav, SR)
    torch.cuda.synchronize()
    out = {}
    for name, enh in (("base", base), ("cand", cand)):
        fw = enh.model.TSMamba[0].time_mamba.forward_blocks
        x = torch.randn(481, 1536, 64, device="cuda", dtype=torch.bfloat16)
        in_w, conv_w, conv_b, xp_w = fw.in_proj.weight, fw.conv1d.weight.view(256, 4), fw.conv1d.bias, fw.x_proj.weight
        fn = lambda: enh.fused_ln.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 481, 1536)
        out[f"isolated_{name}"] = time_cuda(fn, n=10, warmup=3)
        # also time the full block loop with events, 3 repeats
        m = enh.model
        from reuse_core.stft import mag_phase_stft
        t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
        mag, pha = mag_phase_stft(t, SR)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xx = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
            B, C, T, Fq = xx.shape
            xx = torch.cat([xx, torch.zeros(B, C, T, 2, device="cuda", dtype=xx.dtype)], dim=-1)
            xx = torch.cat([xx, torch.zeros(B, C, 2, Fq + 2, device="cuda", dtype=xx.dtype)], dim=-2)
            xx = xx.to(memory_format=torch.channels_last)
            xe = m.dense_encoder(xx)
            out[f"blocks_{name}"] = time_cuda(lambda: m._forward_fused(xe, enh.fused_ln), n=3, warmup=1)
    return out


def probe_alloc_sensitivity(wav_raw: bytes, so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """Does mamba_pre timing depend on allocator addresses / dummy allocations?"""
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    os.environ["REUSE_FUSED_LN_SO"] = so_path
    os.environ["REUSE_MAMBA_POST"] = "1"
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    enh(wav, SR)
    torch.cuda.synchronize()
    fw = enh.model.TSMamba[0].time_mamba.forward_blocks
    x = torch.randn(481, 1536, 64, device="cuda", dtype=torch.bfloat16)
    in_w, conv_w, conv_b, xp_w = fw.in_proj.weight, fw.conv1d.weight.view(256, 4), fw.conv1d.bias, fw.x_proj.weight
    fn = lambda: enh.fused_ln.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 481, 1536)
    out = {"clean": time_cuda(fn, n=8, warmup=2)}
    dummies = []
    for mb in (2, 16, 64, 128, 256, 512):
        dummies.append(torch.empty(mb * 1024 * 1024 // 4, device="cuda", dtype=torch.float32))
        out[f"dummy_{mb}MB"] = time_cuda(fn, n=8, warmup=2)
    del dummies
    torch.cuda.empty_cache()
    out["after_free"] = time_cuda(fn, n=8, warmup=2)
    # repeat clean to check drift
    out["clean2"] = time_cuda(fn, n=8, warmup=2)
    return out


_SUBPROC = r'''
import json, os, sys, time
sys.path.insert(0, "/root")
import numpy as np, torch
from server_cuda import CudaEnhancer
from reuse_core.stft import mag_phase_stft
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
        prof[evt.key[:80]] = [evt.count, round(us / 1000.0, 2)]
print(json.dumps({"tag": os.environ["AB_TAG"], "ts": ts, "median": sorted(ts)[1], "prof": prof}))
'''


def ab_fresh(wav_raw: bytes, runs: int = 2, so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """Fresh-process A/B (each subprocess has its own allocator state)."""
    import subprocess
    import sys

    wav = bench_kernel.decode_wav(wav_raw)
    np.save("/tmp/ab_wav.npy", wav)
    script = "/tmp/ab_sub.py"
    with open(script, "w") as f:
        f.write(_SUBPROC)
    env0 = dict(os.environ)
    env0["REUSE_FUSED_LN_SO"] = so_path
    res = {"base": [], "cand": []}
    for r in range(runs):
        order = [("base", "0"), ("cand", "1")] if r % 2 == 0 else [("cand", "1"), ("base", "0")]
        for name, flag in order:
            env = dict(env0)
            env["REUSE_MAMBA_POST"] = flag
            env["AB_TAG"] = f"{name}_{r}"
            p = subprocess.run([sys.executable, script], capture_output=True, text=True, env=env, timeout=600)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
            if not line:
                res[name].append({"error": (p.stderr or p.stdout)[-600:]})
                continue
            rec = json.loads(line[-1])
            res[name].append(rec)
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
        out["si_sdr_cand_vs_base"] = round(bench_kernel.si_sdr(yc, yb), 2)
        out["max_abs_cand_vs_base"] = float(np.abs(yc - yb).max())
    return out


def probe_big_dummies(wav_raw: bytes, so_path: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """Reproduce the cand-path mamba_pre slowdown with extra 378 MB live buffers."""
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    os.environ["REUSE_FUSED_LN_SO"] = so_path
    os.environ["REUSE_MAMBA_POST"] = "1"
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    enh(wav, SR)
    torch.cuda.synchronize()
    fw = enh.model.TSMamba[0].time_mamba.forward_blocks
    x = torch.randn(481, 1536, 64, device="cuda", dtype=torch.bfloat16)
    in_w, conv_w, conv_b, xp_w = fw.in_proj.weight, fw.conv1d.weight.view(256, 4), fw.conv1d.bias, fw.x_proj.weight
    fn = lambda: enh.fused_ln.mamba_pre(x, in_w, conv_w, conv_b, xp_w, 481, 1536)
    out = {"base": time_cuda(fn, n=8, warmup=2)}
    dummies = []
    for i in range(4):
        dummies.append(torch.empty(256 * 481 * 1536, device="cuda", dtype=torch.bfloat16))
        out[f"dummy378_{i+1}"] = time_cuda(fn, n=8, warmup=2)
        out[f"ptrs_{i+1}"] = [hex(t.data_ptr()) for t in dummies]
    return out


def so_compat(wav_raw: bytes, old_so: str = "/kernel/ship/reuse_fused_ln.so",
              new_so: str = "/kernel/test/reuse_fused_ln.so") -> dict:
    """Old vs new extension with the old path (REUSE_MAMBA_POST=0): bit-identical?"""
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    os.environ["REUSE_MAMBA_POST"] = "0"
    ys = {}
    for name, path in (("old", old_so), ("new", new_so)):
        os.environ["REUSE_FUSED_LN_SO"] = path
        enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        ys[name] = enh(wav, SR)
        del enh
        torch.cuda.empty_cache()
    return {
        "si_sdr_new_vs_old": round(bench_kernel.si_sdr(ys["new"], ys["old"]), 2),
        "max_abs_new_vs_old": float(np.abs(ys["new"] - ys["old"]).max()),
    }
