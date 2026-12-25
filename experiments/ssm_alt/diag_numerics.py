#!/usr/bin/env python3
"""Numerics diagnostics for the channel-last loop scan (`cl`) candidate.

Answers three questions on real clips (in-container, L40S):
  1. Is the candidate-vs-production difference run-to-run noise? (repeated
     runs of production and cl in one process, plus the CLI cross-process
     runs done separately)
  2. Where does the difference come from? Variants isolate padding/shape
     (production with pad_mode=0, ship kernels) from the scan kernel
     (cl with pad_mode=3, padded shapes), and per-kernel / per-block diffs
     show how a 1-ulp kernel difference grows through the 30 blocks.
  3. How localized is the worst-case difference (clipped30)?
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/root")
from prototype import patch_model, unpatch_model  # noqa: E402

from bench_ssm_alt import _run_enh, decode_wav, lsd, si_sdr  # noqa: E402


def _set_variant(enh, v: str):
    unpatch_model(enh.model)
    pad = 3 if v in ("production", "cl_pad3") else 0
    for blk in enh.model.TSMamba:
        blk.pad_mode = pad
    if v in ("cl", "cl_pad3"):
        patch_model(enh.model, "cl")


def _stats(y: np.ndarray, ref: np.ndarray) -> dict:
    d = np.abs(y - ref)
    return {
        "si_sdr": round(si_sdr(y, ref), 2),
        "lsd": round(lsd(y, ref), 3),
        "max_abs": float(d.max()),
        "rms": float(np.sqrt(np.mean((y - ref) ** 2))),
        "n_gt_0.01": int((d > 0.01).sum()),
        "n_gt_0.001": int((d > 0.001).sum()),
        "p99": float(np.percentile(d, 99)),
        "p99.9": float(np.percentile(d, 99.9)),
        "p99.99": float(np.percentile(d, 99.99)),
    }


def _capture_blocks(enh, wav, sr):
    """Run one forward pass capturing each TSMamba block's fp32 stream."""
    store: dict[int, np.ndarray] = {}
    origs = []
    for i, blk in enumerate(enh.model.TSMamba):
        orig = blk.forward_fused
        origs.append((blk, orig))

        def make(idx, fn):
            def wrapped(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=False):
                out = fn(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=is_last)
                if is_last:
                    store[idx] = out.detach().float().cpu().numpy()
                else:
                    store[idx] = out[0].detach().float().cpu().numpy()
                return out
            return wrapped

        blk.forward_fused = make(i, orig)
    try:
        y = _run_enh(enh, wav, sr)
    finally:
        for blk, orig in origs:
            blk.forward_fused = orig
    return y, store


def _per_kernel(enh, wav, sr, alt):
    """Capture block-0 time-branch inputs and compare kernels on real data."""
    from mamba_ssm.ops import selective_scan_interface as ssi
    import torch.nn.functional as F
    from einops import rearrange

    captured = {}
    mb = enh.model.TSMamba[0].time_mamba
    orig = mb.forward_fused

    def wrapped(x_bf16, xb_bf16, x_fp32, fused):
        if "x" not in captured:
            captured["x"] = x_bf16.detach().clone()
            captured["L"] = int(x_fp32.shape[1])
            captured["fused"] = fused
            captured["fw"] = mb.forward_blocks
        return orig(x_bf16, xb_bf16, x_fp32, fused)

    mb.forward_fused = wrapped
    try:
        _run_enh(enh, wav, sr)
    finally:
        mb.forward_fused = orig
    x = captured["x"]
    L = captured["L"]
    fused = captured["fused"]
    fw = captured["fw"]
    scan = ssi.selective_scan_cuda
    xr = x[:, :L].contiguous()  # real (unpadded) region
    B = xr.shape[0]
    bf16 = getattr(fused, "_bf16", None)
    in_w = bf16(fw.in_proj.weight) if bf16 is not None else fw.in_proj.weight.to(torch.bfloat16).contiguous()
    xp_w = bf16(fw.x_proj.weight) if bf16 is not None else fw.x_proj.weight.to(torch.bfloat16).contiguous()
    conv_w = fw.conv1d.weight.view(fw.d_inner, fw.d_conv)
    conv_b = fw.conv1d.bias
    A, Dv, dt_bias, dt_w = fused.scan_params(fw)

    def prod_path(xin):
        c, z, xd = fused.mamba_pre(xin, fw.in_proj.weight, conv_w, conv_b,
                                   fw.x_proj.weight, B, xin.shape[1])
        oz = scan.fwd_dt(c, xd[:, :4], dt_w, A, xd[:, 4:20].unsqueeze(1),
                         xd[:, 20:36].unsqueeze(1), Dv, z, dt_bias, True)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            of = F.linear(rearrange(oz, "b d l -> b l d"), fw.out_proj.weight, fw.out_proj.bias)
        return c, z, xd, oz, of

    def cl_path(xin):
        c, z, xd = alt.mamba_pre_cl(xin, in_w, conv_w, conv_b, xp_w, B, xin.shape[1])
        oz = alt.fwd_dt_cl(c, xd, dt_w, A, Dv, z, dt_bias, True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            of = F.linear(oz, fw.out_proj.weight, fw.out_proj.bias)
        return c, z, xd, oz, of

    def diff(a, b):
        d = (a.float() - b.float()).abs()
        return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                "rms": float(torch.sqrt((d ** 2).mean()))}

    out = {}
    with torch.no_grad():
        c_p, z_p, xd_p, oz_p, of_p = prod_path(xr)
        c_c, z_c, xd_c, oz_c, of_c = cl_path(xr)
        out["prod_unpadded_vs_cl"] = {
            "conv_out": diff(c_p.transpose(1, 2), c_c),
            "z": diff(z_p.transpose(1, 2), z_c),
            "x_dbl": diff(xd_p.transpose(1, 2), xd_c),
            "scan_out": diff(oz_p.transpose(1, 2), oz_c),
            "out_proj": diff(of_p, of_c),
        }
        # padding/shape effect: production kernels on padded vs unpadded input
        if x.shape[1] != L:
            c_pad, z_pad, xd_pad, oz_pad, of_pad = prod_path(x)
            out["prod_padded_vs_unpadded"] = {
                "conv_out": diff(c_pad[:, :, :L], c_p),
                "z": diff(z_pad[:, :, :L], z_p),
                "x_dbl": diff(xd_pad[:, :, :L], xd_p),
                "scan_out": diff(oz_pad[:, :, :L], oz_p),
                "out_proj": diff(of_pad[:, :L], of_p),
            }
        # scan kernel only: same mamba_pre_cl outputs fed to ship vs cl scan
        oz_ship = scan.fwd_dt(c_c.transpose(1, 2).contiguous(), xd_c[:, :, :4].transpose(1, 2).contiguous(),
                              dt_w, A, xd_c[:, :, 4:20].transpose(1, 2).contiguous().unsqueeze(1),
                              xd_c[:, :, 20:36].transpose(1, 2).contiguous().unsqueeze(1),
                              Dv, z_c.transpose(1, 2).contiguous(), dt_bias, True)[0]
        out["scan_ship_vs_cl_same_inputs"] = diff(oz_ship.transpose(1, 2), oz_c)
        out["shape"] = {"B": int(B), "L": int(L), "Lp": int(x.shape[1])}
    return out


def _cudnn_test(prod, ref, wav, sr) -> dict:
    """Does cuDNN benchmark autotune change the output across algorithm picks?"""
    torch.backends.cudnn.benchmark = True
    y_bench = _run_enh(prod, wav, sr)
    torch.backends.cudnn.benchmark = False
    y_nobench = _run_enh(prod, wav, sr)
    r_bench = _run_enh(ref, wav, sr)
    torch.backends.cudnn.benchmark = True
    r_nobench = _run_enh(ref, wav, sr)
    return {
        "prod_bench_vs_nobench": _stats(y_bench, y_nobench),
        "fp32_bench_vs_nobench": _stats(r_bench, r_nobench),
        "prod_bench_vs_fp32_bench": round(si_sdr(y_bench, r_bench), 2),
        "prod_nobench_vs_fp32_nobench": round(si_sdr(y_nobench, r_nobench), 2),
        "prod_bench_vs_fp32_nobench": round(si_sdr(y_bench, r_nobench), 2),
    }


def diag(clips: dict[str, bytes], block_clip: str = "clipped30.wav") -> dict:
    from server_cuda import CudaEnhancer

    prod = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    decoded = {name: decode_wav(raw) for name, raw in clips.items()}
    fp32 = {name: _run_enh(ref, wav, sr) for name, (wav, sr) in decoded.items()}

    res: dict = {"clips": {}, "variants": ["production", "prod_pad0", "cl", "cl_pad3"]}
    for name, (wav, sr) in decoded.items():
        entry: dict = {"seconds": round(len(wav) / sr, 2)}
        # 1. repeated runs in one process (determinism / spread)
        for v in ("production", "cl"):
            _set_variant(prod, v)
            runs = []
            ys = []
            for _ in range(3):
                y = _run_enh(prod, wav, sr)
                ys.append(y)
                runs.append(round(si_sdr(y, fp32[name]), 2))
            entry[f"{v}_runs_vs_fp32"] = runs
            entry[f"{v}_run_spread_db"] = round(max(runs) - min(runs), 2)
            entry[f"{v}_run_max_abs"] = float(max(np.max(np.abs(ys[0] - y)) for y in ys[1:]))
        # 2. variant matrix
        outs = {}
        for v in res["variants"]:
            _set_variant(prod, v)
            outs[v] = _run_enh(prod, wav, sr)
        entry["variants"] = {}
        for v in res["variants"]:
            y = outs[v]
            entry["variants"][v] = {
                "vs_fp32": {"si_sdr": round(si_sdr(y, fp32[name]), 2),
                            "lsd": round(lsd(y, fp32[name]), 3)},
                "vs_prod": _stats(y, outs["production"]),
            }
        # 3. localization of the cl-vs-production difference
        d = np.abs(outs["cl"] - outs["production"]).ravel()
        idx = int(np.argmax(d))
        entry["cl_vs_prod_localization"] = {
            "max_abs": float(d[idx]),
            "max_idx": idx,
            "max_time_s": round(idx / sr, 3),
            "signal_at_max": float(outs["production"].ravel()[idx]),
            "cl_at_max": float(outs["cl"].ravel()[idx]),
            "rms_err_vs_fp32_prod": float(np.sqrt(np.mean((outs["production"] - fp32[name]) ** 2))),
            "rms_err_vs_fp32_cl": float(np.sqrt(np.mean((outs["cl"] - fp32[name]) ** 2))),
        }
        if name in ("clipped30.wav", "reverb30.wav"):
            _set_variant(prod, "production")
            entry["cudnn_test"] = _cudnn_test(prod, ref, wav, sr)
        res["clips"][name] = entry
        print(f"[diag] {name}: prod runs {entry['production_runs_vs_fp32']} "
              f"cl runs {entry['cl_runs_vs_fp32']} "
              f"prod_pad0 vs_fp32 {entry['variants']['prod_pad0']['vs_fp32']['si_sdr']} "
              f"cl_pad3 vs_fp32 {entry['variants']['cl_pad3']['vs_fp32']['si_sdr']}", flush=True)

    # 4. per-block error growth on the worst clip
    if block_clip in decoded:
        wav, sr = decoded[block_clip]
        _set_variant(prod, "production")
        y_p, blocks_p = _capture_blocks(prod, wav, sr)
        _set_variant(prod, "cl")
        y_c, blocks_c = _capture_blocks(prod, wav, sr)
        growth = []
        for i in sorted(set(blocks_p) & set(blocks_c)):
            a = blocks_p[i].ravel()
            b = blocks_c[i].ravel()
            d = np.abs(a - b)
            growth.append({
                "block": i,
                "shape": list(blocks_p[i].shape),
                "max_abs": float(d.max()),
                "rms": float(np.sqrt(np.mean((a - b) ** 2))),
                "signal_rms": float(np.sqrt(np.mean(a ** 2))),
                "si_sdr": round(si_sdr(b, a), 2),
            })
        res["block_growth"] = {"clip": block_clip, "blocks": growth}
        print(f"[diag] block growth: block0 max_abs {growth[0]['max_abs']:.3e} -> "
              f"block{len(growth) - 1} max_abs {growth[-1]['max_abs']:.3e}", flush=True)

        # 5. per-kernel diff at block 0 on real activations
        alt = __import__("prototype")._load_alt_ext()
        _set_variant(prod, "production")
        res["per_kernel"] = {"clip": block_clip, "prod": _per_kernel(prod, wav, sr, alt)}
        _set_variant(prod, "cl")
        res["per_kernel"]["cl"] = _per_kernel(prod, wav, sr, alt)
        print(f"[diag] per-kernel: {json.dumps(res['per_kernel']['prod'])}", flush=True)
    _set_variant(prod, "production")
    return res
