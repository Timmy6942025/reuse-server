#!/usr/bin/env python3
"""CPU check of the folded output-projection algebra (real checkpoint weights).

Runs with any torch (CPU is enough):
    ~/.capy/work/reus-61/torch-venv/bin/python experiments/ssm_alt/fold_math_check.py

Compares the production block output (out_proj per branch -> residual add +
flip + concat -> output_proj) against the folded form (composed weights on the
raw scan outputs + residual) in fp32 and bf16, using TSMamba.0.time_mamba's
real weights from the cached checkpoint.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reuse_core.pytorch_model import MambaBlock  # noqa: E402
from experiments.ssm_alt.prototype import fold_weights  # noqa: E402

WEIGHTS = Path.home() / ".cache" / "reuse" / "weights"


def _load_block(prefix: str = "TSMamba.0.time_mamba") -> tuple[MambaBlock, dict]:
    cfg = json.loads((WEIGHTS / "config.json").read_text())
    block = MambaBlock(cfg["model_cfg"]["hid_feature"], cfg, scan_mode="loop")
    with open(WEIGHTS / "model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data_start = 8 + n
        sd = {}
        for k, meta in hdr.items():
            if k.startswith(prefix + "."):
                f.seek(data_start + meta["data_offsets"][0])
                raw = f.read(meta["data_offsets"][1] - meta["data_offsets"][0])
                t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(meta["shape"])
                sd[k[len(prefix) + 1:]] = t.clone()
    missing, unexpected = block.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return block, cfg


def _out_z(pm, u: torch.Tensor) -> torch.Tensor:
    """Raw scan output before out_proj: [B, L, D_inner]."""
    p = pm.prep(u)
    h = pm.scan(p)
    y = torch.einsum("bldn,bln->bld", h, p["C"]) + pm.D.float() * p["x_t"]
    return y * F.silu(p["z"])


def _production(block, x, res, dtype):
    w_fw = block.forward_blocks.out_proj.weight.to(dtype)
    w_bw = block.backward_blocks.out_proj.weight.to(dtype)
    w_out = block.output_proj.weight.to(dtype)
    b_out = block.output_proj.bias.to(dtype)
    xd = x.to(dtype)
    out_z_fw = _out_z(block.forward_blocks, xd).to(dtype)
    out_z_bw = _out_z(block.backward_blocks, torch.flip(xd, dims=[1])).to(dtype)
    out_fw = out_z_fw @ w_fw.t()
    out_bw = torch.flip(out_z_bw @ w_bw.t(), dims=[1])
    cat = torch.cat([out_fw + res.to(dtype), out_bw + res.to(dtype)], dim=-1)
    return cat @ w_out.t() + b_out


def _folded(block, x, res, dtype):
    fw = fold_weights(block, dtype=dtype)
    xd = x.to(dtype)
    out_z_fw = _out_z(block.forward_blocks, xd).to(dtype)
    out_z_bw = _out_z(block.backward_blocks, torch.flip(xd, dims=[1])).to(dtype)
    y = out_z_fw @ fw["w_fw"].t() + torch.flip(out_z_bw, dims=[1]) @ fw["w_bw"].t()
    y = y + res.to(dtype) @ fw["w_res"].t() + fw["bias"]
    return y


def check(dtype, tol):
    block, _ = _load_block()
    torch.manual_seed(0)
    B, L, D = 2, 24, 64
    x = torch.randn(B, L, D) * 0.5
    res = torch.randn(B, L, D) * 0.5
    with torch.inference_mode():
        y_ref = _production(block, x, res, torch.float32)
        blk = block.to(dtype)
        y_prod = _production(blk, x, res, dtype)
        y_fold = _folded(blk, x, res, dtype)
    diff = (y_prod.float() - y_fold.float()).abs()
    rel = diff.max() / y_prod.float().abs().max().clamp_min(1e-9)
    e_prod = (y_prod.float() - y_ref).abs().max()
    e_fold = (y_fold.float() - y_ref).abs().max()
    print(f"{dtype}: prod-vs-fold max_abs {diff.max():.3e} mean {diff.mean():.3e} rel {rel:.3e} | "
          f"vs fp32 ref: prod {e_prod:.3e} fold {e_fold:.3e}")
    assert diff.max() < tol, (dtype, diff.max(), tol)


def test_fold_math_fp32():
    check(torch.float32, 1e-4)


def test_fold_math_bf16():
    check(torch.bfloat16, 1e-1)


if __name__ == "__main__":
    check(torch.float32, 1e-4)
    check(torch.bfloat16, 1e-1)
    print("fold math ok")
