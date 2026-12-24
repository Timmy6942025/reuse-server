"""Fused LayerNorm + residual path for the bf16 CUDA Mamba blocks.

The stock bf16 path keeps the inter-block residual stream in fp32 because
``nn.LayerNorm`` under autocast returns fp32; every MambaBlock then pays fp32
elementwise passes for the branch residual adds, flips, concat, autocast casts
and the two layout transposes. The fused path keeps the same fp32 math (fp32
LayerNorm from the bf16 projection output, fp32 residual adds, bf16 rounding
only where the next matmul would cast anyway) while fusing those passes into
three CUDA kernels (``experiments/kernel_speedup/fused_ln.cu``):

  prep_input      block-0 input: transpose TF -> FT, flip, cast to fp32, pad
  branch_add_cat  out_fw + x and flip(out_bw + flip(x)) -> bf16 concat
  norm_residual   LayerNorm(out) + residual -> fp32 stream + padded bf16 copies

``TorchFusedLN`` is a pure-torch reference with the same interface (used by the
CPU tests and to check the layout math); ``CudaFusedLN`` wraps the compiled
extension.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class TorchFusedLN:
    """Pure-torch reference for the fused kernels (same math, no fusion)."""

    def prep_input(self, x: torch.Tensor, t: int, f: int, pad_t: int):
        # x: [b, c, t, f] channels_last bf16
        b, c = x.shape[0], x.shape[1]
        xt = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        s_fp32 = xt.float()
        if pad_t > t:
            s_bf16 = F.pad(xt, (0, 0, 0, pad_t - t))
            s_flip = F.pad(torch.flip(xt, dims=[1]), (0, 0, 0, pad_t - t))
        else:
            s_bf16 = xt
            s_flip = torch.flip(xt, dims=[1])
        return s_fp32, s_bf16, s_flip

    def branch_add_cat(self, out_fw: torch.Tensor, out_bw: torch.Tensor,
                       residual: torch.Tensor, B: int, L: int, Lp: int) -> torch.Tensor:
        # out_fw/out_bw: [B*J, Lp, D] bf16; residual: [B*J, L, D] fp32
        J = out_fw.shape[0] // B
        D = out_fw.shape[2]
        fw = out_fw[:, :L, :].float() + residual
        bw = torch.flip(out_bw[:, :L, :], dims=[1]).float() + residual
        cat = torch.cat([fw, bw], dim=-1).to(torch.bfloat16)
        return cat.reshape(B * J * L, 2 * D)

    def norm_residual(self, out: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, bias: torch.Tensor, eps: float,
                      B: int, L: int, J: int, Lp_next: int,
                      transpose_out: bool, write_fp32: bool, write_bf16: bool,
                      write_flip: bool):
        D = out.shape[2]
        y = F.layer_norm(out.float(), (D,), weight, bias, eps) + residual  # [B*J, L, D] fp32
        empty_f = torch.empty(0, device=out.device, dtype=torch.float32)
        empty_b = torch.empty(0, device=out.device, dtype=torch.bfloat16)
        if not transpose_out:
            y_bf16 = y.to(torch.bfloat16).reshape(B * J * L, D)
            return empty_f, y_bf16, empty_b
        # [B, J, L, D] -> [B, L, J, D]
        yt = y.view(B, J, L, D).transpose(1, 2).contiguous()
        y_fp32 = yt.reshape(B * L * J, D) if write_fp32 else empty_f
        y_bf16 = empty_b
        y_flip = empty_b
        if write_bf16:
            yb = yt.to(torch.bfloat16)
            if Lp_next > J:
                yb = F.pad(yb, (0, 0, 0, Lp_next - J))
            y_bf16 = yb.reshape(B * L, Lp_next, D)
        if write_flip:
            yf = torch.flip(yt, dims=[2]).to(torch.bfloat16)
            if Lp_next > J:
                yf = F.pad(yf, (0, 0, 0, Lp_next - J))
            y_flip = yf.reshape(B * L, Lp_next, D)
        return y_fp32, y_bf16, y_flip


class CudaFusedLN:
    """Wraps the compiled ``reuse_fused_ln`` extension with the same interface."""

    def __init__(self, mod):
        self.mod = mod

    def prep_input(self, x: torch.Tensor, t: int, f: int, pad_t: int):
        return tuple(self.mod.prep_input(x, t, f, pad_t))

    def branch_add_cat(self, out_fw: torch.Tensor, out_bw: torch.Tensor,
                       residual: torch.Tensor, B: int, L: int, Lp: int) -> torch.Tensor:
        return self.mod.branch_add_cat(out_fw, out_bw, residual, B, L, Lp)

    def norm_residual(self, out: torch.Tensor, residual: torch.Tensor,
                      weight: torch.Tensor, bias: torch.Tensor, eps: float,
                      B: int, L: int, J: int, Lp_next: int,
                      transpose_out: bool, write_fp32: bool, write_bf16: bool,
                      write_flip: bool):
        y_fp32, y_bf16, y_flip = self.mod.norm_residual(
            out, residual, weight, bias, float(eps), B, L, J, Lp_next,
            transpose_out, write_fp32, write_bf16, write_flip)
        return (y_fp32 if y_fp32.numel() else None,
                y_bf16 if y_bf16.numel() else None,
                y_flip if y_flip.numel() else None)
