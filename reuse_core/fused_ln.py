"""Fused CUDA kernels for the bf16 CUDA Mamba blocks.

The stock bf16 path keeps the inter-block residual stream in fp32 because
``nn.LayerNorm`` under autocast returns fp32; every MambaBlock then pays fp32
elementwise passes for the branch residual adds, flips, concat, autocast casts
and the two layout transposes. The fused path keeps the same fp32 math (fp32
LayerNorm from the bf16 projection output, fp32 residual adds, bf16 rounding
only where the next matmul would cast anyway) while fusing those passes into
CUDA kernels (``experiments/kernel_speedup/fused_ln.cu``):

  prep_input      block-0 input: transpose TF -> FT, flip, cast to fp32, pad
  branch_add_cat  out_fw + x and flip(out_bw + flip(x)) -> bf16 concat
  norm_residual   LayerNorm(out) + residual -> fp32 stream + padded bf16 copies
  mamba_pre       one mamba_ssm.Mamba branch up to the scan: in_proj GEMM
                  (WMMA bf16, fp32 accumulate), causal_conv1d + silu, z copy
                  and x_proj in one kernel, emitting the compact x_dbl
                  [B, 36, L] that the patched scan's fwd_dt entry consumes
                  (delta = x_dbl[:, :4] @ dt_proj_w^T and B/C are read inside
                  the scan kernel, so delta and B/C copies are not materialized).
                  The conv weights/bias are fp32 and the conv + silu accumulate
                  in fp32 with one bf16 rounding, matching stock causal_conv1d

``TorchFusedLN`` is a pure-torch reference with the same interface (used by the
CPU tests and to check the layout math); ``CudaFusedLN`` wraps the compiled
extension.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


class TorchFusedLN:
    """Pure-torch reference for the fused kernels (same math, no fusion)."""

    has_mamba_pre = False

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

    def mamba_pre(self, x: torch.Tensor, in_w: torch.Tensor, conv_w: torch.Tensor,
                  conv_b: torch.Tensor, xp_w: torch.Tensor, B: int, L: int):
        """Reference for the fused pre-scan kernel (in_proj + conv + x_proj).

        x: [B, L, 64] bf16; in_w: [512, 64] (cast to bf16 like autocast);
        conv_w: [256, 4] fp32; conv_b: [256] fp32; xp_w: [36, 256] (cast to
        bf16 like autocast). Returns (conv_out [B, 256, L], z [B, 256, L],
        x_dbl [B, 36, L] contiguous = dt_rank 4 + B 16 + C 16).
        """
        dt = x.dtype
        in_w = in_w.to(dt)
        xp_w = xp_w.to(dt)
        xz = (x.float() @ in_w.float().t()).to(dt)                 # [B, L, 512]
        x_part = xz[..., :256].transpose(1, 2).contiguous()        # [B, 256, L]
        z_part = xz[..., 256:].transpose(1, 2).contiguous()
        xp = F.pad(x_part.float(), (3, 0))
        conv_out = F.silu(F.conv1d(xp, conv_w.float()[:, None, :], conv_b.float(), groups=256)).to(dt)
        x_dbl = (conv_out.transpose(1, 2).float() @ xp_w.float().t()).to(dt).transpose(1, 2).contiguous()
        return conv_out, z_part, x_dbl

    def scan_params(self, fw):
        return (-torch.exp(fw.A_log.float()), fw.D.float(), fw.dt_proj.bias.float(),
                fw.dt_proj.weight.to(torch.bfloat16).contiguous())


class CudaFusedLN:
    """Wraps the compiled ``reuse_fused_ln`` extension with the same interface."""

    def __init__(self, mod):
        self.mod = mod
        self.has_mamba_pre = hasattr(mod, "mamba_pre")
        self.use_mamba_pre = os.environ.get("REUSE_MAMBA_PRE", "1") != "0"
        self._cache: dict = {}

    def _bf16(self, t: torch.Tensor) -> torch.Tensor:
        # The cache entry keeps a reference to the source tensor so its
        # storage cannot be freed and its address reused by a different
        # tensor while the key (data_ptr, _version) is live.
        key = ("w", t.data_ptr(), t._version, tuple(t.shape))
        v = self._cache.get(key)
        if v is None:
            v = (t, t.detach().to(torch.bfloat16).contiguous())
            self._cache[key] = v
        return v[1]

    def scan_params(self, fw):
        key = ("p", fw.A_log.data_ptr(), fw.A_log._version,
               fw.D.data_ptr(), fw.D._version,
               fw.dt_proj.bias.data_ptr(), fw.dt_proj.bias._version,
               fw.dt_proj.weight.data_ptr(), fw.dt_proj.weight._version)
        v = self._cache.get(key)
        if v is None:
            v = ((fw.A_log, fw.D, fw.dt_proj.bias, fw.dt_proj.weight),
                 (-torch.exp(fw.A_log.float()), fw.D.float(), fw.dt_proj.bias.float(),
                  self._bf16(fw.dt_proj.weight)))
            self._cache[key] = v
        return v[1]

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

    def mamba_pre(self, x: torch.Tensor, in_w: torch.Tensor, conv_w: torch.Tensor,
                  conv_b: torch.Tensor, xp_w: torch.Tensor, B: int, L: int):
        return tuple(self.mod.mamba_pre(
            x, self._bf16(in_w), conv_w.float().contiguous(), conv_b.float().contiguous(),
            self._bf16(xp_w), B, L))
