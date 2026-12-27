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
  mamba_post      post-scan block: out_proj of both branches (WMMA bf16, fp32
                  accumulate) + branch residual adds + concat + output_proj +
                  LayerNorm + residual + layout transpose/pad/flip in one
                  kernel, replacing the out_fw/out_bw/cat/out round-trips.
                  The GEMM biases reproduce stock autocast F.linear's
                  rounding per layout: double rounding for out_proj (strided
                  transposed input: bf16 GEMM result rounded to bf16, then the
                  bf16 bias added in fp32 opmath and rounded again) and single
                  epilogue rounding for output_proj (contiguous input)
  scan_proj       selective scan + out_proj of one branch in one kernel: the
                  patched scan's fwd_dt epilogue followed by the 256 -> 64
                  out_proj WMMA, so the [B, 256, L] scan output is never
                  materialized (the compact [B, 64, L] output is 4x smaller)
  mamba_post_proj mamba_post from those compact scan+out_proj outputs:
                  branch residual adds + output_proj + LayerNorm + exports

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

    def scan_proj(self, u: torch.Tensor, z: torch.Tensor, x_dbl: torch.Tensor,
                  dt_w: torch.Tensor, A: torch.Tensor, D, delta_bias: torch.Tensor,
                  w_proj: torch.Tensor, b_proj, B: int, L: int):
        """Reference for the fused selective scan + out_proj kernel.

        u/z: [B, 256, L] bf16 scan input / gate; x_dbl: [B, 36, L] bf16
        (dt_rank 4 + B 16 + C 16, from mamba_pre); dt_w: [256, 4] bf16;
        A: [256, 16] fp32 (-exp(A_log)); D: [256] fp32 or None; delta_bias:
        [256] fp32; w_proj: [64, 256] (cast to bf16); b_proj: [64] or None.
        Returns the compact out_proj output [B, 64, L] bf16: the scan's
        z-gated output rounded to bf16, then the same double-rounded linear
        as mamba_post's out_proj (GEMM rounded to bf16, then the bf16 bias
        added and rounded again).
        """
        dt = u.dtype
        if u.shape[-1] == 256 and u.shape[1] != 256:
            u = u.transpose(1, 2)  # pos-major [B, L, 256]
            z = z.transpose(1, 2)
        dv = delta_bias.float()[None, :, None] + torch.einsum(
            "dr,brl->bdl", dt_w.to(dt).float(), x_dbl[:, :4].float())
        dv = torch.where(dv <= 20.0, torch.log1p(torch.exp(dv)), dv)
        uf = u.float()
        out = (D.float()[None, :, None] * uf) if D is not None else torch.zeros_like(uf)
        A_val = A.float() * 1.4426950408889634
        Bv = x_dbl[:, 4:20].float()
        Cv = x_dbl[:, 20:36].float()
        decay = torch.exp2(dv[:, :, None, :] * A_val[None, :, :, None])  # [B, 256, 16, L]
        du = dv * uf
        h = torch.zeros(B, 256, 16, dtype=torch.float32, device=u.device)
        for t in range(L):
            h = decay[:, :, :, t] * h + Bv[:, :, t][:, None, :] * du[:, :, t][:, :, None]
            out[:, :, t] += (h * Cv[:, :, t][:, None, :]).sum(-1)
        zf = z.float()
        out = out * (zf / (1.0 + torch.exp(-zf)))
        zo = out.to(dt).transpose(1, 2)  # [B, L, 256] strided view like stock
        y = (zo.float() @ w_proj.to(dt).float().t()).to(dt)
        if b_proj is not None:
            y = (y.float() + b_proj.to(dt).float()).to(dt)
        return y.transpose(1, 2).contiguous()

    def mamba_post_proj(self, y_fw: torch.Tensor, y_bw: torch.Tensor, residual: torch.Tensor,
                        mb, B: int, L: int, J: int, Lp: int, Lp_next: int,
                        transpose_out: bool, write_fp32: bool, write_bf16: bool,
                        write_flip: bool):
        """Reference for the compact post-scan kernel.

        y_fw/y_bw: [B*J, 64, Lp] bf16 scan_proj outputs (out_proj bias already
        applied), residual: [B*J, L, 64] fp32. Same tail as mamba_post.
        """
        dt = y_fw.dtype
        D = 64
        fw = y_fw.view(B, J, D, Lp).permute(0, 1, 3, 2)[:, :, :L, :]
        bw = torch.flip(y_bw.view(B, J, D, Lp).permute(0, 1, 3, 2)[:, :, :L, :], dims=[2])
        res = residual.view(B, J, L, D)
        cat = torch.cat([fw.float() + res, bw.float() + res], dim=-1).to(dt)
        out = cat.float() @ mb.output_proj.weight.to(dt).float().t()
        if mb.output_proj.bias is not None:
            out = out + mb.output_proj.bias.to(dt).float()
        out = out.to(dt)
        y = F.layer_norm(out.float(), (D,), mb.norm.weight, mb.norm.bias, mb.norm.eps) + res
        empty_f = torch.empty(0, device=y_fw.device, dtype=torch.float32)
        empty_b = torch.empty(0, device=y_fw.device, dtype=dt)
        if not transpose_out:
            return empty_f, y.to(dt).reshape(B * J * L, D), empty_b
        yt = y.transpose(1, 2).contiguous()
        y_fp32 = yt.reshape(B * L * J, D) if write_fp32 else empty_f
        y_bf16 = empty_b
        y_flip = empty_b
        if write_bf16:
            yb = yt.to(dt)
            if Lp_next > J:
                yb = F.pad(yb, (0, 0, 0, Lp_next - J))
            y_bf16 = yb.reshape(B * L, Lp_next, D)
        if write_flip:
            yf = torch.flip(yt, dims=[2]).to(dt)
            if Lp_next > J:
                yf = F.pad(yf, (0, 0, 0, Lp_next - J))
            y_flip = yf.reshape(B * L, Lp_next, D)
        return y_fp32, y_bf16, y_flip

    has_scan_proj = False

    def mamba_pre(self, x: torch.Tensor, in_w: torch.Tensor, conv_w: torch.Tensor,
                  conv_b: torch.Tensor, xp_w: torch.Tensor, B: int, L: int,
                  flip_x: bool = False, src_len: int = 0, pos_major: bool = False):
        """Reference for the fused pre-scan kernel (in_proj + conv + x_proj).

        x: [B, L, 64] bf16; in_w: [512, 64] (cast to bf16 like autocast);
        conv_w: [256, 4] fp32; conv_b: [256] fp32; xp_w: [36, 256] (cast to
        bf16 like autocast). flip_x reads the first src_len (default L) rows
        in reverse and zero-fills the rest: the backward branch's input
        without a flipped copy. Returns (conv_out [B, 256, L], z [B, 256, L],
        x_dbl [B, 36, L] contiguous = dt_rank 4 + B 16 + C 16).
        """
        dt = x.dtype
        if flip_x:
            n = src_len if src_len else L
            xr = torch.flip(x[:, :n], dims=[1])
            if n < L:
                xr = F.pad(xr, (0, 0, 0, L - n))
            x = xr.contiguous()
        in_w = in_w.to(dt)
        xp_w = xp_w.to(dt)
        xz = (x.float() @ in_w.float().t()).to(dt)                 # [B, L, 512]
        x_part = xz[..., :256].transpose(1, 2).contiguous()        # [B, 256, L]
        z_part = xz[..., 256:].transpose(1, 2).contiguous()
        xp = F.pad(x_part.float(), (3, 0))
        conv_out = F.silu(F.conv1d(xp, conv_w.float()[:, None, :], conv_b.float(), groups=256)).to(dt)
        x_dbl = (conv_out.transpose(1, 2).float() @ xp_w.float().t()).to(dt).transpose(1, 2).contiguous()
        if pos_major:
            # scan_proj's coalesced layout: [B, L, 256]
            return conv_out.transpose(1, 2).contiguous(), z_part.transpose(1, 2).contiguous(), x_dbl
        return conv_out, z_part, x_dbl

    def scan_params(self, fw):
        return (-torch.exp(fw.A_log.float()), fw.D.float(), fw.dt_proj.bias.float(),
                fw.dt_proj.weight.to(torch.bfloat16).contiguous())

    has_mamba_post = True
    use_mamba_post = True

    def mamba_post(self, z_fw: torch.Tensor, z_bw: torch.Tensor, residual: torch.Tensor,
                   mb, B: int, L: int, J: int, Lp: int, Lp_next: int,
                   transpose_out: bool, write_fp32: bool, write_bf16: bool,
                   write_flip: bool):
        """Reference for the fused post-scan kernel.

        z_fw/z_bw: [B*J, 256, Lp] bf16 scan outputs (strides (Lp, B*J*Lp, 1));
        residual: [B*J, L, 64] fp32; mb: MambaBlock (out_proj of both branches,
        output_proj, norm). Same rounding as the CUDA kernel: bf16 weights
        with fp32 accumulation; out_proj double-rounds the bias (strided
        transposed input) and output_proj fuses it in the epilogue
        (contiguous input), matching stock autocast F.linear; fp32 residual
        adds, fp32 LayerNorm.
        """
        dt = z_fw.dtype
        D = 64

        def lin(z, w, b):
            # stock autocast F.linear: bf16 GEMM rounded to bf16, then the bf16
            # bias added in a separate fp32-opmath add (one more bf16 rounding)
            y = (z.float().transpose(1, 2) @ w.to(dt).float().t()).to(dt)
            if b is None:
                return y
            return (y.float() + b.to(dt).float()).to(dt)

        fw, bw = mb.forward_blocks.out_proj, mb.backward_blocks.out_proj
        y_fw = lin(z_fw, fw.weight, fw.bias).view(B, J, Lp, D)[:, :, :L, :]
        y_bw = torch.flip(lin(z_bw, bw.weight, bw.bias).view(B, J, Lp, D)[:, :, :L, :], dims=[2])
        res = residual.view(B, J, L, D)
        cat = torch.cat([y_fw.float() + res, y_bw.float() + res], dim=-1).to(dt)
        # contiguous input: cuBLASLt fuses the bf16 bias into the fp32
        # epilogue, so the bias is added before the single bf16 rounding
        out = cat.float() @ mb.output_proj.weight.to(dt).float().t()
        if mb.output_proj.bias is not None:
            out = out + mb.output_proj.bias.to(dt).float()
        out = out.to(dt)
        y = F.layer_norm(out.float(), (D,), mb.norm.weight, mb.norm.bias, mb.norm.eps) + res
        empty_f = torch.empty(0, device=z_fw.device, dtype=torch.float32)
        empty_b = torch.empty(0, device=z_fw.device, dtype=dt)
        if not transpose_out:
            return empty_f, y.to(dt).reshape(B * J * L, D), empty_b
        yt = y.transpose(1, 2).contiguous()
        y_fp32 = yt.reshape(B * L * J, D) if write_fp32 else empty_f
        y_bf16 = empty_b
        y_flip = empty_b
        if write_bf16:
            yb = yt.to(dt)
            if Lp_next > J:
                yb = F.pad(yb, (0, 0, 0, Lp_next - J))
            y_bf16 = yb.reshape(B * L, Lp_next, D)
        if write_flip:
            yf = torch.flip(yt, dims=[2]).to(dt)
            if Lp_next > J:
                yf = F.pad(yf, (0, 0, 0, Lp_next - J))
            y_flip = yf.reshape(B * L, Lp_next, D)
        return y_fp32, y_bf16, y_flip


class CudaFusedLN:
    """Wraps the compiled ``reuse_fused_ln`` extension with the same interface."""

    def __init__(self, mod):
        self.mod = mod
        self.has_mamba_pre = hasattr(mod, "mamba_pre")
        self.has_mamba_pre_flip = hasattr(mod, "mamba_pre_ex")
        self.use_mamba_pre = os.environ.get("REUSE_MAMBA_PRE", "1") != "0"
        self.has_mamba_post = hasattr(mod, "mamba_post")
        self.use_mamba_post = os.environ.get("REUSE_MAMBA_POST", "1") != "0"
        self.has_mamba_pre_pm = hasattr(mod, "mamba_pre_pm")
        self.has_scan_proj = (hasattr(mod, "scan_proj") and hasattr(mod, "mamba_post_proj")
                              and self.has_mamba_pre_pm)
        self.use_scan_proj = os.environ.get("REUSE_SCAN_PROJ", "1") != "0"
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

    def _bf16_xproj(self, t: torch.Tensor) -> torch.Tensor:
        key = ("xp", t.data_ptr(), t._version, tuple(t.shape))
        v = self._cache.get(key)
        if v is None:
            bf = t.detach().to(torch.bfloat16).contiguous()
            if bf.shape[0] < 64:
                pad = torch.zeros(64, bf.shape[1], dtype=bf.dtype, device=bf.device)
                pad[: bf.shape[0]].copy_(bf)
                bf = pad
            v = (t, bf)
            self._cache[key] = v
        return v[1]

    def mamba_pre(self, x: torch.Tensor, in_w: torch.Tensor, conv_w: torch.Tensor,
                  conv_b: torch.Tensor, xp_w: torch.Tensor, B: int, L: int,
                  flip_x: bool = False, src_len: int = 0, pos_major: bool = False):
        if pos_major and self.has_mamba_pre_pm:
            return tuple(self.mod.mamba_pre_pm(
                x, self._bf16(in_w), conv_w.float().contiguous(), conv_b.float().contiguous(),
                self._bf16_xproj(xp_w), B, L, bool(flip_x),
                int(src_len or L) if flip_x else L))
        if self.has_mamba_pre_flip:
            return tuple(self.mod.mamba_pre_ex(
                x, self._bf16(in_w), conv_w.float().contiguous(), conv_b.float().contiguous(),
                self._bf16_xproj(xp_w), B, L, bool(flip_x),
                int(src_len or L) if flip_x else L))
        return tuple(self.mod.mamba_pre(
            x, self._bf16(in_w), conv_w.float().contiguous(), conv_b.float().contiguous(),
            self._bf16(xp_w), B, L))

    def mamba_post(self, z_fw: torch.Tensor, z_bw: torch.Tensor, residual: torch.Tensor,
                   mb, B: int, L: int, J: int, Lp: int, Lp_next: int,
                   transpose_out: bool, write_fp32: bool, write_bf16: bool,
                   write_flip: bool):
        fw, bw = mb.forward_blocks.out_proj, mb.backward_blocks.out_proj
        out = mb.output_proj
        if z_bw.stride(0) != z_fw.stride(0) or z_bw.stride(1) != z_fw.stride(1):
            raise ValueError("mamba_post: z_fw and z_bw strides differ")
        empty = torch.empty(0, device=fw.weight.device, dtype=torch.bfloat16)
        y_fp32, y_bf16, y_flip = self.mod.mamba_post(
            z_fw, z_bw, residual,
            self._bf16(fw.weight), self._bf16(fw.bias) if fw.bias is not None else empty,
            self._bf16(bw.weight), self._bf16(bw.bias) if bw.bias is not None else empty,
            self._bf16(out.weight), self._bf16(out.bias) if out.bias is not None else empty,
            mb.norm.weight.float().contiguous(), mb.norm.bias.float().contiguous(),
            float(mb.norm.eps), B, L, J, Lp, Lp_next,
            transpose_out, write_fp32, write_bf16, write_flip)
        return (y_fp32 if y_fp32.numel() else None,
                y_bf16 if y_bf16.numel() else None,
                y_flip if y_flip.numel() else None)

    def scan_proj(self, u: torch.Tensor, z: torch.Tensor, x_dbl: torch.Tensor,
                  dt_w: torch.Tensor, A: torch.Tensor, D, delta_bias: torch.Tensor,
                  w_proj: torch.Tensor, b_proj, B: int, L: int, pos_major: bool = True):
        empty_f = torch.empty(0, device=u.device, dtype=torch.float32)
        empty_b = torch.empty(0, device=u.device, dtype=torch.bfloat16)
        y = self.mod.scan_proj(
            u, z, x_dbl, dt_w, A,
            D.float().contiguous() if D is not None else empty_f,
            delta_bias.float().contiguous(), self._bf16(w_proj),
            self._bf16(b_proj) if b_proj is not None else empty_b, int(B), int(L),
            bool(pos_major))
        return y.permute(1, 0, 2)

    def mamba_post_proj(self, y_fw: torch.Tensor, y_bw: torch.Tensor, residual: torch.Tensor,
                        mb, B: int, L: int, J: int, Lp: int, Lp_next: int,
                        transpose_out: bool, write_fp32: bool, write_bf16: bool,
                        write_flip: bool):
        if y_bw.stride(0) != y_fw.stride(0) or y_bw.stride(1) != y_fw.stride(1):
            raise ValueError("mamba_post_proj: y_fw and y_bw strides differ")
        out = mb.output_proj
        empty = torch.empty(0, device=residual.device, dtype=torch.bfloat16)
        y_fp32, y_bf16, y_flip = self.mod.mamba_post_proj(
            y_fw, y_bw, residual,
            self._bf16(out.weight), self._bf16(out.bias) if out.bias is not None else empty,
            mb.norm.weight.float().contiguous(), mb.norm.bias.float().contiguous(),
            float(mb.norm.eps), B, L, J, Lp, Lp_next,
            transpose_out, write_fp32, write_bf16, write_flip)
        return (y_fp32 if y_fp32.numel() else None,
                y_bf16 if y_bf16.numel() else None,
                y_flip if y_flip.numel() else None)
