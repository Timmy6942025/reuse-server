"""Fused InstanceNorm2d + PReLU (+ DenseBlock concat / final 1x1 conv) path.

The encoder and decoder conv stacks run [Conv2d -> InstanceNorm2d -> PReLU]
blocks on channels_last bf16 tensors, and the DenseBlock concatenates each
block's output with the growing skip tensor. On the stock path every block
pays a bf16->fp32 cast of the whole tensor, a Welford reduction over the fp32
copy, an addcmul in bf16, a PReLU pass and a cat copy. The fused path
(``experiments/kernel_speedup/fused_conv.cu``) computes the per-(N, C)
mean/var in fp32 directly from the bf16 conv output (per-block fp32 partials
combined in fp64), applies the affine + PReLU in one pass and, for the
DenseBlock, writes the result straight into the first channels of the
concatenated output while copying the skip tensor into the rest. The
decoders' final 1x1 convs (and the phase decoder's atan2) are folded into the
same pass.

Rounding matches the stock CUDA bf16 path: cuDNN rounds the conv output to
bf16 and PyTorch adds the bf16 bias in a separate ``add_`` (fp32 opmath, one
more bf16 rounding), so the fused kernels reproduce that double rounding with
bf16-rounded conv bias for SPConvTranspose2d, norm scale/shift, PReLU slope
and final conv weight/bias. (CPU autocast conv fuses bias in fp32 before the
single output rounding, so CPU references differ by up to ~1 bf16 ulp.)

``TorchFusedConv`` is a pure-torch reference with the same interface (used by
the CPU tests); ``CudaFusedConv`` wraps the compiled extension.
"""
from __future__ import annotations

import torch


class TorchFusedConv:
    """Pure-torch reference for the fused norm+PReLU(+cat/conv) kernels."""

    @staticmethod
    def _add_bias(x: torch.Tensor, bias_map, r: int) -> torch.Tensor:
        if bias_map is None:
            return x
        B, C, H, W = x.shape
        # Stock CUDA conv: cuDNN rounds the conv output to bf16, then the
        # bf16 bias is added in a separate add_ (one more bf16 rounding).
        b = bias_map.float().to(torch.bfloat16).float()  # [r, C]
        k = torch.arange(W, device=x.device) % r
        add = b[k].t().reshape(1, C, 1, W)
        return (x.float() + add).to(torch.bfloat16)

    def norm_prelu(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                   prelu_w: torch.Tensor, eps: float, bias_map=None, r: int = 1) -> torch.Tensor:
        x = self._add_bias(x, bias_map, r)
        N, C, H, W = x.shape
        x2 = x.permute(0, 2, 3, 1).reshape(N, H * W, C)
        var, mean = torch.var_mean(x2.float(), dim=1, unbiased=False)
        scale = torch.rsqrt(var + eps) * weight.float()
        shift = bias.float() - mean * scale
        scale = scale.to(torch.bfloat16).float()
        shift = shift.to(torch.bfloat16).float()
        y = (x2.float() * scale.unsqueeze(1) + shift.unsqueeze(1)).to(torch.bfloat16)
        pw = prelu_w.float().to(torch.bfloat16).float()
        yf = y.float()
        y = torch.where(yf > 0, yf, yf * pw).to(torch.bfloat16)
        return y.view(N, H, W, C).permute(0, 3, 1, 2)

    def norm_prelu_cat(self, x: torch.Tensor, skip: torch.Tensor, weight: torch.Tensor,
                       bias: torch.Tensor, prelu_w: torch.Tensor, eps: float) -> torch.Tensor:
        y = self.norm_prelu(x, weight, bias, prelu_w, eps)
        return torch.cat([y, skip], dim=1)

    def _conv1(self, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        N, C, H, W = y.shape
        y2 = y.permute(0, 2, 3, 1).reshape(N * H * W, C).float()
        wb = w.reshape(-1).float().to(torch.bfloat16).float()
        # Stock CUDA conv: bf16-rounded conv output, then bf16 bias add.
        dot = (y2 * wb).sum(dim=1).to(torch.bfloat16).float()
        bb = b.reshape(-1)[0].float().to(torch.bfloat16).float()
        return (dot + bb).to(torch.bfloat16).view(N, H, W)

    def norm_prelu_conv(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                        prelu_w: torch.Tensor, eps: float, bias_map, r: int,
                        conv_w: torch.Tensor, conv_b: torch.Tensor) -> torch.Tensor:
        y = self.norm_prelu(x, weight, bias, prelu_w, eps, bias_map, r)
        return self._conv1(y, conv_w, conv_b).unsqueeze(1)

    def norm_prelu_phase(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                         prelu_w: torch.Tensor, eps: float, bias_map, r: int,
                         wr: torch.Tensor, br: torch.Tensor,
                         wi: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        y = self.norm_prelu(x, weight, bias, prelu_w, eps, bias_map, r)
        r_out = self._conv1(y, wr, br).float()
        i_out = self._conv1(y, wi, bi).float()
        return torch.atan2(i_out, r_out).to(torch.bfloat16).unsqueeze(1)


class CudaFusedConv:
    """Wraps the compiled ``reuse_fused_conv`` extension with the same interface."""

    def __init__(self, mod):
        self.mod = mod
        self._fallback = TorchFusedConv()

    @staticmethod
    def _usable(x: torch.Tensor) -> bool:
        return (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 4
                and x.shape[1] % 2 == 0 and x.shape[1] <= 64
                and x.is_contiguous(memory_format=torch.channels_last))

    @staticmethod
    def _bias_map(bias_map, r: int, device: torch.device):
        if bias_map is None:
            return torch.empty(0, device=device, dtype=torch.float32)
        return bias_map.float().to(device).contiguous()

    def norm_prelu(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                   prelu_w: torch.Tensor, eps: float, bias_map=None, r: int = 1) -> torch.Tensor:
        if not self._usable(x):
            return self._fallback.norm_prelu(x, weight, bias, prelu_w, eps, bias_map, r)
        return self.mod.norm_prelu(x, weight.float().contiguous(), bias.float().contiguous(),
                                   prelu_w.float().contiguous(), float(eps),
                                   self._bias_map(bias_map, r, x.device), int(r))

    def norm_prelu_cat(self, x: torch.Tensor, skip: torch.Tensor, weight: torch.Tensor,
                       bias: torch.Tensor, prelu_w: torch.Tensor, eps: float) -> torch.Tensor:
        if not (self._usable(x) and skip.is_cuda and skip.dtype == torch.bfloat16
                and skip.dim() == 4 and skip.shape[0] == x.shape[0]
                and skip.shape[2:] == x.shape[2:] and skip.shape[1] % 2 == 0
                and skip.is_contiguous(memory_format=torch.channels_last)):
            return self._fallback.norm_prelu_cat(x, skip, weight, bias, prelu_w, eps)
        return self.mod.norm_prelu_cat(x, skip, weight.float().contiguous(), bias.float().contiguous(),
                                       prelu_w.float().contiguous(), float(eps))

    def norm_prelu_conv(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                        prelu_w: torch.Tensor, eps: float, bias_map, r: int,
                        conv_w: torch.Tensor, conv_b: torch.Tensor) -> torch.Tensor:
        if not self._usable(x):
            return self._fallback.norm_prelu_conv(x, weight, bias, prelu_w, eps, bias_map, r, conv_w, conv_b)
        return self.mod.norm_prelu_conv(x, weight.float().contiguous(), bias.float().contiguous(),
                                        prelu_w.float().contiguous(), float(eps),
                                        self._bias_map(bias_map, r, x.device), int(r),
                                        conv_w.reshape(-1).float().contiguous(),
                                        conv_b.reshape(-1).float().contiguous())

    def norm_prelu_phase(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                         prelu_w: torch.Tensor, eps: float, bias_map, r: int,
                         wr: torch.Tensor, br: torch.Tensor,
                         wi: torch.Tensor, bi: torch.Tensor) -> torch.Tensor:
        if not self._usable(x):
            return self._fallback.norm_prelu_phase(x, weight, bias, prelu_w, eps, bias_map, r, wr, br, wi, bi)
        return self.mod.norm_prelu_phase(x, weight.float().contiguous(), bias.float().contiguous(),
                                         prelu_w.float().contiguous(), float(eps),
                                         self._bias_map(bias_map, r, x.device), int(r),
                                         wr.reshape(-1).float().contiguous(), br.reshape(-1).float().contiguous(),
                                         wi.reshape(-1).float().contiguous(), bi.reshape(-1).float().contiguous())
