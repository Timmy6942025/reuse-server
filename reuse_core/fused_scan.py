"""Fused dt_proj + selective-scan inference path for the patched CUDA extension.

The stock mamba_ssm ``mamba_inner_fn`` materializes ``delta = dt_proj(x_proj(conv(x)))``
as a [B, d_inner, L] bf16 tensor (369 MB per scan at 30 s / 48 kHz) and the scan
kernel reads it back; it also transposes conv1d_out before x_proj and copies B/C
into contiguous [B, 1, d_state, L] tensors. The patched extension's ``fwd_dt``
entry computes delta inside the scan kernel from the compact x_proj output
(``x_dbl`` [B, dt_rank + 2*d_state, L]) and the dt_proj weight, and reads B/C
directly from that layout, so none of those tensors are materialized. Same math
(fp32 accumulation, same softplus), inference only (no backward).

``install_fused_mamba_inner(ext)`` swaps mamba_ssm's ``mamba_inner_fn`` for a
wrapper that uses ``ext.fwd_dt`` when the shapes qualify and falls back to the
stock function otherwise; ``uninstall_fused_mamba_inner()`` restores it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_installed = None  # list of (module, original mamba_inner_fn)
_ext = None


def _can_fuse(ext, xz, x_proj_weight, delta_proj_weight, out_proj_weight, A, B, C, D, delta_bias) -> bool:
    if ext is None or not hasattr(ext, "fwd_dt"):
        return False
    if torch.is_grad_enabled():
        return False
    if B is not None or C is not None or delta_bias is None:
        return False
    if xz.dim() != 3 or xz.dtype != torch.bfloat16 or not xz.is_cuda:
        return False
    if xz.stride(-1) != 1:
        return False
    if A.dim() != 2 or A.dtype != torch.float32 or A.is_complex() or not A.is_cuda:
        return False
    dim = xz.shape[1] // 2
    L = xz.shape[2]
    dt_rank = delta_proj_weight.shape[1]
    if dt_rank != 4 or dim % 4 != 0:
        return False
    if A.shape[0] != dim or A.shape[1] > 256:
        return False
    if not (256 < L <= 512 or L > 1024):
        return False
    if x_proj_weight.shape != (dt_rank + 2 * A.shape[1], dim):
        return False
    if delta_proj_weight.shape != (dim, dt_rank) or out_proj_weight.shape[1] != dim:
        return False
    if D is not None and (D.shape != (dim,) or D.dtype != torch.float32 or not D.is_cuda):
        return False
    if delta_bias.shape != (dim,) or delta_bias.dtype != torch.float32 or not delta_bias.is_cuda:
        return False
    return True


def _fused_inner(ext, stock, xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
                 out_proj_weight, out_proj_bias, A, B=None, C=None, D=None, delta_bias=None,
                 B_proj_bias=None, C_proj_bias=None, delta_softplus=True, **kwargs):
    if (kwargs or B_proj_bias is not None or C_proj_bias is not None
            or not _can_fuse(ext, xz, x_proj_weight, delta_proj_weight, out_proj_weight,
                             A, B, C, D, delta_bias)):
        return stock(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
                     out_proj_weight, out_proj_bias, A, B, C, D, delta_bias,
                     B_proj_bias, C_proj_bias, delta_softplus, **kwargs)
    from causal_conv1d import causal_conv1d_fn

    L = xz.shape[-1]
    dt_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1]
    x, z = xz.chunk(2, dim=1)
    x = causal_conv1d_fn(x, conv1d_weight.reshape(conv1d_weight.shape[0], conv1d_weight.shape[2]).contiguous(),
                         conv1d_bias.contiguous() if conv1d_bias is not None else None,
                         activation="silu")
    x_dbl = torch.matmul(x_proj_weight.to(x.dtype).contiguous(), x)  # [B, dt_rank + 2*d_state, L]
    dt_x = x_dbl[:, :dt_rank]
    Bv = x_dbl[:, dt_rank:dt_rank + d_state].unsqueeze(1)
    Cv = x_dbl[:, -d_state:].unsqueeze(1)
    out = ext.fwd_dt(x, dt_x, delta_proj_weight.to(x.dtype).contiguous(), A, Bv, Cv,
                     D.contiguous() if D is not None else None, z,
                     delta_bias.contiguous(), delta_softplus)[0]
    return F.linear(out.transpose(1, 2), out_proj_weight.to(x.dtype).contiguous(),
                    out_proj_bias.to(x.dtype).contiguous() if out_proj_bias is not None else None)


def _make_fused(stock):
    def fused(xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
              out_proj_weight, out_proj_bias, A, B=None, C=None, D=None, delta_bias=None,
              B_proj_bias=None, C_proj_bias=None, delta_softplus=True, **kwargs):
        return _fused_inner(_ext, stock, xz, conv1d_weight, conv1d_bias, x_proj_weight,
                            delta_proj_weight, out_proj_weight, out_proj_bias, A, B, C, D,
                            delta_bias, B_proj_bias, C_proj_bias, delta_softplus, **kwargs)
    return fused


def install_fused_mamba_inner(ext) -> bool:
    """Patch mamba_ssm's mamba_inner_fn to use the fused dt_proj + scan path."""
    global _installed, _ext
    if ext is None or not hasattr(ext, "fwd_dt"):
        return False
    _ext = ext
    if _installed is not None:
        return True
    try:
        import mamba_ssm.modules.mamba_simple as ms
        import mamba_ssm.ops.selective_scan_interface as ssi
    except Exception:
        return False
    stock = getattr(ms, "mamba_inner_fn", None) or getattr(ssi, "mamba_inner_fn", None)
    if stock is None:
        return False
    fused = _make_fused(stock)
    _installed = []
    for mod in (ms, ssi):
        if hasattr(mod, "mamba_inner_fn"):
            _installed.append((mod, mod.mamba_inner_fn))
            mod.mamba_inner_fn = fused
    return True


def uninstall_fused_mamba_inner() -> None:
    """Restore mamba_ssm's stock mamba_inner_fn."""
    global _installed, _ext
    if _installed is not None:
        for mod, orig in _installed:
            mod.mamba_inner_fn = orig
    _installed = None
    _ext = None
