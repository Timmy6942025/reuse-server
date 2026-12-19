"""Depthwise causal conv1d (+ bias, + optional SiLU) in Triton, the companion of the selective scan in Mamba.

    out[b, t, d] = act(bias[d] + sum_k w[d, k] * x[b, t - (K-1) + k, d])        (causal)
    out[b, t, d] = act(bias[d] + sum_k w[d, k] * x[b, t + (K-1) - k, d])        (reverse=True: the causal conv
                                                                               of the time-reversed sequence,
                                                                               returned in original order)
Strided input (e.g. a chunk of an in_proj output), contiguous output.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._configs import conv_configs


@triton.autotune(configs=conv_configs(), key=["D", "L", "K"])
@triton.jit
def _causal_conv1d_fwd(x_ptr, w_ptr, bias_ptr, out_ptr, D, L,
                       s_x_b, s_x_d, s_x_l, s_w_d, s_w_k, s_o_b, s_o_d, s_o_l,
                       K: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_L: tl.constexpr,
                       HAS_BIAS: tl.constexpr, SILU: tl.constexpr, REVERSE: tl.constexpr):
    pid_b = tl.program_id(0)
    offs_l = tl.program_id(1) * BLOCK_L + tl.arange(0, BLOCK_L)
    offs_d = tl.program_id(2) * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    acc = tl.zeros((BLOCK_L, BLOCK_D), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)[None, :]
    x_base = x_ptr + pid_b * s_x_b + offs_d[None, :] * s_x_d
    for k in tl.static_range(K):
        w = tl.load(w_ptr + offs_d * s_w_d + k * s_w_k, mask=mask_d, other=0.0).to(tl.float32)
        if REVERSE:
            src = offs_l + (K - 1 - k)
        else:
            src = offs_l - (K - 1 - k)
        m = (src >= 0) & (src < L)
        xv = tl.load(x_base + src[:, None] * s_x_l, mask=m[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        acc += xv * w[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    out = out_ptr + pid_b * s_o_b + offs_d[None, :] * s_o_d + offs_l[:, None] * s_o_l
    tl.store(out, acc.to(out_ptr.dtype.element_ty), mask=(offs_l < L)[:, None] & mask_d[None, :])


def causal_conv1d(x, weight, bias=None, activation=None, reverse=False, layout="bdl"):
    """x: (batch, dim, L) for layout 'bdl' (causal_conv1d_fn's convention) or (batch, L, dim) for 'bld'.
    weight: (dim, K) or (dim, 1, K); bias: (dim,); activation: None or 'silu'/'swish'. Returns a contiguous
    tensor in the same layout and dtype as x."""
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError("activation must be None or 'silu'")
    w = weight.reshape(weight.shape[0], weight.shape[-1])
    if layout == "bdl":
        batch, dim, L = x.shape
        sx = (x.stride(0), x.stride(1), x.stride(2))
        out = torch.empty(batch, dim, L, device=x.device, dtype=x.dtype)
        so = (out.stride(0), out.stride(1), out.stride(2))
    elif layout == "bld":
        batch, L, dim = x.shape
        sx = (x.stride(0), x.stride(2), x.stride(1))
        out = torch.empty(batch, L, dim, device=x.device, dtype=x.dtype)
        so = (out.stride(0), out.stride(2), out.stride(1))
    else:
        raise ValueError("layout must be 'bdl' or 'bld'")
    grid = lambda m: (batch, triton.cdiv(L, m["BLOCK_L"]), triton.cdiv(dim, m["BLOCK_D"]))  # noqa: E731
    _causal_conv1d_fwd[grid](x, w, bias if bias is not None else w, out, dim, L, *sx, w.stride(0), w.stride(1), *so,
                             K=w.shape[1], HAS_BIAS=bias is not None, SILU=activation is not None,
                             REVERSE=bool(reverse))
    return out


def causal_conv1d_fn(x, weight, bias=None, seq_idx=None, initial_states=None, return_final_states=False,
                     final_states_out=None, activation=None):
    """Same signature as causal_conv1d.causal_conv1d_fn for (batch, dim, L) input; forward only, without
    seq_idx / initial_states / final states."""
    if seq_idx is not None or initial_states is not None or return_final_states or final_states_out is not None:
        raise NotImplementedError("seq_idx, initial_states and final states are not supported")
    return causal_conv1d(x, weight, bias, activation)
