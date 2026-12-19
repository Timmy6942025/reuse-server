"""Selective scan (Mamba v1) as a single fused Triton kernel.

    delta' = softplus(delta + delta_bias)            (optional)
    h_t    = exp(delta'_t * A) * h_{t-1} + delta'_t * B_t * u_t
    y_t    = C_t . h_t + D * u_t
    out_t  = y_t * silu(z_t)                          (optional)

One program owns one batch row and BLOCK_D channels; the (BLOCK_D, N) state lives in registers and the
program walks the sequence once (optionally backwards, so bidirectional Mamba needs no flipped copies).
All tensors are addressed through strides, so (B, D, L) inputs (mamba_ssm's layout) and (B, L, D) views
(the natural layout after an nn.Linear) both work without copies.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ._configs import chunked_configs, scan_configs


@triton.autotune(configs=scan_configs(), key=["D", "L", "N", "HAS_Z", "HAS_BIAS", "HAS_DTPROJ"])
@triton.jit
def _selective_scan_fwd(
    u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, z_ptr, bias_ptr, out_ptr, last_ptr, wdt_ptr,
    D, L, R,
    s_u_b, s_u_d, s_u_l,
    s_dt_b, s_dt_d, s_dt_l,
    s_a_d, s_a_n,
    s_b_b, s_b_n, s_b_l,
    s_c_b, s_c_n, s_c_l,
    s_z_b, s_z_d, s_z_l,
    s_o_b, s_o_d, s_o_l,
    s_w_d, s_w_r,
    N: tl.constexpr, R_PAD: tl.constexpr, HAS_DTPROJ: tl.constexpr, BLOCK_D: tl.constexpr, LOOP_STAGES: tl.constexpr,
    HAS_D: tl.constexpr, HAS_Z: tl.constexpr, HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
    REVERSE: tl.constexpr, STORE_LAST: tl.constexpr,
):
    pid_b = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, N)
    mask_d = offs_d < D

    # exp(dt * A) = exp2(dt * A * log2(e)): fold log2(e) into A once.
    # State and decays are held as (N, BLOCK_D): channels across threads (coalesced with the channel-contiguous
    # inputs), the N states of a channel inside one thread, so the C contraction needs no cross-thread reduction.
    A = tl.load(a_ptr + offs_d[None, :] * s_a_d + offs_n[:, None] * s_a_n, mask=mask_d[None, :], other=0.0)
    A = A.to(tl.float32) * 1.4426950408889634
    if HAS_D:
        Dv = tl.load(d_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    u_row = u_ptr + pid_b * s_u_b + offs_d * s_u_d
    if HAS_DTPROJ:
        # delta is the low-rank (R) input of dt_proj; project it here: dt = W_dt (BLOCK_D, R) @ delta_t (R)
        offs_r = tl.arange(0, R_PAD)
        Wdt = tl.load(wdt_ptr + offs_d[None, :] * s_w_d + offs_r[:, None] * s_w_r,
                      mask=mask_d[None, :] & (offs_r < R)[:, None], other=0.0).to(tl.float32)
        dt_row = dt_ptr + pid_b * s_dt_b + offs_r * s_dt_d
    else:
        dt_row = dt_ptr + pid_b * s_dt_b + offs_d * s_dt_d
    z_row = z_ptr + pid_b * s_z_b + offs_d * s_z_d
    o_row = out_ptr + pid_b * s_o_b + offs_d * s_o_d
    b_row = b_ptr + pid_b * s_b_b + offs_n * s_b_n
    c_row = c_ptr + pid_b * s_c_b + offs_n * s_c_n

    h = tl.zeros((N, BLOCK_D), dtype=tl.float32)
    # The step inputs do not depend on the state: let the pipeliner prefetch them LOOP_STAGES steps ahead.
    for i in tl.range(0, L, num_stages=LOOP_STAGES):
        if REVERSE:
            t = L - 1 - i
        else:
            t = i
        u = tl.load(u_row + t * s_u_l, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_DTPROJ:
            dtl = tl.load(dt_row + t * s_dt_l, mask=offs_r < R, other=0.0).to(tl.float32)
            dt = tl.sum(Wdt * dtl[:, None], axis=0)
        else:
            dt = tl.load(dt_row + t * s_dt_l, mask=mask_d, other=0.0).to(tl.float32)
        if HAS_BIAS:
            dt = dt + bias
        if SOFTPLUS:
            dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        Bt = tl.load(b_row + t * s_b_l).to(tl.float32)
        Ct = tl.load(c_row + t * s_c_l).to(tl.float32)
        h = tl.exp2(dt[None, :] * A) * h + (dt * u)[None, :] * Bt[:, None]
        y = tl.sum(h * Ct[:, None], axis=0)
        if HAS_D:
            y += Dv * u
        if HAS_Z:
            z = tl.load(z_row + t * s_z_l, mask=mask_d, other=0.0).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(o_row + t * s_o_l, y.to(out_ptr.dtype.element_ty), mask=mask_d)
    if STORE_LAST:
        tl.store(last_ptr + pid_b * D * N + offs_d[None, :] * N + offs_n[:, None], h, mask=mask_d[None, :])


@triton.jit
def _combine(a1, b1, a2, b2):
    return a1 * a2, a2 * b1 + b2


@triton.autotune(configs=chunked_configs(), key=["D", "L", "N", "HAS_Z", "HAS_BIAS", "HAS_DTPROJ"])
@triton.jit
def _selective_scan_chunked_fwd(
    u_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, z_ptr, bias_ptr, out_ptr, last_ptr, wdt_ptr,
    D, L, R,
    s_u_b, s_u_d, s_u_l,
    s_dt_b, s_dt_d, s_dt_l,
    s_a_d, s_a_n,
    s_b_b, s_b_n, s_b_l,
    s_c_b, s_c_n, s_c_l,
    s_z_b, s_z_d, s_z_l,
    s_o_b, s_o_d, s_o_l,
    s_w_d, s_w_r,
    N: tl.constexpr, R_PAD: tl.constexpr, HAS_DTPROJ: tl.constexpr,
    BLOCK_D: tl.constexpr, T_CHUNK: tl.constexpr,
    HAS_D: tl.constexpr, HAS_Z: tl.constexpr, HAS_BIAS: tl.constexpr, SOFTPLUS: tl.constexpr,
    REVERSE: tl.constexpr, STORE_LAST: tl.constexpr,
):
    """Same maths as _selective_scan_fwd, T_CHUNK steps at a time: the step inputs of a chunk are loaded as
    (T_CHUNK, BLOCK_D) tiles, the per-step decays and inputs are formed in parallel and combined with a
    parallel associative scan inside the chunk; only the carry between chunks is sequential."""
    pid_b = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = tl.arange(0, N)
    offs_t = tl.arange(0, T_CHUNK)
    mask_d = offs_d < D

    A = tl.load(a_ptr + offs_d[:, None] * s_a_d + offs_n[None, :] * s_a_n, mask=mask_d[:, None], other=0.0)
    A = A.to(tl.float32) * 1.4426950408889634
    if HAS_D:
        Dv = tl.load(d_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_DTPROJ:
        offs_r = tl.arange(0, R_PAD)
        Wdt = tl.load(wdt_ptr + offs_d[:, None] * s_w_d + offs_r[None, :] * s_w_r,
                      mask=mask_d[:, None] & (offs_r < R)[None, :], other=0.0).to(tl.float32)

    u_base = u_ptr + pid_b * s_u_b + offs_d[None, :] * s_u_d
    z_base = z_ptr + pid_b * s_z_b + offs_d[None, :] * s_z_d
    o_base = out_ptr + pid_b * s_o_b + offs_d[None, :] * s_o_d
    b_base = b_ptr + pid_b * s_b_b + offs_n[None, :] * s_b_n
    c_base = c_ptr + pid_b * s_c_b + offs_n[None, :] * s_c_n

    h = tl.zeros((BLOCK_D, N), dtype=tl.float32)
    for c0 in range(0, L, T_CHUNK):
        step = c0 + offs_t
        mask_t = step < L
        if REVERSE:
            t = L - 1 - step
        else:
            t = step
        m2 = mask_t[:, None] & mask_d[None, :]
        u = tl.load(u_base + t[:, None] * s_u_l, mask=m2, other=0.0).to(tl.float32)            # (T, BD)
        if HAS_DTPROJ:
            dtl = tl.load(dt_ptr + pid_b * s_dt_b + t[:, None] * s_dt_l + offs_r[None, :] * s_dt_d,
                          mask=mask_t[:, None] & (offs_r < R)[None, :], other=0.0).to(tl.float32)  # (T, R)
            dt = tl.sum(dtl[:, None, :] * Wdt[None, :, :], axis=2)                                 # (T, BD)
        else:
            dt = tl.load(dt_ptr + pid_b * s_dt_b + offs_d[None, :] * s_dt_d + t[:, None] * s_dt_l,
                         mask=m2, other=0.0).to(tl.float32)
        if HAS_BIAS:
            dt = dt + bias[None, :]
        if SOFTPLUS:
            dt = tl.where(dt <= 20.0, tl.log(1.0 + tl.exp(dt)), dt)
        dt = tl.where(m2, dt, 0.0)                         # padded steps: decay 1, input 0
        Bt = tl.load(b_base + t[:, None] * s_b_l, mask=mask_t[:, None], other=0.0).to(tl.float32)  # (T, N)
        Ct = tl.load(c_base + t[:, None] * s_c_l, mask=mask_t[:, None], other=0.0).to(tl.float32)
        dA = tl.exp2(dt[:, :, None] * A[None, :, :])                                              # (T, BD, N)
        dBu = (dt * u)[:, :, None] * Bt[:, None, :]
        a_cum, h_loc = tl.associative_scan((dA, dBu), 0, _combine)
        hs = h_loc + a_cum * h[None, :, :]
        y = tl.sum(hs * Ct[:, None, :], axis=2)                                                   # (T, BD)
        if HAS_D:
            y += Dv[None, :] * u
        if HAS_Z:
            z = tl.load(z_base + t[:, None] * s_z_l, mask=m2, other=0.0).to(tl.float32)
            y *= z * tl.sigmoid(z)
        tl.store(o_base + t[:, None] * s_o_l, y.to(out_ptr.dtype.element_ty), mask=m2)
        h = tl.sum(tl.where((offs_t == T_CHUNK - 1)[:, None, None], hs, 0.0), axis=0)
    if STORE_LAST:
        tl.store(last_ptr + pid_b * D * N + offs_d[:, None] * N + offs_n[None, :], h, mask=mask_d[:, None])


def _strides3(t: torch.Tensor, layout: str):
    """Strides as (batch, channel, length) for a tensor in 'bdl' or 'bld' layout."""
    if layout == "bdl":
        return t.stride(0), t.stride(1), t.stride(2)
    return t.stride(0), t.stride(2), t.stride(1)


def selective_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                   return_last_state=False, reverse=False, layout="bdl", delta_proj_weight=None, impl="loop", out_dtype=None):
    """Fused selective scan.

    layout="bdl" (mamba_ssm convention): u, delta, z: (batch, dim, L); B, C: (batch, N, L); out: (batch, dim, L).
    layout="bld": u, delta, z: (batch, L, dim); B, C: (batch, L, N); out: (batch, L, dim).
    A: (dim, N) real (negative for a stable recurrence); D, delta_bias: (dim,). Any strides; fp32/fp16/bf16
    inputs, fp32 state and accumulation; output has u's dtype.
    reverse=True scans from the end of the sequence (the result is not flipped).
    delta_proj_weight (dim, R): if given, ``delta`` is the low-rank (batch, R, L) / (batch, L, R) input of Mamba's
    dt_proj and is projected inside the kernel (delta = delta_proj_weight @ delta); pass dt_proj.bias as delta_bias.
    out_dtype: output dtype (default: u's dtype), e.g. fp32 output from fp16 inputs.
    impl: "loop" (default; one step at a time, state in registers) or "chunked" (parallel scan within chunks of
    time steps; fewer sequential steps but more registers, slower on the shapes measured so far).
    Returns out, or (out, last_state (batch, dim, N) fp32) with return_last_state=True.
    """
    if layout not in ("bdl", "bld"):
        raise ValueError("layout must be 'bdl' or 'bld'")
    if A.is_complex():
        raise NotImplementedError("complex A is not supported")
    if B.dim() != 3 or C.dim() != 3:
        raise NotImplementedError("B and C must be input-dependent (batch, N, L) tensors (no groups)")
    if layout == "bdl":
        batch, dim, L = u.shape
    else:
        batch, L, dim = u.shape
    N = A.shape[1]
    R = delta_proj_weight.shape[1] if delta_proj_weight is not None else 0
    if N & (N - 1):
        raise NotImplementedError("d_state must be a power of two")
    out = torch.empty_like(u, dtype=out_dtype or u.dtype, memory_format=torch.contiguous_format)
    last = torch.empty(batch, dim, N, device=u.device, dtype=torch.float32) if return_last_state else out
    dummy = u
    sb = (B.stride(0), B.stride(1), B.stride(2)) if layout == "bdl" else (B.stride(0), B.stride(2), B.stride(1))
    sc = (C.stride(0), C.stride(1), C.stride(2)) if layout == "bdl" else (C.stride(0), C.stride(2), C.stride(1))
    grid = lambda meta: (batch, triton.cdiv(dim, meta["BLOCK_D"]))  # noqa: E731
    kernel = {"chunked": _selective_scan_chunked_fwd, "loop": _selective_scan_fwd}[impl]
    kernel[grid](
        u, delta, A, B, C, D if D is not None else dummy, z if z is not None else dummy,
        delta_bias if delta_bias is not None else dummy, out, last,
        delta_proj_weight if delta_proj_weight is not None else dummy,
        dim, L, R,
        *_strides3(u, layout), *_strides3(delta, layout),
        A.stride(0), A.stride(1),
        *sb, *sc,
        *(_strides3(z, layout) if z is not None else (0, 0, 0)),
        *_strides3(out, layout),
        *(delta_proj_weight.stride() if delta_proj_weight is not None else (0, 0)),
        N=N, R_PAD=triton.next_power_of_2(max(R, 1)), HAS_DTPROJ=delta_proj_weight is not None, HAS_D=D is not None, HAS_Z=z is not None, HAS_BIAS=delta_bias is not None,
        SOFTPLUS=bool(delta_softplus), REVERSE=bool(reverse), STORE_LAST=bool(return_last_state),
    )
    return (out, last) if return_last_state else out


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                      return_last_state=False):
    """Same signature and (batch, dim, L) layout as mamba_ssm.ops.selective_scan_interface.selective_scan_fn
    (forward only; real A; B, C input-dependent without groups)."""
    return selective_scan(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)
