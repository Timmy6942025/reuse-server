"""A drop-in for mamba_ssm.Mamba (v1, inference) built on the fused Triton kernels.

Parameter names and shapes match mamba_ssm.modules.mamba_simple.Mamba, so its state dicts load unchanged.
The forward pass works in (batch, L, dim) layout throughout, with no transposes or contiguous copies:
in_proj -> causal conv1d + SiLU (fused) -> x_proj -> dt_proj (matmul only) -> selective scan with the
dt bias, softplus, D skip and SiLU(z) gate fused -> out_proj. ``reverse=True`` runs the Mamba over the
time-reversed sequence and returns the result in original order (what flip -> Mamba -> flip computes),
without materialising the flips.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import causal_conv1d
from .scan import selective_scan


class Mamba(nn.Module):
    scan_impl = "loop"         # or "chunked" (parallel scan within chunks; slower on RE-USE shapes)
    fuse_dt_proj = True        # project the low-rank dt inside the scan kernel
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dt_rank="auto", conv_bias=True, bias=False,
                 device=None, dtype=None, **_):
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=bias, **kw)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1,
                                bias=conv_bias, **kw)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False, **kw)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **kw)
        A = torch.arange(1, d_state + 1, dtype=torch.float32, device=device).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias, **kw)

    def set_activation_dtype(self, dtype):
        """Store in_proj, conv1d, x_proj, dt_proj and the activations between them in ``dtype`` (e.g. torch.float16).
        The scan state and maths, A, D, the dt bias, the scan output and out_proj stay fp32: the gated scan output
        can exceed fp16's range (seen in RE-USE). Inputs and outputs keep the caller's dtype."""
        for m in (self.in_proj, self.conv1d, self.x_proj, self.dt_proj):
            m.to(dtype)
        return self

    def forward(self, hidden_states, inference_params=None, reverse=False, project=True):
        """project=False returns the gated scan output before out_proj (for callers that fold out_proj into a
        following linear layer)."""
        dtype_in = hidden_states.dtype
        hidden_states = hidden_states.to(self.in_proj.weight.dtype)
        xz = self.in_proj(hidden_states)                                     # (B, L, 2*d_inner)
        x, z = xz[..., :self.d_inner], xz[..., self.d_inner:]                # strided views, no copies
        x = causal_conv1d(x, self.conv1d.weight, self.conv1d.bias, "silu", reverse=reverse, layout="bld")
        dbc = self.x_proj(x)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        A = -torch.exp(self.A_log.float())
        # dt_proj (low rank -> d_inner), its bias and softplus all happen inside the scan kernel
        if self.fuse_dt_proj:
            y = selective_scan(x, dt, A, Bm, Cm, self.D.float(), z, self.dt_proj.bias.float(), True,
                               reverse=reverse, layout="bld", delta_proj_weight=self.dt_proj.weight,
                               impl=self.scan_impl, out_dtype=self.out_proj.weight.dtype)
        else:
            y = selective_scan(x, F.linear(dt, self.dt_proj.weight), A, Bm, Cm, self.D.float(), z,
                               self.dt_proj.bias.float(), True, reverse=reverse, layout="bld", impl=self.scan_impl,
                               out_dtype=self.out_proj.weight.dtype)
        if not project:
            return y
        return self.out_proj(y).to(dtype_in)
