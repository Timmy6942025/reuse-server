"""Mamba-1 -> Mamba-2 SSD conversion prototype for RE-USE.

Mamba-1 (SEMamba) uses per-channel dt and per-(channel, state) A with a
selective scan. Mamba-2 SSD restricts A to one scalar per head and dt to one
value per head, which lets the scan be computed with chunked matmuls
(``mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined``).

Conversion keeps ``in_proj``, ``conv1d``, ``x_proj``, ``out_proj`` and the
per-channel ``D`` exact, and approximates ``dt_proj`` and ``A`` per head
(mean over the head's channels, or a calibrated fit). ``headdim=1`` is the
highest-fidelity conversion (only A is averaged over the 16 state dims);
``headdim=64`` / ``128`` is the fast SSD shape.

The module also carries a pure-torch chunked SSD reference (``ssd_torch``) so
the conversion can be checked on CPU without the Triton kernels.
"""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F


def ssd_torch(x, dt, A, B, C, chunk_size, D=None, z=None, dt_bias=None, dt_softplus=False):
    """Pure-torch chunked SSD (same math as mamba_chunk_scan_combined).

    x: [B, L, H, P], dt: [B, L, H], A: [H], B/C: [B, L, G, N],
    D: [H, P] or [H], z: [B, L, H, P]. Returns [B, L, H, P].
    """
    Bsz, L, H, P = x.shape
    G, N = B.shape[2], B.shape[3]
    assert H % G == 0
    if dt_bias is not None:
        dt = dt + dt_bias.view(1, 1, H)
    if dt_softplus:
        dt = F.softplus(dt.float())
    dt = dt.float()
    A = A.float()
    pad = (-L) % chunk_size
    if pad:
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
        if z is not None:
            z = F.pad(z, (0, 0, 0, 0, 0, pad))
    Lp = L + pad
    nchunks = Lp // chunk_size
    Q = chunk_size
    xc = x.reshape(Bsz, nchunks, Q, H, P).float()
    dtc = dt.reshape(Bsz, nchunks, Q, H)
    Bc = B.reshape(Bsz, nchunks, Q, G, N).float().permute(0, 1, 3, 2, 4)  # [B,C,G,Q,N]
    Cc = C.reshape(Bsz, nchunks, Q, G, N).float().permute(0, 1, 3, 2, 4)

    dA = dtc * A.view(1, 1, 1, H)
    dA_cs = torch.cumsum(dA, dim=2)                      # [B, C, Q, H]
    cs = dA_cs.permute(0, 1, 3, 2)                       # [B, C, H, Q]
    diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)           # [B, C, H, Q, Q] (i, j)
    mask = torch.tril(torch.ones(Q, Q, device=x.device, dtype=torch.bool))
    Lmat = torch.exp(diff.clamp(max=0.0)).masked_fill(~mask, 0.0)

    CB = torch.einsum("bcgqn,bcgsn->bcgqs", Cc, Bc)
    if G != H:
        CB = CB.repeat_interleave(H // G, dim=2)
    xdt = xc * dtc.unsqueeze(-1)
    Y_diag = torch.einsum("bchqs,bchsp->bchqp", CB * Lmat, xdt.permute(0, 1, 3, 2, 4))

    cs_last = cs[..., -1:]
    decay = torch.exp((cs_last - cs).clamp(max=0.0))     # [B, C, H, Q]
    w = decay * dtc.permute(0, 1, 3, 2)                  # [B, C, H, Q]
    Bh = Bc.repeat_interleave(H // G, dim=2) if G != H else Bc
    Ch = Cc.repeat_interleave(H // G, dim=2) if G != H else Cc
    states = torch.einsum("bchq,bchqp,bchqn->bchpn", w, xc.permute(0, 1, 3, 2, 4), Bh)

    states_in = torch.zeros_like(states)
    h = torch.zeros(Bsz, H, P, N, device=x.device, dtype=torch.float32)
    chunk_decay = torch.exp(dA_cs[:, :, -1, :])          # [B, C, H]
    for c in range(nchunks):
        states_in[:, c] = h
        h = h * chunk_decay[:, c].view(Bsz, H, 1, 1) + states[:, c]

    state_decay_out = torch.exp(cs)                      # [B, C, H, Q]
    Y_off = torch.einsum("bchqn,bchpn->bchqp", Ch, states_in) * state_decay_out.unsqueeze(-1)
    Y = (Y_diag + Y_off).permute(0, 1, 3, 2, 4)         # [B, C, Q, H, P]
    if D is not None:
        Df = D.float()
        Df = Df.view(1, 1, 1, H, 1) if Df.dim() == 1 else Df.view(1, 1, 1, H, P)
        Y = Y + xc * Df
    if z is not None:
        zc = z.reshape(Bsz, nchunks, Q, H, P).float()
        Y = Y * F.silu(zc)
    Y = Y.reshape(Bsz, Lp, H, P)
    return Y[:, :L].to(x.dtype)


class Mamba2SSD(nn.Module):
    """Mamba-2 SSD branch with Mamba-1-compatible pre/post projections.

    Keeps Mamba-1's in_proj / conv1d / x_proj / out_proj (so the fused
    ``mamba_pre`` kernel still applies) and replaces the selective scan with
    the chunked SSD scan. ``dt_proj`` outputs one dt per head and ``A_log`` is
    one scalar per head; ``D`` stays per channel (passed as [H, P]).
    """

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 4,
                 dt_rank: int | None = None, headdim: int = 64, chunk_size: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16) if dt_rank is None else dt_rank
        self.headdim = headdim
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.chunk_size = chunk_size

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                padding=d_conv - 1, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.nheads, bias=True)
        self.A_log = nn.Parameter(torch.zeros(self.nheads))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _scan(self, xh, dt_raw, Bm, Cm, zh):
        A = -torch.exp(self.A_log.float())
        D = self.D.view(self.nheads, self.headdim).float()
        dt_bias = self.dt_proj.bias.float()
        if xh.is_cuda:
            from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
            return mamba_chunk_scan_combined(
                xh, dt_raw, A, Bm, Cm, self.chunk_size, D=D, z=zh,
                dt_bias=dt_bias, dt_softplus=True)
        return ssd_torch(xh, dt_raw, A, Bm, Cm, self.chunk_size, D=D, z=zh,
                         dt_bias=dt_bias, dt_softplus=True)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        Bsz, L, _ = u.shape
        xz = self.in_proj(u)
        x, z = xz[..., :self.d_inner], xz[..., self.d_inner:]
        x = self.conv1d(x.transpose(1, 2))[..., :L]
        x = F.silu(x).transpose(1, 2)
        proj = self.x_proj(x)
        dt_raw = F.linear(proj[..., :self.dt_rank], self.dt_proj.weight, None)
        Bm = proj[..., self.dt_rank:self.dt_rank + self.d_state].unsqueeze(2)
        Cm = proj[..., self.dt_rank + self.d_state:].unsqueeze(2)
        H, P = self.nheads, self.headdim
        xh = x.reshape(Bsz, L, H, P)
        zh = z.reshape(Bsz, L, H, P)
        y = self._scan(xh, dt_raw, Bm, Cm, zh)
        return self.out_proj(y.reshape(Bsz, L, self.d_inner))

    def forward_fused(self, x: torch.Tensor, fused) -> torch.Tensor:
        """Fused pre-scan path: mamba_pre (in_proj+conv+silu+x_proj) + SSD scan."""
        Bsz, L, _ = x.shape
        conv_out, z, x_dbl = fused.mamba_pre(
            x, self.in_proj.weight, self.conv1d.weight.view(self.d_inner, self.d_conv),
            self.conv1d.bias, self.x_proj.weight, Bsz, L)
        H, P = self.nheads, self.headdim
        dt_raw = F.linear(x_dbl[:, :self.dt_rank].transpose(1, 2),
                          self.dt_proj.weight.to(x.dtype), None)
        Bm = x_dbl[:, self.dt_rank:self.dt_rank + self.d_state].transpose(1, 2).unsqueeze(2)
        Cm = x_dbl[:, self.dt_rank + self.d_state:].transpose(1, 2).unsqueeze(2)
        xh = conv_out.transpose(1, 2).reshape(Bsz, L, H, P)
        zh = z.transpose(1, 2).reshape(Bsz, L, H, P)
        y = self._scan(xh, dt_raw, Bm, Cm, zh)
        return F.linear(y.reshape(Bsz, L, self.d_inner), self.out_proj.weight, self.out_proj.bias)


def _balanced_kmeans(feats: torch.Tensor, k: int, iters: int = 30) -> torch.Tensor:
    """Balanced k-means: every cluster gets exactly len(feats)//k points."""
    n = feats.shape[0]
    assert n % k == 0
    cap = n // k
    f = feats.float()
    f = (f - f.mean(0)) / f.std(0).clamp_min(1e-6)
    # init: sort by the first principal direction (power iteration on covariance)
    cov = f.T @ f / n
    v = torch.ones(f.shape[1])
    for _ in range(20):
        v = cov @ v
        v = v / v.norm().clamp_min(1e-8)
    order = torch.argsort(f @ v)
    labels = torch.empty(n, dtype=torch.long)
    for c in range(k):
        labels[order[c * cap:(c + 1) * cap]] = c
    for _ in range(iters):
        cents = torch.stack([f[labels == c].mean(0) for c in range(k)])
        d = torch.cdist(f, cents)  # [n, k]
        new = torch.full((n,), -1, dtype=torch.long)
        counts = torch.zeros(k, dtype=torch.long)
        # greedy assignment in increasing distance order, respecting capacity
        flat = torch.argsort(d.reshape(-1))
        for idx in flat.tolist():
            i, c = divmod(idx, k)
            if new[i] < 0 and counts[c] < cap:
                new[i] = c
                counts[c] += 1
                if (counts == cap).all():
                    break
        if torch.equal(new, labels):
            break
        labels = new
    return labels


def _channel_perm(m1, group: str) -> torch.Tensor:
    D = m1.d_inner
    if group == "contiguous":
        return torch.arange(D)
    A = -torch.exp(m1.A_log.float())                     # [D, N]
    if group == "sort_A":
        return torch.argsort(A.mean(dim=1))
    if group == "sort_dt":
        return torch.argsort(m1.dt_proj.bias.float())
    raise ValueError(f"unknown group {group!r}")


def _permute_weights(m1, perm: torch.Tensor) -> dict:
    D = m1.d_inner
    w_in = m1.in_proj.weight.detach()
    return {
        "in_proj": torch.cat([w_in[:D][perm], w_in[D:][perm]], dim=0),
        "conv_w": m1.conv1d.weight.detach()[perm],
        "conv_b": m1.conv1d.bias.detach()[perm],
        "x_proj": m1.x_proj.weight.detach()[:, perm],
        "dt_w": m1.dt_proj.weight.detach()[perm],
        "dt_b": m1.dt_proj.bias.detach()[perm],
        "A": -torch.exp(m1.A_log.detach().float())[perm],   # negative [D, N]
        "D": m1.D.detach()[perm],
        "out_proj": m1.out_proj.weight.detach()[:, perm],
    }


def _agg_A(A: torch.Tensor, dt_b: torch.Tensor, agg: str) -> torch.Tensor:
    """Aggregate per-(channel, state) negative A [P, N] into one scalar."""
    if agg == "mean":
        return A.mean()
    if agg == "geom":
        return -torch.exp(torch.log((-A).clamp_min(1e-12)).mean())
    if agg == "median":
        return A.reshape(-1).median().values
    if agg == "dt_weighted":
        w = F.softplus(dt_b.float()).clamp_min(1e-6)
        return (A * w[:, None]).sum() / (w.sum() * A.shape[1])
    raise ValueError(f"unknown agg {agg!r}")


def convert_mamba1_to_mamba2(m1, headdim: int = 64, chunk_size: int = 64,
                             agg: str = "mean", group: str = "contiguous") -> Mamba2SSD:
    """Convert one Mamba-1 branch (PureMamba or mamba_ssm.Mamba) to Mamba2SSD."""
    D = m1.d_inner
    assert D % headdim == 0
    H = D // headdim
    if group == "kmeans":
        A = -torch.exp(m1.A_log.float())
        feats = torch.cat([A, m1.dt_proj.weight.float(), m1.dt_proj.bias.float()[:, None],
                           m1.D.float()[:, None]], dim=1)
        labels = _balanced_kmeans(feats, H)
        perm = torch.argsort(labels, stable=True)
    else:
        perm = _channel_perm(m1, group)
    w = _permute_weights(m1, perm)

    m2 = Mamba2SSD(m1.d_model, d_state=m1.d_state, d_conv=m1.d_conv,
                   expand=m1.d_inner // m1.d_model, dt_rank=m1.dt_rank,
                   headdim=headdim, chunk_size=chunk_size)
    with torch.no_grad():
        m2.in_proj.weight.copy_(w["in_proj"])
        m2.conv1d.weight.copy_(w["conv_w"])
        m2.conv1d.bias.copy_(w["conv_b"])
        m2.x_proj.weight.copy_(w["x_proj"])
        m2.out_proj.weight.copy_(w["out_proj"])
        m2.D.copy_(w["D"])
        for h in range(H):
            sl = slice(h * headdim, (h + 1) * headdim)
            a_h = _agg_A(w["A"][sl], w["dt_b"][sl], agg)
            m2.A_log[h] = torch.log((-a_h).clamp_min(1e-12))
            m2.dt_proj.weight[h] = w["dt_w"][sl].mean(dim=0)
            m2.dt_proj.bias[h] = w["dt_b"][sl].mean()
    return m2


def _mamba2_fused(self, fw, x: torch.Tensor, fused) -> torch.Tensor:
    if (isinstance(fw, Mamba2SSD) and fused is not None
            and getattr(fused, "has_mamba_pre", False)
            and getattr(fused, "use_mamba_pre", True)
            and x.is_contiguous() and x.dtype == torch.bfloat16):
        return fw.forward_fused(x, fused)
    return fw(x)


def convert_semamba(model, headdim: int = 64, chunk_size: int = 64,
                    agg: str = "mean", group: str = "contiguous"):
    """Replace every Mamba-1 branch in a SEMamba model with Mamba2SSD in place."""
    for blk in model.TSMamba:
        for name in ("time_mamba", "freq_mamba"):
            mb = getattr(blk, name)
            for attr in ("forward_blocks", "backward_blocks"):
                m1 = getattr(mb, attr)
                setattr(mb, attr, convert_mamba1_to_mamba2(
                    m1, headdim=headdim, chunk_size=chunk_size, agg=agg, group=group))
            mb._mamba_fused = types.MethodType(_mamba2_fused, mb)
    return model
