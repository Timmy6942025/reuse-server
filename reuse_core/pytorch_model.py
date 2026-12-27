"""Pure-PyTorch port of NVIDIA's SEMamba (upstream `models/`), no CUDA deps.

The only upstream piece that needs a compiled CUDA kernel is `mamba_ssm.Mamba`
(a fused CUDA selective-scan kernel). It is replaced here by `PureMamba`, a
drop-in module with *identical* parameter names/shapes, implementing the same
discretized selective SSM:

    dt  = softplus(dt_proj(x_proj(x)) + bias)
    h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * x_t
    y_t = sum_n h_t[n] * C_t[n] + D * x_t ,  gated by silu(z), then out_proj

The recurrence is evaluated with a **chunked associative (parallel-prefix)
scan**: within a chunk of the sequence all positions are combined with
log2(chunk) rounds of batched tensor ops (exact same math as the sequential
recurrence), and the state is carried between chunks. Peak memory is bounded
by the scan chunk length, not the sequence length — essential for the
frequency-direction scan, whose batch is (time_frames) sequences.

State-dict keys match the Hugging Face checkpoint 1:1, so weights load with
strict=True. Verified against a naive loop scan in tests.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- Mamba core
def _scan_doubling(a: torch.Tensor, b: torch.Tensor):
    """Parallel prefix for h_t = a_t h_{t-1} + b_t over last dim (one chunk).

    Returns (a_prefix, h) where h_t = a_prefix_t * h_{-1} + h_scan_t.
    """
    L = a.shape[-1]
    offset = 1
    while offset < L:
        a_prev = a[..., :-offset]
        b_prev = b[..., :-offset]
        a_cur = a[..., offset:]
        b_cur = b[..., offset:]
        a = torch.cat([a[..., :offset], a_cur * a_prev], dim=-1)
        b = torch.cat([b[..., :offset], a_cur * b_prev + b_cur], dim=-1)
        offset *= 2
    return a, b


def associative_scan(a: torch.Tensor, b: torch.Tensor, chunk: int = 64, h0: torch.Tensor | None = None):
    """Chunked associative scan. a, b: [..., L]. Returns h: [..., L] (h_{-1}=h0 or 0)."""
    L = a.shape[-1]
    if h0 is None:
        h0 = torch.zeros(a.shape[:-1], device=a.device, dtype=a.dtype)
    outs = []
    h = h0
    for s in range(0, L, chunk):
        a_c = a[..., s:s + chunk]
        b_c = b[..., s:s + chunk]
        a_pre, b_pre = _scan_doubling(a_c, b_c)
        h_out = b_pre + a_pre * h.unsqueeze(-1)
        outs.append(h_out)
        h = h_out[..., -1]
    return torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]


def loop_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None = None):
    """Naive sequential scan (reference / tests only). a,b: [..., L]."""
    L = a.shape[-1]
    h = torch.zeros(a.shape[:-1], device=a.device, dtype=a.dtype) if h0 is None else h0
    ys = []
    for t in range(L):
        h = a[..., t] * h + b[..., t]
        ys.append(h)
    return torch.stack(ys, dim=-1)


def loop_scan_bln(a: torch.Tensor, b: torch.Tensor):
    """Sequential scan with sequence-major layout a,b: [B, L, D, N] -> h [B, L, D, N].

    This layout is faster on GPU than [B, D, N, L]: each step reads a
    contiguous [B, D, N] block (coalesced), whereas a[..., t] in the other layout
    strides by L between adjacent threads. Exact same math as `loop_scan`.
    """
    Bsz, L, D, N = a.shape
    h = torch.zeros(Bsz, D, N, device=a.device, dtype=a.dtype)
    out = torch.empty_like(a)
    for t in range(L):
        h = torch.addcmul(b[:, t], a[:, t], h)
        out[:, t] = h
    return out


def cumsum_scan(loga: torch.Tensor, b: torch.Tensor, chunk: int = 16, h0: torch.Tensor | None = None):
    """Chunked log-space cumsum scan: h_t = A_t*h_in + A_t * cumsum(b_i / A_i),
    A_t = exp(cumsum(log a)). O(N) traffic, ~6 kernels per chunk.

    Within a short chunk, exp(-decay) stays well inside fp32 range; terms that
    underflow relative precision are exactly those whose true contribution has
    decayed to negligible. `loga` is passed pre-exp (dt*A) to avoid 0*log issues.
    """
    L = loga.shape[-1]
    h = torch.zeros(loga.shape[:-1], device=loga.device, dtype=loga.dtype) if h0 is None else h0
    outs = []
    for s in range(0, L, chunk):
        la = loga[..., s:s + chunk]
        bc = b[..., s:s + chunk]
        A = torch.exp(torch.cumsum(la, dim=-1)).clamp_min(torch.finfo(la.dtype).tiny)
        h_out = A * (torch.cumsum(bc / A, dim=-1) + h.unsqueeze(-1))
        outs.append(h_out)
        h = h_out[..., -1]
    return torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]


class PureMamba(nn.Module):
    """mamba_ssm.Mamba (v1) semantics in pure torch. Same param names/shapes."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 4,
                 scan_chunk: int = 64, scan_mode: str = "loop", scan_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.scan_chunk = scan_chunk
        self.scan_mode = scan_mode
        self.scan_dtype = scan_dtype

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                padding=d_conv - 1, groups=self.d_inner, bias=True)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        # init like mamba_ssm (only matters if loading from scratch)
        A = torch.arange(1, d_state + 1).float().repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def prep(self, u: torch.Tensor):
        """Projections up to the scan. Returns dict with a, b ([B,L,D,N] fp32),
        loga (for assoc/cumsum modes), C, x_t ([B,L,D]), z ([B,L,D]), dtype."""
        Bsz, L, _ = u.shape
        xz = self.in_proj(u)
        x, z = xz[..., :self.d_inner], xz[..., self.d_inner:]
        x = x.transpose(1, 2)  # [B, D, L]
        x = self.conv1d(x)[..., :L]  # causal (left padding only matters)
        x = F.silu(x)

        proj = self.x_proj(x.transpose(1, 2))  # [B, L, dt_rank+2N]
        dt = F.softplus(self.dt_proj(proj[..., :self.dt_rank]))  # [B, L, D]
        Bm = proj[..., self.dt_rank:self.dt_rank + self.d_state]       # [B, L, N]
        Cm = proj[..., self.dt_rank + self.d_state:]                   # [B, L, N]

        A = -torch.exp(self.A_log.float())                    # [D, N]
        # scan tensors in scan_dtype (fp32 default; fp16 halves scan traffic)
        sd = self.scan_dtype
        dt_s = dt.to(sd)
        x_s = x.to(sd)
        loga = dt_s.unsqueeze(-1) * A.to(sd)                   # [B, L, D, N]
        b = dt_s.unsqueeze(-1) * Bm.to(sd).unsqueeze(2)        # [B, L, D, N]
        b.mul_(x_s.transpose(1, 2).unsqueeze(-1))
        p = {"b": b, "C": Cm.float(), "x_t": x.float().transpose(1, 2),
             "z": z.float(), "dtype": u.dtype}
        if self.scan_mode == "loop":
            p["a"] = torch.exp(loga, out=loga)
        else:
            p["loga"] = loga
        return p

    def finish(self, p: dict, h: torch.Tensor) -> torch.Tensor:
        """h: [B,L,D,N] scan states (same layout as prep) -> [B,L,d_model]."""
        if h.dtype != p["C"].dtype:
            h = h.float()
        if self.scan_mode == "loop":
            y = torch.einsum("bldn,bln->bld", h, p["C"])
        else:
            y = (h * p["C"].unsqueeze(2)).sum(dim=-1)
        y = y + self.D.float() * p["x_t"]
        y = y * F.silu(p["z"])
        return self.out_proj(y.to(p["dtype"]))

    def scan(self, p: dict) -> torch.Tensor:
        """Loop-layout scan -> h [B,L,D,N] (used for batched fwd/bwd in MambaBlock)."""
        return loop_scan_bln(p["a"], p["b"])

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: [B, L, d_model] -> [B, L, d_model]"""
        if self.scan_mode == "loop" and u.shape[0] > 64:
            # bound scan memory for very large batches (e.g. freq scan at 48 kHz)
            Bsz, L = u.shape[0], u.shape[1]
            per_seq = max(1, L * self.d_inner * self.d_state)
            bs = max(8, min(Bsz, 64_000_000 // per_seq))
            parts = []
            for s0 in range(0, Bsz, bs):
                p = self.prep(u[s0:s0 + bs])
                parts.append(self.finish(p, self.scan(p)))
            return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
        p = self.prep(u)
        if self.scan_mode == "loop":
            h = self.scan(p)
        else:
            loga = p["loga"].permute(0, 2, 3, 1)               # [B, D, N, L]
            b = p["b"].permute(0, 2, 3, 1)
            if self.scan_mode == "cumsum":
                h = cumsum_scan(loga, b, chunk=self.scan_chunk)
            else:  # "assoc"
                a = torch.exp(loga)
                per_pos = max(1, a.shape[0] * a.shape[1] * a.shape[2])
                chunk = max(8, min(self.scan_chunk, 16_000_000 // per_pos))
                h = associative_scan(a, b, chunk=chunk)        # [B, D, N, L]
            h = h.permute(0, 3, 1, 2)                          # [B, L, D, N]
        return self.finish(p, h)


class MambaBlock(nn.Module):
    """Bidirectional Mamba block (upstream `mamba_block2_SEMamba.MambaBlock`)."""

    def __init__(self, d_model: int, cfg: dict, scan_chunk: int = 64, scan_mode: str = "loop", scan_dtype: torch.dtype = torch.float32):
        super().__init__()
        kw = dict(d_state=cfg["model_cfg"]["d_state"], d_conv=cfg["model_cfg"]["d_conv"],
                  expand=cfg["model_cfg"]["expand"], scan_chunk=scan_chunk, scan_mode=scan_mode, scan_dtype=scan_dtype)
        self.forward_blocks = PureMamba(d_model, **kw)
        self.backward_blocks = PureMamba(d_model, **kw)
        self.output_proj = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, pad_to: int | None = None) -> torch.Tensor:
        # pad_to: pad both scan directions to this length. The forward branch
        # gets trailing zeros (causal-neutral); the backward branch is flipped
        # first and then padded at the end, so its zeros are trailing in scan
        # order too. Padding the original sequence at the end instead would put
        # zeros first in the backward scan, where conv1d's bias makes them
        # nonzero and the state accumulates into the real positions.
        L = x.shape[1]
        pad = max(0, (pad_to or L) - L)
        # getattr: on CUDA these may be mamba_ssm.Mamba modules (no scan_mode)
        if getattr(self.forward_blocks, "scan_mode", None) == "loop":
            # Batch fwd+bwd scans into one loop, sliced over the batch so scan
            # tensors stay bounded (~64M elements) at any sr/window — this is
            # what makes 48 kHz processing fit in 8 GB.
            Bsz = x.shape[0]
            per_seq = max(1, 2 * (L + pad) * self.forward_blocks.d_inner * self.forward_blocks.d_state)
            bs = max(8, min(Bsz, 64_000_000 // per_seq))
            fw_parts, bw_parts = [], []
            for s0 in range(0, Bsz, bs):
                xs = x[s0:s0 + bs]
                nb = xs.shape[0]
                xf = F.pad(xs, (0, 0, 0, pad)) if pad else xs
                xb = torch.flip(xs, dims=[1])
                if pad:
                    xb = F.pad(xb, (0, 0, 0, pad))
                pf = self.forward_blocks.prep(xf)
                pb = self.backward_blocks.prep(xb)
                a = torch.cat([pf["a"], pb["a"]], dim=0)
                b = torch.cat([pf["b"], pb["b"]], dim=0)
                h = loop_scan_bln(a, b)
                fw_parts.append(self.forward_blocks.finish(pf, h[:nb])[:, :L] + xs)
                bw_parts.append(torch.flip(self.backward_blocks.finish(pb, h[nb:])[:, :L], dims=[1]) + xs)
            out_fw = torch.cat(fw_parts, dim=0) if len(fw_parts) > 1 else fw_parts[0]
            out_bw = torch.cat(bw_parts, dim=0) if len(bw_parts) > 1 else bw_parts[0]
        else:
            xf = F.pad(x, (0, 0, 0, pad)) if pad else x
            out_fw = self.forward_blocks(xf)[:, :L] + x
            xb = torch.flip(x, dims=[1])
            if pad:
                xb = F.pad(xb, (0, 0, 0, pad))
            out_bw = torch.flip(self.backward_blocks(xb)[:, :L], dims=[1]) + x
        out = self.output_proj(torch.cat([out_fw, out_bw], dim=-1))
        return self.norm(out)

    def _mamba_scan(self, fw, x: torch.Tensor, fused, flip_x: bool = False, src_len: int = 0):
        """One mamba_ssm.Mamba branch through the fused pre-scan + scan kernels.

        Same math as mamba_ssm.Mamba.forward's fast path up to the scan: in_proj
        matmul, causal_conv1d+silu, x_proj, dt_proj, B/C copies and
        selective_scan, with in_proj/conv/x_proj fused into one kernel and
        dt_proj + B/C fused into the patched scan's fwd_dt entry. flip_x reads
        x's real rows in reverse inside the pre kernel (the backward branch
        without a materialized flipped copy). Returns the raw scan output out_z
        [B, 256, L] bf16, or None when the kernel, the fwd_dt entry or the
        shape is unsupported (or REUSE_FUSED_SCAN=0 disables the fused dt path).
        """
        B, L, _ = x.shape
        in_proj = getattr(fw, "in_proj", None)
        conv1d = getattr(fw, "conv1d", None)
        if not (fw.d_inner == 256 and fw.d_state == 16 and fw.dt_rank == 4
                and getattr(fw, "d_conv", None) == 4
                and in_proj is not None and getattr(in_proj, "bias", None) is None
                and conv1d is not None and getattr(conv1d, "bias", None) is not None):
            return None
        if os.environ.get("REUSE_FUSED_SCAN", "1") == "0":
            return None
        if not (getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True)
                and x.is_contiguous() and x.dtype == torch.bfloat16):
            return None
        if flip_x and not getattr(fused, "has_mamba_pre_flip", False):
            return None
        from mamba_ssm.ops import selective_scan_interface as ssi

        scan = ssi.selective_scan_cuda
        if not hasattr(scan, "fwd_dt"):
            return None
        w_in = fw.in_proj.weight
        cw = fw.conv1d.weight.view(fw.d_inner, fw.d_conv)
        cb = fw.conv1d.bias
        xw = fw.x_proj.weight
        # pos-major u/z ([B, L, 256]) so scan_proj's per-position loads are
        # coalesced across the 32 dims of a warp
        pm_kw = {"pos_major": True} if getattr(fused, "has_mamba_pre_pm", False) else {}
        if flip_x:
            conv_out, z, x_dbl = fused.mamba_pre(x, w_in, cw, cb, xw, B, L, True, src_len,
                                                 **pm_kw)
        else:
            conv_out, z, x_dbl = fused.mamba_pre(x, w_in, cw, cb, xw, B, L, **pm_kw)
        A, Dv, dt_bias, dt_w = fused.scan_params(fw)
        return scan.fwd_dt(
            conv_out, x_dbl[:, :4], dt_w, A,
            x_dbl[:, 4:20].unsqueeze(1), x_dbl[:, 20:36].unsqueeze(1),
            Dv, z, dt_bias, True)[0]

    def _mamba_fused(self, fw, x: torch.Tensor, fused) -> torch.Tensor:
        """One mamba_ssm.Mamba branch with the fused pre-scan kernel.

        Falls back to the stock module when the fused scan path is unavailable
        (see ``_mamba_scan``).
        """
        out_z = self._mamba_scan(fw, x, fused)
        if out_z is None:
            return fw(x)
        import torch.nn.functional as F
        from einops import rearrange
        return F.linear(rearrange(out_z, "b d l -> b l d"), fw.out_proj.weight, fw.out_proj.bias)

    def _mamba_scan_pair(self, x_bf16: torch.Tensor, xb_bf16: torch.Tensor, fused,
                         flip_bw: bool = False, real_len: int = 0):
        """Both branches' raw scan outputs (out_z_fw, out_z_bw), or (None, None).

        flip_bw reads the backward branch's input as the reverse of the first
        real_len rows of x_bf16 inside the pre kernel (zero filling the padded
        tail), so xb_bf16 is not materialized.
        """
        out_fw = self._mamba_scan(self.forward_blocks, x_bf16, fused)
        if out_fw is None:
            return None, None
        out_bw = self._mamba_scan(self.backward_blocks, x_bf16 if flip_bw else xb_bf16,
                                  fused, flip_bw, real_len)
        if out_bw is None:
            return None, None
        return out_fw, out_bw

    def _mamba_scan_proj(self, fw, x: torch.Tensor, fused, flip_x: bool = False, src_len: int = 0):
        """One branch up to the out_proj through the fused scan+out_proj kernel.

        Same pre-scan kernel and scan math as ``_mamba_scan``, but the scan
        kernel applies out_proj (256 -> 64) before writing, so no
        [B, 256, L] scan output is materialized. Returns the compact
        out_proj result [B, 64, L] bf16, or None when the fused path is
        unavailable (the caller then falls back to ``_mamba_scan`` +
        ``mamba_post``).
        """
        B, L, _ = x.shape
        in_proj = getattr(fw, "in_proj", None)
        conv1d = getattr(fw, "conv1d", None)
        out_proj = getattr(fw, "out_proj", None)
        if not (fw.d_inner == 256 and fw.d_state == 16 and fw.dt_rank == 4
                and getattr(fw, "d_conv", None) == 4
                and in_proj is not None and getattr(in_proj, "bias", None) is None
                and conv1d is not None and getattr(conv1d, "bias", None) is not None):
            return None
        if (out_proj is None or getattr(out_proj, "weight", None) is None
                or tuple(out_proj.weight.shape) != (64, 256)
                or (out_proj.bias is not None and tuple(out_proj.bias.shape) != (64,))):
            return None
        if not getattr(fused, "has_scan_proj", False) or not getattr(fused, "use_scan_proj", True):
            return None
        if not (getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True)
                and x.is_contiguous() and x.dtype == torch.bfloat16):
            return None
        if flip_x and not getattr(fused, "has_mamba_pre_flip", False):
            return None
        w_in = in_proj.weight
        cw = conv1d.weight.view(fw.d_inner, fw.d_conv)
        cb = conv1d.bias
        xw = fw.x_proj.weight
        # pos-major u/z ([B, L, 256]) so scan_proj's per-position loads are
        # coalesced across the 32 dims of a warp
        pm_kw = {"pos_major": True} if getattr(fused, "has_mamba_pre_pm", False) else {}
        if flip_x:
            conv_out, z, x_dbl = fused.mamba_pre(x, w_in, cw, cb, xw, B, L, True, src_len,
                                                 **pm_kw)
        else:
            conv_out, z, x_dbl = fused.mamba_pre(x, w_in, cw, cb, xw, B, L, **pm_kw)
        A, Dv, dt_bias, dt_w = fused.scan_params(fw)
        return fused.scan_proj(conv_out, z, x_dbl, dt_w, A, Dv, dt_bias,
                               out_proj.weight, out_proj.bias, B, L)

    def _mamba_scan_pair_proj(self, x_bf16: torch.Tensor, xb_bf16: torch.Tensor, fused,
                              flip_bw: bool = False, real_len: int = 0):
        """Both branches' compact out_proj outputs (y_fw, y_bw), or (None, None)."""
        y_fw = self._mamba_scan_proj(self.forward_blocks, x_bf16, fused)
        if y_fw is None:
            return None, None
        y_bw = self._mamba_scan_proj(self.backward_blocks, x_bf16 if flip_bw else xb_bf16,
                                     fused, flip_bw, real_len)
        if y_bw is None:
            return None, None
        return y_fw, y_bw

    def forward_fused(self, x_bf16: torch.Tensor, xb_bf16: torch.Tensor,
                      x_fp32: torch.Tensor, fused) -> torch.Tensor:
        """Fused CUDA path: branch residual adds + concat in one kernel.

        x_bf16 / xb_bf16: [B, Lp, D] bf16 forward / flipped-backward branch
        inputs (padded with trailing zeros to Lp); x_fp32: [B, L, D] fp32
        residual. Returns output_proj(cat) [B*L, D] bf16; the final norm is
        fused with the TFMambaBlock residual add by the caller.
        """
        B, Lp, D = x_bf16.shape
        L = x_fp32.shape[1]
        if getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True):
            out_fw = self._mamba_fused(self.forward_blocks, x_bf16, fused)
            out_bw = self._mamba_fused(self.backward_blocks, xb_bf16, fused)
        else:
            out_fw = self.forward_blocks(x_bf16)
            out_bw = self.backward_blocks(xb_bf16)
        cat = fused.branch_add_cat(out_fw, out_bw, x_fp32, B, L, Lp)
        return self.output_proj(cat)


class TFMambaBlock(nn.Module):
    def __init__(self, cfg: dict, scan_chunk: int = 64, scan_mode: str = "loop", scan_dtype: torch.dtype = torch.float32):
        super().__init__()
        hid = cfg["model_cfg"]["hid_feature"]
        self.time_mamba = MambaBlock(hid, cfg, scan_chunk, scan_mode, scan_dtype)
        self.freq_mamba = MambaBlock(hid, cfg, scan_chunk, scan_mode, scan_dtype)
        # 0 = off; 1 = pad freq scan; 2 = pad freq + time scan; 3 = pad both to
        # the patched warp kernel's 512-slot chunks (CUDA-only knob).
        # mamba_ssm picks chunk sizes from seqlen at compile time and uses a
        # masked, non-vectorized load path when seqlen % chunk != 0. Padding the
        # sequence to a multiple is exact: the scan is causal, and each branch
        # is padded on its causal-neutral side (trailing zeros for the forward
        # scan; trailing zeros after the flip for the backward scan), so the
        # padded positions never affect the real outputs.
        self.pad_mode = 0

    @staticmethod
    def _chunk_for(L: int, pad_mode: int = 0) -> int:
        for lim, ch in ((128, 128), (256, 256), (512, 512), (1024, 1024)):
            if L <= lim:
                return ch
        # the patched kernel scans long sequences in 512-slot chunks (32 threads
        # x 16 items); the stock kernel uses 2048 (128 x 16)
        return 512 if pad_mode >= 3 else 2048

    def _pad_to(self, L: int) -> int:
        ch = self._chunk_for(L, self.pad_mode)
        return -(-L // ch) * ch

    def _pad(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        L = x.shape[1]
        Lp = self._pad_to(L)
        if Lp == L:
            return x, L
        return torch.nn.functional.pad(x, (0, 0, 0, Lp - L)), L

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, f = x.size()
        xt = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        if self.pad_mode >= 2:
            xt = self.time_mamba(xt, pad_to=self._pad_to(xt.shape[1])) + xt
        else:
            xt = self.time_mamba(xt) + xt
        xf = xt.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        if self.pad_mode >= 1:
            xf = self.freq_mamba(xf, pad_to=self._pad_to(xf.shape[1])) + xf
        else:
            xf = self.freq_mamba(xf) + xf
        return xf.view(b, t, f, c).permute(0, 3, 1, 2)

    @staticmethod
    def _scan_pair(blk, x_bf16, xb_bf16, fused, use_flip, real_len, proj):
        """One MambaBlock's two branch scan outputs: compact out_proj outputs
        (proj: fused scan+out_proj kernel) or raw scan outputs."""
        fn = blk._mamba_scan_pair_proj if proj else blk._mamba_scan_pair
        if use_flip:
            return fn(x_bf16, x_bf16, fused, flip_bw=True, real_len=real_len)
        return fn(x_bf16, xb_bf16, fused)

    def forward_fused(self, s_fp32: torch.Tensor, s_bf16: torch.Tensor,
                      s_flip: torch.Tensor, fused, b: int, t: int, f: int,
                      is_last: bool = False):
        """Fused CUDA path for one block (same math as forward, fused passes).

        s_fp32: [b*f, t, c] fp32 residual stream (FT layout); s_bf16 / s_flip:
        [b*f, pad_t, c] bf16 padded forward / flipped-backward time-branch
        inputs. Returns (z_fp32, z_bf16, z_flip) for the next block (FT layout,
        padded along t), or the TF-layout bf16 block output [b, c, t, f] when
        is_last.
        """
        c = s_fp32.shape[2]
        pad_f = self._pad_to(f) if self.pad_mode >= 1 else f
        pad_t = self._pad_to(t) if self.pad_mode >= 2 else t
        if (getattr(fused, "has_mamba_post", False) and getattr(fused, "use_mamba_post", True)
                and c == 64 and s_fp32.dtype == torch.float32):
            # with the flipped-input read in the pre kernel, the backward
            # branches read y_bf16 reversed, so mamba_post never writes y_flip
            use_flip = getattr(fused, "has_mamba_pre_flip", False)
            # the fused scan+out_proj kernel returns the compact out_proj
            # results (no [B, 256, L] scan output round trip), consumed by
            # mamba_post_proj
            proj = getattr(fused, "has_scan_proj", False) and getattr(fused, "use_scan_proj", True)
            post = fused.mamba_post_proj if proj else fused.mamba_post
            s_fw, s_bw = self._scan_pair(self.time_mamba, s_bf16, s_flip, fused, use_flip, t, proj)
            if s_fw is not None:
                y_fp32, y_bf16, y_flip = post(
                    s_fw, s_bw, s_fp32, self.time_mamba, b, t, f, pad_t, pad_f,
                    True, True, True, not use_flip)
                s_fw, s_bw = self._scan_pair(self.freq_mamba, y_bf16, y_flip, fused, use_flip, f,
                                             proj)
                if s_fw is not None:
                    if is_last:
                        _, y_last, _ = post(
                            s_fw, s_bw, y_fp32.view(b * t, f, c), self.freq_mamba, b, f, t, pad_f, 0,
                            False, False, True, False)
                        return y_last.view(b, t, f, c).permute(0, 3, 1, 2)
                    return post(
                        s_fw, s_bw, y_fp32.view(b * t, f, c), self.freq_mamba, b, f, t, pad_f, pad_t,
                        True, True, True, not use_flip)
                if use_flip:
                    y_flip = self._flip_pad(y_bf16, f, pad_f)
                return self._freq_tail(y_fp32, y_bf16, y_flip, fused, b, t, f, pad_t, is_last)
        out_t = self.time_mamba.forward_fused(s_bf16, s_flip, s_fp32, fused)
        y_fp32, y_bf16, y_flip = fused.norm_residual(
            out_t.view(b * f, t, c), s_fp32,
            self.time_mamba.norm.weight, self.time_mamba.norm.bias,
            self.time_mamba.norm.eps, b, t, f, pad_f,
            True, True, True, True)
        return self._freq_tail(y_fp32, y_bf16, y_flip, fused, b, t, f, pad_t, is_last)

    @staticmethod
    def _flip_pad(y: torch.Tensor, J: int, Lp: int) -> torch.Tensor:
        """Flip the first J rows per batch row and re-pad to Lp (y_flip layout)."""
        yf = torch.flip(y[:, :J], dims=[1])
        if Lp > J:
            yf = torch.nn.functional.pad(yf, (0, 0, 0, Lp - J))
        return yf.contiguous()

    def _freq_tail(self, y_fp32, y_bf16, y_flip, fused, b, t, f, pad_t, is_last):
        c = y_fp32.shape[-1]
        out_f = self.freq_mamba.forward_fused(y_bf16, y_flip, y_fp32.view(b * t, f, c), fused)
        if is_last:
            _, y_last, _ = fused.norm_residual(
                out_f.view(b * t, f, c), y_fp32.view(b * t, f, c),
                self.freq_mamba.norm.weight, self.freq_mamba.norm.bias,
                self.freq_mamba.norm.eps, b, f, t, 0, False, False, True, False)
            return y_last.view(b, t, f, c).permute(0, 3, 1, 2)
        return fused.norm_residual(
            out_f.view(b * t, f, c), y_fp32.view(b * t, f, c),
            self.freq_mamba.norm.weight, self.freq_mamba.norm.bias,
            self.freq_mamba.norm.eps, b, f, t, pad_t,
            True, True, True, True)


# --------------------------------------------------------------------- codec
def _pad2d(k: tuple[int, int], dil: tuple[int, int] = (1, 1)):
    return (int((k[0] * dil[0] - dil[0]) / 2), int((k[1] * dil[1] - dil[1]) / 2))


def _autocast_dtype(device: torch.device):
    """Autocast dtype for `device`, or None when autocast is off."""
    try:
        if torch.is_autocast_enabled(device.type):
            return torch.get_autocast_dtype(device.type)
    except TypeError:  # torch < 2.4 has no device_type argument
        if device.type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
        if device.type == "cpu" and torch.is_autocast_cpu_enabled():
            return torch.get_autocast_cpu_dtype()
    return None


class InstanceNorm2d(nn.Module):
    """InstanceNorm2d (affine) that keeps the input's memory format.

    `nn.InstanceNorm2d` returns contiguous NCHW, which drops channels_last on
    the conv stacks, and under autocast it runs a cast -> batch-norm -> cast
    chain. Here the tensor is viewed so the per-(N, C) reduction runs along a
    contiguous dim (channels_last -> [N, H*W, C], NCHW -> [N, C, H*W]);
    mean/var are computed in fp32 and the affine transform is one addcmul in
    the input dtype. The result keeps the input's layout, so the conv stacks
    stay channels_last end to end.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            return F.instance_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        N, C, H, W = x.shape
        cl = x.is_contiguous(memory_format=torch.channels_last) and C > 1
        if cl:
            x2 = x.permute(0, 2, 3, 1).reshape(N, H * W, C)
            dim = 1
        elif x.is_contiguous():
            x2 = x.reshape(N, C, H * W)
            dim = 2
        else:
            return F.instance_norm(x, None, None, self.weight, self.bias, True, 0.0, self.eps)
        var, mean = torch.var_mean(x2.float(), dim=dim, unbiased=False)
        scale = torch.rsqrt(var + self.eps)
        bias = -mean * scale
        if self.weight is not None:
            w = self.weight.float()
            scale = scale * w
            bias = bias * w + self.bias.float()
        if cl:
            scale, bias = scale.unsqueeze(1), bias.unsqueeze(1)
        else:
            scale, bias = scale.unsqueeze(2), bias.unsqueeze(2)
        y = torch.addcmul(bias.to(x.dtype), x2, scale.to(x.dtype))
        if cl:
            return y.view(N, H, W, C).permute(0, 3, 1, 2)
        return y.view(N, C, H, W)


class _NormConv2d(nn.Conv2d):
    """Conv2d whose bias add is skipped: the following InstanceNorm2d cancels it.

    InstanceNorm2d subtracts the per-(N, C) mean over H*W, so a per-channel
    constant bias added before it does not change the normalized output.
    Passing bias=None to the conv skips PyTorch's separate bias-add kernel
    over the full conv output; the `bias` parameter stays for checkpoint
    compatibility.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._conv_forward(x, self.weight, None)


def _norm_prelu(seq, x: torch.Tensor, fused) -> torch.Tensor:
    """Run a [conv, InstanceNorm2d, PReLU] stack, fusing norm+PReLU when usable."""
    conv, norm, prelu = seq[0], seq[1], seq[2]
    if (fused is not None and isinstance(conv, SPConvTranspose2d)
            and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last)):
        # The sub-pixel interleave alternates r conv channels along W, so the
        # conv bias is not cancelled by the norm: skip the conv's bias add and
        # fold it into the fused norm kernel.
        c = conv.forward_nobias(x)
        return fused.norm_prelu(c, norm.weight, norm.bias, prelu.weight, norm.eps,
                                conv.conv.bias.view(conv.r, -1), conv.r)
    c = conv(x)
    if fused is not None and c.dtype == torch.bfloat16 and c.is_contiguous(memory_format=torch.channels_last):
        return fused.norm_prelu(c, norm.weight, norm.bias, prelu.weight, norm.eps)
    return prelu(norm(c))


class SPConvTranspose2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size, r: int = 1):
        super().__init__()
        self.out_channels = out_ch
        # Upstream pads the width by 1 on each side and then runs a (1, 3)
        # conv; conv padding=(0, 1) is the same zero-padded conv without the
        # separate pad copy (and keeps channels_last on the conv input). Only
        # width 3 matches upstream: width 1 would be W+2 upstream vs W here.
        if kernel_size[1] != 3:
            raise ValueError(
                f"SPConvTranspose2d matches upstream padding only for kernel width 3; got {kernel_size[1]}")
        pad = (0, 1)
        # Keep the bias here: the sub-pixel interleave alternates r conv
        # channels along W, so the following InstanceNorm2d does not cancel it.
        self.conv = nn.Conv2d(in_ch, out_ch * r, kernel_size=kernel_size, stride=(1, 1), padding=pad)
        self.r = r

    def _reshape(self, out: torch.Tensor) -> torch.Tensor:
        bs, nch, H, W = out.shape
        # reshape (not view): works with channels_last tensors too
        out = out.reshape(bs, self.r, nch // self.r, H, W)
        # No .contiguous(): for a channels_last conv output the permuted view is
        # already channels_last [B, C, H, W*r] (the sub-pixel interleave is a
        # pure re-stride), so reshape returns a view instead of copying to NCHW.
        return out.permute(0, 2, 3, 4, 1).reshape(bs, nch // self.r, H, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._reshape(self.conv(x))

    def forward_nobias(self, x: torch.Tensor) -> torch.Tensor:
        out = F.conv2d(x, self.conv.weight, None, self.conv.stride, self.conv.padding,
                       self.conv.dilation, self.conv.groups)
        return self._reshape(out)


class DenseBlock(nn.Module):
    def __init__(self, cfg: dict, kernel_size=(3, 3), depth: int = 4):
        super().__init__()
        hid = cfg["model_cfg"]["hid_feature"]
        self.depth = depth
        self.fused = None
        self.dense_block = nn.ModuleList()
        for i in range(depth):
            dil = 2 ** i
            self.dense_block.append(nn.Sequential(
                _NormConv2d(hid * (i + 1), hid, kernel_size, dilation=(dil, 1),
                            padding=_pad2d(kernel_size, (dil, 1))),
                InstanceNorm2d(hid, affine=True),
                nn.PReLU(hid),
            ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fused = self.fused
        if fused is not None and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last):
            skip = x
            for i in range(self.depth):
                conv, norm, prelu = self.dense_block[i][0], self.dense_block[i][1], self.dense_block[i][2]
                c = conv(skip)
                if i < self.depth - 1:
                    skip = fused.norm_prelu_cat(c, skip, norm.weight, norm.bias, prelu.weight, norm.eps)
                else:
                    x = fused.norm_prelu(c, norm.weight, norm.bias, prelu.weight, norm.eps)
            return x
        skip = x
        for i in range(self.depth):
            x = self.dense_block[i](skip)
            # The last concat is dead (the loop returns x), so skip it.
            if i < self.depth - 1:
                skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        hid = cfg["model_cfg"]["hid_feature"]
        self.fused = None
        self.dense_conv_1 = nn.Sequential(
            _NormConv2d(cfg["model_cfg"]["input_channel"], hid, (1, 1)),
            InstanceNorm2d(hid, affine=True), nn.PReLU(hid))
        self.dense_block = DenseBlock(cfg, depth=4)
        self.dense_conv_2 = nn.Sequential(
            _NormConv2d(hid, hid, (1, 3), stride=(4, 2)),
            InstanceNorm2d(hid, affine=True), nn.PReLU(hid))

    def set_fused(self, fused) -> None:
        self.fused = fused
        self.dense_block.fused = fused

    def forward(self, x):
        x = _norm_prelu(self.dense_conv_1, x, self.fused)
        x = self.dense_block(x)
        return _norm_prelu(self.dense_conv_2, x, self.fused)


class _DecoderBase(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        hid = cfg["model_cfg"]["hid_feature"]
        self.fused = None
        self.dense_block = DenseBlock(cfg, depth=4)
        self.up_conv1 = nn.Sequential(
            SPConvTranspose2d(hid, hid, (1, 3), 2),
            InstanceNorm2d(hid, affine=True), nn.PReLU(hid))
        self.up_conv2 = nn.Sequential(
            SPConvTranspose2d(hid, hid, (1, 3), 4),
            InstanceNorm2d(hid, affine=True), nn.PReLU(hid))

    def set_fused(self, fused) -> None:
        self.fused = fused
        self.dense_block.fused = fused

    def _up(self, x):
        # Under autocast the convs cast to the autocast dtype anyway; casting
        # the decoder input once keeps the DenseBlock skip/cat tensors in that
        # dtype instead of promoting them to fp32 (same conv inputs, half the
        # cat traffic).
        dt = _autocast_dtype(x.device)
        if dt is not None and x.dtype != dt:
            x = x.to(dt)
        cl = x.is_contiguous(memory_format=torch.channels_last) and x.shape[1] > 1
        x = self.dense_block(x)
        x = _norm_prelu(self.up_conv1, x, self.fused)
        x = x.permute(0, 1, 3, 2)
        if cl:
            # Keep channels_last across the H/W swap so up_conv2's conv output
            # stays channels_last and the sub-pixel reshape is a view.
            x = x.contiguous(memory_format=torch.channels_last)
        # Keep the [B, C, F', T'] layout (no permute back): the final 1x1 convs
        # then run on contiguous/channels_last input, and SEMamba slices
        # [:F, :T] directly.
        return x


class MagDecoder(_DecoderBase):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        hid = cfg["model_cfg"]["hid_feature"]
        self.final_conv = nn.Conv2d(hid, cfg["model_cfg"]["output_channel"], (1, 1))

    def forward(self, x):
        x = self._up(x)
        fused = self.fused
        if fused is not None and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last):
            conv, norm, prelu = self.up_conv2[0], self.up_conv2[1], self.up_conv2[2]
            c = conv.forward_nobias(x)
            return fused.norm_prelu_conv(c, norm.weight, norm.bias, prelu.weight, norm.eps,
                                         conv.conv.bias.view(conv.r, -1), conv.r,
                                         self.final_conv.weight, self.final_conv.bias)
        return self.final_conv(self.up_conv2(x))


class PhaseDecoder(_DecoderBase):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        hid = cfg["model_cfg"]["hid_feature"]
        oc = cfg["model_cfg"]["output_channel"]
        self.phase_conv_r = nn.Conv2d(hid, oc, (1, 1))
        self.phase_conv_i = nn.Conv2d(hid, oc, (1, 1))

    def forward(self, x):
        x = self._up(x)
        fused = self.fused
        if fused is not None and x.dtype == torch.bfloat16 and x.is_contiguous(memory_format=torch.channels_last):
            conv, norm, prelu = self.up_conv2[0], self.up_conv2[1], self.up_conv2[2]
            c = conv.forward_nobias(x)
            return fused.norm_prelu_phase(c, norm.weight, norm.bias, prelu.weight, norm.eps,
                                          conv.conv.bias.view(conv.r, -1), conv.r,
                                          self.phase_conv_r.weight, self.phase_conv_r.bias,
                                          self.phase_conv_i.weight, self.phase_conv_i.bias)
        x = self.up_conv2(x)
        return torch.atan2(self.phase_conv_i(x), self.phase_conv_r(x))


class SEMamba(nn.Module):
    """Upstream SEMamba.forward signature: (mag [B,F,T], pha [B,F,T]) ->
    (denoised_mag, denoised_pha, denoised_com) in compressed-mag domain."""

    def __init__(self, cfg: dict, scan_chunk: int = 64, scan_mode: str = "loop", scan_dtype: torch.dtype = torch.float32):
        super().__init__()
        self.cfg = cfg
        n = cfg["model_cfg"]["num_tfmamba"]
        self.dense_encoder = DenseEncoder(cfg)
        self.TSMamba = nn.ModuleList([TFMambaBlock(cfg, scan_chunk, scan_mode, scan_dtype) for _ in range(n)])
        self.mask_decoder = MagDecoder(cfg)
        self.phase_decoder = PhaseDecoder(cfg)

    def forward(self, noisy_mag: torch.Tensor, noisy_pha: torch.Tensor, fused=None):
        x = torch.stack([noisy_mag, noisy_pha], dim=1)  # [B,2,F,T]
        x = x.permute(0, 1, 3, 2)                       # [B,2,T,F]
        B, C, T, F = x.shape
        zeros = torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-1)
        zeros = torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-2)
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)  # cuDNN faster for the conv stages
        x = self.dense_encoder(x)
        if fused is not None and x.is_cuda and x.dtype == torch.bfloat16:
            x = self._forward_fused(x, fused)
        else:
            for block in self.TSMamba:
                x = block(x)
        mag = self.mask_decoder(x).squeeze(1)           # [B,Fout,Tout]
        pha = self.phase_decoder(x).squeeze(1)
        mag = mag[:, :F, :T]                            # [B,F,T]
        pha = pha[:, :F, :T]
        com = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], dim=-1)
        return mag, pha, com

    def _forward_fused(self, x: torch.Tensor, fused) -> torch.Tensor:
        """Run all TFMambaBlocks through the fused LayerNorm+residual kernels."""
        b, c, t, f = x.shape
        x = x.contiguous(memory_format=torch.channels_last)
        blk0 = self.TSMamba[0]
        pad_t = blk0._pad_to(t) if blk0.pad_mode >= 2 else t
        s_fp32, s_bf16, s_flip = fused.prep_input(x, t, f, pad_t)
        n = len(self.TSMamba)
        for i, blk in enumerate(self.TSMamba):
            res = blk.forward_fused(s_fp32, s_bf16, s_flip, fused, b, t, f, is_last=(i == n - 1))
            if i == n - 1:
                return res
            s_fp32, s_bf16, s_flip = res
            s_fp32 = s_fp32.view(b * f, t, c)
        return res
