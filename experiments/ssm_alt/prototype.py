"""Alternative SSM scan-path formulations for RE-USE (experiment prototype).

Drop-in replacements for ``MambaBlock.forward_fused`` on the shipped bf16 CUDA
path (production code is untouched; ``patch_model`` swaps the bound methods on
a loaded ``SEMamba``). Four modes were evaluated:

1. ``dual``: run the independent forward and backward Mamba branches on two
   CUDA streams. Same math and same kernels as production. Result: no speedup
   (0.891 s vs 0.890 s on the 30 s window benchmark) -- both branches are
   already saturating the same resource, so co-scheduling does not overlap.

2. ``fold`` / ``fold_dual``: fold the per-branch ``out_proj`` (D_inner -> D),
   the block's ``output_proj`` (2D -> D) and the residual add into one GEMM
   path. With W_out = [W_out_fw | W_out_bw] and out_fw = W_fw @ out_z_fw,
   out_bw = W_bw @ out_z_bw:

       y = W_out_fw @ W_fw @ out_z_fw + W_out_bw @ W_bw @ out_z_bw
           + (W_out_fw + W_out_bw) @ residual + b_out

   The composed weights are precomputed in fp32 and cast to bf16 once.
   Result: slower (0.928 s / 1.108 s) and a quality regression vs fp32
   (44.41 vs 44.90 dB clean30, 42.87 vs 43.94 dB stereo) -- negative result.

3. ``cl`` (recommended): channel-last sequential loop scan. ``mamba_pre_cl``
   writes conv_out/z in [B, L, 256] layout and ``fwd_dt_cl`` runs one thread
   per dim with the 16 states in registers, looping over L sequentially
   (``#pragma unroll 2``). The scan is ~2.0 ms vs 2.1-2.2 ms for the shipped
   warp kernel at padded shapes and 1.93-1.98 ms vs 6.3-6.5 ms at unpadded
   shapes (the shipped kernel pads to a multiple of 128). The rest of the
   block (out_proj, branch_add_cat, output_proj) stays production.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _branch_out_z(fw, x: torch.Tensor, fused):
    """Run one Mamba branch up to the raw scan output (before out_proj).

    Mirrors ``MambaBlock._mamba_fused`` but returns ``out_z`` [B, d_inner, Lp]
    instead of applying ``out_proj``. Returns None when the shipped fused path
    does not apply (caller falls back to the production method).
    """
    if os.environ.get("REUSE_FUSED_SCAN", "1") == "0":
        return None
    if not (getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True)):
        return None
    if not (x.is_contiguous() and x.dtype == torch.bfloat16):
        return None
    in_proj = getattr(fw, "in_proj", None)
    conv1d = getattr(fw, "conv1d", None)
    if not (fw.d_inner == 256 and fw.d_state == 16 and fw.dt_rank == 4
            and getattr(fw, "d_conv", None) == 4
            and in_proj is not None and getattr(in_proj, "bias", None) is None
            and conv1d is not None and getattr(conv1d, "bias", None) is not None):
        return None
    from mamba_ssm.ops import selective_scan_interface as ssi
    scan = ssi.selective_scan_cuda
    if not hasattr(scan, "fwd_dt"):
        return None
    B, L, _ = x.shape
    conv_out, z, x_dbl = fused.mamba_pre(
        x, fw.in_proj.weight, fw.conv1d.weight.view(fw.d_inner, fw.d_conv),
        fw.conv1d.bias, fw.x_proj.weight, B, L)
    A, Dv, dt_bias, dt_w = fused.scan_params(fw)
    out_z = scan.fwd_dt(
        conv_out, x_dbl[:, :4], dt_w, A,
        x_dbl[:, 4:20].unsqueeze(1), x_dbl[:, 20:36].unsqueeze(1),
        Dv, z, dt_bias, True)[0]
    return out_z


def fold_weights(block, dtype=torch.bfloat16):
    """Precompute the folded output-projection weights for one MambaBlock.

    Returns a dict of tensors on the block's device:
      w_fw  [D, D_inner]  W_out[:, :D] @ W_fw
      w_bw  [D, D_inner]  W_out[:, D:] @ W_bw
      w_res [D, D]        W_out[:, :D] + W_out[:, D:]
      bias  [D]           output_proj.bias
    """
    w_out = block.output_proj.weight.detach().float()
    b_out = block.output_proj.bias.detach().float()
    w_fw = block.forward_blocks.out_proj.weight.detach().float()
    w_bw = block.backward_blocks.out_proj.weight.detach().float()
    D = w_out.shape[0]
    w_fw_comp = w_out[:, :D] @ w_fw
    w_bw_comp = w_out[:, D:] @ w_bw
    w_res = w_out[:, :D] + w_out[:, D:]
    dev = block.output_proj.weight.device
    return {
        "w_fw": w_fw_comp.to(device=dev, dtype=dtype).contiguous(),
        "w_bw": w_bw_comp.to(device=dev, dtype=dtype).contiguous(),
        "w_res": w_res.to(device=dev, dtype=dtype).contiguous(),
        "bias": b_out.to(device=dev, dtype=dtype).contiguous(),
        "fp32": {"w_fw": w_fw_comp, "w_bw": w_bw_comp, "w_res": w_res, "bias": b_out},
    }


def _folded_gemm(out_z_fw, out_z_bw, residual, fw, L):
    """Folded output projection for one MambaBlock.

    out_z_fw / out_z_bw: [B, D_inner, Lp] bf16 raw scan outputs (bw in scan
    order). residual: [B, L, D] fp32. Returns [B, L, D] bf16.
    """
    B = out_z_fw.shape[0]
    zf = out_z_fw[:, :, :L].transpose(1, 2)  # [B, L, D_inner] strided view
    zb = out_z_bw[:, :, :L].transpose(1, 2)
    w_fw = fw["w_fw"].t().unsqueeze(0).expand(B, -1, -1)
    w_bw = fw["w_bw"].t().unsqueeze(0).expand(B, -1, -1)
    y = torch.bmm(zf, w_fw)  # [B, L, D] bf16, fp32 accumulate
    y_bw = torch.bmm(zb, w_bw).flip(1)
    y.add_(y_bw)
    y2 = y.reshape(-1, y.shape[-1])
    y2.addmm_(residual.to(torch.bfloat16).reshape(-1, residual.shape[-1]), fw["w_res"].t())
    y2.add_(fw["bias"])
    return y


_alt_ext = None


def _load_alt_ext():
    """Load the channel-last loop-scan extensions.

    Two modules built with the same flags as the shipped kernels they replace:
    reuse_ssm_alt_pre.so (mamba_pre_cl, no --use_fast_math, matching
    reuse_fused_ln.so) and reuse_ssm_alt_scan.so (fwd_dt_cl, --use_fast_math,
    matching the shipped scan extension). A legacy single-module
    reuse_ssm_alt.so is still accepted.
    """
    global _alt_ext
    if _alt_ext is not None:
        return _alt_ext
    import importlib.util
    import types

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    d = os.environ.get("REUSE_SSM_ALT_DIR", "/kernel/ssmalt")
    pre_p = os.path.join(d, "reuse_ssm_alt_pre.so")
    scan_p = os.path.join(d, "reuse_ssm_alt_scan.so")
    if os.path.isfile(pre_p) and os.path.isfile(scan_p):
        pre = load("reuse_ssm_alt_pre", pre_p)
        scan = load("reuse_ssm_alt_scan", scan_p)
        _alt_ext = types.SimpleNamespace(mamba_pre_cl=pre.mamba_pre_cl, fwd_dt_cl=scan.fwd_dt_cl)
        return _alt_ext
    path = os.environ.get("REUSE_SSM_ALT_SO", "/kernel/ssmalt/reuse_ssm_alt.so")
    if os.path.isfile(path):
        _alt_ext = load("reuse_ssm_alt", path)
        return _alt_ext
    return None


def _branch_out_z_cl(fw, x: torch.Tensor, fused, alt):
    """Channel-last branch: mamba_pre_cl + sequential loop scan fwd_dt_cl.

    Returns out_z [B, Lp, d_inner] bf16 (time-major), or None if unsupported.
    """
    if alt is None or os.environ.get("REUSE_FUSED_SCAN", "1") == "0":
        return None
    if not (getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True)):
        return None
    if not (x.is_contiguous() and x.dtype == torch.bfloat16):
        return None
    in_proj = getattr(fw, "in_proj", None)
    conv1d = getattr(fw, "conv1d", None)
    if not (fw.d_inner == 256 and fw.d_state == 16 and fw.dt_rank == 4
            and getattr(fw, "d_conv", None) == 4
            and in_proj is not None and getattr(in_proj, "bias", None) is None
            and conv1d is not None and getattr(conv1d, "bias", None) is not None):
        return None
    B, L, _ = x.shape
    bf16 = getattr(fused, "_bf16", None)
    in_w = bf16(fw.in_proj.weight) if bf16 is not None else fw.in_proj.weight.to(torch.bfloat16).contiguous()
    xp_w = bf16(fw.x_proj.weight) if bf16 is not None else fw.x_proj.weight.to(torch.bfloat16).contiguous()
    conv_out, z, x_dbl = alt.mamba_pre_cl(
        x, in_w, fw.conv1d.weight.view(fw.d_inner, fw.d_conv),
        fw.conv1d.bias, xp_w, B, L)
    A, Dv, dt_bias, dt_w = fused.scan_params(fw)
    return alt.fwd_dt_cl(conv_out, x_dbl, dt_w, A, Dv, z, dt_bias, True)


_streams: dict = {}


def _get_streams(device):
    key = str(device)
    s = _streams.get(key)
    if s is None:
        s = (torch.cuda.Stream(device=device), torch.cuda.Stream(device=device))
        _streams[key] = s
    return s


def _run_dual(fn_fw, fn_bw, device):
    """Run two branch callables on separate streams; returns (out_fw, out_bw)."""
    s1, s2 = _get_streams(device)
    cur = torch.cuda.current_stream()
    s1.wait_stream(cur)
    s2.wait_stream(cur)
    with torch.cuda.stream(s1):
        out_fw = fn_fw()
    with torch.cuda.stream(s2):
        out_bw = fn_bw()
    cur.wait_stream(s1)
    cur.wait_stream(s2)
    if isinstance(out_fw, torch.Tensor):
        out_fw.record_stream(cur)
    if isinstance(out_bw, torch.Tensor):
        out_bw.record_stream(cur)
    return out_fw, out_bw


def _make_forward(mode: str, orig):
    """Build a replacement for MambaBlock.forward_fused for one mode."""
    dual = mode in ("dual", "fold_dual")
    fold = mode in ("fold", "fold_dual")
    cl = mode == "cl"

    def forward_fused(self, x_bf16, xb_bf16, x_fp32, fused):
        if cl:
            alt = _load_alt_ext()
            if alt is None:
                return orig(self, x_bf16, xb_bf16, x_fp32, fused)
            B, Lp, D = x_bf16.shape
            L = x_fp32.shape[1]
            out_z_fw = _branch_out_z_cl(self.forward_blocks, x_bf16, fused, alt)
            out_z_bw = _branch_out_z_cl(self.backward_blocks, xb_bf16, fused, alt)
            if out_z_fw is None or out_z_bw is None:
                return orig(self, x_bf16, xb_bf16, x_fp32, fused)
            out_fw = F.linear(out_z_fw, self.forward_blocks.out_proj.weight,
                              self.forward_blocks.out_proj.bias)
            out_bw = F.linear(out_z_bw, self.backward_blocks.out_proj.weight,
                              self.backward_blocks.out_proj.bias)
            cat = fused.branch_add_cat(out_fw, out_bw, x_fp32, B, L, Lp)
            return self.output_proj(cat)
        if not fold:
            # production math, optionally on two streams
            if not dual:
                return orig(self, x_bf16, xb_bf16, x_fp32, fused)
            B, Lp, D = x_bf16.shape
            L = x_fp32.shape[1]
            if not (getattr(fused, "has_mamba_pre", False) and getattr(fused, "use_mamba_pre", True)):
                return orig(self, x_bf16, xb_bf16, x_fp32, fused)
            out_fw, out_bw = _run_dual(
                lambda: self._mamba_fused(self.forward_blocks, x_bf16, fused),
                lambda: self._mamba_fused(self.backward_blocks, xb_bf16, fused),
                x_bf16.device)
            cat = fused.branch_add_cat(out_fw, out_bw, x_fp32, B, L, Lp)
            return self.output_proj(cat)

        B, Lp, D = x_bf16.shape
        L = x_fp32.shape[1]
        fw = getattr(self, "_fold_w", None)
        if fw is None:
            fw = fold_weights(self)
            self._fold_w = fw
        def fn_fw():
            return _branch_out_z(self.forward_blocks, x_bf16, fused)
        def fn_bw():
            return _branch_out_z(self.backward_blocks, xb_bf16, fused)
        if dual:
            out_z_fw, out_z_bw = _run_dual(fn_fw, fn_bw, x_bf16.device)
        else:
            out_z_fw = fn_fw()
            out_z_bw = fn_bw()
        if out_z_fw is None or out_z_bw is None:
            return orig(self, x_bf16, xb_bf16, x_fp32, fused)
        y = _folded_gemm(out_z_fw, out_z_bw, x_fp32, fw, L)
        return y.reshape(B * L, D)

    return forward_fused


def patch_model(model, mode: str = "cl"):
    """Patch every TFMambaBlock's time/freq MambaBlock forward_fused.

    mode: "cl" | "dual" | "fold" | "fold_dual".
    Returns the list of patched modules (for unpatch_model).
    """
    from reuse_core.pytorch_model import MambaBlock
    orig = MambaBlock.forward_fused
    fn = _make_forward(mode, orig)
    patched = []
    for blk in model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            if getattr(mb, "_ssm_alt_orig", None) is None:
                mb._ssm_alt_orig = orig
            mb.forward_fused = fn.__get__(mb, type(mb))
            patched.append(mb)
    return patched


def unpatch_model(model):
    for blk in model.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            orig = getattr(mb, "_ssm_alt_orig", None)
            if orig is not None:
                mb.forward_fused = orig.__get__(mb, type(mb))
                del mb._ssm_alt_orig
