#!/usr/bin/env python3
"""GPU benchmark for the fused InstanceNorm2d+PReLU(+cat) conv-stack kernels.

Compares three variants of the encoder/decoder conv stack on one 30 s /
48 kHz bf16 window (shipped config: patched scan + pad_mode=3 + fused LN):

  base   the pre-change conv stack (bias adds, pad+conv SP, dead last cat,
         stock InstanceNorm2d/PReLU/cat)
  torch  the new torch path without the fused kernel (bias dropped on convs
         followed by InstanceNorm2d, conv padding in SPConvTranspose2d,
         channels_last across the decoder permute, dead last cat removed)
  fused  torch + the fused norm+PReLU(+cat) CUDA kernels

`ab` runs them interleaved (median of N), scores each bf16 output against the
fp32 reference and against base, and times the encoder/decoders separately.
`profile` adds a torch.profiler op-level breakdown of the fused path.
`kernel_checks` compares the extension against the pure-torch reference.
"""
from __future__ import annotations

import importlib.util
import io
import json
import statistics
import time
import types
import wave

import numpy as np
import torch
import torch.nn.functional as F

SR = 48000


def decode_wav(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"expected 16-bit mono wav, got {w.getsampwidth() * 8}-bit {w.getnchannels()}ch")
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return data


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    ref = np.asarray(ref, np.float64).ravel()
    cand = np.asarray(cand, np.float64).ravel()
    n = min(len(ref), len(cand))
    if n == 0:
        return -120.0
    ref, cand = ref[:n], cand[:n]
    alpha = float(np.dot(cand, ref)) / max(float(np.dot(ref, ref)), 1e-12)
    target = alpha * ref
    err = cand - target
    return float(10 * np.log10(max(np.sum(target ** 2), 1e-12) / max(np.sum(err ** 2), 1e-12)))


def _sync() -> None:
    torch.cuda.synchronize()


def time_cuda(fn, n: int = 5, warmup: int = 2) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(n):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        _sync()
        ts.append(s.elapsed_time(e))
    return round(float(statistics.median(ts)), 3)


def _encoder_input(mag, pha):
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, F_ = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, F_ + 2, device=x.device, dtype=x.dtype)], dim=-2)
    return x.to(memory_format=torch.channels_last)


def _fmt(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).split(".")[-1],
        "cl": bool(t.is_contiguous(memory_format=torch.channels_last)),
        "contig": bool(t.is_contiguous()),
        "stride": list(t.stride()),
    }


def revert_conv_stack(model) -> None:
    """Restore the pre-change conv stack (main 7bc48ff2) on a new model."""
    from reuse_core import pytorch_model as pm

    def old_sp_forward(self, x):
        x = F.pad(x, (1, 1, 0, 0))
        out = F.conv2d(x, self.conv.weight, self.conv.bias, stride=(1, 1), padding=0)
        bs, nch, H, W = out.shape
        out = out.reshape(bs, self.r, nch // self.r, H, W)
        return out.permute(0, 2, 3, 4, 1).contiguous().reshape(bs, nch // self.r, H, -1)

    def old_dense_forward(self, x):
        skip = x
        for i in range(self.depth):
            x = self.dense_block[i](skip)
            skip = torch.cat([x, skip], dim=1)
        return x

    def old_enc_forward(self, x):
        x = self.dense_conv_1(x)
        x = self.dense_block(x)
        return self.dense_conv_2(x)

    def old_up(self, x):
        dt = pm._autocast_dtype(x.device)
        if dt is not None and x.dtype != dt:
            x = x.to(dt)
        x = self.dense_block(x)
        x = self.up_conv1(x)
        return self.up_conv2(x.permute(0, 1, 3, 2))

    def old_mag_forward(self, x):
        return self.final_conv(self._up(x))

    def old_phase_forward(self, x):
        x = self._up(x)
        return torch.atan2(self.phase_conv_i(x), self.phase_conv_r(x))

    for mod in model.modules():
        if isinstance(mod, pm._NormConv2d):
            mod.forward = types.MethodType(torch.nn.Conv2d.forward, mod)
        elif isinstance(mod, pm.SPConvTranspose2d):
            mod.forward = types.MethodType(old_sp_forward, mod)
        elif isinstance(mod, pm.DenseBlock):
            mod.fused = None
            mod.forward = types.MethodType(old_dense_forward, mod)
    model.dense_encoder.fused = None
    model.dense_encoder.forward = types.MethodType(old_enc_forward, model.dense_encoder)
    model.mask_decoder.fused = None
    model.mask_decoder._up = types.MethodType(old_up, model.mask_decoder)
    model.mask_decoder.forward = types.MethodType(old_mag_forward, model.mask_decoder)
    model.phase_decoder.fused = None
    model.phase_decoder._up = types.MethodType(old_up, model.phase_decoder)
    model.phase_decoder.forward = types.MethodType(old_phase_forward, model.phase_decoder)


def build_enh(variant: str, amp: str = "bf16", pad_mode: int = 3):
    from server_cuda import CudaEnhancer

    enh = CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=pad_mode)
    if variant == "base":
        revert_conv_stack(enh.model)
    elif variant == "torch":
        for mod in (enh.model.dense_encoder, enh.model.mask_decoder, enh.model.phase_decoder):
            mod.set_fused(None)
    elif variant == "fused":
        pass
    else:
        raise ValueError(variant)
    return enh


def kernel_checks() -> dict:
    """Extension vs pure-torch reference on random channels_last bf16 tensors."""
    from reuse_core.fused_conv import CudaFusedConv, TorchFusedConv

    spec = importlib.util.spec_from_file_location("reuse_fused_conv", "/kernel/ship/reuse_fused_conv.so")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    cuda_ref, torch_ref = CudaFusedConv(ext), TorchFusedConv()
    out = {}
    for C, S, shape in ((64, 64, (2, 13, 17)), (64, 192, (1, 9, 11)), (8, 8, (2, 5, 7)), (8, 24, (1, 4, 6))):
        torch.manual_seed(C * 100 + S)
        B, H, W = shape
        x = (torch.randn(B, C, H, W, device="cuda") * 2.0).to(torch.bfloat16).to(memory_format=torch.channels_last)
        skip = torch.randn(B, S, H, W, device="cuda").to(torch.bfloat16).to(memory_format=torch.channels_last)
        w = torch.randn(C, device="cuda") * 0.5 + 1.0
        b = torch.randn(C, device="cuda") * 0.2
        pw = torch.randn(C, device="cuda") * 0.3 + 0.25
        eps = 1e-5
        yc = cuda_ref.norm_prelu(x, w, b, pw, eps)
        yr = torch_ref.norm_prelu(x, w, b, pw, eps)
        yc2 = cuda_ref.norm_prelu(x, w, b, pw, eps)
        cc = cuda_ref.norm_prelu_cat(x, skip, w, b, pw, eps)
        cr = torch_ref.norm_prelu_cat(x, skip, w, b, pw, eps)
        r = 4
        bmap = torch.randn(r, C, device="cuda")
        yb = cuda_ref.norm_prelu(x, w, b, pw, eps, bmap, r)
        ybr = torch_ref.norm_prelu(x, w, b, pw, eps, bmap, r)
        cw = torch.randn(1, C, 1, 1, device="cuda")
        cb = torch.randn(1, device="cuda")
        yconv = cuda_ref.norm_prelu_conv(x, w, b, pw, eps, bmap, r, cw, cb)
        yconvr = torch_ref.norm_prelu_conv(x, w, b, pw, eps, bmap, r, cw, cb)
        wr, br = torch.randn(1, C, 1, 1, device="cuda"), torch.randn(1, device="cuda")
        wi, bi = torch.randn(1, C, 1, 1, device="cuda"), torch.randn(1, device="cuda")
        yph = cuda_ref.norm_prelu_phase(x, w, b, pw, eps, bmap, r, wr, br, wi, bi)
        yphr = torch_ref.norm_prelu_phase(x, w, b, pw, eps, bmap, r, wr, br, wi, bi)
        out[f"C{C}_S{S}_{B}x{H}x{W}"] = {
            "norm_max_abs": float((yc.float() - yr.float()).abs().max()),
            "norm_bitwise_deterministic": bool(torch.equal(yc, yc2)),
            "norm_cl": bool(yc.is_contiguous(memory_format=torch.channels_last)),
            "cat_max_abs": float((cc.float() - cr.float()).abs().max()),
            "cat_skip_exact": bool(torch.equal(cc[:, C:], skip)),
            "cat_cl": bool(cc.is_contiguous(memory_format=torch.channels_last)),
            "bias_map_max_abs": float((yb.float() - ybr.float()).abs().max()),
            "conv_max_abs": float((yconv.float() - yconvr.float()).abs().max()),
            "conv_shape": list(yconv.shape),
            "phase_cos_max_abs": float((torch.cos(yph.float()) - torch.cos(yphr.float())).abs().max()),
            "phase_shape": list(yph.shape),
        }
    return out


def stock_rounding_check() -> dict:
    """Extension vs stock CUDA bf16 conv rounding with real fp32 checkpoint weights.

    Stock CUDA conv2d under autocast = cuDNN conv output rounded to bf16, then
    the bf16 bias added in a separate add_ (fp32 opmath, one more bf16
    rounding). The fused kernels reproduce that double rounding.
    """
    from safetensors.torch import load_file
    from reuse_core.fused_conv import CudaFusedConv, TorchFusedConv

    spec = importlib.util.spec_from_file_location("reuse_fused_conv", "/kernel/ship/reuse_fused_conv.so")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    cuda_ref, torch_ref = CudaFusedConv(ext), TorchFusedConv()
    sd = load_file("/root/weights/model.safetensors")
    out = {}

    def reshape(o, r):
        bs, nch, H, W = o.shape
        return o.reshape(bs, r, nch // r, H, W).permute(0, 2, 3, 4, 1).reshape(bs, nch // r, H, -1)

    key = "mask_decoder.up_conv2.0.conv"
    w, b = sd[key + ".weight"].cuda(), sd[key + ".bias"].cuda()
    torch.manual_seed(0)
    x = (torch.randn(1, 64, 20, 30, device="cuda") * 2.0).to(torch.bfloat16).to(memory_format=torch.channels_last)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        conv_bias = F.conv2d(x, w, b, padding=(0, 1))
        conv_nb = F.conv2d(x, w, None, padding=(0, 1))
    r, C = 4, 64
    stock_conv = reshape(conv_bias, r)
    nb = reshape(conv_nb, r)
    bmap = b.view(r, C)
    add = bmap.to(torch.bfloat16).float()[torch.arange(stock_conv.shape[-1]) % r].t().reshape(1, C, 1, -1)
    stock_from_nb = (nb.float() + add).to(torch.bfloat16)
    norm_w = torch.randn(C, device="cuda") * 0.5 + 1.0
    norm_b = torch.randn(C, device="cuda") * 0.2
    prelu_w = torch.randn(C, device="cuda") * 0.3 + 0.25
    eps = 1e-5
    ref = torch_ref.norm_prelu(stock_from_nb, norm_w, norm_b, prelu_w, eps)
    y = cuda_ref.norm_prelu(nb, norm_w, norm_b, prelu_w, eps, bmap, r)
    out["sp_conv_bias"] = {
        "stock_conv_vs_double_round": float((stock_conv.float() - stock_from_nb.float()).abs().max()),
        "stock_conv_num_diff": int((stock_conv != stock_from_nb).sum()),
        "fused_vs_stock_ref": float((y.float() - ref.float()).abs().max()),
        "fused_vs_stock_ref_num_diff": int((y != ref).sum()),
    }

    def conv1(y_in, cw, cb):
        y2 = y_in.permute(0, 2, 3, 1).reshape(-1, C).float()
        wb = cw.reshape(-1).to(torch.bfloat16).float()
        dot = (y2 * wb).sum(dim=1).to(torch.bfloat16).float()
        bb = cb.reshape(-1)[0].to(torch.bfloat16).float()
        return (dot + bb).to(torch.bfloat16).view(2, 20, 30)

    for key in ("mask_decoder.final_conv", "phase_decoder.phase_conv_r", "phase_decoder.phase_conv_i"):
        w, b = sd[key + ".weight"].cuda(), sd[key + ".bias"].cuda()
        torch.manual_seed(0)
        yin = (torch.randn(2, 64, 20, 30, device="cuda") * 2.0).to(torch.bfloat16).to(memory_format=torch.channels_last)
        y_norm = torch_ref.norm_prelu(yin, norm_w, norm_b, prelu_w, eps)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref_conv = F.conv2d(y_norm, w, b)
        ref_from_norm = conv1(y_norm, w, b).unsqueeze(1)
        fused_out = cuda_ref.norm_prelu_conv(yin, norm_w, norm_b, prelu_w, eps, None, 1, w, b)
        out[key] = {
            "stock_conv_vs_double_round": float((ref_conv.float() - ref_from_norm.float()).abs().max()),
            "stock_conv_num_diff": int((ref_conv != ref_from_norm).sum()),
            "fused_vs_stock_ref": float((fused_out.float() - ref_from_norm.float()).abs().max()),
            "fused_vs_stock_ref_num_diff": int((fused_out != ref_from_norm).sum()),
        }

    wr, br = sd["phase_decoder.phase_conv_r.weight"].cuda(), sd["phase_decoder.phase_conv_r.bias"].cuda()
    wi, bi = sd["phase_decoder.phase_conv_i.weight"].cuda(), sd["phase_decoder.phase_conv_i.bias"].cuda()
    torch.manual_seed(0)
    yin = (torch.randn(2, 64, 20, 30, device="cuda") * 2.0).to(torch.bfloat16).to(memory_format=torch.channels_last)
    y_norm = torch_ref.norm_prelu(yin, norm_w, norm_b, prelu_w, eps)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref_phase = torch.atan2(F.conv2d(y_norm, wi, bi), F.conv2d(y_norm, wr, br))
    ref_phase_from_norm = torch.atan2(conv1(y_norm, wi, bi).float(), conv1(y_norm, wr, br).float()).to(torch.bfloat16).unsqueeze(1)
    fused_phase = cuda_ref.norm_prelu_phase(yin, norm_w, norm_b, prelu_w, eps, None, 1, wr, br, wi, bi)
    out["phase_atan2"] = {
        "stock_phase_vs_double_round": float((torch.cos(ref_phase.float()) - torch.cos(ref_phase_from_norm.float())).abs().max()),
        "fused_vs_stock_ref_cos": float((torch.cos(fused_phase.float()) - torch.cos(ref_phase_from_norm.float())).abs().max()),
        "fused_vs_stock_ref_sin": float((torch.sin(fused_phase.float()) - torch.sin(ref_phase_from_norm.float())).abs().max()),
    }
    return out


def _prof_entries(fn, ac, limit: int = 16) -> list[dict]:
    with torch.no_grad(), ac():
        fn()
        _sync()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            _sync()
    rows = []
    for evt in prof.key_averages():
        us = getattr(evt, "self_cuda_time_total", 0.0) or getattr(evt, "self_device_time_total", 0.0)
        if us <= 0:
            continue
        rows.append({"name": evt.key[:150], "count": evt.count, "cuda_ms": round(us / 1000.0, 2)})
    rows.sort(key=lambda r: -r["cuda_ms"])
    return rows[:limit]


def _stage_times(enh, x, ac) -> dict:
    from reuse_core.stft import mag_phase_stft

    m = enh.model
    with torch.no_grad(), ac():
        xe = m.dense_encoder(x)
        if enh.fused_ln is not None:
            xb = m._forward_fused(xe, enh.fused_ln)
        else:
            xb = xe
            for blk in m.TSMamba:
                xb = blk(xb)
        out = {
            "encoder_ms": time_cuda(lambda: m.dense_encoder(x)),
            "decoders_ms": time_cuda(lambda: (m.mask_decoder(xb), m.phase_decoder(xb))),
            "encoder_out": _fmt(xe),
            "decoder_out": _fmt(m.mask_decoder(xb)),
        }
    return out


def ab(wav_raw: bytes, repeats: int = 4) -> dict:
    from reuse_core.stft import mag_phase_stft

    wav = decode_wav(wav_raw)
    out: dict = {}
    ref = build_enh("base", amp="none", pad_mode=0)
    y_fp32 = ref(wav, SR)
    del ref
    torch.cuda.empty_cache()

    enhs = {}
    for name in ("base", "torch", "fused"):
        e = build_enh(name)
        e(wav, SR)
        _sync()
        enhs[name] = e
        print(f"[ab] {name} fused_ln={e.fused_ln is not None} fused_conv={e.fused_conv is not None}", flush=True)
    out["fused_conv_loaded"] = {n: e.fused_conv is not None for n, e in enhs.items()}
    out["patched_scan"] = enhs["fused"].patched_scan
    out["pad_mode"] = enhs["fused"].pad_mode

    names = list(enhs)
    e2e = {n: [] for n in names}
    outs = {}
    for _ in range(repeats):
        for n in names:
            _sync()
            t0 = time.perf_counter()
            y = enhs[n](wav, SR)
            _sync()
            e2e[n].append(round(time.perf_counter() - t0, 4))
            outs[n] = y
    out["e2e_s"] = {n: {"median": round(statistics.median(v), 4), "runs": v} for n, v in e2e.items()}
    bm = out["e2e_s"]["base"]["median"]
    for n in names:
        out["e2e_s"][n]["speedup_vs_base"] = round(bm / out["e2e_s"][n]["median"], 4)
    out["quality"] = {
        n: {
            "si_sdr_vs_fp32": round(si_sdr(outs[n], y_fp32), 2),
            "si_sdr_vs_base": round(si_sdr(outs[n], outs["base"]), 2),
            "max_abs_vs_base": float(np.abs(outs[n] - outs["base"]).max()),
        }
        for n in names
    }

    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    x = _encoder_input(mag, pha)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out["stages"] = {n: _stage_times(enhs[n], x, ac) for n in names}
    with torch.no_grad(), ac():
        out["prof_encoder_fused"] = _prof_entries(lambda: enhs["fused"].model.dense_encoder(x), ac)
        xe = enhs["fused"].model.dense_encoder(x)
        xb = enhs["fused"].model._forward_fused(xe, enhs["fused"].fused_ln)
        out["prof_decoders_fused"] = _prof_entries(
            lambda: (enhs["fused"].model.mask_decoder(xb), enhs["fused"].model.phase_decoder(xb)), ac)
    return out


def profile(wav_raw: bytes) -> dict:
    from reuse_core.stft import mag_phase_stft

    wav = decode_wav(wav_raw)
    enh = build_enh("fused")
    enh(wav, SR)
    _sync()
    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    x = _encoder_input(mag, pha)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out = {"fused_conv_loaded": enh.fused_conv is not None, "patched_scan": enh.patched_scan}
    out["stages"] = _stage_times(enh, x, ac)
    with torch.no_grad(), ac():
        out["prof_encoder"] = _prof_entries(lambda: enh.model.dense_encoder(x), ac)
        xe = enh.model.dense_encoder(x)
        xb = enh.model._forward_fused(xe, enh.fused_ln)
        out["prof_decoders"] = _prof_entries(
            lambda: (enh.model.mask_decoder(xb), enh.model.phase_decoder(xb)), ac)
    return out


def graphs_check(wav_raw: bytes) -> dict:
    """CUDA-graph capture path with the fused conv kernels (default eager vs graphs)."""
    wav = decode_wav(wav_raw)
    out: dict = {}
    eager = build_enh("fused")
    y_eager = eager(wav, SR)
    del eager
    torch.cuda.empty_cache()
    g = build_enh("fused")
    g.use_graphs = True
    y1 = g(wav, SR)
    _sync()
    t0 = time.perf_counter()
    y2 = g(wav, SR)
    _sync()
    t_graph = round(time.perf_counter() - t0, 4)
    out["graphs_fused_conv"] = g.fused_conv is not None
    out["graph_vs_eager_max_abs"] = float(np.abs(y2 - y_eager).max())
    out["graph_vs_first_max_abs"] = float(np.abs(y2 - y1).max())
    out["graph_s"] = t_graph
    return out


def fallback_check(wav_raw: bytes) -> dict:
    """Stock wheel scan kernel + pad_mode=1: base vs fused conv stack."""
    import os

    wav = decode_wav(wav_raw)
    out: dict = {}
    os.environ["REUSE_SCAN_SO"] = "/nonexistent/selective_scan_cuda.so"
    try:
        base = build_enh("base", pad_mode=1)
        fused = build_enh("fused", pad_mode=1)
        out["patched_scan"] = fused.patched_scan
        out["pad_mode"] = fused.pad_mode
        out["fused_conv"] = fused.fused_conv is not None
        base(wav, SR)
        fused(wav, SR)
        _sync()
        tb, tf = [], []
        yb = yf = None
        for r in range(3):
            order = [("base", base), ("fused", fused)] if r % 2 == 0 else [("fused", fused), ("base", base)]
            for name, e in order:
                _sync()
                t0 = time.perf_counter()
                y = e(wav, SR)
                _sync()
                (tb if name == "base" else tf).append(round(time.perf_counter() - t0, 4))
                if name == "base":
                    yb = y
                else:
                    yf = y
        out["base_s"] = round(statistics.median(tb), 4)
        out["fused_s"] = round(statistics.median(tf), 4)
        out["speedup"] = round(statistics.median(tb) / statistics.median(tf), 4)
        out["si_sdr_fused_vs_base"] = round(si_sdr(yf, yb), 2)
    finally:
        os.environ.pop("REUSE_SCAN_SO", None)
    return out


def fp32_check(wav_raw: bytes) -> dict:
    """fp32 path: new torch conv stack vs the reverted base (fused kernels off)."""
    wav = decode_wav(wav_raw)
    base = build_enh("base", amp="none", pad_mode=0)
    new = build_enh("fused", amp="none", pad_mode=0)
    yb = base(wav, SR)
    yn = new(wav, SR)
    return {
        "fused_conv_loaded": new.fused_conv is not None,
        "max_abs": float(np.abs(yn - yb).max()),
        "si_sdr_new_vs_base": round(si_sdr(yn, yb), 2),
    }


def _decode_wav_any(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as w:
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, ch) if ch > 1 else data


def _run_clip(enh, x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return enh(x, SR)
    return np.stack([enh(x[:, c], SR) for c in range(x.shape[1])], axis=1)


def eval_clips_check(mono_raw: bytes, stereo_raw: bytes) -> dict:
    """Base vs torch vs fused (and fused with bf16-rounded conv weights) on the eval clips."""
    clips = {"mono": _decode_wav_any(mono_raw), "stereo": _decode_wav_any(stereo_raw)}
    out: dict = {}
    ref = build_enh("fused", amp="none", pad_mode=0)
    refs = {k: _run_clip(ref, v) for k, v in clips.items()}
    del ref
    torch.cuda.empty_cache()
    enhs = {n: build_enh(n) for n in ("base", "torch", "fused")}
    enhs["fused_bf16conv"] = build_enh("fused")
    orig = enhs["fused_bf16conv"].fused_ln.mamba_pre

    def wrapped(x, in_w, conv_w, conv_b, xp_w, B, L):
        return orig(x, in_w, conv_w.to(torch.bfloat16).float(), conv_b.to(torch.bfloat16).float(), xp_w, B, L)

    enhs["fused_bf16conv"].fused_ln.mamba_pre = wrapped
    for n, e in enhs.items():
        out[n] = {}
        for k, v in clips.items():
            y = _run_clip(e, v)
            yc = y.mean(axis=1) if y.ndim > 1 else y
            rc = refs[k].mean(axis=1) if refs[k].ndim > 1 else refs[k]
            out[n][k] = round(si_sdr(yc, rc), 2)
            if y.ndim > 1:
                out[n][k + "_full"] = round(si_sdr(y, refs[k]), 2)
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ab", "profile", "checks"])
    ap.add_argument("--wav", default="")
    ap.add_argument("--repeats", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "checks":
        print(json.dumps(kernel_checks(), indent=1))
    else:
        raw = Path(a.wav).read_bytes()
        fn = ab if a.mode == "ab" else profile
        print(json.dumps(fn(raw, repeats=a.repeats) if a.mode == "ab" else fn(raw), indent=1))
