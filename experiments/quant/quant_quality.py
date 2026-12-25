#!/usr/bin/env python3
"""Quality simulation of FP8/INT8 quantization schemes on the real model.

Replaces the 120 mamba_ssm.Mamba branches and the 60 MambaBlock output_proj
linears with quantized equivalents (quantize-dequantize + bf16 matmul, which
matches an FP8/INT8 GEMM with fp32 accumulation up to scale rounding) and
scores each scheme against the fp32 reference output and the production bf16
output (shipped kernels) on the same clip.

This is a fast quality screen: it tells us which precision schemes are even
in the running before any custom kernel is written.
"""
from __future__ import annotations

import json
import types

import numpy as np
import torch
import torch.nn.functional as F

SR = 48000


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


def lsd(cand: np.ndarray, ref: np.ndarray, n_fft: int = 2048, hop: int = 512,
        floor_db: float = -60.0) -> float:
    c = np.asarray(cand, np.float64)
    r = np.asarray(ref, np.float64)
    if c.ndim > 1:
        c = c.mean(axis=1)
    if r.ndim > 1:
        r = r.mean(axis=1)
    n = min(len(c), len(r))
    if n < 64:
        return 120.0
    c, r = c[:n], r[:n]
    if n < n_fft:
        n_fft = max(64, 1 << int(np.floor(np.log2(n))))
        hop = max(1, n_fft // 4)
    win = np.hanning(n_fft)
    fc = np.lib.stride_tricks.sliding_window_view(c, n_fft)[::hop]
    fr = np.lib.stride_tricks.sliding_window_view(r, n_fft)[::hop]
    if len(fc) == 0:
        return 120.0
    mc = np.abs(np.fft.rfft(fc * win, axis=1))
    mr = np.abs(np.fft.rfft(fr * win, axis=1))
    scale = 10 ** (floor_db / 20)
    floor_c = np.maximum(mc.max(axis=1, keepdims=True) * scale, 1e-12)
    floor_r = np.maximum(mr.max(axis=1, keepdims=True) * scale, 1e-12)
    diff = 20.0 * np.log10(np.maximum(mc, floor_c)) - 20.0 * np.log10(np.maximum(mr, floor_r))
    return float(np.mean(np.sqrt(np.mean(diff ** 2, axis=1))))


def _q(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Quantize-dequantize x (E4M3 / INT8) with per-tensor or per-row scaling."""
    if mode in (None, "none"):
        return x
    xf = x.float()
    if mode.startswith("fp8"):
        fmax = 448.0
        if mode.endswith("row"):
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            s = amax / fmax
            q = (xf / s).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            return (q.float() * s).to(x.dtype)
        amax = xf.abs().max().clamp_min(1e-12)
        s = amax / fmax
        q = (xf / s).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
        return (q.float() * s).to(x.dtype)
    if mode.startswith("int8"):
        if mode.endswith("row"):
            amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
            s = amax / 127.0
            q = (xf / s).round().clamp(-127, 127)
            return (q * s).to(x.dtype)
        amax = xf.abs().max().clamp_min(1e-12)
        s = amax / 127.0
        q = (xf / s).round().clamp(-127, 127)
        return (q * s).to(x.dtype)
    raise ValueError(mode)


def _qlinear(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, cfg: dict,
             name: str) -> torch.Tensor:
    """Linear with optional activation/weight quantization (bf16 matmul, fp32 accum)."""
    xq = _q(x, cfg.get("act_" + name, cfg.get("act", "none")))
    wq = _q(w, cfg.get("w_" + name, cfg.get("w", "none")))
    return F.linear(xq, wq.to(x.dtype), b.to(x.dtype) if b is not None else None)


def _make_mamba_forward(cfg: dict):
    from causal_conv1d import causal_conv1d_fn
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

    def forward(self, hidden_states, inference_params=None):
        B, L, _ = hidden_states.shape
        xz = _qlinear(hidden_states, self.in_proj.weight, None, cfg, "in_proj")
        x, z = xz.chunk(2, dim=-1)
        x = x.transpose(1, 2).contiguous()
        cw = self.conv1d.weight.view(self.d_inner, self.d_conv)
        x = causal_conv1d_fn(x, cw, self.conv1d.bias, activation="silu")
        x = _q(x, cfg.get("act_x", "none"))
        x_dbl = _qlinear(x.transpose(1, 2), self.x_proj.weight, None, cfg, "x_proj")
        dt = _qlinear(x_dbl[..., :4], self.dt_proj.weight, None, cfg, "dt_proj")
        Bm = x_dbl[..., 4:20].transpose(1, 2).contiguous()
        Cm = x_dbl[..., 20:36].transpose(1, 2).contiguous()
        A = -torch.exp(self.A_log.float())
        y_raw = selective_scan_fn(
            x, dt.transpose(1, 2).contiguous(), A, Bm, Cm, self.D.float(),
            z=None, delta_bias=self.dt_proj.bias.float(), delta_softplus=True)
        z = _q(z.transpose(1, 2).contiguous(), cfg.get("act_z", "none"))
        out_z = y_raw * F.silu(z)
        out_z = _q(out_z, cfg.get("act_out", "none"))
        return _qlinear(out_z.transpose(1, 2), self.out_proj.weight, self.out_proj.bias,
                        cfg, "out_proj")
    return forward


def _make_linear_forward(cfg: dict, name: str):
    def forward(self, x):
        return _qlinear(x, self.weight, self.bias, cfg, name)
    return forward


SCHEMES = {
    "stock_bf16": {},
    "fp8_gemm_tensor": {"w": "fp8", "act": "fp8"},
    "fp8_gemm_row": {"w": "fp8row", "act": "fp8row"},
    "fp8_w_only_row": {"w": "fp8row"},
    "fp8_act_only_row": {"act": "fp8row"},
    "int8_gemm_row": {"w": "int8row", "act": "int8row"},
    "int8_w_only_row": {"w": "int8row"},
    "fp8_x_row": {"act_x": "fp8row"},
    "fp8_z_row": {"act_z": "fp8row"},
    "fp8_out_row": {"act_out": "fp8row"},
    "fp8_xzout_row": {"act_x": "fp8row", "act_z": "fp8row", "act_out": "fp8row"},
    "fp8_xzout_tensor": {"act_x": "fp8", "act_z": "fp8", "act_out": "fp8"},
    "fp8_all_row": {"w": "fp8row", "act": "fp8row", "act_x": "fp8row",
                    "act_z": "fp8row", "act_out": "fp8row"},
    "fp8_inproj_only_row": {"w_in_proj": "fp8row", "act_in_proj": "fp8row"},
    "fp8_xproj_only_row": {"w_x_proj": "fp8row", "act_x_proj": "fp8row"},
    "fp8_outproj_only_row": {"w_out_proj": "fp8row", "act_out_proj": "fp8row"},
    "fp8_outputproj_only_row": {"w_output_proj": "fp8row", "act_output_proj": "fp8row"},
    "fp8_x_out_output_row": {"w_x_proj": "fp8row", "act_x_proj": "fp8row",
                             "w_out_proj": "fp8row", "act_out_proj": "fp8row",
                             "w_output_proj": "fp8row", "act_output_proj": "fp8row"},
    "int8_outproj_only_row": {"w_out_proj": "int8row", "act_out_proj": "int8row"},
}


def _enhance_with(enh, wav: np.ndarray, cfg: dict | None) -> np.ndarray:
    """Run the model on one mono clip with the given quant scheme (cfg=None = production)."""
    import server_cuda
    from reuse_core.stft import mag_phase_stft

    if cfg is None:
        return enh(wav, SR)
    m = enh.model
    saved = []
    mamba_fwd = _make_mamba_forward(cfg)
    for blk in m.TSMamba:
        for mb in (blk.time_mamba, blk.freq_mamba):
            for fw in (mb.forward_blocks, mb.backward_blocks):
                saved.append((fw, fw.forward))
                fw.forward = types.MethodType(mamba_fwd, fw)
        saved.append((blk.time_mamba.output_proj, blk.time_mamba.output_proj.forward))
        blk.time_mamba.output_proj.forward = types.MethodType(
            _make_linear_forward(cfg, "output_proj"), blk.time_mamba.output_proj)
        saved.append((blk.freq_mamba.output_proj, blk.freq_mamba.output_proj.forward))
        blk.freq_mamba.output_proj.forward = types.MethodType(
            _make_linear_forward(cfg, "output_proj"), blk.freq_mamba.output_proj)
    try:
        t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device=enh.device)
        mag, pha = mag_phase_stft(t, SR)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            amp, ph, _ = m(mag, pha, fused=None)
        out = enh._post(amp, ph, SR, t.shape[1])
        return out[0].cpu().numpy().astype(np.float32)
    finally:
        for mod, orig in saved:
            mod.forward = orig


def run(wav_raw: bytes, stereo_raw: bytes | None = None) -> dict:
    import io
    import wave

    from server_cuda import CudaEnhancer

    def decode(raw: bytes) -> np.ndarray:
        with wave.open(io.BytesIO(raw), "rb") as w:
            ch = w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
        return x.reshape(-1, ch).mean(axis=1) if ch > 1 else x

    wav = decode(wav_raw)
    out: dict = {"clip_s": round(len(wav) / SR, 2)}
    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, SR)
    del fp32
    torch.cuda.empty_cache()
    prod = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    y_prod = prod(wav, SR)
    # stock-path bf16 (fused kernels off) as the simulation baseline
    prod.fused_ln = None
    prod.fused_conv = None
    prod._apply_conv_fused()
    y_stock = _enhance_with(prod, wav, {})
    out["stock_vs_prod"] = {"si_sdr": round(si_sdr(y_stock, y_prod), 2),
                            "lsd": round(lsd(y_stock, y_prod), 3)}
    out["prod_vs_fp32"] = {"si_sdr": round(si_sdr(y_prod, y_fp32), 2),
                           "lsd": round(lsd(y_prod, y_fp32), 3)}
    out["stock_vs_fp32"] = {"si_sdr": round(si_sdr(y_stock, y_fp32), 2),
                            "lsd": round(lsd(y_stock, y_fp32), 3)}
    res = {}
    for name, cfg in SCHEMES.items():
        if name == "stock_bf16":
            continue
        try:
            y = _enhance_with(prod, wav, cfg)
            res[name] = {
                "si_sdr_vs_fp32": round(si_sdr(y, y_fp32), 2),
                "si_sdr_vs_prod": round(si_sdr(y, y_prod), 2),
                "lsd_vs_prod": round(lsd(y, y_prod), 3),
                "max_abs_vs_prod": float(np.abs(y - y_prod).max()),
            }
        except Exception as e:
            res[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        torch.cuda.empty_cache()
    out["schemes"] = res
    return out
