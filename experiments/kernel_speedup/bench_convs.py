#!/usr/bin/env python3
"""GPU benchmark for the non-scan stages of one 30 s / 48 kHz window.

Profiles the encoder/decoder conv stacks and the elementwise glue around the
model, and measures the conv-stack fixes interleaved against the pre-change
path:

  * channels_last-preserving InstanceNorm2d (fp32 stats, one addcmul)
  * SPConvTranspose2d view reshape (no .contiguous() copy)
  * decoder [B, C, F', T'] layout + autocast input cast

Quality is reported as SI-SDR of each candidate's bf16 output against the fp32
reference and against the shipped bf16 output. `compile_bench` measures
torch.compile on the encoder/decoders only (no scan op inside) and its warmup
cost; `cache_test` checks the Inductor/Triton cache on the /kernel volume.
"""
from __future__ import annotations

import io
import json
import os
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import torch

SR = 48000


def decode_wav(raw: bytes) -> np.ndarray:
    """16-bit mono PCM WAV -> float32 [-1, 1]."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"expected 16-bit mono wav, got {w.getsampwidth() * 8}-bit {w.getnchannels()}ch")
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return data


def decode_wav_any(raw: bytes) -> np.ndarray:
    """16-bit PCM WAV (mono or stereo) -> float32 [n] or [n, ch]."""
    with wave.open(io.BytesIO(raw), "rb") as w:
        ch = w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    return data.reshape(-1, ch) if ch > 1 else data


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
    """Median CUDA-event time of fn() in ms."""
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


def time_wall(fn, n: int = 3, warmup: int = 1) -> list[float]:
    for _ in range(warmup):
        fn()
    _sync()
    ts = []
    for _ in range(n):
        _sync()
        t0 = time.perf_counter()
        fn()
        _sync()
        ts.append(round(time.perf_counter() - t0, 4))
    return ts


def _fmt(t: torch.Tensor) -> dict:
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).split(".")[-1],
        "cl": bool(t.is_contiguous(memory_format=torch.channels_last)),
        "contig": bool(t.is_contiguous()),
        "stride": list(t.stride()),
    }


def _model_input(wav: np.ndarray):
    from reuse_core.stft import mag_phase_stft

    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    mag, pha = mag_phase_stft(t, SR)
    return t, mag, pha


def _encoder_input(mag, pha):
    """SEMamba.forward's input glue (stack/permute/pad/channels_last)."""
    x = torch.stack([mag, pha], dim=1).permute(0, 1, 3, 2)
    B, C, T, F = x.shape
    x = torch.cat([x, torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)], dim=-1)
    x = torch.cat([x, torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)], dim=-2)
    if x.is_cuda:
        x = x.to(memory_format=torch.channels_last)
    return x


# ------------------------------------------------------- pre-change reference
def _revert_to_base(enh) -> None:
    """Restore the pre-change conv-stack path (old norm/SP/decoder layout)."""
    import types
    from reuse_core.pytorch_model import DenseBlock, InstanceNorm2d, SPConvTranspose2d, _NormConv2d

    m = enh.model

    def swap(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, InstanceNorm2d):
                old = torch.nn.InstanceNorm2d(child.num_features, eps=child.eps, affine=True)
                old.weight = child.weight
                old.bias = child.bias
                setattr(mod, name, old)
            else:
                swap(child)

    swap(m)

    def sp_forward(self, x):
        x = torch.nn.functional.pad(x, (1, 1, 0, 0))
        out = torch.nn.functional.conv2d(x, self.conv.weight, self.conv.bias)
        bs, nch, H, W = out.shape
        out = out.reshape(bs, self.r, nch // self.r, H, W)
        out = out.permute(0, 2, 3, 4, 1).contiguous().reshape(bs, nch // self.r, H, -1)
        return out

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
        x = self.dense_block(x)
        x = self.up_conv1(x)
        return x.permute(0, 1, 3, 2)

    for mod in m.modules():
        if isinstance(mod, _NormConv2d):
            mod.forward = types.MethodType(torch.nn.Conv2d.forward, mod)
        elif isinstance(mod, SPConvTranspose2d):
            mod.forward = types.MethodType(sp_forward, mod)
        elif isinstance(mod, DenseBlock):
            mod.fused = None
            mod.forward = types.MethodType(old_dense_forward, mod)
    m.dense_encoder.fused = None
    m.dense_encoder.forward = types.MethodType(old_enc_forward, m.dense_encoder)
    for dec in (m.mask_decoder, m.phase_decoder):
        dec.fused = None
        dec._up = types.MethodType(old_up, dec)

    def old_forward(self, noisy_mag, noisy_pha, fused=None):
        x = torch.stack([noisy_mag, noisy_pha], dim=1)
        x = x.permute(0, 1, 3, 2)
        B, C, T, F = x.shape
        zeros = torch.zeros(B, C, T, 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-1)
        zeros = torch.zeros(B, C, 2, F + 2, device=x.device, dtype=x.dtype)
        x = torch.cat([x, zeros], dim=-2)
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)
        x = self.dense_encoder(x)
        if fused is not None and x.is_cuda and x.dtype == torch.bfloat16:
            x = self._forward_fused(x, fused)
        else:
            for block in self.TSMamba:
                x = block(x)
        mag = self.mask_decoder(x).squeeze(1)
        pha = self.phase_decoder(x).squeeze(1)
        mag = mag[:, :T, :F].permute(0, 2, 1)
        pha = pha[:, :T, :F].permute(0, 2, 1)
        com = torch.stack([mag * torch.cos(pha), mag * torch.sin(pha)], dim=-1)
        return mag, pha, com

    m.forward = types.MethodType(old_forward, m)


class _MixedNorm(torch.nn.Module):
    """InstanceNorm2d with fp32 stats (x.float()) and input-dtype normalize."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.bias = norm.bias
        self.eps = norm.eps

    def forward(self, x):
        N, C, H, W = x.shape
        cl = x.is_contiguous(memory_format=torch.channels_last) and C > 1
        if cl:
            x2 = x.permute(0, 2, 3, 1).reshape(N, H * W, C)
            dim = 1
        else:
            x2 = x.reshape(N, C, H * W)
            dim = 2
        var, mean = torch.var_mean(x2.float(), dim=dim, unbiased=False)
        scale = torch.rsqrt(var + self.eps)
        bias = -mean * scale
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


def _swap_norm(enh, cls) -> None:
    from reuse_core.pytorch_model import InstanceNorm2d

    def swap(mod):
        for name, child in list(mod.named_children()):
            if isinstance(child, InstanceNorm2d):
                setattr(mod, name, cls(child))
            else:
                swap(child)

    swap(enh.model)


def _compile_modules(enh, dynamic: bool = False, mode: str = "default") -> None:
    kw = {"dynamic": dynamic}
    if mode != "default":
        kw["mode"] = mode
    m = enh.model
    m.dense_encoder = torch.compile(m.dense_encoder, **kw)
    m.mask_decoder = torch.compile(m.mask_decoder, **kw)
    m.phase_decoder = torch.compile(m.phase_decoder, **kw)


# ------------------------------------------------------------------ profiling
def _enc_profile(enc, x) -> dict:
    times = {
        "dense_conv_1": time_cuda(lambda: enc.dense_conv_1(x)),
        "total": time_cuda(lambda: enc(x)),
    }
    y = enc.dense_conv_1(x)
    times["dense_block"] = time_cuda(lambda: enc.dense_block(y))
    skip = y
    for i, layer in enumerate(enc.dense_block.dense_block):
        times[f"d{i}_conv"] = time_cuda(lambda layer=layer, skip=skip: layer[0](skip))
        c = layer[0](skip)
        times[f"d{i}_norm"] = time_cuda(lambda layer=layer, c=c: layer[1](c))
        n = layer[1](c)
        times[f"d{i}_prelu"] = time_cuda(lambda layer=layer, n=n: layer[2](n))
        p = layer[2](n)
        times[f"d{i}_cat"] = time_cuda(lambda p=p, skip=skip: torch.cat([p, skip], dim=1))
        skip = torch.cat([p, skip], dim=1)
    times["dense_conv_2"] = time_cuda(lambda: enc.dense_conv_2(p))
    return times


def _dec_profile(dec, x) -> dict:
    times = {"dense_block": time_cuda(lambda: dec.dense_block(x))}
    y = dec.dense_block(x)
    times["up_conv1"] = time_cuda(lambda: dec.up_conv1(y))
    y1 = dec.up_conv1(y)
    yp = y1.permute(0, 1, 3, 2)
    times["up_conv2"] = time_cuda(lambda: dec.up_conv2(yp))
    y2 = dec.up_conv2(yp)
    if hasattr(dec, "final_conv"):
        times["final_conv"] = time_cuda(lambda: dec.final_conv(y2))
    else:
        times["phase_convs"] = time_cuda(lambda: (dec.phase_conv_r(y2), dec.phase_conv_i(y2)))
        times["atan2"] = time_cuda(lambda: torch.atan2(dec.phase_conv_i(y2), dec.phase_conv_r(y2)))
    times["total"] = time_cuda(lambda: dec(x))
    return times


def _prof_entries(fn, ac, limit: int = 18) -> list[dict]:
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


def profile(wav_raw: bytes) -> dict:
    """Per-op and per-stage profile of one 30 s window on the current path."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    m = enh.model
    enh(wav[:SR], SR)
    _sync()
    t, mag, pha = _model_input(wav)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out: dict = {"fused_ln": enh.fused_ln is not None, "patched_scan": enh.patched_scan}
    with torch.no_grad(), ac():
        x = _encoder_input(mag, pha)
        xe = m.dense_encoder(x)
        xb = m._forward_fused(xe, enh.fused_ln) if enh.fused_ln is not None else xe
        out["encoder_ms"] = _enc_profile(m.dense_encoder, x)
        out["mask_decoder_ms"] = _dec_profile(m.mask_decoder, xb)
        out["phase_decoder_ms"] = _dec_profile(m.phase_decoder, xb)
        out["formats"] = {
            "encoder_in": _fmt(x),
            "encoder_out": _fmt(xe),
            "blocks_out": _fmt(xb),
            "mask_out": _fmt(m.mask_decoder(xb)),
            "phase_out": _fmt(m.phase_decoder(xb)),
        }
        out["prof_encoder"] = _prof_entries(lambda: m.dense_encoder(x), ac)
        out["prof_decoders"] = _prof_entries(lambda: (m.mask_decoder(xb), m.phase_decoder(xb)), ac)
    out["stages"] = stages(wav_raw)
    return out


def stages(wav_raw: bytes) -> dict:
    """Per-stage times of one 30 s window on the current (shipped) path."""
    from server_cuda import CudaEnhancer
    from reuse_core.stft import mag_phase_istft, mag_phase_stft

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    m = enh.model
    enh(wav[:SR], SR)
    _sync()
    t = torch.tensor(np.ascontiguousarray(wav, dtype=np.float32)[None, :], device="cuda")
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    out = {"fused_ln": enh.fused_ln is not None, "patched_scan": enh.patched_scan}
    with torch.no_grad(), ac():
        mag, pha = mag_phase_stft(t, SR)
        x = _encoder_input(mag, pha)
        xe = m.dense_encoder(x)
        xb = m._forward_fused(xe, enh.fused_ln) if enh.fused_ln is not None else xe
        if enh.fused_ln is None:
            for blk in m.TSMamba:
                xb = blk(xb)
        mo = m.mask_decoder(xb)
        po = m.phase_decoder(xb)
        out["stage_ms"] = {
            "stft": time_cuda(lambda: mag_phase_stft(t, SR)),
            "encoder": time_cuda(lambda: m.dense_encoder(x)),
            "blocks": time_cuda(lambda: m._forward_fused(xe, enh.fused_ln), n=2, warmup=1),
            "decoders": time_cuda(lambda: (m.mask_decoder(xb), m.phase_decoder(xb))),
        }
    with torch.no_grad():
        T_in, F_in = mag.shape[2], mag.shape[1]
        out["stage_ms"]["post"] = time_cuda(lambda: enh._post(mo.squeeze(1)[:, :F_in, :T_in], po.squeeze(1)[:, :F_in, :T_in], SR, t.shape[1]))
        out["stage_ms"]["istft"] = time_cuda(lambda: mag_phase_istft(mo.squeeze(1)[:, :F_in, :T_in].float(), po.squeeze(1)[:, :F_in, :T_in].float(), SR, length=t.shape[1]))
    out["e2e_s"] = time_wall(lambda: enh(wav, SR), n=3, warmup=1)
    return out


# ------------------------------------------------------------------ A/B runs
def ab(wav_raw: bytes) -> dict:
    """Interleaved A/B: pre-change conv stack vs the new one, fused and stock."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    out: dict = {}

    def build(amp="bf16", pad_mode=3):
        return CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=pad_mode)

    ref = build("none", 0)
    ref_out = ref(wav, SR)
    del ref
    torch.cuda.empty_cache()

    specs = {
        "base_fused": lambda e: _revert_to_base(e),
        "new_fused": lambda e: None,
        "new_mixed_fused": lambda e: _swap_norm(e, _MixedNorm),
        "base_stock": lambda e: (_revert_to_base(e), setattr(e, "fused_ln", None)),
        "new_stock": lambda e: setattr(e, "fused_ln", None),
    }
    enhs = {}
    for name, fn in specs.items():
        e = build()
        fn(e)
        e(wav, SR)
        _sync()
        enhs[name] = e
        print(f"[ab] {name} fused_ln={e.fused_ln is not None}", flush=True)
    out["fused_active"] = {n: e.fused_ln is not None for n, e in enhs.items()}

    names = list(enhs)
    e2e = {n: [] for n in names}
    outs = {}
    for _ in range(4):
        for n in names:
            _sync()
            t0 = time.perf_counter()
            y = enhs[n](wav, SR)
            _sync()
            e2e[n].append(round(time.perf_counter() - t0, 4))
            outs[n] = y
    out["e2e_s"] = {n: {"median": round(statistics.median(v), 4), "runs": v} for n, v in e2e.items()}
    bm = out["e2e_s"]["base_fused"]["median"]
    for n in names:
        out["e2e_s"][n]["speedup_vs_base_fused"] = round(bm / out["e2e_s"][n]["median"], 4)
    out["quality"] = {
        n: {
            "si_sdr_vs_fp32": round(si_sdr(outs[n], ref_out), 2),
            "si_sdr_vs_base_fused": round(si_sdr(outs[n], outs["base_fused"]), 2),
            "max_abs_vs_base_fused": float(np.abs(outs[n] - outs["base_fused"]).max()),
        }
        for n in names
    }

    t, mag, pha = _model_input(wav)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    stage = {n: {"encoder": [], "decoders": [], "post": []} for n in ("base_fused", "new_fused")}
    with torch.no_grad(), ac():
        x = _encoder_input(mag, pha)
        T_in, F_in = mag.shape[2], mag.shape[1]
        for _ in range(3):
            for n in ("base_fused", "new_fused"):
                m = enhs[n].model
                _sync()
                t0 = time.perf_counter()
                xe = m.dense_encoder(x)
                _sync()
                stage[n]["encoder"].append(round(time.perf_counter() - t0, 4))
                _sync()
                t0 = time.perf_counter()
                mo = m.mask_decoder(xe)
                po = m.phase_decoder(xe)
                _sync()
                stage[n]["decoders"].append(round(time.perf_counter() - t0, 4))
                _sync()
                t0 = time.perf_counter()
                if n == "new_fused":
                    amp_o, ph_o = mo.squeeze(1)[:, :F_in, :T_in], po.squeeze(1)[:, :F_in, :T_in]
                else:
                    amp_o = mo.squeeze(1)[:, :T_in, :F_in].permute(0, 2, 1)
                    ph_o = po.squeeze(1)[:, :T_in, :F_in].permute(0, 2, 1)
                enhs[n]._post(amp_o, ph_o, SR, t.shape[1])
                _sync()
                stage[n]["post"].append(round(time.perf_counter() - t0, 4))
    out["stage_s"] = {
        n: {k: {"median": round(statistics.median(v), 4), "runs": v} for k, v in d.items()}
        for n, d in stage.items()
    }
    return out


def compile_bench(wav_raw: bytes) -> dict:
    """torch.compile on the encoder/decoders only: steady state + warmup costs."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    out: dict = {}

    def build(amp="bf16", pad_mode=3):
        return CudaEnhancer(weights_dir="/root/weights", amp=amp, pad_mode=pad_mode)

    ref = build("none", 0)
    ref_out = ref(wav, SR)
    del ref
    torch.cuda.empty_cache()

    specs = {
        "new_fused": lambda e: None,
        "new_compile_static": lambda e: _compile_modules(e, dynamic=False),
        "new_compile_dyn": lambda e: _compile_modules(e, dynamic=True),
    }
    enhs = {}
    first_call = {}
    for name, fn in specs.items():
        e = build()
        fn(e)
        _sync()
        t0 = time.perf_counter()
        e(wav, SR)
        _sync()
        first_call[name] = round(time.perf_counter() - t0, 2)
        enhs[name] = e
        print(f"[compile] {name} first call {first_call[name]}s", flush=True)
    out["first_call_s"] = first_call

    names = list(enhs)
    e2e = {n: [] for n in names}
    outs = {}
    for _ in range(4):
        for n in names:
            _sync()
            t0 = time.perf_counter()
            y = enhs[n](wav, SR)
            _sync()
            e2e[n].append(round(time.perf_counter() - t0, 4))
            outs[n] = y
    out["e2e_s"] = {n: {"median": round(statistics.median(v), 4), "runs": v} for n, v in e2e.items()}
    bm = out["e2e_s"]["new_fused"]["median"]
    for n in names:
        out["e2e_s"][n]["speedup_vs_new_fused"] = round(bm / out["e2e_s"][n]["median"], 4)
    out["quality"] = {
        n: {
            "si_sdr_vs_fp32": round(si_sdr(outs[n], ref_out), 2),
            "si_sdr_vs_new_fused": round(si_sdr(outs[n], outs["new_fused"]), 2),
            "max_abs_vs_new_fused": float(np.abs(outs[n] - outs["new_fused"]).max()),
        }
        for n in names
    }

    short = wav[: 3 * SR]
    shape = {}
    for n in names:
        e = enhs[n]
        _sync()
        t0 = time.perf_counter()
        e(short, SR)
        _sync()
        t1 = time.perf_counter() - t0
        _sync()
        t0 = time.perf_counter()
        e(short, SR)
        _sync()
        t2 = time.perf_counter() - t0
        shape[n] = {"first_s": round(t1, 3), "second_s": round(t2, 4)}
    out["shape_3s_s"] = shape

    amp = {}
    for n in names:
        e = enhs[n]
        e.amp = "none"
        _sync()
        t0 = time.perf_counter()
        e(wav, SR)
        _sync()
        t1 = time.perf_counter() - t0
        _sync()
        t0 = time.perf_counter()
        e(wav, SR)
        _sync()
        t2 = time.perf_counter() - t0
        e.amp = "bf16"
        amp[n] = {"fp32_first_s": round(t1, 3), "fp32_second_s": round(t2, 4)}
    out["amp_none_s"] = amp
    return out


def explain_breaks(wav_raw: bytes) -> dict:
    """torch._dynamo.explain graph-break report for the conv stacks."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    t, mag, pha = _model_input(wav)
    out = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        x = _encoder_input(mag, pha)
        for tag, fn in (("encoder", lambda: enh.model.dense_encoder(x)),
                        ("mask_decoder", lambda: enh.model.mask_decoder(enh.model.dense_encoder(x))),
                        ("phase_decoder", lambda: enh.model.phase_decoder(enh.model.dense_encoder(x)))):
            expl = torch._dynamo.explain(fn)()
            out[tag] = {
                "graph_count": expl.graph_count,
                "graph_break_count": expl.graph_break_count,
                "break_reasons": [str(r)[:200] for r in expl.break_reasons[:5]],
            }
    return out


def cache_test(wav_raw: bytes, mode: str = "dyn") -> dict:
    """First-call compile time with the Inductor/Triton cache on /kernel."""
    from server_cuda import CudaEnhancer

    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    _compile_modules(enh, dynamic=(mode == "dyn"))
    _sync()
    t0 = time.perf_counter()
    enh(wav, SR)
    _sync()
    first = round(time.perf_counter() - t0, 2)
    _sync()
    t0 = time.perf_counter()
    enh(wav, SR)
    _sync()
    second = round(time.perf_counter() - t0, 4)

    def dir_stats(path):
        n = 0
        size = 0
        for root, _, files in os.walk(path):
            for f in files:
                n += 1
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
        return {"files": n, "mb": round(size / 1048576, 1)}

    return {
        "mode": mode,
        "first_call_s": first,
        "second_call_s": second,
        "inductor_cache": dir_stats(os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")),
        "triton_cache": dir_stats(os.environ.get("TRITON_CACHE_DIR", "")),
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["profile", "stages", "ab", "compile", "explain", "cache"])
    ap.add_argument("--wav", required=True)
    ap.add_argument("--cache-mode", default="dyn")
    a = ap.parse_args()
    raw = Path(a.wav).read_bytes()
    fn = {
        "profile": profile,
        "stages": stages,
        "ab": ab,
        "compile": compile_bench,
        "explain": explain_breaks,
        "cache": lambda r: cache_test(r, a.cache_mode),
    }[a.mode]
    print(json.dumps(fn(raw), indent=1))
