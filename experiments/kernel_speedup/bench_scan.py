#!/usr/bin/env python3
"""GPU benchmark / profiler for the patched selective scan's fused `fwd_dt`.

Measures the scan's share of the 30 s / 48 kHz window (time 481x256x1501 and
freq 1501x256x512) on an L40S, checks candidate builds against the shipped
extension, and times `fwd_dt` directly at RE-USE's two scan shapes.
"""
from __future__ import annotations

import importlib.util
import io
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import torch

D_MODEL = 256
D_STATE = 16
SHAPES = {
    "time_481x1501": (481, 1501),
    "time_483x1536": (483, 1536),
    "freq_1501x481": (1501, 481),
    "freq_1501x512": (1501, 512),
    "time_483x1503": (483, 1503),
    "freq_1501x483": (1501, 483),
}


def load_ext(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def make_dt_inputs(B: int, L: int, dtype=torch.bfloat16, seed: int = 0):
    """Inputs for fwd_dt: x_dbl [B, 4 + 2*N, L] with dt_x/B/C as views."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    D, N = D_MODEL, D_STATE
    u = torch.randn(B, D, L, device="cuda", dtype=dtype, generator=g)
    x_dbl = torch.randn(B, 4 + 2 * N, L, device="cuda", dtype=dtype, generator=g)
    dt_x = x_dbl[:, :4]
    Bm = x_dbl[:, 4:4 + N].unsqueeze(1)
    Cm = x_dbl[:, 4 + N:].unsqueeze(1)
    dt_w = torch.randn(D, 4, device="cuda", dtype=dtype, generator=g)
    A = -torch.exp(torch.randn(D, N, device="cuda", generator=g) * 0.1)
    Dv = torch.randn(D, device="cuda", generator=g)
    z = torch.randn(B, 2 * D, L, device="cuda", dtype=dtype, generator=g)[:, :D, :]
    db = torch.randn(D, device="cuda", generator=g) * 0.1
    return u, dt_x, dt_w, A, Bm, Cm, Dv, z, db


def run_dt(mod, inp):
    u, dt_x, dt_w, A, Bm, Cm, Dv, z, db = inp
    return mod.fwd_dt(u, dt_x, dt_w, A, Bm, Cm, Dv, z, db, True)[0]


def run_stock_fwd(stock, inp):
    """Stock selective_scan.fwd from the same fused inputs (materializes delta)."""
    u, dt_x, dt_w, A, Bm, Cm, Dv, z, db = inp
    delta = torch.einsum("bkl,dk->bdl", dt_x, dt_w.to(dt_x.dtype)).contiguous()
    return stock.fwd(u, delta, A, Bm.contiguous(), Cm.contiguous(), Dv, z, db.float(), True)[2]


def time_dt(mod, inp, iters: int = 8, warmup: int = 3) -> float:
    for _ in range(warmup):
        run_dt(mod, inp)
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        run_dt(mod, inp)
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def check_dt(shape_names: list[str], cands: dict, base, stock=None) -> dict:
    """Compare each candidate's fwd_dt output against the shipped extension."""
    out = {}
    for key in shape_names:
        B, L = SHAPES[key]
        inp = make_dt_inputs(B, L, dtype=torch.bfloat16, seed=13)
        base_out = run_dt(base, inp).float()
        rec = {}
        for name, mod in cands.items():
            o = run_dt(mod, inp).float()
            d = (o - base_out).abs()
            rec[name] = {
                "max_abs_vs_base": float(d.max()),
                "n_diff": int((d > 0).sum()),
                "numel": int(d.numel()),
            }
            del o, d
        if stock is not None:
            st = run_stock_fwd(stock, inp).float()
            rec["_stock_vs_base_max_abs"] = float((st - base_out).abs().max())
            del st
        out[key] = rec
        del inp, base_out
        torch.cuda.empty_cache()
    return out


def check_fp32(shape_names: list[str], cands: dict, base) -> dict:
    """bf16 quality parity: candidate vs fp32 fwd_dt reference (same inputs)."""
    out = {}
    for key in shape_names:
        B, L = SHAPES[key]
        inp_bf = make_dt_inputs(B, L, dtype=torch.bfloat16, seed=17)
        inp_32 = tuple(t.float() if torch.is_tensor(t) and t.is_floating_point() else t for t in inp_bf)
        ref = run_dt(base, inp_32).float().cpu().numpy()
        rec = {}
        for name, mod in [("base", base)] + list(cands.items()):
            o = run_dt(mod, inp_bf).float().cpu().numpy()
            rec[name] = {"si_sdr_vs_fp32": round(si_sdr(o, ref), 2), "max_abs_vs_fp32": float(np.abs(o - ref).max())}
        out[key] = rec
        del inp_bf, inp_32, ref
        torch.cuda.empty_cache()
    return out


def scan_bench(variants: list[str], shape_names: list[str], repeats: int = 3,
               iters: int = 8, build_root: str = "/builds", base_path: str = "",
               do_check: bool = True, do_fp32: bool = False) -> dict:
    from mamba_ssm.ops import selective_scan_interface as ssi

    stock = ssi.selective_scan_cuda
    base_path = base_path or str(Path(build_root) / "ship" / "selective_scan_cuda_patched.so")
    base = load_ext("selective_scan_cuda_patched", base_path)
    mods = {}
    for v in variants:
        mods[v] = load_ext(f"sscan_{v}", str(Path(build_root) / v / f"sscan_{v}.so"))
    res: dict = {"base_path": base_path, "variants": list(variants)}
    if do_check:
        res["check_vs_base"] = check_dt(shape_names, mods, base, stock)
    if do_fp32:
        res["fp32_quality"] = check_fp32(shape_names, mods, base)
    times = {}
    for key in shape_names:
        B, L = SHAPES[key]
        inp = make_dt_inputs(B, L, dtype=torch.bfloat16, seed=11)
        others = {"base": base, **mods}
        runs = {name: [] for name in others}
        names = list(others)
        for r in range(repeats):
            order = names if r % 2 == 0 else list(reversed(names))
            for name in order:
                runs[name].append(time_dt(others[name], inp, iters=iters))
        base_med = statistics.median(runs["base"])
        times[key] = {name: {"median_ms": round(statistics.median(ts), 3),
                             "speedup": round(base_med / statistics.median(ts), 3),
                             "runs": [round(t, 3) for t in ts]}
                      for name, ts in runs.items()}
        print(f"[scan] {key}: " + "  ".join(
            f"{n} {v['median_ms']:.2f}ms ({v['speedup']:.2f}x)" for n, v in times[key].items()), flush=True)
        del inp
        torch.cuda.empty_cache()
    res["fwd_dt_ms"] = times
    return res


def window_profile(wav_raw: bytes, so_path: str = "", runs: int = 2) -> dict:
    """Profile the 30 s window: total wall and per-scan-call CUDA time."""
    import os
    import server_cuda
    from server_cuda import CudaEnhancer

    if so_path:
        os.environ["REUSE_SCAN_SO"] = so_path
    wav = decode_wav(wav_raw)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out: dict = {"so_path": so_path or server_cuda.PATCHED_SCAN_SO,
                 "patched_scan": bool(enh.patched_scan), "pad_mode": enh.pad_mode,
                 "device": torch.cuda.get_device_name(0)}
    enh(wav, 48000)
    torch.cuda.synchronize()

    from mamba_ssm.ops import selective_scan_interface as ssi
    real_mod = ssi.selective_scan_cuda
    calls: list = []

    class _Proxy:
        def __init__(self, m):
            self._m = m

        def __getattr__(self, k):
            return getattr(self._m, k)

        def fwd_dt(self, *args):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            o = self._m.fwd_dt(*args)
            e.record()
            calls.append((tuple(args[0].shape), s, e))
            return o

    ssi.selective_scan_cuda = _Proxy(real_mod)
    wall = []
    per_shape = {}
    try:
        for _ in range(runs):
            calls.clear()
            torch.cuda.synchronize()
            t0 = time.time()
            y = enh(wav, 48000)
            torch.cuda.synchronize()
            wall.append(round(time.time() - t0, 4))
            torch.cuda.synchronize()
            for shp, s, e in calls:
                per_shape.setdefault(shp, []).append(s.elapsed_time(e))
    finally:
        ssi.selective_scan_cuda = real_mod

    out["wall_s"] = wall
    out["wall_median_s"] = round(statistics.median(wall), 4)
    scan_ms = 0.0
    shapes = {}
    for shp, ts in per_shape.items():
        n_calls = len(ts) // runs
        per_run = statistics.median([sum(ts[i * n_calls:(i + 1) * n_calls]) for i in range(runs)])
        shapes[f"B{shp[0]}_D{shp[1]}_L{shp[2]}"] = {
            "calls_per_window": n_calls,
            "call_ms": round(statistics.median(ts), 3),
            "run_ms": round(per_run, 2),
        }
        scan_ms += per_run
    out["scan_shapes"] = shapes
    out["scan_total_ms_per_window"] = round(scan_ms, 2)
    out["scan_share"] = round(scan_ms / 1000.0 / out["wall_median_s"], 3)
    out["_y_shape"] = list(y.shape)
    return out
