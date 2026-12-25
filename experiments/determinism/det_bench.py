#!/usr/bin/env python3
"""In-container measurements for cuDNN determinism (REUS-75).

Measures the cost and quality effect of disabling cuDNN autotuning
(``torch.backends.cudnn.benchmark = False``) and optionally enabling
``torch.use_deterministic_algorithms(True)`` on the production L40S path:

  * 30 s / 48 kHz bf16 window time, median of interleaved runs after warmup;
  * 600 s mono pipeline GPU pass (``process_audio``, 30 s / 15 s, FLAC);
  * same-container quality of benchmark=True vs benchmark=False outputs;
  * fresh-container repeatability (cross-container bit-identity and SI-SDR
    spread vs the fp32 reference).

Run through ``modal_determinism.py``; this module is imported inside the
container.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import statistics
import sys
import time
import wave

import numpy as np

sys.path.insert(0, "/root")


def decode_wav(raw: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(raw), "rb") as w:
        assert w.getsampwidth() == 2, "16-bit PCM expected"
        ch = w.getnchannels()
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch)
    return data, sr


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


def _diff_stats(y: np.ndarray, ref: np.ndarray) -> dict:
    d = np.abs(np.asarray(y, np.float64) - np.asarray(ref, np.float64))
    return {
        "si_sdr": round(si_sdr(y, ref), 2),
        "lsd": round(lsd(y, ref), 3),
        "max_abs": float(d.max()),
        "rms": float(np.sqrt(np.mean(d ** 2))),
        "n_gt_0.01": int((d > 0.01).sum()),
        "n_gt_0.001": int((d > 0.001).sum()),
    }


def _set_flags(torch, benchmark: bool, deterministic: bool = False) -> None:
    torch.backends.cudnn.benchmark = bool(benchmark)
    if deterministic:
        torch.use_deterministic_algorithms(True)
    else:
        torch.use_deterministic_algorithms(False)


def _run_enh(enh, wav, sr):
    if wav.ndim == 1:
        return enh(wav, sr)
    cols = [enh(np.ascontiguousarray(wav[:, c]), sr) for c in range(wav.shape[1])]
    return np.stack(cols, axis=1)


def window_bench(clips: dict[str, bytes], repeats: int = 7) -> dict:
    """30 s window timing (interleaved, warmup handled) + same-container quality."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from server_cuda import CudaEnhancer

    decoded = {name: decode_wav(raw) for name, raw in clips.items()}
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)

    modes = ["bench_true", "bench_false", "det_false"]
    flags = {
        "bench_true": (True, False),
        "bench_false": (False, False),
        "det_false": (False, True),
    }
    det_error = None
    # Probe deterministic algorithms first: if any op rejects it, drop the mode.
    _set_flags(torch, False, True)
    try:
        first_name = next(iter(decoded))
        wav0, sr0 = decoded[first_name]
        _run_enh(enh, wav0, sr0)
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        det_error = f"{type(e).__name__}: {e}"
        modes.remove("det_false")
    finally:
        torch.use_deterministic_algorithms(False)

    # Warmup every mode on the first clip (same 30 s shape as the rest).
    for m in modes:
        _set_flags(torch, *flags[m])
        for _ in range(2):
            _run_enh(enh, wav0, sr0)
        torch.cuda.synchronize()

    times: dict[str, dict[str, list[float]]] = {n: {m: [] for m in modes} for n in decoded}
    outs: dict[str, dict[str, np.ndarray]] = {n: {} for n in decoded}
    for r in range(repeats):
        for name, (wav, sr) in decoded.items():
            order = modes[r % len(modes):] + modes[:r % len(modes)]
            for m in order:
                _set_flags(torch, *flags[m])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = _run_enh(enh, wav, sr)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                times[name][m].append(round(dt, 4))
                if r == 0:
                    outs[name][m] = y

    # Within-mode repeatability: same mode twice in a row on the first clip.
    within = {}
    for m in modes:
        _set_flags(torch, *flags[m])
        a = _run_enh(enh, wav0, sr0)
        b = _run_enh(enh, wav0, sr0)
        torch.cuda.synchronize()
        within[m] = float(np.max(np.abs(a - b)))

    res = {
        "repeats": repeats,
        "modes": modes,
        "deterministic_algorithms_error": det_error,
        "within_mode_max_abs": within,
        "clips": {},
    }
    for name, (wav, sr) in decoded.items():
        entry = {"seconds": round(len(wav) / sr, 2), "modes": {}}
        base = outs[name].get("bench_true")
        for m in modes:
            t = times[name][m]
            y = outs[name][m]
            entry["modes"][m] = {
                "median_s": round(statistics.median(t), 4),
                "min_s": min(t),
                "max_s": max(t),
                "runs_s": t,
                "vs_bench_true": _diff_stats(y, base) if base is not None else None,
            }
        res["clips"][name] = entry
        print(f"[window] {name}: " + "  ".join(
            f"{m} {entry['modes'][m]['median_s']:.4f}s "
            f"(vs true {entry['modes'][m]['vs_bench_true']['si_sdr']:.2f} dB, "
            f"max_abs {entry['modes'][m]['vs_bench_true']['max_abs']:.5f})"
            for m in modes), flush=True)
    return res


def window_fresh(clips: dict[str, bytes], benchmark: bool, repeats: int = 7) -> dict:
    """Fresh-container 30 s window timing + bf16-vs-fp32 quality for one flag."""
    import torch

    from server_cuda import CudaEnhancer

    torch.backends.cudnn.benchmark = bool(benchmark)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    torch.backends.cudnn.benchmark = bool(benchmark)
    decoded = {name: decode_wav(raw) for name, raw in clips.items()}
    first_name = next(iter(decoded))
    wav0, sr0 = decoded[first_name]
    for _ in range(2):
        _run_enh(enh, wav0, sr0)
    torch.cuda.synchronize()
    times: dict[str, list[float]] = {n: [] for n in decoded}
    outs: dict[str, np.ndarray] = {}
    fp32: dict[str, np.ndarray] = {}
    for r in range(repeats):
        for name, (wav, sr) in decoded.items():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            y = _run_enh(enh, wav, sr)
            torch.cuda.synchronize()
            times[name].append(round(time.perf_counter() - t0, 4))
            if r == 0:
                outs[name] = y
                fp32[name] = _run_enh(ref, wav, sr)
    res = {"benchmark": bool(benchmark), "repeats": repeats, "clips": {}}
    for name, (wav, sr) in decoded.items():
        res["clips"][name] = {
            "seconds": round(len(wav) / sr, 2),
            "median_s": round(statistics.median(times[name]), 4),
            "runs_s": times[name],
            "vs_fp32": _diff_stats(outs[name], fp32[name]),
        }
        print(f"[fresh-window] benchmark={benchmark} {name}: median "
              f"{res['clips'][name]['median_s']:.4f}s vs_fp32 "
              f"{res['clips'][name]['vs_fp32']['si_sdr']:.2f} dB", flush=True)
    return res


def pipeline_fresh(clips: dict[str, bytes], benchmark: bool, rounds: int = 2) -> dict:
    """Fresh-container 600 s pipeline GPU pass for one flag setting."""
    import torch

    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    torch.backends.cudnn.benchmark = bool(benchmark)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    torch.backends.cudnn.benchmark = bool(benchmark)
    res = {"benchmark": bool(benchmark), "rounds": rounds, "clips": {}}
    for name, raw in clips.items():
        runs = []
        hashes = []
        for r in range(rounds):
            enh(np.zeros(48000, np.float32), 48000)
            torch.cuda.synchronize()
            timed = _TimedEnh(enh)
            out_path = f"/tmp/{name}.{r}.flac"
            t0 = time.perf_counter()
            process_audio(timed, raw, ".wav", 48000, 30.0, 15.0, True,
                          out_fmt="flac", out_path=out_path)
            wall = time.perf_counter() - t0
            data = open(out_path, "rb").read()
            hashes.append(hashlib.sha256(data).hexdigest())
            runs.append({
                "container_wall_s": round(wall, 2),
                "gpu_pass_s": round(timed.gpu_s, 2),
                "windows": timed.calls,
                "out_bytes": len(data),
                "sha256": hashes[-1],
            })
            print(f"[fresh-pipeline] benchmark={benchmark} {name} r{r}: wall {wall:.2f}s "
                  f"gpu {timed.gpu_s:.2f}s", flush=True)
        res["clips"][name] = {
            "runs": runs,
            "median_gpu_pass_s": round(statistics.median([x["gpu_pass_s"] for x in runs]), 2),
            "median_wall_s": round(statistics.median([x["container_wall_s"] for x in runs]), 2),
            "same_mode_byte_identical": len(set(hashes)) == 1,
        }
    return res


def modes_bench(clips: dict[str, bytes], repeats: int = 5) -> dict:
    """Compare deterministic flag combinations: timing + bf16-vs-fp32 quality."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from server_cuda import CudaEnhancer

    decoded = {name: decode_wav(raw) for name, raw in clips.items()}
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    modes = {
        "bench_true": {"benchmark": True, "cudnn_det": False, "det_algo": False},
        "bench_false": {"benchmark": False, "cudnn_det": False, "det_algo": False},
        "cudnn_det": {"benchmark": False, "cudnn_det": True, "det_algo": False},
        "det_algo": {"benchmark": False, "cudnn_det": False, "det_algo": True},
    }

    def set_flags(cfg):
        torch.backends.cudnn.benchmark = cfg["benchmark"]
        torch.backends.cudnn.deterministic = cfg["cudnn_det"]
        torch.use_deterministic_algorithms(cfg["det_algo"])

    first_name = next(iter(decoded))
    wav0, sr0 = decoded[first_name]
    active = []
    errors = {}
    for m, cfg in modes.items():
        set_flags(cfg)
        try:
            _run_enh(enh, wav0, sr0)
            torch.cuda.synchronize()
            active.append(m)
        except Exception as e:  # noqa: BLE001
            errors[m] = f"{type(e).__name__}: {e}"
    for m in active:
        set_flags(modes[m])
        for _ in range(2):
            _run_enh(enh, wav0, sr0)
        torch.cuda.synchronize()

    times: dict[str, dict[str, list[float]]] = {n: {m: [] for m in active} for n in decoded}
    outs: dict[str, dict[str, np.ndarray]] = {n: {} for n in decoded}
    fp32: dict[str, dict[str, np.ndarray]] = {n: {} for n in decoded}
    for r in range(repeats):
        for name, (wav, sr) in decoded.items():
            order = active[r % len(active):] + active[:r % len(active)]
            for m in order:
                set_flags(modes[m])
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                y = _run_enh(enh, wav, sr)
                torch.cuda.synchronize()
                times[name][m].append(round(time.perf_counter() - t0, 4))
                if r == 0:
                    outs[name][m] = y
                    fp32[name][m] = _run_enh(ref, wav, sr)
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)

    res = {"repeats": repeats, "modes": active, "errors": errors, "clips": {}}
    for name, (wav, sr) in decoded.items():
        entry = {"seconds": round(len(wav) / sr, 2), "modes": {}}
        base = outs[name].get("bench_true")
        for m in active:
            y = outs[name][m]
            entry["modes"][m] = {
                "median_s": round(statistics.median(times[name][m]), 4),
                "runs_s": times[name][m],
                "vs_fp32": _diff_stats(y, fp32[name][m]),
                "vs_bench_true": _diff_stats(y, base) if base is not None else None,
            }
        res["clips"][name] = entry
        print(f"[modes] {name}: " + "  ".join(
            f"{m} {entry['modes'][m]['median_s']:.4f}s "
            f"vs_fp32 {entry['modes'][m]['vs_fp32']['si_sdr']:.2f}dB"
            for m in active), flush=True)
    return res


class _TimedEnh:
    def __init__(self, enh):
        self.enh = enh
        self.gpu_s = 0.0
        self.calls = 0

    def __call__(self, wav, sr):
        import torch

        t0 = time.perf_counter()
        y = self.enh(wav, sr)
        torch.cuda.synchronize()
        self.gpu_s += time.perf_counter() - t0
        self.calls += 1
        return y


def pipeline_bench(clips: dict[str, bytes], rounds: int = 2) -> dict:
    """600 s mono pipeline GPU pass + wall time, benchmark True vs False."""
    import torch

    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    flags = {"bench_true": (True, False), "bench_false": (False, False)}
    modes = ["bench_true", "bench_false"]
    res = {"rounds": rounds, "clips": {}}
    for name, raw in clips.items():
        is_long = len(raw) > 10_000_000
        n_rounds = rounds if is_long else 1
        runs: dict[str, list[dict]] = {m: [] for m in modes}
        out_bytes: dict[str, list[bytes]] = {m: [] for m in modes}
        for r in range(n_rounds):
            order = modes[r % 2:] + modes[:r % 2]
            for m in order:
                _set_flags(torch, *flags[m])
                enh(np.zeros(48000, np.float32), 48000)
                torch.cuda.synchronize()
                timed = _TimedEnh(enh)
                out_path = f"/tmp/{name}.{m}.{r}.flac"
                t0 = time.perf_counter()
                process_audio(timed, raw, ".wav", 48000, 30.0, 15.0, True,
                              out_fmt="flac", out_path=out_path)
                wall = time.perf_counter() - t0
                data = open(out_path, "rb").read()
                out_bytes[m].append(data)
                runs[m].append({
                    "container_wall_s": round(wall, 2),
                    "gpu_pass_s": round(timed.gpu_s, 2),
                    "windows": timed.calls,
                    "out_bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                })
                print(f"[pipeline] {name} {m} r{r}: wall {wall:.2f}s gpu {timed.gpu_s:.2f}s "
                      f"windows {timed.calls} bytes {len(data)}", flush=True)
        entry = {"seconds": None, "modes": {}}
        for m in modes:
            same_mode = all(b == out_bytes[m][0] for b in out_bytes[m][1:])
            entry["modes"][m] = {
                "runs": runs[m],
                "median_gpu_pass_s": round(statistics.median([x["gpu_pass_s"] for x in runs[m]]), 2),
                "median_wall_s": round(statistics.median([x["container_wall_s"] for x in runs[m]]), 2),
                "same_mode_byte_identical": same_mode,
            }
        entry["cross_mode_byte_identical"] = out_bytes["bench_true"][0] == out_bytes["bench_false"][0]
        res["clips"][name] = entry
    return res


def cross_container(clips: dict[str, bytes], benchmark: bool) -> dict:
    """Fresh-container production outputs (bf16 + fp32) for cross-container checks."""
    import torch

    from pipeline import process_audio
    from server_cuda import CudaEnhancer

    torch.backends.cudnn.benchmark = bool(benchmark)
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    ref = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=3)
    torch.backends.cudnn.benchmark = bool(benchmark)
    out = {"benchmark": bool(benchmark), "clips": {}}
    for name, raw in clips.items():
        wav, sr = decode_wav(raw)
        entry = {}
        for label, e in (("bf16", enh), ("fp32", ref)):
            torch.backends.cudnn.benchmark = bool(benchmark)
            y = _run_enh(e, wav, sr)
            entry[f"f32_{label}"] = y.astype(np.float32).tobytes()
            p = f"/tmp/{name}.{label}.wav"
            process_audio(e, raw, ".wav", 48000, 30.0, 15.0, True,
                          out_fmt="wav", out_path=p)
            entry[f"wav_{label}"] = open(p, "rb").read()
        out["clips"][name] = entry
        print(f"[cross] {name} benchmark={benchmark} done", flush=True)
    return out
