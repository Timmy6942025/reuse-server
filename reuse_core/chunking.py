"""Long-file engine: window planning + streaming Hann overlap-add.

Strategy (why not NVIDIA's chunk script, which loads whole files and does a
naive 5 s Hann blend):
- The model was trained on <10 s clips, so we never feed it more than one
  `window` (6 s by default) at a time. Peak RAM is *independent* of file
  length (a 3-hour file uses the same memory as a 5-second one).
- 50 %-overlapping Hann windows are accumulated and divided by the window
  sum, so output is a smooth weighted average of neighbouring model outputs
  everywhere (upstream inference_chunk.py does the same, but in RAM).
- Windows whose audio is entirely below a conservative −55 dBFS RMS skip the
  model and pass through (they contribute ~silence anyway).
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass

import numpy as np


def _flush(arr) -> None:
    """memmap.flush(); plain ndarrays have no flush."""
    f = getattr(arr, "flush", None)
    if f is not None:
        f()


@dataclass
class Window:
    start: int   # may be negative (virtual padding at file head)
    end: int     # may exceed n_samples
    skip: bool = False


def plan_windows(env_rms: np.ndarray, sr: int, n_samples: int,
                 window_s: float = 6.0, hop_s: float = 3.0,
                 env_frame_s: float = 0.1,
                 silence_dbfs: float = -55.0) -> list[Window]:
    """Hann windows covering [0, n_samples] (with virtual head/tail windows so
    coverage weight is ~1 everywhere, including the edges)."""
    W = int(round(window_s * sr))
    hop = max(1, int(round(hop_s * sr)))
    if hop > W:
        raise ValueError(f"hop ({hop_s:g} s) must not exceed window ({window_s:g} s): "
                         "the uncovered gaps would be muted")
    env_per_frame = max(1, int(round(env_frame_s * sr)))
    thr = 10 ** (silence_dbfs / 20.0)
    windows: list[Window] = []
    if n_samples <= W:
        # The whole file fits in one window: process it exactly once, like the
        # upstream HF Space does for short clips (no redundant head/tail
        # windows, no averaging). Weighting is handled by the engine.
        skip = False
        if len(env_rms) and n_samples > 0:
            skip = float(np.max(env_rms)) < thr
        return [Window(0, n_samples, skip)]
    s = -(W // 2)
    while s < n_samples:
        a, b = max(s, 0), min(s + W, n_samples)
        skip = False
        if len(env_rms) and b > a:
            f0 = min(a // env_per_frame, len(env_rms) - 1)
            f1 = min(max((b - 1) // env_per_frame, f0), len(env_rms) - 1)
            skip = float(np.max(env_rms[f0:f1 + 1])) < thr
        windows.append(Window(start=s, end=s + W, skip=skip))
        s += hop
    return windows


def run_ola_engine(inp, out: np.memmap, sr: int, windows: list[Window],
                   enhancer, progress=None):
    """Hann overlap-add accumulation.

    inp/out: 1-D float32 array-like of length n (memmap). The window sum lives
    in a temp memmap so RAM stays bounded for multi-hour files.
    """
    n = len(out)
    W = windows[0].end - windows[0].start if windows else 0
    if len(windows) == 1 and windows[0].start <= 0 and windows[0].end >= n:
        # Single window covers the whole file: no blending needed, flat weight
        # (a Hann would zero the output at both edges).
        hann_full = np.ones(W, dtype=np.float32)
    else:
        hann_full = np.hanning(W).astype(np.float32) if W > 1 else np.ones(1, dtype=np.float32)
    fd, wsum_path = tempfile.mkstemp(prefix="reuse_wsum_", suffix=".raw")
    os.close(fd)
    wsum = np.memmap(wsum_path, dtype=np.float32, mode="w+", shape=n)
    try:
        out[:] = 0
        covered = 0
        for win in windows:
            a, b = max(win.start, 0), min(win.end, n)
            if b <= a:
                continue
            chunk = np.asarray(inp[a:b], dtype=np.float32)
            if win.skip:
                enhanced = chunk
            else:
                enhanced = np.asarray(enhancer(chunk, sr), dtype=np.float32)
                if len(enhanced) < len(chunk):
                    enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
                elif len(enhanced) > len(chunk):
                    enhanced = enhanced[:len(chunk)]
            off = a - win.start
            w = hann_full[off:off + (b - a)]
            out[a:b] += enhanced * w
            wsum[a:b] += w
            covered = max(covered, b)
            if progress is not None:
                progress(min(covered / max(n, 1), 1.0))
        _flush(out)
        # finalize: divide by window sum in blocks (bounded RAM)
        blk = 1 << 20
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            ws = np.asarray(wsum[s0:s1])
            seg = np.asarray(out[s0:s1])
            zero = ws < 1e-8  # hop == window leaves exact zeros at the seams
            if zero.any():
                seg = seg.copy()
                ws = ws.copy()
                seg[zero] = np.asarray(inp[s0:s1])[zero]
                ws[zero] = 1.0
            out[s0:s1] = (seg / ws).astype(np.float32)
        _flush(out)
    finally:
        del wsum
        try:
            os.unlink(wsum_path)
        except OSError:
            pass
    return out
