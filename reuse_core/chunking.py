"""Long-file engine: window planning + streaming overlap-add / overlap-save.

Two strategies share the same streaming interface (memmap in/out, bounded RAM):

- **Context-padded chunks** (default in `pipeline.process_audio`): a window of
  length W is fed to the model, but only its central region is kept; the C
  seconds at each end are context the model sees and we discard. Consecutive
  kept regions are contiguous (hop H = W - 2C) and blended over a raised-cosine
  crossfade of F <= 2C seconds. Every output sample is dominated by a window
  in which it sits at least C seconds from the edge, while the compute is
  W / H passes instead of 2. With `full_edges=True` the first and last chunks
  are fed full-length W windows so the model sees the same window length and
  normalization statistics at the file edges as in the middle, and the extra
  coverage is split evenly between the two edge keeps.
- **Hann overlap-add** (`plan_windows` + `run_ola_engine`): 50 %-overlapping
  Hann windows (or any explicit hop), kept for an explicit `--hop` and the
  legacy path.

The model was trained on <10 s clips, so we never feed it more than one
`window` (max 30 s) at a time; peak RAM is independent of file length (a
3-hour file uses the same memory as a 5-second one). Windows whose audio is
entirely below a conservative -55 dBFS RMS skip the model and pass through
(they contribute ~silence anyway).
"""
from __future__ import annotations

import math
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


DEFAULT_CONTEXT_S = 4.0
DEFAULT_CROSSFADE_S = 2.0 * DEFAULT_CONTEXT_S


def context_seconds(window_s: float) -> float:
    """Context per side for a context-padded window: 4 s, scaled down for
    short windows so the hop stays at least half the window."""
    return min(DEFAULT_CONTEXT_S, float(window_s) / 4.0)


@dataclass
class CWindow:
    """One context-padded chunk: input [start, end), keep [keep_start, keep_end)."""

    start: int
    end: int
    keep_start: int
    keep_end: int
    skip: bool = False


def plan_context_windows(env_rms: np.ndarray, sr: int, n_samples: int,
                         window_s: float = 30.0, context_s: float = DEFAULT_CONTEXT_S,
                         env_frame_s: float = 0.1,
                         silence_dbfs: float = -55.0,
                         full_edges: bool = True) -> list[CWindow]:
    """Context-padded chunk plan covering [0, n_samples].

    A file that fits in one window is one flat pass (same as production).
    Otherwise the file is covered by the minimum number of full-length W
    windows: the first and last windows keep as much as possible (up to
    W - C, leaving C seconds of context on the inner side) and the middle
    windows keep H = W - 2C seconds with C seconds of context on each side.
    The extra coverage beyond the middle keeps is split evenly between the
    first and last windows, so the file edges get the same kept length and
    the window grid is centered on the file. With `full_edges=False` the
    first/last chunks are clipped to the file instead (uniform H grid).
    """
    W = int(round(window_s * sr))
    C = int(round(context_s * sr))
    H = W - 2 * C
    if W <= 0:
        raise ValueError(f"window must be positive, got {window_s:g} s")
    if C < 0:
        raise ValueError(f"context must be >= 0, got {context_s:g} s")
    if H <= 0:
        raise ValueError(f"context ({context_s:g} s) must be less than half the "
                         f"window ({window_s:g} s)")
    env_per_frame = max(1, int(round(env_frame_s * sr)))
    thr = 10 ** (silence_dbfs / 20.0)

    def _skip(a: int, b: int) -> bool:
        if not len(env_rms) or b <= a:
            return False
        f0 = min(a // env_per_frame, len(env_rms) - 1)
        f1 = min(max((b - 1) // env_per_frame, f0), len(env_rms) - 1)
        return float(np.max(env_rms[f0:f1 + 1])) < thr

    if n_samples <= W:
        return [CWindow(0, n_samples, 0, n_samples, _skip(0, n_samples))]

    if not full_edges:
        windows: list[CWindow] = []
        i = 0
        while i * H < n_samples:
            ks = i * H
            ke = min((i + 1) * H, n_samples)
            a = max(0, ks - C)
            b = min(n_samples, ke + C)
            windows.append(CWindow(a, b, ks, ke, _skip(a, b)))
            i += 1
        return windows

    max_edge = W - C
    if n_samples <= 2 * max_edge:
        m = 2
    else:
        m = 2 + math.ceil((n_samples - 2 * max_edge) / H)
    edge_total = n_samples - (m - 2) * H
    first = max(C, min(edge_total // 2, max_edge))
    last = edge_total - first
    if last > max_edge:
        last = max_edge
        first = edge_total - last
    keeps = [(0, first)]
    ks = first
    for _ in range(m - 2):
        keeps.append((ks, ks + H))
        ks += H
    keeps.append((ks, n_samples))
    windows = []
    for idx, (ks, ke) in enumerate(keeps):
        if idx == 0:
            a, b = 0, min(n_samples, W)
        elif idx == len(keeps) - 1:
            a, b = max(0, n_samples - W), n_samples
        else:
            a, b = max(0, ks - C), min(n_samples, ke + C)
        windows.append(CWindow(a, b, ks, ke, _skip(a, b)))
    return windows


def _ramp_up(n: int) -> np.ndarray:
    """Complementary raised-cosine ramp 0 -> 1 over n samples."""
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    t = (np.arange(n, dtype=np.float64) + 0.5) / n
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def _window_weight(win: CWindow, n: int, F: int) -> tuple[int, int, np.ndarray]:
    """(lo, hi, weight) for one chunk's output contribution.

    Weight is 1 on the kept region and tapers over F/2 samples at each
    internal boundary; the first chunk has no left taper and the last has no
    right taper. Adjacent weights sum to 1 (for F <= H).
    """
    ks, ke = win.keep_start, win.keep_end
    half = F // 2
    lo = win.start if ks <= 0 else max(win.start, ks - half)
    hi = win.end if ke >= n else min(win.end, ke + half)
    if hi <= lo:
        return lo, hi, np.zeros(0, dtype=np.float32)
    w = np.ones(hi - lo, dtype=np.float32)
    if F > 0:
        if ks > 0:
            # up-ramp over [ks - half, ks - half + F)
            r0 = ks - half
            a = max(lo, r0)
            b = min(hi, r0 + F)
            if b > a:
                ramp = _ramp_up(F)
                w[a - lo:b - lo] *= ramp[a - r0:b - r0]
        if ke < n:
            # down-ramp over [ke - half, ke - half + F)
            r0 = ke - half
            a = max(lo, r0)
            b = min(hi, r0 + F)
            if b > a:
                ramp = _ramp_up(F)
                w[a - lo:b - lo] *= 1.0 - ramp[a - r0:b - r0]
    return lo, hi, w


def context_weights_unity(windows: list[CWindow], n: int, F: int) -> bool:
    """True when a context plan's window weights sum to exactly 1.0 everywhere.

    Contiguous kept regions covering [0, n] with complementary raised-cosine
    ramps (F <= each non-final hop) make adjacent weights r and 1 - r; their
    float32 sum is exactly 1.0 for every float32 r in [0, 1]. The final window
    may keep fewer than F samples: its ramp is truncated at the file end and
    still complements the previous window's down-ramp. When this holds, the
    window sum needs no temp file and the finalize pass needs no division.
    """
    if not windows or n <= 0 or F < 0:
        return False
    if windows[0].keep_start != 0 or windows[-1].keep_end < n:
        return False
    for a, b in zip(windows, windows[1:]):
        if b.keep_start != a.keep_end:
            return False
        if F > a.keep_end - a.keep_start:
            return False
    return True


def run_context_ola(inp, out: np.memmap, sr: int, windows: list[CWindow],
                    enhancer, crossfade_s: float = 0.0, progress=None):
    """Blend context-padded chunks into `out` (memmap, length n).

    `crossfade_s` is the full crossfade length F at each internal boundary
    (0 = hard splice; 2 * context_s = Tukey-style full-margin blend). The
    window sum is kept in a temp memmap so RAM stays bounded for long files.
    """
    n = len(out)
    if not windows:
        return out
    H = windows[0].keep_end - windows[0].keep_start
    F = int(round(max(0.0, crossfade_s) * sr))
    if len(windows) > 1 and H > 0:
        F = min(F, H)
    if len(windows) == 1:
        F = 0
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
            lo, hi, w = _window_weight(win, n, F)
            if hi > lo:
                out[lo:hi] += enhanced[lo - a:hi - a] * w
                wsum[lo:hi] += w
            covered = max(covered, min(win.keep_end, n))
            if progress is not None:
                progress(min(covered / max(n, 1), 1.0))
        _flush(out)
        blk = 1 << 20
        for s0 in range(0, n, blk):
            s1 = min(n, s0 + blk)
            ws = np.asarray(wsum[s0:s1])
            seg = np.asarray(out[s0:s1])
            zero = ws < 1e-8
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
