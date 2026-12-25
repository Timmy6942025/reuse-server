"""Overlap / OLA experiments for RE-USE (REUS-66).

The production engine (`reuse_core.chunking`) runs 50 %-overlapping Hann
windows: every 30 s of audio is processed twice (hop = window / 2), and each
output sample is a weighted average of two windows, dominated by a window in
which it sits at least W/4 (7.5 s) from the window edge.

This module implements the candidate family explored here:

- **Context-padded chunks** (overlap-save): a window of length W is fed to the
  model, but only its central region is kept; the C seconds at each end are
  context that the model sees and we discard.  Consecutive kept regions are
  contiguous (hop H = W - 2C) and are blended over a crossfade of F <= 2C
  seconds (raised-cosine, complementary ramps).  Every output sample is
  therefore dominated by a window in which it is at least C seconds from the
  edge, while the compute is W / H = W / (W - 2C) passes instead of 2.
  With C = 7.5 s and F = 15 s this is mathematically the production Hann OLA
  (up to a 7.5 s shift), which is the sanity check.
- **Lower-overlap Hann** (production engine with hop > W/2): the existing
  `plan_windows` + `run_ola_engine` with a larger hop.
- **No-overlap flat** (C = 0, F = 0): hard splices at window boundaries.

`process_audio_exp` mirrors `pipeline.process_audio` (decode -> crop -> dual
mono -> per-channel engine -> peak limit -> encode) so the experiment measures
the same pipeline as production, only the window planner / OLA engine differs.

Run `python experiments/overlap/chunking_exp.py --selftest` (free, CPU only).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reuse_core.audio import decode_to_raw, encode_from_raw, probe  # noqa: E402
from reuse_core.chunking import Window, plan_windows, run_ola_engine  # noqa: E402

SILENCE_DBFS = -55.0
START_PAD_S = 0.5
START_QUIET_DBFS = -20.0


@dataclass
class CWindow:
    """One context-padded chunk: input [start, end), keep [keep_start, keep_end)."""

    start: int
    end: int
    keep_start: int
    keep_end: int
    skip: bool = False


def plan_context_windows(env_rms: np.ndarray, sr: int, n_samples: int,
                         window_s: float = 30.0, context_s: float = 1.0,
                         env_frame_s: float = 0.1,
                         silence_dbfs: float = SILENCE_DBFS,
                         full_edges: bool = False) -> list[CWindow]:
    """Context-padded chunk plan covering [0, n_samples].

    A file that fits in one window is one flat pass (same as production).
    Otherwise chunk i keeps [i*H, (i+1)*H) and is fed [i*H - C, (i+1)*H + C)
    clipped to the file, with H = W - 2C.  With `full_edges`, the first and
    last chunks are fed full-length W windows ([0, W] and [n - W, n]) instead
    of the shorter clipped windows, so the model sees the same window length
    and normalization statistics at the file edges as in the middle.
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

    windows: list[CWindow] = []
    i = 0
    while i * H < n_samples:
        ks = i * H
        ke = min((i + 1) * H, n_samples)
        if full_edges:
            a = 0 if i == 0 else max(0, ks - C)
            b = n_samples if ke >= n_samples else min(n_samples, ke + C)
            if i == 0:
                b = min(n_samples, W)
            if ke >= n_samples:
                a = max(0, n_samples - W)
        else:
            a = max(0, ks - C)
            b = min(n_samples, ke + C)
        windows.append(CWindow(a, b, ks, ke, _skip(a, b)))
        i += 1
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
    right taper.  Adjacent weights sum to 1 (for F <= H).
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


def run_context_ola(inp, out: np.memmap, sr: int, windows: list[CWindow],
                    enhancer, crossfade_s: float = 0.0, progress=None):
    """Blend context-padded chunks into `out` (memmap, length n).

    `crossfade_s` is the full crossfade length F at each internal boundary
    (0 = hard splice; 2 * context_s = Tukey-style full-margin blend).  The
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
        out.flush()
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
        out.flush()
    finally:
        del wsum
        try:
            os.unlink(wsum_path)
        except OSError:
            pass
    return out


class TimedEnhancer:
    """Wrap an enhancer and record per-call (input seconds, wall seconds)."""

    def __init__(self, enh, sync=None):
        self.enh = enh
        self.sync = sync
        self.calls: list[tuple[float, float]] = []

    def __call__(self, wav, sr):
        if self.sync is not None:
            self.sync()
        t0 = time.perf_counter()
        out = self.enh(wav, sr)
        if self.sync is not None:
            self.sync()
        self.calls.append((len(wav) / float(sr), time.perf_counter() - t0))
        return out


def _start_pad_context(env, sr: int, windows: list[CWindow], n_region: int,
                       window_s: float, frame_s: float = 0.1) -> int:
    """Left-context pad for a quiet first chunk (same idea as pipeline._start_pad).

    The first chunk's output has weight 1 at t=0, so a quiet start would expose
    the model's start-of-chunk transient; prepending 0.5 s of its own start
    moves the transient into the pad, which is trimmed.  Only quiet first
    chunks are padded, and the padded chunk never exceeds the window ceiling.
    """
    if not windows or windows[0].skip:
        return 0
    w0 = windows[0]
    if w0.keep_start != 0:
        return 0
    b0 = min(w0.end, n_region)
    if b0 <= 0 or not len(env):
        return 0
    f = max(1, int(round(frame_s * sr)))
    f1 = min(max((b0 - 1) // f + 1, 1), len(env))
    if float(np.max(env[:f1])) >= 10 ** (START_QUIET_DBFS / 20.0):
        return 0
    ceiling = int(round(window_s * sr)) - b0
    return max(0, min(int(round(START_PAD_S * sr)), b0, ceiling))


def _start_pad_enhancer(enh, pad: int):
    """Pad the first call with a copy of its own start, then trim the pad."""
    if pad <= 0:
        return enh

    class _Pad:
        def __init__(self):
            self.done = False

        def __call__(self, wav, sr):
            if self.done or len(wav) <= pad:
                self.done = True
                return enh(wav, sr)
            self.done = True
            p = np.asarray(wav[:pad], dtype=np.float32)
            out = np.asarray(enh(np.concatenate([p, wav]), sr), dtype=np.float32)
            return out[pad:pad + len(wav)]

    return _Pad()


def process_audio_exp(enh, audio: bytes, suffix: str, sr: int, window: float,
                      hop: float, silence_skip: bool = True, out_fmt: str = "flac",
                      mono: bool = False, start: float = 0.0, end: float = 0.0,
                      out_path: str | None = None, strategy: str = "context",
                      context_s: float = 1.0, crossfade_s: float | None = None,
                      full_edges: bool = False,
                      report=None, cancel=None, stats: dict | None = None):
    """`pipeline.process_audio` with a selectable window planner / OLA engine.

    strategy:
      - "context": context-padded chunks (window, context_s, crossfade_s)
      - "hann": production Hann OLA with the given window/hop
    """
    from pipeline import _StartPadEnhancer, _dual_mono_raw, _limit_peak, _start_pad, auto_window

    if out_fmt not in ("wav", "flac"):
        raise ValueError(f"experiment supports wav/flac, got {out_fmt!r}")
    if strategy not in ("context", "hann"):
        raise ValueError(f"unknown strategy {strategy!r}")

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")

    t_start = time.perf_counter()
    d = tempfile.mkdtemp(prefix="reuse_overlap_")
    try:
        src = os.path.join(d, "input" + suffix)
        Path(src).write_bytes(audio)
        info = probe(src)
        nch_in = 1 if mono else info.channels
        if sr <= 0:
            raise ValueError("experiment requires an explicit sr")
        if not 8000 <= sr <= 48000:
            raise ValueError(f"sample rate must be between 8000 and 48000 Hz, got {sr}")
        raw = os.path.join(d, "in.raw")
        _, env, n = decode_to_raw(src, raw, sr, channels=nch_in)
        t_decode = time.perf_counter()
        if n == 0:
            raise ValueError("empty audio input")
        nch = 1 if (nch_in > 1 and not mono and _dual_mono_raw(raw, n, nch_in)) else nch_in
        n0, n1 = 0, n
        if start > 0 or end > 0:
            n0 = max(0, min(n, int(round(start * sr))))
            n1 = n if end <= 0 else max(n0, min(n, int(round(end * sr))))
            if n1 - n0 < 1:
                raise ValueError("empty crop")
        n_region = n1 - n0
        if window <= 0:
            window, auto_hop = auto_window(n_region / sr)
            if hop <= 0:
                hop = auto_hop
        if strategy == "hann":
            if hop <= 0:
                hop = window / 2
            if hop > window:
                raise ValueError(f"hop ({hop:g} s) must not exceed window ({window:g} s)")
        else:
            if context_s is None:
                context_s = 1.0
            if context_s < 0 or 2 * context_s >= window:
                raise ValueError(f"context ({context_s:g} s) must be < half the "
                                 f"window ({window:g} s)")
            if crossfade_s is None:
                crossfade_s = 2 * context_s
            crossfade_s = min(max(0.0, crossfade_s), 2 * context_s)
        f = max(1, int(round(0.1 * sr)))
        if len(env):
            env = env[n0 // f: max(n0 // f + 1, -(-n1 // f))]
        else:
            m = n_region // f
            if m:
                x = np.memmap(raw, dtype=np.float32, mode="r")
                x = x.reshape(n, nch_in)[n0:n0 + m * f] if nch_in > 1 else x[n0:n0 + m * f]
                if nch_in > 1:
                    x = x.mean(axis=1)
                env = np.sqrt((np.asarray(x).reshape(m, f) ** 2).mean(axis=1))
        if strategy == "context":
            windows = plan_context_windows(env, sr, n_region, window_s=window,
                                           context_s=context_s,
                                           silence_dbfs=SILENCE_DBFS if silence_skip else -math.inf,
                                           full_edges=full_edges)
            start_pad = _start_pad_context(env, sr, windows, n_region, window)
            enh_use = _start_pad_enhancer(enh, start_pad)
        else:
            windows = plan_windows(env, sr, n_region, window_s=window, hop_s=hop,
                                   silence_dbfs=SILENCE_DBFS if silence_skip else -math.inf)
            if silence_skip and windows and windows[0].skip and any(not w.skip for w in windows):
                windows = windows[1:]
            start_pad = _start_pad(env, sr, windows, n_region)
            enh_use = _StartPadEnhancer(enh, start_pad) if start_pad else enh

        total_work = max(len(windows) * nch, 1)
        if report:
            report("enhancing", windows_total=total_work, windows_done=0,
                   window=window, hop=hop, duration=round(n_region / sr, 1),
                   channels=nch, sample_rate=sr, progress=0.0)
        step = max(1, total_work // 50)
        raw_out = os.path.join(d, "out.raw")
        raw_in = np.memmap(raw, dtype=np.float32, mode="r")
        if nch > 1:
            inp = raw_in.reshape(n, nch_in)[n0:n1]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=(n_region, nch))
            for c in range(nch):
                col_in = inp[:, c]

                def progress(frac, c=c):
                    check_cancel()
                    overall = int(round((c + frac) * len(windows)))
                    if report and (overall % step == 0 or overall == total_work):
                        report("enhancing", windows_total=len(windows) * nch,
                               windows_done=int(round((c + frac) * len(windows))),
                               channel=c + 1, window=window, hop=hop,
                               duration=round(n_region / sr, 1), channels=nch,
                               sample_rate=sr, progress=round((c + frac) / nch, 4),
                               processed=round((c + frac) / nch * n_region / sr, 1))

                if strategy == "context":
                    run_context_ola(col_in, out[:, c], sr, windows, enh_use,
                                    crossfade_s=crossfade_s, progress=progress)
                else:
                    run_ola_engine(col_in, out[:, c], sr, windows, enh_use, progress=progress)
            out.flush()
            del out
        else:
            inp = raw_in[n0:n1] if nch_in == 1 else raw_in.reshape(n, nch_in)[n0:n1, 0]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=n_region)

            def progress(frac):
                check_cancel()
                done = int(round(frac * len(windows)))
                if report and (done % step == 0 or done == len(windows)):
                    report("enhancing", windows_total=len(windows), windows_done=done,
                           window=window, hop=hop, duration=round(n_region / sr, 1),
                           channels=1, sample_rate=sr, progress=round(frac, 4),
                           processed=round(frac * n_region / sr, 1))

            if strategy == "context":
                run_context_ola(inp, out, sr, windows, enh_use,
                                crossfade_s=crossfade_s, progress=progress)
            else:
                run_ola_engine(inp, out, sr, windows, enh_use, progress=progress)
            out.flush()
            del out
        del inp
        if nch < nch_in:
            one = np.memmap(raw_out, dtype=np.float32, mode="r", shape=n_region)
            multi_path = os.path.join(d, "out_multi.raw")
            multi = np.memmap(multi_path, dtype=np.float32, mode="w+", shape=(n_region, nch_in))
            for c in range(nch_in):
                multi[:, c] = one
            multi.flush()
            del multi, one
            raw_out = multi_path
        _limit_peak(raw_out, n_region, nch_in)
        t_enhance = time.perf_counter()
        check_cancel()
        dst = out_path or os.path.join(d, f"out.{out_fmt}")
        encode_from_raw(raw_out, dst, sample_rate=sr, channels=nch_in, n_frames=n_region)
        t_encode = time.perf_counter()
        if stats is not None:
            calls = getattr(enh, "calls", None)
            if strategy == "context":
                bounds = [int(w.keep_start) for w in windows[1:]]
            else:
                bounds = [int(w.start) for w in windows[1:]]
            stats.update({
                "strategy": strategy,
                "window_s": window,
                "hop_s": hop,
                "context_s": context_s if strategy == "context" else None,
                "crossfade_s": crossfade_s if strategy == "context" else None,
                "full_edges": bool(full_edges) if strategy == "context" else None,
                "audio_s": round(n_region / sr, 3),
                "channels": nch_in,
                "processed_channels": nch,
                "windows_total": len(windows),
                "windows_run": sum(1 for w in windows if not w.skip),
                "processed_s": round(sum(max(0, min(w.end, n_region) - max(w.start, 0))
                                         for w in windows if not w.skip) / sr * nch, 3),
                "start_pad_s": round(start_pad / sr, 3),
                "boundaries": [b for b in bounds if 0 < b < n_region],
                "decode_s": round(t_decode - t_start, 3),
                "enhance_s": round(t_enhance - t_decode, 3),
                "encode_s": round(t_encode - t_enhance, 3),
                "wall_s": round(t_encode - t_start, 3),
            })
            if calls is not None:
                stats["gpu_s"] = round(sum(c[1] for c in calls), 3)
                stats["enh_calls"] = len(calls)
                stats["enh_input_s"] = round(sum(c[0] for c in calls), 3)
                stats["per_call_s"] = [round(c[1], 4) for c in calls]
        if out_path:
            return out_path
        return Path(dst).read_bytes()
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ selftest

class _EdgeDegradedEnhancer:
    """Fake enhancer: attenuates near the edges of its input (no context)."""

    def __init__(self, edge_s: float = 1.0, sr: int = 1000):
        self.edge_s = edge_s
        self.sr = sr

    def __call__(self, wav, sr):
        x = np.asarray(wav, dtype=np.float32)
        n = len(x)
        e = min(int(round(self.edge_s * sr)), n // 2)
        w = np.ones(n, dtype=np.float32)
        if e > 0:
            ramp = np.linspace(0.0, 1.0, e, dtype=np.float32)
            w[:e] = ramp
            w[-e:] = ramp[::-1]
        return x * w


def selftest() -> int:
    sr = 1000
    n = 60 * sr
    rng = np.random.default_rng(0)
    inp = (rng.standard_normal(n) * 0.1).astype(np.float32)

    # 1. weight partition of unity for every context / crossfade combination
    for W, C, F in [(30, 1, 2), (30, 2, 4), (30, 3, 6), (30, 5, 10), (30, 7.5, 15),
                    (30, 1, 0.1), (30, 1, 0), (20, 1, 2), (10, 1, 2), (30, 0, 0)]:
        wins = plan_context_windows(np.zeros(0), sr, n, window_s=W, context_s=C)
        out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
        run_context_ola(inp, out, sr, wins, lambda x, s: x, crossfade_s=F)
        err = float(np.max(np.abs(np.asarray(out) - inp)))
        assert err < 1e-5, (W, C, F, err)
        del out

    # 2. single-window file is one flat pass, bit-identical with identity
    wins = plan_context_windows(np.zeros(0), sr, 20 * sr, window_s=30, context_s=1)
    assert len(wins) == 1 and wins[0].start == 0 and wins[0].end == 20 * sr
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=20 * sr)
    run_context_ola(inp[:20 * sr], out, sr, wins, lambda x, s: x, crossfade_s=2)
    assert float(np.max(np.abs(np.asarray(out) - inp[:20 * sr]))) < 1e-5
    del out

    # 3. compute accounting: processed seconds <= n * W / (W - 2C), with the
    #    first/last chunks clipped at the file edges
    for C in (0.5, 1.0, 2.0, 3.0, 5.0, 7.5):
        wins = plan_context_windows(np.zeros(0), sr, n, window_s=30, context_s=C)
        proc = sum(w.end - w.start for w in wins) / sr
        expect = n / sr * 30.0 / (30.0 - 2 * C)
        assert proc <= expect + 1e-6, (C, proc, expect)
        assert proc >= n / sr, (C, proc)

    # 4. edge-degraded enhancer: context padding beats no-overlap, and more
    #    context is never worse on the interior
    def interior_err(C, F):
        wins = plan_context_windows(np.zeros(0), sr, n, window_s=30, context_s=C)
        out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
        run_context_ola(inp, out, sr, wins, _EdgeDegradedEnhancer(1.0, sr), crossfade_s=F)
        y = np.asarray(out).copy()
        del out
        # compare against the ideal (identity) on the interior [2 s, n-2 s]
        return float(np.sqrt(np.mean((y[2 * sr:-2 * sr] - inp[2 * sr:-2 * sr]) ** 2)))

    e0 = interior_err(0, 0)
    e05 = interior_err(0.5, 1.0)
    e1 = interior_err(1.0, 2.0)
    e2 = interior_err(2.0, 4.0)
    assert e1 < e05 < e0, (e0, e05, e1)
    assert e2 <= e1 + 1e-6, (e1, e2)

    # 5. silence skip passes the chunk through untouched
    env = np.zeros(60, dtype=np.float32)
    wins = plan_context_windows(env, sr, n, window_s=30, context_s=1)
    assert all(w.skip for w in wins)
    out = np.memmap(tempfile.mktemp(suffix=".raw"), dtype=np.float32, mode="w+", shape=n)
    run_context_ola(inp, out, sr, wins, lambda x, s: (_ for _ in ()).throw(AssertionError("called")),
                    crossfade_s=2)
    assert float(np.max(np.abs(np.asarray(out) - inp))) < 1e-5
    del out

    # 6. start pad: quiet first chunk padded, loud first chunk not
    quiet_env = np.full(600, 10 ** (-40 / 20), dtype=np.float32)
    wins = plan_context_windows(quiet_env, sr, 60 * sr, window_s=30, context_s=1)
    pad = _start_pad_context(quiet_env, sr, wins, 60 * sr, 30.0)
    assert pad == int(0.5 * sr), pad
    loud_env = np.full(600, 10 ** (-10 / 20), dtype=np.float32)
    wins = plan_context_windows(loud_env, sr, 60 * sr, window_s=30, context_s=1)
    assert _start_pad_context(loud_env, sr, wins, 60 * sr, 30.0) == 0
    # 30 s single window has no room for a pad
    wins = plan_context_windows(quiet_env, sr, 30 * sr, window_s=30, context_s=1)
    assert _start_pad_context(quiet_env, sr, wins, 30 * sr, 30.0) == 0

    # 7. timed enhancer records calls
    te = TimedEnhancer(lambda x, s: x)
    te(inp[:100], sr)
    assert len(te.calls) == 1 and abs(te.calls[0][0] - 0.1) < 1e-9

    print("chunking_exp selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="run the free CPU self-test")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
