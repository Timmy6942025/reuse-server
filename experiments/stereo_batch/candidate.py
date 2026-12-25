"""Candidate: batch a stereo file's channels through the model (B=2).

Production `pipeline.process_audio` loops over channels and runs the whole
window plan once per channel (`for c in range(nch): run_context_ola(...)`),
so a stereo file pays two sequential batch=1 forwards per window. This
candidate keeps the same window plan, OLA weights and encode path, but feeds
all channels of a window to the model as one batch=2 forward.

Everything here is an experiment: production code is untouched. If the A/B
shows a >= 10 % gain with identical quality, the batched engine moves into
`reuse_core/chunking.py` + `pipeline.py` + `server_cuda.py`.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from pipeline import (
    OUTPUT_FORMATS,
    _FORMAT_LIMITS,
    _StartPadEnhancer,
    _av_timing,
    _copy_tags,
    _dual_mono_raw,
    _has_video,
    _limit_peak,
    _out_rate,
    _source_tags,
    _start_pad,
    _start_pad_context,
    auto_window,
)
from reuse_core.audio import (
    analyze,
    decode_to_raw,
    encode_from_raw,
    probe,
    recommend_sr,
)
from reuse_core.chunking import (
    _flush,
    _window_weight,
    context_seconds,
    plan_context_windows,
    plan_windows,
    run_context_ola,
    run_ola_engine,
)


def enhance_batch(enh, chunks, sr):
    """Run one model forward for a list of equal-length 1-D float32 chunks.

    Same math and post-processing as `CudaEnhancer.__call__` (STFT -> model ->
    overflow guard -> sweep suppression + iSTFT), with the chunks stacked on
    the batch dimension. Falls back to per-chunk calls for a single chunk or
    when the enhancer uses CUDA graphs / torch.compile (shape-keyed caches).
    """
    if len(chunks) == 1:
        return [enh(chunks[0], sr)]
    if getattr(enh, "use_graphs", False) or getattr(enh, "use_compile", False):
        return [enh(c, sr) for c in chunks]
    import torch

    from reuse_core.stft import mag_phase_stft

    t = torch.tensor(
        np.stack([np.ascontiguousarray(c, dtype=np.float32) for c in chunks]),
        device=enh.device,
    )
    mag, pha = mag_phase_stft(t, sr)
    if enh.amp != "none":
        with enh._autocast():
            amp, ph, _ = enh.model(mag, pha, fused=enh._fused_arg())
        amp, ph = enh._guarded(amp, ph, mag, pha)
    else:
        amp, ph, _ = enh.model(mag, pha)
    out = enh._post(amp, ph, sr, t.shape[1])
    enh.n_chunks += len(chunks)
    enh.seconds_done += sum(len(c) for c in chunks) / float(sr)
    return [out[i].cpu().numpy().astype(np.float32) for i in range(len(chunks))]


class _BatchAdapter:
    """Call `enhance_batch` on a list of chunks (one per channel)."""

    def __init__(self, enh):
        self.enh = enh

    def __call__(self, chunks, sr):
        return enhance_batch(self.enh, chunks, sr)


class _StartPadBatch:
    """Batch-aware `_StartPadEnhancer`: pad every channel's first chunk."""

    def __init__(self, enh, pad):
        self.enh = enh
        self.pad = pad
        self.done = False

    def __call__(self, chunks, sr):
        if self.done or self.pad <= 0 or len(chunks[0]) <= self.pad:
            self.done = True
            return enhance_batch(self.enh, chunks, sr)
        self.done = True
        padded = [np.concatenate([np.asarray(c[:self.pad], dtype=np.float32), c])
                  for c in chunks]
        outs = enhance_batch(self.enh, padded, sr)
        return [o[self.pad:self.pad + len(c)] for o, c in zip(outs, chunks)]


def _fit(enhanced, chunk):
    if len(enhanced) < len(chunk):
        return np.pad(enhanced, (0, len(chunk) - len(enhanced)))
    if len(enhanced) > len(chunk):
        return enhanced[:len(chunk)]
    return enhanced


def run_context_ola_batch(inp, out, sr: int, windows, enhancer,
                          crossfade_s: float = 0.0, progress=None):
    """Channel-batched `run_context_ola`: inp/out are [n, nch] arrays.

    Same window plan, weights and finalize as the per-channel engine; each
    window calls `enhancer([chunk_c for c in range(nch)], sr)` once.
    """
    n = len(out)
    nch = out.shape[1]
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
            chunks = [np.asarray(inp[a:b, c], dtype=np.float32) for c in range(nch)]
            if win.skip:
                enhanced = chunks
            else:
                enhanced = [_fit(np.asarray(e, dtype=np.float32), c)
                            for e, c in zip(enhancer(chunks, sr), chunks)]
            lo, hi, w = _window_weight(win, n, F)
            if hi > lo:
                for c in range(nch):
                    out[lo:hi, c] += enhanced[c][lo - a:hi - a] * w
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
            out[s0:s1] = (seg / ws[:, None]).astype(np.float32)
        _flush(out)
    finally:
        del wsum
        try:
            os.unlink(wsum_path)
        except OSError:
            pass
    return out


def run_ola_engine_batch(inp, out, sr: int, windows, enhancer, progress=None):
    """Channel-batched `run_ola_engine` (Hann overlap-add), inp/out [n, nch]."""
    n = len(out)
    nch = out.shape[1]
    W = windows[0].end - windows[0].start if windows else 0
    if len(windows) == 1 and windows[0].start <= 0 and windows[0].end >= n:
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
            chunks = [np.asarray(inp[a:b, c], dtype=np.float32) for c in range(nch)]
            if win.skip:
                enhanced = chunks
            else:
                enhanced = [_fit(np.asarray(e, dtype=np.float32), c)
                            for e, c in zip(enhancer(chunks, sr), chunks)]
            off = a - win.start
            w = hann_full[off:off + (b - a)]
            for c in range(nch):
                out[a:b, c] += enhanced[c] * w
            wsum[a:b] += w
            covered = max(covered, b)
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
            out[s0:s1] = (seg / ws[:, None]).astype(np.float32)
        _flush(out)
    finally:
        del wsum
        try:
            os.unlink(wsum_path)
        except OSError:
            pass
    return out


def process_audio_batched(enh, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                          silence_skip: bool, report=None, out_fmt: str = "flac",
                          mono: bool = False, start: float = 0.0, end: float = 0.0,
                          out_path: str | None = None, cancel=None):
    """`pipeline.process_audio` with the channels of a window batched (B=nch)."""
    if out_fmt not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {out_fmt!r} "
                         f"(choose from {', '.join(OUTPUT_FORMATS)})")

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")

    d = tempfile.mkdtemp(prefix="reuse_")
    try:
        src = os.path.join(d, "input" + suffix)
        Path(src).write_bytes(audio)
        info = probe(src)
        nch_in = 1 if mono else info.channels
        max_ch = _FORMAT_LIMITS.get(out_fmt, (0, 0))[0]
        if max_ch and nch_in > max_ch:
            raise ValueError(f"{out_fmt} supports at most {max_ch} channels - "
                             "use --mono, flac or m4a")
        if out_fmt == "mp4":
            if not _has_video(src):
                raise ValueError("MP4 output needs a video input - this file has no video stream")
            off, vdur = _av_timing(src)
            if vdur and start >= vdur:
                raise ValueError(f"the crop starts at {start:.2f} s, past the end of the "
                                 f"video ({vdur:.2f} s)")
        if sr <= 0:
            sr, why = recommend_sr(analyze(src))
            if report:
                report("analyzing", sample_rate=sr, reason=why)
        if not 8000 <= sr <= 48000:
            raise ValueError(f"sample rate must be between 8000 and 48000 Hz, got {sr}")
        if window > 30:
            raise ValueError(f"window must be 0 (auto) or 0-30 s, got {window:g}")
        if hop > 0 and window > 0 and hop > window:
            raise ValueError(f"hop ({hop:g} s) must not exceed window ({window:g} s)")
        if report:
            report("decoding", sample_rate=sr, channels=nch_in)
        raw = os.path.join(d, "in.raw")
        _, env, n = decode_to_raw(src, raw, sr, channels=nch_in)
        if n == 0:
            raise ValueError("empty audio input")
        nch = 1 if (nch_in > 1 and not mono and _dual_mono_raw(raw, n, nch_in)) else nch_in
        if nch != nch_in and report:
            report("analyzing", dual_mono=True, channels=nch)
        n0, n1 = 0, n
        if start > 0 or end > 0:
            n0 = max(0, min(n, int(round(start * sr))))
            n1 = n if end <= 0 else max(n0, min(n, int(round(end * sr))))
            if n1 - n0 < 1:
                raise ValueError(f"empty crop: {start:.2f}-{end or n / sr:.2f} s of {n / sr:.2f} s")
            if report:
                report("cropping", start=round(n0 / sr, 2), end=round(n1 / sr, 2))
        n_region = n1 - n0
        use_context = hop <= 0
        if window <= 0:
            window, _auto_hop = auto_window(n_region / sr)
        if use_context:
            context_s = context_seconds(window)
            crossfade_s = 2.0 * context_s
            hop = window - 2.0 * context_s
            win_info = {"windowing": "context", "context": round(context_s, 3),
                        "crossfade": round(crossfade_s, 3)}
        else:
            win_info = {"windowing": "hann"}
        if not 0 < window <= 30:
            raise ValueError(f"window must be 0 (auto) or 0-30 s, got {window:g}")
        if hop > window:
            raise ValueError(f"hop ({hop:g} s) must not exceed window ({window:g} s)")
        if not 8000 <= sr <= 48000:
            raise ValueError(f"sample rate must be between 8000 and 48000 Hz, got {sr}")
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
        if use_context:
            windows = plan_context_windows(env, sr, n_region, window_s=window,
                                           context_s=context_s,
                                           silence_dbfs=-55.0 if silence_skip else -math.inf,
                                           full_edges=True)
            start_pad = _start_pad_context(env, sr, windows, n_region, window)
        else:
            windows = plan_windows(env, sr, n_region, window_s=window, hop_s=hop,
                                   silence_dbfs=-55.0 if silence_skip else -math.inf)
            if silence_skip and windows and windows[0].skip and any(not w.skip for w in windows):
                windows = windows[1:]
            start_pad = _start_pad(env, sr, windows, n_region)
        total_work = max(len(windows) * nch, 1)
        if report:
            report("enhancing", windows_total=len(windows) * nch, windows_done=0,
                   window=window, hop=hop, duration=round(n_region / sr, 1),
                   channels=nch, sample_rate=sr, progress=0.0, **win_info)
        step = max(1, total_work // 50)

        raw_out = os.path.join(d, "out.raw")
        raw_in = np.memmap(raw, dtype=np.float32, mode="r")
        if nch > 1:
            inp = raw_in.reshape(n, nch_in)[n0:n1]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=(n_region, nch))

            def progress(frac):
                check_cancel()
                done = int(round(frac * len(windows))) * nch
                if report and (done % step == 0 or done == total_work):
                    report("enhancing", windows_total=total_work, windows_done=done,
                           window=window, hop=hop, duration=round(n_region / sr, 1),
                           channels=nch, sample_rate=sr, progress=round(frac, 4),
                           processed=round(frac * n_region / sr, 1), **win_info)

            enh_use = _StartPadBatch(enh, start_pad) if start_pad else _BatchAdapter(enh)
            if use_context:
                run_context_ola_batch(inp, out, sr, windows, enh_use,
                                      crossfade_s=crossfade_s, progress=progress)
            else:
                run_ola_engine_batch(inp, out, sr, windows, enh_use, progress=progress)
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
                           processed=round(frac * n_region / sr, 1), **win_info)

            enh_use = _StartPadEnhancer(enh, start_pad) if start_pad else enh
            if use_context:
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
        check_cancel()
        out_rate = _out_rate(out_fmt, info.sample_rate)
        if report:
            report("encoding", channels=nch_in, sample_rate=out_rate)
        if out_fmt == "mp4":
            dst = os.path.join(d, "out.flac")
            final = out_path or os.path.join(d, "out.mp4")
        else:
            dst = final = out_path or os.path.join(d, f"out.{out_fmt}")
        encode_from_raw(raw_out, dst, sample_rate=sr, channels=nch_in, n_frames=n_region,
                        out_sample_rate=out_rate,
                        expected_out_frames=int(round(n_region * out_rate / sr))
                        if out_rate != sr else None)
        tags = _source_tags(src)
        if out_fmt == "mp4":
            mp4 = out_path or os.path.join(d, "out.mp4")
            trim = []
            if n0 > 0 or n1 < n:
                trim = ["-ss", f"{off + n0 / sr:.3f}", "-t", f"{n_region / sr:.3f}"]
            cmd = ["ffmpeg", "-y", "-v", "error", *trim, "-i", src, "-i", dst,
                   "-map", "0:V:0", "-map", "1:a:0"]
            if tags:
                cmd += ["-map_metadata", "0"]
            r = subprocess.run([*cmd, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                                "-shortest", mp4], capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                raise RuntimeError(f"could not mux the video: {r.stderr[-300:]}")
        elif tags:
            _copy_tags(src, dst)
        return final if out_path else Path(final).read_bytes()
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
