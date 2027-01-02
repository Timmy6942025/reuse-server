"""Audio pipeline shared by the Modal CLI and web paths (no `modal` import).

Uses the shared `reuse_core` engine so the same settings produce the same
kind of output:

- multichannel input is processed per channel (upstream behaviour) and stays
  multichannel; channels carrying the same signal (dual mono) are detected and
  processed once, keeping the layout, since that is lossless and half the work;
  `mono=True` forces a mean mixdown instead,
- silence-skipping windows pass through untouched,
- by default the file is split into context-padded chunks (window W, context
  C = min(4 s, W/4) each side, raised-cosine crossfade F = 2C, full-length
  edge windows with the extra coverage split evenly between the two edges;
  30 s window -> 22 s hop = 1.364 passes instead of 2), blended by the shared
  overlap-save engine; an explicit `hop` selects the legacy 50 %-overlapping
  Hann windows instead,
- the output is resampled back to the source sample rate and trimmed to the
  source length, so the file keeps its original rate/channel layout.

Everything here runs in the Modal container; only the enhancer is platform
specific (`server_cuda.CudaEnhancer` on the GPU path).
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from reuse_core.audio import (
    analyze,
    decode_to_raw,
    encode_from_raw,
    probe,
    recommend_sr,
)
from reuse_core.chunking import (
    _window_weight,
    context_seconds,
    context_weights_unity,
    plan_context_windows,
    plan_windows,
    run_context_ola,
    run_ola_engine,
)


def auto_window(duration_s: float) -> tuple[float, float]:
    """Best window for a file: the largest the GPU handles safely (30 s at
    48 kHz on L40S), but never more than the file needs - so short clips run as
    one exact pass and long files get maximal context per pass. 50 % overlap."""
    w = min(max(6.0, float(duration_s)), 30.0)
    return w, w / 2


# Start-of-chunk context: the first window of a long file is a half-window
# [0, W/2] fed to the model with no left context. When that chunk is quiet
# (room tone, hum, a steady tone), the model emits a short near-full-scale
# transient at ~15 ms before settling into suppression. Padding the first
# chunk with 0.5 s of its own start moves the transient into the pad, which
# is trimmed off; later windows are untouched, so the body is bit-identical.
# Only quiet first chunks are padded: normal speech starts are left alone.
_START_PAD_S = 0.5
_START_QUIET_DBFS = -20.0


class _StartPadEnhancer:
    """Pad the first chunk with a copy of its own start, then trim the pad."""

    def __init__(self, enh, pad: int):
        self.enh = enh
        self.pad = pad
        self.done = False

    def __call__(self, wav, sr):
        if self.done or self.pad <= 0 or len(wav) <= self.pad:
            self.done = True
            return self.enh(wav, sr)
        self.done = True
        pad = np.asarray(wav[:self.pad], dtype=np.float32)
        out = np.asarray(self.enh(np.concatenate([pad, wav]), sr), dtype=np.float32)
        return out[self.pad:self.pad + len(wav)]


def _start_pad(env, sr: int, windows, n_region: int, frame_s: float = 0.1) -> int:
    """Left-context samples to prepend to the first window's chunk, or 0.

    Only the head half-window (or the single window of a short file) is
    eligible, and only when its chunk is quiet: the loudest 0.1 s frame is
    below -20 dBFS. Normal speech starts stay bit-identical. The padded chunk
    never exceeds the 30 s window ceiling.
    """
    if not windows or windows[0].skip:
        return 0
    if not (windows[0].start < 0 or len(windows) == 1):
        return 0
    b0 = min(windows[0].end, n_region)
    if b0 <= 0 or not len(env):
        return 0
    f = max(1, int(round(frame_s * sr)))
    f1 = min(max((b0 - 1) // f + 1, 1), len(env))
    if float(np.max(env[:f1])) >= 10 ** (_START_QUIET_DBFS / 20.0):
        return 0
    ceiling = int(round(30.0 * sr)) - b0
    return max(0, min(int(round(_START_PAD_S * sr)), b0, ceiling))


def _start_pad_context(env, sr: int, windows, n_region: int, window_s: float,
                       frame_s: float = 0.1) -> int:
    """Left-context samples to prepend to the first context chunk, or 0.

    Same idea as `_start_pad`: only a quiet first chunk is padded, and the
    padded chunk never exceeds the window ceiling. A full-length edge window
    already fills the ceiling, so long files are not padded; a short file
    (one flat pass) is padded like the Hann path.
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
    if float(np.max(env[:f1])) >= 10 ** (_START_QUIET_DBFS / 20.0):
        return 0
    ceiling = int(round(window_s * sr)) - b0
    return max(0, min(int(round(_START_PAD_S * sr)), b0, ceiling))


def _has_video(path: str) -> bool:
    # V selects real video streams, not attached pictures (cover art)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0",
                        "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=30)
    return bool(r.stdout.strip())


def _video_timing(path: str) -> tuple[float, float, float]:
    """(audio stream start, video stream start, real video duration).

    The audio crop is computed on the decoded audio timeline, which starts at
    the audio stream's start_time - not at container 0 - so seeking the picture
    must add it. A video shorter than the crop has to be caught, not truncated.
    """
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,start_time,duration:stream_disposition=attached_pic",
         "-of", "json", path], capture_output=True, text=True, timeout=30)
    start, vstart, vdur = 0.0, 0.0, 0.0
    try:
        streams = json.loads(r.stdout or "{}").get("streams") or []
    except ValueError:
        return start, vstart, vdur
    audio_seen = False
    video_seen = False
    for s in streams:
        kind = s.get("codec_type")
        if kind == "audio" and not audio_seen:
            audio_seen = True
            try:
                start = float(s.get("start_time") or 0.0)
            except (TypeError, ValueError):
                start = 0.0
        if kind == "video" and not video_seen and not (s.get("disposition") or {}).get("attached_pic"):
            video_seen = True
            try:
                vstart = float(s.get("start_time") or 0.0)
            except (TypeError, ValueError):
                vstart = 0.0
            try:
                vdur = float(s.get("duration") or 0.0)
            except (TypeError, ValueError):
                vdur = 0.0
    return start, vstart, vdur


def _av_timing(path: str) -> tuple[float, float]:
    """(audio stream start in the container, real video duration)."""
    start, _vstart, vdur = _video_timing(path)
    return start, vdur


# Lossy codecs pad the decoded audio past the video by up to one frame
# (AAC priming/padding, MP3 reservoir); allow that plus a small margin so a
# normal video is not rejected, while a crop that would lose real audio is.
_AUDIO_FRAME_SAMPLES = {"aac": 1024, "mp3": 1152, "mp2": 1152, "ac3": 1536,
                        "eac3": 1536, "opus": 960, "vorbis": 4096, "alac": 4096}


def _mp4_end_tolerance(codec: str, sample_rate: int) -> float:
    pad = _AUDIO_FRAME_SAMPLES.get(codec, 0) / max(1, sample_rate)
    return max(0.1, pad + 0.05)


def _dual_mono_raw(raw: str, n: int, nch: int) -> bool:
    """True when every channel carries the same signal (bounded subsample).

    Same -50 dB margin as the batch audit: real dual mono cancels to near
    digital silence, true stereo never does. Costs one strided memmap read.
    """
    if nch < 2 or n <= 0:
        return False
    x = np.memmap(raw, dtype=np.float32, mode="r", shape=(n, nch))
    step = max(1, n // 200_000)  # at most ~200k frames: bounded work
    s = np.nan_to_num(np.asarray(x[::step]), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.abs(s).max())
    if peak <= 0:
        return True  # pure silence: one pass is plenty
    diff = max(float(np.abs(s[:, c] - s[:, 0]).max()) for c in range(1, nch))
    return diff <= peak * 10 ** (-50 / 20)


def _limit_peak(raw_path: str, n: int, nch: int, ceiling: float = 0.999) -> float:
    """Scale an output that overshoots full scale back inside [-1, 1].

    The model can produce a rare transient above 1.0 (for example a
    start-of-chunk burst on loud non-speech noise); PCM encoders hard-clip
    that to full scale. Scaling the whole file by one constant keeps the
    waveform shape and only runs when the encoder would otherwise clip.
    Non-finite samples (NaN/inf from a degenerate input) are zeroed first so
    they cannot poison the peak or survive into the output.
    Returns the gain applied (1.0 when the output already fits).
    """
    if n <= 0:
        return 1.0
    x = np.memmap(raw_path, dtype=np.float32, mode="r+",
                  shape=(n, nch) if nch > 1 else (n,))
    blk = 1 << 20
    peak = 0.0
    dirty = False
    for s0 in range(0, n, blk):
        a = np.asarray(x[s0:s0 + blk])
        finite = np.isfinite(a)
        if not finite.all():
            dirty = True
            a = np.where(finite, a, 0.0).astype(np.float32)
            x[s0:s0 + blk] = a
        if a.size:
            peak = max(peak, float(np.abs(a).max()))
    if peak <= 1.0:
        if dirty:
            x.flush()
        del x
        return 1.0
    gain = ceiling / peak
    for s0 in range(0, n, blk):
        x[s0:s0 + blk] = (np.asarray(x[s0:s0 + blk]) * gain).astype(np.float32)
    x.flush()
    del x
    return gain


OUTPUT_FORMATS = ("wav", "flac", "mp3", "m4a", "mp4")

# Encoder ceilings per format: (max channels, max sample rate).
# libmp3lame accepts 2 channels / 48 kHz; aac accepts 8 / 96 kHz; flac tops
# out at 8 channels; wav carries whatever it is given. Checked before the GPU
# pass so an impossible request fails in milliseconds instead of after a full
# window pass.
_FORMAT_LIMITS = {"mp3": (2, 48000), "m4a": (8, 96000), "mp4": (8, 96000),
                  "flac": (8, 655350)}

# Sample rates each lossy encoder accepts; anything else is snapped to the
# nearest supported rate (clamped to the encoder's range) before encoding.
_MP3_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
_AAC_RATES = (7350, 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100,
              48000, 64000, 88200, 96000)
_FORMAT_RATES = {"mp3": _MP3_RATES, "m4a": _AAC_RATES, "mp4": _AAC_RATES}


def _out_rate(out_fmt: str, src_rate: int) -> int:
    """Output sample rate for `out_fmt`: the source rate, snapped to the
    encoder's supported set (clamped to its range, then nearest)."""
    rates = _FORMAT_RATES.get(out_fmt)
    if not rates:
        return src_rate
    if src_rate <= rates[0]:
        return rates[0]
    if src_rate >= rates[-1]:
        return rates[-1]
    return min(rates, key=lambda r: (abs(r - src_rate), r))


_TAG_KEYS = ("title", "artist", "album", "albumartist", "album_artist", "date",
             "genre", "track", "disc", "comment", "composer")


def _source_tags(path: str) -> dict:
    """The source's user-visible tags (title/artist/album/...), if any."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags",
                        "-of", "json", path], capture_output=True, text=True, timeout=30)
    try:
        tags = json.loads(r.stdout or "{}").get("format", {}).get("tags") or {}
    except ValueError:
        return {}
    return {k: v for k, v in tags.items() if k.lower() in _TAG_KEYS and v}


def _copy_tags(src: str, dst: str) -> None:
    """Carry the source's tags onto the encoded file (remux, no re-encode)."""
    root, ext = os.path.splitext(dst)
    tagged = root + ".tagged" + ext  # ffmpeg picks the muxer from the suffix
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", dst, "-i", src,
                        "-map", "0", "-map_metadata", "1", "-c", "copy", tagged],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode == 0 and os.path.getsize(tagged) > 0:
        os.replace(tagged, dst)
    else:  # tagging is a bonus: never fail an otherwise good encode over it
        try:
            os.unlink(tagged)
        except OSError:
            pass


def _mux_mp4_copy(src: str, audio_path: str, dst: str, *, off: float,
                  n0: int, n_region: int, n_total: int, sr: int,
                  video_unknown: bool, tags: dict) -> None:
    """Put enhanced AAC audio (`audio_path`) under the source picture (copy).

    The audio is already cropped to `n_region` and starts at time 0; the
    picture is trimmed/offset only when the user cropped. Video is stream-copied
    and audio is stream-copied too: encoding the AAC once in `process_audio` or
    during the GPU pass in `process_audio_stream` avoids a slower second encode.
    """
    trim = []
    if n0 > 0 or n0 + n_region < n_total:
        # audio time starts at the stream's start_time, not container 0
        trim = ["-ss", f"{off + n0 / sr:.3f}", "-t", f"{n_region / sr:.3f}"]
    # no crop: the enhanced track starts at audio time 0, which sits at
    # container time `off`; keep it there so the picture stays in sync
    delay = ["-itsoffset", f"{off:.3f}"] if off and not trim else []
    cmd = ["ffmpeg", "-y", "-v", "error", *trim, "-i", src, *delay, "-i", audio_path,
           "-map", "0:V:0", "-map", "1:a:0"]
    if tags:
        cmd += ["-map_metadata", "0"]  # keep the clip's own title/artist/...
    # No -shortest: with -c:v copy it can drop trailing video packets
    # when the audio track ends a moment before the last video frame.
    # The enhanced track is already cropped to n_region, so lengths match.
    cap = ["-shortest"] if video_unknown else []  # unknown video length: cap to picture
    r = subprocess.run([*cmd, *cap, "-c:v", "copy", "-c:a", "copy", dst],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"could not mux the video: {r.stderr[-300:]}")


def process_audio(enh, audio: bytes | None, suffix: str, sr: int, window: float, hop: float,
                  silence_skip: bool, report=None, out_fmt: str = "flac",
                  mono: bool = False, start: float = 0.0, end: float = 0.0,
                  out_path: str | None = None, cancel=None,
                  audio_path: str | None = None):
    """Compressed audio in, enhanced audio out (shared by the CLI and web paths).

    sr <= 0 picks the rate from the content (reuse_core.audio.recommend_sr). window/hop <= 0 select
    automatically. start/end (seconds, end=0 = to the end of the file) crop the
    input: only that range is enhanced and returned, like the upstream demo's
    trim. `report(stage, **info)` receives real progress events (used by the
    web job telemetry).

    Returns the encoded bytes, or - when `out_path` is given - writes the file
    there and returns that path, so a large result never has to sit in RAM.
    `cancel` (a threading.Event) is checked every window so a disconnected
    client stops burning GPU within one window.
    """
    if out_fmt not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {out_fmt!r} "
                         f"(choose from {', '.join(OUTPUT_FORMATS)})")

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")

    d = tempfile.mkdtemp(prefix="reuse_")
    try:
        src = os.path.join(d, "input" + suffix)
        if audio_path:
            import shutil as _shutil
            _shutil.copyfile(audio_path, src)  # never buffer a huge file in RAM
        elif audio is not None:
            Path(src).write_bytes(audio)
        else:
            raise ValueError("no audio input")
        info = probe(src)
        nch_in = 1 if mono else info.channels
        max_ch = _FORMAT_LIMITS.get(out_fmt, (0, 0))[0]
        if max_ch and nch_in > max_ch:
            hint = "wav" if out_fmt == "flac" else "flac or m4a"
            raise ValueError(f"{out_fmt} supports at most {max_ch} channels - "
                             f"use --mono or {hint}")
        video_end = None
        video_unknown = False
        mp4_tol = 0.1
        if out_fmt == "mp4":
            # two cheap ffprobes, so an audio-only "mp4" never pays for a GPU pass
            if not _has_video(src):
                raise ValueError("MP4 output needs a video input - this file has no video stream")
            off, vstart, vdur = _video_timing(src)
            video_unknown = not vdur
            if vdur:
                video_end = max(0.0, vstart + vdur - off)
                mp4_tol = _mp4_end_tolerance(info.codec, info.sample_rate)
                if start >= video_end:
                    raise ValueError(f"the crop starts at {start:.2f} s, past the end of the "
                                     f"video ({video_end:.2f} s)")
        if sr <= 0:
            # only the content edge and native rate pick the rate: the speech
            # metrics cost several seconds on a long file and are unused here
            sr, why = recommend_sr(analyze(src, speech=False))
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
        # identical channels are one signal: process it once (lossless) and keep
        # the source layout on the way out - the expensive part is the GPU pass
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
        if video_end is not None and n1 / sr > video_end + mp4_tol:
            # A suggested crop can round slightly past the video duration; clamp
            # it instead of failing the whole job (the tolerance above already
            # covers encoder frame padding).
            clamped = min(n, int(round((video_end + mp4_tol) * sr)))
            if clamped > n0 and (n1 - clamped) * (1.0 / sr) <= mp4_tol + 0.25:
                n1 = clamped
            else:
                raise ValueError(f"the crop ends at {n1 / sr:.2f} s, past the end of the "
                                 f"video ({video_end:.2f} s)")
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
                # The head window is a half-window [0, W/2] whose Hann peak sits at
                # t=0: passing its quiet intro through would dominate the OLA over
                # the first half-window, so the first ~1 s sounds unenhanced. Drop
                # it instead and let the next window cover the start with its own
                # (enhanced) output. A wholly silent file still skips every window.
                windows = windows[1:]
            start_pad = _start_pad(env, sr, windows, n_region)
        total_work = max(len(windows) * nch, 1)
        if report:
            report("enhancing", windows_total=len(windows) * nch, windows_done=0,
                   window=window, hop=hop, duration=round(n_region / sr, 1),
                   channels=nch, sample_rate=sr, progress=0.0, **win_info)
        step = max(1, total_work // 50)  # ~50 telemetry updates per job: a smooth meter

        raw_out = os.path.join(d, "out.raw")
        raw_in = np.memmap(raw, dtype=np.float32, mode="r")
        if nch > 1:
            inp = raw_in.reshape(n, nch_in)[n0:n1]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=(n_region, nch))
            for c in range(nch):
                col_in = inp[:, c]  # strided view: RAM stays independent of file length

                def progress(frac, c=c):
                    check_cancel()  # per window, not per telemetry gate
                    overall = int(round((c + frac) * len(windows)))
                    if report and (overall % step == 0 or overall == total_work):
                        report("enhancing", windows_total=len(windows) * nch,
                               windows_done=int(round((c + frac) * len(windows))),
                               channel=c + 1, window=window, hop=hop, duration=round(n_region / sr, 1),
                               channels=nch, sample_rate=sr,
                               progress=round((c + frac) / nch, 4),
                               processed=round((c + frac) / nch * n_region / sr, 1),
                               **win_info)

                # write straight into the channel's strided view of out.raw:
                # bit-identical to a per-channel temp file, without the copy
                enh_use = _StartPadEnhancer(enh, start_pad) if start_pad else enh
                if use_context:
                    run_context_ola(col_in, out[:, c], sr, windows, enh_use,
                                    crossfade_s=crossfade_s, progress=progress)
                else:
                    run_ola_engine(col_in, out[:, c], sr, windows, enh_use,
                                   progress=progress)
            out.flush()
            del out
        else:
            # one signal: the only channel, or one channel of an identical set
            inp = raw_in[n0:n1] if nch_in == 1 else raw_in.reshape(n, nch_in)[n0:n1, 0]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=n_region)

            def progress(frac):
                check_cancel()  # per window, not per telemetry gate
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
            # dual mono: repeat the one processed channel into the source layout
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
        out_rate = _out_rate(out_fmt, info.sample_rate)  # snap to the encoder's rate table
        if report:
            report("encoding", channels=nch_in, sample_rate=out_rate)
        if out_fmt == "mp4":
            # encode AAC once (m4a temp), then stream-copy picture + sound into MP4:
            # encoding FLAC first and re-encoding AAC during the mux burned CPU
            # on the GPU container for no quality gain.
            audio_dst = os.path.join(d, "out.m4a")
            final = out_path or os.path.join(d, "out.mp4")
        else:
            audio_dst = final = out_path or os.path.join(d, f"out.{out_fmt}")
        encode_from_raw(raw_out, audio_dst, sample_rate=sr, channels=nch_in, n_frames=n_region,
                        out_sample_rate=out_rate,
                        expected_out_frames=int(round(n_region * out_rate / sr))
                        if out_rate != sr else None)
        tags = _source_tags(src)
        if out_fmt == "mp4":
            _mux_mp4_copy(src, audio_dst, final, off=off, n0=n0, n_region=n_region,
                          n_total=n, sr=sr, video_unknown=video_unknown, tags=tags)
        elif tags:
            _copy_tags(src, audio_dst)
        return final if out_path else Path(final).read_bytes()
    finally:
        # release every memmap before removing the temp dir (Windows cannot
        # unlink a mapped file, and ignore_errors would leak the whole dir)
        if "inp" in locals():
            del inp
        if "out" in locals():
            del out
        if "multi" in locals():
            del multi
        if "one" in locals():
            del one
        if "raw_in" in locals():
            del raw_in
        import shutil
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Streaming encode/transfer (REUS-69/73)
# ---------------------------------------------------------------------------

STREAM_CHUNK = 2 * 1048576
STREAM_HEADER_PATCH = 4096
_STREAM_BLK = 1 << 20


class _StreamEncoder:
    """ffmpeg reading float32 from stdin, writing the encoded file; a writer
    thread feeds ffmpeg so the GPU pass never blocks on the pipe, and a reader
    thread tails the file and emits chunks as they appear."""

    def __init__(self, out_path: str, sr: int, channels: int, out_fmt: str,
                 chunk_sink, chunk_size: int | None = None,
                 out_rate: int | None = None, expected_out_frames: int | None = None):
        import queue
        import threading

        self.out_path = out_path
        self.chunk_sink = chunk_sink
        self.chunk_size = STREAM_CHUNK if chunk_size is None else chunk_size
        self.chunks = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._aborted = False
        self._failed = False
        self._sink_error: str | None = None
        self._err = tempfile.TemporaryFile()
        self._q: queue.Queue = queue.Queue(maxsize=8)
        codec = {"flac": "flac", "wav": "pcm_f32le",
                 "mp3": "libmp3lame", "m4a": "aac"}[out_fmt]
        resamp = []
        if out_rate and out_rate != sr:
            resamp = ["-ar", str(out_rate)]
            if expected_out_frames is not None:
                resamp += ["-af", f"aresample={out_rate},atrim=end_sample={expected_out_frames},"
                                  f"apad=whole_len={expected_out_frames},asetpts=N/SR/TB"]
        cmd = ["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ac", str(channels),
               "-ar", str(sr), "-i", "pipe:0", *resamp, "-c:a", codec, out_path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL,
                                     stderr=self._err)
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()
        self._reader = threading.Thread(target=self._tail, daemon=True)
        self._reader.start()

    def _write_loop(self):
        while True:
            arr = self._q.get()
            if arr is None:
                break
            with self._lock:
                if self._aborted:
                    continue
            try:
                a = np.ascontiguousarray(arr, dtype=np.float32)
                self.proc.stdin.write(memoryview(a).cast("B"))
            except (BrokenPipeError, OSError):
                with self._lock:
                    if not self._aborted:
                        self._failed = True
                    self._aborted = True
                break
            except ValueError:
                with self._lock:
                    self._aborted = True
                break
        try:
            self.proc.stdin.close()
        except Exception:
            pass

    def _tail(self):
        import time

        path = self.out_path
        while not os.path.exists(path) and not self._stop.is_set():
            time.sleep(0.005)
        if not os.path.exists(path):
            return
        buf = bytearray()
        idx = 0
        try:
            with open(path, "rb") as fh:
                while True:
                    data = fh.read(self.chunk_size - len(buf))
                    if data:
                        buf.extend(data)
                        while len(buf) >= self.chunk_size:
                            self.chunk_sink(("chunk", idx, 0, bytes(buf[:self.chunk_size])))
                            del buf[:self.chunk_size]
                            idx += 1
                        continue
                    if self._stop.is_set():
                        data = fh.read()
                        if data:
                            buf.extend(data)
                        break
                    time.sleep(0.01)
            if buf:
                self.chunk_sink(("chunk", idx, 0, bytes(buf)))
                idx += 1
        except Exception as e:  # noqa: BLE001 - surfaced by finish()
            self._sink_error = f"{type(e).__name__}: {e}"
        self.chunks = idx

    def write(self, arr):
        with self._lock:
            if self._aborted:
                return
        try:
            self._q.put(arr)
        except Exception:
            pass

    @property
    def failed(self) -> bool:
        return self._failed

    def error_text(self) -> str:
        try:
            self._err.seek(0)
            return self._err.read()[-500:].decode(errors="replace")
        except Exception:
            return ""

    def abort(self):
        with self._lock:
            first = not self._aborted
            self._aborted = True
        if first:
            # terminate first: it closes the pipe's read end, so a writer
            # blocked on a full pipe fails instead of holding the stdin lock
            try:
                self.proc.terminate()
            except Exception:
                pass
        try:
            self._q.put_nowait(None)  # unblock the writer if it is waiting for work
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self._writer.join(timeout=5)
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self._stop.set()
        self._reader.join(timeout=5)
        try:
            self._err.close()
        except Exception:
            pass

    def finish(self) -> bytes:
        with self._lock:
            aborted = self._aborted
        if not aborted:
            try:
                self._q.put(None)
            except Exception:
                pass
        self._writer.join()
        rc = self.proc.wait()
        err = self.error_text()
        self._stop.set()
        self._reader.join()
        try:
            self._err.close()
        except Exception:
            pass
        if rc != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err}")
        if self._aborted:
            raise RuntimeError("ffmpeg encoder stopped early")
        if self._sink_error:
            raise RuntimeError(f"chunk sink failed: {self._sink_error}")
        with open(self.out_path, "rb") as fh:
            return fh.read(STREAM_HEADER_PATCH)


def _emit_file_chunks(path: str, chunk_sink, chunk_size: int | None = None) -> int:
    """Emit an already-encoded file as ("chunk", i, total, data) tuples."""
    chunk_size = STREAM_CHUNK if chunk_size is None else chunk_size
    size = os.path.getsize(path)
    total = max(1, -(-size // chunk_size))
    with open(path, "rb") as fh:
        for i in range(total):
            chunk_sink(("chunk", i, total, fh.read(chunk_size)))
    return total


def process_audio_stream(enh, audio: bytes, suffix: str, sr: int, window: float,
                         hop: float, silence_skip: bool, report=None,
                         out_fmt: str = "flac", mono: bool = False,
                         start: float = 0.0, end: float = 0.0,
                         out_path: str | None = None, cancel=None,
                         chunk_sink=None):
    """Streaming variant of process_audio.

    Finalizes OLA regions as soon as no future window can touch them, feeds
    them to a streaming ffmpeg encoder, and emits ("chunk", i, 0, data) tuples
    through `chunk_sink` while the GPU pass is still running. Returns a dict
    {"path", "header", "chunks", "restarted", "size", "gpu_pass_s"}; the caller
    sends the final header in a done event so the client can patch the first
    bytes (ffmpeg writes total-samples/MD5/RIFF sizes when it closes the file).
    `gpu_pass_s` is the GPU-pass time (None on the non-streaming fallback).
    Windowing matches process_audio: context-padded chunks by default
    (hop <= 0) and Hann overlap-add for an explicit hop.

    MP4 streams its AAC track during the GPU pass too, then stream-copies the
    picture into the finished MP4 (chunks are emitted once the mux is done).
    Falls back to the non-streaming process_audio for inputs that do not
    stream (dual mono, tagged non-MP4 sources) and emits the finished file's
    chunks with a known total. Resampled output (processing rate != source
    rate) streams too: the encoder resamples and trims/pads to the exact
    source duration. Pass `out_path` when the encoded file should outlive the
    call (otherwise it lives in the temp directory and is removed on return).
    """
    import shutil
    import time

    if chunk_sink is None:
        raise ValueError("chunk_sink is required")
    orig_window, orig_hop = window, hop

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("cancelled")

    if out_fmt not in OUTPUT_FORMATS:
        raise ValueError(f"unknown output format {out_fmt!r} "
                         f"(choose from {', '.join(OUTPUT_FORMATS)})")

    d = tempfile.mkdtemp(prefix="reuse_")
    try:
        src = os.path.join(d, "input" + suffix)
        Path(src).write_bytes(audio)
        info = probe(src)
        nch_in = 1 if mono else info.channels
        max_ch = _FORMAT_LIMITS.get(out_fmt, (0, 0))[0]
        if max_ch and nch_in > max_ch:
            hint = "wav" if out_fmt == "flac" else "flac or m4a"
            raise ValueError(f"{out_fmt} supports at most {max_ch} channels - "
                             f"use --mono or {hint}")
        video_end = None
        video_unknown = False
        off = 0.0
        mp4_tol = 0.1
        if out_fmt == "mp4":
            if not _has_video(src):
                raise ValueError("MP4 output needs a video input - this file has no video stream")
            off, vstart, vdur = _video_timing(src)
            video_unknown = not vdur
            if vdur:
                video_end = max(0.0, vstart + vdur - off)
                mp4_tol = _mp4_end_tolerance(info.codec, info.sample_rate)
                if start >= video_end:
                    raise ValueError(f"the crop starts at {start:.2f} s, past the end of the "
                                     f"video ({video_end:.2f} s)")
        auto_sr_why = None
        if sr <= 0:
            # only the content edge and native rate pick the rate: the speech
            # metrics cost several seconds on a long file and are unused here
            sr, auto_sr_why = recommend_sr(analyze(src, speech=False))
        if not 8000 <= sr <= 48000:
            raise ValueError(f"sample rate must be between 8000 and 48000 Hz, got {sr}")
        if window > 30:
            raise ValueError(f"window must be 0 (auto) or 0-30 s, got {window:g}")
        if hop > 0 and window > 0 and hop > window:
            raise ValueError(f"hop ({hop:g} s) must not exceed window ({window:g} s)")
        raw = os.path.join(d, "in.raw")
        _, env, n = decode_to_raw(src, raw, sr, channels=nch_in)
        if n == 0:
            raise ValueError("empty audio input")
        nch = 1 if (nch_in > 1 and not mono and _dual_mono_raw(raw, n, nch_in)) else nch_in
        n0, n1 = 0, n
        if start > 0 or end > 0:
            n0 = max(0, min(n, int(round(start * sr))))
            n1 = n if end <= 0 else max(n0, min(n, int(round(end * sr))))
            if n1 - n0 < 1:
                raise ValueError(f"empty crop: {start:.2f}-{end or n / sr:.2f} s of {n / sr:.2f} s")
        if video_end is not None and n1 / sr > video_end + mp4_tol:
            # A suggested crop can round slightly past the video duration; clamp
            # it instead of failing the whole job (the tolerance above already
            # covers encoder frame padding).
            clamped = min(n, int(round((video_end + mp4_tol) * sr)))
            if clamped > n0 and (n1 - clamped) * (1.0 / sr) <= mp4_tol + 0.25:
                n1 = clamped
            else:
                raise ValueError(f"the crop ends at {n1 / sr:.2f} s, past the end of the "
                                 f"video ({video_end:.2f} s)")
        tags = _source_tags(src)
        # mp4 can stream its AAC track too (encoded concurrently with the GPU
        # pass), then mux the picture in one stream-copy pass; tags are carried
        # by the mux. Other tagged formats keep the exact-tag fallback path.
        can_stream = nch == nch_in and (
            (out_fmt in ("flac", "wav", "mp3", "m4a") and not tags)
            or out_fmt == "mp4")
        if not can_stream:
            # fall back to the existing encoder and stream the finished file;
            # process_audio emits the whole progress sequence itself
            if report and auto_sr_why is not None:
                report("analyzing", sample_rate=sr, reason=auto_sr_why)
            dst = out_path or os.path.join(d, f"out.{out_fmt}")
            process_audio(enh, audio, suffix, sr, orig_window, orig_hop, silence_skip, report,
                          out_fmt, mono=mono, start=start, end=end, out_path=dst,
                          cancel=cancel)
            with open(dst, "rb") as fh:
                header = fh.read(STREAM_HEADER_PATCH)
            chunks = _emit_file_chunks(dst, chunk_sink)
            return {"path": dst, "header": header, "chunks": chunks,
                    "restarted": False, "size": os.path.getsize(dst),
                    "gpu_pass_s": None}
        if report:
            if auto_sr_why is not None:
                report("analyzing", sample_rate=sr, reason=auto_sr_why)
            report("decoding", sample_rate=sr, channels=nch_in)
            if start > 0 or end > 0:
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

        out_rate = _out_rate(out_fmt, info.sample_rate)
        expected_out_frames = (int(round(n_region * out_rate / sr))
                               if out_rate != sr else None)

        raw_out = os.path.join(d, "out.raw")
        raw_in = np.memmap(raw, dtype=np.float32, mode="r")
        if nch > 1:
            inp = raw_in.reshape(n, nch_in)[n0:n1]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=(n_region, nch))
        else:
            inp = raw_in[n0:n1] if nch_in == 1 else raw_in.reshape(n, nch_in)[n0:n1, 0]
            out = np.memmap(raw_out, dtype=np.float32, mode="w+", shape=n_region)
        dst = out_path or os.path.join(d, f"out.{out_fmt}")
        audio_dst = os.path.join(d, "audio.m4a") if out_fmt == "mp4" else dst
        stream_fmt = "m4a" if out_fmt == "mp4" else out_fmt
        # mp4 chunks can only be emitted after the mux, so the encoder writes a
        # temp m4a and its bytes are not sent through the live sink
        enc_sink = (lambda item: None) if out_fmt == "mp4" else chunk_sink
        encoder = None
        try:
            encoder = _StreamEncoder(audio_dst, sr, nch_in, stream_fmt, enc_sink,
                                     out_rate=out_rate, expected_out_frames=expected_out_frames)
            overshoot = [False]

            if use_context:
                H = windows[0].keep_end - windows[0].keep_start if windows else 0
                F = int(round(crossfade_s * sr))
                if len(windows) > 1 and H > 0:
                    F = min(F, H)
                if len(windows) == 1:
                    F = 0
                hann_full = None
                unity = context_weights_unity(windows, n_region, F)
            else:
                W = windows[0].end - windows[0].start if windows else 0
                if len(windows) == 1 and windows[0].start <= 0 and windows[0].end >= n_region:
                    hann_full = np.ones(W, dtype=np.float32)
                else:
                    hann_full = np.hanning(W).astype(np.float32) if W > 1 else np.ones(1, dtype=np.float32)
                unity = False
            wsum = None
            wsum_path = None
            if not unity:
                fd, wsum_path = tempfile.mkstemp(prefix="reuse_wsum_", suffix=".raw")
                os.close(fd)
                wsum = np.memmap(wsum_path, dtype=np.float32, mode="w+", shape=n_region)

        except BaseException:
            if encoder is not None:
                encoder.abort()
            raise
        def finalize(s0, s1):
            for b0 in range(s0, s1, _STREAM_BLK):
                b1 = min(s1, b0 + _STREAM_BLK)
                seg = np.asarray(out[b0:b1])
                if not unity:
                    ws = np.asarray(wsum[b0:b1])
                    zero = ws < 1e-8
                    if zero.any():
                        seg = seg.copy()
                        ws = ws.copy()
                        seg[zero] = np.asarray(inp[b0:b1])[zero]
                        ws[zero] = 1.0
                    if nch > 1:
                        seg = (seg / ws[:, None]).astype(np.float32)
                    else:
                        seg = (seg / ws).astype(np.float32)
                    out[b0:b1] = seg
                if not overshoot[0]:
                    peak = float(np.abs(seg).max())
                    if not math.isfinite(peak) or peak > 1.0:
                        overshoot[0] = True
                        encoder.abort()
                    else:
                        encoder.write(seg)
                        if encoder.failed:
                            raise RuntimeError(
                                f"ffmpeg encode failed: {encoder.error_text()}")

        try:
            enhs = [_StartPadEnhancer(enh, start_pad) if start_pad else enh
                    for _ in range(nch)]
            done_work = 0
            finalized = 0
            t_gpu = time.perf_counter()
            for idx, win in enumerate(windows):
                check_cancel()
                a, b = max(win.start, 0), min(win.end, n_region)
                if b <= a:
                    continue
                if use_context:
                    lo, hi, w = _window_weight(win, n_region, F)
                else:
                    lo, hi = a, b
                    w = hann_full[a - win.start:a - win.start + (b - a)]
                for c in range(nch):
                    check_cancel()
                    if nch > 1:
                        chunk = np.asarray(inp[a:b, c], dtype=np.float32)
                    else:
                        chunk = np.asarray(inp[a:b], dtype=np.float32)
                    if win.skip:
                        enhanced = chunk
                    else:
                        enhanced = np.asarray(enhs[c](chunk, sr), dtype=np.float32)
                        if len(enhanced) < len(chunk):
                            enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)))
                        elif len(enhanced) > len(chunk):
                            enhanced = enhanced[:len(chunk)]
                    if hi > lo:
                        seg = enhanced[lo - a:hi - a] * w
                        if nch > 1:
                            out[lo:hi, c] += seg
                        else:
                            out[lo:hi] += seg
                    done_work += 1
                    if report and (done_work % step == 0 or done_work == total_work):
                        info = dict(windows_total=total_work, windows_done=done_work,
                                    window=window, hop=hop,
                                    duration=round(n_region / sr, 1),
                                    channels=nch, sample_rate=sr,
                                    progress=round(done_work / total_work, 4),
                                    processed=round(done_work / total_work * n_region / sr, 1),
                                    **win_info)
                        if nch > 1:
                            info["channel"] = c + 1
                        report("enhancing", **info)
                if hi > lo and not unity:
                    wsum[lo:hi] += w
                nxt = windows[idx + 1].start if idx + 1 < len(windows) else n_region
                end_f = min(n_region, max(0, nxt))
                if end_f > finalized:
                    finalize(finalized, end_f)
                    finalized = end_f
            if finalized < n_region:
                finalize(finalized, n_region)
            gpu_pass_s = time.perf_counter() - t_gpu
            out.flush()
        except BaseException:
            encoder.abort()
            raise
        finally:
            if wsum is not None:
                del wsum
            if wsum_path:
                try:
                    os.unlink(wsum_path)
                except OSError:
                    pass
            del inp
            del out
            del raw_in
        try:
            check_cancel()
            if report:
                report("encoding", channels=nch_in, sample_rate=out_rate)
            if overshoot[0]:
                _limit_peak(raw_out, n_region, nch_in)
                encode_from_raw(raw_out, audio_dst, sample_rate=sr, channels=nch_in,
                                n_frames=n_region, out_sample_rate=out_rate,
                                expected_out_frames=expected_out_frames)
                if report:
                    report("restart")
                if out_fmt == "mp4":
                    _mux_mp4_copy(src, audio_dst, dst, off=off, n0=n0, n_region=n_region,
                                  n_total=n, sr=sr, video_unknown=video_unknown, tags=tags)
                with open(dst, "rb") as fh:
                    header = fh.read(STREAM_HEADER_PATCH)
                chunks = _emit_file_chunks(dst, chunk_sink)
                return {"path": dst, "header": header, "chunks": chunks,
                        "restarted": True, "size": os.path.getsize(dst),
                        "gpu_pass_s": round(gpu_pass_s, 3)}
            header = encoder.finish()
            chunks = encoder.chunks
            if out_fmt == "mp4":
                _mux_mp4_copy(src, audio_dst, dst, off=off, n0=n0, n_region=n_region,
                              n_total=n, sr=sr, video_unknown=video_unknown, tags=tags)
                with open(dst, "rb") as fh:
                    header = fh.read(STREAM_HEADER_PATCH)
                chunks = _emit_file_chunks(dst, chunk_sink)
            return {"path": dst, "header": header, "chunks": chunks,
                    "restarted": False, "size": os.path.getsize(dst),
                    "gpu_pass_s": round(gpu_pass_s, 3)}
        except BaseException:
            encoder.abort()
            raise
    finally:
        shutil.rmtree(d, ignore_errors=True)
