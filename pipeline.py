"""Audio pipeline shared by the Modal CLI and web paths (no `modal` import).

Uses the shared `reuse_core` engine so the same settings produce the same
kind of output:

- multichannel input is processed per channel (upstream behaviour) and stays
  multichannel; channels carrying the same signal (dual mono) are detected and
  processed once, keeping the layout, since that is lossless and half the work;
  `mono=True` forces a mean mixdown instead,
- silence-skipping windows pass through untouched,
- 50 %-overlapping Hann windows are averaged by the shared OLA engine,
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
from reuse_core.chunking import plan_windows, run_ola_engine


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


def _has_video(path: str) -> bool:
    # V selects real video streams, not attached pictures (cover art)
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0",
                        "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
                       capture_output=True, text=True, timeout=30)
    return bool(r.stdout.strip())


def _av_timing(path: str) -> tuple[float, float]:
    """(audio stream start in the container, real video duration).

    The audio crop is computed on the decoded audio timeline, which starts at
    the audio stream's start_time - not at container 0 - so seeking the picture
    must add it. A video shorter than the crop has to be caught, not truncated.
    """
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,start_time,duration:stream_disposition=attached_pic",
         "-of", "json", path], capture_output=True, text=True, timeout=30)
    start, vdur = 0.0, 0.0
    try:
        streams = json.loads(r.stdout or "{}").get("streams") or []
    except ValueError:
        return start, vdur
    audio_seen = False
    for s in streams:
        kind = s.get("codec_type")
        if kind == "audio" and not audio_seen:
            audio_seen = True
            try:
                start = float(s.get("start_time") or 0.0)
            except (TypeError, ValueError):
                start = 0.0
        if kind == "video" and not (s.get("disposition") or {}).get("attached_pic"):
            try:
                vdur = max(vdur, float(s.get("duration") or 0.0))
            except (TypeError, ValueError):
                pass
    return start, vdur


def _dual_mono_raw(raw: str, n: int, nch: int) -> bool:
    """True when every channel carries the same signal (bounded subsample).

    Same -50 dB margin as the batch audit: real dual mono cancels to near
    digital silence, true stereo never does. Costs one strided memmap read.
    """
    if nch < 2 or n <= 0:
        return False
    x = np.memmap(raw, dtype=np.float32, mode="r", shape=(n, nch))
    step = max(1, n // 200_000)  # at most ~200k frames: bounded work
    s = np.asarray(x[::step])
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
    Returns the gain applied (1.0 when the output already fits).
    """
    if n <= 0:
        return 1.0
    x = np.memmap(raw_path, dtype=np.float32, mode="r+",
                  shape=(n, nch) if nch > 1 else (n,))
    blk = 1 << 20
    peak = 0.0
    for s0 in range(0, n, blk):
        peak = max(peak, float(np.abs(np.asarray(x[s0:s0 + blk])).max()))
    if peak <= 1.0:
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
# libmp3lame accepts 2 channels / 48 kHz; aac accepts 8 / 96 kHz; wav and flac
# carry whatever they are given. Checked before the GPU pass so an impossible
# request fails in milliseconds instead of after a full window pass.
_FORMAT_LIMITS = {"mp3": (2, 48000), "m4a": (8, 96000), "mp4": (8, 96000)}


def _out_rate(out_fmt: str, src_rate: int) -> int:
    """Output sample rate for `out_fmt`: the source rate, capped at the encoder's."""
    limits = _FORMAT_LIMITS.get(out_fmt)
    return min(src_rate, limits[1]) if limits else src_rate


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


def process_audio(enh, audio: bytes, suffix: str, sr: int, window: float, hop: float,
                  silence_skip: bool, report=None, out_fmt: str = "flac",
                  mono: bool = False, start: float = 0.0, end: float = 0.0,
                  out_path: str | None = None, cancel=None):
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
        Path(src).write_bytes(audio)
        info = probe(src)
        nch_in = 1 if mono else info.channels
        max_ch = _FORMAT_LIMITS.get(out_fmt, (0, 0))[0]
        if max_ch and nch_in > max_ch:
            raise ValueError(f"{out_fmt} supports at most {max_ch} channels - "
                             "use --mono, flac or m4a")
        if out_fmt == "mp4":
            # two cheap ffprobes, so an audio-only "mp4" never pays for a GPU pass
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
        n_region = n1 - n0
        if window <= 0:
            window, auto_hop = auto_window(n_region / sr)
            if hop <= 0:
                hop = auto_hop
        if hop <= 0:
            hop = window / 2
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
                   channels=nch, sample_rate=sr, progress=0.0)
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
                               processed=round((c + frac) / nch * n_region / sr, 1))

                # write straight into the channel's strided view of out.raw:
                # bit-identical to a per-channel temp file, without the copy
                run_ola_engine(col_in, out[:, c], sr, windows,
                               _StartPadEnhancer(enh, start_pad) if start_pad else enh,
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
                           processed=round(frac * n_region / sr, 1))

            run_ola_engine(inp, out, sr, windows,
                           _StartPadEnhancer(enh, start_pad) if start_pad else enh,
                           progress=progress)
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
        out_rate = _out_rate(out_fmt, info.sample_rate)  # mp3 tops out at 48 kHz
        if report:
            report("encoding", channels=nch_in, sample_rate=out_rate)
        if out_fmt == "mp4":
            dst = os.path.join(d, "out.flac")  # intermediate: the picture comes from src
            final = out_path or os.path.join(d, "out.mp4")
        else:
            dst = final = out_path or os.path.join(d, f"out.{out_fmt}")
        encode_from_raw(raw_out, dst, sample_rate=sr, channels=nch_in, n_frames=n_region,
                        out_sample_rate=out_rate,
                        expected_out_frames=int(round(n_region * out_rate / sr))
                        if out_rate != sr else None)
        tags = _source_tags(src)
        if out_fmt == "mp4":
            # put the enhanced audio back into the video: copy the picture, replace the sound
            mp4 = out_path or os.path.join(d, "out.mp4")
            trim = []
            if n0 > 0 or n1 < n:
                # audio time starts at the stream's start_time, not container 0
                trim = ["-ss", f"{off + n0 / sr:.3f}", "-t", f"{n_region / sr:.3f}"]
            cmd = ["ffmpeg", "-y", "-v", "error", *trim, "-i", src, "-i", dst,
                   "-map", "0:V:0", "-map", "1:a:0"]
            if tags:
                cmd += ["-map_metadata", "0"]  # keep the clip's own title/artist/...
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
