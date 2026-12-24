"""Streaming audio IO via ffmpeg pipes.

Design goal: peak RAM must not depend on input duration. Decoding streams
ffmpeg -> raw float32 temp file on disk (memory-mapped later); encoding streams
raw temp -> ffmpeg -> final file. Works for wav/mp3/m4a/flac/ogg and even
video containers (audio track is extracted).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class AudioInfo:
    duration_s: float
    sample_rate: int
    channels: int
    codec: str = ""


def probe(path: str | Path) -> AudioInfo:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=sample_rate,channels,codec_name:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    d = json.loads(out)
    st = next((s for s in d["streams"] if "sample_rate" in s), None)
    if st is None:
        raise ValueError(f"no audio stream in {path}")
    dur = d.get("format", {}).get("duration")
    return AudioInfo(
        duration_s=0.0 if dur in (None, "N/A") else float(dur),
        sample_rate=int(st["sample_rate"]),
        channels=int(st["channels"]),
        codec=st.get("codec_name", ""),
    )


def decode_to_raw(src: str, dst_raw: str | Path, target_sr: int, channels: int = 1,
                  envelope_frame_s: float = 0.1) -> tuple[AudioInfo, np.ndarray, int]:
    """Decode `src` to mono (or N-channel interleaved) float32 raw at target_sr.

    Returns (info_at_target_sr, rms_envelope_per_frame, n_samples_per_channel).
    Streams in blocks; never holds more than one block in RAM.
    """
    info = probe(src)
    block_frames = 1 << 16
    env_sq: list[float] = []
    acc_sq = 0.0
    acc_frames = 0
    env_frames = max(1, int(round(envelope_frame_s * target_sr)))
    n_frames = 0
    # Decode at source channel count and mix down ourselves: ffmpeg's -ac 1
    # downmix is power-normalized (x1.41 for stereo), which shifts the model's
    # operating level. Mean mixdown is deterministic and matches torchaudio.
    dec_ch = info.channels if channels == 1 else channels
    ac = ["-ac", str(dec_ch)] if dec_ch != info.channels else []
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0",
           "-f", "f32le", *ac, "-ar", str(target_sr), "-"]
    with open(dst_raw, "wb") as fout, subprocess.Popen(
            cmd, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(block_frames * dec_ch * 4)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype=np.float32)
            if dec_ch > 1 and len(arr) % dec_ch:
                arr = arr[:len(arr) - (len(arr) % dec_ch)]
            if dec_ch > 1:
                arr = arr.reshape(-1, dec_ch)
                if channels == 1:
                    mono = arr.mean(axis=1)
                    fout.write(mono.tobytes())
                    arr = mono
                else:
                    fout.write(arr.tobytes())
                    # envelope = cross-channel RMS, not the mixdown: out-of-phase
                    # or one-sided content must not look like silence
                    arr = np.sqrt((arr.astype(np.float64) ** 2).mean(axis=1))
            else:
                fout.write(arr.tobytes())
            # RMS envelope (mono mixdown), exact frame-wise accumulation
            idx = 0
            while idx < len(arr):
                take = min(env_frames - acc_frames, len(arr) - idx)
                seg = arr[idx:idx + take]
                acc_sq += float((seg.astype(np.float64) ** 2).sum())
                acc_frames += take
                idx += take
                if acc_frames == env_frames:
                    env_sq.append(acc_sq / env_frames)
                    acc_sq, acc_frames = 0.0, 0
            n_frames += len(arr)
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg decode failed for {src}")
    if acc_frames > 0:
        env_sq.append(acc_sq / acc_frames)
    env = np.sqrt(np.array(env_sq, dtype=np.float64))
    return AudioInfo(duration_s=n_frames / target_sr, sample_rate=target_sr,
                     channels=channels), env, n_frames


def analyze(path: str | Path, max_seconds: float = 120.0) -> dict:
    """Cheap content analysis used to pick a processing configuration.

    Returns duration/native sr plus:
    - bandwidth_hz: 99.5% energy bandwidth (band-limited inputs < ~6 kHz)
    - noise_floor_dbfs: 10th percentile of 100 ms RMS
    - clipped_frac: fraction of samples at |x| > 0.99
    """
    info = probe(path)
    sr = min(info.sample_rate, 48000)
    cmd = ["ffmpeg", "-v", "error", "-t", str(max_seconds), "-i", str(path), "-map", "0:a:0",
           "-f", "f32le", "-ac", str(info.channels), "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    # mean mixdown, same convention as decode_to_raw (ffmpeg's -ac 1 is power-normalized)
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, info.channels).mean(axis=1) \
        if info.channels > 1 else np.frombuffer(raw, dtype=np.float32)
    if x.size == 0:
        return {"duration_s": info.duration_s, "sample_rate": info.sample_rate,
                "bandwidth_hz": sr / 2, "noise_floor_dbfs": -120.0, "clipped_frac": 0.0}
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    # content edge: highest 1/12-octave band above (peak - 55 dB) of smoothed
    # spectral density. Robust to speech's low-frequency energy tilt.
    edges = np.geomspace(50, sr / 2, 60)
    band = np.clip(np.digitize(f, edges) - 1, 0, len(edges) - 2)
    dens = np.array([X[band == i].mean() if np.any(band == i) else 0.0 for i in range(len(edges) - 1)])
    peak = max(float(dens.max()), 1e-30)
    above = np.where(dens > peak * 10 ** (-55 / 10))[0]
    bandwidth = float(edges[above[-1] + 1]) if len(above) else 0.0
    fr = int(0.1 * sr)
    k = len(x) // fr
    if k:
        rms = np.sqrt((x[: k * fr].reshape(k, fr) ** 2).mean(axis=1))
        floor_db = float(20 * np.log10(max(np.percentile(rms, 10), 1e-9)))
    else:
        floor_db = -120.0
    return {"duration_s": info.duration_s, "sample_rate": info.sample_rate,
            "bandwidth_hz": bandwidth, "noise_floor_dbfs": floor_db,
            "clipped_frac": float((np.abs(x) > 0.99).mean())}


def recommend_sr(a: dict) -> tuple[int, str]:
    """Pick a processing rate from the input's content.

    - band-limited input (< 7 kHz content): 32 kHz. Bandwidth extension can
      restore air, and measured on this model's 48 kHz output, >16 kHz content
      is 30+ dB below audibility and >12 kHz is ~0.09 % of loudness share, so
      32 kHz (2/3 the cost of 48 kHz) is the conservative sweet spot.
      24 kHz would halve the cost and keep 8-12 kHz, where 91.5 % of the
      restored energy sits - override with --sr if you want it.
    - otherwise: keep the native rate.
    """
    native = min(a["sample_rate"], 48000)
    edge = a["bandwidth_hz"]
    if edge < 7000 and native != 32000:
        if native < 32000:
            why = "32 kHz so bandwidth extension can restore air"
        else:
            why = "32 kHz covers the restored band at 2/3 the cost of 48 kHz"
        return 32000, f"band-limited (content edge {edge/1000:.1f} kHz) -> {why}"
    return native, f"content edge {edge/1000:.1f} kHz -> keep native {native} Hz"


def encode_from_raw(raw_path: str | Path, dst: str, sample_rate: int, channels: int = 1,
                    n_frames: int | None = None, out_sample_rate: int | None = None,
                    expected_out_frames: int | None = None):
    """Raw float32 (interleaved if channels>1) -> dst via ffmpeg (format from extension).

    `sample_rate` is the sample rate of the raw file; `out_sample_rate`
    (default = sample_rate) resamples on encode.
    """
    resamp = ["-ar", str(out_sample_rate)] if out_sample_rate and out_sample_rate != sample_rate else []
    # with a resampler, -frames:a counts output frames and can truncate the
    # resampled tail; atrim/apad already pin the exact output length there
    limit = ["-frames:a", str(n_frames)] if n_frames is not None and not resamp else []
    filt = []
    if expected_out_frames is not None and resamp:
        # resampler may emit ±1 sample vs the source; trim excess to match source length.
        # The aresample must be explicit and first: -ar alone is applied at the encoder,
        # so atrim would otherwise count samples at the *input* rate and cut the tail
        # by the rate ratio (e.g. 8 % of a 48k->44.1k run).
        filt = ["-af", f"aresample={out_sample_rate},atrim=end_sample={expected_out_frames},"
                       f"apad=whole_len={expected_out_frames},asetpts=N/SR/TB"]
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "f32le", "-ac", str(channels), "-ar", str(sample_rate),
           "-i", str(raw_path), *limit,
           *resamp, *filt, "-c:a", _codec_for(dst), str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg encode failed: {r.stderr[-500:]}")


def _codec_for(dst: str) -> str:
    ext = Path(dst).suffix.lower()
    return {
        ".wav": "pcm_f32le", ".flac": "flac", ".m4a": "aac", ".aac": "aac",
        ".mp3": "libmp3lame", ".ogg": "libvorbis", ".opus": "libopus",
    }.get(ext, "pcm_f32le")


def temp_raw_path(prefix: str = "reuse") -> str:
    fd, path = tempfile.mkstemp(prefix=prefix + "_", suffix=".raw")
    import os
    os.close(fd)
    return path
