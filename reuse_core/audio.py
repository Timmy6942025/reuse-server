"""Streaming audio IO via ffmpeg pipes.

Design goal: peak RAM must not depend on input duration. Decoding streams
ffmpeg -> raw float32 temp file on disk (memory-mapped later); encoding streams
raw temp -> ffmpeg -> final file. Works for wav/mp3/m4a/flac/ogg and even
video containers (audio track is extracted).
"""
from __future__ import annotations

import json
import os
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
        capture_output=True, text=True, check=True, timeout=30,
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
    if dec_ch == channels:
        # ffmpeg writes the raw file directly (no Python pipe copy); the RMS
        # envelope is computed from the memmap in the same frame-wise order.
        cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0",
               "-f", "f32le", *ac, "-ar", str(target_sr), "-y", str(dst_raw)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"ffmpeg decode timed out for {src}") from None
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed for {src}")
        n_frames = os.path.getsize(dst_raw) // (dec_ch * 4)
        if n_frames == 0:
            return AudioInfo(duration_s=0.0, sample_rate=target_sr,
                             channels=channels), np.zeros(0, dtype=np.float64), 0
        x = np.memmap(dst_raw, dtype=np.float32, mode="r")
        x = x[:n_frames * dec_ch].reshape(n_frames, dec_ch) if dec_ch > 1 else x[:n_frames]
        for s0 in range(0, n_frames, block_frames):
            s1 = min(n_frames, s0 + block_frames)
            arr = np.asarray(x[s0:s1])
            if not np.isfinite(arr).all():
                # NaN/inf from a float WAV/FLAC would turn the envelope into
                # NaN; the raw samples stay as decoded (pipeline's peak limiter
                # sanitizes them) but the envelope must stay finite.
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            if dec_ch > 1:
                # envelope = cross-channel RMS, not the mixdown: out-of-phase
                # or one-sided content must not look like silence
                acc = arr[:, 0].astype(np.float64)
                sq = acc * acc
                for c in range(1, dec_ch):
                    acc = arr[:, c].astype(np.float64)
                    sq += acc * acc
                arr = np.sqrt(sq / dec_ch)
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
        del x
        if acc_frames > 0:
            env_sq.append(acc_sq / acc_frames)
        env = np.sqrt(np.array(env_sq, dtype=np.float64))
        return AudioInfo(duration_s=n_frames / target_sr, sample_rate=target_sr,
                         channels=channels), env, n_frames
    cmd = ["ffmpeg", "-v", "error", "-i", str(src), "-map", "0:a:0",
           "-f", "f32le", *ac, "-ar", str(target_sr), "-"]
    import threading as _threading
    with open(dst_raw, "wb") as fout, subprocess.Popen(
            cmd, stdout=subprocess.PIPE) as proc:
        watchdog = _threading.Timer(1800.0, proc.kill)
        watchdog.daemon = True
        watchdog.start()
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(block_frames * dec_ch * 4)
            if not raw:
                break
            arr = np.frombuffer(raw, dtype=np.float32)
            if dec_ch > 1 and len(arr) % dec_ch:
                arr = arr[:len(arr) - (len(arr) % dec_ch)]
            env_arr = arr
            if not np.isfinite(arr).all():
                # keep the decoded samples as-is (pipeline's peak limiter
                # sanitizes them) but never let NaN/inf poison the envelope
                env_arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            if dec_ch > 1:
                arr = arr.reshape(-1, dec_ch)
                env_arr = env_arr.reshape(-1, dec_ch)
                if channels == 1:
                    mono = arr.mean(axis=1)
                    fout.write(mono.tobytes())
                    arr = env_arr.mean(axis=1)
                else:
                    fout.write(arr.tobytes())
                    # envelope = cross-channel RMS, not the mixdown: out-of-phase
                    # or one-sided content must not look like silence
                    arr = np.sqrt((env_arr.astype(np.float64) ** 2).mean(axis=1))
            else:
                fout.write(arr.tobytes())
                arr = env_arr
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
    watchdog.cancel()
    if proc.returncode not in (0, None):
        raise RuntimeError(f"ffmpeg decode failed for {src}")
    if acc_frames > 0:
        env_sq.append(acc_sq / acc_frames)
    env = np.sqrt(np.array(env_sq, dtype=np.float64))
    return AudioInfo(duration_s=n_frames / target_sr, sample_rate=target_sr,
                     channels=channels), env, n_frames


SPEECH_FRAME_S = 0.025
SPEECH_HOP_S = 0.010
SPEECH_MOD_WINDOW_S = 1.0
SPEECH_MERGE_GAP_S = 0.5
SPEECH_ACTIVE_MARGIN_DB = 3.0
SPEECH_ACTIVE_FLOOR_DB = -60.0
SPEECH_BAND_RATIO_MIN = 0.45
SPEECH_FLATNESS_MAX = 0.6
SPEECH_HARMONICITY_MIN = 0.2
SPEECH_MOD_SYL_MIN = 0.45
SPEECH_FLUX_WINDOW_S = 0.25
SPEECH_FLUX_MIN = 0.12
SPEECH_MIN_SEGMENT_S = 0.5
SPEECH_MIN_SEGMENT_DENSITY = 0.2
SPEECH_MIN_RAW_SEGMENT_S = 0.3


def _empty_speech_metrics(analyzed_seconds: float = 0.0) -> dict:
    return {
        "speech_ratio": 0.0, "speech_seconds": 0.0,
        "non_speech_seconds": round(analyzed_seconds, 3),
        "speech_start_s": None, "speech_end_s": None,
        "speech_segments": [], "best_speech_segment": None,
        "intro_dbfs": None, "outro_dbfs": None,
        "intro_speech_ratio": None, "outro_speech_ratio": None,
        "analyzed_seconds": round(analyzed_seconds, 3),
    }


def speech_metrics(x: np.ndarray, sr: int) -> dict:
    """Estimate speech vs non-speech from energy/spectral/modulation heuristics.

    RE-USE is a speech enhancer: it silences rain/music and suppresses noisy
    intros/outros. This cheap frame-level estimate flags files where most of
    the content is not speech-like, and locates the speech span so the CLI can
    suggest a crop. It is a heuristic, not a speech detector: voiced frames
    need speech-band energy, low spectral flatness, periodicity and either a
    local 2-8 Hz syllable-rate envelope modulation or speech-like spectral
    dynamics (frame-to-frame spectral flux, which catches short words and
    continuous speech where the 1 s modulation window is dominated by the
    word-level envelope); steady noise, rain and sustained music fail those
    tests. Returns a dict with speech_ratio (0..1 of the analyzed duration),
    speech_seconds, non_speech_seconds, speech_start_s, speech_end_s,
    speech_segments (merged [start, end] pairs), best_speech_segment
    ([start, end] or None), intro_dbfs/outro_dbfs (median level of the
    non-speech edges), intro_speech_ratio/outro_speech_ratio (fraction of
    edge frames that pass the spectral speech tests, used to avoid flagging
    speech as a noisy intro/outro) and analyzed_seconds.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0 or sr <= 0:
        return _empty_speech_metrics(0.0)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    analyzed = float(x.size) / float(sr)
    frame = max(1, int(round(SPEECH_FRAME_S * sr)))
    hop = max(1, int(round(SPEECH_HOP_S * sr)))
    if x.size < frame:
        x = np.pad(x, (0, frame - x.size))
    n_frames = max(1, 1 + (x.size - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx]
    win = np.hanning(frame).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)
    total = spec.sum(axis=1) + 1e-20
    band = (freqs >= 100.0) & (freqs <= 4000.0)
    band_ratio = spec[:, band].sum(axis=1) / total
    fb = (freqs >= 100.0) & (freqs <= 8000.0)
    if np.any(fb):
        s = spec[:, fb] + 1e-20
        flat = np.exp(np.mean(np.log(s), axis=1)) / (np.mean(s, axis=1) + 1e-20)
    else:
        # very low sample rates have no bin in the flatness band; treat them
        # as maximally flat so they cannot qualify as speech
        flat = np.ones(n_frames, dtype=np.float64)
    centered = frames - frames.mean(axis=1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=2 * frame, axis=1)) ** 2, axis=1)[:, :frame]
    ac0 = ac[:, 0] + 1e-12
    ac = ac / ac0[:, None]
    lo = max(1, int(sr / 400.0))
    hi = min(frame - 1, int(sr / 70.0))
    harm = ac[:, lo:hi].max(axis=1) if hi > lo else np.zeros(n_frames, dtype=np.float32)
    # local syllable-rate modulation: 2-8 Hz envelope power vs 0.5-20 Hz in a
    # 1 s sliding window; steady music/rain has little 2-8 Hz modulation
    w = max(8, min(n_frames, int(round(SPEECH_MOD_WINDOW_S / SPEECH_HOP_S))))
    if n_frames >= 16:
        pad = w // 2
        padded = np.pad(rms_db, (pad, pad), mode="edge")
        widx = np.arange(w)[None, :] + np.arange(n_frames)[:, None]
        env = padded[widx]
        env = env - env.mean(axis=1, keepdims=True)
        ewin = np.hanning(w)
        E = np.abs(np.fft.rfft(env * ewin, axis=1)) ** 2
        ef = np.fft.rfftfreq(w, SPEECH_HOP_S)
        mod_tot = E[:, (ef >= 0.5) & (ef <= 20.0)].sum(axis=1) + 1e-20
        mod_syl = E[:, (ef >= 2.0) & (ef <= 8.0)].sum(axis=1) / mod_tot
        mod_low = E[:, (ef >= 0.5) & (ef <= 2.0)].sum(axis=1) / mod_tot
        mod_ok = (mod_syl >= SPEECH_MOD_SYL_MIN) & (mod_syl > mod_low)
    else:
        mod_ok = np.ones(n_frames, dtype=bool)
    # speech-like spectral dynamics: normalized magnitude spectra change from
    # frame to frame (formants, consonants); a sustained tone or chord barely
    # moves. Smoothed over a short window so frames near transitions qualify.
    mag = np.sqrt(spec)
    mag /= mag.sum(axis=1, keepdims=True) + 1e-20
    flux = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 1:
        flux[1:] = np.abs(mag[1:] - mag[:-1]).sum(axis=1)
    fw = max(1, int(round(SPEECH_FLUX_WINDOW_S / SPEECH_HOP_S)))
    if n_frames > 1 and fw > 1:
        fpad = fw // 2
        fp = np.pad(flux, (fpad, fpad), mode="edge")
        flux_s = np.convolve(fp, np.ones(fw) / fw, mode="valid")[:n_frames]
    else:
        flux_s = flux
    flux_ok = flux_s >= SPEECH_FLUX_MIN
    noise_floor = float(np.percentile(rms_db, 10))
    active = rms_db > max(noise_floor + SPEECH_ACTIVE_MARGIN_DB, SPEECH_ACTIVE_FLOOR_DB)
    base = (active & (band_ratio > SPEECH_BAND_RATIO_MIN)
            & (flat < SPEECH_FLATNESS_MAX) & (harm > SPEECH_HARMONICITY_MIN))
    fs = base & (mod_ok | flux_ok)
    hop_s = hop / float(sr)
    frame_s = frame / float(sr)
    raw: list[tuple[float, float, float]] = []
    i = 0
    while i < n_frames:
        if fs[i]:
            j = i
            while j < n_frames and fs[j]:
                j += 1
            start = i * hop_s
            end = min(analyzed, (j - 1) * hop_s + frame_s)
            if end > start:
                raw.append((start, end, (j - i) * hop_s))
            i = j
        else:
            i += 1
    merged: list[list] = []  # [start, end, speech_seconds]
    for start, end, dur in raw:
        if merged and start - merged[-1][1] <= SPEECH_MERGE_GAP_S:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] += dur
        else:
            merged.append([start, end, dur])
    # drop isolated transients (music note attacks, clicks) that are too short
    # to be speech; the floor scales down for very short clips
    min_seg = min(SPEECH_MIN_RAW_SEGMENT_S, max(0.05, analyzed * 0.05))
    kept = [seg for seg in merged if seg[2] >= min_seg]
    speech_s = min(sum(seg[2] for seg in kept), analyzed)
    best = None
    for start, end, dur in kept:
        span = end - start
        if dur >= SPEECH_MIN_SEGMENT_S and span > 0 and dur / span >= SPEECH_MIN_SEGMENT_DENSITY:
            if best is None or dur > best[2]:
                best = [start, end, dur]
    first = kept[0][0] if kept else None
    last = kept[-1][1] if kept else None
    intro_db = outro_db = None
    intro_speech = outro_speech = None
    if kept:
        first_i = max(0, int(round(first / hop_s)))
        last_i = min(n_frames, int(round(last / hop_s)) + 1)
        if first_i > 0:
            intro_db = float(np.median(rms_db[:first_i]))
            intro_speech = float(base[:first_i].mean())
        if last_i < n_frames:
            outro_db = float(np.median(rms_db[last_i:]))
            outro_speech = float(base[last_i:].mean())
    return {
        "speech_ratio": round(speech_s / analyzed, 4) if analyzed > 0 else 0.0,
        "speech_seconds": round(speech_s, 3),
        "non_speech_seconds": round(max(0.0, analyzed - speech_s), 3),
        "speech_start_s": round(first, 3) if first is not None else None,
        "speech_end_s": round(last, 3) if last is not None else None,
        "speech_segments": [[round(a, 3), round(b, 3)] for a, b, _ in kept],
        "best_speech_segment": [round(best[0], 3), round(best[1], 3)] if best else None,
        "intro_dbfs": round(intro_db, 2) if intro_db is not None else None,
        "outro_dbfs": round(outro_db, 2) if outro_db is not None else None,
        "intro_speech_ratio": round(intro_speech, 3) if intro_speech is not None else None,
        "outro_speech_ratio": round(outro_speech, 3) if outro_speech is not None else None,
        "analyzed_seconds": round(analyzed, 3),
    }


def _first_bins_at(edges: np.ndarray, n: int, sr: int) -> np.ndarray:
    """First rfft bin index whose frequency is >= each edge.

    Matches `np.searchsorted(np.fft.rfftfreq(n, 1 / sr), edge, side="left")`
    without materializing the full length frequency array.
    """
    val = 1.0 / (n * (1 / sr))
    k = np.ceil(edges / val).astype(np.int64)
    for _ in range(3):
        k = np.where((k > 0) & ((k - 1) * val >= edges), k - 1, k)
        k = np.where(k * val < edges, k + 1, k)
    return np.clip(k, 0, n // 2 + 1)


def analyze(path: str | Path, max_seconds: float = 120.0, start: float = 0.0,
            speech: bool = True) -> dict:
    """Cheap content analysis used to pick a processing configuration.

    Returns duration/native sr plus:
    - bandwidth_hz: 99.5% energy bandwidth (band-limited inputs < ~6 kHz)
    - noise_floor_dbfs: 10th percentile of 100 ms RMS
    - clipped_frac: fraction of samples at |x| > 0.99
    - speech_* / intro_dbfs / outro_dbfs / analyzed_seconds: the
      speech-vs-non-speech estimate from `speech_metrics` (additive; pass
      `speech=False` to skip it when only the rate is needed). `start` seeks
      into the file first, so a crop can be analyzed.
    """
    info = probe(path)
    sr = min(info.sample_rate, 48000)
    seek = ["-ss", f"{start:g}"] if start > 0 else []
    cmd = ["ffmpeg", "-v", "error", *seek, "-t", str(max_seconds), "-i", str(path),
           "-map", "0:a:0", "-f", "f32le", "-ac", str(info.channels), "-ar", str(sr), "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True, timeout=300).stdout
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg analyze timed out for {path}") from None
    # mean mixdown, same convention as decode_to_raw (ffmpeg's -ac 1 is power-normalized)
    x = np.frombuffer(raw, dtype=np.float32).reshape(-1, info.channels).mean(axis=1) \
        if info.channels > 1 else np.frombuffer(raw, dtype=np.float32)
    if x.size == 0:
        out = {"duration_s": info.duration_s, "sample_rate": info.sample_rate,
               "bandwidth_hz": sr / 2, "noise_floor_dbfs": -120.0, "clipped_frac": 0.0}
        if speech:
            out.update(_empty_speech_metrics(0.0))
        return out
    clipped = float((np.abs(x) > 0.99).mean())
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)
    X = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    # content edge: highest 1/12-octave band above (peak - 55 dB) of smoothed
    # spectral density. Robust to speech's low-frequency energy tilt.
    # keep the edge grid ascending even when Nyquist is below 50 Hz (very low
    # sample rates), where geomspace(50, sr/2) would be descending or constant
    nyq = sr / 2.0
    edges = np.geomspace(min(50.0, nyq / 2.0), nyq, 60)
    # each band is a contiguous run of rfft bins, so sum the runs once instead
    # of one boolean-mask pass per band over the whole spectrum
    starts = np.empty(len(edges) - 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = _first_bins_at(edges[1:-1], n, sr)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(X)
    dens = np.array([X[a:b].mean() if b > a else 0.0 for a, b in zip(starts, ends)])
    peak = max(float(dens.max()), 1e-30)
    above = np.where(dens > peak * 10 ** (-55 / 10))[0]
    bandwidth = float(edges[above[-1] + 1]) if len(above) else 0.0
    fr = max(1, int(0.1 * sr))
    k = len(x) // fr
    if k:
        rms = np.sqrt((x[: k * fr].reshape(k, fr) ** 2).mean(axis=1))
        floor_db = float(20 * np.log10(max(np.percentile(rms, 10), 1e-9)))
    else:
        floor_db = -120.0
    out = {"duration_s": info.duration_s, "sample_rate": info.sample_rate,
           "bandwidth_hz": bandwidth, "noise_floor_dbfs": floor_db,
           "clipped_frac": clipped}
    if speech:
        out.update(speech_metrics(x, sr))
    return out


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
    if resamp and expected_out_frames is None and n_frames is not None:
        expected_out_frames = int(round(n_frames * out_sample_rate / sample_rate))
    filt = []
    if resamp and expected_out_frames is not None:
        # resampler may emit ±1 sample vs the source; trim excess to match source length.
        # The aresample must be explicit and first: -ar alone is applied at the encoder,
        # so atrim would otherwise count samples at the *input* rate and cut the tail
        # by the rate ratio (e.g. 8 % of a 48k->44.1k run).
        filt = ["-af", f"aresample={out_sample_rate},atrim=end_sample={expected_out_frames},"
                       f"apad=whole_len={expected_out_frames},asetpts=N/SR/TB"]
    elif n_frames is not None:
        # -frames:a counts encoded packets, not samples (a raw PCM packet holds
        # hundreds of samples), so trim with the filter instead. Skip the
        # filter when the raw file is already exact: some encoders (AAC) are
        # bit-sensitive to it and the streaming path feeds the same samples
        # unfiltered.
        have = os.path.getsize(raw_path) // (channels * 4)
        if have > n_frames:
            filt = ["-af", f"atrim=end_sample={n_frames},asetpts=N/SR/TB"]
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-f", "f32le", "-ac", str(channels), "-ar", str(sample_rate),
           "-i", str(raw_path), *resamp, *filt, "-c:a", _codec_for(dst), str(dst)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"ffmpeg encode timed out for {dst}") from None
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
