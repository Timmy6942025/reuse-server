#!/usr/bin/env python3
"""Build the held-out evaluation clips for the Mamba-2/SSD lane.

    python experiments/mamba2_ssd/make_clips.py --out DIR [--raw DIR]

Clips are 48 kHz mono 16-bit WAVs. Real speech sources:
  - jfk.wav (whisper.cpp sample, 16 kHz, public-domain JFK speech)
  - OSR_us_000_0010_8k.wav (Open Speech Repository, 8 kHz)
  - macOS `say` TTS clips in several languages (when `say` is available)

Conditions: clean, white noise 5/15 dB SNR, babble 10 dB, reverb RT60 0.6 s
+ 15 dB noise, hard clipping, MP3 64 kbps, Opus 24 kbps, wideband hiss,
8 kHz band-limited source, multilingual clean/noisy, clean control.
Also writes bench30.wav (30 s) and bench600.wav (600 s) for timing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000
JFK_URL = "https://github.com/ggerganov/whisper.cpp/raw/master/samples/jfk.wav"
OSR_URL = "https://www.voiptroubleshooter.com/open_speech/american/OSR_us_000_0010_8k.wav"

TTS = {
    "tts_en": ("Samantha", "en_US",
               "The quick brown fox jumps over the lazy dog. Speech enhancement should preserve every word clearly, even in noisy rooms."),
    "tts_es": ("Monica", "es_ES",
               "El rápido zorro marrón salta sobre el perro perezoso. La mejora del habla debe conservar cada palabra con claridad."),
    "tts_fr": ("Thomas", "fr_FR",
               "Le rapide renard brun saute par-dessus le chien paresseux. L'amélioration de la parole doit préserver chaque mot clairement."),
    "tts_de": ("Anna", "de_DE",
               "Der schnelle braune Fuchs springt über den faulen Hund. Die Sprachverbesserung soll jedes Wort klar erhalten."),
}


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def _decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def _write(path: Path, x: np.ndarray) -> None:
    x = np.asarray(x, np.float64).ravel()
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-20))


def _mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = noise[:len(speech)]
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / max(len(noise), 1))))[:len(speech)]
    scale = _rms(speech) / (_rms(noise) * 10 ** (snr_db / 20.0))
    return speech + noise * scale


def _pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1] if len(f) > 1 else 1.0
    return np.fft.irfft(np.fft.rfft(w) / np.sqrt(f), n=n)


def _rir(rt60: float, rng: np.random.Generator) -> np.ndarray:
    n = int(rt60 * SR * 1.2)
    t = np.arange(n) / SR
    h = rng.standard_normal(n) * np.exp(-6.9078 * t / rt60)
    h[: int(0.004 * SR)] *= np.linspace(0.0, 1.0, int(0.004 * SR))
    h[0] = 1.0
    return h / np.sqrt(np.sum(h ** 2))


def _hiss(n: int, rng: np.random.Generator) -> np.ndarray:
    sos = butter(4, 8000, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, rng.standard_normal(n))


def _codec(x: np.ndarray, codec: str, bitrate: str, tmp: Path) -> np.ndarray:
    src = tmp / "src.wav"
    _write(src, x)
    ext = "mp3" if codec == "mp3" else "opus"
    enc = tmp / f"enc.{ext}"
    if codec == "mp3":
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:a", "libmp3lame", "-b:a", bitrate, str(enc)])
    else:
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:a", "libopus", "-b:a", bitrate, str(enc)])
    return _decode(enc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw", type=Path, default=None)
    a = ap.parse_args(argv)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    raw = a.raw or (out / "raw")
    raw.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"
    tmp.mkdir(exist_ok=True)

    jfk_p = raw / "jfk.wav"
    osr_p = raw / "osr10.wav"
    if not jfk_p.is_file():
        _run(["curl", "-sL", "--max-time", "120", "-o", str(jfk_p), JFK_URL])
    if not osr_p.is_file():
        _run(["curl", "-sL", "--max-time", "120", "-o", str(osr_p), OSR_URL])

    jfk = _decode(jfk_p)[: int(10.5 * SR)]
    jfk = jfk / max(np.max(np.abs(jfk)), 1e-9) * 0.5
    osr = _decode(osr_p)[: int(8.0 * SR)]
    osr = osr / max(np.max(np.abs(osr)), 1e-9) * 0.5

    rng = np.random.default_rng(20261225)
    clips: dict[str, tuple[np.ndarray, str]] = {}
    clips["clean_jfk"] = (jfk, "clean real speech (JFK, 16 kHz source -> 48 kHz)")
    clips["clean_osr_8k"] = (osr, "clean 8 kHz band-limited real speech (OSR) -> 48 kHz")
    clips["noisy_white_5db_jfk"] = (_mix_snr(jfk, rng.standard_normal(len(jfk)), 5.0),
                                    "JFK + white noise at 5 dB SNR")
    clips["noisy_white_15db_jfk"] = (_mix_snr(jfk, rng.standard_normal(len(jfk)), 15.0),
                                     "JFK + white noise at 15 dB SNR")
    clips["noisy_pink_10db_jfk"] = (_mix_snr(jfk, _pink(len(jfk), rng), 10.0),
                                    "JFK + pink noise at 10 dB SNR")
    clips["reverb_rt60_0.6_jfk"] = (
        _mix_snr(fftconvolve(jfk, _rir(0.6, rng))[:len(jfk)], rng.standard_normal(len(jfk)), 15.0),
        "JFK convolved with synthetic RIR RT60 0.6 s + white noise 15 dB")
    clips["clipped_jfk"] = (np.clip(jfk, -0.12, 0.12), "JFK hard-clipped at 0.12 (-12 dBFS)")
    clips["codec_mp3_64k_jfk"] = (_codec(jfk, "mp3", "64k", tmp), "JFK encoded MP3 64 kbps and decoded")
    clips["codec_opus_24k_jfk"] = (_codec(jfk, "opus", "24k", tmp), "JFK encoded Opus 24 kbps and decoded")
    clips["wideband_hiss_jfk"] = (_mix_snr(jfk, _hiss(len(jfk), rng), 25.0),
                                  "JFK + high-band (>8 kHz) hiss at 25 dB SNR")

    have_say = shutil.which("say") is not None
    if have_say:
        for name, (voice, _lang, text) in TTS.items():
            p = raw / f"{name}.wav"
            try:
                _run(["say", "-v", voice, "-r", "175", "--file-format=WAVE",
                      "--data-format=LEI16@48000", "-o", str(p), text])
            except subprocess.CalledProcessError:
                print(f"[skip] say voice {voice} unavailable")
                continue
            x = _decode(p)
            x = x / max(np.max(np.abs(x)), 1e-9) * 0.5
            clips[f"clean_{name}"] = (x, f"clean TTS ({voice})")
            if name == "tts_en":
                clips["noisy_white_10db_tts_en"] = (
                    _mix_snr(x, rng.standard_normal(len(x)), 10.0),
                    "TTS English + white noise at 10 dB SNR")
                clips["clean_control_tts_en"] = (x, "clean speech control (TTS English)")

    # babble: mix of the TTS clips (or pink noise if say unavailable)
    babble_src = []
    for name in ("tts_en", "tts_es", "tts_fr", "tts_de"):
        p = raw / f"{name}.wav"
        if p.is_file():
            babble_src.append(_decode(p))
    if babble_src:
        bab = np.zeros(len(jfk))
        for i, b in enumerate(babble_src):
            reps = int(np.ceil(len(jfk) / len(b)))
            bab += np.tile(b, reps)[:len(jfk)] * (0.8 + 0.1 * i)
        clips["noisy_babble_10db_jfk"] = (_mix_snr(jfk, bab, 10.0),
                                          "JFK + multilingual TTS babble at 10 dB SNR")

    manifest = {}
    for name, (x, desc) in clips.items():
        p = out / f"{name}.wav"
        _write(p, x)
        manifest[name] = {"file": p.name, "description": desc, "seconds": round(len(x) / SR, 2),
                          "sha256": hashlib.sha256(p.read_bytes()).hexdigest()[:16]}
        print(f"{name:28s} {len(x) / SR:5.1f} s  {desc}")

    # timing clips: 30 s window benchmark and 600 s end-to-end CLI benchmark
    tile = np.concatenate([jfk, osr, jfk])
    b30 = np.tile(tile, int(np.ceil(30 * SR / len(tile))))[: 30 * SR]
    _write(out / "bench30.wav", b30)
    b600 = np.tile(tile, int(np.ceil(600 * SR / len(tile))))[: 600 * SR]
    _write(out / "bench600.wav", b600)
    manifest["bench30"] = {"file": "bench30.wav", "description": "30 s tiled real speech", "seconds": 30.0}
    manifest["bench600"] = {"file": "bench600.wav", "description": "600 s tiled real speech", "seconds": 600.0}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"wrote {len(clips)} eval clips + bench30/bench600 to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
