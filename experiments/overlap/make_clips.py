"""Deterministic evaluation clip suite for the overlap/OLA experiments (REUS-66).

Builds a 60 s held-out suite from one real 48 kHz speech source (the sermon
clip used by the project's benchmark) covering the conditions the plan asks
for: clean speech control, background noise, reverberation, clipping,
low-bitrate codec artefacts, wideband content, a quiet intro (start-pad /
silence-skip path), true stereo and a 16 kHz sample rate.

Every degraded clip carries its clean ground truth so metrics can be reported
against clean speech as well as against production output.  The suite is
deterministic (fixed seeds, fixed ffmpeg settings) and identical locally and
in the Modal container.

    python experiments/overlap/make_clips.py --speech speech40_48k_16.wav --out clips/
    python experiments/overlap/make_clips.py --selftest
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import wave
from math import gcd
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SR = 48000
DURATION_S = 60.0
XFADE_S = 0.5


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV -> (float32 [n] or [n, ch], sr)."""
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"expected 16-bit PCM, got {sw * 8}-bit: {path}")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch)
    return x, sr


def write_wav(path: str | Path, x: np.ndarray, sr: int) -> None:
    """Write float32 [n] or [n, ch] as 16-bit PCM WAV."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(np.asarray(x, np.float64), sr_out // g, sr_in // g).astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2)))


def _tile_xfade(x: np.ndarray, n: int, sr: int, xfade_s: float = XFADE_S) -> np.ndarray:
    """Tile a mono clip to n samples with raised-cosine crossfades."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) >= n:
        return x[:n].copy()
    xf = max(1, int(round(xfade_s * sr)))
    t = (np.arange(xf, dtype=np.float64) + 0.5) / xf
    up = (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    out = x.copy()
    while len(out) < n:
        a = out[-xf:] * (1.0 - up) + x[:xf] * up
        out = np.concatenate([out[:-xf], a, x[xf:]])
    return out[:n]


def _band_noise(n: int, sr: int, lo: float, hi: float, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, sosfilt
    x = rng.standard_normal(n).astype(np.float64)
    sos = butter(4, [lo / (sr / 2), min(hi, sr / 2 * 0.98) / (sr / 2)], btype="band", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _reverb(x: np.ndarray, sr: int, rt60_s: float = 0.6, seed: int = 7) -> np.ndarray:
    from scipy.signal import fftconvolve
    rng = np.random.default_rng(seed)
    n_rir = int(round(rt60_s * 1.5 * sr))
    t = np.arange(n_rir) / sr
    tau = rt60_s / np.log(1000.0)
    rir = rng.standard_normal(n_rir) * np.exp(-t / tau)
    rir[: int(0.004 * sr)] *= 0.3  # direct path + early reflections
    rir[0] = 1.0
    rir /= np.sqrt(np.sum(rir ** 2))
    y = fftconvolve(x.astype(np.float64), rir, mode="full")[: len(x)]
    return y.astype(np.float32)


def _codec_mp3(x: np.ndarray, sr: int, bitrate: str = "16k") -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="reuse_clip_") as d:
        src = Path(d) / "in.wav"
        mp3 = Path(d) / "c.mp3"
        out = Path(d) / "out.wav"
        write_wav(src, x, sr)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src),
                        "-c:a", "libmp3lame", "-b:a", bitrate, "-ar", str(sr), "-ac", "1",
                        str(mp3)], check=True)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mp3),
                        "-c:a", "pcm_s16le", "-ar", str(sr), "-ac", "1", str(out)], check=True)
        y, _ = read_wav(out)
    return y


def _wideband_highband(clean: np.ndarray, sr: int, seed: int = 11) -> np.ndarray:
    """Speech-like high-band content (6-18 kHz) gated by the speech envelope."""
    rng = np.random.default_rng(seed)
    n = len(clean)
    hb = _band_noise(n, sr, 6000.0, min(18000.0, sr * 0.45), rng)
    env = np.abs(clean)
    k = max(1, int(0.02 * sr))
    env = np.convolve(env, np.ones(k, dtype=np.float32) / k, mode="same")
    env = env / max(float(env.max()), 1e-9)
    hb = hb / max(_rms(hb), 1e-9) * _rms(clean) * 10 ** (-12 / 20)
    return (clean + hb * env).astype(np.float32)


def make_suite(speech_path: str | Path, duration_s: float = DURATION_S,
               sr: int = SR) -> dict[str, dict]:
    """Build the clip suite from a 48 kHz mono 16-bit speech WAV.

    Returns {name: {"noisy": float32 [n] or [n, ch], "clean": same shape,
                    "sr": int, "condition": str}}.
    """
    src, src_sr = read_wav(speech_path)
    if src.ndim > 1:
        src = src.mean(axis=1)
    if src_sr != sr:
        src = _resample(src, src_sr, sr)
    n = int(round(duration_s * sr))
    clean = _tile_xfade(src, n, sr)
    rng = np.random.default_rng(66)
    suite: dict[str, dict] = {}

    suite["clean"] = {"noisy": clean, "clean": clean, "sr": sr,
                      "condition": "clean speech control (48 kHz mono)"}

    # background noise at 5 dB SNR: speech-band noise + low rumble
    noise = _band_noise(n, sr, 80.0, 8000.0, rng)
    rumble = _band_noise(n, sr, 20.0, 120.0, rng)
    noise = noise / max(_rms(noise), 1e-9) + 0.5 * rumble / max(_rms(rumble), 1e-9)
    noise = noise / max(_rms(noise), 1e-9) * _rms(clean) * 10 ** (-5 / 20)
    suite["noisy"] = {"noisy": (clean + noise).astype(np.float32), "clean": clean,
                      "sr": sr, "condition": "background noise, 5 dB SNR"}

    # reverberation (RT60 0.6 s)
    rev = _reverb(clean, sr, 0.6, seed=7)
    rev = rev / max(_rms(rev), 1e-9) * _rms(clean)
    suite["reverb"] = {"noisy": rev.astype(np.float32), "clean": clean,
                       "sr": sr, "condition": "reverberation, RT60 0.6 s"}

    # hard clipping distortion
    clipped = np.clip(clean * 3.0, -0.9, 0.9).astype(np.float32)
    suite["clipped"] = {"noisy": clipped, "clean": clean,
                        "sr": sr, "condition": "hard clipping (3x gain, 0.9 ceiling)"}

    # low-bitrate codec artefacts (MP3 16 kbps)
    codec = _codec_mp3(clean, sr, "16k")
    suite["codec"] = {"noisy": codec, "clean": clean,
                      "sr": sr, "condition": "MP3 16 kbps codec artefacts"}

    # wideband speech: clean speech + speech-like 6-18 kHz content, plus noise
    wb_clean = _wideband_highband(clean, sr, seed=11)
    wb_noise = _band_noise(n, sr, 80.0, 16000.0, np.random.default_rng(67))
    wb_noise = wb_noise / max(_rms(wb_noise), 1e-9) * _rms(wb_clean) * 10 ** (-8 / 20)
    suite["wideband"] = {"noisy": (wb_clean + wb_noise).astype(np.float32),
                         "clean": wb_clean, "sr": sr,
                         "condition": "wideband speech (6-18 kHz content), 8 dB SNR noise"}

    # quiet intro: 1.5 s room tone (-40 dBFS) then speech
    room = rng.standard_normal(int(1.5 * sr)).astype(np.float32)
    room *= 10 ** (-40 / 20) / max(_rms(room), 1e-9)
    qi = np.concatenate([room, clean[: n - len(room)]])
    qi_clean = np.concatenate([np.zeros(len(room), dtype=np.float32), clean[: n - len(room)]])
    suite["quiet_intro"] = {"noisy": qi.astype(np.float32), "clean": qi_clean,
                            "sr": sr, "condition": "1.5 s -40 dBFS room tone intro"}

    # true stereo: L clean, R noisy
    suite["stereo"] = {"noisy": np.stack([clean, suite["noisy"]["noisy"]], axis=1),
                       "clean": np.stack([clean, clean], axis=1), "sr": sr,
                       "condition": "true stereo (L clean, R noisy 5 dB)"}

    # 16 kHz sample rate
    clean16 = _resample(clean, sr, 16000)
    noise16 = _band_noise(len(clean16), 16000, 80.0, 7000.0, np.random.default_rng(68))
    noise16 = noise16 / max(_rms(noise16), 1e-9) * _rms(clean16) * 10 ** (-5 / 20)
    suite["sr16k"] = {"noisy": (clean16 + noise16).astype(np.float32), "clean": clean16,
                      "sr": 16000, "condition": "16 kHz sample rate, 5 dB SNR noise"}
    return suite


def selftest() -> int:
    with tempfile.TemporaryDirectory() as d:
        sr = 48000
        t = np.arange(sr * 10) / sr
        x = (0.2 * np.sin(2 * np.pi * 180 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 2 * t))).astype(np.float32)
        p = Path(d) / "src.wav"
        write_wav(p, x, sr)
        y, sr2 = read_wav(p)
        assert sr2 == sr and y.shape == x.shape
        assert float(np.max(np.abs(y - x))) < 1e-4
        a = make_suite(p, duration_s=8.0)
        b = make_suite(p, duration_s=8.0)
        assert set(a) == {"clean", "noisy", "reverb", "clipped", "codec", "wideband",
                          "quiet_intro", "stereo", "sr16k"}, set(a)
        for k in a:
            assert np.array_equal(a[k]["noisy"], b[k]["noisy"]), k
            assert a[k]["noisy"].shape == a[k]["clean"].shape, k
            assert np.all(np.isfinite(a[k]["noisy"])), k
        snr = 20 * np.log10(_rms(a["clean"]["clean"]) / _rms(a["noisy"]["noisy"] - a["clean"]["clean"]))
        assert 4.0 < snr < 6.0, snr
        assert a["stereo"]["noisy"].ndim == 2 and a["stereo"]["noisy"].shape[1] == 2
        assert a["sr16k"]["sr"] == 16000
        print("make_clips selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speech", help="48 kHz mono 16-bit speech WAV")
    ap.add_argument("--out", help="output directory for clips")
    ap.add_argument("--duration", type=float, default=DURATION_S)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not a.speech or not a.out:
        ap.print_help()
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "clean").mkdir(parents=True, exist_ok=True)
    suite = make_suite(a.speech, a.duration)
    for name, item in suite.items():
        write_wav(out / f"{name}.wav", item["noisy"], item["sr"])
        write_wav(out / "clean" / f"{name}.wav", item["clean"], item["sr"])
        print(f"{name:<12} {item['sr']} Hz  {item['noisy'].shape}  {item['condition']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
