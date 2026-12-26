#!/usr/bin/env python3
"""Objective quality metrics for RE-USE speech-enhancement evaluation.

Every metric compares a candidate signal against a reference signal, and the
reference is part of the metric's meaning. The harness names the reference
kind next to every number:

  reference kind   what the reference is
  ---------------  ---------------------------------------------------------
  clean            clean ground-truth speech (no noise, reverb or clipping)
  fp32             output of the fp32 reference configuration
                   (--amp none --sr 48000, 30 s windows, 50 % overlap)
  production       output of the current production configuration
                   (48 kHz bf16, default window/hop)

Metrics (higher is better unless noted):

  si_sdr    scale-invariant SDR (dB) - fidelity to the reference
  lsd       log-spectral distance (dB, lower better) - spectral fidelity
  stoi      short-time objective intelligibility (0..1) - intelligibility of
            the candidate relative to clean speech (Taal et al. 2011)
  pesq      ITU-T P.862/P.862.2 MOS-LQO (1.0..4.5) - perceptual quality of
            the candidate relative to the reference (wideband 16 kHz by
            default; the ``pesq`` package is used when installed, otherwise
            the bundled pure-NumPy implementation in scripts/pesq_pure.py)
  hf_db     high-band (>= 12 kHz) energy difference vs the reference (dB)
  max_abs   maximum absolute sample difference vs the reference
  snr_db    SNR of the candidate relative to the reference (dB)

The 40 dB SI-SDR guardrail against the fp32 output is a floor, not proof of
quality parity: a candidate must also be compared directly against the
current production implementation on the same recordings, conditions and
settings, including worst-case clips and a listening check (see
scripts/eval_compare.py).

Usage:
    python scripts/eval_metrics.py --list
    python scripts/eval_metrics.py --selftest
    python scripts/eval_metrics.py --cand out.wav --ref clean.wav --ref-kind clean
    python scripts/eval_metrics.py --cand-dir cand/ --ref-dir ref/ --ref-kind fp32 --json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
HF_HZ = 12000.0
EPS = float(np.finfo("float").eps)

REFERENCE_KINDS = ("clean", "fp32", "production")

METRIC_SPECS = {
    "si_sdr": {
        "unit": "dB", "higher_is_better": True,
        "description": "scale-invariant SDR of the candidate against the reference",
        "references": ("clean", "fp32", "production"),
    },
    "lsd": {
        "unit": "dB", "higher_is_better": False,
        "description": "log-spectral distance of the candidate against the reference",
        "references": ("clean", "fp32", "production"),
    },
    "stoi": {
        "unit": "", "higher_is_better": True,
        "description": "short-time objective intelligibility of the candidate against the reference",
        "references": ("clean", "fp32", "production"),
    },
    "pesq": {
        "unit": "MOS-LQO", "higher_is_better": True,
        "description": "ITU-T P.862/P.862.2 PESQ of the candidate against the reference",
        "references": ("clean", "fp32", "production"),
    },
    "hf_db": {
        "unit": "dB", "higher_is_better": True,
        "description": "high-band (>= 12 kHz) energy difference vs the reference (negative = lost highs)",
        "references": ("clean", "fp32", "production"),
    },
    "max_abs": {
        "unit": "", "higher_is_better": False,
        "description": "maximum absolute sample difference vs the reference",
        "references": ("fp32", "production"),
    },
    "snr_db": {
        "unit": "dB", "higher_is_better": True,
        "description": "SNR of the candidate relative to the reference",
        "references": ("clean",),
    },
}

DEFAULT_METRICS = ("si_sdr", "lsd", "stoi", "pesq", "hf_db", "max_abs", "snr_db")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".mp4", ".aiff", ".aif")


def _load_pure_pesq():
    path = ROOT / "scripts" / "pesq_pure.py"
    spec = importlib.util.spec_from_file_location("reuse_pesq_pure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


try:
    from pesq import pesq as _pesq_package  # type: ignore
    PESQ_ENGINE = "pesq-package"
except Exception:  # pragma: no cover - exercised in CI where pesq is absent
    _pesq_package = None
    PESQ_ENGINE = "builtin"

_PESQ_PURE = None


def _pure_pesq():
    global _PESQ_PURE
    if _PESQ_PURE is None:
        _PESQ_PURE = _load_pure_pesq()
    return _PESQ_PURE


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x.ravel()


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = math.gcd(int(sr_in), int(sr_out))
    return resample_poly(x, int(sr_out) // g, int(sr_in) // g)


def _resample_oct(x: np.ndarray, p: int, q: int) -> np.ndarray:
    """Octave-compatible resampler used by the STOI reference implementation."""
    g = math.gcd(int(p), int(q))
    if g > 1:
        p //= g
        q //= g
    log10_rejection = -3.0
    stopband_cutoff_f = 1.0 / (2 * max(p, q))
    roll_off_width = stopband_cutoff_f / 10
    rejection_db = -20 * log10_rejection
    length = int(np.ceil((rejection_db - 8) / (28.714 * roll_off_width)))
    t = np.arange(-length, length + 1)
    ideal = 2 * p * stopband_cutoff_f * np.sinc(2 * stopband_cutoff_f * t)
    if 21 <= rejection_db <= 50:
        beta = 0.5842 * (rejection_db - 21) ** 0.4 + 0.07886 * (rejection_db - 21)
    elif rejection_db > 50:
        beta = 0.1102 * (rejection_db - 8.7)
    else:
        beta = 0.0
    h = np.kaiser(2 * length + 1, beta) * ideal
    return resample_poly(x, p, q, window=h / np.sum(h))


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR (dB) of ``cand`` against ``ref`` (higher better)."""
    ref = _mono(ref)
    cand = _mono(cand)
    n = min(len(ref), len(cand))
    if n == 0:
        return -120.0
    ref, cand = ref[:n], cand[:n]
    alpha = float(np.dot(cand, ref)) / max(float(np.dot(ref, ref)), 1e-12)
    target = alpha * ref
    err = cand - target
    return float(10 * np.log10(max(float(np.sum(target ** 2)), 1e-12)
                               / max(float(np.sum(err ** 2)), 1e-12)))


def lsd(cand: np.ndarray, ref: np.ndarray, n_fft: int = 2048, hop: int = 512,
        floor_db: float = -60.0) -> float:
    """Log-spectral distance (dB, lower better) of ``cand`` against ``ref``.

    Mean over frames of the RMS difference between the 20*log10 magnitude
    spectra of candidate and reference on the mono mix; each frame's spectrum
    is floored 60 dB below its own peak so near-silent bins do not dominate.
    Same math as scripts/eval_quality.py.
    """
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n < 64:
        return 120.0
    c, r = c[:n], r[:n]
    if n < n_fft:
        n_fft = max(64, 1 << int(np.floor(np.log2(n))))
        hop = max(1, n_fft // 4)
    win = np.hanning(n_fft)
    fc = np.lib.stride_tricks.sliding_window_view(c, n_fft)[::hop]
    fr = np.lib.stride_tricks.sliding_window_view(r, n_fft)[::hop]
    if len(fc) == 0:
        return 120.0
    mc = np.abs(np.fft.rfft(fc * win, axis=1))
    mr = np.abs(np.fft.rfft(fr * win, axis=1))
    scale = 10 ** (floor_db / 20)
    floor_c = np.maximum(mc.max(axis=1, keepdims=True) * scale, 1e-12)
    floor_r = np.maximum(mr.max(axis=1, keepdims=True) * scale, 1e-12)
    diff = 20.0 * np.log10(np.maximum(mc, floor_c)) - 20.0 * np.log10(np.maximum(mr, floor_r))
    return float(np.mean(np.sqrt(np.mean(diff ** 2, axis=1))))


def _third_octave_matrix(fs: int = 10000, nfft: int = 512, num_bands: int = 15,
                         min_freq: float = 150.0) -> np.ndarray:
    f = np.linspace(0, fs, nfft + 1)[: nfft // 2 + 1]
    k = np.arange(num_bands, dtype=float)
    freq_low = min_freq * np.power(2.0, (2 * k - 1) / 6)
    freq_high = min_freq * np.power(2.0, (2 * k + 1) / 6)
    obm = np.zeros((num_bands, len(f)))
    for i in range(num_bands):
        fl = int(np.argmin(np.square(f - freq_low[i])))
        fh = int(np.argmin(np.square(f - freq_high[i])))
        obm[i, fl:fh] = 1
    return obm


def _stft_frames(x: np.ndarray, win_size: int = 256, fft_size: int = 512,
                 overlap: int = 2) -> np.ndarray:
    hop = win_size // overlap
    w = np.hanning(win_size + 2)[1:-1]
    if len(x) <= win_size:
        return np.zeros((0, fft_size // 2 + 1), dtype=complex)
    frames = [np.fft.rfft(w * x[i:i + win_size], n=fft_size)
              for i in range(0, len(x) - win_size, hop)]
    if not frames:
        return np.zeros((0, fft_size // 2 + 1), dtype=complex)
    return np.array(frames)


def _overlap_and_add(frames: np.ndarray, hop: int) -> np.ndarray:
    num_frames, framelen = frames.shape
    segments = -(-framelen // hop)
    signal = np.pad(frames, ((0, segments), (0, segments * hop - framelen)))
    signal = signal.reshape((num_frames + segments, segments, hop))
    signal = np.transpose(signal, [1, 0, 2]).reshape((-1, hop))
    signal = signal[:-segments]
    signal = signal.reshape((segments, num_frames + segments - 1, hop))
    signal = np.sum(signal, axis=0)
    end = (num_frames - 1) * hop + framelen
    return signal.reshape(-1)[:end]


def _remove_silent_frames(x: np.ndarray, y: np.ndarray, dyn_range: float = 40.0,
                          framelen: int = 256, hop: int = 128):
    if len(x) <= framelen:
        return np.zeros(0), np.zeros(0)
    w = np.hanning(framelen + 2)[1:-1]
    x_frames = np.array([w * x[i:i + framelen] for i in range(0, len(x) - framelen, hop)])
    y_frames = np.array([w * y[i:i + framelen] for i in range(0, len(x) - framelen, hop)])
    if x_frames.ndim == 1 or len(x_frames) == 0:
        return np.zeros(0), np.zeros(0)
    x_energies = 20 * np.log10(np.linalg.norm(x_frames, axis=1) + EPS)
    mask = (np.max(x_energies) - dyn_range - x_energies) < 0
    return _overlap_and_add(x_frames[mask], hop), _overlap_and_add(y_frames[mask], hop)


def stoi(cand: np.ndarray, ref: np.ndarray, sr: int) -> float:
    """Short-time objective intelligibility (0..1, higher better) of ``cand``
    against clean reference ``ref`` (Taal et al. 2011, as in pystoi 0.4.1)."""
    x = _mono(ref)
    y = _mono(cand)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    if sr != 10000:
        x = _resample_oct(x, 10000, int(sr))
        y = _resample_oct(y, 10000, int(sr))
    x, y = _remove_silent_frames(x, y)
    if len(x) == 0:
        return 1e-5
    x_spec = _stft_frames(x).T
    y_spec = _stft_frames(y).T
    n_frames = 30
    if x_spec.shape[-1] < n_frames:
        return 1e-5
    obm = _third_octave_matrix()
    x_tob = np.sqrt(np.matmul(obm, np.square(np.abs(x_spec))))
    y_tob = np.sqrt(np.matmul(obm, np.square(np.abs(y_spec))))
    x_segments = np.array([x_tob[:, m - n_frames:m] for m in range(n_frames, x_tob.shape[1] + 1)])
    y_segments = np.array([y_tob[:, m - n_frames:m] for m in range(n_frames, y_tob.shape[1] + 1)])
    beta = -15.0
    normalization = (np.linalg.norm(x_segments, axis=2, keepdims=True)
                     / (np.linalg.norm(y_segments, axis=2, keepdims=True) + EPS))
    y_norm = y_segments * normalization
    clip_value = 10 ** (-beta / 20)
    y_primes = np.minimum(y_norm, x_segments * (1 + clip_value))
    y_primes = y_primes - np.mean(y_primes, axis=2, keepdims=True)
    x_segments = x_segments - np.mean(x_segments, axis=2, keepdims=True)
    y_primes /= (np.linalg.norm(y_primes, axis=2, keepdims=True) + EPS)
    x_segments /= (np.linalg.norm(x_segments, axis=2, keepdims=True) + EPS)
    correlations = y_primes * x_segments
    return float(np.sum(correlations) / (x_segments.shape[0] * x_segments.shape[1]))


def pesq_score(ref: np.ndarray, deg: np.ndarray, sr: int, mode: str = "wb"):
    """PESQ MOS-LQO of ``deg`` against ``ref`` at ``sr`` Hz.

    Returns ``(score, error)``; ``error`` is None on success and a short
    reason string when the pair cannot be scored (too short, silent, ...).
    """
    target = 16000 if mode == "wb" else 8000
    r = _mono(ref)
    d = _mono(deg)
    n = min(len(r), len(d))
    r, d = r[:n], d[:n]
    if sr != target:
        r = _resample(r, int(sr), target)
        d = _resample(d, int(sr), target)
    n = min(len(r), len(d))
    r, d = r[:n], d[:n]
    if len(r) < target // 4:
        return None, "too short (< 0.25 s)"
    max_val = max(float(np.max(np.abs(r))), float(np.max(np.abs(d))))
    if max_val <= 0.0:
        return None, "silent signal"
    try:
        if _pesq_package is not None:
            score = float(_pesq_package(target, (r / max_val).astype(np.float32),
                                        (d / max_val).astype(np.float32), mode))
        else:
            score = float(_pure_pesq().pesq(r, d, target, mode))
        return score, None
    except Exception as e:  # pragma: no cover - defensive
        return None, f"{type(e).__name__}: {e}"


def _band_db(x: np.ndarray, sr: int, lo: float) -> float:
    mono = _mono(x)
    if len(mono) < 4096:
        return -120.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / sr)
    return float(10 * np.log10(max(float(spec[freqs >= lo].sum()), 1e-12)))


def hf_db(cand: np.ndarray, ref: np.ndarray, sr: int, lo: float = HF_HZ) -> float:
    """High-band energy difference vs the reference (dB, higher better)."""
    return _band_db(cand, sr, lo) - _band_db(ref, sr, lo)


def max_abs_diff(cand: np.ndarray, ref: np.ndarray) -> float:
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n == 0:
        return 0.0
    return float(np.max(np.abs(c[:n] - r[:n])))


def snr_db(cand: np.ndarray, ref: np.ndarray) -> float:
    c = _mono(cand)
    r = _mono(ref)
    n = min(len(c), len(r))
    if n == 0:
        return -120.0
    c, r = c[:n], r[:n]
    err = c - r
    return float(10 * np.log10(max(float(np.sum(r ** 2)), 1e-12)
                               / max(float(np.sum(err ** 2)), 1e-12)))


def score_pair(cand: np.ndarray, ref: np.ndarray, sr: int, ref_kind: str,
               metrics=DEFAULT_METRICS, pesq_mode: str = "wb") -> dict:
    """Score ``cand`` against ``ref`` with the metrics valid for ``ref_kind``.

    Returns ``{metric: {"value": float|None, "unit": str, "higher_is_better": bool,
    "reference": ref_kind, "error": str|None}}``.
    """
    if ref_kind not in REFERENCE_KINDS:
        raise ValueError(f"unknown reference kind '{ref_kind}' (expected one of {REFERENCE_KINDS})")
    out = {}
    for name in metrics:
        spec = METRIC_SPECS[name]
        if ref_kind not in spec["references"]:
            continue
        entry = {"value": None, "unit": spec["unit"],
                 "higher_is_better": spec["higher_is_better"],
                 "reference": ref_kind, "error": None}
        try:
            if name == "si_sdr":
                entry["value"] = si_sdr(cand, ref)
            elif name == "lsd":
                entry["value"] = lsd(cand, ref)
            elif name == "stoi":
                entry["value"] = stoi(cand, ref, sr)
            elif name == "pesq":
                value, error = pesq_score(ref, cand, sr, pesq_mode)
                entry["value"] = value
                entry["error"] = error
            elif name == "hf_db":
                entry["value"] = hf_db(cand, ref, sr)
            elif name == "max_abs":
                entry["value"] = max_abs_diff(cand, ref)
            elif name == "snr_db":
                entry["value"] = snr_db(cand, ref)
        except Exception as e:  # pragma: no cover - defensive
            entry["error"] = f"{type(e).__name__}: {e}"
        out[name] = entry
    return out


def probe(path: Path) -> tuple[float, int]:
    """(duration seconds, channels) of the first audio stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=channels:format=duration",
                        "-of", "json", str(path)],
                       capture_output=True, text=True, check=True, timeout=60)
    d = json.loads(r.stdout)
    return float(d["format"]["duration"]), int(d["streams"][0]["channels"])


def decode(path: Path) -> tuple[np.ndarray, int]:
    """Decode any audio file to float64 [n, channels] plus its sample rate."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=channels,sample_rate",
                        "-of", "json", str(path)],
                       capture_output=True, text=True, check=True, timeout=60)
    info = json.loads(r.stdout)["streams"][0]
    channels = int(info["channels"])
    sr = int(info["sample_rate"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                         capture_output=True, check=True, timeout=600).stdout
    x = np.frombuffer(raw, np.float32).reshape(-1, channels).astype(np.float64)
    return x, sr


def _fmt_value(name: str, entry: dict) -> str:
    if entry["value"] is None:
        return f"n/a ({entry['error'] or 'unavailable'})"
    v = entry["value"]
    if name in ("max_abs",):
        return f"{v:.6f}"
    if name == "stoi":
        return f"{v:.4f}"
    if name == "pesq":
        return f"{v:.3f}"
    return f"{v:.2f}"


def score_files(cand_path: Path, ref_path: Path, ref_kind: str,
                metrics=DEFAULT_METRICS, pesq_mode: str = "wb") -> dict:
    cand, sr = decode(cand_path)
    ref, sr_ref = decode(ref_path)
    if sr != sr_ref:
        raise ValueError(f"sample rate mismatch: {cand_path} is {sr} Hz, {ref_path} is {sr_ref} Hz")
    return score_pair(cand, ref, sr, ref_kind, metrics, pesq_mode)


def _match_outputs(cand_dir: Path, ref_dir: Path) -> list[tuple[Path, Path]]:
    def index(d: Path) -> dict[str, Path]:
        out = {}
        for p in sorted(d.iterdir()):
            if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
                continue
            stem = p.stem
            if stem.endswith(".enhanced"):
                stem = stem[: -len(".enhanced")]
            out[stem] = p
        return out
    cand = index(cand_dir)
    ref = index(ref_dir)
    pairs = []
    for stem in sorted(set(cand) & set(ref)):
        pairs.append((cand[stem], ref[stem]))
    return pairs


def selftest() -> int:
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 440 * t))[:, None]
    assert si_sdr(x, x) > 100, si_sdr(x, x)
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    s = si_sdr(noisy, x)
    assert 30 < s < 50, s
    assert lsd(x, x) < 1e-6, lsd(x, x)
    d = lsd(noisy, x)
    assert 0 < d < 60, d
    louder = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape)
    assert lsd(noisy, x) < lsd(louder, x)
    assert abs(hf_db(x, x, sr)) < 1e-9
    assert max_abs_diff(x, x) == 0.0
    assert snr_db(x, x) > 100
    # STOI: identical signals score ~1, noise scores lower
    speech = _speech_like(sr * 2, sr, np.random.default_rng(1))
    assert stoi(speech, speech, sr) > 0.99, stoi(speech, speech, sr)
    noisy_speech = speech + 0.05 * np.random.default_rng(2).standard_normal(len(speech))
    assert stoi(noisy_speech, speech, sr) < stoi(speech, speech, sr)
    # PESQ: identical signals score high, noise scores lower
    p_clean, err = pesq_score(speech, speech, sr)
    assert err is None and p_clean > 4.0, (p_clean, err)
    p_noisy, err = pesq_score(speech, noisy_speech, sr)
    assert err is None and p_noisy < p_clean, (p_noisy, p_clean)
    # score_pair labels the reference kind on every metric
    res = score_pair(noisy, x, sr, "clean")
    assert res["si_sdr"]["reference"] == "clean"
    assert "max_abs" not in res  # not meaningful against clean
    res_fp32 = score_pair(noisy, x, sr, "fp32")
    assert "max_abs" in res_fp32 and "snr_db" not in res_fp32
    print("selftest ok")
    return 0


def _speech_like(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / sr
    f0 = 130.0 + 12.0 * np.sin(2 * np.pi * 1.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = np.zeros(n)
    for k in range(1, 25):
        x += np.sin(k * phase + 0.3 * k) / k ** 1.1
    env = 0.15 + 0.85 * np.clip(np.sin(2 * np.pi * 3.5 * t) ** 2, 0, 1) ** 0.7
    x = x * env + 0.01 * rng.standard_normal(n)
    return x / max(np.max(np.abs(x)), 1e-9) * 0.3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show metrics, reference kinds and PESQ engine")
    ap.add_argument("--selftest", action="store_true", help="check the metric math (free)")
    ap.add_argument("--cand", help="candidate audio file")
    ap.add_argument("--ref", help="reference audio file")
    ap.add_argument("--cand-dir", help="directory of candidate outputs")
    ap.add_argument("--ref-dir", help="directory of reference outputs")
    ap.add_argument("--ref-kind", choices=REFERENCE_KINDS,
                    help="what the reference is: clean, fp32 or production")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS),
                    help="comma-separated subset of metrics")
    ap.add_argument("--pesq-mode", choices=("wb", "nb"), default="wb")
    ap.add_argument("--json", action="store_true", help="print one JSON object on the last line")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()
    if a.list or not (a.cand or a.cand_dir):
        print("reference kinds:")
        for kind in REFERENCE_KINDS:
            print(f"  {kind:<12} " + {
                "clean": "clean ground-truth speech",
                "fp32": "fp32 reference output (--amp none --sr 48000, 30 s windows, 50 % overlap)",
                "production": "current production output (48 kHz bf16, default window/hop)",
            }[kind])
        print("\nmetrics:")
        for name, spec in METRIC_SPECS.items():
            direction = "higher better" if spec["higher_is_better"] else "lower better"
            refs = ", ".join(spec["references"])
            print(f"  {name:<8} {spec['unit'] or '-':<8} {direction:<13} vs {refs:<28} {spec['description']}")
        print(f"\nPESQ engine: {PESQ_ENGINE}")
        print("run with --cand FILE --ref FILE --ref-kind KIND (free, local)")
        return 0

    metrics = [m.strip() for m in a.metrics.split(",") if m.strip()]
    unknown = [m for m in metrics if m not in METRIC_SPECS]
    if unknown:
        print(f"error: unknown metric(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    if not a.ref_kind:
        print("error: --ref-kind is required (clean, fp32 or production)", file=sys.stderr)
        return 2

    if a.cand_dir:
        if not a.ref_dir:
            print("error: --ref-dir is required with --cand-dir", file=sys.stderr)
            return 2
        if not Path(a.cand_dir).is_dir() or not Path(a.ref_dir).is_dir():
            print("error: candidate or reference directory not found", file=sys.stderr)
            return 2
        pairs = _match_outputs(Path(a.cand_dir), Path(a.ref_dir))
        if not pairs:
            print("error: no matching output files", file=sys.stderr)
            return 2
        rows = []
        for cand_p, ref_p in pairs:
            try:
                res = score_files(cand_p, ref_p, a.ref_kind, metrics, a.pesq_mode)
            except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            rows.append({"name": cand_p.name, "metrics": res})
            parts = "  ".join(f"{k} {_fmt_value(k, v)}" for k, v in res.items())
            print(f"{cand_p.name:<32} {parts}")
        if a.json:
            print(json.dumps({"ref_kind": a.ref_kind, "pesq_engine": PESQ_ENGINE, "rows": rows}))
        return 0

    if not a.ref:
        print("error: --ref is required with --cand", file=sys.stderr)
        return 2
    try:
        res = score_files(Path(a.cand), Path(a.ref), a.ref_kind, metrics, a.pesq_mode)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"candidate: {a.cand}")
    print(f"reference: {a.ref} ({a.ref_kind})")
    for name, entry in res.items():
        direction = "higher better" if entry["higher_is_better"] else "lower better"
        unit = f" {entry['unit']}" if entry["unit"] else ""
        print(f"  {name:<8} {_fmt_value(name, entry)}{unit:<9} vs {entry['reference']} ({direction})")
    if a.json:
        print(json.dumps({"ref_kind": a.ref_kind, "pesq_engine": PESQ_ENGINE, "metrics": res}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
