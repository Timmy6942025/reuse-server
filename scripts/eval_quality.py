#!/usr/bin/env python3
"""Quality gate for the enhancement path: enhance a small fixed reference set
on Modal, score each output against the fp32 reference with SI-SDR and LSD,
print REX, and exit non-zero when the worst clip is below the 40 dB gate.

    python scripts/eval_quality.py --list       # reference set, configs, gate (free)
    python scripts/eval_quality.py --selftest   # metric math and clip generator (free)
    python scripts/eval_quality.py --run        # real Modal GPU run (costs GPU time)

--run enhances the reference set twice: once with the fp32 reference config
(--sr 48000 --amp none --window 30 --hop 15) and once with the candidate config
(default: 48 kHz bf16, flags --sr 48000). Each output is scored against the
reference with SI-SDR (higher is better) and log-spectral distance, LSD (lower
is better); the worst clip's SI-SDR is the gate value. REX comes from
experiments/hillclimb/rex.py using the candidate run's measured `gpu_seconds`
from the CLI summary (not wall `seconds`) and audio seconds. This script wraps
experiments/eval/evaluate.py and experiments/hillclimb/rex.py without modifying
either.

The built-in reference set is generated deterministically (a mono speech-like
clip and a stereo wideband clip), so the gate works in a fresh checkout without
the gitignored benchmark MP3s. Pass --clips FILE... to score real speech
instead. Costs GPU time: about two cents per run for the built-in set.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR = 48000

# (stem, seconds, channels, kind) - fixed, deterministic, small
REFERENCE_SET = [
    ("eval-speech-mono", 3.0, 1, "speech"),
    ("eval-wideband-stereo", 2.5, 2, "wideband"),
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVALUATE = _load("reuse_experiment_evaluate", ROOT / "experiments" / "eval" / "evaluate.py")
REX = _load("reuse_experiment_rex", ROOT / "experiments" / "hillclimb" / "rex.py")

GATE_DB = float(REX.GATE_DB)
DEFAULT_CONFIG = "48 kHz bf16"


def lsd(cand: np.ndarray, ref: np.ndarray, n_fft: int = 2048, hop: int = 512,
        floor_db: float = -60.0) -> float:
    """Log-spectral distance in dB (lower is better): mean over frames of the
    RMS difference between the 20*log10 magnitude spectra of candidate and
    reference, on the mono mix. Each frame's spectrum is floored 60 dB below
    its own peak so near-silent bins do not dominate."""
    c = np.asarray(cand, np.float64)
    r = np.asarray(ref, np.float64)
    if c.ndim > 1:
        c = c.mean(axis=1)
    if r.ndim > 1:
        r = r.mean(axis=1)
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


def _formant(x: np.ndarray, sr: int, peaks: list[tuple[float, float, float]]) -> np.ndarray:
    spec = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    gain = np.full_like(freqs, 0.05)
    for f, bw, g in peaks:
        gain += g * np.exp(-0.5 * ((freqs - f) / bw) ** 2)
    return np.fft.irfft(spec * gain, n=len(x))


def _speech_like(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / sr
    f0 = 130.0 + 12.0 * np.sin(2 * np.pi * 1.3 * t) + 4.0 * np.sin(2 * np.pi * 0.7 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = np.zeros(n)
    for k in range(1, 31):
        x += np.sin(k * phase + 0.3 * k) / k ** 1.1
    x = _formant(x, sr, [(650, 120, 1.0), (1300, 180, 0.7), (2600, 300, 0.45), (3800, 500, 0.25)])
    env = 0.15 + 0.85 * np.clip(np.sin(2 * np.pi * 3.5 * t) ** 2, 0, 1) ** 0.7
    x = x * env + 0.01 * rng.standard_normal(n)
    return x / max(np.max(np.abs(x)), 1e-9) * 0.3


def _wideband(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / sr
    out = np.zeros((n, 2))
    for ch in range(2):
        f0 = 140.0 + 6.0 * ch + 10.0 * np.sin(2 * np.pi * (1.1 + 0.2 * ch) * t)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        x = np.zeros(n)
        for k in range(1, 71):
            x += np.sin(k * phase + 0.2 * k * (ch + 1)) / k
        x = _formant(x, sr, [(650, 120, 1.0), (1300, 180, 0.7), (2600, 300, 0.5),
                             (4500, 600, 0.35), (7000, 900, 0.25)])
        hiss = np.diff(rng.standard_normal(n), prepend=0.0)
        env = 0.15 + 0.85 * np.clip(np.sin(2 * np.pi * (3.0 + 0.4 * ch) * t) ** 2, 0, 1) ** 0.7
        out[:, ch] = (x + 0.08 * hiss) * env
    out /= max(np.max(np.abs(out)), 1e-9)
    return out * 0.3


def _write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def write_reference_set(out_dir: Path) -> list[Path]:
    """Write the fixed reference set as 16-bit WAVs; same bytes every run."""
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for i, (stem, secs, channels, kind) in enumerate(REFERENCE_SET):
        rng = np.random.default_rng(1000 + i)
        n = int(round(secs * SR))
        x = _speech_like(n, SR, rng) if kind == "speech" else _wideband(n, SR, rng)
        if channels == 1 and x.ndim > 1:
            x = x.mean(axis=1)
        p = out_dir / f"{stem}.wav"
        _write_wav(p, x)
        clips.append(p)
    return clips


def _enhance(flags: list[str], out_dir: Path, clips: list[Path]) -> dict:
    """One Modal batch through experiments/eval/evaluate.py (faked in tests)."""
    out_dir = Path(out_dir).resolve()
    clips = [Path(c).resolve() for c in clips]
    prev = os.getcwd()
    os.chdir(ROOT)
    try:
        return EVALUATE._enhance(flags, out_dir, clips)
    finally:
        os.chdir(prev)


def _score(cand_path: Path, ref_path: Path) -> tuple[float, float]:
    cand = EVALUATE._decode(cand_path)
    ref = EVALUATE._decode(ref_path)
    return float(EVALUATE.si_sdr(cand, ref)), lsd(cand, ref)


def run_eval(config: str = DEFAULT_CONFIG, clips: list[Path] | None = None,
             workdir: Path | None = None, gate: float = GATE_DB) -> dict:
    if config not in EVALUATE.CONFIGS:
        raise ValueError(f"unknown config '{config}' (see --list)")
    flags = list(EVALUATE.CONFIGS[config])
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="reuse_eval_quality_"))
    work.mkdir(parents=True, exist_ok=True)
    if clips:
        clips = [Path(c) for c in clips]
        missing = [c for c in clips if not c.is_file()]
        if missing:
            raise FileNotFoundError("missing clip(s): " + ", ".join(map(str, missing)))
    else:
        clips = write_reference_set(work / "clips")
    print(f"working in {work}", flush=True)
    total_s = sum(EVALUATE._probe(c)[0] for c in clips)

    ref_dir = work / "reference"
    ref_summary = _enhance(EVALUATE.REFERENCE, ref_dir, clips)
    print(f"reference ({' '.join(EVALUATE.REFERENCE)}): {ref_summary['seconds']} s, "
          f"~${ref_summary['cost_usd']}", flush=True)

    out_dir = work / EVALUATE._slug(config)
    cand_summary = _enhance(flags, out_dir, clips)
    cand_wall = float(cand_summary.get("seconds") or 0.0)
    gpu_raw = cand_summary.get("gpu_seconds")
    gpu_s = float(gpu_raw) if gpu_raw is not None else cand_wall
    print(f"candidate {config} ({' '.join(flags) or 'no flags'}): "
          f"{cand_summary['seconds']} s wall, {gpu_s:.1f} s GPU, "
          f"~${cand_summary['cost_usd']}", flush=True)

    raw: list[tuple[str, float, float]] = []
    for c in clips:
        ref_p = ref_dir / f"{c.stem}.enhanced.wav"
        out_p = out_dir / f"{c.stem}.enhanced.wav"
        if not ref_p.is_file():
            raise FileNotFoundError(f"reference output missing for {c.name}: {ref_p}")
        if not out_p.is_file():
            raise FileNotFoundError(f"candidate output missing for {c.name}: {out_p}")
        si, ld = _score(out_p, ref_p)
        raw.append((c.name, si, ld))
        print(f"  {c.name:<24} SI-SDR {si:7.2f} dB  LSD {ld:6.2f} dB", flush=True)

    worst_si = min(s for _, s, _ in raw)
    worst_lsd = max(d for _, _, d in raw)
    gpu = str(cand_summary.get("gpu") or "L40S")
    if gpu not in REX.PRICE:
        gpu = "L40S"
    audio_s = round(total_s, 1)
    row = {"name": config, "audio_s": audio_s, "gpu_s": round(gpu_s, 1),
           "si_sdr": round(worst_si, 2), "gpu": gpu}
    q = REX.quality(worst_si)
    rex_score = REX.rex(audio_s, gpu_s, q, REX.PRICE[gpu])
    cost = float(ref_summary.get("cost_usd") or 0.0) + float(cand_summary.get("cost_usd") or 0.0)
    si_rounded = round(worst_si, 2)
    return {
        "config": config,
        "flags": flags,
        "clips": [c.name for c in clips],
        "per_clip": [{"name": n, "si_sdr": round(s, 2), "lsd": round(d, 2)} for n, s, d in raw],
        "si_sdr": si_rounded,
        "lsd": round(worst_lsd, 2),
        "gate": gate,
        "passed": si_rounded >= gate,
        "rex": round(rex_score, 2),
        "q": round(q, 2),
        "gpu": gpu,
        "gpu_s": round(gpu_s, 1),
        "audio_s": audio_s,
        "seconds": round(float(ref_summary.get("seconds") or 0.0) + cand_wall, 1),
        "cost_usd": round(cost, 4),
        "row": row,
        "table": REX.table([row]),
        "workdir": str(work),
    }


def selftest() -> int:
    sr = 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr))[:, None]
    assert EVALUATE.si_sdr(x, x) > 100, EVALUATE.si_sdr(x, x)
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    s = EVALUATE.si_sdr(noisy, x)
    assert 30 < s < 50, s
    assert lsd(x, x) < 1e-6, lsd(x, x)
    d = lsd(noisy, x)
    assert 0 < d < 60, d
    louder = x + 0.05 * np.random.default_rng(0).standard_normal(x.shape)
    assert lsd(noisy, x) < lsd(louder, x)
    with tempfile.TemporaryDirectory() as tmp:
        a = write_reference_set(Path(tmp) / "a")
        b = write_reference_set(Path(tmp) / "b")
        assert [p.name for p in a] == [p.name for p in b]
        for pa, pb in zip(a, b):
            assert pa.read_bytes() == pb.read_bytes(), pa.name
        for p, (_, secs, channels, _) in zip(a, REFERENCE_SET):
            y = EVALUATE._decode(p)
            assert y.shape == (int(round(secs * SR)), channels), (p.name, y.shape)
            assert np.max(np.abs(y)) > 0.05, p.name
    print("selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the reference set, configs and gate (free)")
    ap.add_argument("--selftest", action="store_true", help="check the metric math and clip generator (free)")
    ap.add_argument("--run", action="store_true", help="enhance on Modal (costs GPU time)")
    ap.add_argument("--config", default=DEFAULT_CONFIG,
                    help=f"candidate config from evaluate.py (default: {DEFAULT_CONFIG})")
    ap.add_argument("--clips", nargs="*", help="override the built-in reference set with real audio files")
    ap.add_argument("--gate", type=float, default=GATE_DB,
                    help=f"minimum worst-clip SI-SDR in dB (default: {GATE_DB:g})")
    ap.add_argument("--workdir", help="keep enhanced files here (default: a temp dir)")
    ap.add_argument("--json", action="store_true", help="print one JSON result object on the last line")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()
    if a.list or not a.run:
        print("reference set (generated deterministically):")
        for stem, secs, channels, kind in REFERENCE_SET:
            print(f"  {stem:<24} {secs:g} s  {channels} ch  {kind}")
        print("\nreference (the ceiling, not scored):\n  " + " ".join(EVALUATE.REFERENCE))
        print("\ncandidate configs:")
        for name, flags in EVALUATE.CONFIGS.items():
            mark = " (default)" if name == DEFAULT_CONFIG else ""
            print(f"  {name:<28} {' '.join(flags) or '(no flags)'}{mark}")
        print(f"\ngate: worst-clip SI-SDR >= {GATE_DB:g} dB")
        print("run it with --run (spends GPU time)")
        return 0

    try:
        result = run_eval(a.config, [Path(c) for c in a.clips] if a.clips else None,
                          Path(a.workdir) if a.workdir else None, a.gate)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            return 2
        return int(e.code) if isinstance(e.code, int) else 2

    print(f"\nworst SI-SDR {result['si_sdr']:.2f} dB  worst LSD {result['lsd']:.2f} dB  "
          f"gate {result['gate']:g} dB")
    print(f"REX {result['rex']:.2f}  (Q {result['q']:.2f}, {result['gpu']}, "
          f"{result['gpu_s']:.1f} s GPU for {result['audio_s']:.1f} s audio, "
          f"~${result['cost_usd']:.3f})")
    print("\n" + result["table"])
    verdict = "PASS" if result["passed"] else "FAIL"
    print(f"\n{verdict} quality gate: {result['si_sdr']:.2f} dB "
          f"{'>=' if result['passed'] else '<'} {result['gate']:g} dB")
    if a.json:
        print(json.dumps({k: v for k, v in result.items() if k != "table"}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
