#!/usr/bin/env python3
"""A reproducible quality number for hill climbing: enhance fixed clips with
one or more configs and score each output against a reference with SI-SDR.

    python experiments/eval/evaluate.py --list      # clips, configs, reference
    python experiments/eval/evaluate.py --selftest  # free: checks the math
    python experiments/eval/evaluate.py --run       # real Modal GPU jobs

--run enhances every benchmark clip once per config, in one batch per config
(one container, one startup), scores each output against the reference config
with SI-SDR, and prints the rows as REX-ready JSON (then the REX table from
experiments/hillclimb/rex.py). Q is the worst clip's SI-SDR, so one bad file
cannot hide behind good ones.

The reference is the quality ceiling - fp32, 48 kHz, 50 % overlap - so SI-SDR
measures what a candidate gives up, not the model's absolute quality. Rate
changes are the known blind spot: 32 kHz on band-limited speech sounds
identical but scores lower against a 48 kHz reference (the lost band is above
16 kHz), so confirm rate decisions by ear, as the console's A/B does.

Needs ffmpeg; --run also needs a Modal account signed in (`reuse doctor`).
Costs GPU time: about a cent per 40 s clip per config.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# fixed benchmark set: 70 s of real speech, both band-limited sermons.
# That is ONE content class of a universal enhancer (noise, reverb, clipping,
# codec, 8-48 kHz, multilingual): add degraded or wideband clips before
# treating the ranking as general.
CLIPS = [ROOT / "clip30.mp3", ROOT / "zac-poonen-1john-1_4-1_5-40s.mp3"]

# the quality ceiling every candidate is scored against
REFERENCE = ["--sr", "48000", "--amp", "none", "--window", "30", "--hop", "15"]

CONFIGS = {
    "default (adaptive, bf16)": [],
    "48 kHz bf16": ["--sr", "48000"],
    "48 kHz bf16 hann": ["--sr", "48000", "--window", "30", "--hop", "15"],
    "32 kHz bf16": ["--sr", "32000"],
    "preset fast": ["--preset", "fast"],
    "no overlap": ["--window", "30", "--hop", "30"],
    "fp32 48 kHz": ["--amp", "none", "--sr", "48000"],
}

HF_HZ = 12000.0  # the band a lower processing rate can no longer restore


def _reuse_cmd(*args: str) -> list[str]:
    exe = shutil.which("reuse")
    return [exe, *args] if exe else [sys.executable, "-m", "cli", *args]


def _probe(path: Path) -> tuple[float, int]:
    """(duration seconds, channels) of the first audio stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                        "-show_entries", "stream=channels:format=duration",
                        "-of", "json", str(path)],
                       capture_output=True, text=True, check=True, timeout=60)
    d = json.loads(r.stdout)
    return float(d["format"]["duration"]), int(d["streams"][0]["channels"])


def _decode(path: Path) -> np.ndarray:
    """float32 [n, channels] via ffmpeg - reads every format, f32 WAV included."""
    _, ch = _probe(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"],
                         capture_output=True, check=True, timeout=600).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch).astype(np.float64)


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    """Scale-invariant SDR in dB: higher is closer to the reference."""
    ref = np.asarray(ref, np.float64).ravel()
    cand = np.asarray(cand, np.float64).ravel()
    n = min(len(ref), len(cand))
    if n == 0:
        return -120.0
    ref, cand = ref[:n], cand[:n]
    alpha = float(np.dot(cand, ref)) / max(float(np.dot(ref, ref)), 1e-12)
    target = alpha * ref
    err = cand - target
    return float(10 * np.log10(max(np.sum(target ** 2), 1e-12) / max(np.sum(err ** 2), 1e-12)))


def _band_db(x: np.ndarray, sr: int, lo: float) -> float:
    mono = x.mean(axis=1) if x.ndim > 1 else x
    if len(mono) < 4096:
        return -120.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1 / sr)
    return float(10 * np.log10(max(spec[freqs >= lo].sum(), 1e-12)))


def hf_db(cand: np.ndarray, ref: np.ndarray, sr: int, lo: float = HF_HZ) -> float:
    """High-band energy difference vs the reference - catches a lost top end."""
    return _band_db(cand, sr, lo) - _band_db(ref, sr, lo)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _enhance(flags: list[str], out_dir: Path, clips: list[Path] | None = None) -> dict:
    """One batch (all clips) on Modal; returns the CLI's JSON summary."""
    cmd = _reuse_cmd("enhance", *map(str, clips or CLIPS), "--out-dir", str(out_dir),
                     "--out-ext", "wav", "--json", *flags)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        raise SystemExit(f"enhance failed ({' '.join(flags) or 'defaults'}):\n"
                         + (r.stderr.strip()[-600:] or r.stdout[-600:]))
    return json.loads(lines[-1])


def selftest() -> int:
    sr = 16000
    x = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr))[:, None]
    assert si_sdr(x, x) > 100, si_sdr(x, x)
    noisy = x + 0.003 * np.random.default_rng(0).standard_normal(x.shape)
    s = si_sdr(noisy, x)
    assert 30 < s < 50, s  # ~40 dB for this noise level
    assert abs(hf_db(x, x, sr)) < 1e-9
    import wave
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.wav"
        pcm = np.clip(x * 32767, -32768, 32767).astype("<i2")
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes(pcm.tobytes())
        y = _decode(p)
    assert y.shape == (sr, 1), y.shape
    assert abs(y[100, 0] - x[100, 0]) < 1e-3, (y[100, 0], x[100, 0])
    print("selftest ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show the clips and configs")
    ap.add_argument("--selftest", action="store_true", help="check the metric math (free)")
    ap.add_argument("--run", action="store_true", help="enhance on Modal (costs GPU time)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="runs per config: the median time and the worst quality are reported")
    ap.add_argument("--clips", nargs="*",
                    help="override the benchmark clips (e.g. degraded or wideband files)")
    ap.add_argument("--configs", nargs="*", help="subset of the config names")
    ap.add_argument("--workdir", help="keep the enhanced files here (default: a temp dir)")
    ap.add_argument("--out", help="write the REX-ready JSON rows here (one per line)")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()
    if a.list or not a.run:
        print("clips:")
        for c in CLIPS:
            print(f"  {c.relative_to(ROOT)}")
        print("\nreference (the ceiling, not scored):\n  " + " ".join(REFERENCE))
        print("\nconfigs:")
        for name, flags in CONFIGS.items():
            print(f"  {name:<28} {' '.join(flags) or '(defaults)'}")
        print("\nrun them with --run (spends GPU time); score with --out and rex.py")
        return 0

    missing = [c for c in CLIPS if not c.is_file()]
    if missing:
        print(f"error: missing clip(s): {', '.join(map(str, missing))}", file=sys.stderr)
        return 2
    work = Path(a.workdir) if a.workdir else Path(tempfile.mkdtemp(prefix="reuse_eval_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"working in {work}", flush=True)
    clips = [Path(c) for c in a.clips] if a.clips else CLIPS
    total_s = sum(_probe(c)[0] for c in clips)

    ref_dir = work / "reference"
    ref = _enhance(REFERENCE, ref_dir, clips)
    print(f"reference ({' '.join(REFERENCE)}): {ref['seconds']} s, ~${ref['cost_usd']}", flush=True)

    names = a.configs or list(CONFIGS)
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        print(f"error: unknown config(s): {', '.join(unknown)} (see --list)", file=sys.stderr)
        return 2

    rows = []
    for name in names:
        flags = CONFIGS[name]
        out_dir = work / _slug(name)
        times, spent, scores = [], 0.0, []
        for _ in range(max(1, a.repeat)):
            st = _enhance(flags, out_dir, clips)
            times.append(float(st["seconds"]))
            spent += float(st["cost_usd"])
            per = []
            for c in clips:
                ref_p = ref_dir / f"{c.stem}.enhanced.wav"
                out_p = out_dir / f"{c.stem}.enhanced.wav"
                if not out_p.exists():
                    raise SystemExit(f"{name}: no output for {c.name}")
                r, o = _decode(ref_p), _decode(out_p)
                per.append((si_sdr(o, r), hf_db(o, r, 48000)))
            scores.append((min(p[0] for p in per), min(p[1] for p in per)))
        times.sort()
        gpu_s = times[len(times) // 2]          # median: startup noise, not luck
        q, hf = min(scores)                      # worst repeat: never flatter a config
        rows.append({"name": name, "audio_s": round(total_s, 1),
                     "gpu_s": round(gpu_s, 1), "si_sdr": round(q, 2)})
        print(f"{name:<28} {gpu_s:>7.1f} s  ${spent:.3f}  "
              f"SI-SDR {q:6.2f} dB  hf {hf:+5.1f} dB  (n={len(times)})", flush=True)

    text = "\n".join(json.dumps(r) for r in rows)
    if a.out:
        Path(a.out).write_text(text + "\n")
        print(f"\nwrote {a.out}")
    print("\nREX-ready runs:\n" + text)
    sys.path.insert(0, str(ROOT / "experiments" / "hillclimb"))
    import rex
    print("\n" + rex.table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
