#!/usr/bin/env python3
"""REX - the RE-USE Efficiency indeX: quality-adjusted audio hours per dollar.

    REX = Q * audio_hours / cost_usd = Q / (RTF * price_per_hour)

- RTF is GPU seconds per audio second (the number docs/performance.md logs).
- Q is the quality factor: 1.0 when the output is indistinguishable from the
  reference (fp32, full overlap), ramping linearly to 0 at 0 dB SI-SDR, with a
  gate at 40 dB (bf16 vs fp32 measured 44.3 dB - comfortably clear of it).
  No quality number given means Q = 1.0.
- price is dollars per GPU-hour (L40S 1.99, H100 4.29, L4 0.74, A100-40GB 2.19).

Higher is better: hill-climb up. Because REX = Q / (RTF * price), a change that
loses 10 % quality has to save more than 10 % GPU time to pay for itself, and
the right GPU is the one with the lowest RTF * price (that is why H100 loses
here despite its lower RTF). Multiply REX by your monthly credits ($30 on the
Starter plan) to get audio hours per month.

Q is deliberately "bring your own measurement": SI-SDR against the fp32 output
is right for speed knobs (bf16, overlap, kernels). For changes that alter the
bandwidth (32 kHz on band-limited speech) an SI-SDR against 48 kHz punishes a
difference nobody hears - use a listening test or a band-aware reference there,
and set Q by hand if you trust it.

Usage:
    python experiments/hillclimb/rex.py runs.json    # JSON list or one object per line
    python experiments/hillclimb/rex.py --demo
    echo '{"name": "bf16 50%", "audio_s": 600, "gpu_s": 228, "si_sdr": 44.3}' \
        | python experiments/hillclimb/rex.py -

A run object: name, audio_s, gpu_s, and optionally gpu (default L40S), si_sdr
(dB vs the fp32 reference), wall_s, vram_gb.
"""
from __future__ import annotations

import argparse
import json
import sys

GATE_DB = 40.0  # bf16 vs fp32 measured 44.3 dB: comfortably above the gate
PRICE = {"L40S": 1.99, "H100": 4.29, "L4": 0.74, "A100-40GB": 2.19}

# the numbers measured in docs/performance.md, as a self-test and example
DEMO = [
    {"name": "L40S 30s/25% bf16", "gpu": "L40S", "audio_s": 616, "gpu_s": 93.3, "si_sdr": 44.3},
    {"name": "L40S 30s/no overlap", "gpu": "L40S", "audio_s": 616, "gpu_s": 83.2, "si_sdr": 44.3},
    {"name": "H100 30s/no overlap", "gpu": "H100", "audio_s": 616, "gpu_s": 80.1, "si_sdr": 44.3},
    {"name": "L40S stereo 48k 50%", "gpu": "L40S", "audio_s": 600, "gpu_s": 228.0, "si_sdr": 44.3},
    {"name": "L40S stereo 32k 50%", "gpu": "L40S", "audio_s": 600, "gpu_s": 162.0, "si_sdr": 44.3},
    {"name": "L40S mono 48k 50%", "gpu": "L40S", "audio_s": 600, "gpu_s": 138.0, "si_sdr": 44.3},
    {"name": "L40S fp32 48k 50%", "gpu": "L40S", "audio_s": 600, "gpu_s": 258.0, "si_sdr": 60.0},
    {"name": "L4 24s/50%", "gpu": "L4", "audio_s": 600, "gpu_s": 1008.0, "si_sdr": 44.3},
]


def quality(si_sdr_db: float | None, gate_db: float = GATE_DB) -> float:
    """1.0 at the gate or above, linear down to 0 at 0 dB, 1.0 without data."""
    if si_sdr_db is None:
        return 1.0
    return max(0.0, min(1.0, float(si_sdr_db) / gate_db))


def rex(audio_s: float, gpu_s: float, q: float = 1.0,
        price: float = PRICE["L40S"], overhead_usd: float = 0.0) -> float:
    """Audible audio hours per dollar (0 for an empty run).

    `overhead_usd` is non-GPU spend (CPU, RAM, egress) when you care about it.
    """
    cost = gpu_s / 3600 * price + overhead_usd
    if audio_s <= 0 or cost <= 0:
        return 0.0
    return q * audio_s / 3600 / cost


def _load(text: str) -> list[dict]:
    """A JSON list, or one JSON object per line (JSONL)."""
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def table(runs: list[dict]) -> str:
    rows = []
    for r in runs:
        audio_s = float(r.get("audio_s") or 0)
        gpu_s = float(r.get("gpu_s") or 0)
        q = quality(r.get("si_sdr"))
        price = PRICE.get(str(r.get("gpu", "L40S")), PRICE["L40S"])
        score = rex(audio_s, gpu_s, q, price)
        rows.append((score, r, gpu_s / audio_s if audio_s else 0.0, price, q))
    rows.sort(key=lambda x: -x[0])
    head = (f"{'config':<26} {'RTF':>6} {'Q':>5} {'$/audio-h':>10} "
            f"{'REX':>6} {'audio-h/$30':>11}")
    lines = [head, "-" * len(head)]
    for score, r, rtf, price, q in rows:
        extra = "".join(f"  {k} {r[k]:g}" for k in ("wall_s", "vram_gb") if r.get(k) is not None)
        lines.append(f"{str(r.get('name', '?'))[:26]:<26} {rtf:>6.3f} {q:>5.2f} "
                     f"{price * rtf:>10.2f} {score:>6.2f} {score * 30:>11.1f}{extra}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", help="JSON file (list or JSONL), or - for stdin")
    ap.add_argument("--demo", action="store_true", help="score the measured numbers from docs/performance.md")
    a = ap.parse_args(argv)
    if a.demo:
        runs = DEMO
    elif a.runs:
        text = sys.stdin.read() if a.runs == "-" else open(a.runs).read()
        runs = _load(text)
    else:
        ap.print_help()
        return 2
    print(table(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
