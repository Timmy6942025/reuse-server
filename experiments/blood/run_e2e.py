#!/usr/bin/env python3
"""Real end-to-end CLI runs: WAV input vs FLAC input on the same audio.

Runs the production CLI unchanged in batch mode (the batch summary carries
gpu_only_seconds / container_seconds / cost_usd) on a WAV file and on FLAC
copies of it, alternating per repeat to spread run-to-run variance, and writes
the JSON that bench_compare.py --e2e-json consumes.

    python experiments/blood/run_e2e.py \
        --wav clip600-mono16.wav \
        --flac clip600-mono16.ff.flac --flac clip600-mono16.blood.flac \
        --repeat 2 \
        --out-dir ~/reus70-bench/e2e-batch \
        --out ~/reus70-bench/e2e-batch-results.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", required=True, help="WAV input to run")
    ap.add_argument("--flac", action="append", default=[], help="FLAC input(s) to run (repeatable)")
    ap.add_argument("--repeat", type=int, default=1, help="repeats per input (default 1)")
    ap.add_argument("--out-dir", required=True, help="directory for per-run output folders")
    ap.add_argument("--out", required=True, help="JSON results path")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for `python -m cli`")
    ap.add_argument("--sr", default="48000")
    ap.add_argument("--amp", default="bf16")
    ap.add_argument("--window", default="30")
    ap.add_argument("--hop", default="15")
    ap.add_argument("--out-ext", default="flac")
    a = ap.parse_args()

    wav = Path(a.wav).resolve()
    flacs = [Path(p).resolve() for p in a.flac]
    out_dir = Path(a.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for rep in range(1, max(1, a.repeat) + 1):
        runs = [("wav-input", rep, wav)] + [("flac-input", rep, p) for p in flacs]
        for kind, n, src in runs:
            name = f"{kind}-{n}" if len(flacs) <= 1 else f"{kind}-{n}-{flacs.index(src) + 1}"
            run_dir = out_dir / name
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [a.python, "-m", "cli", "enhance", str(src), "--out-dir", str(run_dir),
                   "--out-ext", a.out_ext, "--sr", a.sr, "--amp", a.amp,
                   "--window", a.window, "--hop", a.hop, "--json"]
            t0 = time.perf_counter()
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
            wall = time.perf_counter() - t0
            lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
            summary = json.loads(lines[-1]) if lines else {}
            outs = sorted(p for p in run_dir.glob(f"*.{a.out_ext}"))
            row = {
                "name": name,
                "input": str(src),
                "input_bytes": src.stat().st_size,
                "output": str(outs[0]) if outs else "",
                "output_bytes": outs[0].stat().st_size if outs else 0,
                "wall_s": round(wall, 2),
                "returncode": r.returncode,
                "summary": summary,
            }
            if r.returncode != 0:
                row["stderr_tail"] = r.stderr[-800:]
            results.append(row)
            print(json.dumps(row), flush=True)
    Path(a.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
