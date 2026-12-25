#!/usr/bin/env python3
"""Python reference metrics CLI (production equivalent) for bench_compare.py.

Computes SI-SDR and LSD with the repo's existing evaluation functions
(experiments/eval/evaluate.py, scripts/eval_quality.py) and LUFS / true peak
with ffmpeg's ebur128 filter, on the same files as `blood-eval metrics`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EVAL = _load("reuse_eval", ROOT / "experiments" / "eval" / "evaluate.py")
QUAL = _load("reuse_quality", ROOT / "scripts" / "eval_quality.py")


def ebur128(path: str) -> tuple[float | None, float | None]:
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-i", str(path),
         "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=1800)
    i = re.findall(r"I:\s+(-?[0-9.]+)\s+LUFS", r.stderr)
    tp = re.findall(r"Peak:\s+(-?[0-9.]+)\s+dBFS", r.stderr)
    return (float(i[-1]) if i else None, float(tp[-1]) if tp else None)


def frame_si_sdr(cand, ref, sr: int, frame_s: float = 1.0, hop_s: float = 0.5):
    fl = int(round(frame_s * sr))
    hop = int(round(hop_s * sr))
    out = []
    for s in range(0, len(ref) - fl + 1, hop):
        out.append((s / sr, EVAL.si_sdr(cand[s:s + fl], ref[s:s + fl])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    t0 = time.perf_counter()
    ref = EVAL._decode(Path(a.ref))
    cand = EVAL._decode(Path(a.cand))
    si = EVAL.si_sdr(cand, ref)
    lsd = QUAL.lsd(cand, ref)
    sr = 48000
    fr = frame_si_sdr(cand, ref, sr)
    worst = min(fr, key=lambda x: x[1]) if fr else (0.0, si)
    lufs_r, tp_r = ebur128(a.ref)
    lufs_c, tp_c = ebur128(a.cand)
    ms = (time.perf_counter() - t0) * 1000.0
    out = {
        "ref": a.ref, "cand": a.cand,
        "si_sdr_db": si, "lsd_db": lsd,
        "worst_frame_si_sdr_db": worst[1], "worst_frame_at_s": worst[0],
        "lufs_ref": lufs_r, "lufs_cand": lufs_c,
        "true_peak_ref": tp_r, "true_peak_cand": tp_c,
        "ms": ms,
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
