#!/usr/bin/env python3
"""Analyze fresh-container outputs from modal_determinism.py::cross_main.

Reads $REUSE_DET_WORK/cross/{n1,n2,n3,b1,b2,b3}/ (default
~/.cache/reuse/determinism/cross; n = benchmark=False, b = benchmark=True)
and reports, per clip and precision:

  * cross-container bit-identity (max_abs, SI-SDR between containers);
  * SI-SDR of production bf16 vs the fp32 reference, within-container and
    against a fixed fp32 reference from another container (the eval-harness
    setup), with the spread across containers;
  * benchmark=False vs benchmark=True differences.

Usage: python experiments/determinism/analyze_cross.py [--work DIR] [--json OUT]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("REUSE_DET_WORK", Path.home() / ".cache" / "reuse" / "determinism")) / "cross"
CLIPS = ("clipped30.wav", "reverb30.wav")


def si_sdr(cand: np.ndarray, ref: np.ndarray) -> float:
    ref = np.asarray(ref, np.float64).ravel()
    cand = np.asarray(cand, np.float64).ravel()
    n = min(len(ref), len(cand))
    ref, cand = ref[:n], cand[:n]
    alpha = float(np.dot(cand, ref)) / max(float(np.dot(ref, ref)), 1e-12)
    target = alpha * ref
    err = cand - target
    return float(10 * np.log10(max(np.sum(target ** 2), 1e-12) / max(np.sum(err ** 2), 1e-12)))


def load_f32(path: Path) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype="<f4").astype(np.float64)


def spread(vals: list[float]) -> float:
    return round(max(vals) - min(vals), 4) if vals else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    work = Path(a.work)
    groups = {"bench_false": ["n1", "n2", "n3"], "bench_true": ["b1", "b2", "b3"]}
    res = {"groups": {}, "clips": {}}
    for clip in CLIPS:
        entry = {"groups": {}}
        for gname, tags in groups.items():
            g = {"bf16": {}, "fp32": {}, "wav": {}}
            for amp in ("bf16", "fp32"):
                outs = {t: load_f32(work / t / f"{clip}.f32_{amp}") for t in tags}
                pairs = []
                for i in range(len(tags)):
                    for j in range(i + 1, len(tags)):
                        a_, b_ = outs[tags[i]], outs[tags[j]]
                        pairs.append({
                            "pair": f"{tags[i]}-{tags[j]}",
                            "max_abs": float(np.max(np.abs(a_ - b_))),
                            "si_sdr": round(si_sdr(a_, b_), 2),
                        })
                g[amp] = {
                    "pairs": pairs,
                    "max_abs_across_containers": max(p["max_abs"] for p in pairs),
                    "bit_identical": all(p["max_abs"] == 0.0 for p in pairs),
                }
            for t in tags:
                g["wav"][t] = {
                    "bf16_sha256": hashlib.sha256((work / t / f"{clip}.wav_bf16").read_bytes()).hexdigest(),
                    "fp32_sha256": hashlib.sha256((work / t / f"{clip}.wav_fp32").read_bytes()).hexdigest(),
                }
            g["wav_bf16_identical"] = len({v["bf16_sha256"] for v in g["wav"].values()}) == 1
            g["wav_fp32_identical"] = len({v["fp32_sha256"] for v in g["wav"].values()}) == 1
            # SI-SDR of production bf16 vs fp32 reference
            within = []
            for t in tags:
                bf = load_f32(work / t / f"{clip}.f32_bf16")
                fp = load_f32(work / t / f"{clip}.f32_fp32")
                within.append(round(si_sdr(bf, fp), 2))
            ref0 = load_f32(work / tags[0] / f"{clip}.f32_fp32")
            cross = []
            for t in tags:
                bf = load_f32(work / t / f"{clip}.f32_bf16")
                cross.append(round(si_sdr(bf, ref0), 2))
            g["bf16_vs_fp32_within_container"] = {
                "values": within, "spread_db": spread(within),
            }
            g["bf16_vs_fp32_fixed_ref"] = {
                "values": cross, "spread_db": spread(cross),
            }
            entry["groups"][gname] = g
        # benchmark=False vs True (first container of each group)
        diff = {}
        for amp in ("bf16", "fp32"):
            n = load_f32(work / "n1" / f"{clip}.f32_{amp}")
            b = load_f32(work / "b1" / f"{clip}.f32_{amp}")
            diff[amp] = {
                "max_abs": float(np.max(np.abs(n - b))),
                "si_sdr": round(si_sdr(n, b), 2),
            }
        entry["bench_false_vs_true"] = diff
        res["clips"][clip] = entry
        print(f"\n=== {clip} ===")
        for gname in groups:
            g = entry["groups"][gname]
            print(f"  {gname}:")
            print(f"    bf16 cross-container max_abs {g['bf16']['max_abs_across_containers']:.6g} "
                  f"bit_identical={g['bf16']['bit_identical']}")
            print(f"    fp32 cross-container max_abs {g['fp32']['max_abs_across_containers']:.6g} "
                  f"bit_identical={g['fp32']['bit_identical']}")
            print(f"    wav bf16 identical={g['wav_bf16_identical']} fp32 identical={g['wav_fp32_identical']}")
            print(f"    bf16 vs fp32 within-container {g['bf16_vs_fp32_within_container']['values']} "
                  f"spread {g['bf16_vs_fp32_within_container']['spread_db']} dB")
            print(f"    bf16 vs fp32 fixed-ref        {g['bf16_vs_fp32_fixed_ref']['values']} "
                  f"spread {g['bf16_vs_fp32_fixed_ref']['spread_db']} dB")
        print(f"  bench_false vs bench_true: bf16 max_abs {diff['bf16']['max_abs']:.6g} "
              f"({diff['bf16']['si_sdr']} dB), fp32 max_abs {diff['fp32']['max_abs']:.6g} "
              f"({diff['fp32']['si_sdr']} dB)")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
