#!/usr/bin/env python3
"""Compute quality metrics locally from the Modal experiment outputs.

The GPU container only runs the model and saves FLAC outputs (no scipy/PESQ in
the GPU image); this script decodes them and scores every config against:

  - production bf16 output   (same clip, same settings)
  - production fp32 output   (the 40 dB SI-SDR guardrail reference)
  - clean ground truth       (enhancement quality)
  - the noisy input          (difference from the input)

    python experiments/overlap/score_outputs.py \\
        --clips-dir ~/.capy/work/reus66/clips \\
        --outputs-dir ~/.capy/work/reus66/quality_out \\
        --timing ~/.capy/work/reus66/quality_timing.json \\
        --out ~/.capy/work/reus66/quality.json \\
        --markdown ~/.capy/work/reus66/quality.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parents[1] if len(_HERE.parents) >= 2 else _HERE
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.overlap.analyze_results import markdown, summarize  # noqa: E402
from experiments.overlap.make_clips import read_wav  # noqa: E402
from experiments.overlap.metrics_exp import (  # noqa: E402
    boundary_discontinuity,
    score_pair,
)


def _decode(path: str | Path, sr: int, channels: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
         "-ac", str(channels), "-ar", str(sr), "-"],
        capture_output=True, check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    if channels > 1:
        x = x.reshape(-1, channels)
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--timing", required=True)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    a = ap.parse_args(argv)
    clips_dir = Path(a.clips_dir)
    out_dir = Path(a.outputs_dir)
    timing = json.loads(Path(a.timing).read_text())
    quality: dict = {"gpu": timing.get("gpu"), "clips": {}}
    for name, cdata in timing["clips"].items():
        noisy, sr = read_wav(clips_dir / f"{name}.wav")
        clean, sr2 = read_wav(clips_dir / "clean" / f"{name}.wav")
        assert sr == sr2, (name, sr, sr2)
        nch = 1 if noisy.ndim == 1 else noisy.shape[1]
        clip_res: dict = {"sr": sr, "channels": nch,
                          "noisy_vs_clean": score_pair(noisy, clean, sr),
                          "configs": {}}
        prod_bf16 = None
        prod_fp32 = None
        prod_bounds: list[int] = []
        for cname, stats in cdata["configs"].items():
            out_path = out_dir / name / f"{cname}.flac"
            if not out_path.is_file():
                print(f"missing output {out_path}", file=sys.stderr)
                continue
            out = _decode(out_path, sr, nch)
            bounds = stats.get("boundaries") or []
            entry = {
                "timing": stats,
                "boundary": boundary_discontinuity(out, sr, bounds),
                "vs_clean": score_pair(out, clean, sr),
                "vs_noisy": score_pair(out, noisy, sr),
            }
            if prod_bf16 is not None:
                entry["vs_prod_bf16"] = score_pair(out, prod_bf16, sr, boundaries=bounds)
            if prod_fp32 is not None:
                entry["vs_prod_fp32"] = score_pair(out, prod_fp32, sr, boundaries=bounds)
            clip_res["configs"][cname] = entry
            if cname == "prod_bf16":
                prod_bf16 = out
                prod_bounds = bounds
            elif cname == "prod_fp32":
                prod_fp32 = out
        if prod_bf16 is not None:
            clip_res["prod_boundary"] = boundary_discontinuity(prod_bf16, sr, prod_bounds)
        quality["clips"][name] = clip_res
        print(f"[score] {name} done", flush=True)
    summary = summarize(quality)
    md = markdown(quality, summary)
    print(md)
    if a.out:
        Path(a.out).write_text(json.dumps(quality, indent=1))
    if a.markdown:
        Path(a.markdown).write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
