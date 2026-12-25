#!/usr/bin/env python3
"""Build the listening-comparison folder for REUS-66.

Copies production vs candidate outputs (lossless FLAC) and cuts short WAV
excerpts around the candidate's first chunk seam so a listener can focus on
the boundary.  Writes a README with what to listen for and the objective
numbers for each clip/config.

    python experiments/overlap/make_listening.py \\
        --clips-dir ~/.capy/work/reus66/clips \\
        --outputs-dir ~/.capy/work/reus66/quality_out \\
        --quality ~/.capy/work/reus66/quality.json \\
        --out-dir ~/.capy/artifacts/captain-reusecap/handoffs/overlap/listening
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _cut(src: Path, dst: Path, start_s: float, dur_s: float) -> None:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
         "-i", str(src), "-c:a", "pcm_s16le", str(dst)], check=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--quality", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--configs", default="prod_bf16,ctx_c1,ctx_c2")
    ap.add_argument("--clips", default="clean,noisy,reverb,clipped,codec,wideband,quiet_intro")
    ap.add_argument("--seam-start", type=float, default=18.0)
    ap.add_argument("--seam-dur", type=float, default=16.0)
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "full").mkdir(exist_ok=True)
    (out / "seam").mkdir(exist_ok=True)
    quality = json.loads(Path(a.quality).read_text())
    configs = [c for c in a.configs.split(",") if c]
    clips = [c for c in a.clips.split(",") if c]
    notes = ["# Listening comparison: production vs overlap/OLA candidates (REUS-66)", "",
             "All files are 48 kHz (sr16k excluded), 24-bit lossless FLAC in `full/` and",
             "16-bit WAV in `seam/`.  `prod_bf16` is the current production output",
             "(50 % Hann overlap, bf16).  The candidates are context-padded chunks with",
             "full-length edge windows: `ctx_c1_full` = W30 C1 F2 (seams at 28 s, 56 s);",
             "`ctx_c2_full` = W30 C2 F4 (seams at 26 s, 52 s); `ctx_c5_full` = W30 C5 F10",
             "(seams at 20 s, 40 s).  Production's window crossovers are at 15, 30, 45 s.", "",
             "## What to listen for", "",
             "- **Seams / clicks**: `seam/` excerpts are 18-34 s, covering the first",
             "  candidate seams (20 s for ctx_c5, 26 s for ctx_c2, 28 s for ctx_c1) and",
             "  production's 30 s crossover.  Listen for clicks, ticks, abrupt timbre or",
             "  noise-floor changes at the seam.",
             "- **Overall quality**: `full/` clips - compare noise suppression, speech",
             "  naturalness, transient preservation and any tonal/robotic artifacts.",
             "- **Wideband**: high-frequency speech content (6-18 kHz) should be preserved",
             "  like production, not dulled.",
             "- **quiet_intro**: the first 1.5 s is room tone; listen for a start transient",
             "  or a sudden change when the speech starts.",
             "- **clipped / codec / reverb**: distortion and reverb tails should be handled",
             "  as well as production; listen for smeared consonants or pumping.", "",
             "## Objective numbers for these clips", "",
             "| clip | config | SI-SDR vs prod bf16 (dB) | SI-SDR vs prod fp32 (dB) | SI-SDR vs clean (dB) | PESQ-WB vs clean | STOI vs clean |",
             "|---|---|---|---|---|---|---|"]
    for clip in clips:
        cdata = quality["clips"].get(clip)
        if not cdata:
            continue
        for cfg in configs:
            src = Path(a.outputs_dir) / clip / f"{cfg}.flac"
            if not src.is_file():
                continue
            shutil.copy2(src, out / "full" / f"{clip}__{cfg}.flac")
            _cut(src, out / "seam" / f"{clip}__{cfg}__18-34s.wav", a.seam_start, a.seam_dur)
            entry = cdata["configs"].get(cfg, {})
            vp = entry.get("vs_prod_bf16", {})
            vf = entry.get("vs_prod_fp32", {})
            vc = entry.get("vs_clean", {})
            def f(v, nd=2):
                return "n/a" if v is None else f"{v:.{nd}f}"
            notes.append(
                f"| {clip} | {cfg} | {f(vp.get('si_sdr_db'))} | {f(vf.get('si_sdr_db'))} | "
                f"{f(vc.get('si_sdr_db'))} | {f(vc.get('pesq_wb'), 3)} | {f(vc.get('stoi'), 4)} |")
    notes += ["", "## Files", "",
              "- `full/<clip>__<config>.flac`: full 60 s outputs.",
              "- `seam/<clip>__<config>__18-34s.wav`: 16 s around the first candidate seams.",
              "", "Generated by `experiments/overlap/make_listening.py`."]
    (out / "README.md").write_text("\n".join(notes) + "\n")
    print(f"wrote {out} ({len(list((out / 'full').glob('*.flac')))} full, "
          f"{len(list((out / 'seam').glob('*.wav')))} seam excerpts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
