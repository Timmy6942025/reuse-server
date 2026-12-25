#!/usr/bin/env python3
"""Summarise the REUS-66 overlap/OLA experiment JSON into markdown tables.

    python experiments/overlap/analyze_results.py --quality quality.json \\
        --timing timing.json --out summary.json --markdown summary.md

Every metric is labelled with the reference it compares against:
  - vs prod bf16 : candidate output vs the current production bf16 output
                   (same clip, same settings)
  - vs prod fp32 : candidate output vs the production fp32 reference output
                   (the 40 dB SI-SDR guardrail reference)
  - vs clean     : candidate output vs the clean ground truth of the clip
  - vs noisy     : candidate output vs the noisy input (difference, not quality)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def _f(v, nd=2):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "n/a"
    return f"{v:.{nd}f}"


def _worst(rows, key, mode="min"):
    vals = [(r["clip"], r["value"]) for r in rows if r["value"] is not None
            and not (isinstance(r["value"], float) and math.isnan(r["value"]))]
    if not vals:
        return ("n/a", float("nan"))
    return min(vals, key=lambda t: t[1]) if mode == "min" else max(vals, key=lambda t: t[1])


def summarize(quality: dict) -> dict:
    clips = quality["clips"]
    cfg_names = []
    for c in clips.values():
        for name in c["configs"]:
            if name not in cfg_names:
                cfg_names.append(name)
    # keep the config order from the first clip
    first = next(iter(clips.values()))
    cfg_names = list(first["configs"].keys())
    out = {"gpu": quality.get("gpu"), "clips": list(clips), "configs": {}}
    prod_ratio = None
    if "prod_bf16" in cfg_names:
        ratios = []
        for clip, cdata in clips.items():
            cfg = cdata["configs"].get("prod_bf16")
            if cfg:
                ratios.append(cfg["timing"]["processed_s"] / max(cfg["timing"]["audio_s"], 1e-9))
        if ratios:
            prod_ratio = float(np.mean(ratios))
    for name in cfg_names:
        entries = []
        for clip, cdata in clips.items():
            cfg = cdata["configs"].get(name)
            if cfg is None:
                continue
            entries.append((clip, cdata, cfg))
        if not entries:
            continue
        t = entries[0][2]["timing"]
        ratios = [e[2]["timing"]["processed_s"] / max(e[2]["timing"]["audio_s"], 1e-9)
                  for e in entries]
        gpu_per_min = []
        for clip, cdata, cfg in entries:
            g = cfg["timing"].get("gpu_s")
            a = cfg["timing"]["audio_s"]
            if g is not None and a > 0:
                gpu_per_min.append(g / a * 60.0)
        def collect(section, key, mode="min"):
            rows = []
            for clip, cdata, cfg in entries:
                sec = cfg.get(section)
                if sec is None:
                    continue
                v = sec.get(key)
                if isinstance(v, dict):
                    v = v.get("min")
                rows.append({"clip": clip, "value": v})
            return rows
        def stats(section, key, mode="min"):
            rows = collect(section, key)
            vals = [r["value"] for r in rows if r["value"] is not None
                    and not (isinstance(r["value"], float) and math.isnan(r["value"]))]
            if not vals:
                return {"worst": None, "worst_clip": None, "mean": None}
            wc, wv = _worst(rows, key, mode)
            return {"worst": wv, "worst_clip": wc, "mean": float(np.mean(vals))}
        summary = {
            "note": t.get("strategy"),
            "window_s": t.get("window_s"),
            "context_s": t.get("context_s"),
            "crossfade_s": t.get("crossfade_s"),
            "hop_s": t.get("hop_s"),
            "processed_ratio_mean": float(np.mean(ratios)),
            "processed_ratio_max": float(np.max(ratios)),
            "speedup_vs_prod": (prod_ratio / float(np.mean(ratios))
                                if ratios and prod_ratio else None),
            "gpu_s_per_audio_min_mean": float(np.mean(gpu_per_min)) if gpu_per_min else None,
            "peak_mem_mb_max": max(e[2]["timing"].get("peak_mem_mb", 0) for e in entries),
            "windows_mean": float(np.mean([e[2]["timing"]["windows_total"] for e in entries])),
            "vs_prod_bf16": {
                "si_sdr_db": stats("vs_prod_bf16", "si_sdr_db", "min"),
                "lsd_db": stats("vs_prod_bf16", "lsd_db", "max"),
                "pesq_wb": stats("vs_prod_bf16", "pesq_wb", "min"),
                "stoi": stats("vs_prod_bf16", "stoi", "min"),
                "frame1s_min_db": stats("vs_prod_bf16", "frame1s_min_db", "min"),
                "frame025s_min_db": stats("vs_prod_bf16", "frame025s_min_db", "min"),
                "seam_min_db": stats("vs_prod_bf16", "seam", "min"),
                "boundary_ratio": stats("boundary", "ratio", "max"),
            },
            "vs_prod_fp32": {
                "si_sdr_db": stats("vs_prod_fp32", "si_sdr_db", "min"),
                "lsd_db": stats("vs_prod_fp32", "lsd_db", "max"),
                "pesq_wb": stats("vs_prod_fp32", "pesq_wb", "min"),
                "stoi": stats("vs_prod_fp32", "stoi", "min"),
            },
            "vs_clean": {
                "si_sdr_db": stats("vs_clean", "si_sdr_db", "min"),
                "lsd_db": stats("vs_clean", "lsd_db", "max"),
                "pesq_wb": stats("vs_clean", "pesq_wb", "min"),
                "stoi": stats("vs_clean", "stoi", "min"),
            },
            "vs_noisy": {
                "si_sdr_db": stats("vs_noisy", "si_sdr_db", "min"),
                "pesq_wb": stats("vs_noisy", "pesq_wb", "min"),
                "stoi": stats("vs_noisy", "stoi", "min"),
            },
        }
        out["configs"][name] = summary
    # noisy input baseline vs clean
    out["noisy_vs_clean"] = {}
    for clip, cdata in clips.items():
        nvc = cdata.get("noisy_vs_clean")
        if nvc:
            out["noisy_vs_clean"][clip] = nvc
    return out


def markdown(quality: dict, summary: dict, timing: dict | None = None) -> str:
    clips = quality["clips"]
    cfg_names = list(summary["configs"].keys())
    lines: list[str] = []
    lines.append(f"GPU: {summary.get('gpu')}")
    lines.append("")
    lines.append("## Compute and timing (in-container, quality run)")
    lines.append("")
    lines.append("| config | strategy | W / C / F (s) | processed/audio | speedup vs prod_bf16 | GPU s / audio-min | peak mem MB | windows |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name in cfg_names:
        s = summary["configs"][name]
        wcf = f"{s['window_s']:g} / {s['context_s'] if s['context_s'] is not None else '-'} / {s['crossfade_s'] if s['crossfade_s'] is not None else '-'}"
        lines.append(
            f"| {name} | {s['note']} | {wcf} | {s['processed_ratio_mean']:.3f}x | "
            f"{s['speedup_vs_prod']:.2f}x | {_f(s['gpu_s_per_audio_min_mean'])} | "
            f"{_f(s['peak_mem_mb_max'], 0)} | {_f(s['windows_mean'], 1)} |")
    lines.append("")
    lines.append("## Direct comparison vs current production bf16 output (same clip, same settings)")
    lines.append("")
    lines.append("| config | worst SI-SDR (dB) | mean SI-SDR | worst clip | worst LSD (dB) | worst PESQ-WB | worst STOI | worst 1 s frame SI-SDR | worst 0.25 s frame SI-SDR | worst seam SI-SDR | max boundary ratio |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in cfg_names:
        v = summary["configs"][name]["vs_prod_bf16"]
        lines.append(
            f"| {name} | {_f(v['si_sdr_db']['worst'])} | {_f(v['si_sdr_db']['mean'])} | "
            f"{v['si_sdr_db']['worst_clip'] or '-'} | {_f(v['lsd_db']['worst'])} | "
            f"{_f(v['pesq_wb']['worst'], 3)} | {_f(v['stoi']['worst'], 4)} | "
            f"{_f(v['frame1s_min_db']['worst'])} | {_f(v['frame025s_min_db']['worst'])} | "
            f"{_f(v['seam_min_db']['worst'])} | {_f(v['boundary_ratio']['worst'], 2)} |")
    lines.append("")
    lines.append("## vs production fp32 reference output (the 40 dB SI-SDR guardrail is a floor, not parity proof)")
    lines.append("")
    lines.append("| config | worst SI-SDR (dB) | mean SI-SDR | worst clip | worst LSD (dB) | worst PESQ-WB | worst STOI |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in cfg_names:
        v = summary["configs"][name]["vs_prod_fp32"]
        lines.append(
            f"| {name} | {_f(v['si_sdr_db']['worst'])} | {_f(v['si_sdr_db']['mean'])} | "
            f"{v['si_sdr_db']['worst_clip'] or '-'} | {_f(v['lsd_db']['worst'])} | "
            f"{_f(v['pesq_wb']['worst'], 3)} | {_f(v['stoi']['worst'], 4)} |")
    lines.append("")
    lines.append("## vs clean ground truth (enhancement quality)")
    lines.append("")
    lines.append("| config | worst SI-SDR (dB) | mean SI-SDR | worst clip | worst LSD (dB) | worst PESQ-WB | worst STOI |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in cfg_names:
        v = summary["configs"][name]["vs_clean"]
        lines.append(
            f"| {name} | {_f(v['si_sdr_db']['worst'])} | {_f(v['si_sdr_db']['mean'])} | "
            f"{v['si_sdr_db']['worst_clip'] or '-'} | {_f(v['lsd_db']['worst'])} | "
            f"{_f(v['pesq_wb']['worst'], 3)} | {_f(v['stoi']['worst'], 4)} |")
    lines.append("")
    lines.append("Noisy input vs clean ground truth (baseline):")
    lines.append("")
    lines.append("| clip | SI-SDR (dB) | LSD (dB) | PESQ-WB | STOI |")
    lines.append("|---|---|---|---|---|")
    for clip, v in summary.get("noisy_vs_clean", {}).items():
        lines.append(f"| {clip} | {_f(v.get('si_sdr_db'))} | {_f(v.get('lsd_db'))} | "
                     f"{_f(v.get('pesq_wb'), 3)} | {_f(v.get('stoi'), 4)} |")
    lines.append("")
    lines.append("## Per-clip SI-SDR (dB) vs production bf16 output")
    lines.append("")
    lines.append("| clip | " + " | ".join(cfg_names) + " |")
    lines.append("|---|" + "---|" * len(cfg_names))
    for clip in clips:
        row = [clip]
        for name in cfg_names:
            cfg = clips[clip]["configs"].get(name)
            v = cfg.get("vs_prod_bf16") if cfg else None
            row.append(_f(v["si_sdr_db"]) if v else "self")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Per-clip SI-SDR (dB) vs clean ground truth")
    lines.append("")
    lines.append("| clip | " + " | ".join(cfg_names) + " |")
    lines.append("|---|" + "---|" * len(cfg_names))
    for clip in clips:
        row = [clip]
        for name in cfg_names:
            cfg = clips[clip]["configs"].get(name)
            row.append(_f(cfg["vs_clean"]["si_sdr_db"]) if cfg else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Per-clip PESQ-WB vs clean ground truth")
    lines.append("")
    lines.append("| clip | " + " | ".join(cfg_names) + " |")
    lines.append("|---|" + "---|" * len(cfg_names))
    for clip in clips:
        row = [clip]
        for name in cfg_names:
            cfg = clips[clip]["configs"].get(name)
            row.append(_f(cfg["vs_clean"]["pesq_wb"], 3) if cfg else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Per-clip STOI vs clean ground truth")
    lines.append("")
    lines.append("| clip | " + " | ".join(cfg_names) + " |")
    lines.append("|---|" + "---|" * len(cfg_names))
    for clip in clips:
        row = [clip]
        for name in cfg_names:
            cfg = clips[clip]["configs"].get(name)
            row.append(_f(cfg["vs_clean"]["stoi"], 4) if cfg else "n/a")
        lines.append("| " + " | ".join(row) + " |")
    if timing:
        lines.append("")
        lines.append("## Per-window GPU time vs window length (L40S, bf16, pad_mode=3)")
        lines.append("")
        lines.append("| window s | median s | min s | max s | peak mem MB |")
        lines.append("|---|---|---|---|---|")
        for L, v in timing.get("bf16", {}).items():
            lines.append(f"| {L} | {v['median_s']:.4f} | {v['min_s']:.4f} | "
                         f"{v['max_s']:.4f} | {v['peak_mem_mb']:.0f} |")
        if timing.get("fp32"):
            lines.append("")
            lines.append("fp32 single-run: " + ", ".join(
                f"{k} s -> {v:.3f} s" for k, v in timing["fp32"].items()))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quality", required=True)
    ap.add_argument("--timing")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    a = ap.parse_args(argv)
    quality = json.loads(Path(a.quality).read_text())
    timing = json.loads(Path(a.timing).read_text()) if a.timing else None
    summary = summarize(quality)
    md = markdown(quality, summary, timing)
    print(md)
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=1))
    if a.markdown:
        Path(a.markdown).write_text(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
