#!/usr/bin/env python3
"""Summarise the zero-shot sweep and distillation feasibility runs.

Reads the JSON files downloaded from the Modal volume (timing.json,
metrics.json, distill summary.json) and prints markdown tables for the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, dict):
        return f"{x['mean']:.{nd}f}/{x['worst']:.{nd}f}"
    return f"{x:.{nd}f}"


def load_metrics(paths):
    out = {}
    for p in paths:
        if not Path(p).is_file():
            continue
        d = json.loads(Path(p).read_text())
        for c, v in d["summary"].items():
            if c.startswith("_"):
                continue
            out.setdefault(c, v)
    return out


def load_timing(paths):
    out = {}
    for p in paths:
        if not Path(p).is_file():
            continue
        d = json.loads(Path(p).read_text())
        for c, v in d.items():
            if "error" not in v:
                out.setdefault(c, v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(Path.home() / ".capy/work/reus-72"))
    a = ap.parse_args()
    w = Path(a.work)
    timing = load_timing([w / "timing_sweep.json", w / "timing_sweep_w.json",
                          w / "timing_sweep_c.json", w / "timing_stock_prod.json",
                          w / "timing_stock_ref.json"])
    metrics = load_metrics([w / "metrics_sweep.json", w / "metrics_sweep_w.json",
                            w / "metrics_sweep_c.json"])
    prod_win = timing.get("prod", {}).get("window_s_median")
    stock_prod = json.loads((w / "timing_stock_prod.json").read_text())["prod"]["window_s_median"] if (w / "timing_stock_prod.json").is_file() else None
    print("## Zero-shot architecture sweep\n")
    print("| candidate | params | scan work | window s | path | speedup vs prod | "
          "SI-SDR vs clean mean/worst | LSD vs clean | PESQ vs clean | STOI vs clean | "
          "SI-SDR vs prod mean/worst | LSD vs prod |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in sorted(metrics, key=lambda k: -(metrics[k]["overall"]["vs_clean"]["si_sdr"]["mean"]
                                              if metrics[k]["overall"]["vs_clean"] else -999)):
        m = metrics[c]
        t = timing.get(c, {})
        vc = m["overall"]["vs_clean"]
        vp = m["overall"]["vs_prod"]
        win = t.get("window_s_median")
        is_stock = bool(t.get("stock"))
        base = stock_prod if is_stock else prod_win
        sp = f"{base / win:.2f}x" if (win and base and c != "prod") else ("1.00x" if c == "prod" else "-")
        path = "stock" if is_stock else "fused"
        print(f"| {c} | {t.get('params', '-')} | {t.get('scan_work', {}).get('scan_state_ratio', '-')} | "
              f"{win if win else '-'} | {path} | {sp} | {_f(vc['si_sdr'])} | {_f(vc['lsd'])} | "
              f"{_f(vc['pesq'])} | {_f(vc['stoi'], 3)} | {_f(vp['si_sdr']) if vp else '-'} | "
              f"{_f(vp['lsd']) if vp else '-'} |")
    print("\n## Per-condition worst case (top zero-shot candidates)\n")
    for c in ("prod", "blocks24_low", "blocks20_low", "dstate8", "blocks15"):
        if c not in metrics:
            continue
        print(f"### {c}\n")
        print("| condition | SI-SDR vs clean | PESQ vs clean | STOI vs clean | LSD vs clean | SI-SDR vs prod |")
        print("|---|---|---|---|---|---|")
        for cond, v in metrics[c]["conditions"].items():
            vc, vp = v["vs_clean"], v["vs_prod"]
            if not vc:
                continue
            print(f"| {cond} | {_f(vc['si_sdr'])} | {_f(vc['pesq'])} | {_f(vc['stoi'], 3)} | "
                  f"{_f(vc['lsd'])} | {_f(vp['si_sdr']) if vp else '-'} |")
    print("\n## Distillation feasibility\n")
    for p in sorted(w.glob("distill_*.json")):
        d = json.loads(p.read_text())
        if not d.get("history") or not d["history"][-1].get("eval"):
            continue
        print(f"### {d.get('run', p.stem)} (student {d.get('student')}, init {d.get('init')}, "
              f"train_sr {d.get('train_sr', 48000)}, steps {d.get('steps')}, "
              f"lr {d.get('lr', '-')}, amp {d.get('amp', '-')}, skipped {d.get('skipped', 0)})\n")
        tb = d.get("teacher_baseline", {})
        print(f"teacher baseline: SI-SDR vs clean {_f(tb.get('si_sdr_clean'))}, "
              f"LSD {_f(tb.get('lsd_clean'))}, PESQ {_f(tb.get('pesq_clean'))}, "
              f"STOI {_f(tb.get('stoi_clean'), 3)}\n")
        print("| step | loss | step s | SI-SDR vs clean | LSD vs clean | SI-SDR vs teacher | PESQ vs clean | STOI vs clean |")
        print("|---|---|---|---|---|---|---|---|")
        for h in d.get("history", []):
            ev = h.get("eval", {})
            print(f"| {h['step']} | {h['loss']} | {h['step_s']} | {_f(ev.get('si_sdr_clean'))} | "
                  f"{_f(ev.get('lsd_clean'))} | {_f(ev.get('si_sdr_teacher'))} | "
                  f"{_f(ev.get('pesq_clean'))} | {_f(ev.get('stoi_clean'), 3)} |")
        print(f"\nthroughput: {d.get('audio_s_per_s')} audio-s/s, "
              f"{d.get('gpu_hours_per_1000h_audio')} GPU-h per 1000h audio, "
              f"peak {d.get('peak_gb')} GB\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
