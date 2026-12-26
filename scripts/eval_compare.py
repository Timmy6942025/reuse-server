#!/usr/bin/env python3
"""Candidate-vs-production quality and performance comparison harness.

Compares a candidate speech-enhancement implementation directly against the
current production implementation on the same held-out recordings, evaluation
conditions and settings. Every quality number names what it compares against:

  clean       clean ground-truth speech (noise/reverb/clipping removed)
  fp32        output of the fp32 reference configuration
              (--amp none --sr 48000, 30 s windows, 50 % overlap)
  production  output of the current production configuration
              (48 kHz bf16, default window/hop)

The 40 dB SI-SDR guardrail against the fp32 output is a floor, not proof of
quality parity. The harness therefore also reports:

  * objective metrics (SI-SDR, LSD, STOI, PESQ, high-band delta, max abs diff,
    SNR) for production and candidate against clean, fp32 and production;
  * worst-case results (worst clip and worst condition, not just means) and
    per-condition breakdowns;
  * a listening comparison export (production vs candidate WAVs, a notes
    template and a self-contained A/B player page) whose sign-off is required
    before the overall verdict can be "pass";
  * isolated GPU/window performance (gpu_only_seconds, GPU-only RTF, s per
    30 s window) separately from real end-to-end CLI wall time and cost
    (startup, upload, decode, encode, transfer; $ per audio-minute/hour);
  * the container-level noise floor: production is deterministic across
    containers since cudnn.benchmark=False (measured 0.00 dB SI-SDR spread
    across fresh containers, REUS-75). `--control` runs production twice in
    separate containers, reports the measured per-metric floor and requires
    candidate-vs-production deltas beyond max(tolerance, floor).

Modes
-----
Run mode (spends Modal GPU time; one CLI batch per config):

    python scripts/eval_compare.py --run --manifest scripts/eval_suite.json \\
        --prod-flags "--sr 48000" --cand-flags "--sr 48000 --window 30 --hop 30" \\
        --workdir eval-run --report report.md --json

    # candidate code in another worktree, same settings:
    python scripts/eval_compare.py --run --manifest ... --cand-repo /path/to/worktree

    # measure the container-level noise floor (runs production twice in
    # separate containers) and widen tolerances by it:
    python scripts/eval_compare.py --run --manifest ... --control

Offline mode (free; scores outputs you already produced):

    python scripts/eval_compare.py --prod-dir prod_out/ --cand-dir cand_out/ \\
        --fp32-dir fp32_out/ --manifest scripts/eval_suite.json \\
        --prod-summary prod.json --cand-summary cand.json \\
        --listening-dir listening/ --report report.md --json

Suite sources: --manifest FILE (JSON list or object with clips/items/entries;
each entry has path plus optional clean, condition, language, device, notes),
--clips-dir DIR [--clean-dir DIR] [--condition NAME], or --builtin (the
deterministic synthetic set from scripts/eval_quality.py). When no suite is
given, a real-suite manifest is auto-discovered if present (the candidates in
MANIFEST_CANDIDATES), else --builtin; the repo's scripts/eval_suite.json is
not in that list, so pass --manifest scripts/eval_suite.json explicitly.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import html
import importlib.util
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

PRODUCTION_FLAGS = ["--sr", "48000"]
FP32_FLAGS = ["--sr", "48000", "--amp", "none", "--window", "30", "--hop", "15"]
SI_SDR_FLOOR_DB = 40.0
TOLERANCES = {
    "si_sdr": 0.5, "lsd": 0.1, "stoi": 0.005, "pesq": 0.05,
    "hf_db": 0.5, "snr_db": 0.5, "max_abs": 0.01,
}
# Container-level noise floor: production is deterministic across containers
# since cudnn.benchmark=False (REUS-75: 0.00 dB SI-SDR spread across 3 fresh
# containers on clipped30 and reverb30; before the fix cuDNN autotuning gave
# up to 1.86 dB SI-SDR spread on clipped30). `--control` runs production twice
# in separate containers and measures the floor for the current suite.
DOCUMENTED_NOISE_FLOOR = {
    "si_sdr_db": 0.0,
    "note": "production is deterministic across containers (cudnn.benchmark=False; "
            "measured 0.00 dB SI-SDR spread across 3 fresh containers on clipped30 "
            "and reverb30, REUS-75; 1.86 dB before the fix)",
}
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".mp4", ".aiff", ".aif")
REF_KIND = {"vs_clean": "clean", "vs_fp32": "fp32", "vs_production": "production"}
MANIFEST_CANDIDATES = (
    "scripts/eval_real_manifest.json",
    "scripts/eval_real/manifest.json",
    "scripts/eval_suite_manifest.json",
    "scripts/real_suite_manifest.json",
    "eval_real/manifest.json",
    "eval_real_manifest.json",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


METRICS = _load_module("reuse_eval_metrics", SCRIPTS / "eval_metrics.py")
EVAL_QUALITY = _load_module("reuse_eval_quality", SCRIPTS / "eval_quality.py")
try:
    REX = _load_module("reuse_rex", ROOT / "experiments" / "hillclimb" / "rex.py")
    PRICE = dict(REX.PRICE)
except Exception:  # pragma: no cover - defensive
    PRICE = {"L40S": 1.99, "H100": 4.29, "L4": 0.74, "A100-40GB": 2.19}


# ---------------------------------------------------------------------------
# Suite loading


def _resolve_path(value, base: Path) -> Path:
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    for root in (base, ROOT, Path.cwd()):
        cand = (root / p)
        if cand.exists():
            return cand.resolve()
    return (base / p).resolve()


def _first(d: dict, *keys):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _normalize_entry(d: dict, base: Path, idx: int) -> dict:
    raw_path = _first(d, "path", "file", "filename", "audio", "input", "noisy", "noisy_path")
    if not raw_path:
        raise ValueError(f"manifest entry {idx} has no path/file/audio field: {d}")
    path = _resolve_path(raw_path, base)
    clean_raw = _first(d, "clean", "clean_path", "reference", "reference_path", "ground_truth")
    clean = _resolve_path(clean_raw, base) if clean_raw else None
    condition = _first(d, "condition", "category", "kind", "tags", "degradation") or "unspecified"
    if isinstance(condition, (list, tuple)):
        condition = "+".join(str(c) for c in condition)
    clip_id = _first(d, "id", "name", "clip_id", "stem") or path.stem
    return {
        "id": str(clip_id),
        "path": path,
        "clean": clean,
        "condition": str(condition),
        "language": _first(d, "language", "lang"),
        "device": _first(d, "device", "microphone", "mic"),
        "notes": _first(d, "notes", "description"),
    }


def _entries_from_manifest(data, base: Path) -> list[dict]:
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        items = None
        for key in ("clips", "items", "recordings", "entries", "files", "suite", "data"):
            if isinstance(data.get(key), list):
                items = data[key]
                break
        if items is None:
            raise ValueError("manifest object has no clips/items/recordings/entries list")
    else:
        raise ValueError("manifest must be a JSON list or object")
    return [_normalize_entry(d, base, i) for i, d in enumerate(items)]


def _find_clean(clean_dir: Path | None, stem: str) -> Path | None:
    if clean_dir is None:
        return None
    for ext in AUDIO_EXTS:
        p = clean_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def load_suite(manifest: str | None = None, clips_dir: str | None = None,
               condition: str | None = None, clean_dir: str | None = None,
               builtin: bool = False) -> dict:
    """Load the evaluation suite: clips, conditions and optional clean references."""
    clean_root = Path(clean_dir).expanduser().resolve() if clean_dir else None
    if manifest:
        mpath = Path(manifest).expanduser().resolve()
        if mpath.is_dir():
            clips_dir = str(mpath)
        else:
            data = json.loads(mpath.read_text(encoding="utf-8"))
            clips = _entries_from_manifest(data, mpath.parent)
            if clean_root:
                for c in clips:
                    if c["clean"] is None:
                        c["clean"] = _find_clean(clean_root, c["path"].stem)
            return _finish_suite(clips, source=str(mpath))
    if clips_dir:
        root = Path(clips_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"clips directory not found: {root}")
        clips = []
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
                continue
            rel = p.relative_to(root)
            cond = condition or (rel.parts[0] if len(rel.parts) > 1 else "unspecified")
            clips.append({
                "id": p.stem, "path": p,
                "clean": _find_clean(clean_root, p.stem),
                "condition": cond, "language": None, "device": None, "notes": None,
            })
        return _finish_suite(clips, source=str(root))
    if not builtin:
        for rel in MANIFEST_CANDIDATES:
            cand = ROOT / rel
            if cand.is_file():
                return load_suite(manifest=str(cand), clean_dir=clean_dir)
    # built-in synthetic set from eval_quality.py (never edited here)
    tmp = Path(tempfile.mkdtemp(prefix="reuse_eval_suite_"))
    paths = EVAL_QUALITY.write_reference_set(tmp)
    clips = [{
        "id": p.stem, "path": p, "clean": None, "condition": "synthetic",
        "language": None, "device": None, "notes": "built-in synthetic clip",
    } for p in paths]
    return _finish_suite(clips, source="builtin synthetic set (scripts/eval_quality.py)")


def _finish_suite(clips: list[dict], source: str) -> dict:
    missing = [str(c["path"]) for c in clips if not Path(c["path"]).is_file()]
    if missing:
        raise FileNotFoundError("missing clip(s): " + ", ".join(missing))
    missing_clean = [str(c["clean"]) for c in clips if c["clean"] and not Path(c["clean"]).is_file()]
    if missing_clean:
        raise FileNotFoundError("missing clean reference(s): " + ", ".join(missing_clean))
    ids = [c["id"] for c in clips]
    if len(set(ids)) != len(ids):
        seen = set()
        for c in clips:
            base = c["id"]
            n = 2
            while c["id"] in seen:
                c["id"] = f"{base}-{n}"
                n += 1
            seen.add(c["id"])
    stems = [Path(c["path"]).stem for c in clips]
    dupes = sorted({s for s in stems if stems.count(s) > 1})
    if dupes:
        raise ValueError("duplicate clip filename stems (outputs would collide): "
                         + ", ".join(dupes) + " — rename clips so each stem is unique")
    conditions = sorted({c["condition"] for c in clips})
    return {"source": source, "clips": clips, "conditions": conditions}


# ---------------------------------------------------------------------------
# Enhancement runs


def _enhance(repo: Path, flags: list[str], out_dir: Path, clips: list[Path],
             timeout: int = 3600) -> dict:
    """Run one CLI batch from ``repo``; return the CLI JSON summary plus the
    measured subprocess wall time."""
    repo = Path(repo).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "cli", "enhance", *map(str, clips),
           "--out-dir", str(out_dir), "--out-ext", "wav", "--json", *flags]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True,
                       timeout=timeout, env=env)
    measured = time.monotonic() - t0
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        tail = (r.stderr.strip()[-800:] or r.stdout[-800:])
        raise RuntimeError(f"enhance failed ({' '.join(flags) or 'defaults'}):\n{tail}")
    summary = json.loads(lines[-1])
    summary["_measured_wall_seconds"] = round(measured, 2)
    return summary


def _git_head(repo: Path) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def _find_output(out_dir: Path, clip: dict) -> Path | None:
    stems = [Path(clip["path"]).stem, clip["id"]]
    for stem in stems:
        for name in (f"{stem}.enhanced.wav", f"{stem}.wav",
                     f"{stem}.enhanced.flac", f"{stem}.flac"):
            p = out_dir / name
            if p.is_file():
                return p
        for p in sorted(out_dir.glob(f"{stem}.enhanced.*")):
            if p.is_file():
                return p
        for p in sorted(out_dir.glob(f"{stem}.*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                return p
    return None


def _collect_outputs(out_dir: Path, clips: list[dict], label: str) -> dict[str, Path]:
    out_dir = Path(out_dir).expanduser().resolve()
    if not out_dir.is_dir():
        raise FileNotFoundError(f"{label} output directory not found: {out_dir}")
    found = {}
    missing = []
    for c in clips:
        p = _find_output(out_dir, c)
        if p is None:
            missing.append(c["id"])
        else:
            found[c["id"]] = p
    if missing:
        raise FileNotFoundError(f"{label} output missing for: {', '.join(missing)} (in {out_dir})")
    return found


# ---------------------------------------------------------------------------
# Scoring and aggregation


def _score_clip(clip: dict, prod_path: Path, cand_path: Path,
                fp32_path: Path | None, metrics: list[str],
                pesq_mode: str) -> dict:
    noisy, sr = METRICS.decode(clip["path"])
    prod, sr_p = METRICS.decode(prod_path)
    cand, sr_c = METRICS.decode(cand_path)
    if sr_p != sr or sr_c != sr:
        raise ValueError(f"sample rate mismatch for {clip['id']}: input {sr}, "
                         f"production {sr_p}, candidate {sr_c}")
    out = {
        "id": clip["id"], "condition": clip["condition"],
        "language": clip.get("language"), "device": clip.get("device"),
        "duration_s": round(len(noisy) / sr, 3), "sample_rate": sr,
        "vs_clean": None, "vs_fp32": None, "vs_production": None,
    }
    if clip.get("clean"):
        clean, sr_cl = METRICS.decode(clip["clean"])
        if sr_cl != sr:
            raise ValueError(f"clean reference sample rate mismatch for {clip['id']}")
        out["vs_clean"] = {
            "noisy": METRICS.score_pair(noisy, clean, sr, "clean", metrics, pesq_mode),
            "production": METRICS.score_pair(prod, clean, sr, "clean", metrics, pesq_mode),
            "candidate": METRICS.score_pair(cand, clean, sr, "clean", metrics, pesq_mode),
        }
    if fp32_path is not None:
        fp32, sr_f = METRICS.decode(fp32_path)
        if sr_f != sr:
            raise ValueError(f"fp32 reference sample rate mismatch for {clip['id']}")
        out["vs_fp32"] = {
            "production": METRICS.score_pair(prod, fp32, sr, "fp32", metrics, pesq_mode),
            "candidate": METRICS.score_pair(cand, fp32, sr, "fp32", metrics, pesq_mode),
        }
    out["vs_production"] = {
        "candidate": METRICS.score_pair(cand, prod, sr, "production", metrics, pesq_mode),
    }
    return out


def _values(rows: list[dict], ref_key: str, cand_key: str, metric: str) -> list[tuple[str, float]]:
    vals = []
    for r in rows:
        block = r.get(ref_key)
        if not block:
            continue
        entry = block.get(cand_key, {}).get(metric)
        if entry and entry.get("value") is not None:
            vals.append((r["id"], float(entry["value"])))
    return vals


def _agg(vals: list[tuple[str, float]], higher_is_better: bool) -> dict | None:
    if not vals:
        return None
    numbers = [v for _, v in vals]
    worst_val = min(numbers) if higher_is_better else max(numbers)
    worst_clip = next(cid for cid, v in vals if v == worst_val)
    return {
        "n": len(numbers),
        "mean": float(np.mean(numbers)),
        "median": float(np.median(numbers)),
        "min": float(np.min(numbers)),
        "max": float(np.max(numbers)),
        "worst": float(worst_val),
        "worst_clip": worst_clip,
    }


def _delta_agg(rows: list[dict], ref_key: str, metric: str,
               higher_is_better: bool) -> dict | None:
    deltas = []
    for r in rows:
        block = r.get(ref_key)
        if not block:
            continue
        p = block.get("production", {}).get(metric)
        c = block.get("candidate", {}).get(metric)
        if p and c and p.get("value") is not None and c.get("value") is not None:
            deltas.append((r["id"], float(c["value"]) - float(p["value"])))
    if not deltas:
        return None
    numbers = [v for _, v in deltas]
    worst_val = min(numbers) if higher_is_better else max(numbers)
    worst_clip = next(cid for cid, v in deltas if v == worst_val)
    return {
        "n": len(numbers),
        "mean": float(np.mean(numbers)),
        "median": float(np.median(numbers)),
        "min": float(np.min(numbers)),
        "max": float(np.max(numbers)),
        "worst": float(worst_val),
        "worst_clip": worst_clip,
    }


def _aggregate(rows: list[dict], metrics: list[str], conditions: list[str]) -> dict:
    aggs = {}
    for ref_key in ("vs_clean", "vs_fp32", "vs_production"):
        if not any(r.get(ref_key) for r in rows):
            continue
        block = {}
        cand_keys = ["candidate"]
        if ref_key == "vs_clean":
            cand_keys = ["noisy", "production", "candidate"]
        elif ref_key == "vs_fp32":
            cand_keys = ["production", "candidate"]
        for ck in cand_keys:
            block[ck] = {}
            for m in metrics:
                spec = METRICS.METRIC_SPECS[m]
                if REF_KIND[ref_key] not in spec["references"]:
                    continue
                vals = _values(rows, ref_key, ck, m)
                agg = _agg(vals, spec["higher_is_better"])
                if agg is not None:
                    block[ck][m] = agg
        if ref_key in ("vs_clean", "vs_fp32"):
            block["delta_candidate_minus_production"] = {}
            for m in metrics:
                spec = METRICS.METRIC_SPECS[m]
                if REF_KIND[ref_key] not in spec["references"]:
                    continue
                d = _delta_agg(rows, ref_key, m, spec["higher_is_better"])
                if d is not None:
                    block["delta_candidate_minus_production"][m] = d
        block["by_condition"] = {}
        for cond in conditions:
            sub = [r for r in rows if r["condition"] == cond]
            if not sub:
                continue
            cblock = {}
            for ck in cand_keys:
                cblock[ck] = {}
                for m in metrics:
                    spec = METRICS.METRIC_SPECS[m]
                    if REF_KIND[ref_key] not in spec["references"]:
                        continue
                    agg = _agg(_values(sub, ref_key, ck, m), spec["higher_is_better"])
                    if agg is not None:
                        cblock[ck][m] = agg
            if ref_key in ("vs_clean", "vs_fp32"):
                cblock["delta_candidate_minus_production"] = {}
                for m in metrics:
                    spec = METRICS.METRIC_SPECS[m]
                    if REF_KIND[ref_key] not in spec["references"]:
                        continue
                    d = _delta_agg(sub, ref_key, m, spec["higher_is_better"])
                    if d is not None:
                        cblock["delta_candidate_minus_production"][m] = d
            block["by_condition"][cond] = cblock
        aggs[ref_key] = block
    return aggs


# ---------------------------------------------------------------------------
# Parity checks


def _is_regression(metric: str, cand: float, prod: float, tol: float) -> bool:
    """Whether ``cand`` regressed against ``prod`` beyond ``tol`` for ``metric``.

    Higher-is-better metrics regress when the candidate drops; lower-is-better
    metrics regress when it rises. ``hf_db`` is a signed high-band energy delta
    vs the reference: only a drop in high-band energy (lost top end) is a
    regression, and only when the candidate is also below the reference.
    """
    delta = cand - prod
    if metric == "hf_db":
        return cand < -tol and delta < -tol
    if METRICS.METRIC_SPECS[metric]["higher_is_better"]:
        return delta < -tol
    return delta > tol


def _noise_floor_from_control(control_rows: list[dict], metrics: list[str],
                              tolerances: dict) -> dict:
    """Per-metric container noise floor from a second production run.

    ``control_rows`` are scored with the control output as the candidate and
    the normal production output as production, so each row's clean/fp32
    blocks give the score shift between two production runs in separate
    containers. The floor for a metric is the largest absolute shift across
    clips and references; effective tolerances are max(configured, floor).
    """
    floors = {}
    for m in metrics:
        worst = None
        for ref_key, ref_label in (("vs_clean", "clean"), ("vs_fp32", "fp32")):
            for r in control_rows:
                block = r.get(ref_key) or {}
                p = block.get("production", {}).get(m)
                c = block.get("candidate", {}).get(m)
                if not p or not c or p.get("value") is None or c.get("value") is None:
                    continue
                delta = float(c["value"]) - float(p["value"])
                cand = {"delta": delta, "abs_delta": abs(delta),
                        "clip": r["id"], "reference": ref_label}
                if worst is None or cand["abs_delta"] > worst["abs_delta"]:
                    worst = cand
        if worst is not None:
            floors[m] = worst
    direct = {}
    for m in metrics:
        spec = METRICS.METRIC_SPECS[m]
        if "production" not in spec["references"]:
            continue
        vals = []
        for r in control_rows:
            block = (r.get("vs_production") or {}).get("candidate", {}).get(m)
            if block and block.get("value") is not None:
                vals.append((r["id"], float(block["value"])))
        if vals:
            higher = spec["higher_is_better"]
            worst_val = min(v for _, v in vals) if higher else max(v for _, v in vals)
            worst_clip = next(cid for cid, v in vals if v == worst_val)
            direct[m] = {"worst": worst_val, "worst_clip": worst_clip}
    effective = {}
    for m in METRICS.METRIC_SPECS:
        base = float(tolerances.get(m, 0.0))
        floor = float(floors.get(m, {}).get("abs_delta", 0.0))
        effective[m] = max(base, floor)
    return {
        "measured": True,
        "source": "production run twice in separate containers (--control)",
        "metrics": floors,
        "production_vs_control": direct,
        "configured_tolerances": {m: float(tolerances.get(m, 0.0)) for m in METRICS.METRIC_SPECS},
        "effective_tolerances": effective,
    }


def _parity(rows: list[dict], aggs: dict, tolerances: dict,
            si_sdr_floor: float, listening: dict,
            noise_floor: dict | None = None) -> dict:
    checks = []
    floor_metrics = (noise_floor or {}).get("metrics", {}) if isinstance(noise_floor, dict) else {}
    for ref_key, label in (("vs_clean", "clean"), ("vs_fp32", "fp32")):
        if not any(r.get(ref_key) for r in rows):
            continue
        for m in METRICS.METRIC_SPECS:
            spec = METRICS.METRIC_SPECS[m]
            if REF_KIND[ref_key] not in spec["references"]:
                continue
            base_tol = float(tolerances.get(m, 0.0))
            floor_tol = float((floor_metrics.get(m) or {}).get("abs_delta", 0.0))
            tol = max(base_tol, floor_tol)
            deltas = []
            regressed = []
            prod_vals = []
            cand_vals = []
            for r in rows:
                block = r.get(ref_key) or {}
                p = block.get("production", {}).get(m)
                c = block.get("candidate", {}).get(m)
                if not p or not c or p.get("value") is None or c.get("value") is None:
                    continue
                pv, cv = float(p["value"]), float(c["value"])
                prod_vals.append(pv)
                cand_vals.append(cv)
                deltas.append((r["id"], cv - pv))
                if _is_regression(m, cv, pv, tol):
                    regressed.append((r["id"], cv - pv))
            if not deltas:
                continue
            higher = spec["higher_is_better"]
            numbers = [v for _, v in deltas]
            worst_delta = min(numbers) if higher else max(numbers)
            worst_clip = next(cid for cid, v in deltas if v == worst_delta)
            mean_delta = float(np.mean(numbers))
            mean_regression = _is_regression(m, float(np.mean(cand_vals)),
                                             float(np.mean(prod_vals)), tol)
            checks.append({
                "reference": label, "metric": m, "tolerance": tol,
                "configured_tolerance": base_tol, "noise_floor": floor_tol,
                "mean_delta": mean_delta, "worst_delta": worst_delta,
                "worst_clip": worst_clip,
                "regressed_clips": [cid for cid, _ in regressed],
                "mean_regressed": bool(mean_regression),
                "worst_regressed": bool(regressed),
                "passed": bool(not regressed and not mean_regression),
            })
    floor = None
    fp32_block = aggs.get("vs_fp32", {}).get("candidate", {}).get("si_sdr")
    if fp32_block is not None:
        floor = {
            "threshold_db": si_sdr_floor,
            "worst_si_sdr_vs_fp32": fp32_block["worst"],
            "worst_clip": fp32_block["worst_clip"],
            "passed": bool(fp32_block["worst"] >= si_sdr_floor),
            "note": "floor only: 40 dB SI-SDR vs fp32 is necessary, not proof of quality parity",
        }
    if checks:
        objective = "pass" if all(c["passed"] for c in checks) and (floor is None or floor["passed"]) else "fail"
    else:
        objective = "insufficient"
    if floor is not None and not floor["passed"]:
        objective = "fail"
    listening_status = listening.get("status", "pending")
    if objective == "fail" or listening_status == "fail":
        overall = "fail"
    elif objective == "insufficient":
        overall = "insufficient"
    elif listening_status == "pass":
        overall = "pass"
    else:
        overall = "pending_listening"
    return {
        "si_sdr_floor": floor,
        "regressions": checks,
        "objective_parity": objective,
        "listening": listening,
        "overall": overall,
    }


# ---------------------------------------------------------------------------
# Performance and cost


def _perf(summary: dict | None, audio_seconds: float, default_gpu: str = "L40S") -> dict | None:
    if not summary:
        return None
    gpu = str(summary.get("gpu") or default_gpu)
    price = float(PRICE.get(gpu, PRICE.get("L40S", 1.99)))
    audio = float(summary.get("audio_seconds") or audio_seconds or 0.0)
    wall = float(summary.get("seconds") or 0.0)
    gpu_s = float(summary.get("gpu_seconds") or 0.0)
    gpu_only = float(summary.get("gpu_only_seconds") or 0.0)
    container = float(summary.get("container_seconds") or 0.0)
    cpu = float(summary.get("cpu_seconds") or 0.0)
    cost = float(summary.get("cost_usd") or 0.0)
    measured = summary.get("_measured_wall_seconds")
    isolated = {
        "gpu_seconds": gpu_s if gpu_s > 0 else None,
        "gpu_rtf": (gpu_s / audio) if audio > 0 and gpu_s > 0 else None,
        "seconds_per_30s_window": (gpu_s / audio * 30.0) if audio > 0 and gpu_s > 0 else None,
        "cost_per_audio_hour_usd": (gpu_s / audio * price) if audio > 0 and gpu_s > 0 else None,
        "gpu_only_seconds": gpu_only if gpu_only > 0 else None,
        "gpu_only_rtf": (gpu_only / audio) if audio > 0 and gpu_only > 0 else None,
    }
    billed = {
        "container_seconds": container if container > 0 else None,
        "cpu_seconds": cpu if cpu > 0 else None,
    }
    e2e = {
        "wall_seconds": wall,
        "measured_wall_seconds": measured,
        "e2e_rtf": (wall / audio) if audio > 0 else None,
        "throughput_audio_s_per_wall_s": (audio / wall) if wall > 0 else None,
        "cost_usd": cost,
        "cost_per_audio_minute_usd": (cost / (audio / 60.0)) if audio > 0 else None,
        "cost_per_audio_hour_usd": (cost / (audio / 3600.0)) if audio > 0 else None,
        "overhead_seconds": max(0.0, wall - gpu_s) if wall > 0 and gpu_s > 0 else None,
        "overhead_share": (max(0.0, wall - gpu_s) / wall) if wall > 0 and gpu_s > 0 else None,
    }
    return {
        "gpu": gpu, "price_per_gpu_hour_usd": price, "audio_seconds": audio,
        "isolated_gpu": isolated, "billed_gpu": billed, "end_to_end": e2e,
        "raw_summary": summary,
    }


def _perf_compare(prod: dict | None, cand: dict | None) -> dict | None:
    if not prod or not cand:
        return None
    out = {}
    p_iso, c_iso = prod["isolated_gpu"], cand["isolated_gpu"]
    p_e2e, c_e2e = prod["end_to_end"], cand["end_to_end"]
    if p_iso["gpu_seconds"] and c_iso["gpu_seconds"]:
        out["isolated_gpu_speedup"] = p_iso["gpu_seconds"] / c_iso["gpu_seconds"]
        out["isolated_gpu_time_reduction_pct"] = (
            1.0 - c_iso["gpu_seconds"] / p_iso["gpu_seconds"]) * 100.0
    if p_e2e["wall_seconds"] > 0 and c_e2e["wall_seconds"] > 0:
        out["e2e_wall_speedup"] = p_e2e["wall_seconds"] / c_e2e["wall_seconds"]
        out["e2e_wall_reduction_pct"] = (
            1.0 - c_e2e["wall_seconds"] / p_e2e["wall_seconds"]) * 100.0
    if p_e2e["cost_usd"] > 0 and c_e2e["cost_usd"] > 0:
        out["e2e_cost_reduction_pct"] = (1.0 - c_e2e["cost_usd"] / p_e2e["cost_usd"]) * 100.0
    if p_e2e["cost_per_audio_hour_usd"] and c_e2e["cost_per_audio_hour_usd"]:
        out["e2e_cost_per_audio_hour_reduction_pct"] = (
            1.0 - c_e2e["cost_per_audio_hour_usd"] / p_e2e["cost_per_audio_hour_usd"]) * 100.0
    return out


# ---------------------------------------------------------------------------
# Listening export


def _safe_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-")
    return s or "clip"


def _to_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src),
                        "-c:a", "pcm_s16le", str(dst)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg failed converting {src}: {r.stderr.strip()[:300]}")


def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    if x.ndim == 1:
        x = x[:, None]
    pcm = np.clip(x * 32767.0, -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _fmt(v, digits=2, unit=""):
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}{unit}"


def export_listening(listening_dir: Path, suite: dict, rows: list[dict],
                     prod_paths: dict, cand_paths: dict, fp32_paths: dict | None,
                     configs: dict, aggs: dict) -> dict:
    """Write production/candidate listening samples, notes and an A/B page."""
    listening_dir = Path(listening_dir).resolve()
    listening_dir.mkdir(parents=True, exist_ok=True)
    fp32_paths = fp32_paths or {}
    clips_meta = []
    for clip in suite["clips"]:
        cid = clip["id"]
        cdir = listening_dir / _safe_name(clip["condition"]) / _safe_name(cid)
        files = {}
        _to_wav(clip["path"], cdir / "noisy.wav")
        files["noisy"] = f"{_safe_name(clip['condition'])}/{_safe_name(cid)}/noisy.wav"
        if clip.get("clean"):
            _to_wav(clip["clean"], cdir / "clean.wav")
            files["clean"] = f"{_safe_name(clip['condition'])}/{_safe_name(cid)}/clean.wav"
        if cid in fp32_paths:
            _to_wav(fp32_paths[cid], cdir / "fp32.wav")
            files["fp32"] = f"{_safe_name(clip['condition'])}/{_safe_name(cid)}/fp32.wav"
        _to_wav(prod_paths[cid], cdir / "production.wav")
        files["production"] = f"{_safe_name(clip['condition'])}/{_safe_name(cid)}/production.wav"
        _to_wav(cand_paths[cid], cdir / "candidate.wav")
        files["candidate"] = f"{_safe_name(clip['condition'])}/{_safe_name(cid)}/candidate.wav"
        row = next(r for r in rows if r["id"] == cid)
        summary = {}
        for ref_key, label in (("vs_clean", "clean"), ("vs_fp32", "fp32"), ("vs_production", "production")):
            block = row.get(ref_key)
            if not block:
                continue
            for m in ("si_sdr", "pesq", "stoi", "lsd"):
                c = block.get("candidate", {}).get(m)
                p = block.get("production", {}).get(m)
                if c and c.get("value") is not None:
                    summary[f"candidate_{m}_vs_{label}"] = c["value"]
                if p and p.get("value") is not None:
                    summary[f"production_{m}_vs_{label}"] = p["value"]
        clips_meta.append({
            "id": cid, "condition": clip["condition"], "language": clip.get("language"),
            "device": clip.get("device"), "duration_s": row["duration_s"],
            "files": files, "objective": summary,
        })
    # worst clips first: largest negative SI-SDR delta vs clean, then vs fp32
    def _sort_key(meta):
        obj = meta["objective"]
        d = None
        if "candidate_si_sdr_vs_clean" in obj and "production_si_sdr_vs_clean" in obj:
            d = obj["candidate_si_sdr_vs_clean"] - obj["production_si_sdr_vs_clean"]
        elif "candidate_si_sdr_vs_fp32" in obj and "production_si_sdr_vs_fp32" in obj:
            d = obj["candidate_si_sdr_vs_fp32"] - obj["production_si_sdr_vs_fp32"]
        return d if d is not None else 0.0
    clips_meta.sort(key=_sort_key)

    notes = {
        "reviewer": "",
        "date": "",
        "protocol": "Blind A/B on the same clip and settings: listen to production vs candidate, "
                    "note preference (production/candidate/same), artifacts and notes. "
                    "Worst objective clips are listed first.",
        "clips": {m["id"]: {"preference": "", "artifacts": "", "notes": ""} for m in clips_meta},
    }
    (listening_dir / "notes.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")
    (listening_dir / "manifest.json").write_text(json.dumps({
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "configs": configs, "clips": clips_meta,
    }, indent=2) + "\n", encoding="utf-8")

    md = ["# Listening comparison: production vs candidate", ""]
    md.append(f"Created: {_dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')}")
    md.append("")
    md.append(f"- Production: `{configs.get('production', {}).get('description', 'production')}`")
    md.append(f"- Candidate: `{configs.get('candidate', {}).get('description', 'candidate')}`")
    md.append(f"- Suite: {suite['source']} ({len(suite['clips'])} clips)")
    md.append("")
    md.append("## Protocol")
    md.append("")
    md.append("1. Listen on headphones in a quiet room, at the same volume for every clip.")
    md.append("2. For each clip, compare **production** vs **candidate** (same clip, same settings).")
    md.append("   The `noisy`, `clean` and `fp32` files are context only; `fp32` is the quality ceiling.")
    md.append("3. Record a preference (`production`, `candidate` or `same`), any artifacts")
    md.append("   (harshness, metallic tone, pumping, lost highs, added noise, clipping, dropouts)")
    md.append("   and free-form notes in `notes.json` (or the text boxes on `index.html`).")
    md.append("4. Worst objective clips are listed first; listen to all of them before signing off.")
    md.append("")
    md.append("Open `index.html` in a browser for an A/B player with notes export, or play the WAVs directly.")
    md.append("")
    md.append("## Clips (worst objective delta first)")
    md.append("")
    md.append("| # | clip | condition | duration | cand-prod SI-SDR vs clean | cand-prod SI-SDR vs fp32 | cand SI-SDR vs production | preference | notes |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for i, m in enumerate(clips_meta, 1):
        obj = m["objective"]
        d_clean = (obj.get("candidate_si_sdr_vs_clean", 0) - obj.get("production_si_sdr_vs_clean", 0)
                   if "candidate_si_sdr_vs_clean" in obj else None)
        d_fp32 = (obj.get("candidate_si_sdr_vs_fp32", 0) - obj.get("production_si_sdr_vs_fp32", 0)
                  if "candidate_si_sdr_vs_fp32" in obj else None)
        md.append(f"| {i} | {m['id']} | {m['condition']} | {m['duration_s']:.1f} s | "
                  f"{_fmt(d_clean, 2, ' dB')} | {_fmt(d_fp32, 2, ' dB')} | "
                  f"{_fmt(obj.get('candidate_si_sdr_vs_production'), 2, ' dB')} |  |  |")
    md.append("")
    md.append("Files per clip: `noisy.wav`, `clean.wav` (when available), `fp32.wav` (when available), "
              "`production.wav`, `candidate.wav`.")
    md.append("")
    (listening_dir / "notes.md").write_text("\n".join(md), encoding="utf-8")

    # self-contained A/B player
    cards = []
    for i, m in enumerate(clips_meta):
        obj = m["objective"]
        lines = []
        if "candidate_si_sdr_vs_clean" in obj:
            lines.append(f"SI-SDR vs clean: production {obj.get('production_si_sdr_vs_clean', float('nan')):.2f} dB, "
                         f"candidate {obj['candidate_si_sdr_vs_clean']:.2f} dB")
        if "candidate_pesq_vs_clean" in obj:
            lines.append(f"PESQ vs clean: production {obj.get('production_pesq_vs_clean', float('nan')):.3f}, "
                         f"candidate {obj['candidate_pesq_vs_clean']:.3f}")
        if "candidate_si_sdr_vs_fp32" in obj:
            lines.append(f"SI-SDR vs fp32: production {obj.get('production_si_sdr_vs_fp32', float('nan')):.2f} dB, "
                         f"candidate {obj['candidate_si_sdr_vs_fp32']:.2f} dB")
        if "candidate_si_sdr_vs_production" in obj:
            lines.append(f"SI-SDR vs production: {obj['candidate_si_sdr_vs_production']:.2f} dB")
        buttons = []
        for key, label in (("noisy", "Noisy"), ("clean", "Clean"), ("fp32", "fp32"),
                           ("production", "A: production"), ("candidate", "B: candidate")):
            if key in m["files"]:
                buttons.append(f'<button type="button" data-src="{html.escape(m["files"][key])}">{label}</button>')
        cards.append(f"""
<section class="clip" data-id="{html.escape(m['id'])}">
  <h2>{i + 1}. {html.escape(m['id'])} <span class="cond">{html.escape(m['condition'])}</span>
      <span class="dur">{m['duration_s']:.1f} s</span></h2>
  <p class="obj">{html.escape(' · '.join(lines))}</p>
  <div class="buttons">{''.join(buttons)}</div>
  <audio controls preload="none" src="{html.escape(m['files']['production'])}"></audio>
  <textarea placeholder="notes for {html.escape(m['id'])}: preference (production/candidate/same), artifacts, comments"></textarea>
</section>""")
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RE-USE listening comparison: production vs candidate</title>
<style>
:root { color-scheme: light dark; --fg:#1c1c1e; --bg:#f7f7f5; --card:#fff; --muted:#666; --line:#ddd; --accent:#0a6cff; }
@media (prefers-color-scheme: dark) { :root { --fg:#eee; --bg:#151517; --card:#1f1f22; --muted:#aaa; --line:#333; --accent:#5aa0ff; } }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 920px; padding: 24px 16px 64px; font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--fg); background: var(--bg); }
h1 { font-size: 22px; margin: 0 0 4px; }
p.lead { color: var(--muted); margin: 0 0 20px; }
.clip { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin: 14px 0; }
.clip h2 { font-size: 16px; margin: 0 0 6px; }
.cond, .dur { font-weight: 400; color: var(--muted); font-size: 13px; margin-left: 8px; }
.obj { color: var(--muted); font-size: 13px; margin: 0 0 10px; }
.buttons { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
button { font: inherit; font-size: 13px; padding: 5px 10px; border-radius: 6px; border: 1px solid var(--line); background: transparent; color: var(--fg); cursor: pointer; }
button:hover { border-color: var(--accent); }
button.active { background: var(--accent); border-color: var(--accent); color: #fff; }
audio { width: 100%; margin-bottom: 8px; }
textarea { width: 100%; min-height: 54px; font: inherit; font-size: 13px; padding: 8px; border-radius: 6px; border: 1px solid var(--line); background: var(--bg); color: var(--fg); resize: vertical; }
.toolbar { display: flex; gap: 8px; align-items: center; margin: 18px 0; flex-wrap: wrap; }
.toolbar span { color: var(--muted); font-size: 13px; }
</style></head><body>
<h1>RE-USE listening comparison: production vs candidate</h1>
<p class="lead">Same clips, same settings. Use the buttons to switch the player between A (production), B (candidate), noisy, clean and fp32; the position is kept when switching. Notes are saved in this browser and can be exported as <code>notes.json</code>.</p>
<div class="toolbar">
  <button type="button" id="export">Export notes.json</button>
  <button type="button" id="clear">Clear saved notes</button>
  <span id="status"></span>
</div>
""" + "\n".join(cards) + """
<script>
(function () {
  var KEY = 'reuse-listening-notes-v1';
  var saved = {};
  try { saved = JSON.parse(localStorage.getItem(KEY) || '{}') || {}; } catch (e) { saved = {}; }
  var cards = Array.prototype.slice.call(document.querySelectorAll('.clip'));
  function save() {
    var out = { reviewer: '', date: new Date().toISOString().slice(0, 10), clips: {} };
    cards.forEach(function (card) {
      var id = card.getAttribute('data-id');
      var ta = card.querySelector('textarea');
      var pref = '';
      var m = (ta.value.match(/^\\s*(production|candidate|same)\\b/i) || []);
      if (m.length) pref = m[1].toLowerCase();
      out.clips[id] = { preference: pref, artifacts: '', notes: ta.value };
      saved[id] = ta.value;
    });
    try { localStorage.setItem(KEY, JSON.stringify(saved)); } catch (e) {}
    return out;
  }
  cards.forEach(function (card) {
    var id = card.getAttribute('data-id');
    var audio = card.querySelector('audio');
    var ta = card.querySelector('textarea');
    var buttons = Array.prototype.slice.call(card.querySelectorAll('button'));
    if (saved[id]) ta.value = saved[id];
    function mark(src) {
      buttons.forEach(function (b) { b.classList.toggle('active', b.getAttribute('data-src') === src); });
    }
    mark(audio.getAttribute('src'));
    buttons.forEach(function (b) {
      b.addEventListener('click', function () {
        var src = b.getAttribute('data-src');
        if (audio.getAttribute('src') === src) return;
        var t = audio.currentTime || 0;
        var playing = !audio.paused;
        audio.setAttribute('src', src);
        audio.load();
        audio.addEventListener('loadedmetadata', function once() {
          audio.removeEventListener('loadedmetadata', once);
          try { audio.currentTime = Math.min(t, audio.duration || t); } catch (e) {}
          if (playing) { audio.play().catch(function () {}); }
        });
        mark(src);
      });
    });
    ta.addEventListener('input', function () { save(); document.getElementById('status').textContent = 'saved'; });
  });
  document.getElementById('export').addEventListener('click', function () {
    var data = save();
    var blob = new Blob([JSON.stringify(data, null, 2) + '\\n'], { type: 'application/json' });
    var a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'notes.json';
    a.click();
    setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
    document.getElementById('status').textContent = 'exported notes.json';
  });
  document.getElementById('clear').addEventListener('click', function () {
    if (!confirm('Clear all saved listening notes in this browser?')) return;
    saved = {};
    try { localStorage.removeItem(KEY); } catch (e) {}
    cards.forEach(function (card) { card.querySelector('textarea').value = ''; });
    document.getElementById('status').textContent = 'cleared';
  });
})();
</script>
</body></html>
"""
    (listening_dir / "index.html").write_text(page, encoding="utf-8")
    return {"dir": str(listening_dir), "clips": clips_meta,
            "notes_json": str(listening_dir / "notes.json"),
            "notes_md": str(listening_dir / "notes.md"),
            "index_html": str(listening_dir / "index.html")}


def read_listening_notes(path: str | None, clip_ids: list[str]) -> dict:
    """Read a filled notes.json and decide the listening status."""
    if not path:
        return {"status": "pending", "notes_file": None, "clips": {},
                "reason": "no listening notes supplied; a human must listen and sign off"}
    p = Path(path).expanduser()
    if not p.is_file():
        return {"status": "pending", "notes_file": str(p), "clips": {},
                "reason": f"notes file not found: {p}"}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"status": "pending", "notes_file": str(p), "clips": {},
                "reason": f"cannot parse notes file: {e}"}
    if not isinstance(data, dict):
        return {"status": "pending", "notes_file": str(p), "clips": {},
                "reason": "notes file must be a JSON object with a clips map"}
    clips = data.get("clips", data)
    verdicts = {}
    missing = []
    worse = []
    for cid in clip_ids:
        entry = clips.get(cid) if isinstance(clips, dict) else None
        pref = ""
        if isinstance(entry, dict):
            pref = str(entry.get("preference") or "").strip().lower()
        elif isinstance(entry, str):
            pref = entry.strip().lower()
        verdicts[cid] = pref
        if pref not in ("production", "candidate", "same"):
            missing.append(cid)
        elif pref == "production":
            worse.append(cid)
    if missing:
        status = "pending"
        reason = f"{len(missing)} clip(s) have no preference yet: {', '.join(missing[:8])}"
    elif worse:
        status = "fail"
        reason = f"reviewer preferred production on: {', '.join(worse)}"
    else:
        status = "pass"
        reason = "all clips signed off; no clip preferred production over candidate"
    return {"status": status, "notes_file": str(p), "clips": verdicts,
            "reviewer": data.get("reviewer") if isinstance(data, dict) else None,
            "reason": reason}


# ---------------------------------------------------------------------------
# Report


def _metric_label(m: str, ref: str) -> str:
    spec = METRICS.METRIC_SPECS[m]
    unit = f" ({spec['unit']})" if spec["unit"] else ""
    return f"{m}{unit} vs {ref}"


def _direction(m: str) -> str:
    return "higher better" if METRICS.METRIC_SPECS[m]["higher_is_better"] else "lower better"


def render_report(results: dict) -> str:
    suite = results["suite"]
    configs = results["configs"]
    aggs = results["aggregates"]
    parity = results["parity"]
    perf = results["performance"]
    listening = results["listening"]
    lines = []
    lines.append("# Quality and performance comparison: candidate vs production")
    lines.append("")
    lines.append(f"Generated: {results['created']}")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"- **Overall: `{parity['overall']}`**")
    lines.append(f"- Objective parity: `{parity['objective_parity']}`")
    floor = parity.get("si_sdr_floor")
    if floor:
        lines.append(f"- SI-SDR floor vs fp32: `{'pass' if floor['passed'] else 'fail'}` "
                     f"(worst candidate {floor['worst_si_sdr_vs_fp32']:.2f} dB on `{floor['worst_clip']}`, "
                     f"threshold {floor['threshold_db']:g} dB) — **floor only, not proof of parity**")
    else:
        lines.append("- SI-SDR floor vs fp32: `n/a` (no fp32 reference outputs)")
    lines.append(f"- Listening: `{parity['listening']['status']}` — {parity['listening'].get('reason', '')}")
    if parity["regressions"]:
        failed = [c for c in parity["regressions"] if not c["passed"]]
        if failed:
            lines.append("- Regressions beyond tolerance:")
            for c in failed:
                clips_txt = ", ".join(f"`{cid}`" for cid in c.get("regressed_clips", [])) or "mean"
                lines.append(f"  - {c['metric']} vs {c['reference']}: mean delta {c['mean_delta']:+.4f}, "
                             f"worst delta {c['worst_delta']:+.4f} on `{c['worst_clip']}` "
                             f"(tolerance {c['tolerance']:g}; regressed clips: {clips_txt})")
        else:
            lines.append("- No metric regressed beyond tolerance against production (clean and fp32 references).")
    lines.append("")
    lines.append("## What was compared")
    lines.append("")
    lines.append(f"- Suite: `{suite['source']}` — {len(suite['clips'])} clips, "
                 f"{sum(c['duration_s'] for c in results['clips']):.1f} s audio, "
                 f"conditions: {', '.join(suite['conditions'])}")
    for key in ("production", "candidate", "fp32"):
        cfg = configs.get(key)
        if not cfg:
            continue
        lines.append(f"- {key.capitalize()}: {cfg['description']}")
    lines.append(f"- PESQ engine: `{results['pesq_engine']}`; metrics: {', '.join(results['metrics'])}")
    lines.append("- Every metric below names its reference: `clean` = clean ground-truth speech, "
                 "`fp32` = fp32 reference output, `production` = current production output.")
    lines.append("")
    nf = results.get("noise_floor") or {}
    lines.append("### Container noise floor")
    lines.append("")
    if nf.get("measured"):
        lines.append("Measured by running production twice in separate containers (`--control`). "
                     "Candidate-vs-production deltas must exceed max(configured tolerance, measured floor).")
        lines.append("")
        lines.append("| metric | configured tolerance | measured floor (max abs delta) | effective tolerance | worst clip | reference |")
        lines.append("|---|---|---|---|---|---|")
        eff = nf.get("effective_tolerances", {})
        for m in results["metrics"]:
            f = (nf.get("metrics") or {}).get(m)
            if not f:
                continue
            lines.append(f"| {m} | {nf.get('configured_tolerances', {}).get(m, 0):g} | "
                         f"{f['abs_delta']:.4f} | {eff.get(m, 0):g} | {f['clip']} | {f['reference']} |")
        direct = nf.get("production_vs_control") or {}
        if direct:
            lines.append("")
            lines.append("Production vs control similarity: " + ", ".join(
                f"{m} worst {d['worst']:.4g} (`{d['worst_clip']}`)" for m, d in direct.items()) + ".")
        cs = nf.get("control_summary") or {}
        if cs:
            lines.append("")
            lines.append(f"Control run: {float(cs.get('seconds') or 0):.1f} s wall, "
                         f"${float(cs.get('cost_usd') or 0):.4f}.")
    else:
        doc = nf.get("documented") or DOCUMENTED_NOISE_FLOOR
        lines.append("Not measured in this run (pass `--control` to run production twice in separate "
                     "containers and measure it). " + doc.get("note", ""))
    lines.append("")
    lines.append("### Clips")
    lines.append("")
    lines.append("| clip | condition | language | device | duration | clean reference |")
    lines.append("|---|---|---|---|---|---|")
    for c in results["clips"]:
        lines.append(f"| {c['id']} | {c['condition']} | {c.get('language') or '-'} | "
                     f"{c.get('device') or '-'} | {c['duration_s']:.1f} s | "
                     f"{'yes' if c.get('vs_clean') else 'no'} |")
    lines.append("")

    def table(ref_key: str, ref_label: str, cand_keys: list[str]):
        block = aggs.get(ref_key)
        if not block:
            return
        lines.append(f"### Metrics vs {ref_label}")
        lines.append("")
        if ref_key == "vs_production":
            lines.append(f"Reference = {ref_label}. These numbers measure how close the candidate "
                         f"output is to the current production output; they are not absolute quality "
                         f"scores (see the clean and fp32 tables for quality).")
        else:
            lines.append(f"Reference = {ref_label}. Candidate columns are outputs of the candidate; "
                         f"production columns are outputs of the current production implementation; "
                         f"delta = candidate − production.")
        lines.append("")
        header = ["metric", "direction"]
        for ck in cand_keys:
            header += [f"{ck} mean", f"{ck} worst", f"{ck} worst clip"]
        if ref_key in ("vs_clean", "vs_fp32"):
            header += ["delta mean", "delta worst", "delta worst clip", "tolerance", "verdict"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "---|" * len(header))
        deltas = block.get("delta_candidate_minus_production", {})
        checks = {(c["reference"], c["metric"]): c for c in parity["regressions"]}
        for m in results["metrics"]:
            spec = METRICS.METRIC_SPECS[m]
            if not any(m in block.get(ck, {}) for ck in cand_keys):
                continue
            row = [f"{m} ({spec['unit'] or '-'})", _direction(m)]
            for ck in cand_keys:
                a = block.get(ck, {}).get(m)
                if a:
                    row += [_fmt(a["mean"], 4 if m == "stoi" else 3),
                            _fmt(a["worst"], 4 if m == "stoi" else 3), a["worst_clip"]]
                else:
                    row += ["n/a", "n/a", "n/a"]
            if ref_key in ("vs_clean", "vs_fp32"):
                d = deltas.get(m)
                if d:
                    row += [_fmt(d["mean"], 4 if m == "stoi" else 3),
                            _fmt(d["worst"], 4 if m == "stoi" else 3), d["worst_clip"]]
                else:
                    row += ["n/a", "n/a", "n/a"]
                chk = checks.get((REF_KIND[ref_key], m))
                if chk:
                    row += [f"{chk['tolerance']:g}", "pass" if chk["passed"] else "FAIL"]
                else:
                    row += ["-", "-"]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
        # per-condition breakdown
        by_cond = block.get("by_condition", {})
        if by_cond:
            lines.append(f"#### Per-condition (reference = {ref_label})")
            lines.append("")
            key_metrics = [m for m in ("si_sdr", "pesq", "stoi", "lsd") if m in results["metrics"]]
            header = ["condition", "n"]
            if ref_key == "vs_production":
                for m in key_metrics:
                    header += [f"{m} cand mean", f"{m} cand worst"]
            else:
                for m in key_metrics:
                    header += [f"{m} prod mean", f"{m} cand mean", f"{m} delta mean", f"{m} delta worst"]
            lines.append("| " + " | ".join(header) + " |")
            lines.append("|" + "---|" * len(header))
            for cond in suite["conditions"]:
                cb = by_cond.get(cond)
                if not cb:
                    continue
                n = next((cb.get(ck, {}).get(key_metrics[0], {}).get("n")
                          for ck in cand_keys if key_metrics and cb.get(ck, {}).get(key_metrics[0])), 0)
                row = [cond, str(n)]
                for m in key_metrics:
                    c = cb.get("candidate", {}).get(m)
                    if ref_key == "vs_production":
                        row += [_fmt(c["mean"] if c else None, 3),
                                _fmt(c["worst"] if c else None, 3)]
                    else:
                        p = cb.get("production", {}).get(m)
                        d = cb.get("delta_candidate_minus_production", {}).get(m)
                        row += [_fmt(p["mean"] if p else None, 3),
                                _fmt(c["mean"] if c else None, 3),
                                _fmt(d["mean"] if d else None, 3),
                                _fmt(d["worst"] if d else None, 3)]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    table("vs_clean", "clean ground truth", ["noisy", "production", "candidate"])
    table("vs_fp32", "fp32 reference output", ["production", "candidate"])
    table("vs_production", "production output", ["candidate"])

    # worst clips
    lines.append("### Worst-case clips")
    lines.append("")
    lines.append("Worst clip per metric and reference (not just means).")
    lines.append("")
    lines.append("| reference | metric | production worst (clip) | candidate worst (clip) | delta worst (clip) |")
    lines.append("|---|---|---|---|---|")
    for ref_key, ref_label in (("vs_clean", "clean"), ("vs_fp32", "fp32"), ("vs_production", "production")):
        block = aggs.get(ref_key)
        if not block:
            continue
        for m in results["metrics"]:
            spec = METRICS.METRIC_SPECS[m]
            if REF_KIND[ref_key] not in spec["references"]:
                continue
            p = block.get("production", {}).get(m)
            c = block.get("candidate", {}).get(m)
            d = block.get("delta_candidate_minus_production", {}).get(m)
            if not c and not p:
                continue
            lines.append(f"| {ref_label} | {m} | "
                         f"{_fmt(p['worst'] if p else None, 3)} ({p['worst_clip'] if p else '-'}) | "
                         f"{_fmt(c['worst'] if c else None, 3)} ({c['worst_clip'] if c else '-'}) | "
                         f"{_fmt(d['worst'] if d else None, 3)} ({d['worst_clip'] if d else '-'}) |")
    lines.append("")

    # listening
    lines.append("### Listening comparison")
    lines.append("")
    lines.append(f"- Status: `{listening['status']}` — {listening.get('reason', '')}")
    lines.append(f"- Samples: `{listening['dir']}` (production.wav, candidate.wav, noisy.wav, "
                 f"clean.wav/fp32.wav when available)")
    lines.append(f"- Notes template: `{listening['notes_json']}`; protocol: `{listening['notes_md']}`; "
                 f"A/B player: `{listening['index_html']}`")
    lines.append("- Worst objective clips are listed first in the notes and player.")
    lines.append("")

    # performance
    lines.append("### Performance and cost")
    lines.append("")
    lines.append("Isolated GPU/window numbers are separated from real end-to-end CLI numbers "
                 "(startup, upload, decode, encode, transfer included in wall time and cost).")
    lines.append("")
    p_perf = perf.get("production")
    c_perf = perf.get("candidate")
    if p_perf or c_perf:
        lines.append("| measure | production | candidate | change |")
        lines.append("|---|---|---|---|")
        def row(label, pv, cv, fmt="{}", change=None):
            lines.append(f"| {label} | {fmt.format(pv) if pv is not None else 'n/a'} | "
                         f"{fmt.format(cv) if cv is not None else 'n/a'} | {change or ''} |")
        def pct_change(v):
            if v is None:
                return ""
            return f"{v:.1f}% lower" if v >= 0 else f"{-v:.1f}% higher"
        cmp_ = perf.get("comparison") or {}
        if p_perf and c_perf:
            row("Isolated GPU: gpu_seconds (server-reported GPU pass)",
                p_perf["isolated_gpu"]["gpu_seconds"], c_perf["isolated_gpu"]["gpu_seconds"], "{:.2f} s")
            row("Isolated GPU: GPU-only RTF (gpu_s / audio_s)",
                p_perf["isolated_gpu"]["gpu_rtf"], c_perf["isolated_gpu"]["gpu_rtf"], "{:.4f}",
                f"{cmp_.get('isolated_gpu_speedup', float('nan')):.2f}x" if "isolated_gpu_speedup" in cmp_ else "")
            row("Isolated GPU: s per 30 s window (GPU-only)",
                p_perf["isolated_gpu"]["seconds_per_30s_window"],
                c_perf["isolated_gpu"]["seconds_per_30s_window"], "{:.3f} s")
            row("Isolated GPU: $ per audio-hour (GPU-only)",
                p_perf["isolated_gpu"]["cost_per_audio_hour_usd"],
                c_perf["isolated_gpu"]["cost_per_audio_hour_usd"], "${:.4f}")
            row("Isolated GPU: model-only gpu_only_seconds (CLI estimate)",
                p_perf["isolated_gpu"]["gpu_only_seconds"],
                c_perf["isolated_gpu"]["gpu_only_seconds"], "{:.2f} s")
            row("Billed container: container_seconds", p_perf["billed_gpu"]["container_seconds"],
                c_perf["billed_gpu"]["container_seconds"], "{:.2f} s")
            row("End-to-end: CLI wall seconds", p_perf["end_to_end"]["wall_seconds"],
                c_perf["end_to_end"]["wall_seconds"], "{:.2f} s",
                f"{cmp_.get('e2e_wall_speedup', float('nan')):.2f}x" if "e2e_wall_speedup" in cmp_ else "")
            row("End-to-end: measured subprocess wall seconds",
                p_perf["end_to_end"]["measured_wall_seconds"],
                c_perf["end_to_end"]["measured_wall_seconds"], "{:.2f} s")
            row("End-to-end: e2e RTF (wall_s / audio_s)", p_perf["end_to_end"]["e2e_rtf"],
                c_perf["end_to_end"]["e2e_rtf"], "{:.4f}")
            row("End-to-end: cost_usd", p_perf["end_to_end"]["cost_usd"],
                c_perf["end_to_end"]["cost_usd"], "${:.4f}",
                pct_change(cmp_.get("e2e_cost_reduction_pct")))
            row("End-to-end: $ per audio-minute", p_perf["end_to_end"]["cost_per_audio_minute_usd"],
                c_perf["end_to_end"]["cost_per_audio_minute_usd"], "${:.5f}")
            row("End-to-end: $ per audio-hour", p_perf["end_to_end"]["cost_per_audio_hour_usd"],
                c_perf["end_to_end"]["cost_per_audio_hour_usd"], "${:.4f}")
            row("Audio processed", p_perf["audio_seconds"], c_perf["audio_seconds"], "{:.1f} s")
            row("Overhead share of wall (wall - gpu_seconds)", p_perf["end_to_end"]["overhead_share"],
                c_perf["end_to_end"]["overhead_share"], "{:.1%}")
        else:
            for key in ("production", "candidate"):
                p = perf.get(key)
                if not p:
                    continue
                row(f"{key}: isolated GPU-only RTF", p["isolated_gpu"]["gpu_rtf"], None, "{:.4f}")
                row(f"{key}: end-to-end wall seconds", p["end_to_end"]["wall_seconds"], None, "{:.2f} s")
                row(f"{key}: $ per audio-minute", p["end_to_end"]["cost_per_audio_minute_usd"], None, "${:.5f}")
        fp32_perf = perf.get("fp32")
        if fp32_perf:
            lines.append("")
            lines.append(f"fp32 reference run (not part of the candidate cost): "
                         f"{fp32_perf['end_to_end']['wall_seconds']:.2f} s wall, "
                         f"${fp32_perf['end_to_end']['cost_usd']:.4f}, "
                         f"{fp32_perf['isolated_gpu']['gpu_seconds'] or 0:.2f} s GPU.")
        lines.append("")
        lines.append("Notes: `gpu_seconds` is the server-reported GPU pass time (model + OLA, "
                     "excluding startup/upload/encode/transfer) and is the isolated GPU/window "
                     "number; `gpu_only_seconds` is the CLI's model-only estimate (it clamps to 0 "
                     "when estimated CPU work exceeds GPU time, e.g. short clips); "
                     "`container_seconds` is billed container time (startup + work); "
                     "`wall_seconds` is the CLI batch wall time and `cost_usd` prices billed "
                     "container seconds (GPU + CPU/RAM, startup included). The CLI summary does "
                     "not split upload/transfer from startup, so `overhead_seconds = wall - "
                     "gpu_seconds` is the combined startup + upload + decode + encode + transfer "
                     "time. For short suites the per-audio-minute cost is startup-dominated; "
                     "judge end-to-end numbers on representative file lengths.")
    else:
        lines.append("No CLI summaries supplied (`--prod-summary` / `--cand-summary` or `--run`), "
                     "so performance and cost are not reported.")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- The 40 dB SI-SDR guardrail against fp32 is a floor, not sufficient proof of quality parity.")
    lines.append("- Objective metrics are proxies; the listening comparison must be signed off before "
                 "the overall verdict can be `pass`.")
    lines.append("- PESQ/STOI compare against the stated reference (clean, fp32 or production); "
                 "a metric against production measures similarity to production, not absolute quality.")
    lines.append("- End-to-end cost depends on file length, overlap, output codec and Modal startup; "
                 "compare candidates on the same suite and settings.")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main comparison pipeline


def run_compare(suite: dict, metrics: list[str], pesq_mode: str = "wb",
                prod_dir: Path | None = None, cand_dir: Path | None = None,
                fp32_dir: Path | None = None,
                prod_summary: dict | None = None, cand_summary: dict | None = None,
                run: bool = False, prod_repo: Path = ROOT, cand_repo: Path = ROOT,
                prod_flags: list[str] | None = None, cand_flags: list[str] | None = None,
                fp32_flags: list[str] | None = None, do_fp32: bool = True,
                control: bool = False,
                workdir: Path | None = None, listening_dir: Path | None = None,
                listening_notes: str | None = None,
                si_sdr_floor: float = SI_SDR_FLOOR_DB,
                tolerances: dict | None = None,
                enhance_fn=None) -> dict:
    prod_flags = list(PRODUCTION_FLAGS if prod_flags is None else prod_flags)
    cand_flags = list(PRODUCTION_FLAGS if cand_flags is None else cand_flags)
    fp32_flags = list(FP32_FLAGS if fp32_flags is None else fp32_flags)
    tolerances = dict(TOLERANCES, **(tolerances or {}))
    enhance_fn = enhance_fn or _enhance
    work = Path(workdir).expanduser().resolve() if workdir else Path(tempfile.mkdtemp(prefix="reuse_eval_compare_"))
    work.mkdir(parents=True, exist_ok=True)
    clips = suite["clips"]
    clip_paths = [Path(c["path"]) for c in clips]
    audio_seconds = sum(METRICS.probe(p)[0] for p in clip_paths)

    if run:
        prod_dir = work / "production"
        cand_dir = work / "candidate"
        fp32_dir = (work / "fp32") if do_fp32 else None
        print(f"running production ({' '.join(prod_flags) or 'defaults'}) on {len(clips)} clip(s)...", flush=True)
        prod_summary = enhance_fn(prod_repo, prod_flags, prod_dir, clip_paths)
        print(f"running candidate ({' '.join(cand_flags) or 'defaults'}) on {len(clips)} clip(s)...", flush=True)
        cand_summary = enhance_fn(cand_repo, cand_flags, cand_dir, clip_paths)
        if do_fp32:
            print(f"running fp32 reference ({' '.join(fp32_flags)}) on {len(clips)} clip(s)...", flush=True)
            fp32_summary = enhance_fn(prod_repo, fp32_flags, fp32_dir, clip_paths)
        else:
            fp32_summary = None
        control_dir = (work / "production_control") if control else None
        if control_dir is not None:
            print(f"running production control ({' '.join(prod_flags) or 'defaults'}) "
                  f"on {len(clips)} clip(s) for the container noise floor...", flush=True)
            control_summary = enhance_fn(prod_repo, prod_flags, control_dir, clip_paths)
        else:
            control_summary = None
    else:
        fp32_summary = None
        control_dir = None
        control_summary = None
    if prod_dir is None or cand_dir is None:
        raise ValueError("provide --run or both --prod-dir and --cand-dir")
    prod_paths = _collect_outputs(Path(prod_dir), clips, "production")
    cand_paths = _collect_outputs(Path(cand_dir), clips, "candidate")
    fp32_paths = _collect_outputs(Path(fp32_dir), clips, "fp32") if fp32_dir else {}
    control_paths = (_collect_outputs(Path(control_dir), clips, "production control")
                     if control_dir else {})

    rows = []
    for c in clips:
        rows.append(_score_clip(c, prod_paths[c["id"]], cand_paths[c["id"]],
                                fp32_paths.get(c["id"]), metrics, pesq_mode))
    aggs = _aggregate(rows, metrics, suite["conditions"])
    if control_paths:
        control_rows = [
            _score_clip(c, prod_paths[c["id"]], control_paths[c["id"]],
                        fp32_paths.get(c["id"]), metrics, pesq_mode)
            for c in clips
        ]
        noise_floor = _noise_floor_from_control(control_rows, metrics, tolerances)
        noise_floor["control_summary"] = control_summary
        noise_floor["control_dir"] = str(control_dir)
    else:
        noise_floor = {"measured": False, "documented": DOCUMENTED_NOISE_FLOOR}

    if listening_dir is None:
        listening_dir = work / "listening"
    configs = {
        "production": {
            "flags": prod_flags, "repo": str(Path(prod_repo).resolve()),
            "commit": _git_head(Path(prod_repo)),
            "description": f"production: {' '.join(prod_flags) or 'defaults'} "
                           f"(repo {Path(prod_repo).resolve()}, commit {_git_head(Path(prod_repo)) or '?'})",
        },
        "candidate": {
            "flags": cand_flags, "repo": str(Path(cand_repo).resolve()),
            "commit": _git_head(Path(cand_repo)),
            "description": f"candidate: {' '.join(cand_flags) or 'defaults'} "
                           f"(repo {Path(cand_repo).resolve()}, commit {_git_head(Path(cand_repo)) or '?'})",
        },
    }
    if fp32_paths:
        configs["fp32"] = {
            "flags": fp32_flags,
            "description": f"fp32 reference: {' '.join(fp32_flags)}",
        }
    listening = export_listening(Path(listening_dir), suite, rows, prod_paths, cand_paths,
                                 fp32_paths, configs, aggs)
    listening.update(read_listening_notes(listening_notes, [c["id"] for c in clips]))
    parity = _parity(rows, aggs, tolerances, si_sdr_floor, listening, noise_floor=noise_floor)
    effective_tolerances = (noise_floor or {}).get("effective_tolerances", dict(tolerances))
    perf = {
        "production": _perf(prod_summary, audio_seconds),
        "candidate": _perf(cand_summary, audio_seconds),
        "fp32": _perf(fp32_summary, audio_seconds),
    }
    perf["comparison"] = _perf_compare(perf["production"], perf["candidate"])
    results = {
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "suite": {"source": suite["source"], "conditions": suite["conditions"],
                  "clips": [{k: (str(v) if isinstance(v, Path) else v) for k, v in c.items()}
                            for c in clips]},
        "configs": configs,
        "metrics": metrics,
        "pesq_engine": METRICS.PESQ_ENGINE,
        "clips": rows,
        "aggregates": aggs,
        "parity": parity,
        "noise_floor": noise_floor,
        "tolerances": {"configured": dict(tolerances), "effective": effective_tolerances},
        "performance": perf,
        "listening": listening,
        "workdir": str(work),
    }
    return results


def selftest() -> int:
    """Free end-to-end check with synthetic clips and a fake enhancer."""
    sr = 48000
    tmp = Path(tempfile.mkdtemp(prefix="reuse_eval_compare_selftest_"))
    clips_dir = tmp / "clips"
    clean_dir = tmp / "clean"
    clips_dir.mkdir(parents=True)
    clean_dir.mkdir(parents=True)
    rng = np.random.default_rng(7)
    suite_clips = []
    for i, cond in enumerate(("noisy", "reverb", "clipped")):
        n = int(1.5 * sr)
        t = np.arange(n) / sr
        f0 = 130.0 + 10.0 * np.sin(2 * np.pi * 1.2 * t + i)
        phase = 2 * np.pi * np.cumsum(f0) / sr
        clean = np.zeros(n)
        for k in range(1, 20):
            clean += np.sin(k * phase + 0.2 * k) / k ** 1.1
        env = 0.2 + 0.8 * np.clip(np.sin(2 * np.pi * 3.0 * t) ** 2, 0, 1) ** 0.7
        clean = clean * env
        clean = clean + 0.03 * np.sin(2 * np.pi * 14000.0 * t) * env
        clean = clean / max(np.max(np.abs(clean)), 1e-9) * 0.3
        if cond == "noisy":
            x = clean + 0.03 * rng.standard_normal(n)
        elif cond == "reverb":
            ir = np.exp(-np.arange(2400) / 400.0) * rng.standard_normal(2400) * 0.02
            ir[0] = 1.0
            x = np.convolve(clean, ir, "same")
        else:
            x = np.clip(clean * 3.0, -0.25, 0.25)
        cid = f"clip-{cond}"
        _write_wav(clean_dir / f"{cid}.wav", clean, sr)
        _write_wav(clips_dir / f"{cid}.wav", x, sr)
        suite_clips.append({"id": cid, "path": clips_dir / f"{cid}.wav",
                            "clean": clean_dir / f"{cid}.wav", "condition": cond,
                            "language": "en", "device": "synthetic", "notes": None})
    suite = _finish_suite(suite_clips, source="selftest synthetic")

    def fake_enhance(repo, flags, out_dir, clip_paths):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        is_fp32 = "--amp" in flags and "none" in flags
        is_cand = "candidate" in str(out_dir)
        for p in clip_paths:
            x, s = METRICS.decode(p)
            mono = x.mean(axis=1)
            seed = sum(ord(ch) for ch in Path(p).stem)
            noise = np.random.default_rng(seed).standard_normal(len(mono))
            if is_fp32:
                y = mono + 0.0002 * noise
            elif is_cand:
                y = mono + 0.0004 * noise
            else:
                y = mono + 0.001 * noise
            _write_wav(out_dir / f"{Path(p).stem}.enhanced.wav", y, s)
        return {"out_dir": str(out_dir), "done": len(clip_paths), "failed": 0,
                "seconds": 12.0 if is_cand else 18.0,
                "gpu": "L40S", "cost_usd": 0.008 if is_cand else 0.012,
                "audio_seconds": 4.5, "gpu_seconds": 3.0 if is_cand else 4.5,
                "gpu_only_seconds": 2.0 if is_cand else 3.0, "cpu_seconds": 0.5,
                "container_seconds": 14.0 if is_cand else 21.0,
                "_measured_wall_seconds": 12.5 if is_cand else 18.5}

    results = run_compare(
        suite, ["si_sdr", "lsd", "stoi", "pesq", "hf_db", "max_abs", "snr_db"],
        run=True, prod_flags=["--sr", "48000"], cand_flags=["--sr", "48000", "--window", "30", "--hop", "30"],
        workdir=tmp / "work", listening_dir=tmp / "listening", enhance_fn=fake_enhance,
    )
    report = render_report(results)
    assert "Overall:" in report and "pending_listening" in report, report[:500]
    assert "Metrics vs clean ground truth" in report
    assert "Metrics vs fp32 reference output" in report
    assert "Metrics vs production output" in report
    assert "Isolated GPU" in report and "End-to-end" in report
    assert (tmp / "listening" / "index.html").is_file()
    assert (tmp / "listening" / "notes.json").is_file()
    assert (tmp / "listening" / "notes.md").is_file()
    assert results["parity"]["si_sdr_floor"]["passed"] is True
    assert results["parity"]["objective_parity"] == "pass"
    assert results["parity"]["overall"] == "pending_listening"
    assert results["performance"]["comparison"]["e2e_wall_speedup"] > 1.0
    # sign off the listening notes and re-check the verdict
    notes = json.loads((tmp / "listening" / "notes.json").read_text())
    for cid in notes["clips"]:
        notes["clips"][cid]["preference"] = "same"
    notes["reviewer"] = "selftest"
    signed = tmp / "signed-notes.json"
    signed.write_text(json.dumps(notes))
    listening = read_listening_notes(str(signed), [c["id"] for c in suite["clips"]])
    assert listening["status"] == "pass", listening
    parity = _parity(results["clips"], results["aggregates"], TOLERANCES, 40.0, listening)
    assert parity["overall"] == "pass", parity
    print("selftest ok")
    return 0


def _parse_flags(text: str | None) -> list[str] | None:
    if text is None:
        return None
    return shlex.split(text)


def _parse_tolerances(items: list[str] | None) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"tolerance must be metric=value, got '{item}'")
        k, v = item.split("=", 1)
        if k not in METRICS.METRIC_SPECS:
            raise ValueError(f"unknown metric in tolerance: {k}")
        out[k] = float(v)
    return out


def _load_summary(value: str | None) -> dict | None:
    if not value:
        return None
    p = Path(value).expanduser()
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(value)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="show modes, references and defaults (free)")
    ap.add_argument("--selftest", action="store_true", help="free end-to-end check with synthetic clips")
    ap.add_argument("--run", action="store_true", help="enhance the suite on Modal (costs GPU time)")
    ap.add_argument("--manifest", help="suite manifest JSON (or a directory of clips)")
    ap.add_argument("--clips-dir", help="directory of input clips")
    ap.add_argument("--clean-dir", help="directory of clean ground-truth clips (matched by stem)")
    ap.add_argument("--condition", help="condition label for --clips-dir (default: subdirectory or 'unspecified')")
    ap.add_argument("--builtin", action="store_true", help="use the built-in synthetic reference set")
    ap.add_argument("--prod-dir", help="offline: directory of production outputs")
    ap.add_argument("--cand-dir", help="offline: directory of candidate outputs")
    ap.add_argument("--fp32-dir", help="offline: directory of fp32 reference outputs")
    ap.add_argument("--prod-summary", help="CLI --json summary for production (file or JSON string)")
    ap.add_argument("--cand-summary", help="CLI --json summary for candidate (file or JSON string)")
    ap.add_argument("--prod-repo", default=str(ROOT), help="repo/worktree to run production from")
    ap.add_argument("--cand-repo", default=str(ROOT), help="repo/worktree to run the candidate from")
    ap.add_argument("--prod-flags", help=f"production CLI flags (default: {' '.join(PRODUCTION_FLAGS)})")
    ap.add_argument("--cand-flags", help=f"candidate CLI flags (default: {' '.join(PRODUCTION_FLAGS)})")
    ap.add_argument("--fp32-flags", help=f"fp32 reference CLI flags (default: {' '.join(FP32_FLAGS)})")
    ap.add_argument("--no-fp32", action="store_true", help="skip the fp32 reference run")
    ap.add_argument("--control", action="store_true",
                    help="run production twice in separate containers to measure the container "
                         "noise floor and widen tolerances by it")
    ap.add_argument("--workdir", help="keep outputs here (default: a temp dir)")
    ap.add_argument("--listening-dir", help="listening export directory (default: <workdir>/listening)")
    ap.add_argument("--listening-notes", help="filled notes.json for listening sign-off")
    ap.add_argument("--metrics", default=",".join(METRICS.DEFAULT_METRICS),
                    help="comma-separated metrics")
    ap.add_argument("--pesq-mode", choices=("wb", "nb"), default="wb")
    ap.add_argument("--si-sdr-floor", type=float, default=SI_SDR_FLOOR_DB,
                    help=f"SI-SDR floor vs fp32 in dB (default: {SI_SDR_FLOOR_DB:g})")
    ap.add_argument("--tolerance", action="append", metavar="METRIC=VALUE",
                    help="override a regression tolerance (repeatable)")
    ap.add_argument("--report", help="write the Markdown report here")
    ap.add_argument("--out", help="write the full JSON result here")
    ap.add_argument("--json", action="store_true", help="print one JSON object on the last line")
    ap.add_argument("--require-pass", action="store_true",
                    help="exit non-zero unless the overall verdict is 'pass' (objective parity + listening sign-off)")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()
    if a.list or not (a.run or (a.prod_dir and a.cand_dir)):
        print("modes:")
        print("  --run ...                     enhance the suite with production, candidate and fp32 (Modal GPU)")
        print("  --prod-dir D --cand-dir D     score outputs you already produced (free)")
        print("\nreferences: clean (clean ground truth), fp32 (fp32 reference output), production (current production output)")
        print(f"\nproduction flags: {' '.join(PRODUCTION_FLAGS)}")
        print(f"fp32 flags:       {' '.join(FP32_FLAGS)}")
        print(f"SI-SDR floor vs fp32: {SI_SDR_FLOOR_DB:g} dB (floor only, not proof of parity)")
        print("tolerances (candidate vs production): " + ", ".join(f"{k}={v:g}" for k, v in TOLERANCES.items()))
        print("container noise floor: " + DOCUMENTED_NOISE_FLOOR["note"])
        print("  pass --control to measure the floor on this suite (runs production twice in separate containers)")
        print(f"PESQ engine: {METRICS.PESQ_ENGINE}")
        print("\nlistening: production vs candidate WAVs + notes.json/notes.md + index.html A/B player; "
              "sign-off is required for overall 'pass'")
        return 0

    try:
        metrics = [m.strip() for m in a.metrics.split(",") if m.strip()]
        unknown = [m for m in metrics if m not in METRICS.METRIC_SPECS]
        if unknown:
            raise ValueError(f"unknown metric(s): {', '.join(unknown)}")
        tolerances = _parse_tolerances(a.tolerance)
        suite = load_suite(a.manifest, a.clips_dir, a.condition, a.clean_dir, a.builtin)
        prod_flags = _parse_flags(a.prod_flags)
        cand_flags = _parse_flags(a.cand_flags)
        fp32_flags = _parse_flags(a.fp32_flags)
        if a.run and prod_flags is None and cand_flags is None and \
                Path(a.prod_repo).resolve() == Path(a.cand_repo).resolve():
            print("warning: candidate and production use the same repo and flags; "
                  "this is a control run, not a candidate comparison", file=sys.stderr)
        results = run_compare(
            suite, metrics, a.pesq_mode,
            prod_dir=Path(a.prod_dir) if a.prod_dir else None,
            cand_dir=Path(a.cand_dir) if a.cand_dir else None,
            fp32_dir=Path(a.fp32_dir) if a.fp32_dir else None,
            prod_summary=_load_summary(a.prod_summary),
            cand_summary=_load_summary(a.cand_summary),
            run=a.run, prod_repo=Path(a.prod_repo), cand_repo=Path(a.cand_repo),
            prod_flags=prod_flags, cand_flags=cand_flags, fp32_flags=fp32_flags,
            do_fp32=not a.no_fp32, control=a.control,
            workdir=Path(a.workdir) if a.workdir else None,
            listening_dir=Path(a.listening_dir) if a.listening_dir else None,
            listening_notes=a.listening_notes,
            si_sdr_floor=a.si_sdr_floor, tolerances=tolerances,
        )
    except (ValueError, FileNotFoundError, RuntimeError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    report = render_report(results)
    print(report)
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(report + "\n", encoding="utf-8")
        print(f"\nwrote {a.report}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {a.out}")
    if a.json:
        print(json.dumps(results))
    if a.require_pass:
        return 0 if results["parity"]["overall"] == "pass" else 1
    return 0 if results["parity"]["overall"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())
