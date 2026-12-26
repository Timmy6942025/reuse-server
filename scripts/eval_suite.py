#!/usr/bin/env python3
"""Manifest loading, validation and helpers for the real-recording quality suite.

The suite is described by scripts/eval_suite.json: fixed, license-clean public
recordings with SHA-256 checksums and deterministic transforms. This module is
shared by scripts/fetch_eval_suite.py (downloads and builds the clips) and
scripts/eval_quality.py (runs the gate on them). It has no third-party imports.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "scripts" / "eval_suite.json"
DEFAULT_CLIPS_DIR = ROOT / "eval_clips"
CATEGORIES = ("clean", "noisy", "reverberant", "clipped", "multilingual", "wideband")
TRANSFORMS = ("trim", "mix_noise", "convolve_rir", "clip")
SOURCE_KINDS = ("url", "hf_rows", "openslr_zip_member")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


def _fail(where: str, msg: str):
    raise ValueError(f"{where}: {msg}")


def validate_source(spec, where: str) -> dict:
    if not isinstance(spec, dict):
        _fail(where, "source must be an object")
    kind = spec.get("kind")
    if kind not in SOURCE_KINDS:
        _fail(where, f"unknown source kind {kind!r} (expected one of {', '.join(SOURCE_KINDS)})")
    for key in ("dataset_name", "license", "attribution", "sha256"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            _fail(where, f"source missing {key}")
    if not _SHA_RE.match(spec["sha256"]):
        _fail(where, "source sha256 must be 64 lowercase hex characters")
    if kind == "url":
        if not str(spec.get("url", "")).startswith(("http://", "https://")):
            _fail(where, "url source needs an http(s) url")
    elif kind == "hf_rows":
        for key in ("dataset", "config", "split"):
            if not isinstance(spec.get(key), str) or not spec[key]:
                _fail(where, f"hf_rows source missing {key}")
        if not isinstance(spec.get("row"), int) or spec["row"] < 0:
            _fail(where, "hf_rows source needs a non-negative integer row")
    elif kind == "openslr_zip_member":
        if not str(spec.get("url", "")).startswith(("http://", "https://")):
            _fail(where, "openslr_zip_member source needs an http(s) url")
        if not isinstance(spec.get("member"), str) or not spec["member"]:
            _fail(where, "openslr_zip_member source missing member")
    return spec


def validate_transform(spec, where: str) -> dict:
    if not isinstance(spec, dict):
        _fail(where, "transform must be an object")
    kind = spec.get("type")
    if kind not in TRANSFORMS:
        _fail(where, f"unknown transform type {kind!r} (expected one of {', '.join(TRANSFORMS)})")
    if kind == "mix_noise":
        snr = spec.get("snr_db")
        if not isinstance(snr, (int, float)) or not math.isfinite(snr):
            _fail(where, "mix_noise needs numeric snr_db")
        validate_source(spec.get("noise"), where + ".noise")
    elif kind == "convolve_rir":
        validate_source(spec.get("rir"), where + ".rir")
        ch = spec.get("rir_channel", 0)
        if not isinstance(ch, int) or ch < 0:
            _fail(where, "convolve_rir rir_channel must be a non-negative integer")
    elif kind == "clip":
        t = spec.get("threshold")
        if not isinstance(t, (int, float)) or not (0 < t <= 1):
            _fail(where, "clip threshold must be in (0, 1]")
    for key in ("start_s", "duration_s", "noise_offset_s"):
        if key in spec and (not isinstance(spec[key], (int, float))
                            or not math.isfinite(spec[key]) or spec[key] < 0):
            _fail(where, f"{key} must be a non-negative number")
    return spec


def validate_manifest(data, path: str = "<manifest>") -> dict:
    if not isinstance(data, dict):
        _fail(path, "manifest must be a JSON object")
    if data.get("version") != 1:
        _fail(path, f"unsupported manifest version {data.get('version')!r}")
    clips = data.get("clips")
    if not isinstance(clips, list) or not clips:
        _fail(path, "manifest needs a non-empty clips list")
    cats = data.get("categories")
    if not isinstance(cats, list) or not cats:
        _fail(path, "manifest needs a non-empty categories list")
    for cat in CATEGORIES:
        if cat not in cats:
            _fail(path, f"manifest categories missing {cat!r}")
    names: set[str] = set()
    for i, clip in enumerate(clips):
        where = f"{path}: clips[{i}]"
        if not isinstance(clip, dict):
            _fail(where, "clip must be an object")
        name = clip.get("name")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            _fail(where, f"invalid clip name {name!r}")
        if name in names:
            _fail(where, f"duplicate clip name {name!r}")
        names.add(name)
        where = f"{path}: clip {name}"
        if "path" in clip and (not isinstance(clip["path"], str) or not clip["path"].strip()):
            _fail(where, "path must be a non-empty string when present")
        cat = clip.get("category")
        if cat not in cats:
            _fail(where, f"unknown category {cat!r}")
        dur = clip.get("duration_s")
        if not isinstance(dur, (int, float)) or not (0 < dur <= 60):
            _fail(where, "duration_s must be in (0, 60]")
        ch = clip.get("channels", 1)
        if ch not in (1, 2):
            _fail(where, "channels must be 1 or 2")
        sr = clip.get("sample_rate")
        if not isinstance(sr, int) or not (8000 <= sr <= 192000):
            _fail(where, "sample_rate must be 8000..192000")
        validate_source(clip.get("source"), where + ".source")
        tr = validate_transform(clip.get("transform"), where + ".transform")
        tr_dur = tr.get("duration_s", dur)
        if abs(float(tr_dur) - float(dur)) > 0.05:
            _fail(where, f"transform duration_s {tr_dur} != clip duration_s {dur}")
    return data


def load_manifest(path=None) -> dict:
    p = Path(path) if path else DEFAULT_MANIFEST
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"manifest not found: {p}")
    except json.JSONDecodeError as e:
        raise ValueError(f"{p}: invalid JSON: {e}")
    return validate_manifest(data, str(p))


def clips_dir_for(manifest: dict, override=None) -> Path:
    if override:
        return Path(override)
    return ROOT / manifest.get("clip_dir", "eval_clips")


def clip_paths(manifest: dict, clips_dir) -> list[Path]:
    d = Path(clips_dir)
    return [d / f"{clip['name']}.wav" for clip in manifest["clips"]]


def clip_categories(manifest: dict) -> dict[str, str]:
    return {clip["name"]: clip["category"] for clip in manifest["clips"]}


def manifest_summary(manifest: dict, clips_dir=None) -> str:
    clips = manifest["clips"]
    lines = [f"{manifest.get('name', 'suite')}: {len(clips)} clips, "
             f"{sum(c['duration_s'] for c in clips):.1f} s, "
             f"gate {manifest.get('gate_db', 40.0):g} dB"]
    by_cat: dict[str, list] = {}
    for clip in clips:
        by_cat.setdefault(clip["category"], []).append(clip)
    for cat in manifest.get("categories", []):
        cs = by_cat.get(cat, [])
        if cs:
            lines.append(f"  {cat:<12} {len(cs):>2} clips  {sum(c['duration_s'] for c in cs):5.1f} s")
    if clips_dir is not None:
        d = Path(clips_dir)
        have = sum(1 for c in clips if (d / f"{c['name']}.wav").is_file())
        lines.append(f"  clips dir: {d} ({have}/{len(clips)} present)")
    return "\n".join(lines)


def manifest_table(manifest: dict) -> str:
    lines = [f"{'clip':<28} {'category':<12} {'dur':>5} {'sr':>6}  source / license"]
    for clip in manifest["clips"]:
        src = clip["source"]
        lines.append(f"{clip['name']:<28} {clip['category']:<12} {clip['duration_s']:>5.1f} "
                     f"{clip['sample_rate']:>6}  {src['dataset_name']} ({src['license']})")
    return "\n".join(lines)
