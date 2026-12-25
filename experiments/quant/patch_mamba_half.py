#!/usr/bin/env python3
"""Variant registration for the half2-state scan kernel (REUS-67).

Reuses experiments/kernel_speedup/patch_mamba.py (the shipped warp-per-row
kernel + fused dt_proj entry point) and swaps in the half-state header
(selective_scan_fwd_warp_half.cuh) that pairs two d_state rows into one
half2 for the warp prefix scan.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kernel_speedup"))

import patch_mamba  # noqa: E402

_orig_apply_warp = patch_mamba._apply_warp


def _apply_warp_half(root: Path, spec: dict) -> None:
    _orig_apply_warp(root, spec)
    header = spec.get("header", "selective_scan_fwd_warp_half.cuh")
    shutil.copy2(HERE / header, root / "csrc/selective_scan/selective_scan_fwd_warp.cuh")


patch_mamba._apply_warp = _apply_warp_half
patch_mamba.VARIANTS["ship_half"] = dict(patch_mamba.VARIANTS["ship"])
patch_mamba.VARIANTS["ship_halfexp"] = dict(patch_mamba.VARIANTS["ship"],
                                             header="selective_scan_fwd_warp_halfexp.cuh")
VARIANTS = patch_mamba.VARIANTS
apply_patch = patch_mamba.apply_patch
