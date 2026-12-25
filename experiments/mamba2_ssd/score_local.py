#!/usr/bin/env python3
"""Compute PESQ (WB, 16 kHz) and STOI locally on saved evaluation outputs.

    python experiments/mamba2_ssd/score_local.py \
        --run-dir /tmp/mamba2-ssd/out/run1 --clips-dir /tmp/mamba2-ssd/clips

Expects <run-dir>/<clip>/<model>.wav and <clips-dir>/<clip>.wav (clean refs).
Writes <run-dir>/metrics_pesq_stoi.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR = 48000
SR16 = 16000

CLEAN_REFS = {
    "noisy_white_5db_jfk": "clean_jfk",
    "noisy_white_15db_jfk": "clean_jfk",
    "noisy_pink_10db_jfk": "clean_jfk",
    "reverb_rt60_0.6_jfk": "clean_jfk",
    "clipped_jfk": "clean_jfk",
    "codec_mp3_64k_jfk": "clean_jfk",
    "codec_opus_24k_jfk": "clean_jfk",
    "wideband_hiss_jfk": "clean_jfk",
    "noisy_babble_10db_jfk": "clean_jfk",
    "noisy_white_10db_tts_en": "clean_tts_en",
}


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).astype(np.float64)


def to16k(x: np.ndarray) -> np.ndarray:
    return resample_poly(x, 1, 3).astype(np.float32)


def pesq_stoi(ref: np.ndarray, deg: np.ndarray) -> dict:
    from pesq import pesq
    from pystoi import stoi
    n = min(len(ref), len(deg))
    r, d = to16k(ref[:n]), to16k(deg[:n])
    try:
        p = float(pesq(SR16, r, d, "wb"))
    except Exception as e:  # noqa: BLE001
        p = float("nan")
    try:
        s = float(stoi(r, d, SR16, extended=False))
    except Exception:  # noqa: BLE001
        s = float("nan")
    return {"pesq_wb": round(p, 3), "stoi": round(s, 4)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--clips-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    run = a.run_dir
    clips = a.clips_dir
    out = {}
    for clip_dir in sorted(p for p in run.iterdir() if p.is_dir() and p.name != "inputs"):
        cname = clip_dir.name
        clean_name = CLEAN_REFS.get(cname)
        clean = decode(clips / f"{clean_name}.wav") if clean_name else None
        rec = {}
        for wav in sorted(clip_dir.glob("*.wav")):
            model = wav.stem
            y = decode(wav)
            r = {}
            if clean is not None:
                r["vs_clean"] = pesq_stoi(clean, y)
            fp32_p = clip_dir / "fp32.wav"
            if fp32_p.is_file() and model != "fp32":
                r["vs_fp32_output"] = pesq_stoi(decode(fp32_p), y)
            prod_p = clip_dir / "prod_bf16.wav"
            if prod_p.is_file() and model != "prod_bf16":
                r["vs_prod_bf16_output"] = pesq_stoi(decode(prod_p), y)
            rec[model] = r
        out[cname] = rec
        print(cname, json.dumps(rec), flush=True)
    (run / "metrics_pesq_stoi.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {run / 'metrics_pesq_stoi.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
