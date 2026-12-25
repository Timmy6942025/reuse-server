#!/usr/bin/env python3
"""Modal app for the quantization / precision experiments (REUS-67).

    modal run experiments/quant/modal_quant.py::probe_main --wav speech30.wav

Uses the production GPU image (same wheels as modal_app.py) and mounts the
shipped kernel volume at /kernel, so the baseline is the real production path.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-quant-bench")
builds = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
results = modal.Volume.from_name("reuse-quant-results", create_if_missing=True)

TORCH_VERSION = "2.5.1"


def _weights() -> Path:
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    return Path("/root/weights")


_WEIGHTS = _weights()

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools")
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .pip_install("yt-dlp")
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "quant_probe.py", remote_path="/root/quant_probe.py")
    .add_local_file(HERE / "quant_quality.py", remote_path="/root/quant_quality.py")
    .add_local_file(HERE / "quant_eval.py", remote_path="/root/quant_eval.py")
)

BUILD_IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ninja-build")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ninja", "packaging", "setuptools", "wheel")
    .add_local_file(ROOT / "experiments/kernel_speedup/patch_mamba.py", remote_path="/root/kernel_speedup/patch_mamba.py")
    .add_local_file(ROOT / "experiments/kernel_speedup/selective_scan_fwd_warp.cuh", remote_path="/root/kernel_speedup/selective_scan_fwd_warp.cuh")
    .add_local_file(ROOT / "experiments/kernel_speedup/build_ext.py", remote_path="/root/kernel_speedup/build_ext.py")
    .add_local_file(HERE / "patch_mamba_half.py", remote_path="/root/quant/patch_mamba_half.py")
    .add_local_file(HERE / "build_half.py", remote_path="/root/quant/build_half.py")
    .add_local_file(HERE / "selective_scan_fwd_warp_half.cuh", remote_path="/root/quant/selective_scan_fwd_warp_half.cuh")
    .add_local_file(HERE / "selective_scan_fwd_warp_halfexp.cuh", remote_path="/root/quant/selective_scan_fwd_warp_halfexp.cuh")
)


@app.function(image=BUILD_IMAGE, cpu=8, timeout=1800, volumes={"/builds": builds})
def build_half(variant: str = "ship_half") -> str:
    import subprocess

    r = subprocess.run([sys.executable, "/root/quant/build_half.py", variant, "/builds/quant"],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    keep = [ln for ln in log.splitlines()
            if "registers" in ln or "spill" in ln or "Compiling entry" in ln
            or ln.startswith("[build]") or "error" in ln.lower()]
    builds.commit()
    out = "\n".join(keep[-160:])
    if r.returncode != 0:
        errs = [ln for ln in log.splitlines() if "error" in ln.lower() or "warning" in ln.lower()]
        out += "\n--- errors ---\n" + "\n".join(errs[:80])
        out += "\n--- tail ---\n" + log[-6000:]
    return out


@app.local_entrypoint()
def build_half_main(variant: str = "ship_half"):
    print(build_half.remote(variant))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1200, volumes={"/kernel": builds})
def probe(wav_raw: bytes = b"") -> str:
    import sys
    sys.path.insert(0, "/root")
    import quant_probe

    return json.dumps(quant_probe.run(wav_raw or None))


@app.local_entrypoint()
def probe_main(wav: str = ""):
    raw = Path(wav).read_bytes() if wav else b""
    print(probe.remote(raw))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": builds})
def quality(wav_raw: bytes, stereo_raw: bytes = b"") -> str:
    import sys
    sys.path.insert(0, "/root")
    import quant_quality

    return json.dumps(quant_quality.run(wav_raw, stereo_raw or None))


@app.local_entrypoint()
def quality_main(wav: str, stereo: str = ""):
    raw = Path(wav).read_bytes()
    sraw = Path(stereo).read_bytes() if stereo else b""
    print(quality.remote(raw, sraw))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": builds})
def verify_half(wav_raw: bytes, repeats: int = 4, cand_so: str = "") -> str:
    import sys
    sys.path.insert(0, "/root")
    import quant_eval

    return json.dumps(quant_eval.verify_half(wav_raw, repeats=repeats, cand_so=cand_so or None))


@app.local_entrypoint()
def verify_half_main(wav: str, repeats: int = 4, cand_so: str = ""):
    print(verify_half.remote(Path(wav).read_bytes(), repeats=repeats, cand_so=cand_so))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=2400, volumes={"/kernel": builds, "/results": results})
def eval_clips(clips: dict, save_dir: str = "eval", cand_so: str = "") -> str:
    import sys
    sys.path.insert(0, "/root")
    import quant_eval

    return json.dumps(quant_eval.eval_clips(clips, save_dir=save_dir, cand_so=cand_so or None))


@app.local_entrypoint()
def eval_clips_main(clips_dir: str, save_dir: str = "eval", cand_so: str = ""):
    d = Path(clips_dir)
    clips = {p.stem: p.read_bytes() for p in sorted(d.glob("*.wav"))}
    print(eval_clips.remote(clips, save_dir=save_dir, cand_so=cand_so))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=2400, volumes={"/kernel": builds, "/results": results})
def pipeline_eval(audio_raw: bytes, suffix: str = ".wav", save_dir: str = "pipeline", cand_so: str = "") -> str:
    import sys
    sys.path.insert(0, "/root")
    import quant_eval

    return json.dumps(quant_eval.pipeline_eval(audio_raw, suffix=suffix, save_dir=save_dir,
                                               cand_so=cand_so or None))


@app.local_entrypoint()
def pipeline_eval_main(audio: str, save_dir: str = "pipeline", cand_so: str = ""):
    p = Path(audio)
    print(pipeline_eval.remote(p.read_bytes(), suffix=p.suffix, save_dir=save_dir, cand_so=cand_so))
