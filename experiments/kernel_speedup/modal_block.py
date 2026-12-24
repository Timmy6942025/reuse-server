#!/usr/bin/env python3
"""Modal app for profiling/benchmarking the non-scan ops of the Mamba blocks.

    modal run experiments/kernel_speedup/modal_block.py::profile_main --wav speech30.wav
    modal run experiments/kernel_speedup/modal_block.py::verify_main --wav speech30.wav

Uses the production image (prebuilt wheels) and mounts the `reuse-kernel-builds`
volume at /kernel so the shipped patched scan and fused LayerNorm extensions
are active, matching the deployed path.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-block-bench")
kernels = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)


def _weights() -> Path:
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    return Path("/root/weights")


_WEIGHTS = _weights()
TORCH_VERSION = "2.5.1"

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
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "bench_block.py", remote_path="/root/bench_block.py")
)


def _run(fn_name: str, wav_raw: bytes, **kw) -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(getattr(bench_block, fn_name)(wav_raw, **kw))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def profile(wav_raw: bytes) -> str:
    return _run("profile", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def verify(wav_raw: bytes, repeats: int = 4) -> str:
    return _run("verify_mamba_pre", wav_raw, repeats=repeats)


def _entry(fn, wav: str, **kw):
    raw = Path(wav).read_bytes()
    print(fn.remote(raw, **kw))


@app.local_entrypoint()
def profile_main(wav: str = ""):
    _entry(profile, wav)


@app.local_entrypoint()
def verify_main(wav: str = "", repeats: int = 4):
    _entry(verify, wav, repeats=repeats)
