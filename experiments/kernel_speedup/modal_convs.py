#!/usr/bin/env python3
"""Modal app for profiling/benchmarking the non-scan stages (encoder/decoders).

    modal run experiments/kernel_speedup/modal_convs.py::profile_main --wav speech30.wav
    modal run experiments/kernel_speedup/modal_convs.py::ab_main --wav speech30.wav
    modal run experiments/kernel_speedup/modal_convs.py::compile_main --wav speech30.wav

Uses the production image (prebuilt wheels) and mounts the `reuse-kernel-builds`
volume at /kernel so the shipped patched scan and fused LayerNorm extensions
are active, matching the deployed path. The Inductor/Triton caches live on the
same volume (`/kernel/inductor`, `/kernel/triton`) for the compile warmup test.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/kernel/inductor")
os.environ.setdefault("TRITON_CACHE_DIR", "/kernel/triton")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-conv-bench")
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
    .add_local_file(HERE / "bench_convs.py", remote_path="/root/bench_convs.py")
)


def _run(fn_name: str, wav_raw: bytes, **kw) -> str:
    sys.path.insert(0, "/root")
    import bench_convs

    return json.dumps(getattr(bench_convs, fn_name)(wav_raw, **kw))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def profile(wav_raw: bytes) -> str:
    return _run("profile", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def stages(wav_raw: bytes) -> str:
    return _run("stages", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def ab(wav_raw: bytes) -> str:
    return _run("ab", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def compile_bench(wav_raw: bytes) -> str:
    return _run("compile_bench", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def explain(wav_raw: bytes) -> str:
    return _run("explain_breaks", wav_raw)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": kernels})
def cache(wav_raw: bytes, mode: str = "dyn") -> str:
    res = _run("cache_test", wav_raw, mode=mode)
    kernels.commit()
    return res


def _entry(fn, wav: str, **kw):
    raw = Path(wav).read_bytes()
    print(fn.remote(raw, **kw))


@app.local_entrypoint()
def profile_main(wav: str = ""):
    _entry(profile, wav)


@app.local_entrypoint()
def stages_main(wav: str = ""):
    _entry(stages, wav)


@app.local_entrypoint()
def ab_main(wav: str = ""):
    _entry(ab, wav)


@app.local_entrypoint()
def compile_main(wav: str = ""):
    _entry(compile_bench, wav)


@app.local_entrypoint()
def explain_main(wav: str = ""):
    _entry(explain, wav)


@app.local_entrypoint()
def cache_main(wav: str = "", mode: str = "dyn"):
    _entry(cache, wav, mode=mode)
