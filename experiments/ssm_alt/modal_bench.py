#!/usr/bin/env python3
"""Modal app for benchmarking the alternative SSM scan-path prototypes.

    python -m modal run experiments/ssm_alt/modal_bench.py::windows_main --modes cl
    python -m modal run experiments/ssm_alt/modal_bench.py::e2e_main --modes cl

Uses the same GPU image as the production app (prebuilt mamba_ssm wheel, ship
kernels mounted at /kernel/ship) and the same weights. Outputs (listening WAVs,
FLACs, JSON) are written to the `reuse-ssm-alt` volume at /out.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-ssm-alt-bench")
builds = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)
out_vol = modal.Volume.from_name("reuse-ssm-alt", create_if_missing=True)

CUDA_VERSION = "12.4.1"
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
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "prototype.py", remote_path="/root/prototype.py")
    .add_local_file(HERE / "bench_ssm_alt.py", remote_path="/root/bench_ssm_alt.py")
)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds, "/out": out_vol})
def windows(clips: dict[str, bytes], modes: list[str], repeats: int = 5, tag: str = "windows") -> str:
    import sys

    sys.path.insert(0, "/root")
    import bench_ssm_alt

    res = bench_ssm_alt.bench_windows(clips, modes, repeats=repeats, out_dir=f"/out/{tag}")
    out_vol.commit()
    return json.dumps(res)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=3600,
              volumes={"/kernel": builds, "/out": out_vol})
def e2e(clips: dict[str, bytes], modes: list[str]) -> str:
    import sys

    sys.path.insert(0, "/root")
    import bench_ssm_alt

    res = bench_ssm_alt.bench_e2e(clips, modes)
    out_vol.commit()
    return json.dumps(res)


WORK = Path(os.environ.get("REUSE_SSM_ALT_WORK", Path.home() / ".capy" / "work" / "ssm-alt"))
CLIP_DIR = Path(os.environ.get("REUSE_SSM_ALT_CLIPS", WORK / "clips"))


def _load_clips(names: list[str]) -> dict[str, bytes]:
    return {n: (CLIP_DIR / n).read_bytes() for n in names}


@app.local_entrypoint()
def windows_main(modes: str = "cl", repeats: int = 5,
                 clips: str = "clean30.wav,noisy30.wav,reverb30.wav,clipped30.wav,codec30.wav,eval-speech-mono.wav,eval-wideband-stereo.wav",
                 tag: str = "windows"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = windows.remote(_load_clips(names), [m.strip() for m in modes.split(",") if m.strip()], repeats, tag)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def e2e_main(modes: str = "cl",
             clips: str = "clean30.wav,long600.wav", tag: str = "e2e"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = e2e.remote(_load_clips(names), [m.strip() for m in modes.split(",") if m.strip()])
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)
