#!/usr/bin/env python3
"""Modal app for the cuDNN determinism measurements (REUS-75).

    python -m modal run experiments/determinism/modal_determinism.py::window_main
    python -m modal run experiments/determinism/modal_determinism.py::pipeline_main
    python -m modal run experiments/determinism/modal_determinism.py::cross_main --benchmark 0 --tag n1

Uses the same GPU image as the production app (prebuilt mamba_ssm wheel, ship
kernels mounted at /kernel/ship) and the same weights. Each `modal run`
invocation for `cross_main` is a fresh container.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-determinism")
builds = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)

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
    .add_local_file(HERE / "det_bench.py", remote_path="/root/det_bench.py")
)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds})
def window(clips: dict[str, bytes], repeats: int = 7) -> str:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return json.dumps(det_bench.window_bench(clips, repeats=repeats))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds})
def pipeline(clips: dict[str, bytes], rounds: int = 2) -> str:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return json.dumps(det_bench.pipeline_bench(clips, rounds=rounds))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds})
def window_fresh_fn(clips: dict[str, bytes], benchmark: bool, repeats: int = 7) -> str:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return json.dumps(det_bench.window_fresh(clips, benchmark=benchmark, repeats=repeats))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds})
def pipeline_fresh_fn(clips: dict[str, bytes], benchmark: bool, rounds: int = 2) -> str:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return json.dumps(det_bench.pipeline_fresh(clips, benchmark=benchmark, rounds=rounds))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800,
              volumes={"/kernel": builds})
def modes(clips: dict[str, bytes], repeats: int = 5) -> str:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return json.dumps(det_bench.modes_bench(clips, repeats=repeats))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900,
              volumes={"/kernel": builds})
def cross(clips: dict[str, bytes], benchmark: bool) -> dict:
    import sys

    sys.path.insert(0, "/root")
    import det_bench

    return det_bench.cross_container(clips, benchmark=benchmark)


WORK = Path(os.environ.get("REUSE_DET_WORK", Path.home() / ".cache" / "reuse" / "determinism"))
CLIP_DIR = Path(os.environ.get("REUSE_DET_CLIPS", Path.home() / ".cache" / "reuse" / "determinism-clips"))


def _load_clips(names: list[str]) -> dict[str, bytes]:
    return {n: (CLIP_DIR / n).read_bytes() for n in names}


@app.local_entrypoint()
def window_main(clips: str = "clean30.wav,clipped30.wav,reverb30.wav",
                repeats: int = 7, tag: str = "window"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = window.remote(_load_clips(names), repeats)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def pipeline_main(clips: str = "long600.wav,clipped30.wav",
                  rounds: int = 2, tag: str = "pipeline"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = pipeline.remote(_load_clips(names), rounds)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def window_fresh_main(clips: str = "clean30.wav,clipped30.wav,reverb30.wav",
                      benchmark: str = "0", repeats: int = 7, tag: str = "wf0"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = window_fresh_fn.remote(_load_clips(names), benchmark == "1", repeats)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def pipeline_fresh_main(clips: str = "long600.wav",
                        benchmark: str = "0", rounds: int = 2, tag: str = "pf0"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = pipeline_fresh_fn.remote(_load_clips(names), benchmark == "1", rounds)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def modes_main(clips: str = "clipped30.wav,reverb30.wav,eval-speech-mono.wav,eval-wideband-stereo.wav",
               repeats: int = 5, tag: str = "modes"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = modes.remote(_load_clips(names), repeats)
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / f"{tag}.json").write_text(res)
    print(res)


@app.local_entrypoint()
def cross_main(clips: str = "clipped30.wav,reverb30.wav",
               benchmark: str = "0", tag: str = "n1"):
    names = [c.strip() for c in clips.split(",") if c.strip()]
    res = cross.remote(_load_clips(names), benchmark == "1")
    out_dir = WORK / "cross" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, entry in res["clips"].items():
        for key, data in entry.items():
            (out_dir / f"{name}.{key}").write_bytes(data)
    (out_dir / "meta.json").write_text(json.dumps({"benchmark": res["benchmark"], "clips": names}))
    print(f"wrote {out_dir}")
