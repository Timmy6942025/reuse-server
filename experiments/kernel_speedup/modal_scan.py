#!/usr/bin/env python3
"""Modal app for profiling and tuning the patched selective scan kernel.

    modal run experiments/kernel_speedup/modal_scan.py::build_main --variants s16,s8
    modal run experiments/kernel_speedup/modal_scan.py::profile_main --wav speech30.wav
    modal run experiments/kernel_speedup/modal_scan.py::bench_main --variants s16,s8 --shapes time_481x1501,freq_1501x512
    modal run experiments/kernel_speedup/modal_scan.py::window_main --so /builds/ship/selective_scan_cuda_patched.so --wav speech30.wav

Ephemeral GPU runs only (no deploy).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-scan-tuning")
builds = modal.Volume.from_name("reuse-kernel-builds", create_if_missing=True)

TORCH_VERSION = "2.5.1"


def _weights() -> Path:
    cache = Path(os.environ.get("REUSE_CACHE") or Path.home() / ".cache" / "reuse") / "weights"
    for wd in (ROOT / "weights", cache):
        if (wd / "model.safetensors").exists() and (wd / "config.json").exists():
            return wd
    return Path("/root/weights")


_WEIGHTS = _weights()

BUILD_IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ninja-build")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ninja", "packaging", "setuptools", "wheel")
    .add_local_file(HERE / "patch_mamba.py", remote_path="/root/patch_mamba.py")
    .add_local_file(HERE / "selective_scan_fwd_warp.cuh", remote_path="/root/selective_scan_fwd_warp.cuh")
    .add_local_file(HERE / "build_ext.py", remote_path="/root/build_ext.py")
)

GPU_IMAGE = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy<2", "safetensors", "huggingface_hub", "packaging", "setuptools")
    .pip_install(
        "https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.6.0/causal_conv1d-1.6.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
        "https://github.com/state-spaces/mamba/releases/download/v2.3.0/mamba_ssm-2.3.0%2Bcu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl",
    )
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart", "pytest")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .pip_install("yt-dlp")
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "bench_scan.py", remote_path="/root/bench_scan.py")
)


@app.function(image=BUILD_IMAGE, cpu=8, timeout=3600, volumes={"/kernel": builds})
def build_one(variant: str, full: bool = False, name: str = "") -> str:
    import subprocess

    cmd = [sys.executable, "/root/build_ext.py", variant, "/kernel"]
    if full:
        cmd.append("--full")
    if name:
        cmd += ["--name", name]
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = r.stdout + r.stderr
    keep = [ln for ln in log.splitlines()
            if "registers" in ln or "spill" in ln or "Compiling entry function" in ln
            or ln.startswith("[build]") or "error" in ln.lower()]
    builds.commit()
    out = f"=== {variant} rc={r.returncode} ===\n" + "\n".join(keep[-400:])
    if r.returncode != 0:
        out += "\n" + log[-4000:]
    return out


@app.local_entrypoint()
def build_main(variants: str = "", full: bool = False, name: str = ""):
    vs = [v for v in variants.split(",") if v]
    calls = [(v, build_one.spawn(v, full=full, name=name)) for v in vs]
    for v, h in calls:
        print(h.get(), flush=True)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def profile(wav_raw: bytes, so_path: str = "", runs: int = 2) -> str:
    sys.path.insert(0, "/root")
    import bench_scan

    return json.dumps(bench_scan.window_profile(wav_raw, so_path=so_path, runs=runs))


@app.local_entrypoint()
def profile_main(wav: str = "", so_path: str = "", runs: int = 2):
    raw = Path(wav).read_bytes()
    print(profile.remote(raw, so_path=so_path, runs=runs))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def scan_bench(variants: list[str], shapes: str, repeats: int = 3, iters: int = 8,
               do_check: bool = True, do_fp32: bool = False, base_path: str = "") -> str:
    sys.path.insert(0, "/root")
    import bench_scan

    return json.dumps(bench_scan.scan_bench(variants, shapes.split(","), repeats=repeats,
                                            iters=iters, do_check=do_check, do_fp32=do_fp32,
                                            build_root="/kernel", base_path=base_path))


@app.local_entrypoint()
def bench_main(variants: str = "", shapes: str = "time_483x1536,freq_1501x512",
               repeats: int = 3, iters: int = 8, do_check: bool = True, do_fp32: bool = False,
               base_path: str = ""):
    print(scan_bench.remote(variants.split(","), shapes, repeats=repeats, iters=iters,
                            do_check=do_check, do_fp32=do_fp32, base_path=base_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def window_run(wav_raw: bytes, so_path: str = "", runs: int = 2, fp32_ref: bool = True) -> str:
    """One fresh-process window run: timing, scan calls, quality vs fp32."""
    sys.path.insert(0, "/root")
    import torch

    import bench_scan

    out = bench_scan.window_profile(wav_raw, so_path=so_path, runs=runs)
    if fp32_ref:
        import os

        from server_cuda import CudaEnhancer

        wav = bench_scan.decode_wav(wav_raw)
        if so_path:
            os.environ["REUSE_SCAN_SO"] = so_path
        enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
        y = enh(wav, 48000)
        del enh
        torch.cuda.empty_cache()
        ref_enh = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
        y_ref = ref_enh(wav, 48000)
        del ref_enh
        torch.cuda.empty_cache()
        import numpy as np

        y = np.asarray(y, dtype=np.float32)
        y_ref = np.asarray(y_ref, dtype=np.float32)
        out["si_sdr_vs_fp32"] = round(bench_scan.si_sdr(y, y_ref), 2)
        out["max_abs_vs_fp32"] = float(np.abs(y - y_ref).max())
    return json.dumps(out)


@app.local_entrypoint()
def window_main(wav: str = "", so_path: str = "", runs: int = 2, fp32_ref: bool = True):
    raw = Path(wav).read_bytes()
    print(window_run.remote(raw, so_path=so_path, runs=runs, fp32_ref=fp32_ref))


@app.function(image=BUILD_IMAGE, cpu=1, timeout=120, volumes={"/kernel": builds})
def ls_builds(sub: str = "") -> str:
    import subprocess

    root = Path("/kernel") / sub
    r = subprocess.run(["ls", "-la", str(root) + "/"], capture_output=True, text=True)
    return r.stdout + r.stderr


@app.local_entrypoint()
def ls_main(sub: str = ""):
    print(ls_builds.remote(sub))


@app.function(image=BUILD_IMAGE, cpu=1, timeout=120, volumes={"/kernel": builds})
def copy_in_volume(src: str, dst: str) -> str:
    import shutil

    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    builds.commit()
    return f"copied {src} -> {dst} ({Path(dst).stat().st_size} bytes)"


@app.local_entrypoint()
def copy_main(src: str, dst: str):
    print(copy_in_volume.remote(src, dst))


@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def sass_count(so_path: str, needle: str = "Li16ELb1ELb1ELb1ELb1EN3c108BFloat16EfLb1E") -> str:
    import collections
    import re
    import subprocess

    r = subprocess.run(["cuobjdump", "-sass", so_path], capture_output=True, text=True)
    lines = r.stdout.splitlines()
    out = []
    start = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("Function :") and "warp_kernel" in ln and needle in ln:
            start = i
            break
    if start is None:
        return f"kernel not found in {so_path}"
    body = []
    for ln in lines[start + 1:]:
        if ln.strip().startswith("Function :"):
            break
        body.append(ln)
    ops = collections.Counter()
    for ln in body:
        m = re.search(r"/\*[0-9a-f]+\*/\s+@?!?P?\d?\s*([A-Z0-9_.]+)", ln)
        if m:
            ops[m.group(1).split(".")[0]] += 1
    total = sum(ops.values())
    top = ", ".join(f"{k}:{v}" for k, v in ops.most_common(20))
    return f"{so_path}: {lines[start].strip()}\n  total {total} instr; {top}"


@app.local_entrypoint()
def sass_main(so_path: str, needle: str = "Li16ELb1ELb1ELb1ELb1EN3c108BFloat16EfLb1E"):
    print(sass_count.remote(so_path, needle))
