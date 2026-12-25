#!/usr/bin/env python3
"""Modal app for building and verifying the ssm_alt channel-last loop scan.

    python -m modal run experiments/ssm_alt/modal_build.py::build_alt_main
    python -m modal run experiments/ssm_alt/modal_build.py::verify_alt_main

Builds `reuse_ssm_alt.so` (mamba_pre_cl + fwd_dt_cl) into the
`reuse-kernel-builds` volume under /ssmalt, then verifies on L40S that
conv_out/z/x_dbl/scan match the shipped kernels and times both.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-ssm-alt-build")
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

BUILD_IMAGE = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ninja-build")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ninja", "packaging", "setuptools", "wheel")
    .add_local_file(HERE / "ssm_alt_pre.cu", remote_path="/root/ssm_alt_pre.cu")
    .add_local_file(HERE / "ssm_alt_scan.cu", remote_path="/root/ssm_alt_scan.cu")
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
    .pip_install("transformers==4.44.2", "fastapi", "python-multipart")
    .run_commands('python -c "import causal_conv1d, mamba_ssm; print(\'mamba ok\', mamba_ssm.__version__)"')
    .add_local_file(_WEIGHTS / "model.safetensors", remote_path="/root/weights/model.safetensors", copy=True)
    .add_local_file(_WEIGHTS / "config.json", remote_path="/root/weights/config.json", copy=True)
    .add_local_python_source("reuse_core")
    .add_local_file(ROOT / "pipeline.py", remote_path="/root/pipeline.py")
    .add_local_file(ROOT / "server_cuda.py", remote_path="/root/server_cuda.py")
    .add_local_file(HERE / "prototype.py", remote_path="/root/prototype.py")
)


@app.function(image=BUILD_IMAGE, cpu=8, timeout=3600, volumes={"/builds": builds})
def build_alt() -> str:
    import shutil
    import subprocess
    import time

    import torch
    from torch.utils.cpp_extension import load

    work = Path("/tmp/altbuild")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"
    os.environ.setdefault("MAX_JOBS", str(os.cpu_count() or 4))
    if Path("/usr/local/cuda/bin/nvcc").exists():
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    base_flags = [
        "-O3", "-std=c++17",
        "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        "--ptxas-options=-v", "-lineinfo", "--threads", "2",
    ]
    t0 = time.time()
    # mamba_pre_cl must match the shipped reuse_fused_ln.so build (no
    # --use_fast_math: precise expf/div in the silu); fwd_dt_cl must match the
    # shipped scan extension build (--use_fast_math: fast exp2f/logf).
    built = []
    for name, src, fast in (("reuse_ssm_alt_pre", "/root/ssm_alt_pre.cu", False),
                            ("reuse_ssm_alt_scan", "/root/ssm_alt_scan.cu", True)):
        bdir = work / name
        bdir.mkdir(parents=True)
        flags = list(base_flags) + (["--use_fast_math"] if fast else [])
        load(name=name, sources=[src], extra_cflags=["-O3", "-std=c++17"],
             extra_cuda_cflags=flags, build_directory=str(bdir), verbose=True, with_cuda=True)
        so = bdir / f"{name}.so"
        if not so.is_file():
            raise SystemExit(f"build produced no {so}")
        built.append((so, name))
    dst = Path("/builds/ssmalt")
    dst.mkdir(parents=True, exist_ok=True)
    for so, name in built:
        shutil.copy2(so, dst / so.name)
    builds.commit()
    return f"built {', '.join(f'{so.name} ({so.stat().st_size / 1e6:.2f} MB)' for so, _ in built)} in {time.time() - t0:.0f}s"


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def verify_alt() -> str:
    import importlib.util
    import time

    import torch

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    ship_scan = load("selective_scan_cuda_patched", "/kernel/ship/selective_scan_cuda_patched.so")
    ship_ln = load("reuse_fused_ln", "/kernel/ship/reuse_fused_ln.so")
    alt_pre = load("reuse_ssm_alt_pre", "/kernel/ssmalt/reuse_ssm_alt_pre.so")
    alt_scan = load("reuse_ssm_alt_scan", "/kernel/ssmalt/reuse_ssm_alt_scan.so")
    out = {}
    D, N, R = 256, 16, 4
    for (B, L) in [(481, 1536), (1501, 512), (481, 1501), (1501, 481), (4, 512), (4, 1536)]:
        g = torch.Generator(device="cuda").manual_seed(5)
        x = torch.randn(B, L, 64, device="cuda", dtype=torch.bfloat16, generator=g)
        in_w = torch.randn(512, 64, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
        conv_w = torch.randn(D, 4, device="cuda", generator=g) * 0.1
        conv_b = torch.randn(D, device="cuda", generator=g) * 0.1
        xp_w = torch.randn(36, D, device="cuda", dtype=torch.bfloat16, generator=g) * 0.05
        # mamba_pre comparison
        c0, z0, xd0 = ship_ln.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L)
        c1, z1, xd1 = alt_pre.mamba_pre_cl(x, in_w, conv_w, conv_b, xp_w, B, L)
        rec = {
            "pre_conv_max_abs": float((c1.float() - c0.transpose(1, 2).float()).abs().max()),
            "pre_z_max_abs": float((z1.float() - z0.transpose(1, 2).float()).abs().max()),
            "pre_xdbl_max_abs": float((xd1.float() - xd0.transpose(1, 2).float()).abs().max()),
        }
        # scan comparison on the same channel-last inputs
        dt_w = torch.randn(D, 4, device="cuda", dtype=torch.bfloat16, generator=g)
        A = -torch.exp(torch.randn(D, N, device="cuda", generator=g) * 0.1)
        Dv = torch.randn(D, device="cuda", generator=g)
        db = torch.randn(D, device="cuda", generator=g) * 0.1
        o_ship = ship_scan.fwd_dt(c0, xd0[:, :4], dt_w, A, xd0[:, 4:20].unsqueeze(1),
                                  xd0[:, 20:36].unsqueeze(1), Dv, z0, db, True)[0]
        o_alt = alt_scan.fwd_dt_cl(c1, xd1, dt_w, A, Dv, z1, db, True)
        d = (o_alt.float() - o_ship.transpose(1, 2).float()).abs()
        rec["scan_max_abs"] = float(d.max())
        rec["scan_mean_abs"] = float(d.mean())
        rec["scan_rel"] = float(d.max() / o_ship.float().abs().max().clamp_min(1e-6))

        def t(fn, iters=6):
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return round(s.elapsed_time(e) / iters, 3)

        rec["pre_ship_ms"] = t(lambda: ship_ln.mamba_pre(x, in_w, conv_w, conv_b, xp_w, B, L))
        rec["pre_cl_ms"] = t(lambda: alt_pre.mamba_pre_cl(x, in_w, conv_w, conv_b, xp_w, B, L))
        rec["scan_ship_ms"] = t(lambda: ship_scan.fwd_dt(c0, xd0[:, :4], dt_w, A, xd0[:, 4:20].unsqueeze(1),
                                                         xd0[:, 20:36].unsqueeze(1), Dv, z0, db, True))
        rec["scan_cl_ms"] = t(lambda: alt_scan.fwd_dt_cl(c1, xd1, dt_w, A, Dv, z1, db, True))
        out[f"B{B}_L{L}"] = rec
        print(f"[alt] B{B}_L{L}: {rec}", flush=True)
        del x, in_w, conv_w, conv_b, xp_w, c0, z0, xd0, c1, z1, xd1, o_ship, o_alt
        torch.cuda.empty_cache()
    return json.dumps(out)


@app.local_entrypoint()
def build_alt_main():
    print(build_alt.remote())


@app.local_entrypoint()
def verify_alt_main():
    print(verify_alt.remote())

