#!/usr/bin/env python3
"""Modal app for building and benchmarking patched mamba_ssm scan kernels.

    modal run experiments/kernel_speedup/modal_kernel.py::build_main --variants stock,grid
    modal run experiments/kernel_speedup/modal_kernel.py::bench_main --variants stock,grid --wav speech30.wav

`build` runs on a CPU container in a CUDA devel image (nvcc) and writes each
variant's extension to the `reuse-kernel-builds` volume; `bench` runs on an
L40S with the same image as the production app (prebuilt wheels) and loads the
patched extensions side by side with the stock one.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] if len(HERE.parents) >= 2 else HERE

app = modal.App("reuse-kernel-bench")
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
    # the prebuilt wheel was compiled with CUDA 12.9; match it so the rebuilt
    # stock kernel is a fair baseline (12.4.1 was ~20% slower on the freq scan)
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ninja-build")
    .pip_install("torch==" + TORCH_VERSION, index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("ninja", "packaging", "setuptools", "wheel")
    .add_local_file(HERE / "patch_mamba.py", remote_path="/root/patch_mamba.py")
    .add_local_file(HERE / "selective_scan_fwd_warp.cuh", remote_path="/root/selective_scan_fwd_warp.cuh")
    .add_local_file(HERE / "build_ext.py", remote_path="/root/build_ext.py")
    .add_local_file(HERE / "fused_ln.cu", remote_path="/root/fused_ln.cu")
    .add_local_file(HERE / "build_fused.py", remote_path="/root/build_fused.py")
    .add_local_file(HERE / "fused_conv.cu", remote_path="/root/fused_conv.cu")
    .add_local_file(HERE / "build_conv.py", remote_path="/root/build_conv.py")
)

# same base as modal_app.py's production image (prebuilt wheels, torch cu124)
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
    .add_local_file(HERE / "bench_kernel.py", remote_path="/root/bench_kernel.py")
    .add_local_file(HERE / "bench_conv_fusion.py", remote_path="/root/bench_conv_fusion.py")
    .add_local_file(HERE / "bench_post.py", remote_path="/root/bench_post.py")
    .add_local_file(HERE / "bench_block.py", remote_path="/root/bench_block.py")
    .add_local_dir(ROOT / "tests", remote_path="/root/tests")
)


@app.function(image=BUILD_IMAGE, cpu=8, timeout=3600, volumes={"/builds": builds})
def build(variants: list[str], full: bool = False, name: str = "") -> str:
    import subprocess

    out = []
    for v in variants:
        cmd = [sys.executable, "/root/build_ext.py", v, "/builds"]
        if full:
            cmd.append("--full")
        if name:
            cmd += ["--name", name]
        r = subprocess.run(cmd, capture_output=True, text=True)
        log = r.stdout + r.stderr
        keep = [ln for ln in log.splitlines()
                if "registers" in ln or "spill" in ln or "Compiling entry function" in ln
                or ln.startswith("[build]") or "error" in ln.lower()]
        out.append(f"=== {v} rc={r.returncode} ===\n" + "\n".join(keep[-400:]))
        if r.returncode != 0:
            out.append(log[-5000:])
            break
    builds.commit()
    return "\n".join(out)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/builds": builds})
def bench(variants: list[str], wav_raw: bytes, repeats: int = 3, scan_iters: int = 8) -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    res = bench_kernel.run(variants, wav_raw, repeats=repeats, scan_iters=scan_iters)
    return json.dumps(res)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=180, volumes={"/builds": builds})
def smoke(variants: list[str]) -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    return json.dumps(bench_kernel.smoke(variants))


@app.local_entrypoint()
def smoke_main(variants: str = "stock"):
    print(smoke.remote(variants.split(",")))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=180, volumes={"/builds": builds})
def debug(variant: str = "w4i16") -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    return json.dumps(bench_kernel.debug_warp(variant))


@app.local_entrypoint()
def debug_main(variant: str = "w4i16"):
    print(debug.remote(variant))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/builds": builds})
def scan_bench(variants: list[str], repeats: int = 3, scan_iters: int = 8) -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    return json.dumps(bench_kernel.scan_only(variants, repeats=repeats, scan_iters=scan_iters))


@app.local_entrypoint()
def scan_main(variants: str = "stock", repeats: int = 3, scan_iters: int = 8):
    print(scan_bench.remote(variants.split(","), repeats=repeats, scan_iters=scan_iters))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def verify_ship(wav_raw: bytes) -> str:
    """End-to-end check of the shipped path: patched .so + pad_mode=3.

    Builds the shipped enhancer first, then the baseline with REUSE_SCAN_SO
    pointed at a missing file, so it exercises the fallback (stock kernel,
    pad_mode 3 -> 1, stock extension restored) and gives the current-production
    timing; then compares time and SI-SDR against the fp32 reference and the
    padded vs unpadded bf16 outputs.
    """
    sys.path.insert(0, "/root")
    import statistics
    import time

    import numpy as np
    import torch

    import bench_kernel
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    out: dict = {}

    def timed(enh, n=2):
        enh(wav, 48000)  # full-length warmup: cuDNN autotune + allocator
        torch.cuda.synchronize()
        ts, y = [], None
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.time()
            y = enh(wav, 48000)
            torch.cuda.synchronize()
            ts.append(round(time.time() - t0, 3))
        return ts, y

    ship = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out["ship_patched"] = ship.patched_scan
    out["ship_pad_mode"] = ship.pad_mode
    t_ship, y_ship = timed(ship)
    del ship
    torch.cuda.empty_cache()

    os.environ["REUSE_SCAN_SO"] = "/nonexistent/selective_scan_cuda.so"
    base = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out["fallback_patched"] = base.patched_scan
    out["fallback_pad_mode"] = base.pad_mode
    t_stock, y_stock = timed(base)
    del base
    torch.cuda.empty_cache()

    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, 48000)
    del fp32
    torch.cuda.empty_cache()

    del os.environ["REUSE_SCAN_SO"]
    pad0 = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=0)
    out["pad0_patched"] = pad0.patched_scan
    t_pad0, y_pad0 = timed(pad0)
    del pad0
    torch.cuda.empty_cache()

    out["stock_s"] = t_stock
    out["ship_s"] = t_ship
    out["pad0_s"] = t_pad0
    out["speedup"] = round(statistics.median(t_stock) / statistics.median(t_ship), 3)
    out["pad3_vs_pad0"] = round(statistics.median(t_pad0) / statistics.median(t_ship), 3)
    out["si_sdr_stock_vs_fp32"] = round(bench_kernel.si_sdr(y_stock, y_fp32), 2)
    out["si_sdr_ship_vs_fp32"] = round(bench_kernel.si_sdr(y_ship, y_fp32), 2)
    out["si_sdr_ship_vs_stock"] = round(bench_kernel.si_sdr(y_ship, y_stock), 2)
    out["max_abs_ship_vs_stock"] = float(np.abs(y_ship - y_stock).max())
    out["si_sdr_ship_vs_pad0"] = round(bench_kernel.si_sdr(y_ship, y_pad0), 2)
    out["max_abs_ship_vs_pad0"] = float(np.abs(y_ship - y_pad0).max())
    return json.dumps(out)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def verify_bwd() -> str:
    """Check the shipped extension's forward+backward at long sequence lengths."""
    sys.path.insert(0, "/root")
    import importlib.util

    import torch
    from mamba_ssm.ops import selective_scan_interface as ssi

    stock = ssi.selective_scan_cuda
    spec = importlib.util.spec_from_file_location(
        "selective_scan_cuda_patched", "/kernel/ship/selective_scan_cuda_patched.so")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for (B, D, L, N) in [(1, 8, 1501, 16), (1, 8, 1536, 16), (1, 8, 481, 16), (1, 8, 512, 16),
                         (1, 8, 300, 16), (1, 8, 100, 16), (1, 6, 1501, 16), (1, 6, 300, 16)]:
        torch.manual_seed(0)
        dtype = torch.bfloat16
        u = torch.randn(B, D, L, device="cuda", dtype=dtype)
        delta = torch.randn(B, D, L, device="cuda", dtype=dtype) * 0.5
        A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
        Bm = torch.randn(B, 1, N, L, device="cuda", dtype=dtype)
        Cm = torch.randn(B, 1, N, L, device="cuda", dtype=dtype)
        Dv = torch.zeros(D, device="cuda")
        db = torch.zeros(D, device="cuda")
        dout = torch.randn(B, D, L, device="cuda", dtype=dtype)
        o, x = mod.fwd(u, delta, A, Bm, Cm, Dv, None, db, True)
        grads = mod.bwd(u, delta, A, Bm, Cm, Dv, None, db, dout, x, None, None, True, False)
        ro, rx = stock.fwd(u, delta, A, Bm, Cm, Dv, None, db, True)
        rgrads = stock.bwd(u, delta, A, Bm, Cm, Dv, None, db, dout, rx, None, None, True, False)
        torch.cuda.synchronize()
        key = f"B{B}_D{D}_L{L}_N{N}"
        rec = {
            "fwd_max_abs": float((o.float() - ro.float()).abs().max()),
            "x_shape": list(x.shape),
            "x_stock_shape": list(rx.shape),
        }
        for name, g, rg in zip(("du", "ddelta", "dA", "dB", "dC", "dD", "ddelta_bias"),
                               grads[:7], rgrads[:7]):
            if g is None or rg is None:
                continue
            rec[name] = float((g.float() - rg.float()).abs().max())
        out[key] = rec
        print(f"[bwd] {key}: {rec}", flush=True)
        del u, delta, A, Bm, Cm, Dv, db, dout, o, x, ro, rx, grads, rgrads
        torch.cuda.empty_cache()
    return json.dumps(out)


@app.local_entrypoint()
def bwd_main():
    print(verify_bwd.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def verify_fwd_dt() -> str:
    """Direct numeric check: shipped fwd_dt vs the patched and stock fwd scan."""
    sys.path.insert(0, "/root")
    import importlib.util

    import torch
    from mamba_ssm.ops import selective_scan_interface as ssi

    stock = ssi.selective_scan_cuda
    spec = importlib.util.spec_from_file_location(
        "selective_scan_cuda_patched", "/kernel/ship/selective_scan_cuda_patched.so")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = {}
    for (B, D, L, N, R) in [(1, 256, 481, 16, 4), (1, 256, 512, 16, 4),
                            (2, 256, 1501, 16, 4), (2, 256, 1536, 16, 4)]:
        torch.manual_seed(0)
        dtype = torch.bfloat16
        x = torch.randn(B, D, L, device="cuda", dtype=dtype)
        xp_w = (torch.randn(R + 2 * N, D, device="cuda") * 0.1).to(dtype)
        dt_w = (torch.randn(D, R, device="cuda") * 0.1).to(dtype)
        A = -torch.exp(torch.randn(D, N, device="cuda") * 0.1)
        Dv = torch.randn(D, device="cuda")
        db = torch.randn(D, device="cuda") * 0.1
        z = torch.randn(B, D, L, device="cuda", dtype=dtype)
        x_dbl = torch.matmul(xp_w, x)
        dt_x = x_dbl[:, :R]
        Bv = x_dbl[:, R:R + N].unsqueeze(1)
        Cv = x_dbl[:, -N:].unsqueeze(1)
        o_fused = mod.fwd_dt(x, dt_x, dt_w, A, Bv, Cv, Dv, z, db, True)[0]
        delta = torch.matmul(dt_w, dt_x)
        o_patched = mod.fwd(x, delta, A, Bv.contiguous(), Cv.contiguous(), Dv, z, db, True)[-1]
        o_stock = stock.fwd(x, delta, A, Bv.contiguous(), Cv.contiguous(), Dv, z, db, True)[-1]
        rec = {}
        for tag, a, b in (("fused_vs_patched", o_fused, o_patched),
                          ("fused_vs_stock", o_fused, o_stock),
                          ("patched_vs_stock", o_patched, o_stock)):
            d = (a.float() - b.float()).abs()
            rec[tag] = {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
                        "num_diff": int((a != b).sum()), "numel": a.numel()}
        rec["shape"] = list(o_fused.shape)
        out[f"B{B}_D{D}_L{L}_N{N}"] = rec
        del x, xp_w, dt_w, A, Dv, db, z, x_dbl, dt_x, Bv, Cv, o_fused, delta, o_patched, o_stock
        torch.cuda.empty_cache()
    return json.dumps(out)


@app.local_entrypoint()
def fwd_dt_main():
    print(verify_fwd_dt.remote())


@app.function(image=BUILD_IMAGE, cpu=8, timeout=1800, volumes={"/builds": builds})
def build_fused() -> str:
    """Build the fused LayerNorm+residual extension into /builds/ship."""
    import subprocess

    r = subprocess.run([sys.executable, "/root/build_fused.py", "/builds/ship"],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    keep = [ln for ln in log.splitlines()
            if "registers" in ln or "spill" in ln or "Compiling entry function" in ln
            or ln.startswith("[build]") or "error" in ln.lower()]
    builds.commit()
    out = "\n".join(keep[-80:])
    if r.returncode != 0:
        out += "\n" + log[-4000:]
    return out


@app.function(image=BUILD_IMAGE, cpu=8, timeout=1800, volumes={"/builds": builds})
def build_post(out_dir: str = "/builds/test") -> str:
    """Build the fused LayerNorm+residual+post extension into out_dir."""
    import subprocess

    r = subprocess.run([sys.executable, "/root/build_fused.py", out_dir],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    keep = [ln for ln in log.splitlines()
            if "registers" in ln or "spill" in ln or "Compiling entry function" in ln
            or ln.startswith("[build]") or "error" in ln.lower()]
    builds.commit()
    out = "\n".join(keep[-120:])
    if r.returncode != 0:
        out += "\n" + log[-6000:]
    return out


@app.local_entrypoint()
def build_post_main(out_dir: str = "/builds/test"):
    print(build_post.remote(out_dir))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def post_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.kernel_checks(so_path))


@app.local_entrypoint()
def post_checks_main(so_path: str = "/kernel/test/reuse_fused_ln.so"):
    print(post_checks.remote(so_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def post_ab(wav_raw: bytes, repeats: int = 4, so_path: str = "/kernel/test/reuse_fused_ln.so") -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.ab(wav_raw, repeats=repeats, so_path=so_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def post_debug() -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.debug_chain())


@app.local_entrypoint()
def post_debug_main():
    print(post_debug.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def post_probe() -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_cublas_order())


@app.local_entrypoint()
def post_probe_main():
    print(post_probe.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def post_probe2() -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_cublas_layouts())


@app.local_entrypoint()
def post_probe2_main():
    print(post_probe2.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def post_debug2() -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.debug_chain_big())


@app.local_entrypoint()
def post_debug2_main():
    print(post_debug2.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=300, volumes={"/kernel": builds})
def post_probe3() -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_bias_rounding())


@app.local_entrypoint()
def post_probe3_main():
    print(post_probe3.remote())


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def post_probe4(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_mamba_pre(wav_raw))


@app.local_entrypoint()
def post_probe4_main(wav: str = ""):
    print(post_probe4.remote(Path(wav).read_bytes()))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def post_probe5(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_alloc_sensitivity(wav_raw))


@app.local_entrypoint()
def post_probe5_main(wav: str = ""):
    print(post_probe5.remote(Path(wav).read_bytes()))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def post_ab_fresh(wav_raw: bytes, runs: int = 2) -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.ab_fresh(wav_raw, runs=runs))


@app.local_entrypoint()
def post_ab_fresh_main(wav: str = "", runs: int = 2):
    print(post_ab_fresh.remote(Path(wav).read_bytes(), runs=runs))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def post_probe6(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.probe_big_dummies(wav_raw))


@app.local_entrypoint()
def post_probe6_main(wav: str = ""):
    print(post_probe6.remote(Path(wav).read_bytes()))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def post_so_compat(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_post

    return json.dumps(bench_post.so_compat(wav_raw))


@app.local_entrypoint()
def post_so_compat_main(wav: str = ""):
    print(post_so_compat.remote(Path(wav).read_bytes()))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def torch_tests(expr: str = "fused or mamba",
                so_path: str = "/kernel/ship/reuse_fused_ln.so") -> str:
    import subprocess

    env = dict(os.environ)
    env["PYTHONPATH"] = "/root"
    env["REUSE_FUSED_LN_SO"] = so_path
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_reuse_core.py", "-q",
                        "--tb=line", "-k", expr, "-p", "no:cacheprovider"],
                       cwd="/root", capture_output=True, text=True, env=env)
    return r.stdout[-4000:] + r.stderr[-2000:] + f"\nrc={r.returncode}"


@app.local_entrypoint()
def torch_tests_main(expr: str = "fused or mamba",
                     so_path: str = "/kernel/ship/reuse_fused_ln.so"):
    print(torch_tests.remote(expr, so_path=so_path))


@app.local_entrypoint()
def post_ab_main(wav: str = "", repeats: int = 4, so_path: str = "/kernel/test/reuse_fused_ln.so"):
    print(post_ab.remote(Path(wav).read_bytes(), repeats=repeats, so_path=so_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def verify_fused(wav_raw: bytes, repeats: int = 4) -> str:
    """A/B the fused LayerNorm+residual path against the stock bf16 path on L40S.

    Interleaves stock/fused runs on the shipped config (patched scan kernel +
    pad_mode=3) and on the stock wheel kernel (pad_mode=1), and scores both
    against the fp32 reference and each other.
    """
    sys.path.insert(0, "/root")
    import statistics
    import time

    import numpy as np
    import torch

    import bench_kernel
    from server_cuda import CudaEnhancer

    wav = bench_kernel.decode_wav(wav_raw)
    out: dict = {}

    def timed(enh, n=2):
        enh(wav, 48000)  # full-length warmup: cuDNN autotune + allocator
        torch.cuda.synchronize()
        ts, y = [], None
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.time()
            y = enh(wav, 48000)
            torch.cuda.synchronize()
            ts.append(round(time.time() - t0, 3))
        return ts, y

    fp32 = CudaEnhancer(weights_dir="/root/weights", amp="none", pad_mode=0)
    y_fp32 = fp32(wav, 48000)
    del fp32
    torch.cuda.empty_cache()

    # shipped config: patched scan kernel + pad_mode=3
    enh = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=3)
    out["patched_scan"] = enh.patched_scan
    out["pad_mode"] = enh.pad_mode
    out["fused_loaded"] = enh.fused_ln is not None
    fused = enh.fused_ln
    enh.fused_ln = None
    t_stock, y_stock = timed(enh)
    enh.fused_ln = fused
    t_fused, y_fused = timed(enh)
    ab = {"stock": [], "fused": []}
    ys = {}
    for r in range(repeats):
        order = [("stock", None), ("fused", fused)] if r % 2 == 0 else [("fused", fused), ("stock", None)]
        for name, f in order:
            enh.fused_ln = f
            torch.cuda.synchronize()
            t0 = time.time()
            y = enh(wav, 48000)
            torch.cuda.synchronize()
            ab[name].append(round(time.time() - t0, 3))
            ys[name] = y
    out["warmup_stock_s"] = t_stock
    out["warmup_fused_s"] = t_fused
    out["stock_s"] = ab["stock"]
    out["fused_s"] = ab["fused"]
    out["stock_median_s"] = round(statistics.median(ab["stock"]), 3)
    out["fused_median_s"] = round(statistics.median(ab["fused"]), 3)
    out["speedup"] = round(statistics.median(ab["stock"]) / statistics.median(ab["fused"]), 3)
    out["si_sdr_stock_vs_fp32"] = round(bench_kernel.si_sdr(ys["stock"], y_fp32), 2)
    out["si_sdr_fused_vs_fp32"] = round(bench_kernel.si_sdr(ys["fused"], y_fp32), 2)
    out["si_sdr_fused_vs_stock"] = round(bench_kernel.si_sdr(ys["fused"], ys["stock"]), 2)
    out["max_abs_fused_vs_stock"] = float(np.abs(ys["fused"] - ys["stock"]).max())
    del enh
    torch.cuda.empty_cache()

    # stock wheel kernel + pad_mode=1: isolate the fused gain from the scan kernel
    os.environ["REUSE_SCAN_SO"] = "/nonexistent/selective_scan_cuda.so"
    base = CudaEnhancer(weights_dir="/root/weights", amp="bf16", pad_mode=1)
    out["base_patched_scan"] = base.patched_scan
    out["base_pad_mode"] = base.pad_mode
    out["base_fused_loaded"] = base.fused_ln is not None
    bfused = base.fused_ln
    base.fused_ln = None
    t_bstock, y_bstock = timed(base)
    base.fused_ln = bfused
    t_bfused, y_bfused = timed(base)
    out["base_stock_s"] = t_bstock
    out["base_fused_s"] = t_bfused
    out["base_speedup"] = round(statistics.median(t_bstock) / statistics.median(t_bfused), 3)
    out["base_si_sdr_fused_vs_fp32"] = round(bench_kernel.si_sdr(y_bfused, y_fp32), 2)
    out["base_si_sdr_fused_vs_stock"] = round(bench_kernel.si_sdr(y_bfused, y_bstock), 2)
    out["base_max_abs_fused_vs_stock"] = float(np.abs(y_bfused - y_bstock).max())
    del base
    torch.cuda.empty_cache()

    # kernel-level check against the pure-torch reference (D=64 and generic D=8)
    import importlib.util

    from reuse_core.fused_ln import CudaFusedLN, TorchFusedLN

    spec = importlib.util.spec_from_file_location("reuse_fused_ln", "/kernel/ship/reuse_fused_ln.so")
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    cuda_ref, torch_ref = CudaFusedLN(ext), TorchFusedLN()
    checks = {}
    for D in (64, 8):
        torch.manual_seed(0)
        b, t, f, pad_t, pad_f = 2, 5, 7, 9, 8
        x = torch.randn(b, D, t, f, device="cuda", dtype=torch.bfloat16).to(memory_format=torch.channels_last)
        a, e = cuda_ref.prep_input(x, t, f, pad_t), torch_ref.prep_input(x, t, f, pad_t)
        d_prep = max(float((u.float() - v.float()).abs().max()) for u, v in zip(a, e))
        out_fw = torch.randn(b * f, pad_t, D, device="cuda", dtype=torch.bfloat16)
        out_bw = torch.randn(b * f, pad_t, D, device="cuda", dtype=torch.bfloat16)
        res = torch.randn(b * f, t, D, device="cuda", dtype=torch.float32)
        cat_c = cuda_ref.branch_add_cat(out_fw, out_bw, res, b, t, pad_t)
        cat_r = torch_ref.branch_add_cat(out_fw, out_bw, res, b, t, pad_t)
        d_cat = float((cat_c.float() - cat_r.float()).abs().max())
        out_t = torch.randn(b * f, t, D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(D, device="cuda")
        bi = torch.randn(D, device="cuda")
        yc = cuda_ref.norm_residual(out_t, res, w, bi, 1e-5, b, t, f, pad_f, True, True, True, True)
        yr = torch_ref.norm_residual(out_t, res, w, bi, 1e-5, b, t, f, pad_f, True, True, True, True)
        d_norm = [float((u.float() - v.float()).abs().max()) for u, v in zip(yc, yr)]
        pc = cuda_ref.norm_residual(out_t, res, w, bi, 1e-5, b, t, f, 0, False, False, True, False)
        pr = torch_ref.norm_residual(out_t, res, w, bi, 1e-5, b, t, f, 0, False, False, True, False)
        d_plain = float((pc[1].float() - pr[1].float()).abs().max())
        checks[f"D{D}"] = {"prep": d_prep, "cat": d_cat, "norm": d_norm, "plain": d_plain}
    out["kernel_checks"] = checks
    return json.dumps(out)


@app.function(image=BUILD_IMAGE, cpu=8, timeout=1800, volumes={"/builds": builds})
def build_conv() -> str:
    """Build the fused InstanceNorm+PReLU(+cat) extension into /builds/ship."""
    import subprocess

    r = subprocess.run([sys.executable, "/root/build_conv.py", "/builds/ship"],
                       capture_output=True, text=True)
    log = r.stdout + r.stderr
    keep = [ln for ln in log.splitlines()
            if "registers" in ln or "spill" in ln or "Compiling entry function" in ln
            or ln.startswith("[build]") or "error" in ln.lower()]
    builds.commit()
    out = "\n".join(keep[-80:])
    if r.returncode != 0:
        out += "\n" + log[-4000:]
    return out


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def verify_conv(wav_raw: bytes, repeats: int = 4) -> str:
    """A/B the fused conv-stack kernels against base and torch-only on L40S."""
    sys.path.insert(0, "/root")
    import bench_conv_fusion

    out = {
        "kernel_checks": bench_conv_fusion.kernel_checks(),
        "stock_rounding": bench_conv_fusion.stock_rounding_check(),
        "ab": bench_conv_fusion.ab(wav_raw, repeats=repeats),
        "profile": bench_conv_fusion.profile(wav_raw),
        "graphs": bench_conv_fusion.graphs_check(wav_raw),
        "fallback": bench_conv_fusion.fallback_check(wav_raw),
        "fp32": bench_conv_fusion.fp32_check(wav_raw),
    }
    return json.dumps(out)


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def eval_clips(mono_raw: bytes, stereo_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_conv_fusion

    return json.dumps(bench_conv_fusion.eval_clips_check(mono_raw, stereo_raw))


@app.local_entrypoint()
def eval_clips_main(mono: str = "", stereo: str = ""):
    print(eval_clips.remote(Path(mono).read_bytes(), Path(stereo).read_bytes()))


@app.local_entrypoint()
def build_conv_main():
    """Build the fused InstanceNorm+PReLU extension: /builds/ship/reuse_fused_conv.so."""
    print(build_conv.remote())


@app.local_entrypoint()
def conv_main(wav: str = "", repeats: int = 4):
    raw = Path(wav).read_bytes()
    print(verify_conv.remote(raw, repeats=repeats))


@app.local_entrypoint()
def build_fused_main():
    """Build the fused LayerNorm+residual extension: /builds/ship/reuse_fused_ln.so."""
    print(build_fused.remote())


@app.local_entrypoint()
def fused_main(wav: str = "", repeats: int = 4):
    raw = Path(wav).read_bytes()
    print(verify_fused.remote(raw, repeats=repeats))


@app.local_entrypoint()
def ship_main(wav: str = ""):
    raw = Path(wav).read_bytes()
    print(verify_ship.remote(raw))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def block_profile(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(bench_block.profile(wav_raw))


@app.local_entrypoint()
def block_profile_main(wav: str = ""):
    print(block_profile.remote(Path(wav).read_bytes()))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def block_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(bench_block.kernel_checks(so_path))


@app.local_entrypoint()
def block_checks_main(so_path: str = "/kernel/test/reuse_fused_ln.so"):
    print(block_checks.remote(so_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def scan_proj_checks(so_path: str = "/kernel/test/reuse_fused_ln.so") -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(bench_block.scan_proj_checks(so_path))


@app.local_entrypoint()
def scan_proj_checks_main(so_path: str = "/kernel/test/reuse_fused_ln.so"):
    print(scan_proj_checks.remote(so_path))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def block_ab_fresh(wav_raw: bytes, base_so: str = "/kernel/ship/reuse_fused_ln.so",
                   cand_so: str = "/kernel/test/reuse_fused_ln.so", runs: int = 2) -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(bench_block.ab_fresh(wav_raw, base_so=base_so, cand_so=cand_so, runs=runs))


@app.function(image=GPU_IMAGE, gpu="L40S", timeout=1800, volumes={"/kernel": builds})
def block_long_ab(wav_raw: bytes, base_so: str = "/kernel/ship/reuse_fused_ln.so",
                  cand_so: str = "/kernel/test/reuse_fused_ln.so", seconds: int = 600) -> str:
    sys.path.insert(0, "/root")
    import bench_block

    return json.dumps(bench_block.long_ab(wav_raw, base_so=base_so, cand_so=cand_so,
                                          seconds=seconds))


@app.local_entrypoint()
def block_long_ab_main(wav: str = "", base_so: str = "/kernel/ship/reuse_fused_ln.so",
                       cand_so: str = "/kernel/test/reuse_fused_ln.so", seconds: int = 600):
    print(block_long_ab.remote(Path(wav).read_bytes(), base_so=base_so, cand_so=cand_so,
                               seconds=seconds))


@app.local_entrypoint()
def block_ab_fresh_main(wav: str = "", base_so: str = "/kernel/ship/reuse_fused_ln.so",
                        cand_so: str = "/kernel/test/reuse_fused_ln.so", runs: int = 2):
    print(block_ab_fresh.remote(Path(wav).read_bytes(), base_so=base_so, cand_so=cand_so,
                                runs=runs))


@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def ship_ln(so_path: str = "/kernel/test/reuse_fused_ln.so",
            backup: bool = True,
            bak: str = "/kernel/test/reuse_fused_ln_prev.so") -> str:
    import shutil
    from pathlib import Path

    ship = Path("/kernel/ship/reuse_fused_ln.so")
    bak = Path(bak)
    out = []
    if backup and ship.exists() and not bak.exists():
        shutil.copy2(ship, bak)
        out.append(f"backed up previous ship .so -> {bak} ({bak.stat().st_size} B)")
    shutil.copy2(so_path, ship)
    builds.commit()
    out.append(f"shipped {so_path} -> {ship} ({ship.stat().st_size} B)")
    return "; ".join(out)


@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def so_res(so_path: str = "/kernel/test/reuse_fused_ln.so") -> str:
    import subprocess

    r = subprocess.run(["cuobjdump", "--dump-resource-usage", so_path],
                       capture_output=True, text=True)
    out = [ln for ln in (r.stdout + r.stderr).splitlines()
           if "Function" in ln or "REG" in ln or "STACK" in ln or "SHARED" in ln]
    return "\n".join(out)


@app.local_entrypoint()
def so_res_main(so_path: str = "/kernel/test/reuse_fused_ln.so"):
    print(so_res.remote(so_path))


@app.local_entrypoint()
def ship_ln_main(so_path: str = "/kernel/test/reuse_fused_ln.so", backup: bool = True,
                 bak: str = "/kernel/test/reuse_fused_ln_prev.so"):
    print(ship_ln.remote(so_path, backup=backup, bak=bak))


@app.local_entrypoint()
def build_main(variants: str = "stock", full: bool = False, name: str = ""):
    print(build.remote(variants.split(","), full=full, name=name))


@app.local_entrypoint()
def build_ship():
    """Build the shipped extension: /builds/ship/selective_scan_cuda_patched.so."""
    print(build.remote(["ship"], full=True, name="selective_scan_cuda_patched"))


@app.local_entrypoint()
def bench_main(variants: str = "stock", wav: str = "", repeats: int = 3, scan_iters: int = 8):
    raw = Path(wav).read_bytes()
    print(bench.remote(variants.split(","), raw, repeats=repeats, scan_iters=scan_iters))

@app.function(image=GPU_IMAGE, gpu="L40S", timeout=900, volumes={"/kernel": builds})
def bench_variants(variants: list[str], wav_raw: bytes, repeats: int = 3, scan_iters: int = 8,
                   base: str = "w4i16") -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    return json.dumps(bench_kernel.run_variants(variants, wav_raw, repeats=repeats,
                                                scan_iters=scan_iters, build_root="/kernel", base=base))


@app.local_entrypoint()
def variants_main(variants: str = "w4i16", wav: str = "", repeats: int = 3, scan_iters: int = 8,
                  base: str = "w4i16"):
    raw = Path(wav).read_bytes()
    print(bench_variants.remote(variants.split(","), raw, repeats=repeats, scan_iters=scan_iters, base=base))

@app.function(image=GPU_IMAGE, gpu="L40S", timeout=600, volumes={"/kernel": builds})
def glue_probe(wav_raw: bytes) -> str:
    sys.path.insert(0, "/root")
    import bench_kernel

    return json.dumps(bench_kernel.glue_probe(wav_raw, build_root="/kernel"))


@app.local_entrypoint()
def glue_main(wav: str = ""):
    raw = Path(wav).read_bytes()
    print(glue_probe.remote(raw))

@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def res_usage(variants: list[str]) -> str:
    import re
    import subprocess

    out = []
    for v in variants:
        so = f"/kernel/{v}/sscan_{v}.so"
        r = subprocess.run(["cuobjdump", "-res-usage", so], capture_output=True, text=True)
        lines = r.stdout.splitlines()
        keep = []
        for i, ln in enumerate(lines):
            if "warp_kernel" in ln and "Li4ELi16ELb1ELb1ELb1ELb1EN3c108BFloat16Ef" in ln:
                reg = lines[i + 1].strip() if i + 1 < len(lines) else ""
                keep.append(f"norm: {reg}")
        out.append(f"=== {v} ===\n" + "\n".join(keep))
    return "\n".join(out)


@app.local_entrypoint()
def res_main(variants: str = "w4i16"):
    print(res_usage.remote(variants.split(",")))

@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def sass_stats(variant: str = "w4i16") -> str:
    import collections
    import re
    import subprocess

    so = f"/kernel/{variant}/sscan_{variant}.so"
    r = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True)
    lines = r.stdout.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "warp_kernel" in ln and "Li4ELi16ELb1ELb1ELb1ELb1EN3c108BFloat16Ef" in ln:
            start = i
            break
    if start is None:
        return "kernel not found"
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
    top = ", ".join(f"{k}:{v}" for k, v in ops.most_common(25))
    return f"{variant}: {total} instructions; {top}"


@app.local_entrypoint()
def sass_main(variant: str = "w4i16"):
    print(sass_stats.remote(variant))

@app.function(image=BUILD_IMAGE, cpu=2, timeout=300, volumes={"/kernel": builds})
def sass_dump(variant: str = "w4i16", lo: int = 0, hi: int = 200) -> str:
    import subprocess

    so = f"/kernel/{variant}/sscan_{variant}.so"
    r = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True)
    lines = r.stdout.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "warp_kernel" in ln and "Li4ELi16ELb1ELb1ELb1ELb1EN3c108BFloat16Ef" in ln:
            start = i
            break
    if start is None:
        return "kernel not found"
    body = []
    for ln in lines[start + 1:]:
        if ln.strip().startswith("Function :"):
            break
        if "/*" in ln:
            body.append(ln.strip())
    return "\n".join(body[lo:hi])


@app.local_entrypoint()
def sass_dump_main(variant: str = "w4i16", lo: int = 0, hi: int = 200):
    print(sass_dump.remote(variant, lo, hi))
