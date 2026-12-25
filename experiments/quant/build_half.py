#!/usr/bin/env python3
"""Build the half2-state scan extension (CPU-only build step, nvcc).

Same as experiments/kernel_speedup/build_ext.py but uses patch_mamba_half so
the half-state header is installed. Writes
<out_dir>/<variant>/sscan_<variant>.so.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kernel_speedup"))
sys.path.insert(0, str(HERE))

import build_ext  # noqa: E402
import patch_mamba_half  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arch", default="8.9")
    ap.add_argument("--name", default="")
    a = ap.parse_args(argv)

    if a.variant not in patch_mamba_half.VARIANTS:
        raise SystemExit(f"unknown variant {a.variant!r}")

    import torch
    from torch.utils.cpp_extension import load

    work = Path("/tmp/kbuild") / a.variant
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tree = work / "mamba-2.3.0"
    shutil.copytree(build_ext.fetch_source(Path("/tmp/ksrc")), tree)
    patch_mamba_half.apply_patch(tree, patch_mamba_half.VARIANTS[a.variant])

    cs = tree / "csrc" / "selective_scan"
    sources = [cs / "selective_scan.cpp"] + sorted(cs.glob("selective_scan_fwd_*.cu"))
    stub = work / "bwd_stub.cu"
    stub.write_text(build_ext.BWD_STUB)
    sources.append(stub)

    os.environ["TORCH_CUDA_ARCH_LIST"] = a.arch
    os.environ.setdefault("MAX_JOBS", str(os.cpu_count() or 4))
    if Path("/usr/local/cuda/bin/nvcc").exists():
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

    name = a.name or f"sscan_{a.variant}"
    build_dir = work / "build"
    build_dir.mkdir()
    t0 = time.time()
    print(f"[build] {a.variant}: {len(sources)} sources, arch {a.arch}, "
          f"torch {torch.__version__}, cuda {torch.version.cuda}, jobs {os.environ['MAX_JOBS']}", flush=True)
    load(
        name=name,
        sources=[str(s) for s in sources],
        extra_include_paths=[str(cs)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3", "-std=c++17",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
            "--ptxas-options=-v", "-lineinfo", "--threads", "2",
        ],
        build_directory=str(build_dir),
        verbose=True,
        with_cuda=True,
    )
    so = build_dir / f"{name}.so"
    if not so.is_file():
        raise SystemExit(f"build produced no {so}")
    dst = a.out_dir / a.variant
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(so, dst / so.name)
    print(f"[build] {a.variant}: {so.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s -> {dst / so.name}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
