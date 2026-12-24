#!/usr/bin/env python3
"""Build the fused InstanceNorm2d+PReLU(+cat) extension (CPU-only build step).

Runs inside a CUDA devel image (nvcc + torch cu124). Compiles fused_conv.cu as
`reuse_fused_conv` for sm_89 (L40S) and copies the .so to
<out_dir>/reuse_fused_conv.so.

    python build_conv.py OUT_DIR [--arch 8.9]
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arch", default="8.9", help="TORCH_CUDA_ARCH_LIST (default: L40S sm_89)")
    a = ap.parse_args(argv)

    import torch
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    work = Path("/tmp/fused_conv_build")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = a.arch
    if Path("/usr/local/cuda/bin/nvcc").exists():
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    t0 = time.time()
    print(f"[build] reuse_fused_conv: torch {torch.__version__}, cuda {torch.version.cuda}, arch {a.arch}", flush=True)
    load(
        name="reuse_fused_conv",
        sources=[str(here / "fused_conv.cu")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3", "-std=c++17",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr", "--ptxas-options=-v", "-lineinfo",
        ],
        build_directory=str(work),
        verbose=True,
        with_cuda=True,
    )
    so = work / "reuse_fused_conv.so"
    if not so.is_file():
        raise SystemExit(f"build produced no {so}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    dst = a.out_dir / so.name
    shutil.copy2(so, dst)
    print(f"[build] reuse_fused_conv: {so.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.0f}s -> {dst}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
