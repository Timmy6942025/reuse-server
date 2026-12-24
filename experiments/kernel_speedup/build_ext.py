#!/usr/bin/env python3
"""Build one patched mamba_ssm selective_scan extension (CPU-only build step).

Runs inside a CUDA devel image (nvcc + torch cu124).  Downloads the mamba_ssm
2.3.0 source, applies a variant from patch_mamba.py, compiles the extension
under a variant-specific module name (`sscan_<variant>`) so several variants
can be loaded side by side in one GPU process, and copies the .so to
`<out_dir>/<variant>/sscan_<variant>.so`.

    python build_ext.py VARIANT OUT_DIR [--arch 8.9] [--full]

Without --full only the forward kernels are compiled and the backward entry
point is stubbed (experiments only run inference); --full builds every kernel
for a shippable wheel.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

MAMBA_URL = "https://github.com/state-spaces/mamba/archive/refs/tags/v2.3.0.tar.gz"

BWD_STUB = r"""
#include <torch/extension.h>
#include "selective_scan_common.h"
#include "selective_scan.h"

template<typename input_t, typename weight_t>
void selective_scan_bwd_cuda(SSMParamsBwd &params, cudaStream_t stream) {
    TORCH_CHECK(false, "selective_scan backward is not built in this experimental extension");
}

template void selective_scan_bwd_cuda<float, float>(SSMParamsBwd &, cudaStream_t);
template void selective_scan_bwd_cuda<at::Half, float>(SSMParamsBwd &, cudaStream_t);
template void selective_scan_bwd_cuda<at::BFloat16, float>(SSMParamsBwd &, cudaStream_t);
template void selective_scan_bwd_cuda<float, complex_t>(SSMParamsBwd &, cudaStream_t);
template void selective_scan_bwd_cuda<at::Half, complex_t>(SSMParamsBwd &, cudaStream_t);
template void selective_scan_bwd_cuda<at::BFloat16, complex_t>(SSMParamsBwd &, cudaStream_t);
"""


def fetch_source(cache: Path) -> Path:
    tree = cache / "mamba-2.3.0"
    if tree.is_dir():
        return tree
    cache.mkdir(parents=True, exist_ok=True)
    tgz = cache / "mamba-2.3.0.tar.gz"
    if not tgz.is_file():
        urllib.request.urlretrieve(MAMBA_URL, tgz)
    with tarfile.open(tgz) as tf:
        tf.extractall(cache)
    return tree


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("variant")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--arch", default="8.9", help="TORCH_CUDA_ARCH_LIST (default: L40S sm_89)")
    ap.add_argument("--full", action="store_true", help="compile every kernel (shippable)")
    ap.add_argument("--name", default="", help="extension module name (default: sscan_<variant>)")
    a = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import patch_mamba

    if a.variant not in patch_mamba.VARIANTS:
        raise SystemExit(f"unknown variant {a.variant!r} (have {', '.join(sorted(patch_mamba.VARIANTS))})")

    import torch
    from torch.utils.cpp_extension import load

    work = Path("/tmp/kbuild") / a.variant
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    tree = work / "mamba-2.3.0"
    shutil.copytree(fetch_source(Path("/tmp/ksrc")), tree)
    patch_mamba.apply_patch(tree, patch_mamba.VARIANTS[a.variant])

    cs = tree / "csrc" / "selective_scan"
    sources = [cs / "selective_scan.cpp"]
    if a.full:
        sources += sorted(cs.glob("selective_scan_fwd_*.cu"))
        sources += sorted(cs.glob("selective_scan_bwd_*.cu"))
    else:
        sources += sorted(cs.glob("selective_scan_fwd_*.cu"))
        stub = work / "bwd_stub.cu"
        stub.write_text(BWD_STUB)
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
