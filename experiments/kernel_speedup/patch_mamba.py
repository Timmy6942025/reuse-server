#!/usr/bin/env python3
"""Patch mamba_ssm 2.3.0's selective_scan forward kernel for RE-USE's shapes.

The stock kernel launches one block per (batch, dim) pair with kNRows=1, so
every dim block reloads the same B/C rows from L2/HBM (24-32 GB of B/C reads
per scan vs 92 MB unique at the 48 kHz shapes).  The kernel is already generic
over kNRows (several dim rows per block, B/C loaded once per state and reused
across rows), but the launcher hardcodes kNRows=1 and 2.3.0 has a shared-memory
indexing bug in the multi-row running prefix (fixed upstream in 2.3.2).

This script applies a named variant to a mamba_ssm source tree:

    python patch_mamba.py SRC_DIR VARIANT

Variants are described in VARIANTS below.  `stock` leaves the source untouched
(used to validate the from-source build against the prebuilt wheel).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# threads, items, rows for the two seqlen buckets RE-USE hits:
#   time scan: seqlen 1501 (> 1024 bucket)   freq scan: seqlen 481/512 (<= 512)
# `kernel: "warp"` selects the warp-per-row kernel (selective_scan_fwd_warp.cuh):
# each warp owns one dim row and the warps of a block share B/C through L1.
VARIANTS: dict[str, dict] = {
    "stock": {},
    "grid": {"grid_swap": True},
    "kn2a": {"krows_time": 2, "krows_freq": 2, "grid_swap": True},
    "kn2b": {
        "krows_time": 2, "cfg_time": (256, 8),
        "krows_freq": 2, "cfg_freq": (64, 8),
        "grid_swap": True,
    },
    "kn4a": {
        "krows_time": 4, "cfg_time": (256, 8),
        "krows_freq": 4, "cfg_freq": (128, 4),
        "grid_swap": True,
    },
    "kn4b": {
        "krows_time": 4, "cfg_time": (128, 8), "time_chunk": 1024,
        "krows_freq": 4, "cfg_freq": (128, 4),
        "grid_swap": True,
    },
    "kn8f": {
        "krows_time": 2, "cfg_time": (256, 8),
        "krows_freq": 8, "cfg_freq": (128, 4),
        "grid_swap": True,
    },
    "w2i16": {"kernel": "warp", "rows_freq": 2, "items_freq": 16, "rows_time": 2, "items_time": 16},
    "w4i16": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16},
    "w8i16": {"kernel": "warp", "rows_freq": 8, "items_freq": 16, "rows_time": 8, "items_time": 16},
    "w4i8": {"kernel": "warp", "rows_freq": 4, "items_freq": 8, "rows_time": 4, "items_time": 8},
    "w8i8": {"kernel": "warp", "rows_freq": 8, "items_freq": 8, "rows_time": 8, "items_time": 8},
    "w4m": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 8},
    # shipped build (same kernel config as w4i16): built with --full as
    # selective_scan_cuda_patched.so and mounted at /kernel/ship in modal_app.py
    "ship": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16},
}


FWD_DISPATCH_STOCK = """    #ifndef USE_ROCM
        if (params.seqlen <= 128) {           
            selective_scan_fwd_launch<32, 4, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 256) {
            selective_scan_fwd_launch<32, 8, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 512) {
            selective_scan_fwd_launch<32, 16, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 1024) {
            selective_scan_fwd_launch<64, 16, input_t, weight_t>(params, stream);
        } else {
            selective_scan_fwd_launch<128, 16, input_t, weight_t>(params, stream);
        }
    #else
        if (params.seqlen <= 256) {
            selective_scan_fwd_launch<64, 4, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 512) {
            selective_scan_fwd_launch<64, 8, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 1024) {
            selective_scan_fwd_launch<64, 16, input_t, weight_t>(params, stream);
        } else {
            selective_scan_fwd_launch<128, 16, input_t, weight_t>(params, stream);
        }
    #endif"""
FWD_DISPATCH_HEAD = FWD_DISPATCH_STOCK.split("    #else")[0] + "    #else"
BWD_DISPATCH_STOCK = """    #ifndef USE_ROCM
        if (params.seqlen <= 128) {
            selective_scan_bwd_launch<32, 4, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 256) {
            selective_scan_bwd_launch<32, 8, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 512) {
            selective_scan_bwd_launch<32, 16, input_t, weight_t>(params, stream);
        } else if (params.seqlen <= 1024) {
            selective_scan_bwd_launch<64, 16, input_t, weight_t>(params, stream);
        } else {
            selective_scan_bwd_launch<128, 16, input_t, weight_t>(params, stream);
        }
    #else"""
BWD_ELSE_STOCK = (
    "        } else {\n"
    "            selective_scan_bwd_launch<128, 16, input_t, weight_t>(params, stream);\n"
    "        }\n"
    "    #else"
)
N_CHUNKS_STOCK = "    const int n_chunks = (seqlen + 2048 - 1) / 2048;"


def _replace(text: str, old: str, new: str, count: int = 1) -> str:
    n = text.count(old)
    if n < count:
        raise SystemExit(f"patch anchor not found ({n} < {count}): {old[:80]!r}")
    return text.replace(old, new, count)


def _warp_chunk_formula(rows_f: int, items_f: int, rows_t: int, items_t: int) -> str:
    """n_chunks expression matching the patched forward dispatch.

    The warp kernel scans in 32*kNItems-slot chunks; the stock fallback
    kernels keep their own chunk sizes (128/256/512/1024/2048), so the chunk
    count must follow whichever kernel the dispatch picks for (seqlen, dim).
    """
    cf, ct = 32 * items_f, 32 * items_t
    return (
        f"    const int n_chunks = seqlen <= 512 ? (dim % {rows_f} == 0 ? (seqlen + {cf} - 1) / {cf} : 1)\n"
        f"                       : seqlen <= 1024 ? 1\n"
        f"                       : (dim % {rows_t} == 0 ? (seqlen + {ct} - 1) / {ct} : (seqlen + 2048 - 1) / 2048);"
    )


def _apply_warp(root: Path, spec: dict) -> None:
    """Install the warp-per-row kernel and dispatch RE-USE's two buckets to it."""
    fwd = root / "csrc/selective_scan/selective_scan_fwd_kernel.cuh"
    bwd = root / "csrc/selective_scan/selective_scan_bwd_kernel.cuh"
    cpp = root / "csrc/selective_scan/selective_scan.cpp"
    header = Path(__file__).resolve().parent / "selective_scan_fwd_warp.cuh"
    shutil.copy2(header, root / "csrc/selective_scan/selective_scan_fwd_warp.cuh")
    rows_f, items_f = int(spec["rows_freq"]), int(spec["items_freq"])
    rows_t, items_t = int(spec["rows_time"]), int(spec["items_time"])
    text = fwd.read_text()
    text = _replace(
        text,
        '#include "static_switch.h"',
        '#include "static_switch.h"\n#include "selective_scan_fwd_warp.cuh"',
    )
    new_dispatch = f"""    #ifndef USE_ROCM
        if (params.seqlen <= 128) {{           
            selective_scan_fwd_launch<32, 4, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 256) {{
            selective_scan_fwd_launch<32, 8, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 512) {{
            if (params.dim % {rows_f} == 0) {{
                selective_scan_fwd_warp_launch<{rows_f}, {items_f}, input_t, weight_t>(params, stream);
            }} else {{
                selective_scan_fwd_launch<32, 16, input_t, weight_t>(params, stream);
            }}
        }} else if (params.seqlen <= 1024) {{
            selective_scan_fwd_launch<64, 16, input_t, weight_t>(params, stream);
        }} else {{
            if (params.dim % {rows_t} == 0) {{
                selective_scan_fwd_warp_launch<{rows_t}, {items_t}, input_t, weight_t>(params, stream);
            }} else {{
                selective_scan_fwd_launch<128, 16, input_t, weight_t>(params, stream);
            }}
        }}
    #else"""
    text = _replace(text, FWD_DISPATCH_HEAD, new_dispatch)
    fwd.write_text(text)
    # backward reads the saved chunk prefixes x and loops over n_chunks with
    # kChunkSize = kNThreads * kNItems, so its launch config and chunk count
    # must match the forward kernel's chunk layout for every (seqlen, dim).
    new_bwd_dispatch = f"""    #ifndef USE_ROCM
        if (params.seqlen <= 128) {{
            selective_scan_bwd_launch<32, 4, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 256) {{
            selective_scan_bwd_launch<32, 8, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 512) {{
            if (params.dim % {rows_f} == 0) {{
                selective_scan_bwd_launch<32, {items_f}, input_t, weight_t>(params, stream);
            }} else {{
                selective_scan_bwd_launch<32, 16, input_t, weight_t>(params, stream);
            }}
        }} else if (params.seqlen <= 1024) {{
            selective_scan_bwd_launch<64, 16, input_t, weight_t>(params, stream);
        }} else {{
            if (params.dim % {rows_t} == 0) {{
                selective_scan_bwd_launch<32, {items_t}, input_t, weight_t>(params, stream);
            }} else {{
                selective_scan_bwd_launch<128, 16, input_t, weight_t>(params, stream);
            }}
        }}
    #else"""
    btext = bwd.read_text()
    btext = _replace(btext, BWD_DISPATCH_STOCK, new_bwd_dispatch)
    bwd.write_text(btext)
    ctext = cpp.read_text()
    ctext = _replace(
        ctext,
        N_CHUNKS_STOCK,
        _warp_chunk_formula(rows_f, items_f, rows_t, items_t),
        count=2,
    )
    cpp.write_text(ctext)


def apply_patch(root: Path, spec: dict) -> None:
    """Apply one variant spec to the mamba_ssm source tree at `root`."""
    if not spec:
        return
    if spec.get("kernel") == "warp":
        _apply_warp(root, spec)
        return
    fwd = root / "csrc/selective_scan/selective_scan_fwd_kernel.cuh"
    cpp = root / "csrc/selective_scan/selective_scan.cpp"
    text = fwd.read_text()

    krows_time = int(spec.get("krows_time", 1))
    krows_freq = int(spec.get("krows_freq", 1))
    cfg_time = tuple(spec.get("cfg_time", (128, 16)))
    cfg_freq = tuple(spec.get("cfg_freq", (32, 16)))
    time_chunk = int(spec.get("time_chunk", 2048))
    grid_swap = bool(spec.get("grid_swap", False))

    # 2.3.2 fix: the per-row running prefix was written to row 0's slot.
    if krows_time > 1 or krows_freq > 1:
        text = _replace(
            text,
            "                    smem_running_prefix[state_idx] = prefix_op.running_prefix;",
            "                    smem_running_prefix[state_idx + r * MAX_DSTATE] = prefix_op.running_prefix;",
        )
        # group index must use the first dim row of the block, not the block index.
        text = _replace(
            text,
            "    const int group_id = dim_id / (params.dim_ngroups_ratio);",
            "    const int group_id = (dim_id * kNRows) / (params.dim_ngroups_ratio);",
        )

    if grid_swap:
        text = _replace(
            text,
            "    const int batch_id = blockIdx.x;\n    const int dim_id = blockIdx.y;",
            "    const int batch_id = blockIdx.y;\n    const int dim_id = blockIdx.x;",
        )
        text = _replace(
            text,
            "                    dim3 grid(params.batch, params.dim / kNRows);",
            "                    dim3 grid(params.dim / kNRows, params.batch);",
        )

    # 256-thread blocks need 2 blocks/SM (128 regs) instead of 3 (85 regs).
    text = _replace(
        text,
        "    static constexpr int kMinBlocks = kNThreads < 128 ? 5 : 3;",
        "    static constexpr int kMinBlocks = kNThreads < 128 ? 5 : (kNThreads <= 128 ? 3 : 2);",
    )

    # kNRows becomes a template parameter of the launcher.
    text = _replace(
        text,
        "template<int kNThreads, int kNItems, typename input_t, typename weight_t>\n"
        "void selective_scan_fwd_launch(SSMParamsBase &params, cudaStream_t stream) {\n"
        "    // Only kNRows == 1 is tested for now, which ofc doesn't differ from previously when we had each block\n"
        "    // processing 1 row.\n"
        "    constexpr int kNRows = 1;",
        "template<int kNThreads, int kNItems, int kNRows, typename input_t, typename weight_t>\n"
        "void selective_scan_fwd_launch(SSMParamsBase &params, cudaStream_t stream) {",
    )

    # dispatch: add kNRows to every launch and use the tuned configs for our buckets.
    new_dispatch = f"""    #ifndef USE_ROCM
        if (params.seqlen <= 128) {{           
            selective_scan_fwd_launch<32, 4, 1, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 256) {{
            selective_scan_fwd_launch<32, 8, 1, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 512) {{
            selective_scan_fwd_launch<{cfg_freq[0]}, {cfg_freq[1]}, {krows_freq}, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 1024) {{
            selective_scan_fwd_launch<64, 16, 1, input_t, weight_t>(params, stream);
        }} else {{
            selective_scan_fwd_launch<{cfg_time[0]}, {cfg_time[1]}, {krows_time}, input_t, weight_t>(params, stream);
        }}
    #else
        if (params.seqlen <= 256) {{
            selective_scan_fwd_launch<64, 4, 1, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 512) {{
            selective_scan_fwd_launch<64, 8, 1, input_t, weight_t>(params, stream);
        }} else if (params.seqlen <= 1024) {{
            selective_scan_fwd_launch<64, 16, 1, input_t, weight_t>(params, stream);
        }} else {{
            selective_scan_fwd_launch<128, 16, 1, input_t, weight_t>(params, stream);
        }}
    #endif"""
    text = _replace(text, FWD_DISPATCH_STOCK, new_dispatch)
    fwd.write_text(text)

    if time_chunk != 2048:
        if time_chunk != cfg_time[0] * cfg_time[1]:
            raise SystemExit(f"time_chunk {time_chunk} != cfg_time chunk {cfg_time[0] * cfg_time[1]}")
        ctext = cpp.read_text()
        ctext = _replace(
            ctext,
            N_CHUNKS_STOCK,
            f"    const int n_chunks = seqlen <= 1024 ? 1 : (seqlen + {time_chunk} - 1) / {time_chunk};",
            count=2,
        )
        cpp.write_text(ctext)
        bwd_cfg = {2048: (128, 16), 1024: (64, 16), 512: (32, 16), 256: (32, 8), 128: (32, 4)}.get(time_chunk)
        if bwd_cfg is None:
            raise SystemExit(f"no backward launch config for time_chunk={time_chunk}")
        bwd = root / "csrc/selective_scan/selective_scan_bwd_kernel.cuh"
        btext = bwd.read_text()
        btext = _replace(
            btext,
            BWD_ELSE_STOCK,
            "        } else {\n"
            f"            selective_scan_bwd_launch<{bwd_cfg[0]}, {bwd_cfg[1]}, input_t, weight_t>(params, stream);\n"
            "        }\n"
            "    #else",
        )
        bwd.write_text(btext)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path, help="mamba_ssm source tree")
    ap.add_argument("variant", choices=sorted(VARIANTS))
    a = ap.parse_args(argv)
    apply_patch(a.src, VARIANTS[a.variant])
    print(f"applied {a.variant} to {a.src}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
