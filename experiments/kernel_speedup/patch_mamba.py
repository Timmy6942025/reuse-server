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
    # shipped build (w4i16 kernel config + fused dt_proj forward entry point):
    # built with --full as selective_scan_cuda_patched.so and mounted at
    # /kernel/ship in modal_app.py
    "ship": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True},
    # scan-kernel tuning variants (same `fwd_dt` entry point as ship):
    "s16": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True},
    "s8": {"kernel": "warp", "rows_freq": 4, "items_freq": 8, "rows_time": 4, "items_time": 8, "fused_dt": True},
    "s8x2": {"kernel": "warp", "rows_freq": 4, "items_freq": 8, "rows_time": 4, "items_time": 8, "fused_dt": True,
             "defines": {"WARP_SCAN_SPLIT": 2}},
    "s8m8": {"kernel": "warp", "rows_freq": 4, "items_freq": 8, "rows_time": 4, "items_time": 8, "fused_dt": True,
             "defines": {"WARP_SCAN_MIN_BLOCKS": 8}},
    "s16x2": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
              "defines": {"WARP_SCAN_SPLIT": 2}},
    "s16r8": {"kernel": "warp", "rows_freq": 8, "items_freq": 16, "rows_time": 8, "items_time": 16, "fused_dt": True},
    "s16r16": {"kernel": "warp", "rows_freq": 16, "items_freq": 16, "rows_time": 16, "items_time": 16, "fused_dt": True},
    "s16ns": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
              "defines": {"WARP_SCAN_SINGLE_SYNC": 1}},
    "s16r8ns": {"kernel": "warp", "rows_freq": 8, "items_freq": 16, "rows_time": 8, "items_time": 16, "fused_dt": True,
                "defines": {"WARP_SCAN_SINGLE_SYNC": 1}},
    "mem0": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
             "defines": {"WARP_SCAN_SKIP_STATES": 1}},
    "s16cs": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
              "defines": {"WARP_SCAN_STREAM_IO": 1}},
    "s16csz": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
               "defines": {"WARP_SCAN_STREAM_IO": 1, "WARP_SCAN_PREFETCH_Z": 1}},
    "s16z": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
             "defines": {"WARP_SCAN_PREFETCH_Z": 1}},
    "s16m5": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
              "defines": {"WARP_SCAN_MIN_BLOCKS": 5}},
    "s16m6": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
              "defines": {"WARP_SCAN_MIN_BLOCKS": 6}},
    "s16g": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
             "defines": {"WARP_SCAN_GRID_SWAP": 1}},
    "s16gcs": {"kernel": "warp", "rows_freq": 4, "items_freq": 16, "rows_time": 4, "items_time": 16, "fused_dt": True,
               "defines": {"WARP_SCAN_GRID_SWAP": 1, "WARP_SCAN_STREAM_IO": 1}},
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


DT_H_FIELDS = """    void *__restrict__ out_z_ptr;
    int dt_rank;
    index_t dt_x_batch_stride;
    index_t dt_x_rank_stride;
    index_t dt_w_d_stride;
    void *__restrict__ dt_x_ptr;
    void *__restrict__ dt_w_ptr;
};"""

DT_CPP_FN = r"""
std::vector<at::Tensor>
selective_scan_fwd_dt(const at::Tensor &u, const at::Tensor &dt_x, const at::Tensor &dt_w,
                      const at::Tensor &A, const at::Tensor &B, const at::Tensor &C,
                      const c10::optional<at::Tensor> &D_,
                      const c10::optional<at::Tensor> &z_,
                      const c10::optional<at::Tensor> &delta_bias_,
                      bool delta_softplus) {
    auto input_type = u.scalar_type();
    TORCH_CHECK(input_type == at::ScalarType::Float || input_type == at::ScalarType::Half || input_type == at::ScalarType::BFloat16);
    TORCH_CHECK(A.scalar_type() == at::ScalarType::Float);
    TORCH_CHECK(dt_x.scalar_type() == input_type && dt_w.scalar_type() == input_type);
    TORCH_CHECK(B.scalar_type() == input_type && C.scalar_type() == input_type);
    TORCH_CHECK(u.is_cuda() && dt_x.is_cuda() && dt_w.is_cuda() && A.is_cuda() && B.is_cuda() && C.is_cuda());
    TORCH_CHECK(u.stride(-1) == 1 || u.size(-1) == 1);
    TORCH_CHECK(dt_x.stride(-1) == 1 && dt_w.is_contiguous());
    const auto sizes = u.sizes();
    const int batch_size = sizes[0];
    const int dim = sizes[1];
    const int seqlen = sizes[2];
    const int dstate = A.size(1);
    const int dt_rank = dt_w.size(1);
    TORCH_CHECK(dt_rank == 4, "fused dt path requires dt_rank == 4");
    TORCH_CHECK(dt_x.dim() == 3 && dt_x.size(0) == batch_size && dt_x.size(1) == dt_rank && dt_x.size(2) == seqlen);
    TORCH_CHECK(dt_w.size(0) == dim);
    TORCH_CHECK(dstate <= 256, "selective_scan only supports state dimension <= 256");
    CHECK_SHAPE(u, batch_size, dim, seqlen);
    CHECK_SHAPE(A, dim, dstate);
    TORCH_CHECK(B.dim() == 4 && C.dim() == 4);
    const int n_groups = B.size(1);
    CHECK_SHAPE(B, batch_size, n_groups, dstate, seqlen);
    CHECK_SHAPE(C, batch_size, n_groups, dstate, seqlen);
    TORCH_CHECK(B.stride(-1) == 1 && C.stride(-1) == 1);
    TORCH_CHECK(z_.has_value() && delta_bias_.has_value());
    auto z = z_.value();
    TORCH_CHECK(z.scalar_type() == input_type && z.is_cuda());
    TORCH_CHECK(z.stride(-1) == 1 || z.size(-1) == 1);
    CHECK_SHAPE(z, batch_size, dim, seqlen);
    auto delta_bias = delta_bias_.value();
    TORCH_CHECK(delta_bias.scalar_type() == at::ScalarType::Float && delta_bias.is_cuda());
    TORCH_CHECK(delta_bias.stride(-1) == 1 || delta_bias.size(-1) == 1);
    CHECK_SHAPE(delta_bias, dim);
    if (D_.has_value()) {
        auto D = D_.value();
        TORCH_CHECK(D.scalar_type() == at::ScalarType::Float && D.is_cuda());
        TORCH_CHECK(D.stride(-1) == 1 || D.size(-1) == 1);
        CHECK_SHAPE(D, dim);
    }
    const int n_chunks = seqlen <= 512 ? (seqlen + {cf} - 1) / {cf} : (seqlen + {ct} - 1) / {ct};
    at::Tensor out_z = torch::empty_like(z);
    SSMParamsBase params;
    set_ssm_params_fwd(params, batch_size, dim, seqlen, dstate, n_groups, n_chunks, true, true,
                       u, u, A, B, C, out_z, z, out_z,
                       D_.has_value() ? D_.value().data_ptr() : nullptr,
                       delta_bias.data_ptr(), nullptr, true, delta_softplus);
    params.dt_rank = dt_rank;
    params.dt_x_batch_stride = dt_x.stride(0);
    params.dt_x_rank_stride = dt_x.stride(1);
    params.dt_w_d_stride = dt_w.stride(0);
    params.dt_x_ptr = dt_x.data_ptr();
    params.dt_w_ptr = dt_w.data_ptr();
    at::cuda::CUDAGuard device_guard{u.device()};
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16(u.scalar_type(), "selective_scan_fwd_dt", [&] {
        selective_scan_fwd_dt_cuda<input_t, float>(params, stream);
    });
    return {out_z};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &selective_scan_fwd, "Selective scan forward");
    m.def("bwd", &selective_scan_bwd, "Selective scan backward");
    m.def("fwd_dt", &selective_scan_fwd_dt, "Selective scan forward with fused dt projection");
}"""

def _dt_kernel_fn(rows_f: int, items_f: int, rows_t: int, items_t: int) -> str:
    return f"""
template<typename input_t, typename weight_t>
void selective_scan_fwd_dt_cuda(SSMParamsBase &params, cudaStream_t stream) {{
    if (params.seqlen <= 512) {{
        selective_scan_fwd_warp_dt_launch<{rows_f}, {items_f}, input_t, weight_t>(params, stream);
    }} else {{
        selective_scan_fwd_warp_dt_launch<{rows_t}, {items_t}, input_t, weight_t>(params, stream);
    }}
}}
"""


def _apply_dt_patch(root: Path, rows_f: int = 4, items_f: int = 16,
                    rows_t: int = 4, items_t: int = 16) -> None:
    """Add the fused dt_proj + scan forward entry point (inference path)."""
    hdr = root / "csrc/selective_scan/selective_scan.h"
    htext = hdr.read_text()
    old_fields = """    void *__restrict__ out_z_ptr;
};"""
    if "dt_x_ptr" not in htext:
        htext = _replace(htext, old_fields, DT_H_FIELDS)
        hdr.write_text(htext)
    cpp = root / "csrc/selective_scan/selective_scan.cpp"
    ctext = cpp.read_text()
    if "selective_scan_fwd_dt" not in ctext:
        old_decl = """template<typename input_t, typename weight_t>
void selective_scan_fwd_cuda(SSMParamsBase &params, cudaStream_t stream);"""
        new_decl = old_decl + """

template<typename input_t, typename weight_t>
void selective_scan_fwd_dt_cuda(SSMParamsBase &params, cudaStream_t stream);"""
        ctext = _replace(ctext, old_decl, new_decl)
        old_mod = """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &selective_scan_fwd, "Selective scan forward");
    m.def("bwd", &selective_scan_bwd, "Selective scan backward");
}"""
        cf, ct = 32 * items_f, 32 * items_t
        cpp_fn = DT_CPP_FN.replace("{cf}", str(cf)).replace("{ct}", str(ct))
        ctext = _replace(ctext, old_mod, cpp_fn.lstrip("\n"))
        cpp.write_text(ctext)
    fwd = root / "csrc/selective_scan/selective_scan_fwd_kernel.cuh"
    ftext = fwd.read_text()
    if "selective_scan_fwd_dt_cuda" not in ftext:
        ftext = ftext.rstrip("\n") + "\n" + _dt_kernel_fn(rows_f, items_f, rows_t, items_t).lstrip("\n")
        fwd.write_text(ftext)
    for name, itype in (("bf16", "at::BFloat16"), ("fp16", "at::Half"), ("fp32", "float")):
        cu = root / f"csrc/selective_scan/selective_scan_fwd_{name}.cu"
        cut = cu.read_text()
        inst = f"template void selective_scan_fwd_dt_cuda<{itype}, float>(SSMParamsBase &params, cudaStream_t stream);"
        if "selective_scan_fwd_dt_cuda" not in cut:
            cut = cut.rstrip("\n") + "\n" + inst + "\n"
            cu.write_text(cut)


def _apply_warp(root: Path, spec: dict) -> None:
    """Install the warp-per-row kernel and dispatch RE-USE's two buckets to it."""
    fwd = root / "csrc/selective_scan/selective_scan_fwd_kernel.cuh"
    bwd = root / "csrc/selective_scan/selective_scan_bwd_kernel.cuh"
    cpp = root / "csrc/selective_scan/selective_scan.cpp"
    header = Path(__file__).resolve().parent / "selective_scan_fwd_warp.cuh"
    dst_header = root / "csrc/selective_scan/selective_scan_fwd_warp.cuh"
    shutil.copy2(header, dst_header)
    rows_f, items_f = int(spec["rows_freq"]), int(spec["items_freq"])
    rows_t, items_t = int(spec["rows_time"]), int(spec["items_time"])
    defines = spec.get("defines") or {}
    if defines:
        prefix = "".join(f"#define {k} {v}\n" for k, v in defines.items())
        dst_header.write_text(prefix + dst_header.read_text())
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
                selective_scan_fwd_warp_launch<{rows_f}, {items_f}, false, input_t, weight_t>(params, stream);
            }} else {{
                selective_scan_fwd_launch<32, 16, input_t, weight_t>(params, stream);
            }}
        }} else if (params.seqlen <= 1024) {{
            selective_scan_fwd_launch<64, 16, input_t, weight_t>(params, stream);
        }} else {{
            if (params.dim % {rows_t} == 0) {{
                selective_scan_fwd_warp_launch<{rows_t}, {items_t}, false, input_t, weight_t>(params, stream);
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
    if spec.get("fused_dt"):
        _apply_dt_patch(root, rows_f, items_f, rows_t, items_t)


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
