/******************************************************************************
 * Warp-per-row selective scan forward kernel (RE-USE shapes).
 *
 * One block owns kNRows consecutive dim rows of one batch row; each warp owns
 * one dim row and runs the 32-thread parallel scan over the sequence.  The
 * warps in a block read the same B/C rows, so the hardware L1 cache serves
 * them once instead of every dim block reloading B/C from L2/HBM (the stock
 * kernel's kNRows=1 grid re-reads 24-32 GB of B/C per scan vs 92 MB unique).
 * No block-wide scan and no shared memory beyond the per-warp running prefix.
 *
 * kFuseDt selects the fused dt_proj path: delta = x_dbl[:, :4] @ dt_proj_w^T
 * + delta_bias is computed inside the kernel (dt_rank == 4, variable B/C, z
 * present) instead of reading a materialized [B, dim, L] delta tensor, and
 * B/C are read directly from the x_proj output layout [B, dt_rank + 2*dstate, L].
 ******************************************************************************/
#pragma once

#include <c10/cuda/CUDAException.h>
#include "selective_scan.h"
#include "selective_scan_common.h"
#include "static_switch.h"

// Tuning knobs (overridable per build variant by defining them before include).
#ifndef WARP_SCAN_SPLIT
#define WARP_SCAN_SPLIT 1
#endif
#ifndef WARP_SCAN_MIN_BLOCKS
#define WARP_SCAN_MIN_BLOCKS 0
#endif
#ifndef WARP_SCAN_SKIP_STATES
#define WARP_SCAN_SKIP_STATES 0
#endif
#ifndef WARP_SCAN_SINGLE_SYNC
#define WARP_SCAN_SINGLE_SYNC 0
#endif
#ifndef WARP_SCAN_STREAM_IO
#define WARP_SCAN_STREAM_IO 0
#endif
#ifndef WARP_SCAN_PREFETCH_Z
#define WARP_SCAN_PREFETCH_Z 0
#endif
#ifndef WARP_SCAN_GRID_SWAP
#define WARP_SCAN_GRID_SWAP 0
#endif

template<int kNRows_, int kNItems_, bool kIsEvenLen_, bool kIsVariableB_, bool kIsVariableC_,
         bool kHasZ_, typename input_t_, typename weight_t_, bool kFuseDt_ = false>
struct Selective_Scan_fwd_warp_traits {
    static_assert(kNItems_ % 4 == 0);
    using input_t = input_t_;
    using weight_t = weight_t_;
    static constexpr int kNRows = kNRows_;
    static constexpr int kNThreads = 32 * kNRows;
    static constexpr int kNItems = kNItems_;
    static constexpr int kChunkSize = 32 * kNItems;
    static constexpr bool kFuseDt = kFuseDt_;
    static constexpr int kDtRank = 4;
    static constexpr int kMinBlocks = WARP_SCAN_MIN_BLOCKS > 0 ? WARP_SCAN_MIN_BLOCKS
                                    : (kNThreads <= 128 ? 4 : (kNThreads <= 256 ? 2 : 1));
    static constexpr int kNBytes = sizeof(input_t);
    static_assert(kNBytes == 2 || kNBytes == 4);
    static constexpr int kNElts = kNBytes == 4 ? 4 : constexpr_min(8, kNItems);
    static_assert(kNItems % kNElts == 0);
    static constexpr int kNLoads = kNItems / kNElts;
    static constexpr bool kIsComplex = std::is_same_v<weight_t, complex_t>;
    static constexpr bool kIsEvenLen = kIsEvenLen_;
    static constexpr bool kIsVariableB = kIsVariableB_;
    static constexpr bool kIsVariableC = kIsVariableC_;
    static constexpr bool kHasZ = kHasZ_;
    using vec_t = typename BytesToType<kNBytes * kNElts>::Type;
    using scan_t = std::conditional_t<!kIsComplex, float2, float4>;
};

__device__ __forceinline__ float2 ssm_op_f2(const float2 &a, const float2 &b) {
    return make_float2(b.x * a.x, b.x * a.y + b.y);
}

__device__ __forceinline__ float4 ssm_op_f4(const float4 &a, const float4 &b) {
    float out_ar = b.x * a.x - b.y * a.y;
    float out_ai = b.x * a.y + b.y * a.x;
    float out_br = b.x * a.z - b.y * a.w + b.z;
    float out_bi = b.x * a.w + b.y * a.z + b.w;
    return make_float4(out_ar, out_ai, out_br, out_bi);
}

__device__ __forceinline__ float2 shfl_up_f2(float2 v, int delta) {
    return make_float2(__shfl_up_sync(0xffffffffu, v.x, delta), __shfl_up_sync(0xffffffffu, v.y, delta));
}

__device__ __forceinline__ float4 shfl_up_f4(float4 v, int delta) {
    return make_float4(__shfl_up_sync(0xffffffffu, v.x, delta), __shfl_up_sync(0xffffffffu, v.y, delta),
                       __shfl_up_sync(0xffffffffu, v.z, delta), __shfl_up_sync(0xffffffffu, v.w, delta));
}

__device__ __forceinline__ float2 shfl_f2(float2 v, int src) {
    return make_float2(__shfl_sync(0xffffffffu, v.x, src), __shfl_sync(0xffffffffu, v.y, src));
}

__device__ __forceinline__ float4 shfl_f4(float4 v, int src) {
    return make_float4(__shfl_sync(0xffffffffu, v.x, src), __shfl_sync(0xffffffffu, v.y, src),
                       __shfl_sync(0xffffffffu, v.z, src), __shfl_sync(0xffffffffu, v.w, src));
}

template<typename Ktraits, bool kStream = false>
__device__ __forceinline__ void load_warp_input(const typename Ktraits::input_t *ptr,
        typename Ktraits::input_t (&vals)[Ktraits::kNItems], int rem, int lane) {
    constexpr int kNItems = Ktraits::kNItems;
    if constexpr (Ktraits::kIsEvenLen) {
        using vec_t = typename Ktraits::vec_t;
        const vec_t *vptr = reinterpret_cast<const vec_t *>(ptr) + lane * Ktraits::kNLoads;
        auto &v = reinterpret_cast<vec_t(&)[Ktraits::kNLoads]>(vals);
        #pragma unroll
        for (int k = 0; k < Ktraits::kNLoads; ++k) {
            if constexpr (kStream && WARP_SCAN_STREAM_IO) { v[k] = __ldcs(&vptr[k]); }
            else { v[k] = vptr[k]; }
        }
    } else {
        const int base = lane * kNItems;
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            vals[i] = (base + i < rem) ? ptr[base + i] : typename Ktraits::input_t(0.f);
        }
    }
}

template<typename Ktraits>
__device__ __forceinline__ void load_warp_weight(const typename Ktraits::input_t *ptr,
        typename Ktraits::weight_t (&vals)[Ktraits::kNItems], int rem, int lane) {
    constexpr int kNItems = Ktraits::kNItems;
    if constexpr (!Ktraits::kIsComplex) {
        typename Ktraits::input_t tmp[kNItems];
        load_warp_input<Ktraits>(ptr, tmp, rem, lane);
        Converter<typename Ktraits::input_t, kNItems>::to_float(tmp, vals);
    } else {
        const int base = lane * kNItems;
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            if (base + i < rem) {
                vals[i] = complex_t(float(ptr[2 * (base + i)]), float(ptr[2 * (base + i) + 1]));
            } else {
                vals[i] = complex_t(0.f, 0.f);
            }
        }
    }
}

template<typename Ktraits>
__device__ __forceinline__ void load_dt_x(const SSMParamsBase &params, int batch_id, int chunk_start,
        int lane, int rem, typename Ktraits::input_t (&vals)[Ktraits::kDtRank][Ktraits::kNItems]) {
    const typename Ktraits::input_t *base = reinterpret_cast<const typename Ktraits::input_t *>(params.dt_x_ptr)
        + batch_id * params.dt_x_batch_stride + chunk_start;
    #pragma unroll
    for (int r = 0; r < Ktraits::kDtRank; ++r) {
        load_warp_input<Ktraits, true>(base + r * params.dt_x_rank_stride, vals[r], rem, lane);
    }
}

template<typename Ktraits>
__device__ __forceinline__ void store_warp_output(typename Ktraits::input_t *ptr,
        const float (&out_vals)[Ktraits::kNItems], int rem, int lane) {
    constexpr int kNItems = Ktraits::kNItems;
    if constexpr (Ktraits::kIsEvenLen) {
        using vec_t = typename Ktraits::vec_t;
        typename Ktraits::input_t write_vals[kNItems];
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) { write_vals[i] = out_vals[i]; }
        vec_t *vptr = reinterpret_cast<vec_t *>(ptr) + lane * Ktraits::kNLoads;
        auto &v = reinterpret_cast<vec_t(&)[Ktraits::kNLoads]>(write_vals);
        #pragma unroll
        for (int k = 0; k < Ktraits::kNLoads; ++k) {
            if constexpr (WARP_SCAN_STREAM_IO) { __stcs(&vptr[k], v[k]); }
            else { vptr[k] = v[k]; }
        }
    } else {
        const int base = lane * kNItems;
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            if (base + i < rem) { ptr[base + i] = typename Ktraits::input_t(out_vals[i]); }
        }
    }
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_prefix(typename Ktraits::scan_t (&data)[Ktraits::kNItems],
                                                 typename Ktraits::scan_t &prefix, int lane) {
    constexpr int kNItems = Ktraits::kNItems;
    if constexpr (!Ktraits::kIsComplex) {
        float2 acc = make_float2(1.f, 0.f);
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            acc = ssm_op_f2(acc, data[i]);
            data[i] = acc;
        }
        float2 wacc = acc;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float2 other = shfl_up_f2(wacc, offset);
            if (lane >= offset) { wacc = ssm_op_f2(other, wacc); }
        }
        float2 prev = shfl_up_f2(wacc, 1);
        float2 lane_prefix = (lane > 0) ? prev : make_float2(1.f, 0.f);
        float2 base = ssm_op_f2(prefix, lane_prefix);
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) { data[i] = ssm_op_f2(base, data[i]); }
        float2 chunk_agg = shfl_f2(wacc, 31);
        prefix = ssm_op_f2(prefix, chunk_agg);
    } else {
        float4 acc = make_float4(1.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            acc = ssm_op_f4(acc, data[i]);
            data[i] = acc;
        }
        float4 wacc = acc;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float4 other = shfl_up_f4(wacc, offset);
            if (lane >= offset) { wacc = ssm_op_f4(other, wacc); }
        }
        float4 prev = shfl_up_f4(wacc, 1);
        float4 lane_prefix = (lane > 0) ? prev : make_float4(1.f, 0.f, 0.f, 0.f);
        float4 base = ssm_op_f4(prefix, lane_prefix);
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) { data[i] = ssm_op_f4(base, data[i]); }
        float4 chunk_agg = shfl_f4(wacc, 31);
        prefix = ssm_op_f4(prefix, chunk_agg);
    }
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_core(
        const typename Ktraits::weight_t (&B_vals)[Ktraits::kNItems],
        const float (&delta_vals)[Ktraits::kNItems],
        const float (&delta_u_vals)[Ktraits::kNItems],
        typename Ktraits::weight_t A_val,
        typename Ktraits::scan_t (&thread_data)[Ktraits::kNItems],
        typename Ktraits::scan_t &prefix,
        int rem, int lane_id) {
    constexpr int kNItems = Ktraits::kNItems;
    constexpr bool kIsComplex = Ktraits::kIsComplex;
    constexpr bool kIsEvenLen = Ktraits::kIsEvenLen;
    #pragma unroll
    for (int i = 0; i < kNItems; ++i) {
        if constexpr (!kIsComplex) {
            thread_data[i] = make_float2(exp2f(delta_vals[i] * A_val), B_vals[i] * delta_u_vals[i]);
            if constexpr (!kIsEvenLen) {
                if (lane_id * kNItems + i >= rem) { thread_data[i] = make_float2(1.f, 0.f); }
            }
        } else {
            complex_t delta_a_exp = cexp2f(delta_vals[i] * A_val);
            typename Ktraits::weight_t B_delta_u_val = B_vals[i] * delta_u_vals[i];
            thread_data[i] = make_float4(delta_a_exp.real_, delta_a_exp.imag_, B_delta_u_val.real_, B_delta_u_val.imag_);
            if constexpr (!kIsEvenLen) {
                if (lane_id * kNItems + i >= rem) { thread_data[i] = make_float4(1.f, 0.f, 0.f, 0.f); }
            }
        }
    }
    warp_scan_prefix<Ktraits>(thread_data, prefix, lane_id);
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_accum(
        const typename Ktraits::scan_t (&thread_data)[Ktraits::kNItems],
        const typename Ktraits::weight_t (&C_vals)[Ktraits::kNItems],
        float (&out_vals)[Ktraits::kNItems]) {
    constexpr int kNItems = Ktraits::kNItems;
    constexpr bool kIsComplex = Ktraits::kIsComplex;
    #pragma unroll
    for (int i = 0; i < kNItems; ++i) {
        if constexpr (!kIsComplex) {
            out_vals[i] += thread_data[i].y * C_vals[i];
        } else {
            out_vals[i] += (complex_t(thread_data[i].z, thread_data[i].w) * C_vals[i]).real_ * 2;
        }
    }
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_state(
        const typename Ktraits::weight_t (&B_vals)[Ktraits::kNItems],
        const typename Ktraits::weight_t (&C_vals)[Ktraits::kNItems],
        const float (&delta_vals)[Ktraits::kNItems],
        const float (&delta_u_vals)[Ktraits::kNItems],
        float (&out_vals)[Ktraits::kNItems],
        typename Ktraits::weight_t A_val,
        typename Ktraits::scan_t &prefix,
        int rem, int lane_id) {
    typename Ktraits::scan_t thread_data[Ktraits::kNItems];
    warp_scan_core<Ktraits>(B_vals, delta_vals, delta_u_vals, A_val, thread_data, prefix, rem, lane_id);
    warp_scan_accum<Ktraits>(thread_data, C_vals, out_vals);
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_prefix_fast(
        typename Ktraits::scan_t (&data)[Ktraits::kNItems],
        typename Ktraits::scan_t &prefix, int lane) {
    constexpr int kNItems = Ktraits::kNItems;
    float a_acc, y_acc;
#if WARP_SCAN_SPLIT >= 2
    constexpr int kHalf = kNItems / 2;
    float a0 = 1.f, y0 = 0.f;
    #pragma unroll
    for (int i = 0; i < kHalf; ++i) {
        float ai = data[i].x, bi = data[i].y;
        a0 = ai * a0;
        y0 = fmaf(ai, y0, bi);
        data[i] = make_float2(a0, y0);
    }
    float a1 = 1.f, y1 = 0.f;
    #pragma unroll
    for (int i = kHalf; i < kNItems; ++i) {
        float ai = data[i].x, bi = data[i].y;
        a1 = ai * a1;
        y1 = fmaf(ai, y1, bi);
        data[i] = make_float2(a1, y1);
    }
    #pragma unroll
    for (int i = kHalf; i < kNItems; ++i) {
        float aj = data[i].x, yj = data[i].y;
        data[i] = make_float2(aj * a0, fmaf(aj, y0, yj));
    }
    a_acc = a1 * a0;
    y_acc = fmaf(a1, y0, y1);
#else
    {
        float a = 1.f, y = 0.f;
        #pragma unroll
        for (int i = 0; i < kNItems; ++i) {
            float ai = data[i].x, bi = data[i].y;
            a = ai * a;
            y = fmaf(ai, y, bi);
            data[i] = make_float2(a, y);
        }
        a_acc = a;
        y_acc = y;
    }
#endif
    float2 wacc = make_float2(a_acc, y_acc);
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        float2 other = shfl_up_f2(wacc, offset);
        if (lane >= offset) { wacc = ssm_op_f2(other, wacc); }
    }
    float2 prev = shfl_up_f2(wacc, 1);
    float2 lane_prefix = (lane > 0) ? prev : make_float2(1.f, 0.f);
    float2 base = ssm_op_f2(prefix, lane_prefix);
    #pragma unroll
    for (int i = 0; i < kNItems; ++i) {
        data[i].y = fmaf(data[i].x, base.y, data[i].y);
    }
    float2 chunk_agg = shfl_f2(wacc, 31);
    prefix = ssm_op_f2(prefix, chunk_agg);
}

template<typename Ktraits>
__device__ __forceinline__ void warp_scan_state_fast(
        const typename Ktraits::input_t (&B_raw)[Ktraits::kNItems],
        const typename Ktraits::input_t (&C_raw)[Ktraits::kNItems],
        const float (&delta_vals)[Ktraits::kNItems],
        const float (&delta_u_vals)[Ktraits::kNItems],
        float (&out_vals)[Ktraits::kNItems],
        float A_val,
        typename Ktraits::scan_t &prefix,
        int rem, int lane_id) {
    constexpr int kNItems = Ktraits::kNItems;
    typename Ktraits::scan_t data[kNItems];
    #pragma unroll
    for (int i = 0; i < kNItems; ++i) {
        float a = exp2f(delta_vals[i] * A_val);
        float b = float(B_raw[i]) * delta_u_vals[i];
        if constexpr (!Ktraits::kIsEvenLen) {
            if (lane_id * kNItems + i >= rem) { a = 1.f; b = 0.f; }
        }
        data[i] = make_float2(a, b);
    }
    warp_scan_prefix_fast<Ktraits>(data, prefix, lane_id);
    #pragma unroll
    for (int i = 0; i < kNItems; ++i) {
        out_vals[i] = fmaf(float(C_raw[i]), data[i].y, out_vals[i]);
    }
}

template<typename Ktraits>
__global__ __launch_bounds__(Ktraits::kNThreads, Ktraits::kMinBlocks)
void selective_scan_fwd_warp_kernel(SSMParamsBase params) {
    constexpr bool kIsComplex = Ktraits::kIsComplex;
    constexpr bool kIsVariableB = Ktraits::kIsVariableB;
    constexpr bool kIsVariableC = Ktraits::kIsVariableC;
    constexpr bool kHasZ = Ktraits::kHasZ;
    constexpr int kNRows = Ktraits::kNRows;
    constexpr int kNItems = Ktraits::kNItems;
    constexpr int kChunkSize = Ktraits::kChunkSize;
    using input_t = typename Ktraits::input_t;
    using weight_t = typename Ktraits::weight_t;
    using scan_t = typename Ktraits::scan_t;

    const int batch_id = WARP_SCAN_GRID_SWAP ? blockIdx.y : blockIdx.x;
    const int dim_id = WARP_SCAN_GRID_SWAP ? blockIdx.x : blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int dim = dim_id * kNRows + warp_id;
    const int group_id = dim / params.dim_ngroups_ratio;

    input_t *u = reinterpret_cast<input_t *>(params.u_ptr) + batch_id * params.u_batch_stride
        + dim * params.u_d_stride;
    input_t *delta = reinterpret_cast<input_t *>(params.delta_ptr) + batch_id * params.delta_batch_stride
        + dim * params.delta_d_stride;
    weight_t *A = reinterpret_cast<weight_t *>(params.A_ptr) + dim * params.A_d_stride;
    input_t *Bvar = reinterpret_cast<input_t *>(params.B_ptr) + batch_id * params.B_batch_stride
        + group_id * params.B_group_stride;
    input_t *Cvar = reinterpret_cast<input_t *>(params.C_ptr) + batch_id * params.C_batch_stride
        + group_id * params.C_group_stride;
    scan_t *x = reinterpret_cast<scan_t *>(params.x_ptr)
        + (batch_id * params.dim + dim) * params.n_chunks * params.dstate;

    float D_val = 0.f;
    if (params.D_ptr != nullptr) { D_val = reinterpret_cast<float *>(params.D_ptr)[dim]; }
    float delta_bias = 0.f;
    if (params.delta_bias_ptr != nullptr) { delta_bias = reinterpret_cast<float *>(params.delta_bias_ptr)[dim]; }

    // per-(warp, state) running prefix carried across chunks (lane 0 writes,
    // all lanes read the same address -> smem broadcast)
    extern __shared__ char smem_raw[];
    scan_t *smem_prefix = reinterpret_cast<scan_t *>(smem_raw) + warp_id * params.dstate;

    float dt_w[Ktraits::kDtRank];
    if constexpr (Ktraits::kFuseDt) {
        const input_t *dtw = reinterpret_cast<const input_t *>(params.dt_w_ptr) + dim * params.dt_w_d_stride;
        #pragma unroll
        for (int r = 0; r < Ktraits::kDtRank; ++r) { dt_w[r] = float(dtw[r]); }
    }

    for (int chunk = 0; chunk < params.n_chunks; ++chunk) {
        const int chunk_start = chunk * kChunkSize;
        const int rem = params.seqlen - chunk_start;
        input_t u_vals[kNItems];
        load_warp_input<Ktraits, true>(u + chunk_start, u_vals, rem, lane_id);

        float delta_vals[kNItems], delta_u_vals[kNItems], out_vals[kNItems];
        if constexpr (Ktraits::kFuseDt) {
            input_t dt_raw[Ktraits::kDtRank][kNItems];
            load_dt_x<Ktraits>(params, batch_id, chunk_start, lane_id, rem, dt_raw);
            #pragma unroll
            for (int i = 0; i < kNItems; ++i) {
                float dv = delta_bias;
                #pragma unroll
                for (int r = 0; r < Ktraits::kDtRank; ++r) { dv += float(dt_raw[r][i]) * dt_w[r]; }
                if (params.delta_softplus) { dv = dv <= 20.f ? logf(1.f + expf(dv)) : dv; }
                delta_vals[i] = dv;
                float u_val = float(u_vals[i]);
                delta_u_vals[i] = dv * u_val;
                out_vals[i] = D_val * u_val;
            }
        } else {
            input_t delta_vals_load[kNItems];
            load_warp_input<Ktraits>(delta + chunk_start, delta_vals_load, rem, lane_id);
            #pragma unroll
            for (int i = 0; i < kNItems; ++i) {
                float u_val = float(u_vals[i]);
                float dv = float(delta_vals_load[i]) + delta_bias;
                if (params.delta_softplus) { dv = dv <= 20.f ? logf(1.f + expf(dv)) : dv; }
                delta_vals[i] = dv;
                delta_u_vals[i] = dv * u_val;
                out_vals[i] = D_val * u_val;
            }
        }

        input_t z_pref[kNItems];
        if constexpr (kHasZ && WARP_SCAN_PREFETCH_Z) {
            input_t *z_early = reinterpret_cast<input_t *>(params.z_ptr) + batch_id * params.z_batch_stride
                + dim * params.z_d_stride + chunk_start;
            load_warp_input<Ktraits, true>(z_early, z_pref, rem, lane_id);
        }
        for (int state_idx = 0; state_idx < (WARP_SCAN_SKIP_STATES ? 0 : params.dstate); ++state_idx) {
            weight_t A_val = A[state_idx * params.A_dstate_stride];
            constexpr float kLog2e = M_LOG2E;
            if constexpr (!kIsComplex) { A_val *= kLog2e; }
            else { A_val.real_ *= kLog2e; }
            scan_t prefix;
            if constexpr (!kIsComplex) { prefix = make_float2(1.f, 0.f); }
            else { prefix = make_float4(1.f, 0.f, 0.f, 0.f); }
            if (chunk > 0) { prefix = smem_prefix[state_idx]; }
            if constexpr (!kIsComplex && kIsVariableB && kIsVariableC) {
                input_t B_raw[kNItems], C_raw[kNItems];
                load_warp_input<Ktraits>(Bvar + state_idx * params.B_dstate_stride + chunk_start, B_raw, rem, lane_id);
                load_warp_input<Ktraits>(Cvar + state_idx * params.C_dstate_stride + chunk_start, C_raw, rem, lane_id);
                warp_scan_state_fast<Ktraits>(B_raw, C_raw, delta_vals, delta_u_vals, out_vals,
                                              float(A_val), prefix, rem, lane_id);
            } else {
                weight_t B_vals[kNItems], C_vals[kNItems];
                weight_t BC_val;
                if constexpr (kIsVariableB) {
                    load_warp_weight<Ktraits>(Bvar + state_idx * params.B_dstate_stride + chunk_start, B_vals, rem, lane_id);
                    if constexpr (!kIsVariableC) {
                        BC_val = reinterpret_cast<weight_t *>(params.C_ptr)[dim * params.C_d_stride + state_idx * params.C_dstate_stride];
                    }
                }
                if constexpr (kIsVariableC) {
                    load_warp_weight<Ktraits>(Cvar + state_idx * params.C_dstate_stride + chunk_start, C_vals, rem, lane_id);
                    if constexpr (!kIsVariableB) {
                        BC_val = reinterpret_cast<weight_t *>(params.B_ptr)[dim * params.B_d_stride + state_idx * params.B_dstate_stride];
                    }
                }
                if constexpr (!kIsVariableB && !kIsVariableC) {
                    BC_val = reinterpret_cast<weight_t *>(params.B_ptr)[dim * params.B_d_stride + state_idx * params.B_dstate_stride]
                           * reinterpret_cast<weight_t *>(params.C_ptr)[dim * params.C_d_stride + state_idx * params.C_dstate_stride];
                }
                if constexpr (!kIsVariableB) {
                    #pragma unroll
                    for (int i = 0; i < kNItems; ++i) {
                        if constexpr (kIsVariableC) { C_vals[i] = BC_val * C_vals[i]; }
                        else { C_vals[i] = BC_val; }
                        B_vals[i] = weight_t(1.f);
                    }
                } else if constexpr (!kIsVariableC) {
                    #pragma unroll
                    for (int i = 0; i < kNItems; ++i) { C_vals[i] = BC_val; }
                }
                warp_scan_state<Ktraits>(B_vals, C_vals, delta_vals, delta_u_vals, out_vals,
                                         A_val, prefix, rem, lane_id);
            }
            if (lane_id == 0) {
                smem_prefix[state_idx] = prefix;
                if (params.x_ptr != nullptr) { x[chunk * params.dstate + state_idx] = prefix; }
            }
            if constexpr (!WARP_SCAN_SINGLE_SYNC) { __syncwarp(); }
        }
        if constexpr (WARP_SCAN_SINGLE_SYNC) { __syncwarp(); }

        input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + batch_id * params.out_batch_stride
            + dim * params.out_d_stride + chunk_start;
        if constexpr (kHasZ) {
            input_t *out_z = reinterpret_cast<input_t *>(params.out_z_ptr) + batch_id * params.out_z_batch_stride
                + dim * params.out_z_d_stride + chunk_start;
            input_t *z = reinterpret_cast<input_t *>(params.z_ptr) + batch_id * params.z_batch_stride
                + dim * params.z_d_stride + chunk_start;
            input_t z_vals[kNItems];
            if constexpr (WARP_SCAN_PREFETCH_Z) {
                #pragma unroll
                for (int i = 0; i < kNItems; ++i) { z_vals[i] = z_pref[i]; }
            } else {
                load_warp_input<Ktraits, true>(z, z_vals, rem, lane_id);
            }
            #pragma unroll
            for (int i = 0; i < kNItems; ++i) {
                float z_val = float(z_vals[i]);
                out_vals[i] *= z_val / (1.f + expf(-z_val));
            }
            store_warp_output<Ktraits>(out_z, out_vals, rem, lane_id);
        } else {
            store_warp_output<Ktraits>(out, out_vals, rem, lane_id);
        }
    }
}

template<int kNRows, int kNItems, bool kFuseDt, typename input_t, typename weight_t>
void selective_scan_fwd_warp_launch(SSMParamsBase &params, cudaStream_t stream) {
    BOOL_SWITCH(params.seqlen % (32 * kNItems) == 0, kIsEvenLen, [&] {
        BOOL_SWITCH(params.is_variable_B, kIsVariableB, [&] {
            BOOL_SWITCH(params.is_variable_C, kIsVariableC, [&] {
                BOOL_SWITCH(params.z_ptr != nullptr, kHasZ, [&] {
                    using Ktraits = Selective_Scan_fwd_warp_traits<kNRows, kNItems, kIsEvenLen, kIsVariableB, kIsVariableC, kHasZ, input_t, weight_t, kFuseDt>;
                    const size_t prefix_bytes = (size_t(kNRows) * params.dstate * sizeof(typename Ktraits::scan_t) + 15) & ~size_t(15);
                    dim3 grid(WARP_SCAN_GRID_SWAP ? params.dim / kNRows : params.batch,
                              WARP_SCAN_GRID_SWAP ? params.batch : params.dim / kNRows);
                    auto kernel = &selective_scan_fwd_warp_kernel<Ktraits>;
                    kernel<<<grid, Ktraits::kNThreads, int(prefix_bytes), stream>>>(params);
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                });
            });
        });
    });
}

template<int kNRows, int kNItems, typename input_t, typename weight_t>
void selective_scan_fwd_warp_dt_launch(SSMParamsBase &params, cudaStream_t stream) {
    BOOL_SWITCH(params.seqlen % (32 * kNItems) == 0, kIsEvenLen, [&] {
        using Ktraits = Selective_Scan_fwd_warp_traits<kNRows, kNItems, kIsEvenLen, true, true, true, input_t, weight_t, true>;
        const size_t prefix_bytes = (size_t(kNRows) * params.dstate * sizeof(typename Ktraits::scan_t) + 15) & ~size_t(15);
        dim3 grid(WARP_SCAN_GRID_SWAP ? params.dim / kNRows : params.batch,
                  WARP_SCAN_GRID_SWAP ? params.batch : params.dim / kNRows);
        auto kernel = &selective_scan_fwd_warp_kernel<Ktraits>;
        kernel<<<grid, Ktraits::kNThreads, int(prefix_bytes), stream>>>(params);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
}
