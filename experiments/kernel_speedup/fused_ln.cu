// Fused LayerNorm + residual kernels for RE-USE's bf16 Mamba blocks.
//
// The stock bf16 path keeps the inter-block residual stream in fp32 because
// nn.LayerNorm under autocast returns fp32; every MambaBlock then pays fp32
// elementwise passes for the branch residual adds, flips, concat, autocast
// casts and the two layout transposes. These kernels keep the same fp32 math
// (fp32 LayerNorm from the bf16 projection output, fp32 residual adds, bf16
// rounding only where the next matmul would cast anyway) while fusing:
//
//   prep_input      block-0 input: transpose TF -> FT, flip, cast to fp32, pad
//   branch_add_cat  out_fw + x and flip(out_bw + flip(x)) -> bf16 concat
//   norm_residual   LayerNorm(out) + residual -> fp32 stream + padded bf16
//                   copies (forward and flipped) in the transposed layout
//
// Layouts: rows are (b, j, i) with i the branch's sequence axis (length L)
// and j the other axis (length J); the transposed output is rows (b, i, j).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxD = 1024;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ __nv_bfloat162 bf16x2(float a, float b) {
    return __floats2bfloat162_rn(a, b);
}

// ---------------------------------------------------------------- prep_input
__global__ void prep_input_kernel(
    const __nv_bfloat16* __restrict__ x,   // [b, t, f, c] storage (channels_last [b,c,t,f])
    float* __restrict__ s_fp32,             // [b*f, t, c]
    __nv_bfloat16* __restrict__ s_bf16,     // [b*f, pad_t, c]
    __nv_bfloat16* __restrict__ s_flip,     // [b*f, pad_t, c]
    int b, int t, int f, int c, int pad_t)
{
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = b * f * pad_t;
    if (warp >= total) return;
    const int tp = warp % pad_t;
    const int tmp = warp / pad_t;
    const int fi = tmp % f;
    const int bi = tmp / f;
    const int row_pad = warp;
    if (tp >= t) {
        for (int k = lane; k < c; k += 32) {
            s_bf16[(size_t)row_pad * c + k] = __float2bfloat16(0.f);
            s_flip[(size_t)row_pad * c + k] = __float2bfloat16(0.f);
        }
        return;
    }
    const size_t src = (((size_t)bi * t + tp) * f + fi) * c;
    const size_t dst_fp32 = (((size_t)bi * f + fi) * t + tp) * c;
    const size_t dst_flip = (((size_t)bi * f + fi) * pad_t + (t - 1 - tp)) * c;
    for (int k = lane; k < c; k += 32) {
        __nv_bfloat16 v = x[src + k];
        s_fp32[dst_fp32 + k] = __bfloat162float(v);
        s_bf16[(size_t)row_pad * c + k] = v;
        s_flip[dst_flip + k] = v;
    }
}

// ------------------------------------------------------------ branch_add_cat
template <int D>
__global__ void branch_add_cat_fixed_kernel(
    const __nv_bfloat16* __restrict__ out_fw,  // [B*J, Lp, D]
    const __nv_bfloat16* __restrict__ out_bw,  // [B*J, Lp, D]
    const float* __restrict__ residual,         // [B*J, L, D]
    __nv_bfloat16* __restrict__ cat,            // [B*J, L, 2D]
    int B, int J, int L, int Lp)
{
    constexpr int PAIRS = (D / 2 + 31) / 32;
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * J * L;
    if (warp >= total) return;
    const int i = warp % L;
    const int tmp = warp / L;
    const int j = tmp % J;
    const int b = tmp / J;
    const int r_fw = (b * J + j) * Lp + i;
    const int r_bw = (b * J + j) * Lp + (L - 1 - i);
    const __nv_bfloat162* fw = reinterpret_cast<const __nv_bfloat162*>(out_fw + (size_t)r_fw * D);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(out_bw + (size_t)r_bw * D);
    const float2* res = reinterpret_cast<const float2*>(residual + (size_t)warp * D);
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(cat + (size_t)warp * 2 * D);
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            __nv_bfloat162 a = fw[p];
            __nv_bfloat162 c = bw[p];
            float2 r = res[p];
            dst[p] = bf16x2(__bfloat162float(a.x) + r.x, __bfloat162float(a.y) + r.y);
            dst[D / 2 + p] = bf16x2(__bfloat162float(c.x) + r.x, __bfloat162float(c.y) + r.y);
        }
    }
}

__global__ void branch_add_cat_generic_kernel(
    const __nv_bfloat16* __restrict__ out_fw,
    const __nv_bfloat16* __restrict__ out_bw,
    const float* __restrict__ residual,
    __nv_bfloat16* __restrict__ cat,
    int B, int J, int L, int Lp, int D)
{
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * J * L;
    if (warp >= total) return;
    const int i = warp % L;
    const int tmp = warp / L;
    const int j = tmp % J;
    const int b = tmp / J;
    const int r_fw = (b * J + j) * Lp + i;
    const int r_bw = (b * J + j) * Lp + (L - 1 - i);
    for (int k = lane; k < D; k += 32) {
        float r = residual[(size_t)warp * D + k];
        cat[(size_t)warp * 2 * D + k] =
            __float2bfloat16(__bfloat162float(out_fw[(size_t)r_fw * D + k]) + r);
        cat[(size_t)warp * 2 * D + D + k] =
            __float2bfloat16(__bfloat162float(out_bw[(size_t)r_bw * D + k]) + r);
    }
}

// ------------------------------------------------------------ norm_residual
template <int D>
__global__ void norm_residual_transpose_fixed_kernel(
    const __nv_bfloat16* __restrict__ out,   // [B*J, L, D]
    const float* __restrict__ residual,       // [B*J, L, D]
    const float* __restrict__ weight,         // [D]
    const float* __restrict__ bias,           // [D]
    float* __restrict__ y_fp32,               // [B*L, J, D] or null
    __nv_bfloat16* __restrict__ y_bf16,       // [B*L, Lp, D]
    __nv_bfloat16* __restrict__ y_flip,       // [B*L, Lp, D] or null
    int B, int L, int J, int Lp, float eps)
{
    constexpr int PAIRS = (D / 2 + 31) / 32;
    __shared__ float sw[D];
    __shared__ float sb[D];
    for (int k = threadIdx.x; k < D; k += blockDim.x) {
        sw[k] = weight[k];
        sb[k] = bias[k];
    }
    __syncthreads();
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * L * Lp;
    if (warp >= total) return;
    const int jp = warp % Lp;
    const int tmp = warp / Lp;
    const int i = tmp % L;
    const int b = tmp / L;
    const int r_pad = warp;
    if (jp >= J) {
        __nv_bfloat162 zero = bf16x2(0.f, 0.f);
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(y_bf16 + (size_t)r_pad * D);
        __nv_bfloat162* dstf = y_flip ? reinterpret_cast<__nv_bfloat162*>(y_flip + (size_t)r_pad * D) : nullptr;
#pragma unroll
        for (int q = 0; q < PAIRS; ++q) {
            const int p = lane + q * 32;
            if (p < D / 2) {
                dst[p] = zero;
                if (dstf) dstf[p] = zero;
            }
        }
        return;
    }
    const int r_in = (b * J + jp) * L + i;
    const int r_out = (b * L + i) * J + jp;
    const int r_flip = (b * L + i) * Lp + (J - 1 - jp);
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(out + (size_t)r_in * D);
    const float2* res = reinterpret_cast<const float2*>(residual + (size_t)r_in * D);
    float2 xv[PAIRS];
    float2 rv[PAIRS];
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            __nv_bfloat162 v = src[p];
            xv[q] = make_float2(__bfloat162float(v.x), __bfloat162float(v.y));
            rv[q] = res[p];
            sum += xv[q].x + xv[q].y;
        }
    }
    const float mean = warp_sum(sum) / (float)D;
    float var = 0.f;
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            float d0 = xv[q].x - mean;
            float d1 = xv[q].y - mean;
            var += d0 * d0 + d1 * d1;
        }
    }
    const float rstd = rsqrtf(warp_sum(var) / (float)D + eps);
    float2* dst32 = y_fp32 ? reinterpret_cast<float2*>(y_fp32 + (size_t)r_out * D) : nullptr;
    __nv_bfloat162* dst16 = reinterpret_cast<__nv_bfloat162*>(y_bf16 + (size_t)r_pad * D);
    __nv_bfloat162* dstf = y_flip ? reinterpret_cast<__nv_bfloat162*>(y_flip + (size_t)r_flip * D) : nullptr;
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            const int k = 2 * p;
            float y0 = (xv[q].x - mean) * rstd * sw[k] + sb[k] + rv[q].x;
            float y1 = (xv[q].y - mean) * rstd * sw[k + 1] + sb[k + 1] + rv[q].y;
            if (dst32) dst32[p] = make_float2(y0, y1);
            __nv_bfloat162 yb = bf16x2(y0, y1);
            dst16[p] = yb;
            if (dstf) dstf[p] = yb;
        }
    }
}

__global__ void norm_residual_transpose_generic_kernel(
    const __nv_bfloat16* __restrict__ out,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y_fp32,
    __nv_bfloat16* __restrict__ y_bf16,
    __nv_bfloat16* __restrict__ y_flip,
    int B, int L, int J, int Lp, int D, float eps)
{
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total = B * L * Lp;
    if (warp >= total) return;
    const int jp = warp % Lp;
    const int tmp = warp / Lp;
    const int i = tmp % L;
    const int b = tmp / L;
    if (jp >= J) {
        for (int k = lane; k < D; k += 32) {
            y_bf16[(size_t)warp * D + k] = __float2bfloat16(0.f);
            if (y_flip) y_flip[(size_t)warp * D + k] = __float2bfloat16(0.f);
        }
        return;
    }
    const int r_in = (b * J + jp) * L + i;
    const int r_out = (b * L + i) * J + jp;
    const int r_flip = (b * L + i) * Lp + (J - 1 - jp);
    const __nv_bfloat16* src = out + (size_t)r_in * D;
    const float* res = residual + (size_t)r_in * D;
    float sum = 0.f;
    for (int k = lane; k < D; k += 32) sum += __bfloat162float(src[k]);
    const float mean = warp_sum(sum) / (float)D;
    float var = 0.f;
    for (int k = lane; k < D; k += 32) {
        float d = __bfloat162float(src[k]) - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var) / (float)D + eps);
    for (int k = lane; k < D; k += 32) {
        float y = (__bfloat162float(src[k]) - mean) * rstd * weight[k] + bias[k] + res[k];
        if (y_fp32) y_fp32[(size_t)r_out * D + k] = y;
        __nv_bfloat16 yb = __float2bfloat16(y);
        y_bf16[(size_t)warp * D + k] = yb;
        if (y_flip) y_flip[(size_t)r_flip * D + k] = yb;
    }
}

template <int D>
__global__ void norm_residual_plain_fixed_kernel(
    const __nv_bfloat16* __restrict__ out,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_bf16,
    int N, float eps)
{
    constexpr int PAIRS = (D / 2 + 31) / 32;
    __shared__ float sw[D];
    __shared__ float sb[D];
    for (int k = threadIdx.x; k < D; k += blockDim.x) {
        sw[k] = weight[k];
        sb[k] = bias[k];
    }
    __syncthreads();
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(out + (size_t)warp * D);
    const float2* res = reinterpret_cast<const float2*>(residual + (size_t)warp * D);
    float2 xv[PAIRS];
    float2 rv[PAIRS];
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            __nv_bfloat162 v = src[p];
            xv[q] = make_float2(__bfloat162float(v.x), __bfloat162float(v.y));
            rv[q] = res[p];
            sum += xv[q].x + xv[q].y;
        }
    }
    const float mean = warp_sum(sum) / (float)D;
    float var = 0.f;
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            float d0 = xv[q].x - mean;
            float d1 = xv[q].y - mean;
            var += d0 * d0 + d1 * d1;
        }
    }
    const float rstd = rsqrtf(warp_sum(var) / (float)D + eps);
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(y_bf16 + (size_t)warp * D);
#pragma unroll
    for (int q = 0; q < PAIRS; ++q) {
        const int p = lane + q * 32;
        if (p < D / 2) {
            const int k = 2 * p;
            float y0 = (xv[q].x - mean) * rstd * sw[k] + sb[k] + rv[q].x;
            float y1 = (xv[q].y - mean) * rstd * sw[k + 1] + sb[k + 1] + rv[q].y;
            dst[p] = bf16x2(y0, y1);
        }
    }
}

__global__ void norm_residual_plain_generic_kernel(
    const __nv_bfloat16* __restrict__ out,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_bf16,
    int N, int D, float eps)
{
    const int warp = (blockIdx.x * kWarps) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    const __nv_bfloat16* src = out + (size_t)warp * D;
    const float* res = residual + (size_t)warp * D;
    float sum = 0.f;
    for (int k = lane; k < D; k += 32) sum += __bfloat162float(src[k]);
    const float mean = warp_sum(sum) / (float)D;
    float var = 0.f;
    for (int k = lane; k < D; k += 32) {
        float d = __bfloat162float(src[k]) - mean;
        var += d * d;
    }
    const float rstd = rsqrtf(warp_sum(var) / (float)D + eps);
    for (int k = lane; k < D; k += 32) {
        float y = (__bfloat162float(src[k]) - mean) * rstd * weight[k] + bias[k] + res[k];
        y_bf16[(size_t)warp * D + k] = __float2bfloat16(y);
    }
}

// --------------------------------------------------------------- mamba_pre
// Mega-fused pre-scan kernel: in_proj GEMM (WMMA bf16, fp32 accumulate) +
// causal_conv1d + silu + z copy + x_proj (WMMA bf16) in one kernel. Reads
// x [B, L, 64] bf16, or its per-row reverse over the first src_len rows when
// flip_x is set (the backward branch's input without materializing the
// flipped copy: xb[t] = x[src_len-1-t] for t < src_len, zeros after); writes
// conv_out, z ([256, B, L]
// storage, viewed [B, 256, L] strides (L, B*L, 1)) and x_dbl [B, 36, L]
// contiguous (dt_rank 4 + B 16 + C 16), the compact layout the patched scan's
// fwd_dt entry consumes directly (delta = x_dbl[:, :4] @ dt_proj_w^T and B/C
// are read inside the scan kernel, so neither delta [B, 256, L] nor B/C
// copies are materialized).
// Same fp32 accumulation + bf16 rounding points as the stock ops: in_proj and
// x_proj use bf16 weights with fp32 accumulate and one bf16 output rounding;
// the causal conv + silu uses fp32 conv weights/bias with fp32 accumulate and
// one bf16 output rounding, matching stock causal_conv1d. xp_w is expected
// padded to kPreO..64 rows (rows >= 36 zero) so the x_proj WMMA tiles cover
// 4 n-tiles; the host wrapper pads a 36-row tensor when given one.
constexpr int kPreD = 256;
constexpr int kPreN = 16;
constexpr int kPreR = 4;
constexpr int kPreO = kPreR + 2 * kPreN;  // 36
constexpr int kPreL = 64;                 // time steps per block
constexpr int kPreLd = 64;    // cbuf row stride (floats): 256B, 32B-aligned
constexpr int kPreS = 80;     // ws/xs row stride (bf16): 160B, 32B-aligned, 2-way bank spread

__global__ void mamba_pre_kernel(
    const __nv_bfloat16* __restrict__ x,       // [B, L, 64] contiguous
    const __nv_bfloat16* __restrict__ in_w,    // [512, 64] bf16
    const float* __restrict__ conv_w,          // [256, 4] fp32
    const float* __restrict__ conv_b,          // [256] fp32
    const __nv_bfloat16* __restrict__ xp_w,    // [64, 256] bf16 (rows >= 36 zero)
    __nv_bfloat16* __restrict__ conv_out,      // [256, B, L] storage
    __nv_bfloat16* __restrict__ z_out,         // [256, B, L] storage
    __nv_bfloat16* __restrict__ x_dbl,         // [B, 36, L] contiguous
    int B, int L, int flip_x, int src_len)
{
    extern __shared__ __align__(32) unsigned char smem_raw[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);              // [67][kPreS]
    __nv_bfloat16* ws = xs + 67 * kPreS;                                         // [64][kPreS]
    float* cbuf = reinterpret_cast<float*>(smem_raw + (67 * kPreS + 64 * kPreS) * 2);  // [64][64]
    float* halo = cbuf + 64 * kPreLd;                                            // [64][4]
    __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(
        smem_raw + (67 * kPreS + 64 * kPreS) * 2 + (64 * kPreLd + 64 * 4) * 4);  // [64][64]
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int l0 = blockIdx.x * kPreL;
    const int BL = B * L;
    for (int idx = tid; idx < 67 * 64; idx += 256) {
        const int l = idx >> 6;
        const int k = idx & 63;
        const int gl = l0 - 3 + l;
        __nv_bfloat16 v = __float2bfloat16(0.f);
        const int real = flip_x ? src_len : L;
        if (gl >= 0 && gl < real) {
            const int src_l = flip_x ? (src_len - 1 - gl) : gl;
            v = x[((size_t)b * L + src_l) * 64 + k];
        }
        xs[l * kPreS + k] = v;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int m_tile = warp & 3;
    const int n_tile0 = (warp >> 2) * 2;
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> fxa;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fx[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) wmma::fill_fragment(fx[t], 0.f);

    for (int chunk = 0; chunk < 8; ++chunk) {
        const int d_begin = chunk * 64;
        const bool is_x = chunk < 4;
        for (int idx = tid; idx < 64 * 64; idx += 256) {
            const int m = idx >> 6;
            const int k = idx & 63;
            ws[m * kPreS + k] = in_w[(size_t)(d_begin + m) * 64 + k];
        }
        __syncthreads();
        for (int t = 0; t < 2; ++t) wmma::fill_fragment(fc[t], 0.f);
        for (int k0 = 0; k0 < 64; k0 += 16) {
            wmma::load_matrix_sync(fa, ws + m_tile * 16 * kPreS + k0, kPreS);
            for (int t = 0; t < 2; ++t) {
                wmma::load_matrix_sync(fb, xs + (3 + (n_tile0 + t) * 16) * kPreS + k0, kPreS);
                wmma::mma_sync(fc[t], fa, fb, fc[t]);
            }
        }
        for (int t = 0; t < 2; ++t) {
            wmma::store_matrix_sync(
                cbuf + (m_tile * 16) * kPreLd + (n_tile0 + t) * 16,
                fc[t], kPreLd, wmma::mem_row_major);
        }
        if (tid < 192) {
            const int d = tid & 63;
            const int j = tid >> 6;
            float s = 0.f;
            const __nv_bfloat16* wr = ws + d * kPreS;
            const __nv_bfloat16* xr = xs + j * kPreS;
            for (int k = 0; k < 64; ++k) s += __bfloat162float(wr[k]) * __bfloat162float(xr[k]);
            halo[d * 4 + j] = s;
        }
        __syncthreads();
        const int l = tid & 63;
        const int dg = tid >> 6;
        const int gl = l0 + l;
        if (is_x) {
            for (int dd = 0; dd < 16; ++dd) {
                const int d = dg * 16 + dd;
                const float* cr = cbuf + d * kPreLd;
                const float* hr = halo + d * 4;
                float x0, x1, x2, x3;
                if (l >= 3) {
                    x0 = cr[l - 3];
                    x1 = cr[l - 2];
                    x2 = cr[l - 1];
                    x3 = cr[l];
                } else if (l == 0) {
                    x0 = hr[0];
                    x1 = hr[1];
                    x2 = hr[2];
                    x3 = cr[0];
                } else if (l == 1) {
                    x0 = hr[1];
                    x1 = hr[2];
                    x2 = cr[0];
                    x3 = cr[1];
                } else {
                    x0 = hr[2];
                    x1 = cr[0];
                    x2 = cr[1];
                    x3 = cr[2];
                }
                x0 = __bfloat162float(__float2bfloat16(x0));
                x1 = __bfloat162float(__float2bfloat16(x1));
                x2 = __bfloat162float(__float2bfloat16(x2));
                x3 = __bfloat162float(__float2bfloat16(x3));
                const int dg_ = d_begin + d;
                const float w0 = conv_w[dg_ * 4 + 0];
                const float w1 = conv_w[dg_ * 4 + 1];
                const float w2 = conv_w[dg_ * 4 + 2];
                const float w3 = conv_w[dg_ * 4 + 3];
                const float bias = conv_b[dg_];
                float a = bias + w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
                float y = a / (1.f + expf(-a));
                __nv_bfloat16 yb = (gl < L) ? __float2bfloat16(y) : __float2bfloat16(0.f);
                cs[d * 64 + l] = yb;
                if (gl < L) conv_out[(size_t)dg_ * BL + (size_t)b * L + gl] = yb;
            }
            __syncthreads();
            // x_proj WMMA: A = cs^T [64 l, 64 d] (col-major view of cs [d][l],
            // ld 64), B = xp_w^T [64 d, 64 o] (col-major view of xp_w [o][d],
            // ld 256). Accumulate over the four x chunks.
#pragma unroll
            for (int t = 0; t < 2; ++t) {
#pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    wmma::load_matrix_sync(fxa, cs + k0 * 64 + m_tile * 16, 64);
                    wmma::load_matrix_sync(
                        fb, xp_w + (size_t)(n_tile0 + t) * 16 * kPreD + d_begin + k0, kPreD);
                    wmma::mma_sync(fx[t], fxa, fb, fx[t]);
                }
            }
            __syncthreads();
        } else {
            if (gl < L) {
                for (int dd = 0; dd < 16; ++dd) {
                    const int d = dg * 16 + dd;
                    const int dg_ = (chunk - 4) * 64 + d;
                    z_out[(size_t)dg_ * BL + (size_t)b * L + gl] =
                        __float2bfloat16(cbuf[d * kPreLd + l]);
                }
            }
            __syncthreads();
        }
    }
    // the x_proj accumulators stayed in registers across the z chunks; cbuf
    // is free now: park the tile there ([64 l][64 o] fp32) for the x_dbl export
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        wmma::store_matrix_sync(
            cbuf + (size_t)(m_tile * 16) * kPreLd + (n_tile0 + t) * 16,
            fx[t], kPreLd, wmma::mem_row_major);
    }
    __syncthreads();
    const int lf = tid & 63;
    const int glf = l0 + lf;
    if (glf < L) {
        const int grp = tid >> 6;
        __nv_bfloat16* row = x_dbl + (size_t)b * kPreO * L + glf;
#pragma unroll
        for (int q = 0; q < kPreO / 4; ++q) {
            const int o = grp * (kPreO / 4) + q;
            row[(size_t)o * L] = __float2bfloat16(cbuf[lf * kPreLd + o]);
        }
    }
}

std::vector<torch::Tensor> prep_input(torch::Tensor x, int64_t t, int64_t f, int64_t pad_t) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16, "prep_input: bf16 CUDA tensor expected");
    TORCH_CHECK(x.dim() == 4, "prep_input: [b, c, t, f] expected");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast), "prep_input: channels_last expected");
    const int b = (int)x.size(0), c = (int)x.size(1);
    TORCH_CHECK(x.size(2) == t && x.size(3) == f, "prep_input: shape mismatch");
    TORCH_CHECK(pad_t >= t, "prep_input: pad_t < t");
    auto opts_f = x.options().dtype(torch::kFloat32);
    auto opts_b = x.options();
    auto s_fp32 = torch::empty({b * f, t, c}, opts_f);
    auto s_bf16 = torch::empty({b * f, pad_t, c}, opts_b);
    auto s_flip = torch::empty({b * f, pad_t, c}, opts_b);
    const int total = b * (int)f * (int)pad_t;
    const int blocks = (total + kWarps - 1) / kWarps;
    prep_input_kernel<<<blocks, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        s_fp32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(s_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(s_flip.data_ptr<at::BFloat16>()),
        b, (int)t, (int)f, c, (int)pad_t);
    return {s_fp32, s_bf16, s_flip};
}

torch::Tensor branch_add_cat(torch::Tensor out_fw, torch::Tensor out_bw, torch::Tensor residual,
                             int64_t B, int64_t L, int64_t Lp) {
    TORCH_CHECK(out_fw.is_cuda() && out_fw.scalar_type() == torch::kBFloat16 && out_fw.is_contiguous(),
                "branch_add_cat: contiguous bf16 out_fw expected");
    TORCH_CHECK(out_bw.is_cuda() && out_bw.scalar_type() == torch::kBFloat16 && out_bw.is_contiguous(),
                "branch_add_cat: contiguous bf16 out_bw expected");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kFloat32 && residual.is_contiguous(),
                "branch_add_cat: contiguous fp32 residual expected");
    TORCH_CHECK(out_fw.dim() == 3 && out_bw.sizes() == out_fw.sizes(), "branch_add_cat: shape mismatch");
    const int64_t rows = out_fw.size(0);
    TORCH_CHECK(B > 0 && rows % B == 0, "branch_add_cat: rows not divisible by B");
    const int64_t J = rows / B;
    const int64_t D = out_fw.size(2);
    TORCH_CHECK(out_fw.size(1) == Lp && out_bw.size(1) == Lp, "branch_add_cat: Lp mismatch");
    TORCH_CHECK(residual.size(0) == rows && residual.size(1) == L && residual.size(2) == D,
                "branch_add_cat: residual shape mismatch");
    TORCH_CHECK(D > 0 && D <= kMaxD, "branch_add_cat: unsupported D");
    auto cat = torch::empty({rows * L, 2 * D}, out_fw.options());
    const int total = (int)(rows * L);
    const int blocks = (total + kWarps - 1) / kWarps;
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* fw = reinterpret_cast<const __nv_bfloat16*>(out_fw.data_ptr<at::BFloat16>());
    const auto* bw = reinterpret_cast<const __nv_bfloat16*>(out_bw.data_ptr<at::BFloat16>());
    const float* res = residual.data_ptr<float>();
    auto* dst = reinterpret_cast<__nv_bfloat16*>(cat.data_ptr<at::BFloat16>());
    if (D == 64) {
        branch_add_cat_fixed_kernel<64><<<blocks, kThreads, 0, stream>>>(
            fw, bw, res, dst, (int)B, (int)J, (int)L, (int)Lp);
    } else {
        branch_add_cat_generic_kernel<<<blocks, kThreads, 0, stream>>>(
            fw, bw, res, dst, (int)B, (int)J, (int)L, (int)Lp, (int)D);
    }
    return cat;
}

std::vector<torch::Tensor> norm_residual(
    torch::Tensor out, torch::Tensor residual, torch::Tensor weight, torch::Tensor bias,
    double eps, int64_t B, int64_t L, int64_t J, int64_t Lp_next,
    bool transpose_out, bool write_fp32, bool write_bf16, bool write_flip) {
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kBFloat16 && out.is_contiguous(),
                "norm_residual: contiguous bf16 out expected");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kFloat32 && residual.is_contiguous(),
                "norm_residual: contiguous fp32 residual expected");
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == torch::kFloat32 && weight.is_contiguous(),
                "norm_residual: fp32 weight expected");
    TORCH_CHECK(bias.is_cuda() && bias.scalar_type() == torch::kFloat32 && bias.is_contiguous(),
                "norm_residual: fp32 bias expected");
    TORCH_CHECK(out.dim() == 3 && residual.sizes() == out.sizes(), "norm_residual: shape mismatch");
    TORCH_CHECK(out.size(0) == B * J && out.size(1) == L, "norm_residual: out shape mismatch");
    const int64_t D = out.size(2);
    TORCH_CHECK(weight.numel() == D && bias.numel() == D, "norm_residual: affine shape mismatch");
    TORCH_CHECK(D > 0 && D <= kMaxD, "norm_residual: unsupported D");
    auto opts_f = residual.options();
    auto opts_b = out.options();
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const float* res = residual.data_ptr<float>();
    const float* w = weight.data_ptr<float>();
    const float* bi = bias.data_ptr<float>();
    if (!transpose_out) {
        TORCH_CHECK(!write_fp32 && !write_flip, "norm_residual: plain output is bf16 only");
        auto y_bf16 = torch::empty({B * J * L, D}, opts_b);
        const int total = (int)(B * J * L);
        const int blocks = (total + kWarps - 1) / kWarps;
        auto* dst = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>());
        if (D == 64) {
            norm_residual_plain_fixed_kernel<64><<<blocks, kThreads, 0, stream>>>(
                src, res, w, bi, dst, total, (float)eps);
        } else {
            norm_residual_plain_generic_kernel<<<blocks, kThreads, 0, stream>>>(
                src, res, w, bi, dst, total, (int)D, (float)eps);
        }
        return {torch::empty({0}, opts_f), y_bf16, torch::empty({0}, opts_b)};
    }
    TORCH_CHECK(write_bf16, "norm_residual: transposed output requires write_bf16");
    TORCH_CHECK(Lp_next >= J, "norm_residual: Lp_next < J");
    auto y_fp32 = write_fp32 ? torch::empty({B * L * J, D}, opts_f) : torch::empty({0}, opts_f);
    auto y_bf16 = torch::empty({B * L, Lp_next, D}, opts_b);
    auto y_flip = write_flip ? torch::empty({B * L, Lp_next, D}, opts_b) : torch::empty({0}, opts_b);
    const int total = (int)(B * L * Lp_next);
    const int blocks = (total + kWarps - 1) / kWarps;
    float* fp32_ptr = write_fp32 ? y_fp32.data_ptr<float>() : nullptr;
    auto* bf16_ptr = reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>());
    auto* flip_ptr = write_flip ? reinterpret_cast<__nv_bfloat16*>(y_flip.data_ptr<at::BFloat16>()) : nullptr;
    if (D == 64) {
        norm_residual_transpose_fixed_kernel<64><<<blocks, kThreads, 0, stream>>>(
            src, res, w, bi, fp32_ptr, bf16_ptr, flip_ptr,
            (int)B, (int)L, (int)J, (int)Lp_next, (float)eps);
    } else {
        norm_residual_transpose_generic_kernel<<<blocks, kThreads, 0, stream>>>(
            src, res, w, bi, fp32_ptr, bf16_ptr, flip_ptr,
            (int)B, (int)L, (int)J, (int)Lp_next, (int)D, (float)eps);
    }
    return {y_fp32, y_bf16, y_flip};
}

std::vector<torch::Tensor> mamba_pre_impl(
    torch::Tensor x, torch::Tensor in_w, torch::Tensor conv_w, torch::Tensor conv_b,
    torch::Tensor xp_w, int64_t B, int64_t L, bool flip_x, int64_t src_len) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
                "mamba_pre: contiguous bf16 x expected");
    TORCH_CHECK(x.dim() == 3 && x.size(0) == B && x.size(1) == L && x.size(2) == 64,
                "mamba_pre: x shape mismatch");
    TORCH_CHECK(in_w.is_cuda() && in_w.scalar_type() == torch::kBFloat16 && in_w.is_contiguous()
                && in_w.numel() == 512 * 64, "mamba_pre: in_w shape");
    TORCH_CHECK(conv_w.is_cuda() && conv_w.scalar_type() == torch::kFloat32 && conv_w.is_contiguous()
                && conv_w.numel() == kPreD * 4, "mamba_pre: conv_w shape");
    TORCH_CHECK(conv_b.is_cuda() && conv_b.scalar_type() == torch::kFloat32 && conv_b.is_contiguous()
                && conv_b.numel() == kPreD, "mamba_pre: conv_b shape");
    TORCH_CHECK(xp_w.is_cuda() && xp_w.scalar_type() == torch::kBFloat16 && xp_w.is_contiguous()
                && xp_w.dim() == 2 && xp_w.size(1) == kPreD
                && (xp_w.size(0) == kPreO || xp_w.size(0) == 64), "mamba_pre: xp_w shape");
    torch::Tensor xpw = xp_w;
    if (xp_w.size(0) != 64) {
        // x_proj WMMA tiles cover 64 output rows; zero-pad the 36 real rows
        xpw = torch::zeros({64, kPreD}, x.options());
        xpw.narrow(0, 0, kPreO).copy_(xp_w);
    }
    auto opts = x.options();
    auto conv_out = torch::empty({kPreD, B, L}, opts).permute({1, 0, 2});
    auto z_out = torch::empty({kPreD, B, L}, opts).permute({1, 0, 2});
    auto x_dbl = torch::empty({B, kPreO, L}, opts);
    const int smem = (67 * kPreS + 64 * kPreS) * 2 + (64 * kPreLd + 64 * 4) * 4 + 64 * 64 * 2;
    dim3 grid((int)((L + kPreL - 1) / kPreL), (int)B);
    mamba_pre_kernel<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(in_w.data_ptr<at::BFloat16>()),
        conv_w.data_ptr<float>(),
        conv_b.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(xpw.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(x_dbl.data_ptr<at::BFloat16>()),
        (int)B, (int)L, flip_x ? 1 : 0,
        (int)(flip_x ? (src_len > 0 ? src_len : L) : L));
    return {conv_out, z_out, x_dbl};
}

std::vector<torch::Tensor> mamba_pre(
    torch::Tensor x, torch::Tensor in_w, torch::Tensor conv_w, torch::Tensor conv_b,
    torch::Tensor xp_w, int64_t B, int64_t L) {
    return mamba_pre_impl(x, in_w, conv_w, conv_b, xp_w, B, L, false, L);
}

std::vector<torch::Tensor> mamba_pre_ex(
    torch::Tensor x, torch::Tensor in_w, torch::Tensor conv_w, torch::Tensor conv_b,
    torch::Tensor xp_w, int64_t B, int64_t L, bool flip_x, int64_t src_len) {
    TORCH_CHECK(!flip_x || (src_len > 0 && src_len <= L), "mamba_pre_ex: src_len out of range");
    return mamba_pre_impl(x, in_w, conv_w, conv_b, xp_w, B, L, flip_x, src_len);
}

// --------------------------------------------------------------- mamba_post
// Fused post-scan block: out_proj (both branches) + branch residual add +
// concat + output_proj + LayerNorm + residual + layout transpose/pad/flip in
// one kernel. Replaces F.linear(out_z_fw) + F.linear(out_z_bw) +
// branch_add_cat + output_proj + norm_residual, cutting the intermediate
// round-trips (out_fw/out_bw, cat, out: ~2.2 GB per Mamba block at 30 s /
// 48 kHz) while keeping the same math: bf16 weights with fp32 accumulation,
// fp32 residual adds, fp32 LayerNorm, bf16 outputs. The GEMM biases match
// stock autocast F.linear's rounding per layout: out_proj's input is a
// strided transposed view, where PyTorch rounds the GEMM to bf16 and adds
// the bf16 bias in a separate fp32-opmath add (double rounding); output_proj's
// input is contiguous, where cuBLASLt fuses the bf16 bias into the fp32
// epilogue (single rounding).
//
// Block tile: one (scan batch row j, 64-step sequence tile i0..i0+64). The
// forward branch reads out_z_fw[j, :, i0..], the backward branch reads the
// mirrored scan range out_z_bw[j, :, L-i0-count..L-i0) and un-flips it when
// building the concat. Padding rows jp in [J, Lp_next) are zeroed by extra
// blocks.
constexpr int kPostD = 64;
constexpr int kPostKIn = 256;
constexpr int kPostKOut = 128;
constexpr int kPostTi = 64;
constexpr int kPostZStride = 72;    // 144B rows: conflict-free ldmatrix
constexpr int kPostYStride = 68;    // 272B rows (fp32), multiple of 4
constexpr int kPostCStride = 136;   // 272B rows: conflict-free ldmatrix

__device__ __forceinline__ float post_bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

__global__ __launch_bounds__(256, 2)
void mamba_post_kernel(
    const __nv_bfloat16* __restrict__ z_fw,   // [B*J, 256, Lp] strides (sB, sD, 1)
    const __nv_bfloat16* __restrict__ z_bw,
    const float* __restrict__ residual,        // [B*J, L, 64]
    const __nv_bfloat16* __restrict__ w_fw,    // [64, 256]
    const __nv_bfloat16* __restrict__ b_fw,    // [64]
    const __nv_bfloat16* __restrict__ w_bw,
    const __nv_bfloat16* __restrict__ b_bw,
    const __nv_bfloat16* __restrict__ w_out,   // [64, 128]
    const __nv_bfloat16* __restrict__ b_out,   // [64]
    const float* __restrict__ norm_w,
    const float* __restrict__ norm_b,
    float* __restrict__ y_fp32,
    __nv_bfloat16* __restrict__ y_bf16,
    __nv_bfloat16* __restrict__ y_flip,
    int B, int L, int J, int Lp, int Lp_next, int sB, int sD,
    float eps, int transpose_out, int write_fp32, int write_bf16, int write_flip)
{
    __shared__ __align__(32) __nv_bfloat16 sZ[kPostTi * kPostZStride];
    __shared__ __align__(32) float sY[kPostTi * kPostYStride];
    __shared__ __align__(32) __nv_bfloat16 sCat[kPostTi * kPostCStride];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int i0 = blockIdx.x * kPostTi;
    const int jg = transpose_out ? Lp_next : J;
    const int b = blockIdx.y / jg;
    const int j = blockIdx.y - b * jg;
    const int count = min(kPostTi, L - i0);

    if (j >= J) {
        for (int r = warp; r < count; r += 8) {
            const size_t row = ((size_t)b * L + i0 + r) * Lp_next + j;
            if (lane < kPostD / 2) {
                reinterpret_cast<__nv_bfloat162*>(y_bf16 + row * kPostD)[lane] = __floats2bfloat162_rn(0.f, 0.f);
                if (write_flip) {
                    reinterpret_cast<__nv_bfloat162*>(y_flip + row * kPostD)[lane] = __floats2bfloat162_rn(0.f, 0.f);
                }
            }
        }
        return;
    }

    using namespace nvcuda;
    const int m_tile = warp & 3;
    const int n_tile0 = (warp >> 2) * 2;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2];

    const float* res_row = residual + ((size_t)b * J + j) * L * kPostD;

    for (int branch = 0; branch < 2; ++branch) {
        const __nv_bfloat16* z = branch == 0 ? z_fw : z_bw;
        const __nv_bfloat16* w = branch == 0 ? w_fw : w_bw;
        const __nv_bfloat16* bias = branch == 0 ? b_fw : b_bw;
        const int t0 = branch == 0 ? i0 : (L - i0 - count);
        const size_t zbase = (size_t)(b * J + j) * sB + t0;
        #pragma unroll
        for (int t = 0; t < 2; ++t) wmma::fill_fragment(fc[t], 0.f);
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int d0 = chunk * 64;
            for (int d = warp; d < 64; d += 8) {
                const __nv_bfloat16* src = z + zbase + (size_t)(d0 + d) * sD;
                __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(sZ + d * kPostZStride);
                const int r = 2 * lane;
                const float v0 = r < count ? __bfloat162float(src[r]) : 0.f;
                const float v1 = r + 1 < count ? __bfloat162float(src[r + 1]) : 0.f;
                dst[lane] = __floats2bfloat162_rn(v0, v1);
            }
            __syncthreads();
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                wmma::load_matrix_sync(fa, w + (size_t)(m_tile * 16) * kPostKIn + d0 + k0, kPostKIn);
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    wmma::load_matrix_sync(fb, sZ + k0 * kPostZStride + (n_tile0 + t) * 16, kPostZStride);
                    wmma::mma_sync(fc[t], fa, fb, fc[t]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            wmma::store_matrix_sync(sY + (size_t)(n_tile0 + t) * 16 * kPostYStride + m_tile * 16,
                                    fc[t], kPostYStride, wmma::mem_col_major);
        }
        __syncthreads();
        for (int r = warp; r < count; r += 8) {
            const int o0 = 2 * lane;
            const int rsrc = branch == 0 ? r : (count - 1 - r);
            const float* rr = res_row + (size_t)(i0 + r) * kPostD;
            // stock autocast F.linear: cuBLAS rounds the GEMM to bf16, then
            // PyTorch adds the bf16 bias in a separate fp32-opmath add (one
            // more bf16 rounding) -- reproduce that double rounding.
            const float bv0 = bias ? __bfloat162float(bias[o0]) : 0.f;
            const float bv1 = bias ? __bfloat162float(bias[o0 + 1]) : 0.f;
            const float y0 = post_bf16_round(post_bf16_round(sY[rsrc * kPostYStride + o0]) + bv0);
            const float y1 = post_bf16_round(post_bf16_round(sY[rsrc * kPostYStride + o0 + 1]) + bv1);
            *reinterpret_cast<__nv_bfloat162*>(sCat + r * kPostCStride + (branch == 0 ? 0 : kPostD) + o0) =
                __floats2bfloat162_rn(y0 + rr[o0], y1 + rr[o0 + 1]);
        }
        __syncthreads();
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa2;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb2;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc2[2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) wmma::fill_fragment(fc2[t], 0.f);
    #pragma unroll
    for (int k = 0; k < kPostKOut; k += 16) {
        wmma::load_matrix_sync(fa2, sCat + (size_t)(m_tile * 16) * kPostCStride + k, kPostCStride);
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            wmma::load_matrix_sync(fb2, w_out + (size_t)((n_tile0 + t) * 16) * kPostKOut + k, kPostKOut);
            wmma::mma_sync(fc2[t], fa2, fb2, fc2[t]);
        }
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        wmma::store_matrix_sync(sY + (size_t)(m_tile * 16) * kPostYStride + (n_tile0 + t) * 16,
                                fc2[t], kPostYStride, wmma::mem_row_major);
    }
    __syncthreads();

    for (int r = warp; r < count; r += 8) {
        const int o0 = 2 * lane;
        // output_proj's input is contiguous, so stock autocast F.linear fuses
        // the bf16 bias into the fp32 epilogue (single rounding).
        const float x0 = post_bf16_round(sY[r * kPostYStride + o0] + (b_out ? __bfloat162float(b_out[o0]) : 0.f));
        const float x1 = post_bf16_round(sY[r * kPostYStride + o0 + 1] + (b_out ? __bfloat162float(b_out[o0 + 1]) : 0.f));
        const float mean = warp_sum(x0 + x1) / (float)kPostD;
        const float d0 = x0 - mean;
        const float d1 = x1 - mean;
        const float rstd = rsqrtf(warp_sum(d0 * d0 + d1 * d1) / (float)kPostD + eps);
        const float* rr = res_row + (size_t)(i0 + r) * kPostD;
        const float y0 = d0 * rstd * norm_w[o0] + norm_b[o0] + rr[o0];
        const float y1 = d1 * rstd * norm_w[o0 + 1] + norm_b[o0 + 1] + rr[o0 + 1];
        const int i = i0 + r;
        if (write_fp32) {
            *reinterpret_cast<float2*>(y_fp32 + (((size_t)b * L + i) * J + j) * kPostD + o0) = make_float2(y0, y1);
        }
        const __nv_bfloat162 yb = __floats2bfloat162_rn(y0, y1);
        if (transpose_out) {
            if (write_bf16) {
                *reinterpret_cast<__nv_bfloat162*>(y_bf16 + (((size_t)b * L + i) * Lp_next + j) * kPostD + o0) = yb;
            }
            if (write_flip) {
                *reinterpret_cast<__nv_bfloat162*>(y_flip + (((size_t)b * L + i) * Lp_next + (J - 1 - j)) * kPostD + o0) = yb;
            }
        } else if (write_bf16) {
            *reinterpret_cast<__nv_bfloat162*>(y_bf16 + (((size_t)b * J + j) * L + i) * kPostD + o0) = yb;
        }
    }
}

std::vector<torch::Tensor> mamba_post(
    torch::Tensor z_fw, torch::Tensor z_bw, torch::Tensor residual,
    torch::Tensor w_fw, torch::Tensor b_fw, torch::Tensor w_bw, torch::Tensor b_bw,
    torch::Tensor w_out, torch::Tensor b_out, torch::Tensor norm_w, torch::Tensor norm_b,
    double eps, int64_t B, int64_t L, int64_t J, int64_t Lp, int64_t Lp_next,
    bool transpose_out, bool write_fp32, bool write_bf16, bool write_flip) {
    TORCH_CHECK(z_fw.is_cuda() && z_fw.scalar_type() == torch::kBFloat16 && z_fw.dim() == 3
                && z_fw.size(0) == B * J && z_fw.size(1) == kPostKIn && z_fw.size(2) == Lp
                && z_fw.stride(2) == 1, "mamba_post: z_fw shape/stride");
    TORCH_CHECK(z_bw.is_cuda() && z_bw.scalar_type() == torch::kBFloat16 && z_bw.dim() == 3
                && z_bw.size(0) == B * J && z_bw.size(1) == kPostKIn && z_bw.size(2) == Lp
                && z_bw.stride(2) == 1, "mamba_post: z_bw shape/stride");
    TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == torch::kFloat32 && residual.is_contiguous()
                && residual.dim() == 3 && residual.size(0) == B * J && residual.size(1) == L
                && residual.size(2) == kPostD, "mamba_post: residual shape");
    auto check_w = [](const torch::Tensor& t, int64_t r, int64_t c, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kBFloat16 && t.is_contiguous()
                    && t.dim() == 2 && t.size(0) == r && t.size(1) == c, name, ": bf16 [r, c] expected");
    };
    check_w(w_fw, kPostD, kPostKIn, "mamba_post w_fw");
    check_w(w_bw, kPostD, kPostKIn, "mamba_post w_bw");
    check_w(w_out, kPostD, kPostKOut, "mamba_post w_out");
    auto check_b = [](const torch::Tensor& t, const char* name) {
        TORCH_CHECK(t.numel() == 0 || (t.is_cuda() && t.scalar_type() == torch::kBFloat16
                    && t.is_contiguous() && t.numel() == kPostD), name, ": bf16 [64] or empty expected");
    };
    check_b(b_fw, "mamba_post b_fw");
    check_b(b_bw, "mamba_post b_bw");
    check_b(b_out, "mamba_post b_out");
    TORCH_CHECK(norm_w.is_cuda() && norm_w.scalar_type() == torch::kFloat32 && norm_w.is_contiguous()
                && norm_w.numel() == kPostD, "mamba_post: fp32 norm_w expected");
    TORCH_CHECK(norm_b.is_cuda() && norm_b.scalar_type() == torch::kFloat32 && norm_b.is_contiguous()
                && norm_b.numel() == kPostD, "mamba_post: fp32 norm_b expected");
    auto opts_f = residual.options();
    auto opts_b = z_fw.options();
    torch::Tensor y_fp32, y_bf16, y_flip;
    if (transpose_out) {
        TORCH_CHECK(write_bf16, "mamba_post: transposed output requires write_bf16");
        TORCH_CHECK(Lp_next >= J, "mamba_post: Lp_next < J");
        y_fp32 = write_fp32 ? torch::empty({B * L * J, kPostD}, opts_f) : torch::empty({0}, opts_f);
        y_bf16 = torch::empty({B * L, Lp_next, kPostD}, opts_b);
        y_flip = write_flip ? torch::empty({B * L, Lp_next, kPostD}, opts_b) : torch::empty({0}, opts_b);
    } else {
        TORCH_CHECK(!write_fp32 && !write_flip, "mamba_post: plain output is bf16 only");
        y_fp32 = torch::empty({0}, opts_f);
        y_bf16 = torch::empty({B * J * L, kPostD}, opts_b);
        y_flip = torch::empty({0}, opts_b);
    }
    const int jg = transpose_out ? (int)Lp_next : (int)J;
    dim3 grid((int)((L + kPostTi - 1) / kPostTi), (int)(B * jg));
    mamba_post_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(z_fw.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(z_bw.data_ptr<at::BFloat16>()),
        residual.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w_fw.data_ptr<at::BFloat16>()),
        b_fw.numel() ? reinterpret_cast<const __nv_bfloat16*>(b_fw.data_ptr<at::BFloat16>()) : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(w_bw.data_ptr<at::BFloat16>()),
        b_bw.numel() ? reinterpret_cast<const __nv_bfloat16*>(b_bw.data_ptr<at::BFloat16>()) : nullptr,
        reinterpret_cast<const __nv_bfloat16*>(w_out.data_ptr<at::BFloat16>()),
        b_out.numel() ? reinterpret_cast<const __nv_bfloat16*>(b_out.data_ptr<at::BFloat16>()) : nullptr,
        norm_w.data_ptr<float>(), norm_b.data_ptr<float>(),
        write_fp32 ? y_fp32.data_ptr<float>() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(y_bf16.data_ptr<at::BFloat16>()),
        write_flip ? reinterpret_cast<__nv_bfloat16*>(y_flip.data_ptr<at::BFloat16>()) : nullptr,
        (int)B, (int)L, (int)J, (int)Lp, (int)Lp_next, (int)z_fw.stride(0), (int)z_fw.stride(1),
        (float)eps, transpose_out ? 1 : 0, write_fp32 ? 1 : 0, write_bf16 ? 1 : 0, write_flip ? 1 : 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y_fp32, y_bf16, y_flip};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("prep_input", &prep_input, "transpose/flip/cast block-0 input (CUDA)");
    m.def("branch_add_cat", &branch_add_cat, "fused branch residual adds + concat (CUDA)");
    m.def("norm_residual", &norm_residual, "fused LayerNorm + residual (CUDA)");
    m.def("mamba_pre", &mamba_pre, "fused in_proj+conv+silu+z+x_proj (CUDA)");
    m.def("mamba_pre_ex", &mamba_pre_ex, "mamba_pre with flipped-input read flag (CUDA)");
    m.def("mamba_post", &mamba_post, "fused out_proj+branch_add+output_proj+LayerNorm (CUDA)");
}
