// Alternative SSM scan formulation for RE-USE: channel-last layout + sequential
// loop scan (one thread per dim, all 16 states in registers).
//
// The shipped path keeps the Mamba branch tensors dim-major ([B, 256, L]) so
// the warp-per-row parallel scan can read one dim row contiguously along L.
// Here the branch tensors are time-major ([B, L, 256], the layout the in_proj
// GEMM naturally produces and the residual stream already uses), and the scan
// is a sequential loop over L with one thread per dim: at each time step the
// 256 threads read u/z coalesced across dims and broadcast the 36 shared
// x_dbl values (dt_rank 4 + B 16 + C 16) from L1. The 16 states live in
// registers (16-way ILP hides the recurrence latency), so the scan does ~2x
// fewer instructions than the parallel warp scan and needs no shared memory.
//
//   mamba_pre_cl  in_proj GEMM + causal_conv1d + silu + z + x_proj, writing
//                 conv_out/z [B, L, 256] and x_dbl [B, L, 36] (same math and
//                 rounding as the shipped mamba_pre kernel, only the output
//                 layout differs; the shared-memory tiles use a padded
//                 [l][dim] stride so both the compute writes and the
//                 coalesced global stores are bank-conflict free)
//   fwd_dt_cl     fused dt_proj + selective scan + z gating, reading the
//                 channel-last tensors and writing out_z [B, L, 256]
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>

namespace {

constexpr int kPreD = 256;
constexpr int kPreN = 16;
constexpr int kPreR = 4;
constexpr int kPreO = kPreR + 2 * kPreN;  // 36
constexpr int kPreL = 64;
constexpr int kPreLd = 64;
constexpr int kPreS = 80;
constexpr int kPreCs = 66;  // [l][dim] tile stride (bf16): 132 B, bank spread

template <int NO>
__device__ __forceinline__ void pre_xproj_rows_cl(
    const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ xp_w,
    int o0, int d_begin, int lp, float acc[3][4])
{
    const __nv_bfloat16* w0 = xp_w + (o0 + 0) * kPreD + d_begin;
    const __nv_bfloat16* w1 = xp_w + (o0 + 1) * kPreD + d_begin;
    const __nv_bfloat16* w2 = xp_w + (o0 + 2) * kPreD + d_begin;
    const __nv_bfloat16* c0 = cs + (lp + 0) * kPreCs;
    const __nv_bfloat16* c1 = cs + (lp + 1) * kPreCs;
    const __nv_bfloat16* c2 = cs + (lp + 2) * kPreCs;
    const __nv_bfloat16* c3 = cs + (lp + 3) * kPreCs;
#pragma unroll 4
    for (int dd = 0; dd < 64; dd += 2) {
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c0 + dd));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c1 + dd));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c2 + dd));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(c3 + dd));
        const float2 wa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w0 + dd));
        acc[0][0] += wa.x * a0.x + wa.y * a0.y;
        acc[0][1] += wa.x * a1.x + wa.y * a1.y;
        acc[0][2] += wa.x * a2.x + wa.y * a2.y;
        acc[0][3] += wa.x * a3.x + wa.y * a3.y;
        if constexpr (NO >= 2) {
            const float2 wb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w1 + dd));
            acc[1][0] += wb.x * a0.x + wb.y * a0.y;
            acc[1][1] += wb.x * a1.x + wb.y * a1.y;
            acc[1][2] += wb.x * a2.x + wb.y * a2.y;
            acc[1][3] += wb.x * a3.x + wb.y * a3.y;
        }
        if constexpr (NO >= 3) {
            const float2 wc = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w2 + dd));
            acc[2][0] += wc.x * a0.x + wc.y * a0.y;
            acc[2][1] += wc.x * a1.x + wc.y * a1.y;
            acc[2][2] += wc.x * a2.x + wc.y * a2.y;
            acc[2][3] += wc.x * a3.x + wc.y * a3.y;
        }
    }
}

__global__ void mamba_pre_cl_kernel(
    const __nv_bfloat16* __restrict__ x,       // [B, L, 64] contiguous
    const __nv_bfloat16* __restrict__ in_w,    // [512, 64] bf16
    const float* __restrict__ conv_w,          // [256, 4] fp32
    const float* __restrict__ conv_b,          // [256] fp32
    const __nv_bfloat16* __restrict__ xp_w,    // [36, 256]
    __nv_bfloat16* __restrict__ conv_out,      // [B, L, 256] contiguous
    __nv_bfloat16* __restrict__ z_out,         // [B, L, 256] contiguous
    __nv_bfloat16* __restrict__ x_dbl,         // [B, L, 36] contiguous
    int B, int L)
{
    extern __shared__ __align__(32) unsigned char smem_raw[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* ws = xs + 67 * kPreS;
    float* cbuf = reinterpret_cast<float*>(smem_raw + (67 * kPreS + 64 * kPreS) * 2);
    float* halo = cbuf + 64 * kPreLd;
    __nv_bfloat16* cs = reinterpret_cast<__nv_bfloat16*>(
        smem_raw + (67 * kPreS + 64 * kPreS) * 2 + (64 * kPreLd + 64 * 4) * 4);
    const int tid = threadIdx.x;
    const int b = blockIdx.y;
    const int l0 = blockIdx.x * kPreL;
    for (int idx = tid; idx < 67 * 64; idx += 256) {
        const int l = idx >> 6;
        const int k = idx & 63;
        const int gl = l0 - 3 + l;
        xs[l * kPreS + k] = (gl >= 0 && gl < L) ? x[((size_t)b * L + gl) * 64 + k] : __float2bfloat16(0.f);
    }
    __syncthreads();

    const int lg = tid & 15;
    const int og = tid >> 4;
    const int lp = lg * 4;
    const int o0 = og < 4 ? og * 3 : 12 + (og - 4) * 2;
    const int no = og < 4 ? 3 : 2;
    float acc[3][4] = {};

    const int warp = tid >> 5;
    const int m_tile = warp & 3;
    const int n_tile0 = (warp >> 2) * 2;
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc[2];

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
                cs[l * kPreCs + d] = (gl < L) ? __float2bfloat16(y) : __float2bfloat16(0.f);
            }
            __syncthreads();
            for (int idx = tid; idx < 64 * 64; idx += 256) {
                const int ll = idx >> 6;
                const int dd2 = idx & 63;
                const int gl2 = l0 + ll;
                if (gl2 < L) conv_out[((size_t)b * L + gl2) * kPreD + d_begin + dd2] = cs[ll * kPreCs + dd2];
            }
            if (no == 3) {
                pre_xproj_rows_cl<3>(cs, xp_w, o0, d_begin, lp, acc);
            } else {
                pre_xproj_rows_cl<2>(cs, xp_w, o0, d_begin, lp, acc);
            }
            __syncthreads();
        } else {
            for (int dd = 0; dd < 16; ++dd) {
                const int d = dg * 16 + dd;
                cs[l * kPreCs + d] = __float2bfloat16(cbuf[d * kPreLd + l]);
            }
            __syncthreads();
            for (int idx = tid; idx < 64 * 64; idx += 256) {
                const int ll = idx >> 6;
                const int dd2 = idx & 63;
                const int gl2 = l0 + ll;
                if (gl2 < L) z_out[((size_t)b * L + gl2) * kPreD + (chunk - 4) * 64 + dd2] = cs[ll * kPreCs + dd2];
            }
            __syncthreads();
        }
    }
    __nv_bfloat16* xd_s = cs;
    for (int q = 0; q < no; ++q) {
        __nv_bfloat16* dst = xd_s + (o0 + q) * kPreCs + lp;
        dst[0] = __float2bfloat16(acc[q][0]);
        dst[1] = __float2bfloat16(acc[q][1]);
        dst[2] = __float2bfloat16(acc[q][2]);
        dst[3] = __float2bfloat16(acc[q][3]);
    }
    __syncthreads();
    for (int idx = tid; idx < kPreO * 64; idx += 256) {
        const int ll = idx / kPreO;
        const int oo = idx % kPreO;
        const int gl2 = l0 + ll;
        if (gl2 < L) x_dbl[((size_t)b * L + gl2) * kPreO + oo] = xd_s[oo * kPreCs + ll];
    }
}

// ------------------------------------------------------------ loop scan (CL)
__device__ __forceinline__ float unpack_bf16(const uint2* w, int idx) {
    const unsigned int word = (idx & 2) ? w[idx >> 2].y : w[idx >> 2].x;
    const unsigned short bits = (idx & 1) ? (unsigned short)(word >> 16) : (unsigned short)(word & 0xffff);
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bits));
}

template <int kDims>
__global__ __launch_bounds__(kDims) void fwd_dt_cl_kernel(
    const __nv_bfloat16* __restrict__ u,      // [B, L, 256]
    const __nv_bfloat16* __restrict__ x_dbl,  // [B, L, 36]
    const __nv_bfloat16* __restrict__ dt_w,   // [256, 4]
    const float* __restrict__ A,              // [256, 16] (-exp(A_log))
    const float* __restrict__ D,              // [256]
    const __nv_bfloat16* __restrict__ z,      // [B, L, 256]
    const float* __restrict__ dt_bias,        // [256]
    __nv_bfloat16* __restrict__ out,          // [B, L, 256]
    int B, int L, bool delta_softplus)
{
    const int b = blockIdx.x;
    const int d = blockIdx.y * kDims + threadIdx.x;
    if (d >= kPreD) return;
    constexpr float kLog2e = 1.4426950408889634f;
    float A_val[kPreN];
#pragma unroll
    for (int n = 0; n < kPreN; ++n) A_val[n] = A[d * kPreN + n] * kLog2e;
    const float D_val = D[d];
    const float bias = dt_bias[d];
    float dtw[kPreR];
#pragma unroll
    for (int r = 0; r < kPreR; ++r) dtw[r] = __bfloat162float(dt_w[d * kPreR + r]);
    float h[kPreN];
#pragma unroll
    for (int n = 0; n < kPreN; ++n) h[n] = 0.f;
    const size_t row_stride = (size_t)kPreD;
    const size_t x_stride = (size_t)kPreO;
    const __nv_bfloat16* u_row = u + (size_t)b * L * row_stride + d;
    const __nv_bfloat16* z_row = z + (size_t)b * L * row_stride + d;
    const __nv_bfloat16* x_row = x_dbl + (size_t)b * L * x_stride;
    __nv_bfloat16* o_row = out + (size_t)b * L * row_stride + d;
#pragma unroll 2
    for (int t = 0; t < L; ++t) {
        const uint2* xw = reinterpret_cast<const uint2*>(x_row + (size_t)t * x_stride);
        uint2 w[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) w[k] = xw[k];
        float dv = bias;
#pragma unroll
        for (int r = 0; r < kPreR; ++r) dv += unpack_bf16(w, r) * dtw[r];
        if (delta_softplus) dv = dv <= 20.f ? logf(1.f + expf(dv)) : dv;
        const float u_val = __bfloat162float(u_row[(size_t)t * row_stride]);
        const float du = dv * u_val;
        float y = D_val * u_val;
#pragma unroll
        for (int n = 0; n < kPreN; ++n) {
            const float Bv = unpack_bf16(w, kPreR + n);
            const float Cv = unpack_bf16(w, kPreR + kPreN + n);
            const float a = exp2f(dv * A_val[n]);
            h[n] = a * h[n] + du * Bv;
            y += h[n] * Cv;
        }
        const float z_val = __bfloat162float(z_row[(size_t)t * row_stride]);
        y *= z_val / (1.f + expf(-z_val));
        o_row[(size_t)t * row_stride] = __float2bfloat16(y);
    }
}

std::vector<torch::Tensor> mamba_pre_cl(
    torch::Tensor x, torch::Tensor in_w, torch::Tensor conv_w, torch::Tensor conv_b,
    torch::Tensor xp_w, int64_t B, int64_t L) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(),
                "mamba_pre_cl: contiguous bf16 x expected");
    TORCH_CHECK(x.dim() == 3 && x.size(0) == B && x.size(1) == L && x.size(2) == 64,
                "mamba_pre_cl: x shape mismatch");
    TORCH_CHECK(in_w.is_cuda() && in_w.scalar_type() == torch::kBFloat16 && in_w.is_contiguous()
                && in_w.numel() == 512 * 64, "mamba_pre_cl: in_w shape");
    TORCH_CHECK(conv_w.is_cuda() && conv_w.scalar_type() == torch::kFloat32 && conv_w.is_contiguous()
                && conv_w.numel() == kPreD * 4, "mamba_pre_cl: conv_w shape");
    TORCH_CHECK(conv_b.is_cuda() && conv_b.scalar_type() == torch::kFloat32 && conv_b.is_contiguous()
                && conv_b.numel() == kPreD, "mamba_pre_cl: conv_b shape");
    TORCH_CHECK(xp_w.is_cuda() && xp_w.scalar_type() == torch::kBFloat16 && xp_w.is_contiguous()
                && xp_w.numel() == kPreO * kPreD, "mamba_pre_cl: xp_w shape");
    auto opts = x.options();
    auto conv_out = torch::empty({B, L, kPreD}, opts);
    auto z_out = torch::empty({B, L, kPreD}, opts);
    auto x_dbl = torch::empty({B, L, kPreO}, opts);
    const int smem = (67 * kPreS + 64 * kPreS) * 2 + (64 * kPreLd + 64 * 4) * 4 + 64 * kPreCs * 2;
    dim3 grid((int)((L + kPreL - 1) / kPreL), (int)B);
    mamba_pre_cl_kernel<<<grid, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(in_w.data_ptr<at::BFloat16>()),
        conv_w.data_ptr<float>(),
        conv_b.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(xp_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(conv_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(z_out.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(x_dbl.data_ptr<at::BFloat16>()),
        (int)B, (int)L);
    return {conv_out, z_out, x_dbl};
}

torch::Tensor fwd_dt_cl(
    torch::Tensor u, torch::Tensor x_dbl, torch::Tensor dt_w, torch::Tensor A,
    torch::Tensor D, torch::Tensor z, torch::Tensor dt_bias, bool delta_softplus) {
    TORCH_CHECK(u.is_cuda() && u.scalar_type() == torch::kBFloat16 && u.is_contiguous(),
                "fwd_dt_cl: contiguous bf16 u expected");
    TORCH_CHECK(u.dim() == 3 && u.size(2) == kPreD, "fwd_dt_cl: u shape");
    const int B = (int)u.size(0), L = (int)u.size(1);
    TORCH_CHECK(x_dbl.is_cuda() && x_dbl.scalar_type() == torch::kBFloat16 && x_dbl.is_contiguous()
                && x_dbl.dim() == 3 && x_dbl.size(0) == B && x_dbl.size(1) == L && x_dbl.size(2) == kPreO,
                "fwd_dt_cl: x_dbl shape");
    TORCH_CHECK(z.is_cuda() && z.scalar_type() == torch::kBFloat16 && z.is_contiguous()
                && z.sizes() == u.sizes(), "fwd_dt_cl: z shape");
    TORCH_CHECK(dt_w.is_cuda() && dt_w.scalar_type() == torch::kBFloat16 && dt_w.is_contiguous()
                && dt_w.numel() == kPreD * kPreR, "fwd_dt_cl: dt_w shape");
    TORCH_CHECK(A.is_cuda() && A.scalar_type() == torch::kFloat32 && A.is_contiguous()
                && A.numel() == kPreD * kPreN, "fwd_dt_cl: A shape");
    TORCH_CHECK(D.is_cuda() && D.scalar_type() == torch::kFloat32 && D.is_contiguous()
                && D.numel() == kPreD, "fwd_dt_cl: D shape");
    TORCH_CHECK(dt_bias.is_cuda() && dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous()
                && dt_bias.numel() == kPreD, "fwd_dt_cl: dt_bias shape");
    auto out = torch::empty_like(u);
    dim3 grid((int)B, kPreD / 256);
    fwd_dt_cl_kernel<256><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(u.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(x_dbl.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(dt_w.data_ptr<at::BFloat16>()),
        A.data_ptr<float>(),
        D.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(z.data_ptr<at::BFloat16>()),
        dt_bias.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        B, L, delta_softplus);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mamba_pre_cl", &mamba_pre_cl, "channel-last mamba_pre (CUDA)");
    m.def("fwd_dt_cl", &fwd_dt_cl, "channel-last sequential loop scan (CUDA)");
}
