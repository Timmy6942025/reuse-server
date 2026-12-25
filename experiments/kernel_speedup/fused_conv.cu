// Fused InstanceNorm2d + PReLU (+ DenseBlock concat / final 1x1 conv) kernels
// for RE-USE's bf16 channels_last conv stacks.
//
// The encoder/decoder conv stacks run [Conv2d -> InstanceNorm2d -> PReLU] on
// channels_last bf16 tensors and the DenseBlock concatenates each block's
// output with the growing skip tensor. The stock path pays a bf16->fp32 cast,
// a Welford reduction, an addcmul, a PReLU pass and a cat copy per block.
// These kernels compute the per-(N, C) mean/var in fp32 directly from the
// bf16 conv output (per-block fp32 partials combined in fp64), apply the
// affine + PReLU in one pass and, for the DenseBlock, write the result into
// the first C channels of the concatenated output while copying the skip
// tensor into the rest. The decoder's final 1x1 convs (and the phase
// decoder's atan2) are folded into the same pass.
//
// Rounding matches the stock CUDA bf16 path: cuDNN rounds the conv output to
// bf16 and PyTorch adds the bf16 bias in a separate add_ (fp32 opmath, one
// more bf16 rounding), so the conv bias (SPConvTranspose2d only; plain convs
// drop it because InstanceNorm2d cancels it), the norm scale/shift, the PReLU
// slope and the final conv weight/bias are rounded to bf16 before use and
// each stage rounds to bf16 like the separate kernels. (CPU autocast conv
// fuses bias in fp32 before the single output rounding, so CPU references
// differ by up to ~1 bf16 ulp.)
//
// Layouts are channels_last: [B, H, W, C] contiguous with C even and <= 64.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <vector>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxC = 64;
constexpr int kStatsBlocks = 1024;
constexpr int kApplyBlocks = 8192;

enum Mode { kPlain = 0, kCat = 1, kConv1 = 2, kPhase = 3 };

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float bf16_round(float v) {
    return __bfloat162float(__float2bfloat16(v));
}

// Per-(pixel, channel) sums and sums of squares over all pixels of one batch
// element. x: [npix, C] bf16; bias_map: [r, C] fp32 or nullptr (SP conv bias,
// added per output column w % r); partial: [gridDim.x, 2, C] fp32.
__global__ void norm_stats_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ bias_map,
    float* __restrict__ partial,
    int64_t npix, int C, int W, int r)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 2;
    const bool active = c0 < C;
    float s0 = 0.f, s1 = 0.f, q0 = 0.f, q1 = 0.f;
    const int64_t stride = (int64_t)gridDim.x * kWarps;
    for (int64_t p = (int64_t)blockIdx.x * kWarps + warp; p < npix; p += stride) {
        if (active) {
            const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(x + p * C)[lane];
            float f0 = __bfloat162float(v.x);
            float f1 = __bfloat162float(v.y);
            if (bias_map != nullptr) {
                const int k = (int)(p % W) % r;
                f0 = bf16_round(f0 + bf16_round(bias_map[k * C + c0]));
                f1 = bf16_round(f1 + bf16_round(bias_map[k * C + c0 + 1]));
            }
            s0 += f0;
            s1 += f1;
            q0 += f0 * f0;
            q1 += f1 * f1;
        }
    }
    __shared__ float smem[kWarps][2 * kMaxC];
    if (active) {
        smem[warp][c0] = s0;
        smem[warp][c0 + 1] = s1;
        smem[warp][kMaxC + c0] = q0;
        smem[warp][kMaxC + c0 + 1] = q1;
    }
    __syncthreads();
    if (threadIdx.x < C) {
        const int c = threadIdx.x;
        float s = 0.f, q = 0.f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            s += smem[w][c];
            q += smem[w][kMaxC + c];
        }
        partial[((int64_t)blockIdx.x * 2) * C + c] = s;
        partial[((int64_t)blockIdx.x * 2 + 1) * C + c] = q;
    }
}

// Combine the block partials in fp64 -> per-channel bf16-rounded scale/shift
// for y = x * scale + shift (the InstanceNorm2d affine folded in).
__global__ void norm_finalize_kernel(
    const float* __restrict__ partial,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ stats,
    int nblocks, int C, float eps, double inv_n)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    double s = 0.0, q = 0.0;
    for (int b = 0; b < nblocks; ++b) {
        s += (double)partial[((int64_t)b * 2) * C + c];
        q += (double)partial[((int64_t)b * 2 + 1) * C + c];
    }
    const double mean = s * inv_n;
    double var = q * inv_n - mean * mean;
    if (var < 0.0) var = 0.0;
    const float rstd = rsqrtf((float)var + eps);
    const float scale = rstd * weight[c];
    const float shift = bias[c] - (float)mean * scale;
    stats[c] = bf16_round(scale);
    stats[C + c] = bf16_round(shift);
}

// y = prelu(bf16(x * scale + shift)) with the stock bf16 rounding.
//   mode 0: out [npix, C]
//   mode 1: out [npix, C + S], normalized channels first then skip copied
//   mode 2: out [npix] = final 1x1 conv (dot with conv_wr + conv_br)
//   mode 3: out [npix] = atan2(conv_wi + conv_bi, conv_wr + conv_br)
__global__ void norm_prelu_apply_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ skip,
    const float* __restrict__ stats,
    const float* __restrict__ prelu_w,
    const float* __restrict__ bias_map,
    const float* __restrict__ conv_wr,
    const float* __restrict__ conv_br,
    const float* __restrict__ conv_wi,
    const float* __restrict__ conv_bi,
    __nv_bfloat16* __restrict__ out,
    int64_t npix, int C, int S, int W, int r, int mode)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c0 = lane * 2;
    const int cout = C + S;
    float sc0 = 0.f, sc1 = 0.f, sh0 = 0.f, sh1 = 0.f, pw0 = 0.f, pw1 = 0.f;
    if (c0 < C) {
        sc0 = stats[c0];
        sc1 = stats[c0 + 1];
        sh0 = stats[C + c0];
        sh1 = stats[C + c0 + 1];
        pw0 = bf16_round(prelu_w[c0]);
        pw1 = bf16_round(prelu_w[c0 + 1]);
    }
    const int64_t stride = (int64_t)gridDim.x * kWarps;
    for (int64_t p = (int64_t)blockIdx.x * kWarps + warp; p < npix; p += stride) {
        float y0 = 0.f, y1 = 0.f;
        if (c0 < C) {
            const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(x + p * C)[lane];
            float f0 = __bfloat162float(v.x);
            float f1 = __bfloat162float(v.y);
            if (bias_map != nullptr) {
                const int k = (int)(p % W) % r;
                f0 = bf16_round(f0 + bf16_round(bias_map[k * C + c0]));
                f1 = bf16_round(f1 + bf16_round(bias_map[k * C + c0 + 1]));
            }
            f0 = bf16_round(f0 * sc0 + sh0);
            f1 = bf16_round(f1 * sc1 + sh1);
            f0 = f0 > 0.f ? f0 : f0 * pw0;
            f1 = f1 > 0.f ? f1 : f1 * pw1;
            y0 = bf16_round(f0);
            y1 = bf16_round(f1);
        }
        if (mode == kPlain) {
            if (c0 < C) {
                reinterpret_cast<__nv_bfloat162*>(out + p * C)[lane] = __floats2bfloat162_rn(y0, y1);
            }
        } else if (mode == kCat) {
            if (c0 < C) {
                reinterpret_cast<__nv_bfloat162*>(out + p * cout)[lane] = __floats2bfloat162_rn(y0, y1);
            }
            if (S > 0) {
                const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(skip + p * S);
                __nv_bfloat162* dp = reinterpret_cast<__nv_bfloat162*>(out + p * cout + C);
                for (int k = lane; k < (S >> 1); k += 32) dp[k] = sp[k];
            }
        } else {
            float dot_r = 0.f, dot_i = 0.f;
            if (c0 < C) {
                dot_r = y0 * bf16_round(conv_wr[c0]) + y1 * bf16_round(conv_wr[c0 + 1]);
                if (mode == kPhase) {
                    dot_i = y0 * bf16_round(conv_wi[c0]) + y1 * bf16_round(conv_wi[c0 + 1]);
                }
            }
            dot_r = warp_sum(dot_r);
            if (mode == kPhase) dot_i = warp_sum(dot_i);
            if (lane == 0) {
                const float r_out = bf16_round(bf16_round(dot_r) + bf16_round(conv_br[0]));
                if (mode == kConv1) {
                    out[p] = __float2bfloat16(r_out);
                } else {
                    const float i_out = bf16_round(bf16_round(dot_i) + bf16_round(conv_bi[0]));
                    out[p] = __float2bfloat16(atan2f(i_out, r_out));
                }
            }
        }
    }
}

void check_affine(const torch::Tensor& t, int64_t C, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kFloat32 && t.is_contiguous() && t.numel() == C,
                name, ": fp32 contiguous [C] tensor expected");
}

void launch_norm(const torch::Tensor& x, const torch::Tensor& weight, const torch::Tensor& bias,
                 const torch::Tensor& prelu_w, double eps, const torch::Tensor& skip,
                 const torch::Tensor& bias_map, const torch::Tensor& conv_wr, const torch::Tensor& conv_br,
                 const torch::Tensor& conv_wi, const torch::Tensor& conv_bi,
                 const torch::Tensor& out, int64_t B, int64_t C, int64_t H, int64_t W, int64_t S,
                 int r, int mode) {
    auto opts_f = x.options().dtype(torch::kFloat32);
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t npix = H * W;
    const int sblocks = (int)std::min<int64_t>(kStatsBlocks, std::max<int64_t>(1, (npix + kWarps - 1) / kWarps));
    const int ablocks = (int)std::min<int64_t>(kApplyBlocks, std::max<int64_t>(1, (npix + kWarps - 1) / kWarps));
    auto partial = torch::empty({sblocks, 2, C}, opts_f);
    auto stats = torch::empty({2, C}, opts_f);
    const float* bmap = bias_map.numel() > 0 ? bias_map.data_ptr<float>() : nullptr;
    const __nv_bfloat16* skip_ptr = S > 0
        ? reinterpret_cast<const __nv_bfloat16*>(skip.data_ptr<at::BFloat16>()) : nullptr;
    const float* wr = mode >= kConv1 ? conv_wr.data_ptr<float>() : nullptr;
    const float* br = mode >= kConv1 ? conv_br.data_ptr<float>() : nullptr;
    const float* wi = mode == kPhase ? conv_wi.data_ptr<float>() : nullptr;
    const float* bi = mode == kPhase ? conv_bi.data_ptr<float>() : nullptr;
    const int64_t out_ch = mode == kCat ? (C + S) : (mode == kPlain ? C : 1);
    const int fthreads = 64;
    for (int64_t b = 0; b < B; ++b) {
        const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()) + b * npix * C;
        const __nv_bfloat16* sb = skip_ptr ? skip_ptr + b * npix * S : nullptr;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()) + b * npix * out_ch;
        norm_stats_kernel<<<sblocks, kThreads, 0, stream>>>(
            xb, bmap, partial.data_ptr<float>(), npix, (int)C, (int)W, r);
        norm_finalize_kernel<<<(int)((C + fthreads - 1) / fthreads), fthreads, 0, stream>>>(
            partial.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
            stats.data_ptr<float>(), sblocks, (int)C, (float)eps, 1.0 / (double)npix);
        norm_prelu_apply_kernel<<<ablocks, kThreads, 0, stream>>>(
            xb, sb, stats.data_ptr<float>(), prelu_w.data_ptr<float>(), bmap,
            wr, br, wi, bi, ob, npix, (int)C, (int)S, (int)W, r, mode);
    }
}

void check_x(const torch::Tensor& x, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kBFloat16, name, ": bf16 CUDA tensor expected");
    TORCH_CHECK(x.dim() == 4, name, ": [B, C, H, W] expected");
    TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast), name, ": channels_last expected");
    const int64_t C = x.size(1);
    TORCH_CHECK(C > 0 && C <= kMaxC && C % 2 == 0, name, ": even C <= 64 expected");
}

void check_bias_map(const torch::Tensor& bias_map, int64_t C, int r, const char* name) {
    if (bias_map.numel() == 0) return;
    TORCH_CHECK(bias_map.is_cuda() && bias_map.scalar_type() == torch::kFloat32 && bias_map.is_contiguous()
                && bias_map.numel() == C * r, name, ": bias_map must be fp32 [r, C]");
}

// ------------------------------------------------------------------ host API
torch::Tensor norm_prelu(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                         torch::Tensor prelu_w, double eps, torch::Tensor bias_map, int64_t r) {
    check_x(x, "norm_prelu");
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    check_affine(weight, C, "norm_prelu weight");
    check_affine(bias, C, "norm_prelu bias");
    check_affine(prelu_w, C, "norm_prelu prelu_w");
    check_bias_map(bias_map, C, (int)r, "norm_prelu");
    auto y = torch::empty({B, C, H, W}, x.options().memory_format(at::MemoryFormat::ChannelsLast));
    launch_norm(x, weight, bias, prelu_w, eps, torch::Tensor(), bias_map,
                torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
                y, B, C, H, W, 0, (int)r, kPlain);
    return y;
}

torch::Tensor norm_prelu_cat(torch::Tensor x, torch::Tensor skip, torch::Tensor weight,
                             torch::Tensor bias, torch::Tensor prelu_w, double eps) {
    check_x(x, "norm_prelu_cat");
    TORCH_CHECK(skip.is_cuda() && skip.scalar_type() == torch::kBFloat16 && skip.dim() == 4,
                "norm_prelu_cat: bf16 CUDA skip expected");
    TORCH_CHECK(skip.is_contiguous(at::MemoryFormat::ChannelsLast), "norm_prelu_cat: channels_last skip expected");
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    const int64_t S = skip.size(1);
    TORCH_CHECK(S > 0 && S % 2 == 0, "norm_prelu_cat: even skip channels expected");
    TORCH_CHECK(skip.size(0) == B && skip.size(2) == H && skip.size(3) == W, "norm_prelu_cat: skip shape mismatch");
    check_affine(weight, C, "norm_prelu_cat weight");
    check_affine(bias, C, "norm_prelu_cat bias");
    check_affine(prelu_w, C, "norm_prelu_cat prelu_w");
    auto out = torch::empty({B, C + S, H, W}, x.options().memory_format(at::MemoryFormat::ChannelsLast));
    launch_norm(x, weight, bias, prelu_w, eps, skip, torch::Tensor(),
                torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor(),
                out, B, C, H, W, S, 1, kCat);
    return out;
}

torch::Tensor norm_prelu_conv(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                              torch::Tensor prelu_w, double eps, torch::Tensor bias_map, int64_t r,
                              torch::Tensor conv_w, torch::Tensor conv_b) {
    check_x(x, "norm_prelu_conv");
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    check_affine(weight, C, "norm_prelu_conv weight");
    check_affine(bias, C, "norm_prelu_conv bias");
    check_affine(prelu_w, C, "norm_prelu_conv prelu_w");
    check_bias_map(bias_map, C, (int)r, "norm_prelu_conv");
    check_affine(conv_w, C, "norm_prelu_conv conv_w");
    check_affine(conv_b, 1, "norm_prelu_conv conv_b");
    auto out = torch::empty({B, 1, H, W}, x.options());
    launch_norm(x, weight, bias, prelu_w, eps, torch::Tensor(), bias_map,
                conv_w, conv_b, torch::Tensor(), torch::Tensor(),
                out, B, C, H, W, 0, (int)r, kConv1);
    return out;
}

torch::Tensor norm_prelu_phase(torch::Tensor x, torch::Tensor weight, torch::Tensor bias,
                               torch::Tensor prelu_w, double eps, torch::Tensor bias_map, int64_t r,
                               torch::Tensor wr, torch::Tensor br, torch::Tensor wi, torch::Tensor bi) {
    check_x(x, "norm_prelu_phase");
    const int64_t B = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
    check_affine(weight, C, "norm_prelu_phase weight");
    check_affine(bias, C, "norm_prelu_phase bias");
    check_affine(prelu_w, C, "norm_prelu_phase prelu_w");
    check_bias_map(bias_map, C, (int)r, "norm_prelu_phase");
    check_affine(wr, C, "norm_prelu_phase wr");
    check_affine(br, 1, "norm_prelu_phase br");
    check_affine(wi, C, "norm_prelu_phase wi");
    check_affine(bi, 1, "norm_prelu_phase bi");
    auto out = torch::empty({B, 1, H, W}, x.options());
    launch_norm(x, weight, bias, prelu_w, eps, torch::Tensor(), bias_map,
                wr, br, wi, bi, out, B, C, H, W, 0, (int)r, kPhase);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("norm_prelu", &norm_prelu, "fused InstanceNorm2d + PReLU (CUDA)");
    m.def("norm_prelu_cat", &norm_prelu_cat, "fused InstanceNorm2d + PReLU + channel concat (CUDA)");
    m.def("norm_prelu_conv", &norm_prelu_conv, "fused InstanceNorm2d + PReLU + 1x1 conv (CUDA)");
    m.def("norm_prelu_phase", &norm_prelu_phase, "fused InstanceNorm2d + PReLU + phase convs + atan2 (CUDA)");
}
