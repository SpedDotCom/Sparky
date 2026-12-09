// SM121 (GB10, compute capability 12.1) fused decode kernels for recurrent-depth looping:
//   1. fused_grouped_rmsnorm_bf16: multi-stream (hc_count >= 1) independent GroupedRMSNorm with
//      FP32 accumulation and vectorized 128-bit (uint4) BF16 loads/stores.
//   2. fused_hc_norm_gate_mix_epilogue: single-streaming-pass epilogue for HCWorkspaceEntry
//      (out = anchor + gs_eff * (s_hat - anchor) + gm * delta, supporting raw or pre-tanh gs)
//      and HCCrossPassMixer (out = x + dk * x + g * delta).
//   3. fused_hc_workspace_entry_and_mix & fused_hc_cross_pass_mixer: end-to-end small-M (M = 1..16)
//      fused entry/mixer pipelines with 128B-coalesced up-projection epilogues, optional
//      caller-owned static scratch buffers (zero at::empty during CUDA Graph capture), and
//      optional gs_pre_tanh for pre-folded sidecars.
//
// Build contract:
//   * Compiled with -O3 --prec-div=true --prec-sqrt=true (fast-math strictly OFF).
//   * Programmatic dependent launch strictly OFF (zero dependent-launch PTX).
//   * Explicit BF16 intrinsics only (compatible with -D__CUDA_NO_BFLOAT16_CONVERSIONS__).

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Optional.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int MAX_M_TILE = 16;

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <typename T>
__device__ __forceinline__ float to_fp32(T v);

template <>
__device__ __forceinline__ float to_fp32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_fp32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_fp32(float v);

template <>
__device__ __forceinline__ float from_fp32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_fp32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        const float2 f2 = __bfloat1622float2(b2);
        v[2 * i] = f2.x;
        v[2 * i + 1] = f2.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
        w[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

template <typename W_T>
__device__ __forceinline__ void load_w8_aligned(const W_T* __restrict__ p, float (&w)[8]);

template <>
__device__ __forceinline__ void load_w8_aligned<float>(const float* __restrict__ p, float (&w)[8]) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p));
    const float4 b = __ldg(reinterpret_cast<const float4*>(p + 4));
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
}

template <>
__device__ __forceinline__ void load_w8_aligned<__nv_bfloat16>(const __nv_bfloat16* __restrict__ p, float (&w)[8]) {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(p));
    unpack_bf16x8(u, w);
}

__device__ __forceinline__ void store_fp32x8_aligned(float* __restrict__ p, const float (&v)[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* warp_smem) {
    constexpr int WARPS = BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum(v);
    if constexpr (WARPS == 1) {
        return v;
    } else {
        if (lane == 0) {
            warp_smem[warp] = v;
        }
        __syncthreads();
        float total = 0.0f;
        if (warp == 0) {
            total = (lane < WARPS) ? warp_smem[lane] : 0.0f;
            total = warp_sum(total);
            if (lane == 0) {
                warp_smem[0] = total;
            }
        }
        __syncthreads();
        return warp_smem[0];
    }
}

// =============================================================================
// 1. Fused GroupedRMSNorm (4-stream independent RMSNorm)
// =============================================================================

// Fast single-pass register-cached uint4 BF16 kernel for D <= BLOCK * MAX_REG * 8 (covers D=2560).
template <typename W_T, int BLOCK, int MAX_REG, typename OUT_T>
__global__ void __launch_bounds__(BLOCK) grouped_rmsnorm_bf16_vec_reg_kernel(
    const __nv_bfloat16* __restrict__ x,
    const W_T* __restrict__ w,
    OUT_T* __restrict__ y,
    int hc_count,
    int D,
    float eps) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int vec_d = D >> 3;
    const size_t base = (size_t)row * (size_t)(hc_count * D) + (size_t)s * (size_t)D;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x + base);
    const W_T* __restrict__ w_s = w + (size_t)s * (size_t)D;

    uint4 x_reg[MAX_REG];
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_REG; ++i) {
        const int v = tid + i * BLOCK;
        if (v < vec_d) {
            const uint4 u = __ldg(x_u4 + v);
            x_reg[i] = u;
            float vals[8];
            unpack_bf16x8(u, vals);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_sq = fmaf(vals[j], vals[j], sum_sq);
            }
        }
    }

    __shared__ float warp_smem[BLOCK / 32];
    const float total_sq = block_sum<BLOCK>(sum_sq, warp_smem);
    const float inv_rms = 1.0f / sqrtf(total_sq / (float)D + eps);

#pragma unroll
    for (int i = 0; i < MAX_REG; ++i) {
        const int v = tid + i * BLOCK;
        if (v < vec_d) {
            float vals[8];
            float wv[8];
            float outv[8];
            unpack_bf16x8(x_reg[i], vals);
            load_w8_aligned<W_T>(w_s + (size_t)v * 8, wv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                outv[j] = (vals[j] * inv_rms) * wv[j];
            }
            if constexpr (std::is_same_v<OUT_T, __nv_bfloat16>) {
                uint4* __restrict__ y_u4 = reinterpret_cast<uint4*>(y + base);
                y_u4[v] = pack_bf16x8(outv);
            } else {
                store_fp32x8_aligned(y + base + (size_t)v * 8, outv);
            }
        }
    }
}

// 2-pass uint4 BF16 kernel for very large D > 4096.
template <typename W_T, int BLOCK, typename OUT_T>
__global__ void __launch_bounds__(BLOCK) grouped_rmsnorm_bf16_vec_2pass_kernel(
    const __nv_bfloat16* __restrict__ x,
    const W_T* __restrict__ w,
    OUT_T* __restrict__ y,
    int hc_count,
    int D,
    float eps) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int vec_d = D >> 3;
    const size_t base = (size_t)row * (size_t)(hc_count * D) + (size_t)s * (size_t)D;
    const uint4* __restrict__ x_u4 = reinterpret_cast<const uint4*>(x + base);
    const W_T* __restrict__ w_s = w + (size_t)s * (size_t)D;

    float sum_sq = 0.0f;
    for (int v = tid; v < vec_d; v += BLOCK) {
        float vals[8];
        unpack_bf16x8(__ldg(x_u4 + v), vals);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum_sq = fmaf(vals[j], vals[j], sum_sq);
        }
    }

    __shared__ float warp_smem[BLOCK / 32];
    const float total_sq = block_sum<BLOCK>(sum_sq, warp_smem);
    const float inv_rms = 1.0f / sqrtf(total_sq / (float)D + eps);

    for (int v = tid; v < vec_d; v += BLOCK) {
        float vals[8];
        float wv[8];
        float outv[8];
        unpack_bf16x8(__ldg(x_u4 + v), vals);
        load_w8_aligned<W_T>(w_s + (size_t)v * 8, wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            outv[j] = (vals[j] * inv_rms) * wv[j];
        }
        if constexpr (std::is_same_v<OUT_T, __nv_bfloat16>) {
            uint4* __restrict__ y_u4 = reinterpret_cast<uint4*>(y + base);
            y_u4[v] = pack_bf16x8(outv);
        } else {
            store_fp32x8_aligned(y + base + (size_t)v * 8, outv);
        }
    }
}

// General scalar kernel supporting FP32/BF16 input, FP32/BF16 weight, FP32/BF16 output, any D.
template <typename X_T, typename W_T, typename OUT_T, int BLOCK>
__global__ void __launch_bounds__(BLOCK) grouped_rmsnorm_generic_kernel(
    const X_T* __restrict__ x,
    const W_T* __restrict__ w,
    OUT_T* __restrict__ y,
    int hc_count,
    int D,
    float eps) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = (size_t)row * (size_t)(hc_count * D) + (size_t)s * (size_t)D;
    const X_T* __restrict__ x_s = x + base;
    const W_T* __restrict__ w_s = w + (size_t)s * (size_t)D;
    OUT_T* __restrict__ y_s = y + base;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += BLOCK) {
        const float xv = to_fp32(x_s[d]);
        sum_sq = fmaf(xv, xv, sum_sq);
    }

    __shared__ float warp_smem[BLOCK / 32];
    const float total_sq = block_sum<BLOCK>(sum_sq, warp_smem);
    const float inv_rms = 1.0f / sqrtf(total_sq / (float)D + eps);

    for (int d = tid; d < D; d += BLOCK) {
        const float outv = (to_fp32(x_s[d]) * inv_rms) * to_fp32(w_s[d]);
        y_s[d] = from_fp32<OUT_T>(outv);
    }
}

template <typename OUT_T>
void dispatch_grouped_rmsnorm(
    const at::Tensor& x,
    const at::Tensor& w,
    at::Tensor& y,
    int hc_count,
    float eps,
    cudaStream_t stream) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int D = H / hc_count;
    if (M == 0) return;

    const dim3 grid((unsigned)hc_count, (unsigned)M);
    const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
    const bool w_bf16 = (w.scalar_type() == at::kBFloat16);
    const bool vec_ok = x_bf16 && (D % 8 == 0) &&
                        is_aligned16(x.data_ptr()) &&
                        is_aligned16(w.data_ptr()) &&
                        is_aligned16(y.data_ptr());

    if (vec_ok) {
        auto launch_vec = [&](auto* w_ptr) {
            using W_T = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
            const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
            auto* y_ptr = reinterpret_cast<OUT_T*>(y.data_ptr());
            if (D <= 256) {
                grouped_rmsnorm_bf16_vec_reg_kernel<W_T, 32, 1, OUT_T><<<grid, 32, 0, stream>>>(
                    x_ptr, w_ptr, y_ptr, hc_count, D, eps);
            } else if (D <= 4096) {
                grouped_rmsnorm_bf16_vec_reg_kernel<W_T, 128, 4, OUT_T><<<grid, 128, 0, stream>>>(
                    x_ptr, w_ptr, y_ptr, hc_count, D, eps);
            } else {
                grouped_rmsnorm_bf16_vec_2pass_kernel<W_T, 256, OUT_T><<<grid, 256, 0, stream>>>(
                    x_ptr, w_ptr, y_ptr, hc_count, D, eps);
            }
        };
        if (w_bf16) {
            launch_vec(reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()));
        } else {
            launch_vec(w.data_ptr<float>());
        }
        return;
    }

    auto launch_gen = [&](auto* x_ptr, auto* w_ptr) {
        using X_T = std::remove_const_t<std::remove_pointer_t<decltype(x_ptr)>>;
        using W_T = std::remove_const_t<std::remove_pointer_t<decltype(w_ptr)>>;
        auto* y_ptr = reinterpret_cast<OUT_T*>(y.data_ptr());
        if (D <= 128) {
            grouped_rmsnorm_generic_kernel<X_T, W_T, OUT_T, 32><<<grid, 32, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, hc_count, D, eps);
        } else {
            grouped_rmsnorm_generic_kernel<X_T, W_T, OUT_T, 128><<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, hc_count, D, eps);
        }
    };

    if (x_bf16 && w_bf16) {
        launch_gen(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()));
    } else if (x_bf16 && !w_bf16) {
        launch_gen(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<float>());
    } else if (!x_bf16 && w_bf16) {
        launch_gen(x.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()));
    } else {
        launch_gen(x.data_ptr<float>(), w.data_ptr<float>());
    }
}

// =============================================================================
// 2. Single-Pass Streaming Epilogue (HCWorkspaceEntry & HCCrossPassMixer)
// =============================================================================

// Vectorized 8-element streaming epilogue for BF16 IO + FP32 gates (128 threads/CTA -> 100% SM121 occupancy).
template <typename SHAT_T, typename DELTA_T, bool IS_ENTRY>
__global__ void __launch_bounds__(128) hc_epilogue_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x_or_anchor,
    const SHAT_T* __restrict__ s_hat,
    const DELTA_T* __restrict__ delta,
    const float* __restrict__ ga_base,
    const float* __restrict__ ga_pass,
    const float* __restrict__ ga_rem,
    const float* __restrict__ gb_base,
    const float* __restrict__ gb_pass,
    const float* __restrict__ gb_rem,
    __nv_bfloat16* __restrict__ out,
    int M,
    int H,
    bool gs_pre_tanh) {
    const int vec_h = H >> 3;
    const int v = blockIdx.x * 128 + threadIdx.x;
    if (v >= vec_h) return;
    const int m0 = blockIdx.y * MAX_M_TILE;
    const int m_cnt = min(MAX_M_TILE, M - m0);
    const int h0 = v << 3;

    float ga[8], gb[8];
    load_w8_aligned<float>(ga_base + h0, ga);
    if (ga_pass != nullptr) {
        float tmp[8];
        load_w8_aligned<float>(ga_pass + h0, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) ga[j] += tmp[j];
    }
    if (ga_rem != nullptr) {
        float tmp[8];
        load_w8_aligned<float>(ga_rem + h0, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) ga[j] += tmp[j];
    }
    if constexpr (IS_ENTRY) {
        if (!gs_pre_tanh) {
#pragma unroll
            for (int j = 0; j < 8; ++j) ga[j] = tanhf(ga[j]);
        }
    }

    load_w8_aligned<float>(gb_base + h0, gb);
    if (gb_pass != nullptr) {
        float tmp[8];
        load_w8_aligned<float>(gb_pass + h0, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) gb[j] += tmp[j];
    }
    if (gb_rem != nullptr) {
        float tmp[8];
        load_w8_aligned<float>(gb_rem + h0, tmp);
#pragma unroll
        for (int j = 0; j < 8; ++j) gb[j] += tmp[j];
    }

    for (int m = 0; m < m_cnt; ++m) {
        const size_t row_off = (size_t)(m0 + m) * (size_t)H + (size_t)h0;
        float xv[8], dv[8], ov[8];
        unpack_bf16x8(__ldg(reinterpret_cast<const uint4*>(x_or_anchor + row_off)), xv);
        load_w8_aligned<DELTA_T>(delta + row_off, dv);
        if constexpr (IS_ENTRY) {
            float sv[8];
            load_w8_aligned<SHAT_T>(s_hat + row_off, sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] = xv[j] + ga[j] * (sv[j] - xv[j]) + gb[j] * dv[j];
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ov[j] = xv[j] + ga[j] * xv[j] + gb[j] * dv[j];
            }
        }
        *reinterpret_cast<uint4*>(out + row_off) = pack_bf16x8(ov);
    }
}

// Generic scalar epilogue supporting any dtype combination (BF16/FP32) and any H.
template <typename IO_T, typename SHAT_T, typename DELTA_T, bool IS_ENTRY>
__global__ void __launch_bounds__(128) hc_epilogue_generic_kernel(
    const IO_T* __restrict__ x_or_anchor,
    const SHAT_T* __restrict__ s_hat,
    const DELTA_T* __restrict__ delta,
    const float* __restrict__ ga_base,
    const float* __restrict__ ga_pass,
    const float* __restrict__ ga_rem,
    const float* __restrict__ gb_base,
    const float* __restrict__ gb_pass,
    const float* __restrict__ gb_rem,
    IO_T* __restrict__ out,
    int M,
    int H,
    bool gs_pre_tanh) {
    const int h = blockIdx.x * 128 + threadIdx.x;
    if (h >= H) return;
    const int m0 = blockIdx.y * MAX_M_TILE;
    const int m_cnt = min(MAX_M_TILE, M - m0);

    float ga = ga_base[h];
    if (ga_pass != nullptr) ga += ga_pass[h];
    if (ga_rem != nullptr) ga += ga_rem[h];
    if constexpr (IS_ENTRY) {
        if (!gs_pre_tanh) ga = tanhf(ga);
    }

    float gb = gb_base[h];
    if (gb_pass != nullptr) gb += gb_pass[h];
    if (gb_rem != nullptr) gb += gb_rem[h];

    for (int m = 0; m < m_cnt; ++m) {
        const size_t idx = (size_t)(m0 + m) * (size_t)H + (size_t)h;
        const float xf = to_fp32(x_or_anchor[idx]);
        const float df = to_fp32(delta[idx]);
        float res;
        if constexpr (IS_ENTRY) {
            const float sf = to_fp32(s_hat[idx]);
            res = xf + ga * (sf - xf) + gb * df;
        } else {
            res = xf + ga * xf + gb * df;
        }
        out[idx] = from_fp32<IO_T>(res);
    }
}

// =============================================================================
// 3. End-to-End Small-M Fused HCWorkspaceEntry & HCCrossPassMixer Kernels
// =============================================================================

// Step 1 of HCWorkspaceEntry: single-pass register-cached uint4 read of anchor & s_prev,
// producing cat [M, 2*H] = [ns, na] in FP32 plus per-(row, stream) rms_a & inv_rms_s.
template <typename W_T, int BLOCK, int MAX_REG>
__global__ void __launch_bounds__(BLOCK) hc_entry_prep_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ anchor,
    const __nv_bfloat16* __restrict__ s_prev,
    const W_T* __restrict__ norm_s_w,
    const W_T* __restrict__ norm_a_w,
    float* __restrict__ cat_out,
    float* __restrict__ rms_a_out,
    float* __restrict__ inv_rms_s_out,
    int hc_count,
    int D,
    float eps) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int H = hc_count * D;
    const int vec_d = D >> 3;
    const size_t base = (size_t)row * (size_t)H + (size_t)s * (size_t)D;
    const uint4* __restrict__ a_u4 = reinterpret_cast<const uint4*>(anchor + base);
    const uint4* __restrict__ s_u4 = reinterpret_cast<const uint4*>(s_prev + base);
    const W_T* __restrict__ ws_ptr = norm_s_w + (size_t)s * (size_t)D;
    const W_T* __restrict__ wa_ptr = norm_a_w + (size_t)s * (size_t)D;

    uint4 a_reg[MAX_REG];
    uint4 s_reg[MAX_REG];
    float sum_a = 0.0f;
    float sum_s = 0.0f;

#pragma unroll
    for (int i = 0; i < MAX_REG; ++i) {
        const int v = tid + i * BLOCK;
        if (v < vec_d) {
            const uint4 ua = __ldg(a_u4 + v);
            const uint4 us = __ldg(s_u4 + v);
            a_reg[i] = ua;
            s_reg[i] = us;
            float av[8], sv[8];
            unpack_bf16x8(ua, av);
            unpack_bf16x8(us, sv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sum_a = fmaf(av[j], av[j], sum_a);
                sum_s = fmaf(sv[j], sv[j], sum_s);
            }
        }
    }

    __shared__ float smem_a[BLOCK / 32];
    __shared__ float smem_s[BLOCK / 32];
    const float tot_a = block_sum<BLOCK>(sum_a, smem_a);
    const float tot_s = block_sum<BLOCK>(sum_s, smem_s);
    const float rms_a = sqrtf(tot_a / (float)D + eps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = 1.0f / sqrtf(tot_s / (float)D + eps);

    if (tid == 0) {
        rms_a_out[(size_t)row * (size_t)hc_count + (size_t)s] = rms_a;
        inv_rms_s_out[(size_t)row * (size_t)hc_count + (size_t)s] = inv_rms_s;
    }

    float* __restrict__ ns_out = cat_out + (size_t)row * (size_t)(2 * H) + (size_t)s * (size_t)D;
    float* __restrict__ na_out = ns_out + (size_t)H;

#pragma unroll
    for (int i = 0; i < MAX_REG; ++i) {
        const int v = tid + i * BLOCK;
        if (v < vec_d) {
            float av[8], sv[8], wa[8], ws[8], ns[8], na[8];
            unpack_bf16x8(a_reg[i], av);
            unpack_bf16x8(s_reg[i], sv);
            load_w8_aligned<W_T>(ws_ptr + (size_t)v * 8, ws);
            load_w8_aligned<W_T>(wa_ptr + (size_t)v * 8, wa);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                ns[j] = (sv[j] * inv_rms_s) * ws[j];
                na[j] = (av[j] * inv_rms_a) * wa[j];
            }
            store_fp32x8_aligned(ns_out + (size_t)v * 8, ns);
            store_fp32x8_aligned(na_out + (size_t)v * 8, na);
        }
    }
}

template <typename IO_T, typename W_T, int BLOCK>
__global__ void __launch_bounds__(BLOCK) hc_entry_prep_generic_kernel(
    const IO_T* __restrict__ anchor,
    const IO_T* __restrict__ s_prev,
    const W_T* __restrict__ norm_s_w,
    const W_T* __restrict__ norm_a_w,
    float* __restrict__ cat_out,
    float* __restrict__ rms_a_out,
    float* __restrict__ inv_rms_s_out,
    int hc_count,
    int D,
    float eps) {
    const int s = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int H = hc_count * D;
    const size_t base = (size_t)row * (size_t)H + (size_t)s * (size_t)D;
    const IO_T* __restrict__ a_s = anchor + base;
    const IO_T* __restrict__ s_s = s_prev + base;
    const W_T* __restrict__ ws_ptr = norm_s_w + (size_t)s * (size_t)D;
    const W_T* __restrict__ wa_ptr = norm_a_w + (size_t)s * (size_t)D;

    float sum_a = 0.0f;
    float sum_s = 0.0f;
    for (int d = tid; d < D; d += BLOCK) {
        const float af = to_fp32(a_s[d]);
        const float sf = to_fp32(s_s[d]);
        sum_a = fmaf(af, af, sum_a);
        sum_s = fmaf(sf, sf, sum_s);
    }

    __shared__ float smem_a[BLOCK / 32];
    __shared__ float smem_s[BLOCK / 32];
    const float tot_a = block_sum<BLOCK>(sum_a, smem_a);
    const float tot_s = block_sum<BLOCK>(sum_s, smem_s);
    const float rms_a = sqrtf(tot_a / (float)D + eps);
    const float inv_rms_a = 1.0f / rms_a;
    const float inv_rms_s = 1.0f / sqrtf(tot_s / (float)D + eps);

    if (tid == 0) {
        rms_a_out[(size_t)row * (size_t)hc_count + (size_t)s] = rms_a;
        inv_rms_s_out[(size_t)row * (size_t)hc_count + (size_t)s] = inv_rms_s;
    }

    float* __restrict__ ns_out = cat_out + (size_t)row * (size_t)(2 * H) + (size_t)s * (size_t)D;
    float* __restrict__ na_out = ns_out + (size_t)H;

    for (int d = tid; d < D; d += BLOCK) {
        ns_out[d] = (to_fp32(s_s[d]) * inv_rms_s) * to_fp32(ws_ptr[d]);
        na_out[d] = (to_fp32(a_s[d]) * inv_rms_a) * to_fp32(wa_ptr[d]);
    }
}

// Step 2: Small-M down-projection z [M, r] = u [M, K] @ A [r, K]^T in FP32.
// Grid: (r, ceil(M / MAX_M_TILE)), Block: 256 (8 warps).
// Uses 128-bit vectorized loads (uint4 for BF16 A, float4 for FP32 A and u).
template <typename W_T>
__global__ void __launch_bounds__(256) hc_small_m_downproj_kernel(
    const float* __restrict__ u,
    const W_T* __restrict__ A,
    float* __restrict__ z,
    int M,
    int K,
    int r,
    bool vec_ok) {
    const int rr = blockIdx.x;
    const int m0 = blockIdx.y * MAX_M_TILE;
    const int m_cnt = min(MAX_M_TILE, M - m0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const W_T* __restrict__ a_row = A + (size_t)rr * (size_t)K;
    float acc[MAX_M_TILE];
#pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    if (vec_ok) {
        if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
            const int vec8_k = K >> 3;
            const uint4* __restrict__ a_u4 = reinterpret_cast<const uint4*>(a_row);
            for (int vk = tid; vk < vec8_k; vk += 256) {
                float av[8];
                unpack_bf16x8(__ldg(a_u4 + vk), av);
                const int f4_idx = vk << 1;
                for (int m = 0; m < m_cnt; ++m) {
                    const float4* __restrict__ u_f4 =
                        reinterpret_cast<const float4*>(u + (size_t)(m0 + m) * (size_t)K);
                    const float4 uv0 = __ldg(u_f4 + f4_idx);
                    const float4 uv1 = __ldg(u_f4 + f4_idx + 1);
                    acc[m] = fmaf(uv0.x, av[0], acc[m]);
                    acc[m] = fmaf(uv0.y, av[1], acc[m]);
                    acc[m] = fmaf(uv0.z, av[2], acc[m]);
                    acc[m] = fmaf(uv0.w, av[3], acc[m]);
                    acc[m] = fmaf(uv1.x, av[4], acc[m]);
                    acc[m] = fmaf(uv1.y, av[5], acc[m]);
                    acc[m] = fmaf(uv1.z, av[6], acc[m]);
                    acc[m] = fmaf(uv1.w, av[7], acc[m]);
                }
            }
        } else {
            const int vec4_k = K >> 2;
            const float4* __restrict__ a_f4 = reinterpret_cast<const float4*>(a_row);
            for (int vk = tid; vk < vec4_k; vk += 256) {
                const float4 af = __ldg(a_f4 + vk);
                for (int m = 0; m < m_cnt; ++m) {
                    const float4 uv =
                        __ldg(reinterpret_cast<const float4*>(u + (size_t)(m0 + m) * (size_t)K) + vk);
                    acc[m] = fmaf(uv.x, af.x, acc[m]);
                    acc[m] = fmaf(uv.y, af.y, acc[m]);
                    acc[m] = fmaf(uv.z, af.z, acc[m]);
                    acc[m] = fmaf(uv.w, af.w, acc[m]);
                }
            }
        }
    } else {
        for (int k = tid; k < K; k += 256) {
            const float av = to_fp32(a_row[k]);
            for (int m = 0; m < m_cnt; ++m) {
                acc[m] = fmaf(u[(size_t)(m0 + m) * (size_t)K + (size_t)k], av, acc[m]);
            }
        }
    }

    __shared__ float s_warp[8][MAX_M_TILE];
    for (int m = 0; m < m_cnt; ++m) {
        const float wv = warp_sum(acc[m]);
        if (lane == 0) {
            s_warp[warp][m] = wv;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < m_cnt) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_warp[w][lane];
        }
        z[(size_t)(m0 + lane) * (size_t)r + (size_t)rr] = tot;
    }
}

// Step 3 of HCWorkspaceEntry: 128B-coalesced z @ entry_b^T + s_hat + gs/gm residual gate.
// Grid: (ceil(H / 32), ceil(M / m_tile)), Block: 256 (32 output channels/CTA, 8 threads/channel).
// Each 8-thread sub-warp loads 8 x 16B = 128B (1 exact cache line) of entry_b[h, :] per step,
// reduces across 8 lanes via 3 warp shuffles, stages s_acc[m][32] in SMEM, and writes back with
// 32-lane coalesced warps across output channels.
template <typename IO_T, typename W_T, typename NW_T>
__global__ void __launch_bounds__(256) hc_entry_upproj_epilogue_kernel(
    const IO_T* __restrict__ anchor,
    const IO_T* __restrict__ s_prev,
    const NW_T* __restrict__ norm_s_w,
    const float* __restrict__ rms_a_buf,
    const float* __restrict__ inv_rms_s_buf,
    const float* __restrict__ z,
    const W_T* __restrict__ entry_b,
    const float* __restrict__ gs_base,
    const float* __restrict__ gs_pass,
    const float* __restrict__ gs_rem,
    const float* __restrict__ gm_base,
    const float* __restrict__ gm_pass,
    const float* __restrict__ gm_rem,
    IO_T* __restrict__ out,
    int M,
    int H,
    int hc_count,
    int D,
    int r,
    int m_tile,
    bool vec_b_ok,
    bool gs_pre_tanh) {
    extern __shared__ float s_z[];
    __shared__ float s_acc[MAX_M_TILE][33];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * m_tile;
    const int m_cnt = min(m_tile, M - m0);
    const int total_z = m_cnt * r;

    for (int idx = tid; idx < total_z; idx += 256) {
        const int lm = idx / r;
        const int lk = idx - lm * r;
        s_z[idx] = z[(size_t)(m0 + lm) * (size_t)r + (size_t)lk];
    }
    __syncthreads();

    const int h_base = blockIdx.x * 32;
    const int local_h = tid >> 3;  // 0..31
    const int sub = tid & 7;       // 0..7
    const int h = h_base + local_h;

    float acc[MAX_M_TILE];
#pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    if (h < H) {
        const W_T* __restrict__ b_row = entry_b + (size_t)h * (size_t)r;
        if (vec_b_ok) {
            if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
                const int vec8_r = r >> 3;
                const uint4* __restrict__ b_u4 = reinterpret_cast<const uint4*>(b_row);
                for (int kv = sub; kv < vec8_r; kv += 8) {
                    float bv[8];
                    unpack_bf16x8(__ldg(b_u4 + kv), bv);
                    const int k0 = kv << 3;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float* __restrict__ zm = s_z + m * r + k0;
                        const float4 z0 = *reinterpret_cast<const float4*>(zm);
                        const float4 z1 = *reinterpret_cast<const float4*>(zm + 4);
                        acc[m] = fmaf(z0.x, bv[0], acc[m]);
                        acc[m] = fmaf(z0.y, bv[1], acc[m]);
                        acc[m] = fmaf(z0.z, bv[2], acc[m]);
                        acc[m] = fmaf(z0.w, bv[3], acc[m]);
                        acc[m] = fmaf(z1.x, bv[4], acc[m]);
                        acc[m] = fmaf(z1.y, bv[5], acc[m]);
                        acc[m] = fmaf(z1.z, bv[6], acc[m]);
                        acc[m] = fmaf(z1.w, bv[7], acc[m]);
                    }
                }
            } else {
                const int vec4_r = r >> 2;
                const float4* __restrict__ b_f4 = reinterpret_cast<const float4*>(b_row);
                for (int kv = sub; kv < vec4_r; kv += 8) {
                    const float4 bf = __ldg(b_f4 + kv);
                    const int k0 = kv << 2;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float4 zv = *reinterpret_cast<const float4*>(s_z + m * r + k0);
                        acc[m] = fmaf(zv.x, bf.x, acc[m]);
                        acc[m] = fmaf(zv.y, bf.y, acc[m]);
                        acc[m] = fmaf(zv.z, bf.z, acc[m]);
                        acc[m] = fmaf(zv.w, bf.w, acc[m]);
                    }
                }
            }
        } else {
            for (int k = sub; k < r; k += 8) {
                const float bv = to_fp32(b_row[k]);
                for (int m = 0; m < m_cnt; ++m) {
                    acc[m] = fmaf(s_z[m * r + k], bv, acc[m]);
                }
            }
        }
    }

    // 8-lane sub-warp butterfly reduction across all 32 warp lanes.
    for (int m = 0; m < m_cnt; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub == 0) {
            s_acc[m][local_h] = v;
        }
    }
    __syncthreads();

    // Coalesced epilogue across 32 contiguous channels; warps cooperatively cover m = 0..m_cnt-1.
    const int ep_h = h_base + lane;
    if (ep_h >= H || warp >= m_cnt) return;

    float gs = gs_base[ep_h];
    if (gs_pass != nullptr) gs += gs_pass[ep_h];
    if (gs_rem != nullptr) gs += gs_rem[ep_h];
    if (!gs_pre_tanh) gs = tanhf(gs);

    float gm = gm_base[ep_h];
    if (gm_pass != nullptr) gm += gm_pass[ep_h];
    if (gm_rem != nullptr) gm += gm_rem[ep_h];

    const float ws = to_fp32(norm_s_w[ep_h]);
    const int s_idx = ep_h / D;

    for (int m = warp; m < m_cnt; m += 8) {
        const int row = m0 + m;
        const size_t idx = (size_t)row * (size_t)H + (size_t)ep_h;
        const float af = to_fp32(anchor[idx]);
        const float sf = to_fp32(s_prev[idx]);
        const float inv_s = inv_rms_s_buf[(size_t)row * (size_t)hc_count + (size_t)s_idx];
        const float rms_a = rms_a_buf[(size_t)row * (size_t)hc_count + (size_t)s_idx];
        const float s_hat = ((sf * inv_s) * ws) * rms_a;
        const float res = af + gs * (s_hat - af) + gm * s_acc[m][lane];
        out[idx] = from_fp32<IO_T>(res);
    }
}

// Step 3 of HCCrossPassMixer: 128B-coalesced z @ mix_b^T + dk * x + g * delta (32 ch/CTA, 8 threads/ch).
template <typename IO_T, typename W_T>
__global__ void __launch_bounds__(256) hc_mixer_upproj_epilogue_kernel(
    const IO_T* __restrict__ x,
    const float* __restrict__ z,
    const W_T* __restrict__ mix_b,
    const float* __restrict__ g_base,
    const float* __restrict__ g_pass,
    const float* __restrict__ g_rem,
    const float* __restrict__ dk_base,
    const float* __restrict__ dk_pass,
    const float* __restrict__ dk_rem,
    IO_T* __restrict__ out,
    int M,
    int H,
    int r,
    int m_tile,
    bool vec_b_ok) {
    extern __shared__ float s_z[];
    __shared__ float s_acc[MAX_M_TILE][33];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * m_tile;
    const int m_cnt = min(m_tile, M - m0);
    const int total_z = m_cnt * r;

    for (int idx = tid; idx < total_z; idx += 256) {
        const int lm = idx / r;
        const int lk = idx - lm * r;
        s_z[idx] = z[(size_t)(m0 + lm) * (size_t)r + (size_t)lk];
    }
    __syncthreads();

    const int h_base = blockIdx.x * 32;
    const int local_h = tid >> 3;  // 0..31
    const int sub = tid & 7;       // 0..7
    const int h = h_base + local_h;

    float acc[MAX_M_TILE];
#pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    if (h < H) {
        const W_T* __restrict__ b_row = mix_b + (size_t)h * (size_t)r;
        if (vec_b_ok) {
            if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
                const int vec8_r = r >> 3;
                const uint4* __restrict__ b_u4 = reinterpret_cast<const uint4*>(b_row);
                for (int kv = sub; kv < vec8_r; kv += 8) {
                    float bv[8];
                    unpack_bf16x8(__ldg(b_u4 + kv), bv);
                    const int k0 = kv << 3;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float* __restrict__ zm = s_z + m * r + k0;
                        const float4 z0 = *reinterpret_cast<const float4*>(zm);
                        const float4 z1 = *reinterpret_cast<const float4*>(zm + 4);
                        acc[m] = fmaf(z0.x, bv[0], acc[m]);
                        acc[m] = fmaf(z0.y, bv[1], acc[m]);
                        acc[m] = fmaf(z0.z, bv[2], acc[m]);
                        acc[m] = fmaf(z0.w, bv[3], acc[m]);
                        acc[m] = fmaf(z1.x, bv[4], acc[m]);
                        acc[m] = fmaf(z1.y, bv[5], acc[m]);
                        acc[m] = fmaf(z1.z, bv[6], acc[m]);
                        acc[m] = fmaf(z1.w, bv[7], acc[m]);
                    }
                }
            } else {
                const int vec4_r = r >> 2;
                const float4* __restrict__ b_f4 = reinterpret_cast<const float4*>(b_row);
                for (int kv = sub; kv < vec4_r; kv += 8) {
                    const float4 bf = __ldg(b_f4 + kv);
                    const int k0 = kv << 2;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float4 zv = *reinterpret_cast<const float4*>(s_z + m * r + k0);
                        acc[m] = fmaf(zv.x, bf.x, acc[m]);
                        acc[m] = fmaf(zv.y, bf.y, acc[m]);
                        acc[m] = fmaf(zv.z, bf.z, acc[m]);
                        acc[m] = fmaf(zv.w, bf.w, acc[m]);
                    }
                }
            }
        } else {
            for (int k = sub; k < r; k += 8) {
                const float bv = to_fp32(b_row[k]);
                for (int m = 0; m < m_cnt; ++m) {
                    acc[m] = fmaf(s_z[m * r + k], bv, acc[m]);
                }
            }
        }
    }

    for (int m = 0; m < m_cnt; ++m) {
        float v = acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub == 0) {
            s_acc[m][local_h] = v;
        }
    }
    __syncthreads();

    const int ep_h = h_base + lane;
    if (ep_h >= H || warp >= m_cnt) return;

    float g = g_base[ep_h];
    if (g_pass != nullptr) g += g_pass[ep_h];
    if (g_rem != nullptr) g += g_rem[ep_h];

    float dk = dk_base[ep_h];
    if (dk_pass != nullptr) dk += dk_pass[ep_h];
    if (dk_rem != nullptr) dk += dk_rem[ep_h];

    for (int m = warp; m < m_cnt; m += 8) {
        const size_t idx = (size_t)(m0 + m) * (size_t)H + (size_t)ep_h;
        const float xf = to_fp32(x[idx]);
        const float res = xf + dk * xf + g * s_acc[m][lane];
        out[idx] = from_fp32<IO_T>(res);
    }
}

inline int pick_m_tile(int M, int r) {
    const int max_by_smem = (int)(32768 / (std::max(1, r) * (int)sizeof(float)));
    return std::min<int>(M, std::min<int>(MAX_M_TILE, std::max<int>(1, max_by_smem)));
}

inline const float* opt_fp32_ptr(const c10::optional<at::Tensor>& opt) {
    return (opt.has_value() && opt->defined() && opt->numel() > 0) ? opt->data_ptr<float>() : nullptr;
}

inline at::Tensor resolve_scratch_2d(
    const c10::optional<at::Tensor>& opt,
    int64_t rows,
    int64_t cols,
    const at::TensorOptions& opts,
    const char* name) {
    if (opt.has_value() && opt->defined() && opt->numel() > 0) {
        const auto& t = *opt;
        TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, ": must be a contiguous CUDA tensor");
        TORCH_CHECK(t.scalar_type() == opts.dtype(), name, ": dtype mismatch");
        TORCH_CHECK(t.dim() == 2 && t.size(0) >= rows && t.size(1) == cols,
                    name, ": expected shape [>=", rows, ", ", cols, "], got [",
                    t.dim() >= 1 ? t.size(0) : -1, ", ", t.dim() >= 2 ? t.size(1) : -1, "]");
        return (t.size(0) == rows) ? t : t.narrow(0, 0, rows);
    }
    return at::empty({rows, cols}, opts);
}

}  // namespace

// =============================================================================
// Host Entrypoints (called from sm121_hc_loop_mix.cpp)
// =============================================================================

at::Tensor fused_grouped_rmsnorm_bf16_cuda(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    int64_t hc_count,
    const c10::optional<at::Tensor>& out_opt) {
    auto y = resolve_scratch_2d(out_opt, x.size(0), x.size(1), x.options(), "out");
    if (x.size(0) == 0) return y;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (x.scalar_type() == at::kBFloat16) {
        dispatch_grouped_rmsnorm<__nv_bfloat16>(x, w, y, (int)hc_count, (float)eps, stream);
    } else {
        dispatch_grouped_rmsnorm<float>(x, w, y, (int)hc_count, (float)eps, stream);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

at::Tensor fused_hc_norm_gate_mix_epilogue_cuda(
    const at::Tensor& x_or_anchor,
    const c10::optional<at::Tensor>& s_hat_opt,
    const at::Tensor& delta,
    const at::Tensor& gate_a_base,
    const c10::optional<at::Tensor>& gate_a_pass_opt,
    const c10::optional<at::Tensor>& gate_a_rem_opt,
    const at::Tensor& gate_b_base,
    const c10::optional<at::Tensor>& gate_b_pass_opt,
    const c10::optional<at::Tensor>& gate_b_rem_opt,
    bool is_workspace_entry,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt) {
    auto out = resolve_scratch_2d(out_opt, x_or_anchor.size(0), x_or_anchor.size(1), x_or_anchor.options(), "out");
    const int M = (int)x_or_anchor.size(0);
    const int H = (int)x_or_anchor.size(1);
    if (M == 0 || H == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    const float* ga_base = gate_a_base.data_ptr<float>();
    const float* ga_pass = opt_fp32_ptr(gate_a_pass_opt);
    const float* ga_rem = opt_fp32_ptr(gate_a_rem_opt);
    const float* gb_base = gate_b_base.data_ptr<float>();
    const float* gb_pass = opt_fp32_ptr(gate_b_pass_opt);
    const float* gb_rem = opt_fp32_ptr(gate_b_rem_opt);

    const bool io_bf16 = (x_or_anchor.scalar_type() == at::kBFloat16);
    const bool delta_bf16 = (delta.scalar_type() == at::kBFloat16);
    const bool has_shat = is_workspace_entry && s_hat_opt.has_value() && s_hat_opt->defined();
    const bool shat_bf16 = has_shat && (s_hat_opt->scalar_type() == at::kBFloat16);

    const bool vec8_ok = io_bf16 && (H % 8 == 0) &&
                         is_aligned16(x_or_anchor.data_ptr()) &&
                         is_aligned16(delta.data_ptr()) &&
                         is_aligned16(out.data_ptr()) &&
                         is_aligned16(ga_base) && is_aligned16(gb_base) &&
                         (ga_pass == nullptr || is_aligned16(ga_pass)) &&
                         (ga_rem == nullptr || is_aligned16(ga_rem)) &&
                         (gb_pass == nullptr || is_aligned16(gb_pass)) &&
                         (gb_rem == nullptr || is_aligned16(gb_rem)) &&
                         (!has_shat || is_aligned16(s_hat_opt->data_ptr()));

    const dim3 grid_m_tiles(
        vec8_ok ? (unsigned)(((H >> 3) + 127) / 128) : (unsigned)((H + 127) / 128),
        (unsigned)((M + MAX_M_TILE - 1) / MAX_M_TILE));

    auto launch_typed = [&](auto is_entry_tag) {
        constexpr bool IS_ENTRY = decltype(is_entry_tag)::value;
        if (vec8_ok) {
            const auto* x_p = reinterpret_cast<const __nv_bfloat16*>(x_or_anchor.data_ptr());
            auto* o_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
            auto go_vec = [&](auto* sh_p, auto* d_p) {
                using SH_T = std::remove_const_t<std::remove_pointer_t<decltype(sh_p)>>;
                using D_T = std::remove_const_t<std::remove_pointer_t<decltype(d_p)>>;
                hc_epilogue_bf16_vec8_kernel<SH_T, D_T, IS_ENTRY><<<grid_m_tiles, 128, 0, stream>>>(
                    x_p, sh_p, d_p, ga_base, ga_pass, ga_rem, gb_base, gb_pass, gb_rem, o_p, M, H, gs_pre_tanh);
            };
            if (shat_bf16 && delta_bf16) {
                go_vec(has_shat ? reinterpret_cast<const __nv_bfloat16*>(s_hat_opt->data_ptr()) : nullptr,
                       reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()));
            } else if (shat_bf16 && !delta_bf16) {
                go_vec(has_shat ? reinterpret_cast<const __nv_bfloat16*>(s_hat_opt->data_ptr()) : nullptr,
                       delta.data_ptr<float>());
            } else if (!shat_bf16 && delta_bf16) {
                go_vec(has_shat ? s_hat_opt->data_ptr<float>() : nullptr,
                       reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()));
            } else {
                go_vec(has_shat ? s_hat_opt->data_ptr<float>() : nullptr, delta.data_ptr<float>());
            }
            return;
        }

        auto go_gen = [&](auto* x_p, auto* o_p, auto* sh_p, auto* d_p) {
            using IO_T = std::remove_const_t<std::remove_pointer_t<decltype(x_p)>>;
            using SH_T = std::remove_const_t<std::remove_pointer_t<decltype(sh_p)>>;
            using D_T = std::remove_const_t<std::remove_pointer_t<decltype(d_p)>>;
            hc_epilogue_generic_kernel<IO_T, SH_T, D_T, IS_ENTRY><<<grid_m_tiles, 128, 0, stream>>>(
                x_p, sh_p, d_p, ga_base, ga_pass, ga_rem, gb_base, gb_pass, gb_rem, o_p, M, H, gs_pre_tanh);
        };

        auto dispatch_sd = [&](auto* x_p, auto* o_p) {
            if (shat_bf16 && delta_bf16) {
                go_gen(x_p, o_p,
                       has_shat ? reinterpret_cast<const __nv_bfloat16*>(s_hat_opt->data_ptr()) : nullptr,
                       reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()));
            } else if (shat_bf16 && !delta_bf16) {
                go_gen(x_p, o_p,
                       has_shat ? reinterpret_cast<const __nv_bfloat16*>(s_hat_opt->data_ptr()) : nullptr,
                       delta.data_ptr<float>());
            } else if (!shat_bf16 && delta_bf16) {
                go_gen(x_p, o_p,
                       has_shat ? s_hat_opt->data_ptr<float>() : nullptr,
                       reinterpret_cast<const __nv_bfloat16*>(delta.data_ptr()));
            } else {
                go_gen(x_p, o_p,
                       has_shat ? s_hat_opt->data_ptr<float>() : nullptr,
                       delta.data_ptr<float>());
            }
        };

        if (io_bf16) {
            dispatch_sd(reinterpret_cast<const __nv_bfloat16*>(x_or_anchor.data_ptr()),
                        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
        } else {
            dispatch_sd(x_or_anchor.data_ptr<float>(), out.data_ptr<float>());
        }
    };

    if (is_workspace_entry) {
        launch_typed(std::true_type{});
    } else {
        launch_typed(std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor fused_hc_workspace_entry_and_mix_cuda(
    const at::Tensor& anchor,
    const at::Tensor& s_prev,
    const at::Tensor& norm_s_w,
    const at::Tensor& norm_a_w,
    const at::Tensor& entry_a,
    const at::Tensor& entry_b,
    const at::Tensor& g_state_base,
    const c10::optional<at::Tensor>& g_state_pass_opt,
    const c10::optional<at::Tensor>& g_state_rem_opt,
    const at::Tensor& g_mix_base,
    const c10::optional<at::Tensor>& g_mix_pass_opt,
    const c10::optional<at::Tensor>& g_mix_rem_opt,
    int64_t hc_count,
    double eps,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_cat_opt,
    const c10::optional<at::Tensor>& scratch_rms_a_opt,
    const c10::optional<at::Tensor>& scratch_inv_rms_s_opt,
    const c10::optional<at::Tensor>& scratch_z_opt) {
    const int M = (int)anchor.size(0);
    const int H = (int)anchor.size(1);
    const int r = (int)entry_a.size(0);
    const int D = H / (int)hc_count;
    auto out = resolve_scratch_2d(out_opt, M, H, anchor.options(), "out");
    if (M == 0 || H == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto f32_opts = anchor.options().dtype(at::kFloat);
    auto cat = resolve_scratch_2d(scratch_cat_opt, M, 2 * H, f32_opts, "scratch_cat");
    auto rms_a = resolve_scratch_2d(scratch_rms_a_opt, M, hc_count, f32_opts, "scratch_rms_a");
    auto inv_rms_s = resolve_scratch_2d(scratch_inv_rms_s_opt, M, hc_count, f32_opts, "scratch_inv_rms_s");
    auto z = resolve_scratch_2d(scratch_z_opt, M, r, f32_opts, "scratch_z");

    const bool io_bf16 = (anchor.scalar_type() == at::kBFloat16);
    const bool nw_bf16 = (norm_s_w.scalar_type() == at::kBFloat16);
    const bool w_bf16 = (entry_a.scalar_type() == at::kBFloat16);

    // Step 1: fused per-stream norms + stats -> cat [M, 2*H], rms_a [M, hc_count], inv_rms_s [M, hc_count].
    const dim3 prep_grid((unsigned)hc_count, (unsigned)M);
    const bool prep_vec = io_bf16 && (D % 8 == 0) && (D <= 4096) &&
                          is_aligned16(anchor.data_ptr()) && is_aligned16(s_prev.data_ptr()) &&
                          is_aligned16(norm_s_w.data_ptr()) && is_aligned16(norm_a_w.data_ptr()) &&
                          is_aligned16(cat.data_ptr());
    if (prep_vec) {
        auto launch_prep_vec = [&](auto* ws_p, auto* wa_p) {
            using NW_T = std::remove_const_t<std::remove_pointer_t<decltype(ws_p)>>;
            const auto* a_p = reinterpret_cast<const __nv_bfloat16*>(anchor.data_ptr());
            const auto* s_p = reinterpret_cast<const __nv_bfloat16*>(s_prev.data_ptr());
            if (D <= 256) {
                hc_entry_prep_bf16_vec_kernel<NW_T, 32, 1><<<prep_grid, 32, 0, stream>>>(
                    a_p, s_p, ws_p, wa_p, cat.data_ptr<float>(), rms_a.data_ptr<float>(),
                    inv_rms_s.data_ptr<float>(), (int)hc_count, D, (float)eps);
            } else {
                hc_entry_prep_bf16_vec_kernel<NW_T, 128, 4><<<prep_grid, 128, 0, stream>>>(
                    a_p, s_p, ws_p, wa_p, cat.data_ptr<float>(), rms_a.data_ptr<float>(),
                    inv_rms_s.data_ptr<float>(), (int)hc_count, D, (float)eps);
            }
        };
        if (nw_bf16) {
            launch_prep_vec(reinterpret_cast<const __nv_bfloat16*>(norm_s_w.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(norm_a_w.data_ptr()));
        } else {
            launch_prep_vec(norm_s_w.data_ptr<float>(), norm_a_w.data_ptr<float>());
        }
    } else {
        auto launch_prep_gen = [&](auto* a_p, auto* s_p, auto* ws_p, auto* wa_p) {
            using IO_T = std::remove_const_t<std::remove_pointer_t<decltype(a_p)>>;
            using NW_T = std::remove_const_t<std::remove_pointer_t<decltype(ws_p)>>;
            if (D <= 128) {
                hc_entry_prep_generic_kernel<IO_T, NW_T, 32><<<prep_grid, 32, 0, stream>>>(
                    a_p, s_p, ws_p, wa_p, cat.data_ptr<float>(), rms_a.data_ptr<float>(),
                    inv_rms_s.data_ptr<float>(), (int)hc_count, D, (float)eps);
            } else {
                hc_entry_prep_generic_kernel<IO_T, NW_T, 128><<<prep_grid, 128, 0, stream>>>(
                    a_p, s_p, ws_p, wa_p, cat.data_ptr<float>(), rms_a.data_ptr<float>(),
                    inv_rms_s.data_ptr<float>(), (int)hc_count, D, (float)eps);
            }
        };
        if (io_bf16 && nw_bf16) {
            launch_prep_gen(reinterpret_cast<const __nv_bfloat16*>(anchor.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(s_prev.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(norm_s_w.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(norm_a_w.data_ptr()));
        } else if (io_bf16 && !nw_bf16) {
            launch_prep_gen(reinterpret_cast<const __nv_bfloat16*>(anchor.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(s_prev.data_ptr()),
                            norm_s_w.data_ptr<float>(), norm_a_w.data_ptr<float>());
        } else if (!io_bf16 && nw_bf16) {
            launch_prep_gen(anchor.data_ptr<float>(), s_prev.data_ptr<float>(),
                            reinterpret_cast<const __nv_bfloat16*>(norm_s_w.data_ptr()),
                            reinterpret_cast<const __nv_bfloat16*>(norm_a_w.data_ptr()));
        } else {
            launch_prep_gen(anchor.data_ptr<float>(), s_prev.data_ptr<float>(),
                            norm_s_w.data_ptr<float>(), norm_a_w.data_ptr<float>());
        }
    }

    // Step 2: small-M down-projection z [M, r] = cat [M, 2*H] @ entry_a [r, 2*H]^T.
    const int K = 2 * H;
    const dim3 down_grid((unsigned)r, (unsigned)((M + MAX_M_TILE - 1) / MAX_M_TILE));
    const bool down_vec = (w_bf16 ? (K % 8 == 0) : (K % 4 == 0)) &&
                          is_aligned16(cat.data_ptr()) && is_aligned16(entry_a.data_ptr());
    if (w_bf16) {
        hc_small_m_downproj_kernel<__nv_bfloat16><<<down_grid, 256, 0, stream>>>(
            cat.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(entry_a.data_ptr()),
            z.data_ptr<float>(), M, K, r, down_vec);
    } else {
        hc_small_m_downproj_kernel<float><<<down_grid, 256, 0, stream>>>(
            cat.data_ptr<float>(), entry_a.data_ptr<float>(), z.data_ptr<float>(), M, K, r, down_vec);
    }

    // Step 3: 128B-coalesced up-projection (z @ entry_b^T) + s_hat + gs/gm residual gate (32 ch/CTA, 256 thr).
    const int m_tile = pick_m_tile(M, r);
    const size_t smem_bytes = (size_t)m_tile * (size_t)r * sizeof(float);
    const dim3 up_grid((unsigned)((H + 31) / 32), (unsigned)((M + m_tile - 1) / m_tile));
    const bool vec_b_ok = (w_bf16 ? (r % 8 == 0) : (r % 4 == 0)) && is_aligned16(entry_b.data_ptr());

    auto launch_up = [&](auto* a_p, auto* s_p, auto* o_p, auto* b_p, auto* ws_p) {
        using IO_T = std::remove_const_t<std::remove_pointer_t<decltype(a_p)>>;
        using W_T = std::remove_const_t<std::remove_pointer_t<decltype(b_p)>>;
        using NW_T = std::remove_const_t<std::remove_pointer_t<decltype(ws_p)>>;
        hc_entry_upproj_epilogue_kernel<IO_T, W_T, NW_T><<<up_grid, 256, smem_bytes, stream>>>(
            a_p, s_p, ws_p, rms_a.data_ptr<float>(), inv_rms_s.data_ptr<float>(), z.data_ptr<float>(), b_p,
            g_state_base.data_ptr<float>(), opt_fp32_ptr(g_state_pass_opt), opt_fp32_ptr(g_state_rem_opt),
            g_mix_base.data_ptr<float>(), opt_fp32_ptr(g_mix_pass_opt), opt_fp32_ptr(g_mix_rem_opt),
            o_p, M, H, (int)hc_count, D, r, m_tile, vec_b_ok, gs_pre_tanh);
    };

    auto dispatch_bw = [&](auto* a_p, auto* s_p, auto* o_p) {
        if (w_bf16 && nw_bf16) {
            launch_up(a_p, s_p, o_p,
                      reinterpret_cast<const __nv_bfloat16*>(entry_b.data_ptr()),
                      reinterpret_cast<const __nv_bfloat16*>(norm_s_w.data_ptr()));
        } else if (w_bf16 && !nw_bf16) {
            launch_up(a_p, s_p, o_p,
                      reinterpret_cast<const __nv_bfloat16*>(entry_b.data_ptr()),
                      norm_s_w.data_ptr<float>());
        } else if (!w_bf16 && nw_bf16) {
            launch_up(a_p, s_p, o_p,
                      entry_b.data_ptr<float>(),
                      reinterpret_cast<const __nv_bfloat16*>(norm_s_w.data_ptr()));
        } else {
            launch_up(a_p, s_p, o_p, entry_b.data_ptr<float>(), norm_s_w.data_ptr<float>());
        }
    };

    if (io_bf16) {
        dispatch_bw(reinterpret_cast<const __nv_bfloat16*>(anchor.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(s_prev.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
    } else {
        dispatch_bw(anchor.data_ptr<float>(), s_prev.data_ptr<float>(), out.data_ptr<float>());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor fused_hc_cross_pass_mixer_cuda(
    const at::Tensor& x,
    const at::Tensor& m_prev,
    const at::Tensor& norm_w,
    const at::Tensor& mix_a,
    const at::Tensor& mix_b,
    const at::Tensor& gamma_base,
    const c10::optional<at::Tensor>& gamma_pass_opt,
    const c10::optional<at::Tensor>& gamma_rem_opt,
    const at::Tensor& dkappa_base,
    const c10::optional<at::Tensor>& dkappa_pass_opt,
    const c10::optional<at::Tensor>& dkappa_rem_opt,
    int64_t hc_count,
    double eps,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_u_opt,
    const c10::optional<at::Tensor>& scratch_z_opt) {
    const int M = (int)x.size(0);
    const int H = (int)x.size(1);
    const int r = (int)mix_a.size(0);
    auto out = resolve_scratch_2d(out_opt, M, H, x.options(), "out");
    if (M == 0 || H == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    auto f32_opts = x.options().dtype(at::kFloat);
    auto u = resolve_scratch_2d(scratch_u_opt, M, H, f32_opts, "scratch_u");
    auto z = resolve_scratch_2d(scratch_z_opt, M, r, f32_opts, "scratch_z");

    // Step 1: grouped RMSNorm of m_prev -> u [M, H] FP32.
    dispatch_grouped_rmsnorm<float>(m_prev, norm_w, u, (int)hc_count, (float)eps, stream);

    // Step 2: small-M down-projection z [M, r] = u [M, H] @ mix_a [r, H]^T.
    const bool w_bf16 = (mix_a.scalar_type() == at::kBFloat16);
    const dim3 down_grid((unsigned)r, (unsigned)((M + MAX_M_TILE - 1) / MAX_M_TILE));
    const bool down_vec = (w_bf16 ? (H % 8 == 0) : (H % 4 == 0)) &&
                          is_aligned16(u.data_ptr()) && is_aligned16(mix_a.data_ptr());
    if (w_bf16) {
        hc_small_m_downproj_kernel<__nv_bfloat16><<<down_grid, 256, 0, stream>>>(
            u.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(mix_a.data_ptr()),
            z.data_ptr<float>(), M, H, r, down_vec);
    } else {
        hc_small_m_downproj_kernel<float><<<down_grid, 256, 0, stream>>>(
            u.data_ptr<float>(), mix_a.data_ptr<float>(), z.data_ptr<float>(), M, H, r, down_vec);
    }

    // Step 3: 128B-coalesced up-projection (z @ mix_b^T) + dk * x + g * delta (32 ch/CTA, 256 thr).
    const int m_tile = pick_m_tile(M, r);
    const size_t smem_bytes = (size_t)m_tile * (size_t)r * sizeof(float);
    const dim3 up_grid((unsigned)((H + 31) / 32), (unsigned)((M + m_tile - 1) / m_tile));
    const bool io_bf16 = (x.scalar_type() == at::kBFloat16);
    const bool vec_b_ok = (w_bf16 ? (r % 8 == 0) : (r % 4 == 0)) && is_aligned16(mix_b.data_ptr());

    auto launch_up = [&](auto* x_p, auto* o_p, auto* b_p) {
        using IO_T = std::remove_const_t<std::remove_pointer_t<decltype(x_p)>>;
        using W_T = std::remove_const_t<std::remove_pointer_t<decltype(b_p)>>;
        hc_mixer_upproj_epilogue_kernel<IO_T, W_T><<<up_grid, 256, smem_bytes, stream>>>(
            x_p, z.data_ptr<float>(), b_p,
            gamma_base.data_ptr<float>(), opt_fp32_ptr(gamma_pass_opt), opt_fp32_ptr(gamma_rem_opt),
            dkappa_base.data_ptr<float>(), opt_fp32_ptr(dkappa_pass_opt), opt_fp32_ptr(dkappa_rem_opt),
            o_p, M, H, r, m_tile, vec_b_ok);
    };

    if (io_bf16 && w_bf16) {
        launch_up(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                  reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                  reinterpret_cast<const __nv_bfloat16*>(mix_b.data_ptr()));
    } else if (io_bf16 && !w_bf16) {
        launch_up(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                  reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                  mix_b.data_ptr<float>());
    } else if (!io_bf16 && w_bf16) {
        launch_up(x.data_ptr<float>(), out.data_ptr<float>(),
                  reinterpret_cast<const __nv_bfloat16*>(mix_b.data_ptr()));
    } else {
        launch_up(x.data_ptr<float>(), out.data_ptr<float>(), mix_b.data_ptr<float>());
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
