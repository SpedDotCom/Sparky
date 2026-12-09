// SM121 (GB10, compute capability 12.1) CUDA-graph-safe small-M (M = 1..16) decode kernels:
//   1. fused_pass_lora_add: adaptive pass-conditioned LoRA slice add:
//      - M <= 4 (or tiny out_dim): single-launch SMEM kernel (zero DRAM round-trip for tmp[M, r]).
//      - M >= 8: split 2-kernel A + B specialization (computes tmp[M, r] ONCE into caller-owned
//        static scratch + coalesced vectorized B up-projection & coalesced y RMW), eliminating
//        redundant Phase-1 recomputation across CTAs.
//   2. fused_echolock_early_exit_check & fused_echolock_set_conditional + EchoLockConditionalGraph:
//      single-launch GPU convergence reduction writing device-side [1] int32 + [1] float32 with
//      zero host sync, plus CUDA 13 device-side cudaGraphSetConditional halting inside a single
//      captured CUDA graph.
//   3. fused_loopcd_hidden_blend: single-launch LoopCD-Hidden extrapolation + per-stream outlier
//      masking + ratio-preserving RMS matching with optional caller-owned output buffer (zero
//      at::empty during CUDA Graph capture) supporting hc_count >= 1.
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
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

constexpr int MAX_M_TILE = 16;
constexpr int LORA_BLOCK = 256;
constexpr int LORA_N_TILE = 64;

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool is_aligned8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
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

__device__ __forceinline__ void unpack_bf16x4(uint2 u, float (&v)[4]) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    v[0] = f0.x;
    v[1] = f0.y;
    v[2] = f1.x;
    v[3] = f1.y;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int warp_sum_i32(int v) {
#pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int BLOCK>
__device__ __forceinline__ float block_sum_f32(float v, float* warp_smem) {
    constexpr int WARPS = BLOCK / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum_f32(v);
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
            total = warp_sum_f32(total);
            if (lane == 0) {
                warp_smem[0] = total;
            }
        }
        __syncthreads();
        return warp_smem[0];
    }
}

// =============================================================================
// 1A. Single-Launch Fused Pass-Conditioned LoRA Slice Add (Optimal for M <= 4)
// =============================================================================

template <typename Y_T, typename X_T, typename W_T>
__global__ void __launch_bounds__(LORA_BLOCK) fused_pass_lora_add_kernel(
    Y_T* __restrict__ y,
    const X_T* __restrict__ x,
    const W_T* __restrict__ lora_a,
    const W_T* __restrict__ lora_b,
    const void* __restrict__ scale_vec,
    bool scale_vec_bf16,
    float scale,
    int M,
    int in_dim,
    int out_dim,
    int r,
    int64_t out_offset,
    int64_t y_stride,
    int m_tile,
    bool vec_a_ok,
    bool vec_b_ok) {
    extern __shared__ float s_tmp[];
    __shared__ float s_out[MAX_M_TILE][LORA_N_TILE + 1];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * m_tile;
    const int m_cnt = min(m_tile, M - m0);

    // Phase 1: Compute tmp[0..m_cnt-1, 0..r-1] = (x @ lora_a^T) * eff_scale in SMEM.
    for (int rr = warp; rr < r; rr += (LORA_BLOCK / 32)) {
        float eff_scale = scale;
        if (scale_vec != nullptr) {
            const float sv = scale_vec_bf16
                                 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scale_vec)[rr])
                                 : reinterpret_cast<const float*>(scale_vec)[rr];
            eff_scale *= sv;
        }

        const W_T* __restrict__ a_row = lora_a + (size_t)rr * (size_t)in_dim;
        float acc[MAX_M_TILE];
#pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

        if constexpr (std::is_same_v<X_T, __nv_bfloat16> && std::is_same_v<W_T, __nv_bfloat16>) {
            if (vec_a_ok) {
                const int vec_k = in_dim >> 3;
                const uint4* __restrict__ a_u4 = reinterpret_cast<const uint4*>(a_row);
                for (int vk = lane; vk < vec_k; vk += 32) {
                    float av[8];
                    unpack_bf16x8(__ldg(a_u4 + vk), av);
                    for (int m = 0; m < m_cnt; ++m) {
                        const uint4* __restrict__ x_u4 =
                            reinterpret_cast<const uint4*>(x + (size_t)(m0 + m) * (size_t)in_dim);
                        float xv[8];
                        unpack_bf16x8(__ldg(x_u4 + vk), xv);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc[m] = fmaf(xv[j], av[j], acc[m]);
                        }
                    }
                }
            } else {
                for (int k = lane; k < in_dim; k += 32) {
                    const float av = to_fp32(a_row[k]);
                    for (int m = 0; m < m_cnt; ++m) {
                        acc[m] = fmaf(to_fp32(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k]), av, acc[m]);
                    }
                }
            }
        } else if constexpr (std::is_same_v<X_T, float> && std::is_same_v<W_T, float>) {
            if (vec_a_ok) {
                const int vec_k = in_dim >> 2;
                const float4* __restrict__ a_f4 = reinterpret_cast<const float4*>(a_row);
                for (int vk = lane; vk < vec_k; vk += 32) {
                    const float4 af = __ldg(a_f4 + vk);
                    for (int m = 0; m < m_cnt; ++m) {
                        const float4* __restrict__ x_f4 =
                            reinterpret_cast<const float4*>(x + (size_t)(m0 + m) * (size_t)in_dim);
                        const float4 xf = __ldg(x_f4 + vk);
                        acc[m] = fmaf(xf.x, af.x, acc[m]);
                        acc[m] = fmaf(xf.y, af.y, acc[m]);
                        acc[m] = fmaf(xf.z, af.z, acc[m]);
                        acc[m] = fmaf(xf.w, af.w, acc[m]);
                    }
                }
            } else {
                for (int k = lane; k < in_dim; k += 32) {
                    const float av = a_row[k];
                    for (int m = 0; m < m_cnt; ++m) {
                        acc[m] = fmaf(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k], av, acc[m]);
                    }
                }
            }
        } else {
            for (int k = lane; k < in_dim; k += 32) {
                const float av = to_fp32(a_row[k]);
                for (int m = 0; m < m_cnt; ++m) {
                    acc[m] = fmaf(to_fp32(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k]), av, acc[m]);
                }
            }
        }

        for (int m = 0; m < m_cnt; ++m) {
            const float sum = warp_sum_f32(acc[m]);
            if (lane == 0) {
                s_tmp[m * r + rr] = sum * eff_scale;
            }
        }
    }
    __syncthreads();

    // Phase 2: Coalesced direct vectorized lora_b loads + SMEM-staged coalesced y RMW.
    const int n_tiles = (out_dim + LORA_N_TILE - 1) / LORA_N_TILE;
    const int local_n = tid >> 2;  // 0..63
    const int sub = tid & 3;       // 0..3
    const int half_n = warp & 1;   // 0 -> ch 0..31, 1 -> ch 32..63
    const int m_start = warp >> 1; // 0..3
    const int ep_ch = half_n * 32 + lane;

    for (int n_tile = blockIdx.x; n_tile < n_tiles; n_tile += gridDim.x) {
        const int n0 = n_tile * LORA_N_TILE;
        const int n_cnt = min(LORA_N_TILE, out_dim - n0);

        float out_acc[MAX_M_TILE];
#pragma unroll
        for (int m = 0; m < MAX_M_TILE; ++m) out_acc[m] = 0.0f;

        if (local_n < n_cnt) {
            const W_T* __restrict__ b_row = lora_b + (size_t)(n0 + local_n) * (size_t)r;
            if (vec_b_ok) {
                const int vec4_r = r >> 2;
                if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
                    const uint2* __restrict__ b_u2 = reinterpret_cast<const uint2*>(b_row);
                    for (int kv = sub; kv < vec4_r; kv += 4) {
                        float bv[4];
                        unpack_bf16x4(__ldg(b_u2 + kv), bv);
                        const int k0 = kv << 2;
                        for (int m = 0; m < m_cnt; ++m) {
                            const float4 tv = *reinterpret_cast<const float4*>(s_tmp + m * r + k0);
                            out_acc[m] = fmaf(tv.x, bv[0], out_acc[m]);
                            out_acc[m] = fmaf(tv.y, bv[1], out_acc[m]);
                            out_acc[m] = fmaf(tv.z, bv[2], out_acc[m]);
                            out_acc[m] = fmaf(tv.w, bv[3], out_acc[m]);
                        }
                    }
                } else {
                    const float4* __restrict__ b_f4 = reinterpret_cast<const float4*>(b_row);
                    for (int kv = sub; kv < vec4_r; kv += 4) {
                        const float4 bf = __ldg(b_f4 + kv);
                        const int k0 = kv << 2;
                        for (int m = 0; m < m_cnt; ++m) {
                            const float4 tv = *reinterpret_cast<const float4*>(s_tmp + m * r + k0);
                            out_acc[m] = fmaf(tv.x, bf.x, out_acc[m]);
                            out_acc[m] = fmaf(tv.y, bf.y, out_acc[m]);
                            out_acc[m] = fmaf(tv.z, bf.z, out_acc[m]);
                            out_acc[m] = fmaf(tv.w, bf.w, out_acc[m]);
                        }
                    }
                }
            } else {
                for (int rk = sub; rk < r; rk += 4) {
                    const float bv = to_fp32(b_row[rk]);
                    for (int m = 0; m < m_cnt; ++m) {
                        out_acc[m] = fmaf(s_tmp[m * r + rk], bv, out_acc[m]);
                    }
                }
            }
        }

        for (int m = 0; m < m_cnt; ++m) {
            float v = out_acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (sub == 0) {
                s_out[m][local_n] = v;
            }
        }
        __syncthreads();

        if (ep_ch < n_cnt) {
            for (int m = m_start; m < m_cnt; m += 4) {
                const size_t y_idx =
                    (size_t)(m0 + m) * (size_t)y_stride + (size_t)(out_offset + n0 + ep_ch);
                const float cur = to_fp32(y[y_idx]);
                y[y_idx] = from_fp32<Y_T>(cur + s_out[m][ep_ch]);
            }
        }
        __syncthreads();
    }
}

// =============================================================================
// 1B. Split 2-Kernel A / B LoRA Specialization (Optimal for M >= 8)
// =============================================================================

// Split Kernel A: Computes tmp[M, r] = (x @ lora_a^T) * eff_scale EXACTLY ONCE across the grid.
// Grid: (r, ceil(M / MAX_M_TILE)), Block: 256 (8 warps per rank row -> full LPDDR5X coalescing).
template <typename X_T, typename W_T>
__global__ void __launch_bounds__(256) lora_downproj_split_kernel(
    const X_T* __restrict__ x,
    const W_T* __restrict__ lora_a,
    const void* __restrict__ scale_vec,
    bool scale_vec_bf16,
    float scale,
    float* __restrict__ tmp_out,
    int M,
    int in_dim,
    int r,
    bool vec_a_ok) {
    const int rr = blockIdx.x;
    const int m0 = blockIdx.y * MAX_M_TILE;
    const int m_cnt = min(MAX_M_TILE, M - m0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float eff_scale = scale;
    if (scale_vec != nullptr) {
        const float sv = scale_vec_bf16
                             ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scale_vec)[rr])
                             : reinterpret_cast<const float*>(scale_vec)[rr];
        eff_scale *= sv;
    }

    const W_T* __restrict__ a_row = lora_a + (size_t)rr * (size_t)in_dim;
    float acc[MAX_M_TILE];
#pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) acc[m] = 0.0f;

    if constexpr (std::is_same_v<X_T, __nv_bfloat16> && std::is_same_v<W_T, __nv_bfloat16>) {
        if (vec_a_ok) {
            const int vec_k = in_dim >> 3;
            const uint4* __restrict__ a_u4 = reinterpret_cast<const uint4*>(a_row);
            for (int vk = tid; vk < vec_k; vk += 256) {
                float av[8];
                unpack_bf16x8(__ldg(a_u4 + vk), av);
                for (int m = 0; m < m_cnt; ++m) {
                    const uint4* __restrict__ x_u4 =
                        reinterpret_cast<const uint4*>(x + (size_t)(m0 + m) * (size_t)in_dim);
                    float xv[8];
                    unpack_bf16x8(__ldg(x_u4 + vk), xv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[m] = fmaf(xv[j], av[j], acc[m]);
                    }
                }
            }
        } else {
            for (int k = tid; k < in_dim; k += 256) {
                const float av = to_fp32(a_row[k]);
                for (int m = 0; m < m_cnt; ++m) {
                    acc[m] = fmaf(to_fp32(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k]), av, acc[m]);
                }
            }
        }
    } else if constexpr (std::is_same_v<X_T, float> && std::is_same_v<W_T, float>) {
        if (vec_a_ok) {
            const int vec_k = in_dim >> 2;
            const float4* __restrict__ a_f4 = reinterpret_cast<const float4*>(a_row);
            for (int vk = tid; vk < vec_k; vk += 256) {
                const float4 af = __ldg(a_f4 + vk);
                for (int m = 0; m < m_cnt; ++m) {
                    const float4* __restrict__ x_f4 =
                        reinterpret_cast<const float4*>(x + (size_t)(m0 + m) * (size_t)in_dim);
                    const float4 xf = __ldg(x_f4 + vk);
                    acc[m] = fmaf(xf.x, af.x, acc[m]);
                    acc[m] = fmaf(xf.y, af.y, acc[m]);
                    acc[m] = fmaf(xf.z, af.z, acc[m]);
                    acc[m] = fmaf(xf.w, af.w, acc[m]);
                }
            }
        } else {
            for (int k = tid; k < in_dim; k += 256) {
                const float av = a_row[k];
                for (int m = 0; m < m_cnt; ++m) {
                    acc[m] = fmaf(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k], av, acc[m]);
                }
            }
        }
    } else {
        for (int k = tid; k < in_dim; k += 256) {
            const float av = to_fp32(a_row[k]);
            for (int m = 0; m < m_cnt; ++m) {
                acc[m] = fmaf(to_fp32(x[(size_t)(m0 + m) * (size_t)in_dim + (size_t)k]), av, acc[m]);
            }
        }
    }

    __shared__ float s_warp[8][MAX_M_TILE];
    for (int m = 0; m < m_cnt; ++m) {
        const float wv = warp_sum_f32(acc[m]);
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
        tmp_out[(size_t)(m0 + lane) * (size_t)r + (size_t)rr] = tot * eff_scale;
    }
}

// Split Kernel B: Coalesced vectorized y[:, out_offset:] += tmp @ lora_b^T.
// Grid: (ceil(out_dim / 64), ceil(M / m_tile)), Block: 256 (64 channels/CTA, 4 threads/channel).
template <typename Y_T, typename W_T>
__global__ void __launch_bounds__(LORA_BLOCK) lora_upproj_add_split_kernel(
    Y_T* __restrict__ y,
    const float* __restrict__ tmp_in,
    const W_T* __restrict__ lora_b,
    int M,
    int out_dim,
    int r,
    int64_t out_offset,
    int64_t y_stride,
    int m_tile,
    bool vec_b_ok) {
    extern __shared__ float s_tmp[];
    __shared__ float s_out[MAX_M_TILE][LORA_N_TILE + 1];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.y * m_tile;
    const int m_cnt = min(m_tile, M - m0);
    const int total_tmp = m_cnt * r;

    for (int idx = tid; idx < total_tmp; idx += LORA_BLOCK) {
        const int lm = idx / r;
        const int lr = idx - lm * r;
        s_tmp[idx] = tmp_in[(size_t)(m0 + lm) * (size_t)r + (size_t)lr];
    }
    __syncthreads();

    const int n0 = blockIdx.x * LORA_N_TILE;
    const int n_cnt = min(LORA_N_TILE, out_dim - n0);
    const int local_n = tid >> 2;  // 0..63
    const int sub = tid & 3;       // 0..3

    float out_acc[MAX_M_TILE];
#pragma unroll
    for (int m = 0; m < MAX_M_TILE; ++m) out_acc[m] = 0.0f;

    if (local_n < n_cnt) {
        const W_T* __restrict__ b_row = lora_b + (size_t)(n0 + local_n) * (size_t)r;
        if (vec_b_ok) {
            const int vec4_r = r >> 2;
            if constexpr (std::is_same_v<W_T, __nv_bfloat16>) {
                const uint2* __restrict__ b_u2 = reinterpret_cast<const uint2*>(b_row);
                for (int kv = sub; kv < vec4_r; kv += 4) {
                    float bv[4];
                    unpack_bf16x4(__ldg(b_u2 + kv), bv);
                    const int k0 = kv << 2;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float4 tv = *reinterpret_cast<const float4*>(s_tmp + m * r + k0);
                        out_acc[m] = fmaf(tv.x, bv[0], out_acc[m]);
                        out_acc[m] = fmaf(tv.y, bv[1], out_acc[m]);
                        out_acc[m] = fmaf(tv.z, bv[2], out_acc[m]);
                        out_acc[m] = fmaf(tv.w, bv[3], out_acc[m]);
                    }
                }
            } else {
                const float4* __restrict__ b_f4 = reinterpret_cast<const float4*>(b_row);
                for (int kv = sub; kv < vec4_r; kv += 4) {
                    const float4 bf = __ldg(b_f4 + kv);
                    const int k0 = kv << 2;
                    for (int m = 0; m < m_cnt; ++m) {
                        const float4 tv = *reinterpret_cast<const float4*>(s_tmp + m * r + k0);
                        out_acc[m] = fmaf(tv.x, bf.x, out_acc[m]);
                        out_acc[m] = fmaf(tv.y, bf.y, out_acc[m]);
                        out_acc[m] = fmaf(tv.z, bf.z, out_acc[m]);
                        out_acc[m] = fmaf(tv.w, bf.w, out_acc[m]);
                    }
                }
            }
        } else {
            for (int rk = sub; rk < r; rk += 4) {
                const float bv = to_fp32(b_row[rk]);
                for (int m = 0; m < m_cnt; ++m) {
                    out_acc[m] = fmaf(s_tmp[m * r + rk], bv, out_acc[m]);
                }
            }
        }
    }

    for (int m = 0; m < m_cnt; ++m) {
        float v = out_acc[m];
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (sub == 0) {
            s_out[m][local_n] = v;
        }
    }
    __syncthreads();

    // Coalesced 32-lane warp RMW into y across 64 channels (2 warps per row, 4 rows concurrently).
    const int half_n = warp & 1;
    const int m_start = warp >> 1;
    const int ep_ch = half_n * 32 + lane;
    if (ep_ch < n_cnt) {
        for (int m = m_start; m < m_cnt; m += 4) {
            const size_t y_idx =
                (size_t)(m0 + m) * (size_t)y_stride + (size_t)(out_offset + n0 + ep_ch);
            const float cur = to_fp32(y[y_idx]);
            y[y_idx] = from_fp32<Y_T>(cur + s_out[m][ep_ch]);
        }
    }
}

// =============================================================================
// 2. Single-Launch CUDA-Graph-Safe EchoLock Early-Exit Check (+ Conditional Handle)
// =============================================================================

template <typename T, bool SET_COND_HANDLE>
__global__ void __launch_bounds__(512) echolock_early_exit_kernel(
    const T* __restrict__ h_cur,
    const T* __restrict__ h_prev,
    int64_t N,
    double tau,
    double eps,
    double cos_min,
    int* __restrict__ out_converged,
    float* __restrict__ out_ratio,
    bool vec_ok,
    uint64_t cond_handle_raw,
    bool invert_to_continue) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float diff_sq = 0.0f;
    float prev_sq = 0.0f;
    float cur_sq = 0.0f;
    float dot_pc = 0.0f;
    int bad = 0;

    int64_t processed = 0;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (vec_ok) {
            const int64_t vec_n = N >> 3;
            const uint4* __restrict__ c_u4 = reinterpret_cast<const uint4*>(h_cur);
            const uint4* __restrict__ p_u4 = reinterpret_cast<const uint4*>(h_prev);
            for (int64_t v = tid; v < vec_n; v += 512) {
                float cv[8], pv[8];
                unpack_bf16x8(__ldg(c_u4 + v), cv);
                unpack_bf16x8(__ldg(p_u4 + v), pv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float cf = cv[j];
                    const float pf = pv[j];
                    if (!isfinite(cf) || !isfinite(pf)) {
                        bad += 1;
                    }
                    const float dd = cf - pf;
                    diff_sq = fmaf(dd, dd, diff_sq);
                    prev_sq = fmaf(pf, pf, prev_sq);
                    cur_sq = fmaf(cf, cf, cur_sq);
                    dot_pc = fmaf(pf, cf, dot_pc);
                }
            }
            processed = vec_n << 3;
        }
    } else if constexpr (std::is_same_v<T, float>) {
        if (vec_ok) {
            const int64_t vec_n = N >> 2;
            const float4* __restrict__ c_f4 = reinterpret_cast<const float4*>(h_cur);
            const float4* __restrict__ p_f4 = reinterpret_cast<const float4*>(h_prev);
            for (int64_t v = tid; v < vec_n; v += 512) {
                const float4 cf4 = __ldg(c_f4 + v);
                const float4 pf4 = __ldg(p_f4 + v);
                const float cv[4] = {cf4.x, cf4.y, cf4.z, cf4.w};
                const float pv[4] = {pf4.x, pf4.y, pf4.z, pf4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float cf = cv[j];
                    const float pf = pv[j];
                    if (!isfinite(cf) || !isfinite(pf)) {
                        bad += 1;
                    }
                    const float dd = cf - pf;
                    diff_sq = fmaf(dd, dd, diff_sq);
                    prev_sq = fmaf(pf, pf, prev_sq);
                    cur_sq = fmaf(cf, cf, cur_sq);
                    dot_pc = fmaf(pf, cf, dot_pc);
                }
            }
            processed = vec_n << 2;
        }
    }

    for (int64_t i = processed + tid; i < N; i += 512) {
        const float cf = to_fp32(h_cur[i]);
        const float pf = to_fp32(h_prev[i]);
        if (!isfinite(cf) || !isfinite(pf)) {
            bad += 1;
        }
        const float dd = cf - pf;
        diff_sq = fmaf(dd, dd, diff_sq);
        prev_sq = fmaf(pf, pf, prev_sq);
        cur_sq = fmaf(cf, cf, cur_sq);
        dot_pc = fmaf(pf, cf, dot_pc);
    }

    diff_sq = warp_sum_f32(diff_sq);
    prev_sq = warp_sum_f32(prev_sq);
    cur_sq = warp_sum_f32(cur_sq);
    dot_pc = warp_sum_f32(dot_pc);
    bad = warp_sum_i32(bad);

    __shared__ float s_vals[16][4];
    __shared__ int s_bad[16];
    if (lane == 0) {
        s_vals[warp][0] = diff_sq;
        s_vals[warp][1] = prev_sq;
        s_vals[warp][2] = cur_sq;
        s_vals[warp][3] = dot_pc;
        s_bad[warp] = bad;
    }
    __syncthreads();

    if (warp == 0) {
        float f0 = (lane < 16) ? s_vals[lane][0] : 0.0f;
        float f1 = (lane < 16) ? s_vals[lane][1] : 0.0f;
        float f2 = (lane < 16) ? s_vals[lane][2] : 0.0f;
        float f3 = (lane < 16) ? s_vals[lane][3] : 0.0f;
        int b0 = (lane < 16) ? s_bad[lane] : 0;

        const double d0 = static_cast<double>(warp_sum_f32(f0));
        const double d1 = static_cast<double>(warp_sum_f32(f1));
        const double d2 = static_cast<double>(warp_sum_f32(f2));
        const double d3 = static_cast<double>(warp_sum_f32(f3));
        b0 = warp_sum_i32(b0);

        if (lane == 0) {
            const double n_diff = sqrt(d0);
            const double n_prev = sqrt(d1);
            const double n_cur = sqrt(d2);
            const double denom = fmax(n_prev, eps);
            const double ratio_d = n_diff / denom;
            const float ratio_f = static_cast<float>(ratio_d);
            const bool finite_ok = (b0 == 0) && isfinite(ratio_f);
            bool cos_ok = true;
            if (cos_min > -1.0) {
                double exit_cos = 0.0;
                if (n_prev > 0.0 && n_cur > 0.0) {
                    exit_cos = fmax(-1.0, fmin(1.0, d3 / (n_prev * n_cur)));
                } else if (n_prev == 0.0 && n_cur == 0.0) {
                    exit_cos = 1.0;
                }
                cos_ok = (exit_cos >= cos_min);
            }
            const bool converged = finite_ok && (ratio_d < tau) && cos_ok;
            out_ratio[0] = ratio_f;
            out_converged[0] = converged ? 1 : 0;
            if constexpr (SET_COND_HANDLE) {
#if CUDART_VERSION >= 12040
                const unsigned int cond_val = invert_to_continue ? (converged ? 0u : 1u) : (converged ? 1u : 0u);
                cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(cond_handle_raw), cond_val);
#endif
            }
        }
    }
}

// =============================================================================
// 3. Single-Launch 1-Pass LoopCD-Hidden Extrapolation + Outlier Guard + RMS Match
// =============================================================================

__global__ void __launch_bounds__(256) loopcd_hidden_bf16_hc4_1pass_kernel(
    const __nv_bfloat16* __restrict__ h_curr,
    const __nv_bfloat16* __restrict__ h_prev,
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ thinking_mask,
    int D,
    float beta,
    bool rms_match,
    float outlier_thresh,
    float eps,
    bool per_stream_rms_match) {
    constexpr int MAX_VECS = 5;  // 5 * 64 * 8 = 2560 elements per stream
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stream_id = tid >> 6;
    const int sub_tid = tid & 63;
    const int sub_warp = (tid >> 5) & 1;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int H = 4 * D;
    const int vec_d = D >> 3;
    const size_t base = (size_t)row * (size_t)H + (size_t)stream_id * (size_t)D;
    const uint4* __restrict__ c_u4 = reinterpret_cast<const uint4*>(h_curr + base);
    const uint4* __restrict__ p_u4 = reinterpret_cast<const uint4*>(h_prev + base);
    uint4* __restrict__ o_u4 = reinterpret_cast<uint4*>(out + base);

    if (thinking_mask != nullptr && thinking_mask[row] == 0) {
#pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            const int v = sub_tid + i * 64;
            if (v < vec_d) {
                o_u4[v] = __ldg(c_u4 + v);
            }
        }
        return;
    }

    uint4 c_reg[MAX_VECS];
    uint4 p_reg[MAX_VECS];
    float local_stream_sq = 0.0f;

#pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        const int v = sub_tid + i * 64;
        if (v < vec_d) {
            c_reg[i] = __ldg(c_u4 + v);
            p_reg[i] = __ldg(p_u4 + v);
            if (outlier_thresh > 0.0f) {
                float cv[8];
                unpack_bf16x8(c_reg[i], cv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    local_stream_sq = fmaf(cv[j], cv[j], local_stream_sq);
                }
            }
        }
    }

    __shared__ float s_stream_sq[4][2];
    float thresh = 0.0f;
    if (outlier_thresh > 0.0f) {
        const float w_sq = warp_sum_f32(local_stream_sq);
        if (lane == 0) {
            s_stream_sq[stream_id][sub_warp] = w_sq;
        }
        __syncthreads();
        const float stream_sq = s_stream_sq[stream_id][0] + s_stream_sq[stream_id][1];
        thresh = outlier_thresh * sqrtf(stream_sq / (float)D + eps);
    }

    float scale = 1.0f;
    if (rms_match) {
        float local_cnt = 0.0f;
        float local_src_sq = 0.0f;
        float local_ref_sq = 0.0f;

#pragma unroll
        for (int i = 0; i < MAX_VECS; ++i) {
            const int v = sub_tid + i * 64;
            if (v < vec_d) {
                float cv[8], pv[8];
                unpack_bf16x8(c_reg[i], cv);
                unpack_bf16x8(p_reg[i], pv);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const bool keep = (outlier_thresh == 0.0f) || (fabsf(cv[j]) <= thresh);
                    if (keep) {
                        const float h_cd = cv[j] + beta * (cv[j] - pv[j]);
                        local_cnt += 1.0f;
                        local_src_sq = fmaf(h_cd, h_cd, local_src_sq);
                        local_ref_sq = fmaf(cv[j], cv[j], local_ref_sq);
                    }
                }
            }
        }

        __shared__ float s_cnt[8];
        __shared__ float s_src[8];
        __shared__ float s_ref[8];

        const float w_cnt = warp_sum_f32(local_cnt);
        const float w_src = warp_sum_f32(local_src_sq);
        const float w_ref = warp_sum_f32(local_ref_sq);
        if (lane == 0) {
            s_cnt[warp] = w_cnt;
            s_src[warp] = w_src;
            s_ref[warp] = w_ref;
        }
        __syncthreads();

        float tot_cnt = 0.0f;
        float tot_src = 0.0f;
        float tot_ref = 0.0f;
        if (per_stream_rms_match) {
            const int w0 = stream_id * 2;
            tot_cnt = s_cnt[w0] + s_cnt[w0 + 1];
            tot_src = s_src[w0] + s_src[w0 + 1];
            tot_ref = s_ref[w0] + s_ref[w0 + 1];
        } else {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                tot_cnt += s_cnt[w];
                tot_src += s_src[w];
                tot_ref += s_ref[w];
            }
        }
        if (tot_cnt > 0.0f) {
            const float cnt_safe = fmaxf(tot_cnt, 1.0f);
            scale = sqrtf(tot_ref / cnt_safe + eps) / sqrtf(tot_src / cnt_safe + eps);
        }
    }

#pragma unroll
    for (int i = 0; i < MAX_VECS; ++i) {
        const int v = sub_tid + i * 64;
        if (v < vec_d) {
            float cv[8], pv[8];
            unpack_bf16x8(c_reg[i], cv);
            unpack_bf16x8(p_reg[i], pv);

            uint32_t raw_c[4] = {c_reg[i].x, c_reg[i].y, c_reg[i].z, c_reg[i].w};
            uint32_t raw_o[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int j0 = 2 * pair;
                const int j1 = j0 + 1;
                const uint16_t bits_c0 = (uint16_t)(raw_c[pair] & 0xffffu);
                const uint16_t bits_c1 = (uint16_t)(raw_c[pair] >> 16);

                const bool keep0 = (outlier_thresh == 0.0f) || (fabsf(cv[j0]) <= thresh);
                const bool keep1 = (outlier_thresh == 0.0f) || (fabsf(cv[j1]) <= thresh);

                uint16_t bits_o0 = bits_c0;
                uint16_t bits_o1 = bits_c1;
                if (keep0) {
                    float val0 = cv[j0] + beta * (cv[j0] - pv[j0]);
                    if (rms_match) val0 *= scale;
                    const __nv_bfloat16 b0 = __float2bfloat16_rn(val0);
                    bits_o0 = *reinterpret_cast<const uint16_t*>(&b0);
                }
                if (keep1) {
                    float val1 = cv[j1] + beta * (cv[j1] - pv[j1]);
                    if (rms_match) val1 *= scale;
                    const __nv_bfloat16 b1 = __float2bfloat16_rn(val1);
                    bits_o1 = *reinterpret_cast<const uint16_t*>(&b1);
                }
                raw_o[pair] = (uint32_t)bits_o0 | ((uint32_t)bits_o1 << 16);
            }
            o_u4[v] = make_uint4(raw_o[0], raw_o[1], raw_o[2], raw_o[3]);
        }
    }
}

// General single-launch LoopCD-Hidden kernel supporting FP32/BF16, arbitrary hc_count >= 1, and arbitrary H.
template <typename T>
__global__ void __launch_bounds__(256) loopcd_hidden_generic_kernel(
    const T* __restrict__ h_curr,
    const T* __restrict__ h_prev,
    T* __restrict__ out,
    const uint8_t* __restrict__ thinking_mask,
    int H,
    int eff_hc,
    int rms_hc,
    float beta,
    bool rms_match,
    float outlier_thresh,
    float eps) {
    extern __shared__ float s_dyn[];
    float* s_thresh = s_dyn;
    float* s_scale = s_dyn + eff_hc;
    __shared__ float s_warp[8];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row_off = (size_t)row * (size_t)H;
    const T* __restrict__ c_row = h_curr + row_off;
    const T* __restrict__ p_row = h_prev + row_off;
    T* __restrict__ o_row = out + row_off;

    if (thinking_mask != nullptr && thinking_mask[row] == 0) {
        for (int h = tid; h < H; h += 256) {
            o_row[h] = c_row[h];
        }
        return;
    }

    const int D_out = H / eff_hc;
    const int D_rms = H / rms_hc;

    if (outlier_thresh > 0.0f) {
        for (int s = 0; s < eff_hc; ++s) {
            float local_sq = 0.0f;
            const int base = s * D_out;
            for (int d = tid; d < D_out; d += 256) {
                const float cf = to_fp32(c_row[base + d]);
                local_sq = fmaf(cf, cf, local_sq);
            }
            const float tot_sq = block_sum_f32<256>(local_sq, s_warp);
            if (tid == 0) {
                s_thresh[s] = outlier_thresh * sqrtf(tot_sq / (float)D_out + eps);
            }
        }
        __syncthreads();
    }

    if (rms_match) {
        for (int s = 0; s < rms_hc; ++s) {
            float local_cnt = 0.0f;
            float local_src = 0.0f;
            float local_ref = 0.0f;
            const int start_h = s * D_rms;
            const int end_h = start_h + D_rms;
            for (int h = start_h + tid; h < end_h; h += 256) {
                const float cf = to_fp32(c_row[h]);
                const bool keep = (outlier_thresh == 0.0f) || (fabsf(cf) <= s_thresh[h / D_out]);
                if (keep) {
                    const float pf = to_fp32(p_row[h]);
                    const float h_cd = cf + beta * (cf - pf);
                    local_cnt += 1.0f;
                    local_src = fmaf(h_cd, h_cd, local_src);
                    local_ref = fmaf(cf, cf, local_ref);
                }
            }
            const float tot_cnt = block_sum_f32<256>(local_cnt, s_warp);
            const float tot_src = block_sum_f32<256>(local_src, s_warp);
            const float tot_ref = block_sum_f32<256>(local_ref, s_warp);
            if (tid == 0) {
                if (tot_cnt > 0.0f) {
                    const float cnt_safe = fmaxf(tot_cnt, 1.0f);
                    s_scale[s] = sqrtf(tot_ref / cnt_safe + eps) / sqrtf(tot_src / cnt_safe + eps);
                } else {
                    s_scale[s] = 1.0f;
                }
            }
        }
        __syncthreads();
    }

    for (int h = tid; h < H; h += 256) {
        const float cf = to_fp32(c_row[h]);
        const bool keep = (outlier_thresh == 0.0f) || (fabsf(cf) <= s_thresh[h / D_out]);
        if (!keep) {
            o_row[h] = c_row[h];
        } else {
            const float pf = to_fp32(p_row[h]);
            float val = cf + beta * (cf - pf);
            if (rms_match) {
                val *= s_scale[rms_hc > 1 ? (h / D_rms) : 0];
            }
            o_row[h] = from_fp32<T>(val);
        }
    }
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
        TORCH_CHECK(t.dim() == 2 && t.size(0) >= rows && t.size(1) >= cols,
                    name, ": expected shape [>=", rows, ", >=", cols, "]");
        if (t.size(0) == rows && t.size(1) == cols) {
            return t;
        }
        if (t.size(1) == cols) {
            return t.narrow(0, 0, rows);
        }
        // Flat view into oversized 2D scratch [max_rows, max_cols] -> contiguous [rows, cols]
        TORCH_CHECK(t.numel() >= rows * cols, name, ": insufficient scratch elements");
        return t.view({-1}).narrow(0, 0, rows * cols).view({rows, cols});
    }
    return at::empty({rows, cols}, opts);
}

}  // namespace

// =============================================================================
// Host Entrypoints (called from sm121_batched_lora.cpp)
// =============================================================================

void fused_pass_lora_add_cuda(
    at::Tensor& y,
    const at::Tensor& x,
    const at::Tensor& lora_a,
    const at::Tensor& lora_b,
    const c10::optional<at::Tensor>& scale_vec_opt,
    double scale,
    int64_t out_offset,
    const c10::optional<at::Tensor>& scratch_tmp_opt,
    int64_t split_m_threshold) {
    const int M = (int)x.size(0);
    const int in_dim = (int)x.size(1);
    const int r = (int)lora_a.size(0);
    const int out_dim = (int)lora_b.size(0);
    if (M == 0 || r == 0 || out_dim == 0 || in_dim == 0) return;

    const void* sv_ptr = nullptr;
    bool sv_bf16 = false;
    if (scale_vec_opt.has_value() && scale_vec_opt->defined() && scale_vec_opt->numel() > 0) {
        sv_ptr = scale_vec_opt->data_ptr();
        sv_bf16 = (scale_vec_opt->scalar_type() == at::kBFloat16);
    }

    const int max_by_smem = (int)(24576 / (std::max(1, r) * (int)sizeof(float)));
    const int m_tile = std::min<int>(M, std::min<int>(MAX_M_TILE, std::max<int>(1, max_by_smem)));
    const size_t smem_bytes = (size_t)m_tile * (size_t)r * sizeof(float);
    const int n_tiles = (out_dim + LORA_N_TILE - 1) / LORA_N_TILE;
    const int64_t y_stride = y.stride(0);

    const bool y_bf16 = (y.scalar_type() == at::kBFloat16);
    const bool x_bf16 = (x.scalar_type() == at::kBFloat16);
    const bool w_bf16 = (lora_a.scalar_type() == at::kBFloat16);

    bool vec_a_ok = false;
    if (x_bf16 && w_bf16) {
        vec_a_ok = (in_dim % 8 == 0) && is_aligned16(x.data_ptr()) && is_aligned16(lora_a.data_ptr());
    } else if (!x_bf16 && !w_bf16) {
        vec_a_ok = (in_dim % 4 == 0) && is_aligned16(x.data_ptr()) && is_aligned16(lora_a.data_ptr());
    }
    const bool vec_b_ok =
        (r % 4 == 0) && (w_bf16 ? is_aligned8(lora_b.data_ptr()) : is_aligned16(lora_b.data_ptr()));

    auto stream = at::cuda::getCurrentCUDAStream();

    // Adaptive dispatch: single-launch SMEM kernel for M < split_m_threshold (default 8) or tiny out_dim;
    // split 2-kernel A + B for M >= split_m_threshold to eliminate redundant Phase-1 work across CTAs.
    const bool use_split = (M >= split_m_threshold) && (n_tiles > 2);

    if (use_split) {
        auto f32_opts = x.options().dtype(at::kFloat);
        auto tmp = resolve_scratch_2d(scratch_tmp_opt, M, r, f32_opts, "scratch_tmp");

        const dim3 grid_a((unsigned)r, (unsigned)((M + MAX_M_TILE - 1) / MAX_M_TILE));
        auto launch_a = [&](auto* x_p, auto* a_p) {
            using X_T = std::remove_const_t<std::remove_pointer_t<decltype(x_p)>>;
            using W_T = std::remove_const_t<std::remove_pointer_t<decltype(a_p)>>;
            lora_downproj_split_kernel<X_T, W_T><<<grid_a, 256, 0, stream>>>(
                x_p, a_p, sv_ptr, sv_bf16, (float)scale, tmp.data_ptr<float>(),
                M, in_dim, r, vec_a_ok);
        };
        if (x_bf16 && w_bf16) {
            launch_a(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(lora_a.data_ptr()));
        } else if (x_bf16 && !w_bf16) {
            launch_a(reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), lora_a.data_ptr<float>());
        } else if (!x_bf16 && w_bf16) {
            launch_a(x.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(lora_a.data_ptr()));
        } else {
            launch_a(x.data_ptr<float>(), lora_a.data_ptr<float>());
        }

        const dim3 grid_b((unsigned)n_tiles, (unsigned)((M + m_tile - 1) / m_tile));
        auto launch_b = [&](auto* y_p, auto* b_p) {
            using Y_T = std::remove_pointer_t<decltype(y_p)>;
            using W_T = std::remove_const_t<std::remove_pointer_t<decltype(b_p)>>;
            lora_upproj_add_split_kernel<Y_T, W_T><<<grid_b, LORA_BLOCK, smem_bytes, stream>>>(
                y_p, tmp.data_ptr<float>(), b_p,
                M, out_dim, r, out_offset, y_stride, m_tile, vec_b_ok);
        };
        if (y_bf16 && w_bf16) {
            launch_b(reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
                     reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()));
        } else if (y_bf16 && !w_bf16) {
            launch_b(reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), lora_b.data_ptr<float>());
        } else if (!y_bf16 && w_bf16) {
            launch_b(y.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()));
        } else {
            launch_b(y.data_ptr<float>(), lora_b.data_ptr<float>());
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return;
    }

    const int grid_x = std::min<int>(n_tiles, 48);
    const int grid_y = (M + m_tile - 1) / m_tile;
    const dim3 grid((unsigned)grid_x, (unsigned)grid_y);

    auto launch = [&](auto* y_p, auto* x_p, auto* a_p, auto* b_p) {
        using Y_T = std::remove_pointer_t<decltype(y_p)>;
        using X_T = std::remove_const_t<std::remove_pointer_t<decltype(x_p)>>;
        using W_T = std::remove_const_t<std::remove_pointer_t<decltype(a_p)>>;
        fused_pass_lora_add_kernel<Y_T, X_T, W_T><<<grid, LORA_BLOCK, smem_bytes, stream>>>(
            y_p, x_p, a_p, b_p, sv_ptr, sv_bf16, (float)scale,
            M, in_dim, out_dim, r, out_offset, y_stride, m_tile, vec_a_ok, vec_b_ok);
    };

    auto dispatch_xw = [&](auto* y_p) {
        if (x_bf16 && w_bf16) {
            launch(y_p, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(lora_a.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()));
        } else if (x_bf16 && !w_bf16) {
            launch(y_p, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                   lora_a.data_ptr<float>(), lora_b.data_ptr<float>());
        } else if (!x_bf16 && w_bf16) {
            launch(y_p, x.data_ptr<float>(),
                   reinterpret_cast<const __nv_bfloat16*>(lora_a.data_ptr()),
                   reinterpret_cast<const __nv_bfloat16*>(lora_b.data_ptr()));
        } else {
            launch(y_p, x.data_ptr<float>(), lora_a.data_ptr<float>(), lora_b.data_ptr<float>());
        }
    };

    if (y_bf16) {
        dispatch_xw(reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
    } else {
        dispatch_xw(y.data_ptr<float>());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fused_echolock_early_exit_check_cuda(
    const at::Tensor& h_cur,
    const at::Tensor& h_prev,
    double tau,
    at::Tensor& out_converged,
    at::Tensor& out_ratio,
    double eps,
    double cos_min,
    uint64_t cond_handle_raw,
    bool set_cond_handle,
    bool invert_to_continue) {
    const int64_t N = h_cur.numel();
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool is_bf16 = (h_cur.scalar_type() == at::kBFloat16);
    const bool vec_ok = is_aligned16(h_cur.data_ptr()) && is_aligned16(h_prev.data_ptr()) &&
                        (is_bf16 ? (N >= 8) : (N >= 4));
    if (set_cond_handle) {
        if (is_bf16) {
            echolock_early_exit_kernel<__nv_bfloat16, true><<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(h_cur.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(h_prev.data_ptr()),
                N, tau, eps, cos_min, out_converged.data_ptr<int>(), out_ratio.data_ptr<float>(),
                vec_ok, cond_handle_raw, invert_to_continue);
        } else {
            echolock_early_exit_kernel<float, true><<<1, 512, 0, stream>>>(
                h_cur.data_ptr<float>(), h_prev.data_ptr<float>(),
                N, tau, eps, cos_min, out_converged.data_ptr<int>(), out_ratio.data_ptr<float>(),
                vec_ok, cond_handle_raw, invert_to_continue);
        }
    } else {
        if (is_bf16) {
            echolock_early_exit_kernel<__nv_bfloat16, false><<<1, 512, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(h_cur.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(h_prev.data_ptr()),
                N, tau, eps, cos_min, out_converged.data_ptr<int>(), out_ratio.data_ptr<float>(),
                vec_ok, 0ull, invert_to_continue);
        } else {
            echolock_early_exit_kernel<float, false><<<1, 512, 0, stream>>>(
                h_cur.data_ptr<float>(), h_prev.data_ptr<float>(),
                N, tau, eps, cos_min, out_converged.data_ptr<int>(), out_ratio.data_ptr<float>(),
                vec_ok, 0ull, invert_to_continue);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor fused_loopcd_hidden_blend_cuda(
    const at::Tensor& h_curr,
    const at::Tensor& h_prev,
    double beta,
    bool rms_match,
    double outlier_thresh,
    int64_t hc_count,
    double eps,
    bool per_stream_outlier,
    bool per_stream_rms_match,
    const c10::optional<at::Tensor>& thinking_mask_opt,
    const c10::optional<at::Tensor>& out_opt) {
    const int M = (int)h_curr.size(0);
    const int H = (int)h_curr.size(1);
    auto out = resolve_scratch_2d(out_opt, M, H, h_curr.options(), "out");
    if (M == 0) {
        return out;
    }
    if (beta == 0.0) {
        if (out.data_ptr() != h_curr.data_ptr()) {
            out.copy_(h_curr);
        }
        return out;
    }

    const int eff_hc = (per_stream_outlier && hc_count > 1 && (H % hc_count == 0)) ? (int)hc_count : 1;
    const int rms_hc = (per_stream_rms_match && hc_count > 1 && (H % hc_count == 0)) ? (int)hc_count : 1;

    static_assert(sizeof(bool) == sizeof(uint8_t), "bool and uint8_t must both be 1 byte");
    const uint8_t* tmask_ptr = nullptr;
    if (thinking_mask_opt.has_value() && thinking_mask_opt->defined() && thinking_mask_opt->numel() > 0) {
        tmask_ptr = reinterpret_cast<const uint8_t*>(thinking_mask_opt->data_ptr());
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    const bool is_bf16 = (h_curr.scalar_type() == at::kBFloat16);
    const int D_out = H / eff_hc;

    const bool fast_1pass = is_bf16 && (eff_hc == 4) &&
                            (!per_stream_rms_match || rms_hc == 4) &&
                            (D_out % 8 == 0) && (D_out <= 2560) &&
                            is_aligned16(h_curr.data_ptr()) &&
                            is_aligned16(h_prev.data_ptr()) &&
                            is_aligned16(out.data_ptr());

    if (fast_1pass) {
        loopcd_hidden_bf16_hc4_1pass_kernel<<<(unsigned)M, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h_curr.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(h_prev.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            tmask_ptr, D_out, (float)beta, rms_match, (float)outlier_thresh, (float)eps,
            per_stream_rms_match);
    } else {
        const size_t smem_bytes = (size_t)(eff_hc + rms_hc) * sizeof(float);
        if (is_bf16) {
            loopcd_hidden_generic_kernel<__nv_bfloat16><<<(unsigned)M, 256, smem_bytes, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(h_curr.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(h_prev.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                tmask_ptr, H, eff_hc, rms_hc, (float)beta, rms_match, (float)outlier_thresh, (float)eps);
        } else {
            loopcd_hidden_generic_kernel<float><<<(unsigned)M, 256, smem_bytes, stream>>>(
                h_curr.data_ptr<float>(), h_prev.data_ptr<float>(), out.data_ptr<float>(),
                tmask_ptr, H, eff_hc, rms_hc, (float)beta, rms_match, (float)outlier_thresh, (float)eps);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// =============================================================================
// 4. CUDA 13 Conditional Graph Builder for Device-Side EchoLock Halting
// =============================================================================

struct EchoLockCondGraphImpl {
    cudaGraph_t root_graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    cudaGraphNode_t tail_node = nullptr;
    cudaGraph_t active_capture_graph = nullptr;
    bool active_capture_is_child = false;
    int node_count = 0;
    int handle_count = 0;

    EchoLockCondGraphImpl() {
        C10_CUDA_CHECK(cudaGraphCreate(&root_graph, 0));
    }

    ~EchoLockCondGraphImpl() {
        if (active_capture_is_child && active_capture_graph != nullptr) {
            cudaGraphDestroy(active_capture_graph);
            active_capture_graph = nullptr;
        }
        if (graph_exec != nullptr) {
            cudaGraphExecDestroy(graph_exec);
            graph_exec = nullptr;
        }
        if (root_graph != nullptr) {
            cudaGraphDestroy(root_graph);
            root_graph = nullptr;
        }
    }

    uint64_t create_conditional_handle(unsigned int default_value, bool assign_default) {
#if CUDART_VERSION >= 12040
        TORCH_CHECK(graph_exec == nullptr, "Cannot create handles after instantiate()");
        cudaGraphConditionalHandle h = 0;
        const unsigned int flags = assign_default ? cudaGraphCondAssignDefault : 0u;
        C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, root_graph, default_value, flags));
        handle_count += 1;
        return static_cast<uint64_t>(h);
#else
        TORCH_CHECK(false, "cudaGraphConditionalHandleCreate requires CUDA >= 12.4");
        return 0;
#endif
    }

    void begin_stage_capture() {
        TORCH_CHECK(graph_exec == nullptr, "Cannot capture after instantiate()");
        TORCH_CHECK(active_capture_graph == nullptr, "A capture is already active");
        cudaGraph_t child = nullptr;
        C10_CUDA_CHECK(cudaGraphCreate(&child, 0));
        auto stream = at::cuda::getCurrentCUDAStream();
        cudaError_t err = cudaStreamBeginCaptureToGraph(
            stream, child, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal);
        if (err != cudaSuccess) {
            cudaGraphDestroy(child);
            C10_CUDA_CHECK(err);
        }
        active_capture_graph = child;
        active_capture_is_child = true;
    }

    void end_stage_capture() {
        TORCH_CHECK(active_capture_graph != nullptr && active_capture_is_child,
                    "No active stage capture to end");
        auto stream = at::cuda::getCurrentCUDAStream();
        cudaGraph_t captured = nullptr;
        cudaError_t err = cudaStreamEndCapture(stream, &captured);
        cudaGraph_t child = active_capture_graph;
        active_capture_graph = nullptr;
        active_capture_is_child = false;
        if (err != cudaSuccess) {
            cudaGraphDestroy(child);
            C10_CUDA_CHECK(err);
        }
        cudaGraphNode_t node = nullptr;
        const size_t n_deps = (tail_node != nullptr) ? 1u : 0u;
        const cudaGraphNode_t* deps = (tail_node != nullptr) ? &tail_node : nullptr;
        err = cudaGraphAddChildGraphNode(&node, root_graph, deps, n_deps, child);
        cudaGraphDestroy(child);
        C10_CUDA_CHECK(err);
        tail_node = node;
        node_count += 1;
    }

    void begin_if_capture(uint64_t handle_raw) {
#if CUDART_VERSION >= 12040
        TORCH_CHECK(graph_exec == nullptr, "Cannot capture after instantiate()");
        TORCH_CHECK(active_capture_graph == nullptr, "A capture is already active");

        cudaGraphNodeParams params = {};
        params.type = cudaGraphNodeTypeConditional;
        params.conditional.handle = static_cast<cudaGraphConditionalHandle>(handle_raw);
        params.conditional.type = cudaGraphCondTypeIf;
        params.conditional.size = 1;

        cudaGraphNode_t node = nullptr;
        const size_t n_deps = (tail_node != nullptr) ? 1u : 0u;
        const cudaGraphNode_t* deps = (tail_node != nullptr) ? &tail_node : nullptr;
        C10_CUDA_CHECK(cudaGraphAddNode(&node, root_graph, deps, nullptr, n_deps, &params));
        tail_node = node;
        node_count += 1;

        cudaGraph_t body_graph = params.conditional.phGraph_out[0];
        auto stream = at::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
            stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
        active_capture_graph = body_graph;
        active_capture_is_child = false;
#else
        TORCH_CHECK(false, "Conditional CUDA graphs require CUDA >= 12.4");
#endif
    }

    void end_if_capture() {
        TORCH_CHECK(active_capture_graph != nullptr && !active_capture_is_child,
                    "No active conditional IF body capture to end");
        auto stream = at::cuda::getCurrentCUDAStream();
        cudaGraph_t captured = nullptr;
        cudaError_t err = cudaStreamEndCapture(stream, &captured);
        active_capture_graph = nullptr;
        active_capture_is_child = false;
        C10_CUDA_CHECK(err);
    }

    void instantiate() {
        TORCH_CHECK(active_capture_graph == nullptr, "Cannot instantiate while capture is active");
        if (graph_exec != nullptr) {
            C10_CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
            graph_exec = nullptr;
        }
        C10_CUDA_CHECK(cudaGraphInstantiate(&graph_exec, root_graph, 0));
    }

    void replay() {
        TORCH_CHECK(graph_exec != nullptr, "Must call instantiate() before replay()");
        auto stream = at::cuda::getCurrentCUDAStream();
        C10_CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    }
};

EchoLockCondGraphImpl* echolock_cond_graph_create() {
    return new EchoLockCondGraphImpl();
}

void echolock_cond_graph_destroy(EchoLockCondGraphImpl* p) {
    delete p;
}

uint64_t echolock_cond_graph_create_handle(EchoLockCondGraphImpl* p, uint32_t default_val, bool assign_default) {
    return p->create_conditional_handle(default_val, assign_default);
}

void echolock_cond_graph_begin_stage(EchoLockCondGraphImpl* p) {
    p->begin_stage_capture();
}

void echolock_cond_graph_end_stage(EchoLockCondGraphImpl* p) {
    p->end_stage_capture();
}

void echolock_cond_graph_begin_if(EchoLockCondGraphImpl* p, uint64_t handle_raw) {
    p->begin_if_capture(handle_raw);
}

void echolock_cond_graph_end_if(EchoLockCondGraphImpl* p) {
    p->end_if_capture();
}

void echolock_cond_graph_instantiate(EchoLockCondGraphImpl* p) {
    p->instantiate();
}

void echolock_cond_graph_replay(EchoLockCondGraphImpl* p) {
    p->replay();
}

int echolock_cond_graph_num_nodes(const EchoLockCondGraphImpl* p) {
    return p->node_count;
}

int echolock_cond_graph_num_handles(const EchoLockCondGraphImpl* p) {
    return p->handle_count;
}
