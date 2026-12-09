// Standalone SM121 (GB10, cc 12.1) Warp-Specialized SMEM-Ring EXL3 Prefill GEMM Kernel.
//
// Targets EXL3 `mul1` 4-bit (K2=8) and 6-bit (K2=12) projections for both dense prefill linears
// (`[M, K] @ W_exl3 -> [M, N]`) and batched/grouped MoE prompt dispatch (including mixed 4-bit
// routed + 6-bit shared experts in a single launch).
//
// Architecture (per CTA):
//   - 6 warps (192 threads): 2 producer/decode warps (warps 0..1) + 4 consumer MMA warps (warps 2..5)
//   - Tile geometry: BM=64 (16 rows/consumer warp), BN=128 (8 EXL3 16x16 n-tiles = 1 Hadamard-128
//     block), BK=32 (CH=2 EXL3 16x16 k-tiles/stage)
//   - 3-stage circular SMEM ring buffer (36.25 KiB static SMEM -> 2 CTAs/SM on SM121's 99 KiB/SM):
//       * Producers overlap `cp.async.cg.shared.global` for XOR-swizzled FP16 A-tiles (bank-conflict-free
//         for `ldmatrix.m8n8.x4`) with `__ldg` + `decode_lane<K2, CB_MUL1>` writing decoded FP16
//         `mma.m16n8k16` B-fragments (`uint4`) into the ring.
//       * Consumers are 100% width-agnostic: they execute `ldmatrix.x4` + `LDS.128` + `mma.m16n8k16`
//         in FP32 accumulators over the ring, synchronized via lightweight PTX named barriers
//         (`bar.arrive` / `bar.sync`, barrier IDs 1..6, disjoint from `__syncthreads()` barrier 0).
//   - Epilogue: reuses the SMEM union (padded stride 136 floats, conflict-free) for exact 128-wide
//     Walsh-Hadamard transform (`fwht128`), `* HAD_SCALE * svh` (+ optional `+ bias`), storing
//     BF16 / FP16 / FP32.
//   - PDL (Programmatic Dependent Launch) is STRICTLY OFF.
//
// EXL3 trellis bit-stream & `mul1` codebook decode math adapted from ExLlamaV3
// (MIT License, Copyright (c) 2025 Turboderp) and SparkFold `cuda/exl3/{decode.cuh,linear.cu,experts_prompt.cuh}`.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <cstdint>

namespace sm121_exl3_ws {

// ============================================================================
// EXL3 Trellis Decode & Hadamard-128 Math (MIT, after ExLlamaV3 / SparkFold)
// ============================================================================

enum Codebook : int { CB_MUL1 = 2 };
enum DType : int { DTYPE_F16 = 0, DTYPE_BF16 = 1, DTYPE_F32 = 2 };

constexpr float HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

// 32-bit words per 16x16 EXL3 tile: 256 values * (K2 / 2) bits / 32 = 4 * K2 words.
template <int K2>
__host__ __device__ constexpr int tile_words() {
    return 4 * K2;
}

// E(p): exclusive bit end of value p's 16-bit window in the tile's bitstream.
template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

// Maximum 32-bit words spanned by any lane's 8 consecutive windows (2 for K2=8, 3 for K2=12).
template <int K2>
__host__ __device__ constexpr int lane_words() {
    int most = 0;
    for (int l = 0; l < 32; ++l) {
        const int first = (stream_end<K2>(8 * l) - 16 + 128 * K2) % 32;
        const int need = first + stream_end<K2>(8 * l + 7) - stream_end<K2>(8 * l) + 16;
        most = need > most ? need : most;
    }
    return (most + 31) / 32;
}

// First 32-bit word index and bit offset within that word for lane `lane`.
template <int K2>
__device__ __forceinline__ void lane_start(int lane, int& word, int& offset) {
    const int first = 4 * lane * K2 + K2 / 2 - 16 + 128 * K2;  // E(8*lane) - 16, non-negative
    word = (first >> 5) % tile_words<K2>();
    offset = first & 31;
}

// Extract bits [d, d + 16) from big-endian 96-bit stream hi:mid:lo.
__device__ __forceinline__ uint32_t window16(uint32_t hi, uint32_t mid, uint32_t lo, int d) {
    if (d <= 16) return (hi >> (16 - d)) & 0xffffu;
    if (d < 32) return __funnelshift_l(mid, hi, d) >> 16;
    if (d <= 48) return (mid >> (48 - d)) & 0xffffu;
    return __funnelshift_l(lo, mid, d - 32) >> 16;
}

// Unpack lane's 8 16-bit trellis states from its loaded words.
template <int K2>
__device__ __forceinline__ void lane_states(const uint32_t (&w)[lane_words<K2>()], int lane, uint32_t (&s)[8]) {
    int word, offset;
    lane_start<K2>(lane, word, offset);
    const uint32_t c = lane_words<K2>() > 2 ? w[lane_words<K2>() > 2 ? 2 : 0] : 0u;
    const uint32_t hi = __funnelshift_l(w[1], w[0], offset);
    const uint32_t mid = __funnelshift_l(c, w[1], offset);
    const uint32_t lo = c << offset;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s[j] = window16(hi, mid, lo, stream_end<K2>(j) - stream_end<K2>(0));
    }
}

// Decode two 16-bit states through the EXL3 `mul1` codebook into a packed bf16x2 (uint32_t).
// Using native BF16 MMA eliminates the IEEE FP16 65504.0 activation-outlier overflow/NaN hazard!
template <int CB>
__device__ __forceinline__ uint32_t decode2(uint32_t s0, uint32_t s1) {
    static_assert(CB == CB_MUL1, "sm121_exl3_prefill_ws targets CB_MUL1");
    const uint32_t x0 = s0 * 0x83DCD12Du;
    const uint32_t x1 = s1 * 0x83DCD12Du;
    // Unsigned dp4a.u32.u32: 0x6400 is FP16(1024.0) where ULP=1.0 -> exact FP16(1024 + byte_sum).
    const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t hh = __byte_perm(h0, h1, 0x5410u);
    const half2 r = __hfma2(
        *reinterpret_cast<const half2*>(&hh),
        __half2half2(__ushort_as_half(static_cast<unsigned short>(0x1eeeu))),
        __half2half2(__ushort_as_half(static_cast<unsigned short>(0xc931u))));
    const __nv_bfloat162 bf = __float22bfloat162_rn(__half22float2(r));
    return *reinterpret_cast<const uint32_t*>(&bf);
}

// Decode lane's 8 values of a 16x16 EXL3 tile straight into two mma.m16n8k16 B fragments.
template <int K2, int CB>
__device__ __forceinline__ void decode_lane(const uint32_t (&w)[lane_words<K2>()], int lane, uint32_t (&b0)[2],
                                            uint32_t (&b1)[2]) {
    uint32_t s[8];
    lane_states<K2>(w, lane, s);
    b0[0] = decode2<CB>(s[0], s[1]);
    b0[1] = decode2<CB>(s[2], s[3]);
    b1[0] = decode2<CB>(s[4], s[5]);
    b1[1] = decode2<CB>(s[6], s[7]);
}

// Tile (row=k, col=n) coordinates within 16x16 tile for lane's value j in 0..7.
__device__ __forceinline__ int value_row(int lane, int j) {
    return 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
}
__device__ __forceinline__ int value_col(int lane, int j) {
    return (lane >> 2) + 8 * (j >> 2);
}

// Unscaled 128-point Sylvester Walsh-Hadamard transform (4 fp32 values per lane, fixed butterfly order).
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? (o - v[j]) : (v[j] + o);
        }
    }
}

// ============================================================================
// PTX Primitives (Warp-Specialized Barriers, cp.async, ldmatrix, mma.m16n8k16)
// ============================================================================

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void bar_sync(int id, int count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void bar_arrive(int id, int count) {
    asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(count) : "memory");
}

__device__ __forceinline__ void cp_async16(uint32_t dst_smem, const void* src_gmem, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem), "l"(src_gmem), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

__device__ __forceinline__ void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], uint32_t smem_addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(smem_addr));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// SM120a / SM121a Blackwell block-scaled MXFP8-E4M3 Tensor Core MMA (200 TOPS on GB10).
// Dense projections ONLY (never used for routed MoE experts).
__device__ __forceinline__ void mma16832_mxfp8(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1,
    uint32_t sa,
    uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
#else
    __trap();
#endif
}

// Direct EXL3 `mul1` decode to scaled FP8-E4M3 pair (64x pre-scaled -> exact ue8m0 scale 2^-6 = 121).
// Exact power-of-2 FP16 constants: 64 * 0x1EEE = 0x36EE, 64 * 0xC931 = 0xE131.
// `mul1` values in [-3.453125, +3.34765625] map to [-221.0, +214.25], strictly within E4M3 normal range.
template <int CB>
__device__ __forceinline__ uint16_t decode2_fp8_scaled64(uint32_t s0, uint32_t s1) {
    static_assert(CB == CB_MUL1, "sm121_exl3_prefill_ws targets CB_MUL1");
    const uint32_t x0 = s0 * 0x83DCD12Du;
    const uint32_t x1 = s1 * 0x83DCD12Du;
    const uint32_t h0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t h1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const uint32_t hh = __byte_perm(h0, h1, 0x5410u);
    const half2 r = __hfma2(
        *reinterpret_cast<const half2*>(&hh),
        __half2half2(__ushort_as_half(static_cast<unsigned short>(0x36eeu))),
        __half2half2(__ushort_as_half(static_cast<unsigned short>(0xe131u))));
    const __half2_raw raw = *reinterpret_cast<const __half2_raw*>(&r);
    return static_cast<uint16_t>(__nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3));
}

// Repack 4-lane EXL3 tile k-values (2*t, 2*t+1, 8+2*t, 8+2*t+1) into mma.m16n8k32 B k-half (4*t..4*t+3).
__device__ __forceinline__ uint32_t repack_k16_fp8(uint16_t p_lo, uint16_t p_hi, int lane) {
    const uint32_t lo_u = static_cast<uint32_t>(p_lo);
    const uint32_t hi_u = static_cast<uint32_t>(p_hi);
    const uint32_t lo_p = __shfl_xor_sync(0xffffffffu, lo_u, 1);
    const uint32_t hi_p = __shfl_xor_sync(0xffffffffu, hi_u, 1);
    const uint32_t q_lo = lo_u | (lo_p << 16);
    const uint32_t q_hi = hi_u | (hi_p << 16);
    const int src = (lane & ~3) | ((lane & 1) << 1);
    const uint32_t r_lo = __shfl_sync(0xffffffffu, q_lo, src);
    const uint32_t r_hi = __shfl_sync(0xffffffffu, q_hi, src);
    return (lane & 2) ? r_hi : r_lo;
}

template <int K2, int CB>
__device__ __forceinline__ void decode_lane_fp8_scaled64(
    const uint32_t (&w)[lane_words<K2>()],
    int lane,
    uint32_t& b0_k16,
    uint32_t& b1_k16) {
    uint32_t s[8];
    lane_states<K2>(w, lane, s);
    const uint16_t c0_lo = decode2_fp8_scaled64<CB>(s[0], s[1]);
    const uint16_t c0_hi = decode2_fp8_scaled64<CB>(s[2], s[3]);
    const uint16_t c1_lo = decode2_fp8_scaled64<CB>(s[4], s[5]);
    const uint16_t c1_hi = decode2_fp8_scaled64<CB>(s[6], s[7]);
    b0_k16 = repack_k16_fp8(c0_lo, c0_hi, lane);
    b1_k16 = repack_k16_fp8(c1_lo, c1_hi, lane);
}

// ============================================================================
// Vectorized FP16 / BF16 / FP32 I/O Helpers
// ============================================================================

__device__ __forceinline__ void load4(const void* p, int dtype, size_t idx, float (&v)[4]) {
    if (dtype == DTYPE_F32) {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(p) + idx);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    } else if (dtype == DTYPE_BF16) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(p) + idx);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const half*>(p) + idx);
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void store4(void* p, int dtype, size_t idx, const float (&v)[4]) {
    if (dtype == DTYPE_F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(p) + idx) = make_float4(v[0], v[1], v[2], v[3]);
    } else if (dtype == DTYPE_BF16) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v[0], v[1]);
        __nv_bfloat162 b = __floats2bfloat162_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(p) + idx) = u;
    } else {
        half2 a = __floats2half2_rn(v[0], v[1]);
        half2 b = __floats2half2_rn(v[2], v[3]);
        uint2 u;
        u.x = *reinterpret_cast<uint32_t*>(&a);
        u.y = *reinterpret_cast<uint32_t*>(&b);
        *reinterpret_cast<uint2*>(static_cast<half*>(p) + idx) = u;
    }
}

static inline int dtype_of(const at::Tensor& t) {
    if (t.scalar_type() == at::kFloat) return DTYPE_F32;
    if (t.scalar_type() == at::kBFloat16) return DTYPE_BF16;
    return DTYPE_F16;
}

// ============================================================================
// Self-Contained 128-Wide Input Hadamard Rotation Kernels
// ============================================================================

// Dense input rotation: xh[m, k] = fp16(((x[m, :] * suh[:]) @ H_128) / sqrt(128))
__global__ void __launch_bounds__(128) rot_in_dense_kernel(
    const void* __restrict__ x,
    int x_dtype,
    const half* __restrict__ suh,
    half* __restrict__ xh,
    int M,
    int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= M || blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, static_cast<size_t>(row) * K + k, v);
    load4(suh, DTYPE_F16, static_cast<size_t>(k), s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, DTYPE_BF16, static_cast<size_t>(row) * K + k, v);
}

// Dense input rotation + fused per-32-element MXFP8-E4M3 quantization (ue8m0 block scale).
__global__ void __launch_bounds__(128) rot_in_mxfp8_dense_kernel(
    const void* __restrict__ x,
    int x_dtype,
    const half* __restrict__ suh,
    uint8_t* __restrict__ xh_fp8,
    uint8_t* __restrict__ xh_scales,
    int M,
    int K) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    const int lane = threadIdx.x & 31;
    if (row >= M || blk * 128 >= K) return;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, static_cast<size_t>(row) * K + k, v);
    load4(suh, DTYPE_F16, static_cast<size_t>(k), s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;

    // 8 consecutive lanes = 32 elements = 1 MXFP8 K-block.
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    int e_a = 1;
    float inv_scale = 0.0f;
    if (amax > 0.0f) {
        const float q = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(q);
        int exp_biased = static_cast<int>((bits >> 23) & 0xffu);
        if ((bits & 0x7fffffu) != 0u) exp_biased += 1;
        if (exp_biased < 1) exp_biased = 1;
        if (exp_biased > 253) exp_biased = 253;
        e_a = exp_biased;
        inv_scale = __uint_as_float(static_cast<uint32_t>(254 - e_a) << 23);
    }

    const uint16_t q01 = static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv_scale, v[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    const uint16_t q23 = static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv_scale, v[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    const uint32_t packed = static_cast<uint32_t>(q01) | (static_cast<uint32_t>(q23) << 16);
    *reinterpret_cast<uint32_t*>(xh_fp8 + static_cast<size_t>(row) * K + k) = packed;

    if ((lane & 7) == 0) {
        const int kb = blk * 4 + (lane >> 3);
        xh_scales[static_cast<size_t>(row) * (K >> 5) + kb] = static_cast<uint8_t>(e_a);
    }
}

// Grouped/MoE input rotation: xh[p, k] = bf16(((x[p / slots, :] * suh[expert_ids[p], :]) @ H_128) / sqrt(128))
__global__ void __launch_bounds__(128) rot_in_grouped_kernel(
    const void* __restrict__ x,
    int x_dtype,
    const half* __restrict__ suh_e,
    const int* __restrict__ expert_ids,
    half* __restrict__ xh,
    int P,
    int K,
    int slots,
    int E) {
    const int p = blockIdx.x;
    const int blk = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (p >= P || blk * 128 >= K) return;
    const int e = expert_ids[p];
    if (e < 0 || e >= E) return;
    const int row = slots > 1 ? (p / slots) : p;
    const int k = blk * 128 + 4 * lane;
    float v[4], s[4];
    load4(x, x_dtype, static_cast<size_t>(row) * K + k, v);
    load4(suh_e, DTYPE_F16, static_cast<size_t>(e) * K + k, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= s[j];
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= HAD_SCALE;
    store4(xh, DTYPE_BF16, static_cast<size_t>(p) * K + k, v);
}

// ============================================================================
// Warp-Specialized SMEM-Ring EXL3 Prefill GEMM Core Constants & Shared Memory
// ============================================================================

constexpr int BM = 64;             // 4 consumer warps x 16 rows
constexpr int BN = 128;            // 8 EXL3 16x16 n-tiles = 1 Hadamard-128 block
constexpr int BK = 32;             // CH=2 EXL3 16x16 k-tiles per ring stage
constexpr int CH = 2;              // BK / 16
constexpr int NT = 8;              // BN / 16
constexpr int STAGES = 3;          // 3-stage circular SMEM ring
constexpr int PROD_WARPS = 2;      // warps 0..1: cp.async A + __ldg & decode_lane B
constexpr int CONS_WARPS = 4;      // warps 2..5: ldmatrix A + LDS.128 B + mma.m16n8k16
constexpr int CTA_WARPS = PROD_WARPS + CONS_WARPS;  // 6 warps
constexpr int CTA_THREADS = CTA_WARPS * 32;         // 192 threads
constexpr int GROUP_M = 8;         // 2D CTA rasterization group for L2 trellis reuse
constexpr int EPILOGUE_STRIDE = 136;  // 128 + 8 floats (bank-conflict-free float2 store & float4 load)

// PTX named barrier IDs (strictly disjoint from bar 0 used by __syncthreads()).
constexpr int FULL_BAR_BASE = 1;   // bars 1, 2, 3
constexpr int EMPTY_BAR_BASE = 4;  // bars 4, 5, 6

struct alignas(128) PrefillWsSmem {
    union {
        struct {
            // 3 stages x (2 k-tiles x 8 n-tiles x 32 lanes) x 16B = 24,576 B (exact multiple of 128 B)
            uint4 sb[STAGES][CH * NT * 32];
            // 3 stages x (64 rows x 4 chunks of 16B = 32 FP16/row) = 12,288 B (starts at +24,576 B, 128 B aligned)
            uint4 sa[STAGES][BM * 4];
        } ring;
        // 64 rows x 136 floats = 34,816 B (fits inside 36,864 B ring union -> 0 extra SMEM)
        float epilogue[BM][EPILOGUE_STRIDE];
    };
    int rows_sh[BM];  // 256 B (row map for grouped/MoE dispatch)
};

// Total static SMEM = 37,120 B (~36.25 KiB < 48 KiB default, 2 CTAs/SM on SM121's 99 KiB/SM).
static_assert((sizeof(uint4) * STAGES * CH * NT * 32) % 128 == 0, "sa ring must be 128-byte aligned");
static_assert(sizeof(PrefillWsSmem) <= 40 * 1024, "PrefillWsSmem must fit 2 CTAs/SM on SM121");

// Producer helper: load & decode all NT=8 n-tiles for k-tile `kt` into `sb_stage[pw * NT ..]`.
template <int K2>
__device__ __forceinline__ void produce_b_ktile(
    const uint32_t* __restrict__ T_nb,
    int64_t stride_k,
    int kt,
    int pw,
    int lane,
    uint4* __restrict__ sb_stage) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const uint32_t* tile_row = T_nb + static_cast<size_t>(kt) * static_cast<size_t>(stride_k);
    int word, offset;
    lane_start<K2>(lane, word, offset);
    (void)offset;

    uint32_t raw[NT][LW];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint32_t* tp = tile_row + j * TW;
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            raw[j][q] = __ldg(tp + (word + q) % TW);
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        uint32_t b0[2], b1[2];
        decode_lane<K2, CB_MUL1>(raw[j], lane, b0, b1);
        sb_stage[(pw * NT + j) * 32 + lane] = make_uint4(b0[0], b0[1], b1[0], b1[1]);
    }
}

// Consumer helper: execute `mma.m16n8k16` across all `num_steps` stages of the 3-stage SMEM ring.
// Completely width-agnostic (independent of K2).
__device__ __forceinline__ void consume_ring_mma(
    const PrefillWsSmem& smem,
    int num_steps,
    int cw,
    int lane,
    float (&acc)[NT][2][4]) {
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    const int ar = lane & 15;
    const int row_base = cw * 16 + ar;
    const int swiz_row = (row_base >> 1) & 3;
    const int half_col = lane >> 4;  // 0 for k-half 0..7, 1 for k-half 8..15

#pragma unroll 1
    for (int step = 0; step < num_steps; ++step) {
        const int s = step % STAGES;
        bar_sync(FULL_BAR_BASE + s, CTA_THREADS);

        const uint4* sb_stage = smem.ring.sb[s];
        const uint4* sa_stage = smem.ring.sa[s];
#pragma unroll
        for (int kc = 0; kc < CH; ++kc) {
            uint32_t a[4];
            const int c = kc * 2 + half_col;
            ldmatrix_x4(a, smem_u32(&sa_stage[row_base * 4 + (c ^ swiz_row)]));
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const uint4 b = sb_stage[(kc * NT + i) * 32 + lane];
                const uint32_t b0[2] = {b.x, b.y};
                const uint32_t b1[2] = {b.z, b.w};
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
        }

        if (step + STAGES < num_steps) {
            bar_arrive(EMPTY_BAR_BASE + s, CTA_THREADS);
        }
    }
}

// Consumer epilogue helper: store 16x128 accumulators -> SMEM -> fwht128 -> * HAD_SCALE * svh (+ bias) -> global Y.
template <bool USE_ROW_MAP>
__device__ __forceinline__ void consumer_fwht_epilogue(
    PrefillWsSmem& smem,
    const float (&acc)[NT][2][4],
    const half* __restrict__ svh,
    const half* __restrict__ bias,
    void* __restrict__ y,
    int y_dtype,
    int M,
    int N,
    int m0,
    int col0,
    int cw,
    int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    float* st = &smem.epilogue[cw * 16][0];

#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(st + g * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][0], acc[i][h][1]);
            *reinterpret_cast<float2*>(st + (g + 8) * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][2], acc[i][h][3]);
        }
    }
    __syncwarp();

    const int n_col = col0 + 4 * lane;
    float sv[4], bv[4];
    load4(svh, DTYPE_F16, static_cast<size_t>(n_col), sv);
    if (bias != nullptr) {
        load4(bias, DTYPE_F16, static_cast<size_t>(n_col), bv);
    }

    for (int r = 0; r < 16; ++r) {
        const int out_row = USE_ROW_MAP ? smem.rows_sh[cw * 16 + r] : (m0 + cw * 16 + r);
        if (USE_ROW_MAP) {
            if (out_row < 0) continue;
        } else {
            if (out_row >= M) break;
        }
        const float4 u = *reinterpret_cast<const float4*>(st + r * EPILOGUE_STRIDE + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float val = v[j] * HAD_SCALE * sv[j];
            if (bias != nullptr) val += bv[j];
            v[j] = val;
        }
        store4(y, y_dtype, static_cast<size_t>(out_row) * N + n_col, v);
    }
}

// ============================================================================
// Dense Prefill Warp-Specialized Kernel: [M, K] @ W_exl3 -> [M, N]
// ============================================================================

template <int K2>
__global__ void __launch_bounds__(CTA_THREADS, 2) exl3_prefill_ws_dense_kernel(
    const half* __restrict__ xh,
    const uint32_t* __restrict__ T,
    int64_t stride_k,
    int64_t stride_nb,
    const half* __restrict__ svh,
    const half* __restrict__ bias,
    void* __restrict__ y,
    int y_dtype,
    int M,
    int K,
    int N) {
    // 2D L2-friendly CTA rasterization (GROUP_M M-tiles share the same 128-col trellis strip in L2).
    const int nm = (M + BM - 1) / BM;
    const int nb_total = N / BN;
    const int pid = blockIdx.x;
    const int per = GROUP_M * nb_total;
    const int first_m = (pid / per) * GROUP_M;
    const int grp_m = (nm - first_m) < GROUP_M ? (nm - first_m) : GROUP_M;
    const int pm = first_m + (pid % per) % grp_m;
    const int nb = (pid % per) / grp_m;

    const int m0 = pm * BM;
    if (m0 >= M || nb >= nb_total) return;

    __shared__ PrefillWsSmem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_steps = (K >> 4) / CH;  // K % 128 == 0 -> exact multiple of 4
    const int col0 = nb * BN;
    const uint32_t* T_nb = T + static_cast<size_t>(nb) * static_cast<size_t>(stride_nb);

    float acc[NT][2][4];

    if (warp < PROD_WARPS) {
        // Producer warps (warps 0..1, 64 threads): stage A via cp.async + decode EXL3 B into ring.
        const int pw = warp;
#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            if (step >= STAGES) {
                bar_sync(EMPTY_BAR_BASE + s, CTA_THREADS);
            }

            // 64 producer threads x 4 chunks = 256 x 16B = BM(64) x BK(32) FP16 A-tile.
            uint4* sa_stage = smem.ring.sa[s];
            const int k_base = step * BK;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + 64 * i;
                const int r = idx >> 2;
                const int c = idx & 3;
                const int row = m0 + r;
                const bool ok = row < M;
                const half* src = xh + static_cast<size_t>(ok ? row : 0) * K + k_base + c * 8;
                const int swiz_c = c ^ ((r >> 1) & 3);
                cp_async16(smem_u32(&sa_stage[r * 4 + swiz_c]), src, ok);
            }
            cp_async_commit();

            // Overlap trellis global loads & `mul1` decode with A-tile cp.async copies.
            produce_b_ktile<K2>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);

            cp_async_wait0();
            bar_arrive(FULL_BAR_BASE + s, CTA_THREADS);
        }
    } else {
        // Consumer warps (warps 2..5, 128 threads): width-agnostic Tensor Core mma.m16n8k16 chain.
        consume_ring_mma(smem, num_steps, warp - PROD_WARPS, lane, acc);
    }

    // Reclaim the SMEM ring union safely for the 128-wide Hadamard epilogue.
    __syncthreads();
    if (warp < PROD_WARPS) return;

    consumer_fwht_epilogue<false>(smem, acc, svh, bias, y, y_dtype, M, N, m0, col0, warp - PROD_WARPS, lane);
}

// ============================================================================
// Batched / Grouped MoE Prefill Warp-Specialized Kernel (Mixed K2=8 & K2=12)
// ============================================================================

__global__ void __launch_bounds__(CTA_THREADS, 2) exl3_prefill_ws_grouped_kernel(
    const half* __restrict__ xh,
    const int64_t* __restrict__ trellis_ptrs,
    const int* __restrict__ k2_arr,
    const half* __restrict__ svh_e,
    const half* __restrict__ bias_e,
    const int* __restrict__ items,    // [num_items, 3]: (expert_id, member_offset, count <= 64)
    const int* __restrict__ counts,   // optional device scalar [1] active item count (nullptr -> use items_max)
    const int* __restrict__ members,  // optional row index map (nullptr -> contiguous member_offset + r)
    void* __restrict__ y,
    int y_dtype,
    int K,
    int N,
    int E,
    int items_max) {
    const int nb = blockIdx.x;
    const int item_idx = blockIdx.y;
    const int active_items = counts != nullptr ? counts[0] : items_max;
    if (item_idx >= active_items || item_idx >= items_max) return;

    const int e = items[3 * item_idx + 0];
    const int first = items[3 * item_idx + 1];
    const int cnt = items[3 * item_idx + 2];
    if (e < 0 || e >= E || cnt <= 0) return;

    const int k2 = k2_arr[e];
    if (k2 != 8 && k2 != 12) return;

    __shared__ PrefillWsSmem smem;

    const int tid = threadIdx.x;
    if (tid < BM) {
        smem.rows_sh[tid] = tid < cnt ? (members != nullptr ? members[first + tid] : (first + tid)) : -1;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_steps = (K >> 4) / CH;
    const int col0 = nb * BN;
    const int ntiles = N >> 4;
    const int tw = 4 * k2;
    const int64_t stride_k = static_cast<int64_t>(ntiles) * tw;
    const int64_t stride_nb = static_cast<int64_t>(8) * tw;
    const uint32_t* T_nb = reinterpret_cast<const uint32_t*>(trellis_ptrs[e]) + static_cast<size_t>(nb) * stride_nb;

    float acc[NT][2][4];

    if (warp < PROD_WARPS) {
        // Width-polymorphic producer: dispatches K2=8 (4-bit routed) or K2=12 (6-bit shared) in one launch!
        const int pw = warp;
#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            if (step >= STAGES) {
                bar_sync(EMPTY_BAR_BASE + s, CTA_THREADS);
            }

            uint4* sa_stage = smem.ring.sa[s];
            const int k_base = step * BK;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + 64 * i;
                const int r = idx >> 2;
                const int c = idx & 3;
                const int row = smem.rows_sh[r];
                const bool ok = row >= 0;
                const half* src = xh + static_cast<size_t>(ok ? row : 0) * K + k_base + c * 8;
                const int swiz_c = c ^ ((r >> 1) & 3);
                cp_async16(smem_u32(&sa_stage[r * 4 + swiz_c]), src, ok);
            }
            cp_async_commit();

            if (k2 == 8) {
                produce_b_ktile<8>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);
            } else {
                produce_b_ktile<12>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);
            }

            cp_async_wait0();
            bar_arrive(FULL_BAR_BASE + s, CTA_THREADS);
        }
    } else {
        // Consumer warps run identical width-blind mma.m16n8k16 regardless of K2!
        consume_ring_mma(smem, num_steps, warp - PROD_WARPS, lane, acc);
    }

    __syncthreads();
    if (warp < PROD_WARPS) return;

    const half* svh_ptr = svh_e + static_cast<size_t>(e) * N;
    const half* bias_ptr = bias_e != nullptr ? (bias_e + static_cast<size_t>(e) * N) : nullptr;
    consumer_fwht_epilogue<true>(smem, acc, svh_ptr, bias_ptr, y, y_dtype, 0, N, 0, col0, warp - PROD_WARPS, lane);
}

// ============================================================================
// BM=16 Grouped-MoE Specialization (512-Expert Small M_expert ~ 10: 3 CTAs/SM)
// ============================================================================

constexpr int BM16 = 16;
constexpr int CONS_WARPS16 = 1;
constexpr int CTA_WARPS16 = PROD_WARPS + CONS_WARPS16;  // 3 warps
constexpr int CTA_THREADS16 = CTA_WARPS16 * 32;         // 96 threads

struct alignas(128) PrefillWsBm16Smem {
    union {
        struct {
            uint4 sb[STAGES][CH * NT * 32];  // 24,576 B (128B aligned)
            uint4 sa[STAGES][BM16 * 4];      // 3,072 B  (128B aligned)
        } ring;
        float epilogue[BM16][EPILOGUE_STRIDE];  // 8,704 B
    };
    int rows_sh[BM16];  // 64 B
};

static_assert(sizeof(PrefillWsBm16Smem) <= 30 * 1024, "PrefillWsBm16Smem must fit 3 CTAs/SM on SM121");

__global__ void __launch_bounds__(CTA_THREADS16, 3) exl3_prefill_ws_grouped_bm16_kernel(
    const half* __restrict__ xh,
    const int64_t* __restrict__ trellis_ptrs,
    const int* __restrict__ k2_arr,
    const half* __restrict__ svh_e,
    const half* __restrict__ bias_e,
    const int* __restrict__ items,    // [num_items, 3]: (expert_id, member_offset, count <= 16)
    const int* __restrict__ counts,   // optional device scalar [1]
    const int* __restrict__ members,  // optional row index map
    void* __restrict__ y,
    int y_dtype,
    int K,
    int N,
    int E,
    int items_max) {
    const int nb = blockIdx.x;
    const int item_idx = blockIdx.y;
    const int active_items = counts != nullptr ? counts[0] : items_max;
    if (item_idx >= active_items || item_idx >= items_max) return;

    const int e = items[3 * item_idx + 0];
    const int first = items[3 * item_idx + 1];
    const int cnt = items[3 * item_idx + 2];
    if (e < 0 || e >= E || cnt <= 0) return;

    const int k2 = k2_arr[e];
    if (k2 != 8 && k2 != 12) return;

    __shared__ PrefillWsBm16Smem smem;

    const int tid = threadIdx.x;
    if (tid < BM16) {
        smem.rows_sh[tid] = tid < cnt ? (members != nullptr ? members[first + tid] : (first + tid)) : -1;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_steps = (K >> 4) / CH;
    const int col0 = nb * BN;
    const int ntiles = N >> 4;
    const int tw = 4 * k2;
    const int64_t stride_k = static_cast<int64_t>(ntiles) * tw;
    const int64_t stride_nb = static_cast<int64_t>(8) * tw;
    const uint32_t* T_nb = reinterpret_cast<const uint32_t*>(trellis_ptrs[e]) + static_cast<size_t>(nb) * stride_nb;

    float acc[NT][2][4];

    if (warp < PROD_WARPS) {
        const int pw = warp;
        const int r = tid >> 2;  // 0..15
        const int c = tid & 3;   // 0..3
        const int row = smem.rows_sh[r];
        const bool ok = row >= 0;
        const int swiz_c = c ^ ((r >> 1) & 3);
#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            if (step >= STAGES) {
                bar_sync(EMPTY_BAR_BASE + s, CTA_THREADS16);
            }

            uint4* sa_stage = smem.ring.sa[s];
            const int k_base = step * BK;
            const half* src = xh + static_cast<size_t>(ok ? row : 0) * K + k_base + c * 8;
            cp_async16(smem_u32(&sa_stage[r * 4 + swiz_c]), src, ok);
            cp_async_commit();

            if (k2 == 8) {
                produce_b_ktile<8>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);
            } else {
                produce_b_ktile<12>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);
            }

            cp_async_wait0();
            bar_arrive(FULL_BAR_BASE + s, CTA_THREADS16);
        }
    } else {
        // Single consumer warp (cw = 0) computes exact 16x128 tile without wasted padded rows.
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        const int ar = lane & 15;
        const int swiz_row = (ar >> 1) & 3;
        const int half_col = lane >> 4;

#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            bar_sync(FULL_BAR_BASE + s, CTA_THREADS16);

            const uint4* sb_stage = smem.ring.sb[s];
            const uint4* sa_stage = smem.ring.sa[s];
#pragma unroll
            for (int kc = 0; kc < CH; ++kc) {
                uint32_t a[4];
                const int c = kc * 2 + half_col;
                ldmatrix_x4(a, smem_u32(&sa_stage[ar * 4 + (c ^ swiz_row)]));
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    const uint4 b = sb_stage[(kc * NT + i) * 32 + lane];
                    const uint32_t b0[2] = {b.x, b.y};
                    const uint32_t b1[2] = {b.z, b.w};
                    mma16816(acc[i][0], a, b0);
                    mma16816(acc[i][1], a, b1);
                }
            }

            if (step + STAGES < num_steps) {
                bar_arrive(EMPTY_BAR_BASE + s, CTA_THREADS16);
            }
        }
    }

    __syncthreads();
    if (warp < PROD_WARPS) return;

    const half* svh_ptr = svh_e + static_cast<size_t>(e) * N;
    const half* bias_ptr = bias_e != nullptr ? (bias_e + static_cast<size_t>(e) * N) : nullptr;
    const int g = lane >> 2;
    const int t = lane & 3;
    float* st = &smem.epilogue[0][0];

#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(st + g * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][0], acc[i][h][1]);
            *reinterpret_cast<float2*>(st + (g + 8) * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][2], acc[i][h][3]);
        }
    }
    __syncwarp();

    const int n_col = col0 + 4 * lane;
    float sv[4], bv[4];
    load4(svh_ptr, DTYPE_F16, static_cast<size_t>(n_col), sv);
    if (bias_ptr != nullptr) {
        load4(bias_ptr, DTYPE_F16, static_cast<size_t>(n_col), bv);
    }

    for (int r = 0; r < BM16; ++r) {
        const int out_row = smem.rows_sh[r];
        if (out_row < 0) continue;
        const float4 u = *reinterpret_cast<const float4*>(st + r * EPILOGUE_STRIDE + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float val = v[j] * HAD_SCALE * sv[j];
            if (bias_ptr != nullptr) val += bv[j];
            v[j] = val;
        }
        store4(y, y_dtype, static_cast<size_t>(out_row) * N + n_col, v);
    }
}

// ============================================================================
// Direct-Codebook EXL3 -> MXFP8-E4M3 Dense Prefill Kernel (200 TOPS, Dense Only)
// ============================================================================

struct alignas(128) PrefillWsMxfp8Smem {
    union {
        struct {
            // 3 stages x (2 k-tiles x 8 n-tiles x 32 lanes) x 8B (uint2) = 12,288 B
            uint2 sb[STAGES][CH * NT * 32];
            // 3 stages x (64 rows x 2 chunks of 16B = 32 FP8/row) = 6,144 B
            uint4 sa[STAGES][BM * 2];
            // 3 stages x 64 rows x 1B ue8m0 scale = 192 B
            uint8_t sfa[STAGES][BM];
        } ring;
        float epilogue[BM][EPILOGUE_STRIDE];  // 34,816 B
    };
};

static_assert((sizeof(uint2) * STAGES * CH * NT * 32) % 128 == 0, "mxfp8 sa ring must be 128B aligned");
static_assert(sizeof(PrefillWsMxfp8Smem) <= 36 * 1024, "PrefillWsMxfp8Smem must fit 2 CTAs/SM on SM121");

template <int K2>
__device__ __forceinline__ void produce_b_ktile_fp8(
    const uint32_t* __restrict__ T_nb,
    int64_t stride_k,
    int kt,
    int pw,
    int lane,
    uint2* __restrict__ sb_stage) {
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const uint32_t* tile_row = T_nb + static_cast<size_t>(kt) * static_cast<size_t>(stride_k);
    int word, offset;
    lane_start<K2>(lane, word, offset);
    (void)offset;

    uint32_t raw[NT][LW];
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        const uint32_t* tp = tile_row + j * TW;
#pragma unroll
        for (int q = 0; q < LW; ++q) {
            raw[j][q] = __ldg(tp + (word + q) % TW);
        }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        uint32_t b0_k16, b1_k16;
        decode_lane_fp8_scaled64<K2, CB_MUL1>(raw[j], lane, b0_k16, b1_k16);
        sb_stage[(pw * NT + j) * 32 + lane] = make_uint2(b0_k16, b1_k16);
    }
}

template <int K2>
__global__ void __launch_bounds__(CTA_THREADS, 2) exl3_prefill_ws_dense_mxfp8_kernel(
    const uint8_t* __restrict__ xh_fp8,
    const uint8_t* __restrict__ xh_scales,
    const uint32_t* __restrict__ T,
    int64_t stride_k,
    int64_t stride_nb,
    const half* __restrict__ svh,
    const half* __restrict__ bias,
    void* __restrict__ y,
    int y_dtype,
    int M,
    int K,
    int N) {
    const int nm = (M + BM - 1) / BM;
    const int nb_total = N / BN;
    const int pid = blockIdx.x;
    const int per = GROUP_M * nb_total;
    const int first_m = (pid / per) * GROUP_M;
    const int grp_m = (nm - first_m) < GROUP_M ? (nm - first_m) : GROUP_M;
    const int pm = first_m + (pid % per) % grp_m;
    const int nb = (pid % per) / grp_m;

    const int m0 = pm * BM;
    if (m0 >= M || nb >= nb_total) return;

    __shared__ PrefillWsMxfp8Smem smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_steps = K >> 5;  // K / 32 (BK = 32)
    const int col0 = nb * BN;
    const uint32_t* T_nb = T + static_cast<size_t>(nb) * static_cast<size_t>(stride_nb);

    float acc[NT][2][4];

    if (warp < PROD_WARPS) {
        const int pw = warp;
        const int scale_row = m0 + tid;
        const bool scale_ok = scale_row < M;
#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            if (step >= STAGES) {
                bar_sync(EMPTY_BAR_BASE + s, CTA_THREADS);
            }

            // 64 producer threads x 2 chunks = 128 x 16B = BM(64) x BK(32) FP8 A-tile.
            uint4* sa_stage = smem.ring.sa[s];
            const int k_base = step * BK;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + 64 * i;
                const int r = idx >> 1;  // 0..63
                const int c = idx & 1;   // 0..1
                const int row = m0 + r;
                const bool ok = row < M;
                const uint8_t* src = xh_fp8 + static_cast<size_t>(ok ? row : 0) * K + k_base + c * 16;
                const int swiz_c = c ^ ((r >> 2) & 1);
                cp_async16(smem_u32(&sa_stage[r * 2 + swiz_c]), src, ok);
            }
            cp_async_commit();

            smem.ring.sfa[s][tid] =
                scale_ok ? xh_scales[static_cast<size_t>(scale_row) * num_steps + step] : 127u;

            produce_b_ktile_fp8<K2>(T_nb, stride_k, step * CH + pw, pw, lane, smem.ring.sb[s]);

            cp_async_wait0();
            bar_arrive(FULL_BAR_BASE + s, CTA_THREADS);
        }
    } else {
        const int cw = warp - PROD_WARPS;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        const int ar = lane & 15;
        const int row_base = cw * 16 + ar;
        const int swiz_row = (row_base >> 2) & 1;
        const int half_col = lane >> 4;  // 0 for k=0..15, 1 for k=16..31
        const int sf_row = cw * 16 + (lane >> 2) + 8 * (lane & 1);
        constexpr uint32_t SB_UE8M0 = 0x79797979u;  // 121 = 127 - 6 -> exact 2^-6 = 1/64

#pragma unroll 1
        for (int step = 0; step < num_steps; ++step) {
            const int s = step % STAGES;
            bar_sync(FULL_BAR_BASE + s, CTA_THREADS);

            const uint2* sb_stage = smem.ring.sb[s];
            const uint4* sa_stage = smem.ring.sa[s];
            const uint32_t sa = static_cast<uint32_t>(smem.ring.sfa[s][sf_row]);

            uint32_t a[4];
            ldmatrix_x4(a, smem_u32(&sa_stage[row_base * 2 + (half_col ^ swiz_row)]));

#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const uint2 b_k0 = sb_stage[(0 * NT + i) * 32 + lane];
                const uint2 b_k1 = sb_stage[(1 * NT + i) * 32 + lane];
                mma16832_mxfp8(acc[i][0], a, b_k0.x, b_k1.x, sa, SB_UE8M0);
                mma16832_mxfp8(acc[i][1], a, b_k0.y, b_k1.y, sa, SB_UE8M0);
            }

            if (step + STAGES < num_steps) {
                bar_arrive(EMPTY_BAR_BASE + s, CTA_THREADS);
            }
        }
    }

    __syncthreads();
    if (warp < PROD_WARPS) return;

    const int cw = warp - PROD_WARPS;
    const int g = lane >> 2;
    const int t = lane & 3;
    float* st = &smem.epilogue[cw * 16][0];

#pragma unroll
    for (int i = 0; i < NT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(st + g * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][0], acc[i][h][1]);
            *reinterpret_cast<float2*>(st + (g + 8) * EPILOGUE_STRIDE + col) =
                make_float2(acc[i][h][2], acc[i][h][3]);
        }
    }
    __syncwarp();

    const int n_col = col0 + 4 * lane;
    float sv[4], bv[4];
    load4(svh, DTYPE_F16, static_cast<size_t>(n_col), sv);
    if (bias != nullptr) {
        load4(bias, DTYPE_F16, static_cast<size_t>(n_col), bv);
    }

    for (int r = 0; r < 16; ++r) {
        const int out_row = m0 + cw * 16 + r;
        if (out_row >= M) break;
        const float4 u = *reinterpret_cast<const float4*>(st + r * EPILOGUE_STRIDE + 4 * lane);
        float v[4] = {u.x, u.y, u.z, u.w};
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float val = v[j] * HAD_SCALE * sv[j];
            if (bias != nullptr) val += bv[j];
            v[j] = val;
        }
        store4(y, y_dtype, static_cast<size_t>(out_row) * N + n_col, v);
    }
}

// ============================================================================
// Verification Unpack Kernel: Trellis -> W_q [K, N] FP16 via decode_lane
// ============================================================================

template <int K2>
__global__ void __launch_bounds__(32) unpack_mul1_kernel(
    const uint32_t* __restrict__ T,
    int64_t stride_k,
    int64_t stride_nb,
    half* __restrict__ W,
    int N) {
    const int nt = blockIdx.x;
    const int kt = blockIdx.y;
    const int lane = threadIdx.x;
    constexpr int TW = tile_words<K2>();
    constexpr int LW = lane_words<K2>();
    const uint32_t* tp = T + static_cast<size_t>(kt) * stride_k + static_cast<size_t>(nt >> 3) * stride_nb +
                         static_cast<size_t>(nt & 7) * TW;
    int word, offset;
    lane_start<K2>(lane, word, offset);
    (void)offset;
    uint32_t w[LW];
#pragma unroll
    for (int q = 0; q < LW; ++q) {
        w[q] = __ldg(tp + (word + q) % TW);
    }
    uint32_t b[2][2];
    decode_lane<K2, CB_MUL1>(w, lane, b[0], b[1]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t v = b[j >> 2][(j >> 1) & 1];
        const unsigned short bf_bits = (j & 1) ? static_cast<unsigned short>(v >> 16)
                                               : static_cast<unsigned short>(v & 0xffffu);
        const float fval = __bfloat162float(__ushort_as_bfloat16(bf_bits));
        W[static_cast<size_t>(kt * 16 + value_row(lane, j)) * N + nt * 16 + value_col(lane, j)] = __float2half(fval);
    }
}

}  // namespace sm121_exl3_ws

// ============================================================================
// C++ Entry Points Called by sm121_exl3_prefill_ws.cpp
// ============================================================================

void exl3_prefill_ws_rot_in_cuda(const at::Tensor& x, const at::Tensor& suh, at::Tensor& xh) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    if (M == 0) return;
    dim3 grid(static_cast<unsigned>((K / 128 + 3) / 4), static_cast<unsigned>(M));
    auto stream = at::cuda::getCurrentCUDAStream();
    sm121_exl3_ws::rot_in_dense_kernel<<<grid, 128, 0, stream>>>(
        x.data_ptr(),
        sm121_exl3_ws::dtype_of(x),
        reinterpret_cast<const half*>(suh.data_ptr()),
        reinterpret_cast<half*>(xh.data_ptr()),
        M,
        K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_ws_rot_in_grouped_cuda(
    const at::Tensor& x,
    const at::Tensor& suh_e,
    const at::Tensor& expert_ids,
    at::Tensor& xh,
    int64_t slots) {
    const int P = static_cast<int>(xh.size(0));
    const int K = static_cast<int>(xh.size(1));
    const int E = static_cast<int>(suh_e.size(0));
    if (P == 0) return;
    dim3 grid(static_cast<unsigned>(P), static_cast<unsigned>((K / 128 + 3) / 4));
    auto stream = at::cuda::getCurrentCUDAStream();
    sm121_exl3_ws::rot_in_grouped_kernel<<<grid, 128, 0, stream>>>(
        x.data_ptr(),
        sm121_exl3_ws::dtype_of(x),
        reinterpret_cast<const half*>(suh_e.data_ptr()),
        expert_ids.data_ptr<int>(),
        reinterpret_cast<half*>(xh.data_ptr()),
        P,
        K,
        static_cast<int>(slots),
        E);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_ws_gemm_cuda(
    const at::Tensor& xh,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y,
    int64_t k2) {
    const int M = static_cast<int>(xh.size(0));
    const int K = static_cast<int>(xh.size(1));
    const int N = static_cast<int>(y.size(1));
    if (M == 0) return;

    const int nm = (M + sm121_exl3_ws::BM - 1) / sm121_exl3_ws::BM;
    const int nb_total = N / sm121_exl3_ws::BN;
    dim3 grid(static_cast<unsigned>(nm * nb_total));
    auto stream = at::cuda::getCurrentCUDAStream();
    const half* bptr =
        (bias.has_value() && bias->defined() && bias->numel() > 0)
            ? reinterpret_cast<const half*>(bias->data_ptr())
            : nullptr;

    if (k2 == 8) {
        sm121_exl3_ws::exl3_prefill_ws_dense_kernel<8><<<grid, sm121_exl3_ws::CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const half*>(xh.data_ptr()),
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<const half*>(svh.data_ptr()),
            bptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            M,
            K,
            N);
    } else if (k2 == 12) {
        sm121_exl3_ws::exl3_prefill_ws_dense_kernel<12><<<grid, sm121_exl3_ws::CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const half*>(xh.data_ptr()),
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<const half*>(svh.data_ptr()),
            bptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            M,
            K,
            N);
    } else {
        TORCH_CHECK(false, "sm121_exl3_prefill_ws: unsupported K2=", k2, " (expected 8 for 4-bit or 12 for 6-bit)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

bool exl3_prefill_ws_has_mxfp8_cuda() {
#ifdef SM121_MXFP8_ENABLED
    return true;
#else
    return false;
#endif
}

void exl3_prefill_ws_rot_in_mxfp8_cuda(
    const at::Tensor& x,
    const at::Tensor& suh,
    at::Tensor& xh_fp8,
    at::Tensor& xh_scales) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    if (M == 0) return;
    dim3 grid(static_cast<unsigned>((K / 128 + 3) / 4), static_cast<unsigned>(M));
    auto stream = at::cuda::getCurrentCUDAStream();
    sm121_exl3_ws::rot_in_mxfp8_dense_kernel<<<grid, 128, 0, stream>>>(
        x.data_ptr(),
        sm121_exl3_ws::dtype_of(x),
        reinterpret_cast<const half*>(suh.data_ptr()),
        xh_fp8.data_ptr<uint8_t>(),
        xh_scales.data_ptr<uint8_t>(),
        M,
        K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_ws_gemm_mxfp8_cuda(
    const at::Tensor& xh_fp8,
    const at::Tensor& xh_scales,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y,
    int64_t k2) {
#ifndef SM121_MXFP8_ENABLED
    TORCH_CHECK(false, "sm121_exl3_prefill_ws: MXFP8-E4M3 dense MMA requires sm_120a / sm_121a build");
#endif
    const int M = static_cast<int>(xh_fp8.size(0));
    const int K = static_cast<int>(xh_fp8.size(1));
    const int N = static_cast<int>(y.size(1));
    if (M == 0) return;

    const int nm = (M + sm121_exl3_ws::BM - 1) / sm121_exl3_ws::BM;
    const int nb_total = N / sm121_exl3_ws::BN;
    dim3 grid(static_cast<unsigned>(nm * nb_total));
    auto stream = at::cuda::getCurrentCUDAStream();
    const half* bptr =
        (bias.has_value() && bias->defined() && bias->numel() > 0)
            ? reinterpret_cast<const half*>(bias->data_ptr())
            : nullptr;

    if (k2 == 8) {
        sm121_exl3_ws::exl3_prefill_ws_dense_mxfp8_kernel<8><<<grid, sm121_exl3_ws::CTA_THREADS, 0, stream>>>(
            xh_fp8.data_ptr<uint8_t>(),
            xh_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<const half*>(svh.data_ptr()),
            bptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            M,
            K,
            N);
    } else if (k2 == 12) {
        sm121_exl3_ws::exl3_prefill_ws_dense_mxfp8_kernel<12><<<grid, sm121_exl3_ws::CTA_THREADS, 0, stream>>>(
            xh_fp8.data_ptr<uint8_t>(),
            xh_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<const half*>(svh.data_ptr()),
            bptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            M,
            K,
            N);
    } else {
        TORCH_CHECK(false, "sm121_exl3_prefill_ws: unsupported K2=", k2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_ws_grouped_gemm_cuda(
    const at::Tensor& xh,
    const at::Tensor& trellis_ptrs,
    const at::Tensor& k2_arr,
    const at::Tensor& svh_e,
    const c10::optional<at::Tensor>& bias_e,
    const at::Tensor& items,
    const c10::optional<at::Tensor>& counts,
    const c10::optional<at::Tensor>& members,
    at::Tensor& y,
    int64_t E,
    int64_t tile_m) {
    const int K = static_cast<int>(xh.size(1));
    const int N = static_cast<int>(y.size(1));
    const int items_max = static_cast<int>(items.size(0));
    if (items_max == 0 || xh.size(0) == 0) return;

    dim3 grid(static_cast<unsigned>(N / sm121_exl3_ws::BN), static_cast<unsigned>(items_max));
    auto stream = at::cuda::getCurrentCUDAStream();
    const half* bptr =
        (bias_e.has_value() && bias_e->defined() && bias_e->numel() > 0)
            ? reinterpret_cast<const half*>(bias_e->data_ptr())
            : nullptr;
    const int* cptr =
        (counts.has_value() && counts->defined() && counts->numel() > 0)
            ? counts->data_ptr<int>()
            : nullptr;
    const int* mptr =
        (members.has_value() && members->defined() && members->numel() > 0)
            ? members->data_ptr<int>()
            : nullptr;

    if (tile_m <= sm121_exl3_ws::BM16) {
        sm121_exl3_ws::exl3_prefill_ws_grouped_bm16_kernel<<<grid, sm121_exl3_ws::CTA_THREADS16, 0, stream>>>(
            reinterpret_cast<const half*>(xh.data_ptr()),
            trellis_ptrs.data_ptr<int64_t>(),
            k2_arr.data_ptr<int>(),
            reinterpret_cast<const half*>(svh_e.data_ptr()),
            bptr,
            items.data_ptr<int>(),
            cptr,
            mptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            K,
            N,
            static_cast<int>(E),
            items_max);
    } else {
        sm121_exl3_ws::exl3_prefill_ws_grouped_kernel<<<grid, sm121_exl3_ws::CTA_THREADS, 0, stream>>>(
            reinterpret_cast<const half*>(xh.data_ptr()),
            trellis_ptrs.data_ptr<int64_t>(),
            k2_arr.data_ptr<int>(),
            reinterpret_cast<const half*>(svh_e.data_ptr()),
            bptr,
            items.data_ptr<int>(),
            cptr,
            mptr,
            y.data_ptr(),
            sm121_exl3_ws::dtype_of(y),
            K,
            N,
            static_cast<int>(E),
            items_max);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prefill_ws_unpack_cuda(
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    at::Tensor& W,
    int64_t k2) {
    const int K = static_cast<int>(W.size(0));
    const int N = static_cast<int>(W.size(1));
    dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>(K / 16));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (k2 == 8) {
        sm121_exl3_ws::unpack_mul1_kernel<8><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<half*>(W.data_ptr()),
            N);
    } else if (k2 == 12) {
        sm121_exl3_ws::unpack_mul1_kernel<12><<<grid, 32, 0, stream>>>(
            reinterpret_cast<const uint32_t*>(trellis.data_ptr()),
            stride_k,
            stride_nb,
            reinterpret_cast<half*>(W.data_ptr()),
            N);
    } else {
        TORCH_CHECK(false, "sm121_exl3_prefill_ws: unpack supports K2 in {8, 12}, got ", k2);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
