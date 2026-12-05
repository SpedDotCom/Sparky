// Grouped EXL3 expert GEMV (after ExLlamaV3, MIT, Copyright (c) 2025 Turboderp): rows stay independent, K ranges fixed by shape, warps summed in order.
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace tf_exl3x {

// Two codebook values (CB 0 3inst, 1 mcg, 2 mul1) as a half2, bit-identical to ExLlamaV3's decode_3inst_2<cb>.
template <int CB>
__device__ __forceinline__ uint32_t cb_pair(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 2) {
        const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hv = __byte_perm(sum0, sum1, 0x5410);
        half2 h = *reinterpret_cast<const half2*>(&hv);
        half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
        return *reinterpret_cast<uint32_t*>(&r);
    } else {
        uint32_t x0, x1;
        if constexpr (CB == 1) {
            x0 = s0 * 0xCBAC1FEDu;
            x1 = s1 * 0xCBAC1FEDu;
        } else {
            x0 = s0 * 89226354u + 64248484u;
            x1 = s1 * 89226354u + 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        uint32_t lo = __byte_perm(x0, x1, 0x5410);
        uint32_t hi = __byte_perm(x0, x1, 0x7632);
        half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
        return *reinterpret_cast<uint32_t*>(&r);
    }
}

// K2 half-bits a value: a tile is 4 * K2 words; a lane's eight windows fall in NG runs of GV within two words.
template <int K2>
struct Fmt {
    static constexpr int TW = 4 * K2;
    static constexpr int LW = (TW + 31) / 32;
    // windows sharing one 64-bit merge (tests/cuda/test_exl3_experts.py checks every K2)
    static constexpr int GV = (K2 >= 13) ? 2 : ((K2 == 7 || (K2 >= 9 && K2 <= 12) || K2 == 16) ? 4 : 8);
    static constexpr int NG = 8 / GV;
    __host__ __device__ static constexpr int end(int p) { return (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1)); }
    // right shift of window j of a run (run starts at an even position) relative to the run's last window
    __host__ __device__ static constexpr int off(int j) { return end(GV - 1) - end(j); }
};

template <int K2>
struct LaneMap {
    int hi[Fmt<K2>::NG], lo[Fmt<K2>::NG], sh[Fmt<K2>::NG];
    __device__ __forceinline__ explicit LaneMap(int lane) {
        constexpr int TW = Fmt<K2>::TW, GV = Fmt<K2>::GV;
#pragma unroll
        for (int g = 0; g < Fmt<K2>::NG; ++g) {
            const int last_end = Fmt<K2>::end(8 * lane + g * GV + GV - 1) + 128 * K2;
            const int hr = (last_end - 1) >> 5;
            hi[g] = hr % TW;
            lo[g] = (hr + TW - 1) % TW;
            sh[g] = (hr + 1) * 32 - last_end;
        }
    }
};

template <int LW>
__device__ __forceinline__ uint32_t fetch(const uint32_t (&w)[LW], int idx) {
    if constexpr (LW == 1) {
        return __shfl_sync(0xffffffffu, w[0], idx);
    } else {
        const uint32_t a = __shfl_sync(0xffffffffu, w[0], idx & 31);
        const uint32_t b = __shfl_sync(0xffffffffu, w[1], idx & 31);
        return idx < 32 ? a : b;
    }
}

// This lane's eight values of a tile as the B fragments of its two n8 halves.
template <int CB, int K2>
__device__ __forceinline__ void decode_tile(const uint32_t (&w)[Fmt<K2>::LW], const LaneMap<K2>& m, int lane,
                                            uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t st[8];
    if constexpr (K2 == 8) {
        // 4 bits: lane L's windows are exactly words L-1 and L (the GLM kernel's decode)
        const uint32_t p = __shfl_sync(0xffffffffu, w[0], (lane + 31) & 31);
        const uint32_t s = __funnelshift_r(w[0], p, 20);
        st[0] = (s >> 8) & 0xffffu;
        st[1] = (s >> 4) & 0xffffu;
        st[2] = s & 0xffffu;
        st[3] = w[0] >> 16;
        st[4] = (w[0] >> 12) & 0xffffu;
        st[5] = (w[0] >> 8) & 0xffffu;
        st[6] = (w[0] >> 4) & 0xffffu;
        st[7] = w[0] & 0xffffu;
    } else {
        constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint32_t whi = fetch<Fmt<K2>::LW>(w, m.hi[g]);
            const uint32_t wlo = fetch<Fmt<K2>::LW>(w, m.lo[g]);
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    b0[0] = cb_pair<CB>(st[0], st[1]);
    b0[1] = cb_pair<CB>(st[2], st[3]);
    b1[0] = cb_pair<CB>(st[4], st[5]);
    b1[1] = cb_pair<CB>(st[6], st[7]);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(x) : 0u;
}

template <int K2>
__device__ __forceinline__ void load_words(uint32_t (&dst)[Fmt<K2>::LW], const uint32_t* p, int lane) {
    constexpr int TW = Fmt<K2>::TW;
#pragma unroll
    for (int l = 0; l < Fmt<K2>::LW; ++l) {
        if constexpr ((TW % 32) == 0)
            dst[l] = __ldg(p + l * 32);
        else
            dst[l] = (l * 32 + lane < TW) ? __ldg(p + l * 32) : 0u;
    }
}

// One warp's k tiles [kt0, kt0 + nkt) of an expert matrix into acc, PF tiles in flight.
template <int CB, int K2, int NT, int PF>
__device__ __forceinline__ void warp_tiles(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                           const half* x0, const half* x1, bool ok0, bool ok1, int lane,
                                           float (&acc)[NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * TW + lane;

    uint32_t pf[PF][NT][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d)
        if (d < nkt)
#pragma unroll
            for (int i = 0; i < NT; ++i) load_words<K2>(pf[d][i], tp + d * kstride + i * TW, lane);

    for (int ib = 0; ib < nkt; ib += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int it = ib + d;
            if (it < nkt) {
                uint32_t w[NT][LW];
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int l = 0; l < LW; ++l) w[i][l] = pf[d][i][l];
                if (it + PF < nkt)
#pragma unroll
                    for (int i = 0; i < NT; ++i)
                        load_words<K2>(pf[d][i], tp + (size_t)(it + PF) * kstride + i * TW, lane);
                const int k = (kt0 + it) * 16;
                uint32_t a[4] = {load_pair(x0 + k, ok0), load_pair(x1 + k, ok1), load_pair(x0 + k + 8, ok0),
                                 load_pair(x1 + k + 8, ok1)};
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    uint32_t b0[2], b1[2];
                    decode_tile<CB, K2>(w[i], map, lane, b0, b1);
                    mma16816(acc[i][0], a, b0);
                    mma16816(acc[i][1], a, b1);
                }
            }
        }
    }
}

// The K2 values an instance covering [LO, HI] compiles (half-bits 2..16).
__host__ __device__ constexpr bool k2_supported(int k2) {
    return k2 >= 2 && k2 <= 16;
}

// Program (expert u, n block, split and member tile): up to 16 members times W_q over the split's K range; warps added in order.
template <int CB, int NT, int W, int PF, int LO, int HI>
__global__ void __launch_bounds__(W * 32) grouped_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int maxm, int slots) {
    const int u = blockIdx.x;
    if (u >= ucount[0]) return;
    const int MT = (maxm + 15) / 16;
    const int mtile = blockIdx.z % MT;
    const int split = (blockIdx.z / MT) % SK;
    const int mat = blockIdx.z / MT / SK;
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) {
        const int m = mtile * 16 + threadIdx.x;
        const int code = m < maxm ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                           // members come first, so this tile is empty
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = blockIdx.y * NT;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                      \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            warp_tiles<CB, K2_, NT, PF>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc);    \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        TF_EXL3X_CASE(2)
        TF_EXL3X_CASE(3)
        TF_EXL3X_CASE(4)
        TF_EXL3X_CASE(5)
        TF_EXL3X_CASE(6)
        TF_EXL3X_CASE(7)
        TF_EXL3X_CASE(8)
        TF_EXL3X_CASE(9)
        TF_EXL3X_CASE(10)
        TF_EXL3X_CASE(11)
        TF_EXL3X_CASE(12)
        TF_EXL3X_CASE(13)
        TF_EXL3X_CASE(14)
        TF_EXL3X_CASE(15)
        TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
        default:
            __trap();
    }

    // warps' partial sums through shared memory, added in warp order
    __shared__ float red[W][16][NT * 16];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
    }
}

// One warp's k tiles for up to MTB member tiles of one expert: each tile decoded once, then MMA'd against every member
// tile's A fragments. A member row's accumulators see the same B fragments, in the same k order, as in warp_tiles.
template <int CB, int K2, int NT, int PF, int MTB>
__device__ __forceinline__ void warp_tiles_multi(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                                 const half* const (&x0)[MTB], const half* const (&x1)[MTB],
                                                 const bool (&ok0)[MTB], const bool (&ok1)[MTB], int live, int lane,
                                                 float (&acc)[MTB][NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * TW + lane;

    uint32_t pf[PF][NT][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d)
        if (d < nkt)
#pragma unroll
            for (int i = 0; i < NT; ++i) load_words<K2>(pf[d][i], tp + d * kstride + i * TW, lane);

    for (int ib = 0; ib < nkt; ib += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int it = ib + d;
            if (it < nkt) {
                uint32_t w[NT][LW];
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int l = 0; l < LW; ++l) w[i][l] = pf[d][i][l];
                if (it + PF < nkt)
#pragma unroll
                    for (int i = 0; i < NT; ++i)
                        load_words<K2>(pf[d][i], tp + (size_t)(it + PF) * kstride + i * TW, lane);
                const int k = (kt0 + it) * 16;
                uint32_t a[MTB][4];
#pragma unroll
                for (int m = 0; m < MTB; ++m)
                    if (m < live) {
                        a[m][0] = load_pair(x0[m] + k, ok0[m]);
                        a[m][1] = load_pair(x1[m] + k, ok1[m]);
                        a[m][2] = load_pair(x0[m] + k + 8, ok0[m]);
                        a[m][3] = load_pair(x1[m] + k + 8, ok1[m]);
                    }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    uint32_t b0[2], b1[2];
                    decode_tile<CB, K2>(w[i], map, lane, b0, b1);
#pragma unroll
                    for (int m = 0; m < MTB; ++m)
                        if (m < live) {
                            mma16816(acc[m][i][0], a[m], b0);
                            mma16816(acc[m][i][1], a[m], b1);
                        }
                }
            }
        }
    }
}

// Program (plan item, n block, matrix and split): an item is one expert's next 16 * MTB pairs (tensorfold.cuda.experts'
// plan, pairs in pair order), so no program waits on an empty (expert, member tile). Each 16-pair tile computes exactly
// what grouped_kernel's program for it computes (same K ranges, same k order, warps added in order): the same bits.
template <int CB, int NT, int W, int PF, int LO, int HI, int MTB>
__global__ void __launch_bounds__(W * 32) grouped_items_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int E) {
    const int item = blockIdx.x;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e < 0 || e >= E) return;                          // a skipped pick (>= E), as the grouping ignores it
    const int split = blockIdx.z % SK;
    const int mat = blockIdx.z / SK;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16 * MTB];
    for (int i = threadIdx.x; i < 16 * MTB; i += W * 32) rows_sh[i] = i < cnt ? members[first + i] : -1;
    __syncthreads();
    const int live = (cnt + 15) >> 4;                     // member tiles with a pair (uniform over the block)

    const half* x0[MTB];
    const half* x1[MTB];
    bool ok0[MTB], ok1[MTB];
#pragma unroll
    for (int m = 0; m < MTB; ++m) {
        const int r0 = rows_sh[m * 16 + g], r1 = rows_sh[m * 16 + g + 8];
        x0[m] = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
        x1[m] = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;
        ok0[m] = r0 >= 0;
        ok1[m] = r1 >= 0;
    }

    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = blockIdx.y * NT;

    float acc[MTB][NT][2][4];
#pragma unroll
    for (int m = 0; m < MTB; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][i][h][c] = 0.f;

    switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                      \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            warp_tiles_multi<CB, K2_, NT, PF, MTB>(T, NTILES, kt0, per_warp, nt0, x0, x1, ok0, ok1, live, lane, acc); \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        TF_EXL3X_CASE(2)
        TF_EXL3X_CASE(3)
        TF_EXL3X_CASE(4)
        TF_EXL3X_CASE(5)
        TF_EXL3X_CASE(6)
        TF_EXL3X_CASE(7)
        TF_EXL3X_CASE(8)
        TF_EXL3X_CASE(9)
        TF_EXL3X_CASE(10)
        TF_EXL3X_CASE(11)
        TF_EXL3X_CASE(12)
        TF_EXL3X_CASE(13)
        TF_EXL3X_CASE(14)
        TF_EXL3X_CASE(15)
        TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
        default:
            __trap();
    }

    // each member tile's warps' partial sums through shared memory, added in warp order (grouped_kernel's reduce)
    __shared__ float red[W][16][NT * 16];
#pragma unroll
    for (int m = 0; m < MTB; ++m) {
        if (m >= live) break;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                red[warp][g][col] = acc[m][i][h][0];
                red[warp][g][col + 1] = acc[m][i][h][1];
                red[warp][g + 8][col] = acc[m][i][h][2];
                red[warp][g + 8][col + 1] = acc[m][i][h][3];
            }
        __syncthreads();
        for (int idx = threadIdx.x; idx < 16 * NT * 16; idx += W * 32) {
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[m * 16 + row];
            if (r < 0) continue;
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][col];
            Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
        }
        __syncthreads();
    }
}

// Decode verify rounds: grouped_kernel's programs and arithmetic with (a) the warp-order reduce kept in warp 0's
// registers (warps 1.. through shared memory: s = acc0 + red1 + red2 + .., the same adds in the same order, 3/4 of the
// shared memory) and (b) optionally the warp's whole weight range requested into L2 up front (prefetch.global.L2: more
// bytes in flight than the PF register tiles; no value read changes). MINB caps registers via __launch_bounds__.
// Every pair's partial sums are grouped_kernel's bit for bit (tests/cuda/test_exl3_grouped_v2.py).
template <int K2, int NT>
__device__ __forceinline__ void prefetch_range_l2(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                                  int lane) {
    constexpr int TW = Fmt<K2>::TW;
    constexpr int STEP_BYTES = NT * TW * 4;              // one k step: NT tiles, contiguous
    constexpr int LINES = (STEP_BYTES + 127) / 128;
    const char* base = reinterpret_cast<const char*>(T + ((size_t)kt0 * NTILES + nt0) * TW);
    const size_t kbytes = (size_t)NTILES * TW * 4;
    for (int idx = lane; idx < nkt * LINES; idx += 32) {
        const int st = idx / LINES, ln = idx - st * LINES;
        const char* p = base + st * kbytes + ln * 128;
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
    }
}

template <int CB, int NT, int W, int PF, int LO, int HI, int MINB, int PL2, bool PDL = false>
__global__ void __launch_bounds__(W * 32, MINB) grouped_v2_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int maxm, int slots) {
    const int u = blockIdx.x;
    if (u >= ucount[0]) return;
    const int MT = (maxm + 15) / 16;
    const int mtile = blockIdx.z % MT;
    const int split = (blockIdx.z / MT) % SK;
    const int mat = blockIdx.z / MT / SK;
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;
    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = blockIdx.y * NT;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) {
        const int m = mtile * 16 + threadIdx.x;
        const int code = m < maxm ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    if constexpr (PL2 > 0) {
        // the weights do not depend on the members: ask for them before the members' barrier
        switch (k2) {
#define TF_EXL3X_PF(K2_)                                                                                        \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            prefetch_range_l2<K2_, NT>(T, NTILES, kt0, per_warp < PL2 ? per_warp : PL2, nt0, lane);             \
        break;
            TF_EXL3X_PF(2) TF_EXL3X_PF(3) TF_EXL3X_PF(4) TF_EXL3X_PF(5) TF_EXL3X_PF(6) TF_EXL3X_PF(7)
            TF_EXL3X_PF(8) TF_EXL3X_PF(9) TF_EXL3X_PF(10) TF_EXL3X_PF(11) TF_EXL3X_PF(12) TF_EXL3X_PF(13)
            TF_EXL3X_PF(14) TF_EXL3X_PF(15) TF_EXL3X_PF(16)
#undef TF_EXL3X_PF
            default: break;
        }
    }
    if constexpr (PDL) {
        // launched as a programmatic dependent of the previous kernel (rot_in or the gate|up epilogue, neither of which
        // writes the groups read above): its outputs (X) are read and Z written only after it has completed
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;                           // members come first, so this tile is empty
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                      \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            warp_tiles<CB, K2_, NT, PF>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc);    \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        TF_EXL3X_CASE(2)
        TF_EXL3X_CASE(3)
        TF_EXL3X_CASE(4)
        TF_EXL3X_CASE(5)
        TF_EXL3X_CASE(6)
        TF_EXL3X_CASE(7)
        TF_EXL3X_CASE(8)
        TF_EXL3X_CASE(9)
        TF_EXL3X_CASE(10)
        TF_EXL3X_CASE(11)
        TF_EXL3X_CASE(12)
        TF_EXL3X_CASE(13)
        TF_EXL3X_CASE(14)
        TF_EXL3X_CASE(15)
        TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
        default:
            __trap();
    }

    // warps 1.. through shared memory (rows padded by 8 floats against bank conflicts), warp 0 adds them in warp order
    constexpr int RS = NT * 16 + 8;
    __shared__ __align__(16) float red[(W > 1 ? W - 1 : 1) * 16 * RS];
    if (warp > 0) {
        float* rw = red + (warp - 1) * 16 * RS;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(rw + g * RS + col) = make_float2(acc[i][h][0], acc[i][h][1]);
                *reinterpret_cast<float2*>(rw + (g + 8) * RS + col) = make_float2(acc[i][h][2], acc[i][h][3]);
            }
    }
    __syncthreads();
    if (warp == 0) {
        float* zb = Z + ((size_t)mat * SK + split) * P * N + nt0 * 16;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
#pragma unroll
                for (int half_ = 0; half_ < 2; ++half_) {
                    const int row = g + 8 * half_;
                    const int r = half_ ? r1 : r0;
                    if (r < 0) continue;
                    float s0 = acc[i][h][2 * half_], s1 = acc[i][h][2 * half_ + 1];
#pragma unroll
                    for (int w = 1; w < W; ++w) {
                        const float2 v = *reinterpret_cast<const float2*>(red + ((w - 1) * 16 + row) * RS + col);
                        s0 += v.x;
                        s1 += v.y;
                    }
                    *reinterpret_cast<float2*>(zb + (size_t)r * N + col) = make_float2(s0, s1);
                }
            }
    }
}

// W_q [K, N] fp16 of one matrix through the same lane decode (tests; not on the forward path).
template <int CB, int K2>
__global__ void dequant_kernel(const uint32_t* __restrict__ T, half* __restrict__ out, int K, int N) {
    const int kt = blockIdx.x, nt = blockIdx.y, lane = threadIdx.x;
    const int NTILES = N >> 4;
    uint32_t w[Fmt<K2>::LW];
    load_words<K2>(w, T + ((size_t)kt * NTILES + nt) * Fmt<K2>::TW + lane, lane);
    const LaneMap<K2> map(lane);
    uint32_t b0[2], b1[2];
    decode_tile<CB, K2>(w, map, lane, b0, b1);
    const int g = lane >> 2, t = lane & 3;
    uint32_t v[4] = {b0[0], b0[1], b1[0], b1[1]};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        half2 h = *reinterpret_cast<half2*>(&v[q]);
        const int col = nt * 16 + g + 8 * (q >> 1);
        const int row = kt * 16 + 2 * t + 8 * (q & 1);
        out[(size_t)row * N + col] = __low2half(h);
        out[(size_t)(row + 1) * N + col] = __high2half(h);
    }
}

struct GroupedArgs {
    const half* x0;
    const half* x1;
    const int64_t* tp0;
    const int64_t* tp1;
    const int* k2_0;
    const int* k2_1;
    const int* uids;
    const int* ucount;
    const int* members;
    float* z;
    int K, N, P, SK, maxm, slots;
    int nexp_max;        // grid.x (upper bound of distinct experts)
    int mats, nt, warps, pf, lo, hi;
    // the plan form (grouped_items_launch): items (expert, first, count) of 16 * mtb pairs, counts[0] items
    const int* items = nullptr;
    const int* counts = nullptr;
    int items_max = 0;
    int mtb = 1;
    int E = 0;
    // grouped_v2_kernel when v2 (minb: __launch_bounds__ blocks, pl2: k steps a warp requests into L2 up front)
    int v2 = 0, minb = 0, pl2 = 0, pdl = 0;   // pdl: launched as a programmatic dependent (griddepcontrol)
};

// Decode instances: the common Flash Next shape (NT 8, PF 1, 4 warps) at the pack's widths (8..12: 4-bit routed, 6-bit shared) and
// the general 2..16; the bench's other tile settings only for codebook 2 (mul1).
template <int CB>
bool grouped_v2_launch(const GroupedArgs& a, dim3 grid, cudaStream_t stream) {
#define TF_V2(NT_, PF_, LO_, HI_, MINB_, PL2_)                                                                  \
    if (a.nt == NT_ && a.pf == PF_ && a.minb == MINB_ && a.pl2 == PL2_ && a.lo >= LO_ && a.hi <= HI_) {         \
        if (a.pdl) {                                                                                            \
            cudaLaunchConfig_t cfg = {};                                                                        \
            cfg.gridDim = grid;                                                                                 \
            cfg.blockDim = dim3(128);                                                                           \
            cfg.stream = stream;                                                                                \
            cudaLaunchAttribute at[1];                                                                          \
            at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;                                      \
            at[0].val.programmaticStreamSerializationAllowed = 1;                                               \
            cfg.attrs = at;                                                                                     \
            cfg.numAttrs = 1;                                                                                   \
            C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, grouped_v2_kernel<CB, NT_, 4, PF_, LO_, HI_, MINB_, PL2_, true>, \
                a.x0, a.x1, a.tp0, a.tp1, a.k2_0, a.k2_1, a.uids, a.ucount, a.members, a.z, a.K, a.N, a.P, a.SK,  \
                a.maxm, a.slots));                                                                              \
            return true;                                                                                        \
        }                                                                                                       \
        grouped_v2_kernel<CB, NT_, 4, PF_, LO_, HI_, MINB_, PL2_><<<grid, 128, 0, stream>>>(                    \
            a.x0, a.x1, a.tp0, a.tp1, a.k2_0, a.k2_1, a.uids, a.ucount, a.members, a.z, a.K, a.N, a.P, a.SK,      \
            a.maxm, a.slots);                                                                                   \
        return true;                                                                                            \
    }
    if (a.warps != 4) return false;
    TF_V2(8, 1, 8, 12, 0, 0)
    TF_V2(8, 1, 8, 12, 0, 64)
    TF_V2(8, 1, 2, 16, 0, 0)
    TF_V2(8, 1, 2, 16, 0, 64)
    if constexpr (CB == 2) {
        TF_V2(8, 1, 8, 12, 4, 64)
        TF_V2(8, 2, 8, 12, 0, 0)
        TF_V2(8, 2, 8, 12, 0, 64)
        TF_V2(8, 2, 8, 12, 3, 64)
        TF_V2(4, 2, 8, 12, 0, 0)
        TF_V2(4, 2, 8, 12, 0, 64)
        TF_V2(4, 1, 8, 12, 0, 64)
        TF_V2(8, 1, 8, 12, 0, 4)
        TF_V2(8, 1, 8, 12, 0, 16)
    }
#undef TF_V2
    return false;
}

template <int CB>
void grouped_launch(const GroupedArgs& a, cudaStream_t stream) {
    const int MT = (a.maxm + 15) / 16;
    dim3 grid((unsigned)a.nexp_max, (unsigned)(a.N / (16 * a.nt)), (unsigned)(a.mats * a.SK * MT));
    if (a.v2) {
        TORCH_CHECK(grouped_v2_launch<CB>(a, grid, stream), "unsupported v2 tile setting nt=", a.nt, " warps=",
                    a.warps, " pf=", a.pf, " minb=", a.minb, " pl2=", a.pl2, " k2 ", a.lo, "..", a.hi);
        return;
    }
#define TF_LAUNCH(NT_, W_, PF_, LO_, HI_)                                                                       \
    grouped_kernel<CB, NT_, W_, PF_, LO_, HI_><<<grid, W_ * 32, 0, stream>>>(                                   \
        a.x0, a.x1, a.tp0, a.tp1, a.k2_0, a.k2_1, a.uids, a.ucount, a.members, a.z, a.K, a.N, a.P, a.SK, a.maxm, \
        a.slots)
#define TF_RANGES(NT_, W_, PF_)                                                                                 \
    if (a.lo == 8 && a.hi == 8) TF_LAUNCH(NT_, W_, PF_, 8, 8);                                                  \
    else if (a.lo >= 2 && a.hi <= 10) TF_LAUNCH(NT_, W_, PF_, 2, 10);                                           \
    else TF_LAUNCH(NT_, W_, PF_, 2, 16);
    if (a.nt == 8 && a.warps == 4 && a.pf == 1) { TF_RANGES(8, 4, 1) }
    else if (a.nt == 8 && a.warps == 4 && a.pf == 2) { TF_RANGES(8, 4, 2) }
    else if (a.nt == 4 && a.warps == 4 && a.pf == 2) { TF_RANGES(4, 4, 2) }
    else TORCH_CHECK(false, "unsupported tile setting nt=", a.nt, " warps=", a.warps, " pf=", a.pf);
#undef TF_RANGES
#undef TF_LAUNCH
}

template <int CB>
void grouped_items_launch(const GroupedArgs& a, cudaStream_t stream) {
    dim3 grid((unsigned)a.items_max, (unsigned)(a.N / (16 * a.nt)), (unsigned)(a.mats * a.SK));
#define TF_LAUNCH(NT_, W_, PF_, LO_, HI_, MTB_)                                                                 \
    grouped_items_kernel<CB, NT_, W_, PF_, LO_, HI_, MTB_><<<grid, W_ * 32, 0, stream>>>(                       \
        a.x0, a.x1, a.tp0, a.tp1, a.k2_0, a.k2_1, a.items, a.counts, a.members, a.z, a.K, a.N, a.P, a.SK, a.E)
#define TF_RANGES(NT_, W_, PF_, MTB_)                                                                           \
    if (a.lo == 8 && a.hi == 8) TF_LAUNCH(NT_, W_, PF_, 8, 8, MTB_);                                            \
    else if (a.lo >= 2 && a.hi <= 10) TF_LAUNCH(NT_, W_, PF_, 2, 10, MTB_);                                     \
    else TF_LAUNCH(NT_, W_, PF_, 2, 16, MTB_);
    if (a.nt == 8 && a.warps == 4 && a.pf == 1 && a.mtb == 1) { TF_RANGES(8, 4, 1, 1) }
    else if (a.nt == 8 && a.warps == 4 && a.pf == 1 && a.mtb == 2) { TF_RANGES(8, 4, 1, 2) }
    else if (a.nt == 4 && a.warps == 4 && a.pf == 1 && a.mtb == 4) { TF_RANGES(4, 4, 1, 4) }
    else TORCH_CHECK(false, "unsupported item tile setting nt=", a.nt, " warps=", a.warps, " pf=", a.pf, " mtb=", a.mtb);
#undef TF_RANGES
#undef TF_LAUNCH
}

template <int CB>
void dequant_launch(const uint32_t* t, half* o, int K, int N, int k2, cudaStream_t stream) {
    dim3 grid((unsigned)(K / 16), (unsigned)(N / 16));
    switch (k2) {
#define TF_DQ(K2_) case K2_: dequant_kernel<CB, K2_><<<grid, 32, 0, stream>>>(t, o, K, N); break;
        TF_DQ(2) TF_DQ(3) TF_DQ(4) TF_DQ(5) TF_DQ(6) TF_DQ(7) TF_DQ(8) TF_DQ(9) TF_DQ(10) TF_DQ(11)
        TF_DQ(12) TF_DQ(13) TF_DQ(14) TF_DQ(15) TF_DQ(16)
#undef TF_DQ
        default: TORCH_CHECK(false, "unsupported K2 ", k2);
    }
}

}  // namespace tf_exl3x
