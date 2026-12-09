"""Standalone EXL3 ``mul1`` codebook + Hadamard-128 reference dequantizer.

Provides clean-room PyTorch CPU/CUDA and optional Triton reference implementations
for EXL3 ``mul1`` tail-biting trellis decoding and Walsh-Hadamard-128 dequantization.
Used as the exact CPU fallback and parity oracle for the SM121 warp-specialized
EXL3 prefill kernel (``kernels/sm121_exl3_prefill_ws.cu``).

Trellis ``mul1`` codebook constants and layout are derived from ExLlamaV3 (MIT License).
"""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Tuple, Union

import numpy as np
import torch

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only hosts without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

_EXL3_MUL1_MUL: int = 0x83DCD12D
_EXL3_MUL1_SCALE: int = 0x1EEE
_EXL3_MUL1_BIAS: int = 0xC931
_EXL3_HAD: int = 128


def _exl3_fp16(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])


_EXL3_MUL1_SCALE_F32: float = _exl3_fp16(_EXL3_MUL1_SCALE)
_EXL3_MUL1_BIAS_F32: float = _exl3_fp16(_EXL3_MUL1_BIAS)
_EXL3_MUL1_I32: int = _EXL3_MUL1_MUL - (1 << 32)  # exact bit-pattern 0x83DCD12D


@lru_cache(maxsize=8)
def exl3_mul1_table(device: str = "cpu") -> torch.Tensor:
    """EXL3 ``mul1`` 65536-entry codebook lookup table (FP32)."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * _EXL3_MUL1_MUL) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    v = (
        h.astype(np.float64) * _EXL3_MUL1_SCALE_F32 + _EXL3_MUL1_BIAS_F32
    ).astype(np.float16)
    return torch.from_numpy(v.astype(np.float32)).to(device)


@lru_cache(maxsize=32)
def _exl3_stream(
    bits: float, device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached tail-biting trellis bit-unpack indices."""
    b = float(bits)
    p1 = np.arange(1, 257, dtype=np.int64)
    ends = p1 * int(b) if b.is_integer() else (p1 * int(2 * b) - (p1 % 2)) // 2
    nw = int(16 * b) // 2
    first = ends - 16 + 32 * nw
    i0, off = (first // 32) % nw, first % 32
    p = np.arange(256)
    lane, j = p // 8, p % 8
    rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    cols = lane // 4 + 8 * (j >> 2)
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.int64)).to(device)  # noqa: E731
    return t(i0), t((i0 + 1) % nw), t(48 - off), t(rows * 16 + cols)


@lru_cache(maxsize=8)
def exl3_hadamard(device: str = "cpu") -> torch.Tensor:
    """Cached normalized 128x128 Sylvester Walsh-Hadamard matrix (FP32)."""
    i = np.arange(_EXL3_HAD)
    par = np.array([bin(v).count("1") & 1 for v in range(_EXL3_HAD)])
    h = np.where(par[(i[:, None] & i[None, :])] == 1, -1.0, 1.0) / math.sqrt(_EXL3_HAD)
    return torch.from_numpy(h).float().to(device)


@lru_cache(maxsize=16)
def _exl3_hadamard_dtype(device: str, dtype: torch.dtype) -> torch.Tensor:
    return exl3_hadamard(device).to(dtype).contiguous()


@lru_cache(maxsize=32)
def _exl3_triton_stream(
    bits: float, device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Cached int32 unpack tables ``(i0, i1, s, rows, cols, nw)`` for Triton EXL3 unpack."""
    b = float(bits)
    p1 = np.arange(1, 257, dtype=np.int64)
    ends = p1 * int(b) if b.is_integer() else (p1 * int(2 * b) - (p1 % 2)) // 2
    nw = int(16 * b) // 2
    first = ends - 16 + 32 * nw
    i0, off = (first // 32) % nw, first % 32
    p = np.arange(256)
    lane, j = p // 8, p % 8
    rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    cols = lane // 4 + 8 * (j >> 2)
    t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.int32)).to(device).contiguous()  # noqa: E731
    return t(i0), t((i0 + 1) % nw), t(48 - off), t(rows), t(cols), int(nw)


@lru_cache(maxsize=32)
def _exl3_triton_inv_stream(
    bits: float, device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Cached 16x16 inverse tile permutation ``(inv_i0, inv_i1, inv_s, nw)`` indexed by ``r*16+c``."""
    b = float(bits)
    p1 = np.arange(1, 257, dtype=np.int64)
    ends = p1 * int(b) if b.is_integer() else (p1 * int(2 * b) - (p1 % 2)) // 2
    nw = int(16 * b) // 2
    first = ends - 16 + 32 * nw
    i0, off = (first // 32) % nw, first % 32
    p = np.arange(256)
    lane, j = p // 8, p % 8
    rows = 2 * (lane % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    cols = lane // 4 + 8 * (j >> 2)
    place = rows * 16 + cols
    inv_i0 = np.empty(256, dtype=np.int32)
    inv_i1 = np.empty(256, dtype=np.int32)
    inv_s = np.empty(256, dtype=np.int32)
    inv_i0[place] = i0.astype(np.int32)
    inv_i1[place] = ((i0 + 1) % nw).astype(np.int32)
    inv_s[place] = (48 - off).astype(np.int32)
    t = lambda a: torch.from_numpy(a).to(device).contiguous()  # noqa: E731
    return t(inv_i0), t(inv_i1), t(inv_s), int(nw)


if _TRITON_AVAILABLE:

    @triton.jit
    def _exl3_dequant_128x128_kernel(
        words_ptr,
        su_ptr,
        sv_ptr,
        ids_ptr,
        H_ptr,
        inv_i0_ptr,
        inv_i1_ptr,
        inv_s_ptr,
        out_ptr,
        KT: tl.constexpr,
        NT: tl.constexpr,
        NW: tl.constexpr,
        K_DIM: tl.constexpr,
        N_DIM: tl.constexpr,
        MUL1_I32: tl.constexpr,
        MUL1_SCALE: tl.constexpr,
        MUL1_BIAS: tl.constexpr,
        TRANSPOSE_OUT: tl.constexpr,
    ):
        """1-pass fused EXL3 mul1 unpack + 2x Hadamard-128 + su/sv scale -> contiguous [U,N,K] or [U,K,N]."""
        u = tl.program_id(0).to(tl.int64)
        k_blk = tl.program_id(1).to(tl.int64)
        n_blk = tl.program_id(2).to(tl.int64)
        eid = tl.load(ids_ptr + u).to(tl.int64)

        r16 = tl.arange(0, 16)
        r128 = tl.arange(0, 128)
        c128 = tl.arange(0, 128)
        nt_sub = c128 // 16
        c16 = c128 % 16
        n_tile = (n_blk * 8 + nt_sub).to(tl.int64)

        idx256 = r16[:, None] * 16 + c16[None, :]
        i0 = tl.load(inv_i0_ptr + idx256)
        i1 = tl.load(inv_i1_ptr + idx256)
        s = tl.load(inv_s_ptr + idx256)

        hi = s >= 32
        s_hi = tl.maximum(s - 32, 0).to(tl.uint32)
        s_lo = tl.minimum(s, 31).to(tl.uint32)
        s_shl = tl.maximum(32 - s, 0).to(tl.uint32)
        mul_c = tl.full((16, 128), MUL1_I32, tl.int32).to(tl.uint32, bitcast=True)
        u255 = tl.full((16, 128), 255, tl.uint32)
        u16m = tl.full((16, 128), 0xFFFF, tl.uint32)
        u1024 = tl.full((16, 128), 1024, tl.uint32)
        u8 = tl.full((16, 128), 8, tl.uint32)
        u16 = tl.full((16, 128), 16, tl.uint32)
        u24 = tl.full((16, 128), 24, tl.uint32)

        a_acc = tl.zeros((128, 128), dtype=tl.float32)
        for kt_sub in range(8):
            k_tile = k_blk * 8 + kt_sub
            tile_base = ((eid * KT + k_tile) * NT + n_tile[None, :]) * NW
            w0 = tl.load(words_ptr + tile_base + i0.to(tl.int64)).to(tl.uint32, bitcast=True)
            w1 = tl.load(words_ptr + tile_base + i1.to(tl.int64)).to(tl.uint32, bitcast=True)
            val = tl.where(hi, w0 >> s_hi, (w1 >> s_lo) | (w0 << s_shl)) & u16m
            x = val * mul_c
            h_u = u1024 + (x & u255) + ((x >> u8) & u255) + ((x >> u16) & u255) + ((x >> u24) & u255)
            w_strip = (h_u.to(tl.float32) * MUL1_SCALE + MUL1_BIAS).to(tl.float16)
            h_strip = tl.load(H_ptr + r128[:, None] * 128 + (kt_sub * 16 + r16)[None, :])
            a_acc = tl.dot(h_strip, w_strip, a_acc)

        su = tl.load(su_ptr + eid * K_DIM + k_blk * 128 + r128.to(tl.int64)).to(tl.float32)
        a_f16 = (a_acc * su[:, None]).to(tl.float16)

        c64 = tl.arange(0, 64)
        out_k = k_blk * 128 + r128.to(tl.int64)
        for n_sub in tl.static_range(2):
            col_off = n_sub * 64 + c64
            h_col = tl.load(H_ptr + r128[:, None] * 128 + col_off[None, :])
            b_sub = tl.dot(a_f16, h_col)
            sv = tl.load(sv_ptr + eid * N_DIM + n_blk * 128 + col_off.to(tl.int64)).to(tl.float32)
            b_out = (b_sub * sv[None, :]).to(out_ptr.dtype.element_ty)
            out_n = n_blk * 128 + col_off.to(tl.int64)
            if TRANSPOSE_OUT:
                out_ptrs = out_ptr + (u * N_DIM + out_n[:, None]) * K_DIM + out_k[None, :]
                tl.store(out_ptrs, tl.trans(b_out))
            else:
                out_ptrs = out_ptr + (u * K_DIM + out_k[:, None]) * N_DIM + out_n[None, :]
                tl.store(out_ptrs, b_out)

    @triton.jit
    def _exl3_unpack_mul1_kernel(
        words_ptr,
        out_ptr,
        i0_ptr,
        i1_ptr,
        s_ptr,
        row_ptr,
        col_ptr,
        KT: tl.constexpr,
        NT: tl.constexpr,
        NW: tl.constexpr,
        K_DIM: tl.constexpr,
        N_DIM: tl.constexpr,
        MUL1_I32: tl.constexpr,
        MUL1_SCALE: tl.constexpr,
        MUL1_BIAS: tl.constexpr,
    ):
        tile_id = tl.program_id(0).to(tl.int64)
        p = tl.arange(0, 256)
        i0 = tl.load(i0_ptr + p).to(tl.int64)
        i1 = tl.load(i1_ptr + p).to(tl.int64)
        s = tl.load(s_ptr + p)
        row = tl.load(row_ptr + p).to(tl.int64)
        col = tl.load(col_ptr + p).to(tl.int64)

        base = tile_id * NW
        w0 = tl.load(words_ptr + base + i0).to(tl.uint32, bitcast=True)
        w1 = tl.load(words_ptr + base + i1).to(tl.uint32, bitcast=True)

        hi = s >= 32
        s_hi = tl.maximum(s - 32, 0).to(tl.uint32)
        s_lo = tl.minimum(s, 31).to(tl.uint32)
        s_shl = tl.maximum(32 - s, 0).to(tl.uint32)
        val = tl.where(hi, w0 >> s_hi, (w1 >> s_lo) | (w0 << s_shl))
        val = val & tl.full((256,), 0xFFFF, tl.uint32)

        mul_c = tl.full((256,), MUL1_I32, tl.int32).to(tl.uint32, bitcast=True)
        x = val * mul_c
        u255 = tl.full((256,), 255, tl.uint32)
        h_u = (
            tl.full((256,), 1024, tl.uint32)
            + (x & u255)
            + ((x >> tl.full((256,), 8, tl.uint32)) & u255)
            + ((x >> tl.full((256,), 16, tl.uint32)) & u255)
            + ((x >> tl.full((256,), 24, tl.uint32)) & u255)
        )
        v_f16 = (h_u.to(tl.float32) * MUL1_SCALE + MUL1_BIAS).to(tl.float16)

        tiles_per_mat: tl.constexpr = KT * NT
        b_idx = tile_id // tiles_per_mat
        rem = tile_id - b_idx * tiles_per_mat
        k_tile = rem // NT
        n_tile = rem - k_tile * NT

        out_k = k_tile * 16 + row
        out_n = n_tile * 16 + col
        out_off = (b_idx * K_DIM + out_k) * N_DIM + out_n
        tl.store(out_ptr + out_off, v_f16)


def _triton_exl3_unpack_mul1(trellis: torch.Tensor) -> torch.Tensor:
    """Fused CUDA Triton EXL3 ``mul1`` unpack: ``[..., kt, nt, 16*bits]`` int16 -> ``[..., K, N]`` fp16."""
    lead = trellis.shape[:-3]
    kt, nt, w_dim = int(trellis.shape[-3]), int(trellis.shape[-2]), int(trellis.shape[-1])
    bits_f = w_dim / 16.0
    bits: Union[int, float] = int(bits_f) if float(bits_f).is_integer() else bits_f
    dev = str(trellis.device)
    i0, i1, s, rows, cols, nw = _exl3_triton_stream(bits, dev)

    b_total = 1
    for d_sz in lead:
        b_total *= int(d_sz)
    k_dim, n_dim = kt * 16, nt * 16
    out = torch.empty((*lead, k_dim, n_dim), dtype=torch.float16, device=trellis.device)
    total_tiles = b_total * kt * nt
    if total_tiles == 0:
        return out

    words = trellis.contiguous().view(torch.int32).reshape(total_tiles, nw)
    _exl3_unpack_mul1_kernel[(total_tiles,)](
        words,
        out,
        i0,
        i1,
        s,
        rows,
        cols,
        KT=kt,
        NT=nt,
        NW=nw,
        K_DIM=k_dim,
        N_DIM=n_dim,
        MUL1_I32=_EXL3_MUL1_I32,
        MUL1_SCALE=_EXL3_MUL1_SCALE_F32,
        MUL1_BIAS=_EXL3_MUL1_BIAS_F32,
        num_warps=4,
    )
    return out


def _triton_exl3_dequant_indexed(
    tr_stack: torch.Tensor,
    su_stack: torch.Tensor,
    sv_stack: torch.Tensor,
    ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    transpose_out: bool = True,
) -> torch.Tensor:
    """1-pass fused CUDA Triton EXL3 dequantizer indexing directly into ``tr_stack[ids]``."""
    kt, nt, w_dim = int(tr_stack.shape[1]), int(tr_stack.shape[2]), int(tr_stack.shape[3])
    k_dim, n_dim = kt * 16, nt * 16
    u = int(ids.numel())
    out_shape = (u, n_dim, k_dim) if transpose_out else (u, k_dim, n_dim)
    out = torch.empty(out_shape, dtype=dtype, device=tr_stack.device)
    if u == 0:
        return out
    bits_f = w_dim / 16.0
    bits: Union[int, float] = int(bits_f) if float(bits_f).is_integer() else bits_f
    dev = str(tr_stack.device)
    inv_i0, inv_i1, inv_s, nw = _exl3_triton_inv_stream(bits, dev)
    h16 = _exl3_hadamard_dtype(dev, torch.float16)
    words = tr_stack.contiguous().view(torch.int32)
    su_c = su_stack.contiguous()
    sv_c = sv_stack.contiguous()
    ids_i32 = ids.to(device=tr_stack.device, dtype=torch.int32).contiguous()
    grid = (u, k_dim // _EXL3_HAD, n_dim // _EXL3_HAD)
    _exl3_dequant_128x128_kernel[grid](
        words,
        su_c,
        sv_c,
        ids_i32,
        h16,
        inv_i0,
        inv_i1,
        inv_s,
        out,
        KT=kt,
        NT=nt,
        NW=nw,
        K_DIM=k_dim,
        N_DIM=n_dim,
        MUL1_I32=_EXL3_MUL1_I32,
        MUL1_SCALE=_EXL3_MUL1_SCALE_F32,
        MUL1_BIAS=_EXL3_MUL1_BIAS_F32,
        TRANSPOSE_OUT=bool(transpose_out),
        num_warps=8,
    )
    return out


def exl3_unpack(trellis: torch.Tensor, codebook: str = "mul1") -> torch.Tensor:
    """Decode EXL3 ``trellis`` int16 ``[..., K/16, N/16, 16*bits]`` -> ``Wq [..., K, N]`` fp32."""
    if codebook != "mul1":
        raise ValueError(f"Only the 'mul1' EXL3 codebook is supported, got {codebook!r}")
    if _TRITON_AVAILABLE and trellis.is_cuda:
        return _triton_exl3_unpack_mul1(trellis).float()
    dev = str(trellis.device)
    bits_f = trellis.shape[-1] / 16.0
    bits: Union[int, float] = int(bits_f) if float(bits_f).is_integer() else bits_f
    i0, i1, s, place = _exl3_stream(bits, dev)
    w = trellis.to(torch.int64) & 0xFFFF
    words = w[..., 0::2] | (w[..., 1::2] << 16)
    w0, w1 = words[..., i0], words[..., i1]
    hi = s >= 32
    val = torch.where(
        hi,
        w0 >> (s - 32).clamp(min=0),
        (w1 >> s.clamp(max=31)) | (w0 << (32 - s).clamp(min=0)),
    )
    val = val & 0xFFFF
    q = exl3_mul1_table(dev)[val]
    lead = q.shape[:-3]
    kt, nt = int(q.shape[-3]), int(q.shape[-2])
    tile = torch.empty((*lead, kt, nt, 256), dtype=torch.float32, device=trellis.device)
    tile[..., place] = q
    tile = tile.view(*lead, kt, nt, 16, 16).transpose(-3, -2)
    return tile.reshape(*lead, kt * 16, nt * 16)


def exl3_dequant(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    codebook: str = "mul1",
) -> torch.Tensor:
    """EXL3 ``mul1`` + Hadamard-128 dequantizer (exact FP32).

    Supports both unbatched ``[K/16, N/16, 16*bits]`` and batched ``[E, K/16, N/16, 16*bits]``
    inputs, returning ``W^T [..., N=out, K=in]`` in ``torch.float32``.
    """
    wq = exl3_unpack(trellis, codebook=codebook)
    h = exl3_hadamard(str(wq.device))
    k_dim, n_dim = int(wq.shape[-2]), int(wq.shape[-1])
    lead = wq.shape[:-2]
    su = suh.to(device=wq.device, dtype=torch.float32).unsqueeze(-1)
    sv = svh.to(device=wq.device, dtype=torch.float32).unsqueeze(-2)
    w = (
        torch.matmul(h, wq.reshape(*lead, k_dim // _EXL3_HAD, _EXL3_HAD, n_dim)).reshape(
            *lead, k_dim, n_dim
        )
        * su
    )
    w = (
        torch.matmul(w.reshape(*lead, k_dim, n_dim // _EXL3_HAD, _EXL3_HAD), h).reshape(
            *lead, k_dim, n_dim
        )
        * sv
    )
    return w.transpose(-1, -2)


def exl3_dequant_fast(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    codebook: str = "mul1",
    transpose_out: bool = True,
) -> torch.Tensor:
    """Fast EXL3 dequantizer: 1-pass fused Triton ``mul1`` + 2x Hadamard-128 on CUDA.

    Falls back to bit-exact FP32 ``exl3_dequant`` on CPU or when ``dtype`` is FP32/FP64.
    """
    if (
        _TRITON_AVAILABLE
        and trellis.is_cuda
        and codebook == "mul1"
        and dtype in (torch.bfloat16, torch.float16)
    ):
        k_dim = int(trellis.shape[-3]) * 16
        n_dim = int(trellis.shape[-2]) * 16
        if trellis.ndim in (3, 4) and (k_dim % _EXL3_HAD == 0) and (n_dim % _EXL3_HAD == 0):
            if trellis.ndim == 3:
                ids0 = torch.zeros((1,), dtype=torch.int32, device=trellis.device)
                return _triton_exl3_dequant_indexed(
                    trellis.unsqueeze(0),
                    suh.unsqueeze(0),
                    svh.unsqueeze(0),
                    ids0,
                    dtype=dtype,
                    transpose_out=transpose_out,
                ).squeeze(0)
            u_n = int(trellis.shape[0])
            ids_all = torch.arange(u_n, dtype=torch.int32, device=trellis.device)
            return _triton_exl3_dequant_indexed(
                trellis,
                suh,
                svh,
                ids_all,
                dtype=dtype,
                transpose_out=transpose_out,
            )
        wq = _triton_exl3_unpack_mul1(trellis)
        dev = str(wq.device)
        h16 = _exl3_hadamard_dtype(dev, torch.float16)
        lead = wq.shape[:-2]
        su = suh.to(device=wq.device, dtype=torch.float16).unsqueeze(-1)
        sv = svh.to(device=wq.device, dtype=torch.float16).unsqueeze(-2)
        w = torch.matmul(
            h16, wq.reshape(*lead, k_dim // _EXL3_HAD, _EXL3_HAD, n_dim)
        ).reshape(*lead, k_dim, n_dim)
        w.mul_(su)
        w = torch.matmul(
            w.reshape(*lead, k_dim, n_dim // _EXL3_HAD, _EXL3_HAD), h16
        ).reshape(*lead, k_dim, n_dim)
        w.mul_(sv)
        if dtype != torch.float16:
            w = w.to(dtype)
        return w.transpose(-1, -2) if transpose_out else w
    w_ref = exl3_dequant(trellis, suh, svh, codebook=codebook).to(dtype)
    return w_ref if transpose_out else w_ref.transpose(-1, -2)


def exl3_dequant_linear(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    codebook: str = "mul1",
    tile_chunk: int = 1024,
) -> torch.Tensor:
    """Dequantize a 2D EXL3 linear (chunking large output dims along multiples of 8 tiles)."""
    step = int(tile_chunk)
    if step <= 0 or step % 8 != 0:
        raise ValueError(f"tile_chunk must be a positive multiple of 8 (128/16), got {tile_chunk}")
    if trellis.ndim == 3 and int(trellis.shape[1]) > step:
        return torch.cat(
            [
                exl3_dequant_fast(
                    trellis[:, c : c + step],
                    suh,
                    svh[16 * c : 16 * (c + step)],
                    dtype=dtype,
                    codebook=codebook,
                )
                for c in range(0, int(trellis.shape[1]), step)
            ],
            dim=0,
        )
    return exl3_dequant_fast(trellis, suh, svh, dtype=dtype, codebook=codebook)


__all__ = [
    "exl3_dequant",
    "exl3_dequant_fast",
    "exl3_dequant_linear",
    "exl3_hadamard",
    "exl3_mul1_table",
    "exl3_unpack",
]
