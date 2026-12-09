"""Phase 2 frozen-EXL3 layer-streamed training runner for Looped Qwen3.8-Flash-Next.

Bridges ``flash_loop`` (``LoopConfig`` G0..G3 & R1..R3, ``FlashLoopAdapter``, differentiable
log-space WY GDN ``wy_gated_delta_update``) with frozen ``qwen4_exp`` EXL3 weights (either live
``fnqcalib`` packs/layers or the built-in ``TinySyntheticFrozenTrunk`` for fast CPU verification).

Key components:
  * ``FrozenLinearFn`` / ``FrozenEXL3Linear``: custom autograd linear that dequantizes on-demand
    in forward and backward, computing ONLY ``grad_x = grad_y @ W_deq`` with zero ``grad_W`` and
    zero retained BF16 weights between layers.
  * ``PreludeCacheShard`` / ``PreludeBatch``: storage-backed safetensors/mmap reader & atomic writer
    for pre-captured frozen prelude states ``h_{core_start - 1}`` (``[B, S, 4 * hidden]`` BF16),
    token IDs, ``<think>`` masks, and optional ``T=1`` top-K teacher logprobs so the 39 GB PLE
    N-gram table stays strictly out of GPU RAM during core/coda training.
  * ``RouterOverlapMetrics``, ``compute_expert_jaccard``, ``route_margin_hinge``: pass-to-pass
    expert Jaccard overlap tracking and optional DREAM-MoE/HEAL route-margin hinge protecting
    ``L16..23`` tool routing.
  * ``TinySyntheticFrozenTrunk`` & ``FnqcalibFrozenTrunk``: full 4-stream Hyper-Connection
    ``[GDN, GDN, GDN, QSA]`` + MoE + shared-expert frozen trunks with differentiable WY GDN
    backward and ``R1``/``R2`` support.
  * ``FlashLoopTrainingRunner`` & atomic window-resumable ``save_training_state`` /
    ``load_training_state`` for pause/resume across 60-minute GB10 GPU windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from flash_loop.adapter import FlashLoopAdapter, LayerLoRABank
from flash_loop.checkpoint import load_adapter, save_adapter
from flash_loop.config import LoopConfig
from flash_loop.guards import compute_thinking_token_mask
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID
from flash_loop.wy_scan import wy_gated_delta_update

try:
    import triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only hosts without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False


# =============================================================================
# 1. FrozenLinearFn & FrozenEXL3Linear (Zero grad_W, Zero Weight Retention)
# =============================================================================


class FrozenLinearFn(torch.autograd.Function):
    """Memory-lean linear autograd function for frozen (quantized / EXL3) weights.

    Forward computes ``y = x @ W_deq.T (+ bias)``.
    Backward computes ONLY ``grad_x = grad_y @ W_deq`` and returns ``None`` for weights/bias.

    When passed a callable ``dequant_fn()``, ``W_deq`` is materialized transiently for the
    matmul and immediately discarded without storing BF16 weights in ``ctx.saved_tensors``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight_or_fn: Union[Callable[[], torch.Tensor], torch.Tensor],
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if callable(weight_or_fn):
            ctx.dequant_fn = weight_or_fn
            with torch.no_grad():
                w = weight_or_fn().detach()
        elif isinstance(weight_or_fn, torch.Tensor):
            ctx.dequant_fn = None
            w = weight_or_fn.detach()
            ctx.save_for_backward(w)
        else:
            raise TypeError(
                f"weight_or_fn must be a callable or torch.Tensor, got {type(weight_or_fn).__name__}"
            )

        ctx.x_dtype = x.dtype
        w_cast = w.to(device=x.device, dtype=x.dtype)
        b_cast = (
            bias.detach().to(device=x.device, dtype=x.dtype)
            if bias is not None
            else None
        )
        return F.linear(x, w_cast, b_cast)

    @staticmethod
    def backward(ctx: Any, grad_y: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], ...]:
        n_args = len(ctx.needs_input_grad)
        if grad_y is None or not ctx.needs_input_grad[0]:
            return (None,) * n_args

        if ctx.dequant_fn is not None:
            with torch.no_grad():
                w = ctx.dequant_fn().detach()
        else:
            (w,) = ctx.saved_tensors

        w_cast = w.to(device=grad_y.device, dtype=grad_y.dtype)
        grad_x = torch.matmul(grad_y, w_cast)
        if grad_x.dtype != ctx.x_dtype:
            grad_x = grad_x.to(ctx.x_dtype)
        return (grad_x,) + (None,) * (n_args - 1)


def _quantize_symmetric_int8(
    weight: torch.Tensor, bits: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-row symmetric fake quantization stored as int8 codes + fp32 scales."""
    if not (2 <= int(bits) <= 8):
        raise ValueError(f"bits must be in [2, 8], got {bits}")
    qmax = (1 << (int(bits) - 1)) - 1
    wf = weight.detach().float()
    max_abs = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (max_abs / float(qmax)).contiguous()
    q = torch.clamp(torch.round(wf / scale), -qmax, qmax).to(torch.int8).contiguous()
    return q, scale


class FrozenEXL3Linear(nn.Module):
    """Frozen linear wrapper backed by a live ``fnqcalib`` EXL3 layer/pack or a ``dequant_fn()``.

    No parameters ever require gradients, and no dequantized BF16 weight matrix is retained in
    autograd context between forward and backward passes.
    """

    def __init__(
        self,
        dequant_fn: Optional[Callable[[], torch.Tensor]] = None,
        *,
        fnq_layer: Optional[Any] = None,
        tensor_key: Optional[str] = None,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        compute_dtype: Optional[torch.dtype] = None,
        quantize_bits: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.compute_dtype = compute_dtype
        self.dequant_calls: int = 0
        self._in_features = in_features
        self._out_features = out_features

        if bias is not None:
            self.register_buffer("_bias", bias.detach().clone())
        else:
            self.register_buffer("_bias", None)

        sources = sum(x is not None for x in (dequant_fn, fnq_layer, weight))
        if sources != 1:
            raise ValueError(
                "Provide exactly one of dequant_fn, fnq_layer, or weight to FrozenEXL3Linear"
            )

        self.register_buffer("_qweight", None)
        self.register_buffer("_qscale", None)
        self._frozen_weight: Optional[nn.Parameter] = None

        if dequant_fn is not None:
            if not callable(dequant_fn):
                raise TypeError("dequant_fn must be callable")
            self._base_dequant_fn: Callable[[], torch.Tensor] = dequant_fn
        elif fnq_layer is not None:
            self._base_dequant_fn = self._bind_fnq_source(fnq_layer, tensor_key)
        else:
            assert weight is not None
            if weight.ndim != 2:
                raise ValueError(f"weight must be 2D [out, in], got shape {tuple(weight.shape)}")
            self._out_features = int(weight.shape[0])
            self._in_features = int(weight.shape[1])
            if quantize_bits is not None:
                qw, qs = _quantize_symmetric_int8(weight, bits=int(quantize_bits))
                self.register_buffer("_qweight", qw)
                self.register_buffer("_qscale", qs)
                self._base_dequant_fn = self._dequant_mock_quantized
            else:
                self._frozen_weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
                self._base_dequant_fn = self._dequant_frozen_param

    def _bind_fnq_source(
        self, fnq_layer: Any, tensor_key: Optional[str]
    ) -> Callable[[], torch.Tensor]:
        if callable(fnq_layer) and tensor_key is None:
            return fnq_layer

        if hasattr(fnq_layer, "linear") and callable(fnq_layer.linear):
            if not tensor_key:
                raise ValueError("tensor_key is required when wrapping an fnqcalib.exl3.Pack")
            dt = self.compute_dtype or torch.bfloat16
            return lambda: fnq_layer.linear(tensor_key, dtype=dt)

        if hasattr(fnq_layer, "t") and isinstance(fnq_layer.t, Mapping):
            if not tensor_key:
                raise ValueError("tensor_key is required when wrapping an fnqcalib Layer")
            if tensor_key not in fnq_layer.t:
                raise KeyError(f"Key {tensor_key!r} not found in fnqcalib layer.t")
            w_ref = fnq_layer.t[tensor_key]
            if isinstance(w_ref, torch.Tensor) and w_ref.ndim == 2:
                self._out_features = int(w_ref.shape[0])
                self._in_features = int(w_ref.shape[1])
            return lambda: fnq_layer.t[tensor_key]

        raise TypeError(
            "fnq_layer must be an fnqcalib Pack (with .linear), fnqcalib Layer (with .t), or callable"
        )

    def _dequant_mock_quantized(self) -> torch.Tensor:
        assert self._qweight is not None and self._qscale is not None
        return self._qweight.float() * self._qscale

    def _dequant_frozen_param(self) -> torch.Tensor:
        assert self._frozen_weight is not None
        return self._frozen_weight

    @classmethod
    def from_dequant_fn(
        cls,
        dequant_fn: Callable[[], torch.Tensor],
        *,
        in_features: Optional[int] = None,
        out_features: Optional[int] = None,
        bias: Optional[torch.Tensor] = None,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "FrozenEXL3Linear":
        return cls(
            dequant_fn=dequant_fn,
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            compute_dtype=compute_dtype,
        )

    @classmethod
    def from_fnqcalib_pack(
        cls,
        pack: Any,
        tensor_name: str,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "FrozenEXL3Linear":
        return cls(fnq_layer=pack, tensor_key=tensor_name, compute_dtype=compute_dtype)

    @classmethod
    def from_fnqcalib_layer(
        cls,
        layer: Any,
        tensor_key: str,
        *,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "FrozenEXL3Linear":
        return cls(fnq_layer=layer, tensor_key=tensor_key, compute_dtype=compute_dtype)

    @classmethod
    def from_exl3_trellis(
        cls,
        trellis: torch.Tensor,
        suh: torch.Tensor,
        svh: torch.Tensor,
        *,
        dequant_impl: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> "FrozenEXL3Linear":
        """Wrap raw EXL3 ``(trellis, suh, svh)`` buffers using e.g. ``fnqcalib.exl3.dequant``."""
        mod = cls(
            dequant_fn=lambda: dequant_impl(mod._trellis, mod._suh, mod._svh),  # type: ignore[arg-type]
            compute_dtype=compute_dtype,
        )
        mod.register_buffer("_trellis", trellis.detach().clone())
        mod.register_buffer("_suh", suh.detach().clone())
        mod.register_buffer("_svh", svh.detach().clone())
        return mod

    @classmethod
    def from_dense(
        cls,
        weight: torch.Tensor,
        *,
        bias: Optional[torch.Tensor] = None,
        quantize_bits: Optional[int] = None,
        compute_dtype: Optional[torch.dtype] = None,
    ) -> "FrozenEXL3Linear":
        return cls(
            weight=weight,
            bias=bias,
            quantize_bits=quantize_bits,
            compute_dtype=compute_dtype,
        )

    @property
    def in_features(self) -> Optional[int]:
        return self._in_features

    @property
    def out_features(self) -> Optional[int]:
        return self._out_features

    def _dequant(self) -> torch.Tensor:
        self.dequant_calls += 1
        w = self._base_dequant_fn()
        if self.compute_dtype is not None and w.dtype != self.compute_dtype:
            w = w.to(self.compute_dtype)
        return w

    def dequantize(self) -> torch.Tensor:
        """Materialize a detached copy of the linear weight matrix ``[out_features, in_features]``."""
        with torch.no_grad():
            return self._dequant().detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return FrozenLinearFn.apply(x, self._dequant, self._bias)


# =============================================================================
# 1b. Standalone EXL3 (mul1 + Hadamard-128) Dequantizer, ResidentEXL3Pack,
#     & Vectorized FrozenBatchedExpertFn
# =============================================================================

_EXL3_MUL1_MUL: int = 0x83DCD12D
_EXL3_MUL1_SCALE: int = 0x1EEE
_EXL3_MUL1_BIAS: int = 0xC931
_EXL3_HAD: int = 128

_ST_DTYPES: Dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F16": torch.float16,
    "F64": torch.float64,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
if hasattr(torch, "float8_e4m3fn"):
    _ST_DTYPES["F8_E4M3"] = torch.float8_e4m3fn

_EXPERT_KEY_RE = re.compile(
    r"^(?P<prefix>.+?)layers\.(?P<lid>\d+)\.mlp\.experts\.(?P<eid>\d+)\."
    r"(?P<part>gate_proj|up_proj|down_proj)\.(?P<suffix>trellis|suh|svh|mul1|weight)$"
)
_EXPERT_LINEAR_RE = re.compile(
    r"^(?P<prefix>.+?)layers\.(?P<lid>\d+)\.mlp\.experts\.(?P<eid>\d+)\."
    r"(?P<part>gate_proj|up_proj|down_proj)$"
)
_LAYER_KEY_RE = re.compile(r"^.+?layers\.(?P<lid>\d+)\.")

_PART_ALIAS: Dict[str, str] = {
    "gate": "gate_proj",
    "gate_proj": "gate_proj",
    "up": "up_proj",
    "up_proj": "up_proj",
    "down": "down_proj",
    "down_proj": "down_proj",
}


def _exl3_fp16(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])


@lru_cache(maxsize=8)
def exl3_mul1_table(device: str = "cpu") -> torch.Tensor:
    """EXL3 ``mul1`` 65536-entry codebook table matching ``fnqcalib.exl3.mul1_table`` bit-for-bit."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * _EXL3_MUL1_MUL) & 0xFFFFFFFF
    h = 1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255)
    v = (
        h.astype(np.float64) * _exl3_fp16(_EXL3_MUL1_SCALE) + _exl3_fp16(_EXL3_MUL1_BIAS)
    ).astype(np.float16)
    return torch.from_numpy(v.astype(np.float32)).to(device)


@lru_cache(maxsize=32)
def _exl3_stream(
    bits: float, device: str
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached tail-biting trellis bit-unpack indices matching ``fnqcalib.exl3._stream``."""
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
    """Cached normalized 128x128 Walsh-Hadamard matrix matching ``fnqcalib.exl3.hadamard``."""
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
    """Cached int32 unpack tables ``(i0, i1, s, rows, cols, nw)`` for the Triton EXL3 kernel."""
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


_EXL3_MUL1_SCALE_F32: float = _exl3_fp16(_EXL3_MUL1_SCALE)
_EXL3_MUL1_BIAS_F32: float = _exl3_fp16(_EXL3_MUL1_BIAS)


_EXL3_MUL1_I32: int = _EXL3_MUL1_MUL - (1 << 32)  # -2082680531 (exact bit-pattern 0x83DCD12D)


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

    @triton.jit
    def _grouped_gemm_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        tile_g_ptr,
        tile_m0_ptr,
        tile_mlen_ptr,
        K,
        N,
        stride_am,
        stride_ak,
        stride_bg,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)

        g = tl.load(tile_g_ptr + pid_m).to(tl.int64)
        m0 = tl.load(tile_m0_ptr + pid_m)
        mlen = tl.load(tile_mlen_ptr + pid_m)

        rm = tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)

        m_mask = rm < mlen
        n_mask = rn < N

        a_rows = (m0 + rm).to(tl.int64)
        a_ptrs = A_ptr + a_rows[:, None] * stride_am + rk[None, :].to(tl.int64) * stride_ak
        b_base = B_ptr + g * stride_bg
        b_ptrs = b_base + rk[:, None].to(tl.int64) * stride_bk + rn[None, :].to(tl.int64) * stride_bn

        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_mask = (k0 + rk) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BK * stride_ak
            b_ptrs += BK * stride_bk

        c_ptrs = C_ptr + a_rows[:, None] * stride_cm + rn[None, :].to(tl.int64) * stride_cn
        tl.store(c_ptrs, acc.to(C_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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


def _build_grouped_tile_schedule(
    counts: Sequence[int],
    *,
    bm: int = 16,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build 1D int32 ``(tile_g, tile_m0, tile_mlen)`` schedule for grouped GEMM M-tiling."""
    bm_i = max(1, int(bm))
    tg: List[int] = []
    tm0: List[int] = []
    tmlen: List[int] = []
    m_off = 0
    for g, cnt in enumerate(counts):
        c = int(cnt)
        if c <= 0:
            continue
        rem = c
        cur = m_off
        while rem > 0:
            take = bm_i if rem > bm_i else rem
            tg.append(g)
            tm0.append(cur)
            tmlen.append(take)
            cur += take
            rem -= take
        m_off += c
    dev = torch.device(device)
    return (
        torch.tensor(tg, dtype=torch.int32, device=dev),
        torch.tensor(tm0, dtype=torch.int32, device=dev),
        torch.tensor(tmlen, dtype=torch.int32, device=dev),
    )


def _grouped_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    counts: Tuple[int, ...],
    *,
    schedule: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    bm: int = 16,
    bn: int = 64,
    bk: int = 64,
) -> torch.Tensor:
    """Grouped GEMM ``C[s:e] = A[s:e] @ B[g]`` for ``A [M, K]``, ``B [G, K, N]`` (arbitrary strides)."""
    m_rows, k_dim = int(a.shape[0]), int(a.shape[1])
    n_dim = int(b.shape[2])
    if m_rows == 0 or not counts:
        return torch.empty((m_rows, n_dim), dtype=a.dtype, device=a.device)

    if (
        _TRITON_AVAILABLE
        and a.is_cuda
        and b.is_cuda
        and a.dtype in (torch.bfloat16, torch.float16)
        and b.dtype == a.dtype
        and k_dim >= 16
        and n_dim >= 16
    ):
        if schedule is None:
            schedule = _build_grouped_tile_schedule(counts, bm=bm, device=a.device)
        tile_g, tile_m0, tile_mlen = schedule
        n_mtiles = int(tile_g.numel())
        c = torch.empty((m_rows, n_dim), dtype=a.dtype, device=a.device)
        if n_mtiles == 0:
            return c
        eff_bn = 128 if (bn == 64 and n_dim % 128 == 0) else bn
        grid = (n_mtiles, (n_dim + eff_bn - 1) // eff_bn)
        _grouped_gemm_kernel[grid](
            a,
            b,
            c,
            tile_g,
            tile_m0,
            tile_mlen,
            k_dim,
            n_dim,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            c.stride(0),
            c.stride(1),
            BM=bm,
            BN=eff_bn,
            BK=bk,
            num_warps=4,
            num_stages=3,
        )
        return c

    c = torch.empty((m_rows, n_dim), dtype=a.dtype, device=a.device)
    s = 0
    for g, cnt in enumerate(counts):
        if cnt <= 0:
            continue
        e = s + cnt
        c[s:e] = torch.matmul(a[s:e], b[g])
        s = e
    return c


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
    """EXL3 ``mul1`` + Hadamard-128 dequantizer matching ``fnqcalib.exl3.dequant`` bit-for-bit.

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

    Matches FP32 ``exl3_dequant(...).to(dtype)`` to 1 BF16 ULP (``cos > 0.9999``) while avoiding
    int64 unpack and intermediate DRAM round-trips. Falls back to bit-exact FP32 ``exl3_dequant``
    on CPU or when ``dtype == torch.float32`` / ``torch.float64``.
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
        wq = _triton_exl3_unpack_mul1(trellis)  # [..., K, N] fp16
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
    """Dequantize a 2D EXL3 linear (chunking large output dims like ``lm_head`` along multiples of 8 tiles)."""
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


class _PreadSafetensorFile:
    """Minimal safetensors reader using ``os.preadv`` + ``POSIX_FADV_DONTNEED`` (zero mmap cache bloat)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.fd = os.open(str(self.path), os.O_RDONLY)
        try:
            hdr_len = struct.unpack("<Q", self._pread_exact(8, 0))[0]
            self.meta: Dict[str, Any] = json.loads(self._pread_exact(hdr_len, 8))
            self.meta.pop("__metadata__", None)
            self.base: int = 8 + hdr_len
        except Exception:
            self.close()
            raise

    def _pread_exact(self, length: int, offset: int) -> bytes:
        buf = bytearray(length)
        mv = memoryview(buf)
        got = 0
        while got < length:
            k = os.preadv(self.fd, [mv[got:]], offset + got)
            if k <= 0:
                raise IOError(f"Short preadv reading {self.path} at offset {offset + got}")
            got += k
        return bytes(buf)

    def read_tensor(
        self, name: str, rows: Optional[Tuple[int, int]] = None
    ) -> torch.Tensor:
        m = self.meta[name]
        dt = _ST_DTYPES[m["dtype"]]
        shape = list(int(s) for s in m["shape"])
        a, b = int(m["data_offsets"][0]), int(m["data_offsets"][1])
        if rows is not None:
            row_bytes = (b - a) // shape[0]
            a, b = a + int(rows[0]) * row_bytes, a + int(rows[1]) * row_bytes
            shape[0] = int(rows[1]) - int(rows[0])
        nbytes = b - a
        if nbytes == 0:
            return torch.empty(shape, dtype=dt)
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            k = os.preadv(self.fd, [mv[got:]], self.base + a + got)
            if k <= 0:
                raise IOError(f"Short preadv for tensor {name!r} in {self.path}")
            got += k
        try:
            os.posix_fadvise(self.fd, self.base + a, nbytes, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
        return torch.frombuffer(buf, dtype=dt).view(shape)

    def close(self) -> None:
        if self.fd >= 0:
            try:
                os.close(self.fd)
            finally:
                self.fd = -1

    def __enter__(self) -> "_PreadSafetensorFile":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _load_pack_weight_map(pack_dir: Path) -> Tuple[Dict[str, str], Dict[str, Any]]:
    cfg_path = pack_dir / "config.json"
    cfg_json: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    idx_path = pack_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = dict(json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"])
        return wmap, cfg_json
    single_sf = pack_dir / "model.safetensors"
    if single_sf.exists():
        with _PreadSafetensorFile(single_sf) as sf:
            wmap = {k: "model.safetensors" for k in sf.meta}
        return wmap, cfg_json
    raise FileNotFoundError(
        f"Neither model.safetensors.index.json nor model.safetensors found in {pack_dir}"
    )


class ResidentEXL3Pack:
    """RAM/VRAM-resident compressed EXL3 weight pack for zero-I/O GB10 training.

    Loads ONLY layers ``layer_start .. layer_end - 1`` (default ``16..47`` = ~40.5 GiB compressed)
    plus ``hyper_connection_mixer`` and ``lm_head`` via ``os.preadv`` + ``POSIX_FADV_DONTNEED``,
    packs each layer's routed experts into contiguous stacked tensors
    (``trellis [E, kt, nt, w]``, ``suh [E, K]``, ``svh [E, N]``), and closes all file descriptors
    immediately so training performs ZERO NVMe reads per step.

    Exposes ``has(name)``, ``linear(name, dtype)``, and ``dequant_experts_batched(...)`` so
    ``FnqcalibFrozenLayer`` and ``FnqcalibFrozenTrunk`` work transparently.
    """

    def __init__(
        self,
        pack_dir: Union[str, Path],
        *,
        device: Union[str, torch.device] = "cpu",
        layer_start: int = 16,
        layer_end: Optional[int] = None,
        load_head: bool = True,
        prefix: str = "model.language_model.",
        cache_dense_dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.dir = Path(pack_dir)
        self.device = torch.device(device)
        self.prefix = str(prefix)
        self.load_head = bool(load_head)
        self.cache_dense_dtype = cache_dense_dtype

        weight_map, full_cfg = _load_pack_weight_map(self.dir)
        self._weight_map: Dict[str, str] = weight_map
        qcfg = full_cfg.get("quantization_config") or {}
        self.codebook: str = str(qcfg.get("codebook", "mul1"))
        text_cfg = full_cfg.get("text_config") or full_cfg
        num_layers = int(text_cfg.get("num_hidden_layers", 48))

        self.layer_start: int = int(layer_start)
        self.layer_end: int = int(num_layers if layer_end is None else layer_end)
        if not (0 <= self.layer_start <= self.layer_end):
            raise ValueError(
                f"Invalid layer range [{self.layer_start}, {self.layer_end})"
            )

        self._plain: Dict[str, torch.Tensor] = {}
        self._exl3: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._expert_stacks: Dict[
            Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._expert_hetero: Dict[
            Tuple[int, str, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._expert_plain: Dict[Tuple[int, str, int], torch.Tensor] = {}
        self._resident_raw_keys: set[str] = set()
        self._sf_routed_experts: Dict[int, Any] = {}
        self._sf_routed_scratch: Dict[Tuple[int, int, int, int], Any] = {}
        self._sf_routed_disabled: bool = False

        # Classify all index keys belonging to [layer_start, layer_end) + optional head/mixer
        non_expert_keys: List[str] = []
        expert_entries: Dict[Tuple[int, str], Dict[int, Dict[str, str]]] = {}

        mixer_prefix = f"{self.prefix}hyper_connection_mixer."
        for k in weight_map:
            m_exp = _EXPERT_KEY_RE.match(k)
            if m_exp is not None and m_exp.group("prefix") == self.prefix:
                lid = int(m_exp.group("lid"))
                if self.layer_start <= lid < self.layer_end:
                    eid = int(m_exp.group("eid"))
                    part = m_exp.group("part")
                    suf = m_exp.group("suffix")
                    if suf == "mul1":
                        self._resident_raw_keys.add(k)
                        continue
                    expert_entries.setdefault((lid, part), {}).setdefault(eid, {})[suf] = k
                continue

            m_lay = _LAYER_KEY_RE.match(k)
            if m_lay is not None and k.startswith(self.prefix):
                lid = int(m_lay.group("lid"))
                if self.layer_start <= lid < self.layer_end:
                    non_expert_keys.append(k)
                continue

            if self.load_head and (
                k.startswith(mixer_prefix) or k == "lm_head" or k.startswith("lm_head.")
            ):
                non_expert_keys.append(k)

        handles: Dict[str, _PreadSafetensorFile] = {}

        def _get_handle(fname: str) -> _PreadSafetensorFile:
            h = handles.get(fname)
            if h is None:
                h = _PreadSafetensorFile(self.dir / fname)
                handles[fname] = h
            return h

        def _read_key(key: str) -> torch.Tensor:
            return _get_handle(weight_map[key]).read_tensor(key)

        try:
            # 1. Load non-expert tensors (EXL3 quantized triples + plain tensors)
            non_exp_set = set(non_expert_keys)
            exl3_bases = sorted(
                {k[: -len(".trellis")] for k in non_expert_keys if k.endswith(".trellis")}
            )
            consumed: set[str] = set()
            for base in exl3_bases:
                tr_k = f"{base}.trellis"
                su_k = f"{base}.suh"
                sv_k = f"{base}.svh"
                mul_k = f"{base}.mul1"
                tr = _read_key(tr_k).to(self.device)
                su = _read_key(su_k).to(self.device)
                sv = _read_key(sv_k).to(self.device)
                if self.cache_dense_dtype is not None:
                    self._plain[base] = (
                        exl3_dequant_linear(
                            tr, su, sv, dtype=self.cache_dense_dtype, codebook=self.codebook
                        )
                        .contiguous()
                        .detach()
                    )
                    del tr, su, sv
                else:
                    self._exl3[base] = (tr, su, sv)
                for rk in (tr_k, su_k, sv_k):
                    consumed.add(rk)
                    self._resident_raw_keys.add(rk)
                if mul_k in non_exp_set:
                    consumed.add(mul_k)
                    self._resident_raw_keys.add(mul_k)

            for k in sorted(non_expert_keys):
                if k in consumed:
                    continue
                self._plain[k] = _read_key(k).to(self.device)
                self._resident_raw_keys.add(k)

            # 2. Load routed experts into contiguous stacked tensors per (layer_idx, part)
            for lid, part in sorted(expert_entries.keys()):
                by_e = expert_entries[(lid, part)]
                eids = sorted(by_e.keys())
                if not eids:
                    continue
                all_exl3 = all(
                    ("trellis" in by_e[e] and "suh" in by_e[e] and "svh" in by_e[e])
                    for e in eids
                )
                can_stack = False
                tr_shape: Tuple[int, ...] = ()
                su_shape: Tuple[int, ...] = ()
                sv_shape: Tuple[int, ...] = ()
                tr_dt = torch.int16
                su_dt = torch.float16
                sv_dt = torch.float16
                if all_exl3 and eids == list(range(len(eids))):
                    specs = set()
                    for e in eids:
                        tr_m = _get_handle(weight_map[by_e[e]["trellis"]]).meta[by_e[e]["trellis"]]
                        su_m = _get_handle(weight_map[by_e[e]["suh"]]).meta[by_e[e]["suh"]]
                        sv_m = _get_handle(weight_map[by_e[e]["svh"]]).meta[by_e[e]["svh"]]
                        specs.add(
                            (
                                tuple(int(v) for v in tr_m["shape"]),
                                tr_m["dtype"],
                                tuple(int(v) for v in su_m["shape"]),
                                su_m["dtype"],
                                tuple(int(v) for v in sv_m["shape"]),
                                sv_m["dtype"],
                            )
                        )
                    if len(specs) == 1:
                        (
                            tr_shape,
                            tr_dt_s,
                            su_shape,
                            su_dt_s,
                            sv_shape,
                            sv_dt_s,
                        ) = next(iter(specs))
                        tr_dt = _ST_DTYPES[tr_dt_s]
                        su_dt = _ST_DTYPES[su_dt_s]
                        sv_dt = _ST_DTYPES[sv_dt_s]
                        can_stack = True

                if can_stack:
                    n_e = len(eids)
                    tr_stack = torch.empty((n_e, *tr_shape), dtype=tr_dt, device=self.device)
                    su_stack = torch.empty((n_e, *su_shape), dtype=su_dt, device=self.device)
                    sv_stack = torch.empty((n_e, *sv_shape), dtype=sv_dt, device=self.device)
                    for e in eids:
                        ent = by_e[e]
                        tr_stack[e].copy_(_read_key(ent["trellis"]), non_blocking=False)
                        su_stack[e].copy_(_read_key(ent["suh"]), non_blocking=False)
                        sv_stack[e].copy_(_read_key(ent["svh"]), non_blocking=False)
                        self._resident_raw_keys.add(ent["trellis"])
                        self._resident_raw_keys.add(ent["suh"])
                        self._resident_raw_keys.add(ent["svh"])
                    self._expert_stacks[(lid, part)] = (tr_stack, su_stack, sv_stack)
                else:
                    for e in eids:
                        ent = by_e[e]
                        if "trellis" in ent and "suh" in ent and "svh" in ent:
                            self._expert_hetero[(lid, part, e)] = (
                                _read_key(ent["trellis"]).to(self.device),
                                _read_key(ent["suh"]).to(self.device),
                                _read_key(ent["svh"]).to(self.device),
                            )
                            self._resident_raw_keys.add(ent["trellis"])
                            self._resident_raw_keys.add(ent["suh"])
                            self._resident_raw_keys.add(ent["svh"])
                        elif "weight" in ent:
                            self._expert_plain[(lid, part, e)] = _read_key(ent["weight"]).to(
                                self.device
                            )
                            self._resident_raw_keys.add(ent["weight"])
        finally:
            for h in handles.values():
                h.close()

    def has(self, name: str) -> bool:
        return name in self._resident_raw_keys

    def get_plain(self, name: str, dtype: Optional[torch.dtype] = None) -> Optional[torch.Tensor]:
        """Return pre-cached plain weight tensor if available (zero EXL3 dequantization)."""
        t = self._plain.get(name)
        if t is None:
            t = self._plain.get(name + ".weight")
        if t is None:
            return None
        if dtype is not None and t.dtype != dtype:
            return t.to(dtype)
        return t

    def forward_experts_nograd(
        self,
        layer_idx: int,
        h_flat: torch.Tensor,
        pick: torch.Tensor,
        wts: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Fast fused CUDA EXL3 routed-expert forward for ``no_grad`` Pass-0 via SparkFold's kernel.

        Returns ``[R, D]`` in ``h_flat.dtype`` or ``None`` if unavailable (caller falls back to
        ``FrozenBatchedExpertFn``). Zero weight copies: references resident ``_expert_stacks`` in place.
        """
        if self._sf_routed_disabled or not h_flat.is_cuda:
            return None
        lid = int(layer_idx)
        if (
            (lid, "gate_proj") not in self._expert_stacks
            or (lid, "up_proj") not in self._expert_stacks
            or (lid, "down_proj") not in self._expert_stacks
        ):
            return None
        try:
            from tensorfold.cuda.exl3 import experts as _sf_x3  # type: ignore[import-not-found]
        except Exception:
            self._sf_routed_disabled = True
            return None

        ex = self._sf_routed_experts.get(lid)
        if ex is None:
            try:
                gt, suh_g, svh_g = self._expert_stacks[(lid, "gate_proj")]
                ut, suh_u, svh_u = self._expert_stacks[(lid, "up_proj")]
                dt, suh_d, svh_d = self._expert_stacks[(lid, "down_proj")]
                ex = _sf_x3.prepare_stacked(
                    gt, ut, dt, suh_g, suh_u, svh_g, svh_u, suh_d, svh_d, self.codebook
                )
                self._sf_routed_experts[lid] = ex
            except Exception:
                self._sf_routed_disabled = True
                return None

        r_rows = int(h_flat.shape[0])
        slots = int(pick.shape[1])
        if r_rows == 0:
            return torch.zeros_like(h_flat)
        sc_key = (ex.count, ex.dims, ex.width, slots)
        scratch = self._sf_routed_scratch.get(sc_key)
        if scratch is None or scratch.rows < r_rows:
            cap_rows = max(1024, r_rows)
            try:
                scratch = _sf_x3.Scratch(ex, rows=cap_rows, slots=slots, device=h_flat.device)
                self._sf_routed_scratch[sc_key] = scratch
            except Exception:
                self._sf_routed_disabled = True
                return None

        x_c = h_flat.contiguous()
        p_i32 = pick.to(device=h_flat.device, dtype=torch.int32).contiguous()
        w_f32 = wts.to(device=h_flat.device, dtype=torch.float32).contiguous()
        try:
            y_f32 = _sf_x3.routed(
                x_c, p_i32, w_f32, ex, scratch, None, r_rows, act_mode=_sf_x3.ACT_F32
            )
            return y_f32.to(h_flat.dtype)
        except Exception:
            self._sf_routed_disabled = True
            return None

    def linear(self, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Return ``[out, in]`` (or plain parameter) matching ``fnqcalib.exl3.Pack.linear``."""
        if name in self._exl3:
            tr, su, sv = self._exl3[name]
            return exl3_dequant_linear(tr, su, sv, dtype=dtype, codebook=self.codebook)
        if name in self._plain:
            t = self._plain[name]
            return t if t.dtype == dtype else t.to(dtype)
        w_key = name + ".weight"
        if w_key in self._plain:
            t = self._plain[w_key]
            return t if t.dtype == dtype else t.to(dtype)

        m = _EXPERT_LINEAR_RE.match(name)
        if m is not None and m.group("prefix") == self.prefix:
            lid = int(m.group("lid"))
            eid = int(m.group("eid"))
            part = m.group("part")
            if (lid, part) in self._expert_stacks:
                tr_s, su_s, sv_s = self._expert_stacks[(lid, part)]
                return exl3_dequant_fast(
                    tr_s[eid], su_s[eid], sv_s[eid], dtype=dtype, codebook=self.codebook
                )
            if (lid, part, eid) in self._expert_hetero:
                tr, su, sv = self._expert_hetero[(lid, part, eid)]
                return exl3_dequant_fast(tr, su, sv, dtype=dtype, codebook=self.codebook)
            if (lid, part, eid) in self._expert_plain:
                return self._expert_plain[(lid, part, eid)].to(dtype)

        raise KeyError(
            f"Tensor {name!r} is not resident in ResidentEXL3Pack "
            f"(loaded layers {self.layer_start}..{self.layer_end - 1})"
        )

    def dequant_experts_batched(
        self,
        layer_idx: int,
        part: str,
        expert_ids: Union[torch.Tensor, Sequence[int]],
        dtype: torch.dtype = torch.bfloat16,
        *,
        chunk: int = 512,
        transpose_out: bool = True,
    ) -> torch.Tensor:
        """Vectorized dequantization of ONLY the requested active unique experts (zero disk I/O)."""
        part_key = _PART_ALIAS.get(part)
        if part_key is None:
            raise ValueError(
                f"Unknown expert part {part!r}; expected one of {tuple(_PART_ALIAS.keys())}"
            )
        lid = int(layer_idx)
        key = (lid, part_key)

        if key in self._expert_stacks:
            tr_stack, su_stack, sv_stack = self._expert_stacks[key]
            ids_t = (
                expert_ids.to(device=tr_stack.device, dtype=torch.int64).reshape(-1)
                if isinstance(expert_ids, torch.Tensor)
                else torch.tensor(list(expert_ids), dtype=torch.int64, device=tr_stack.device)
            )
            u = int(ids_t.numel())
            out_dim = int(sv_stack.shape[-1])
            in_dim = int(su_stack.shape[-1])
            if u == 0:
                empty_shape = (0, out_dim, in_dim) if transpose_out else (0, in_dim, out_dim)
                return torch.empty(empty_shape, dtype=dtype, device=tr_stack.device)

            # Fast 1-pass fused CUDA Triton dequantizer (zero gather copy, zero intermediate DRAM)
            if (
                _TRITON_AVAILABLE
                and tr_stack.is_cuda
                and self.codebook == "mul1"
                and dtype in (torch.bfloat16, torch.float16)
                and (in_dim % _EXL3_HAD == 0)
                and (out_dim % _EXL3_HAD == 0)
            ):
                return _triton_exl3_dequant_indexed(
                    tr_stack,
                    su_stack,
                    sv_stack,
                    ids_t,
                    dtype=dtype,
                    transpose_out=transpose_out,
                )

            step = max(1, int(chunk))
            n_total = int(tr_stack.shape[0])
            is_identity = (
                u == n_total
                and int(ids_t[0].item()) == 0
                and int(ids_t[-1].item()) == n_total - 1
                and bool((ids_t[1:] == (ids_t[:-1] + 1)).all().item())
            )
            if u <= step:
                if is_identity:
                    return exl3_dequant_fast(
                        tr_stack,
                        su_stack,
                        sv_stack,
                        dtype=dtype,
                        codebook=self.codebook,
                        transpose_out=transpose_out,
                    )
                return exl3_dequant_fast(
                    tr_stack[ids_t],
                    su_stack[ids_t],
                    sv_stack[ids_t],
                    dtype=dtype,
                    codebook=self.codebook,
                    transpose_out=transpose_out,
                )
            out_shape = (u, out_dim, in_dim) if transpose_out else (u, in_dim, out_dim)
            out = torch.empty(out_shape, dtype=dtype, device=tr_stack.device)
            for s0 in range(0, u, step):
                if is_identity:
                    out[s0 : s0 + min(step, u - s0)] = exl3_dequant_fast(
                        tr_stack[s0 : s0 + step],
                        su_stack[s0 : s0 + step],
                        sv_stack[s0 : s0 + step],
                        dtype=dtype,
                        codebook=self.codebook,
                        transpose_out=transpose_out,
                    )
                else:
                    sl = ids_t[s0 : s0 + step]
                    out[s0 : s0 + int(sl.numel())] = exl3_dequant_fast(
                        tr_stack[sl],
                        su_stack[sl],
                        sv_stack[sl],
                        dtype=dtype,
                        codebook=self.codebook,
                        transpose_out=transpose_out,
                    )
            return out

        # Fallback for heterogeneous bitwidth or plain unquantized expert storage
        ids_list = (
            [int(x) for x in expert_ids.detach().cpu().reshape(-1).tolist()]
            if isinstance(expert_ids, torch.Tensor)
            else [int(x) for x in expert_ids]
        )
        if not ids_list:
            raise KeyError(
                f"No resident expert stack for layer {lid} part {part_key!r} to infer shape"
            )
        mats: List[torch.Tensor] = []
        for eid in ids_list:
            if (lid, part_key, eid) in self._expert_hetero:
                tr, su, sv = self._expert_hetero[(lid, part_key, eid)]
                mats.append(
                    exl3_dequant_fast(
                        tr,
                        su,
                        sv,
                        dtype=dtype,
                        codebook=self.codebook,
                        transpose_out=transpose_out,
                    )
                )
            elif (lid, part_key, eid) in self._expert_plain:
                m_p = self._expert_plain[(lid, part_key, eid)].to(dtype)
                mats.append(m_p if transpose_out else m_p.transpose(-1, -2))
            else:
                raise KeyError(f"Expert ({lid}, {part_key}, {eid}) not resident in pack")
        return torch.stack(mats, dim=0)

    def read_rows(self, name: str, idx: torch.Tensor) -> torch.Tensor:
        """On-demand row lookup (e.g. ``embed_tokens.weight``) via short-lived ``preadv`` handle."""
        if name in self._plain:
            return self._plain[name][idx.to(device=self._plain[name].device, dtype=torch.int64)]
        if name not in self._weight_map:
            raise KeyError(f"Tensor {name!r} not found in pack weight_map")
        flat = idx.detach().cpu().reshape(-1).to(torch.int64)
        uniq, inv = torch.unique(flat, return_inverse=True)
        with _PreadSafetensorFile(self.dir / self._weight_map[name]) as sf:
            got = torch.stack([sf.read_tensor(name, (int(u), int(u) + 1))[0] for u in uniq])
        return got[inv].view(*idx.shape, -1)

    def nbytes(self) -> int:
        """Total bytes held resident across all compressed EXL3 and plain tensors."""
        total = 0
        for t in self._plain.values():
            total += int(t.numel()) * int(t.element_size())
        for triple in self._exl3.values():
            for t in triple:
                total += int(t.numel()) * int(t.element_size())
        for triple in self._expert_stacks.values():
            for t in triple:
                total += int(t.numel()) * int(t.element_size())
        for triple in self._expert_hetero.values():
            for t in triple:
                total += int(t.numel()) * int(t.element_size())
        for t in self._expert_plain.values():
            total += int(t.numel()) * int(t.element_size())
        return total

    def memory_summary(self) -> Dict[str, Any]:
        """Structured RAM/VRAM telemetry for the resident EXL3 pack."""
        exp_bytes = sum(
            int(t.numel()) * int(t.element_size())
            for triple in self._expert_stacks.values()
            for t in triple
        ) + sum(
            int(t.numel()) * int(t.element_size())
            for triple in self._expert_hetero.values()
            for t in triple
        ) + sum(
            int(t.numel()) * int(t.element_size()) for t in self._expert_plain.values()
        )
        total = self.nbytes()
        return {
            "total_bytes": total,
            "total_gib": total / float(1024**3),
            "experts_bytes": exp_bytes,
            "experts_gib": exp_bytes / float(1024**3),
            "non_expert_bytes": total - exp_bytes,
            "layer_start": self.layer_start,
            "layer_end": self.layer_end,
            "num_expert_stacks": len(self._expert_stacks),
            "device": str(self.device),
        }

    @staticmethod
    def load_single_tensor_check(
        pack_dir: Union[str, Path],
        name: str,
        *,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ) -> torch.Tensor:
        """Lightweight single-tensor EXL3/plain loader (<50 MB RAM) for CPU parity checks."""
        pdir = Path(pack_dir)
        weight_map, full_cfg = _load_pack_weight_map(pdir)
        qcfg = full_cfg.get("quantization_config") or {}
        codebook = str(qcfg.get("codebook", "mul1"))
        dev = torch.device(device)

        tr_k = f"{name}.trellis"
        if tr_k in weight_map:
            su_k = f"{name}.suh"
            sv_k = f"{name}.svh"
            needed_shards = {weight_map[tr_k], weight_map[su_k], weight_map[sv_k]}
            handles = {fn: _PreadSafetensorFile(pdir / fn) for fn in needed_shards}
            try:
                tr = handles[weight_map[tr_k]].read_tensor(tr_k).to(dev)
                su = handles[weight_map[su_k]].read_tensor(su_k).to(dev)
                sv = handles[weight_map[sv_k]].read_tensor(sv_k).to(dev)
            finally:
                for h in handles.values():
                    h.close()
            return exl3_dequant_linear(tr, su, sv, dtype=dtype, codebook=codebook)

        full_k = name if name in weight_map else f"{name}.weight"
        if full_k not in weight_map:
            raise KeyError(f"Tensor {name!r} not found in {pdir}")
        with _PreadSafetensorFile(pdir / weight_map[full_k]) as sf:
            t = sf.read_tensor(full_k)
        return t.to(device=dev, dtype=dtype)


class FrozenBatchedExpertFn(torch.autograd.Function):
    """Vectorized chunked SwiGLU MoE autograd function for frozen resident EXL3 experts.

    Dequantizes ONLY the active unique experts in a chunk transiently during forward and
    backward via ``dequant_fn(part) -> [C, out, in]``, dispatches a single Triton grouped
    GEMM per projection on CUDA (PyTorch fallback on CPU/FP64), and saves ``(g_buf, u_buf)``
    so backward runs 3 grouped GEMMs instead of 5 with zero ``grad_W`` and zero retained weights.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x_sorted: torch.Tensor,
        counts: Tuple[int, ...],
        dequant_fn: Callable[[str], torch.Tensor],
    ) -> torch.Tensor:
        ctx.counts = counts
        ctx.dequant_fn = dequant_fn
        ctx.x_dtype = x_sorted.dtype
        ctx.schedule = None

        m_rows, d_in = int(x_sorted.shape[0]), int(x_sorted.shape[1])
        if m_rows == 0 or not counts:
            ctx.save_for_backward()
            return torch.empty_like(x_sorted)

        dev = x_sorted.device
        dt = x_sorted.dtype
        sched = (
            _build_grouped_tile_schedule(counts, bm=16, device=dev)
            if (
                _TRITON_AVAILABLE
                and dev.type == "cuda"
                and dt in (torch.bfloat16, torch.float16)
            )
            else None
        )
        ctx.schedule = sched

        has_layout = bool(getattr(dequant_fn, "supports_layout", False))

        def _get_kn(part: str) -> torch.Tensor:
            if has_layout:
                return dequant_fn(part, transpose_out=False).detach().to(device=dev, dtype=dt)  # type: ignore[call-arg]
            return dequant_fn(part).detach().to(device=dev, dtype=dt).transpose(-1, -2)

        with torch.no_grad():
            wg_kn = _get_kn("gate_proj")
            g_buf = _grouped_matmul(x_sorted, wg_kn, counts, schedule=sched)
            del wg_kn

            wu_kn = _get_kn("up_proj")
            u_buf = _grouped_matmul(x_sorted, wu_kn, counts, schedule=sched)
            del wu_kn

            a_buf = F.silu(g_buf) * u_buf

            wd_kn = _get_kn("down_proj")
            y_out = _grouped_matmul(a_buf, wd_kn, counts, schedule=sched)
            del wd_kn, a_buf

        if x_sorted.requires_grad:
            ctx.save_for_backward(g_buf, u_buf)
        else:
            ctx.save_for_backward()
        return y_out

    @staticmethod
    def backward(
        ctx: Any, grad_y: Optional[torch.Tensor]
    ) -> Tuple[Optional[torch.Tensor], None, None]:
        if grad_y is None or not ctx.needs_input_grad[0]:
            return None, None, None

        counts: Tuple[int, ...] = ctx.counts
        dequant_fn: Callable[[str], torch.Tensor] = ctx.dequant_fn
        saved = ctx.saved_tensors
        if not saved or not counts or int(grad_y.shape[0]) == 0:
            return torch.zeros_like(grad_y, dtype=ctx.x_dtype), None, None

        g_buf, u_buf = saved
        dev = grad_y.device
        dt = grad_y.dtype
        acc_dt = torch.float32 if dt in (torch.float16, torch.bfloat16) else dt
        sched = ctx.schedule

        with torch.no_grad():
            wd = dequant_fn("down_proj").detach().to(device=dev, dtype=dt)
            da_buf = _grouped_matmul(grad_y, wd, counts, schedule=sched)
            del wd

            gf = g_buf.to(device=dev, dtype=acc_dt)
            uf = u_buf.to(device=dev, dtype=acc_dt)
            daf = da_buf.to(acc_dt)
            del g_buf, u_buf, da_buf

            sig = torch.sigmoid(gf)
            silu_g = gf * sig
            dsilu_g = sig * (1.0 + gf * (1.0 - sig))
            du = (daf * silu_g).to(dt)
            dg = (daf * uf * dsilu_g).to(dt)
            del gf, uf, daf, sig, silu_g, dsilu_g

            wg = dequant_fn("gate_proj").detach().to(device=dev, dtype=dt)
            grad_x = _grouped_matmul(dg, wg, counts, schedule=sched)
            del wg, dg

            wu = dequant_fn("up_proj").detach().to(device=dev, dtype=dt)
            grad_x = grad_x + _grouped_matmul(du, wu, counts, schedule=sched)
            del wu, du

        if grad_x.dtype != ctx.x_dtype:
            grad_x = grad_x.to(ctx.x_dtype)
        return grad_x, None, None


# =============================================================================
# 2. PreludeCacheShard (Storage-Backed Safetensors/Mmap Prelude Cache)
# =============================================================================


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor],
    path: Path,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    save_file(tensors, str(tmp), metadata=metadata)
    os.replace(tmp, path)


def _resolve_shard_paths(path: Union[str, Path]) -> Tuple[Path, Path]:
    p = Path(path)
    if p.is_dir():
        sf = p / "prelude_shard.safetensors"
    elif p.suffix == ".safetensors":
        sf = p
    else:
        sf = p.with_suffix(".safetensors")
    return sf, sf.with_suffix(".json")


@dataclass
class PreludeBatch:
    """One batch slice loaded lazily from a ``PreludeCacheShard``."""

    h_prelude: torch.Tensor  # [B, S, hc_hidden]
    input_ids: torch.Tensor  # [B, S] int64
    think_mask: torch.Tensor  # [B, S] bool
    teacher_topk_ids: Optional[torch.Tensor] = None  # [B, S, K] int64
    teacher_topk_logprobs: Optional[torch.Tensor] = None  # [B, S, K] float32
    loss_mask: Optional[torch.Tensor] = None  # [B, S] bool
    row_indices: Optional[List[int]] = None
    teacher_close_logprob: Optional[torch.Tensor] = None  # [B, S] float32
    labels: Optional[torch.Tensor] = None  # [B, S] int64 (stored as int32)
    ce_mask: Optional[torch.Tensor] = None  # [B, S] bool (stored as uint8)


class PreludeCacheShard:
    """Storage-backed safetensors/mmap reader & writer for frozen prelude outputs ``h_{core_start - 1}``.

    Keeps the 39 GB PLE N-gram table strictly out of GPU RAM during core/coda training by storing:
      * ``h_prelude``: ``[N, S, hc_count * hidden_size]`` (default BF16)
      * ``input_ids``: ``[N, S]``
      * ``think_mask``: ``[N, S]`` (stored as ``uint8``, exposed as ``torch.bool``)
      * optional ``teacher_topk_ids`` ``[N, S, K]`` + ``teacher_topk_logprobs`` ``[N, S, K]``
      * optional ``teacher_close_logprob`` ``[N, S]`` (float32) for exact ``--lam-stop``
      * optional ``labels`` ``[N, S]`` (stored as ``int32``, exposed as ``torch.int64``)
      * optional ``ce_mask`` ``[N, S]`` (stored as ``uint8``, exposed as ``torch.bool``)
      * optional ``loss_mask`` ``[N, S]``
    """

    SCHEMA_VERSION: int = 1

    def __init__(self, path: Union[str, Path]) -> None:
        self.sf_path, self.json_path = _resolve_shard_paths(path)
        if not self.sf_path.exists():
            raise FileNotFoundError(f"PreludeCacheShard file not found: {self.sf_path}")
        self._handle: Any = None
        self._open_handle()

        hdr = dict(self._handle.metadata() or {})
        sidecar: Dict[str, Any] = {}
        if self.json_path.exists():
            with open(self.json_path, "r", encoding="utf-8") as f:
                sidecar = json.load(f)

        self._keys = set(self._handle.keys())
        for req in ("h_prelude", "input_ids", "think_mask"):
            if req not in self._keys:
                raise ValueError(f"PreludeCacheShard missing required tensor {req!r}")

        h_shape = tuple(int(x) for x in self._handle.get_slice("h_prelude").get_shape())
        if len(h_shape) != 3:
            raise ValueError(f"Expected 3D h_prelude [N, S, hc_hidden], got {h_shape}")

        self.num_samples: int = h_shape[0]
        self.seq_len: int = h_shape[1]
        self.hc_hidden: int = h_shape[2]
        self.core_start: int = int(hdr.get("core_start", sidecar.get("core_start", 0)))
        self.hidden_size: int = int(hdr.get("hidden_size", sidecar.get("hidden_size", 0)))
        self.hc_count: int = int(hdr.get("hc_count", sidecar.get("hc_count", 4)))
        self.has_teacher_topk: bool = (
            "teacher_topk_ids" in self._keys and "teacher_topk_logprobs" in self._keys
        )
        self.has_teacher_close_logprob: bool = "teacher_close_logprob" in self._keys
        self.has_labels: bool = "labels" in self._keys
        self.has_ce_mask: bool = "ce_mask" in self._keys
        self.has_loss_mask: bool = "loss_mask" in self._keys
        if self.has_teacher_topk:
            tk_shape = tuple(int(x) for x in self._handle.get_slice("teacher_topk_ids").get_shape())
            self.teacher_topk: int = tk_shape[2]
        else:
            self.teacher_topk = 0

        extra_meta: Dict[str, Any] = {}
        if "extra_json" in hdr:
            extra_meta = json.loads(hdr["extra_json"])
        elif isinstance(sidecar.get("extra"), Mapping):
            extra_meta = dict(sidecar["extra"])
        self.metadata: Dict[str, Any] = {
            "schema_version": int(hdr.get("schema_version", sidecar.get("schema_version", self.SCHEMA_VERSION))),
            "core_start": self.core_start,
            "hidden_size": self.hidden_size,
            "hc_count": self.hc_count,
            "hc_hidden": self.hc_hidden,
            "num_samples": self.num_samples,
            "seq_len": self.seq_len,
            "has_teacher_topk": self.has_teacher_topk,
            "teacher_topk": self.teacher_topk,
            "has_teacher_close_logprob": self.has_teacher_close_logprob,
            "has_labels": self.has_labels,
            "has_ce_mask": self.has_ce_mask,
            "has_loss_mask": self.has_loss_mask,
            "extra": extra_meta,
        }

    def _open_handle(self) -> None:
        if self._handle is None:
            self._handle = safe_open(str(self.sf_path), framework="pt", device="cpu")

    def close(self) -> None:
        if self._handle is not None:
            close_fn = getattr(self._handle, "__exit__", None)
            if callable(close_fn):
                close_fn(None, None, None)
            self._handle = None

    def __enter__(self) -> "PreludeCacheShard":
        self._open_handle()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return self.num_samples

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.num_samples, self.seq_len, self.hc_hidden)

    @classmethod
    def open(cls, path: Union[str, Path]) -> "PreludeCacheShard":
        return cls(path)

    @classmethod
    def write(
        cls,
        path: Union[str, Path],
        *,
        h_prelude: torch.Tensor,
        input_ids: torch.Tensor,
        think_mask: Optional[torch.Tensor] = None,
        teacher_topk_ids: Optional[torch.Tensor] = None,
        teacher_topk_logprobs: Optional[torch.Tensor] = None,
        teacher_close_logprob: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        ce_mask: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        core_start: int = 0,
        hc_count: int = 4,
        h_dtype: Optional[torch.dtype] = torch.bfloat16,
        extra_meta: Optional[Mapping[str, Any]] = None,
        check_finite: bool = True,
    ) -> Path:
        """Atomically write a prelude cache shard to ``<path>.safetensors`` + ``<path>.json``."""
        if h_prelude.ndim != 3:
            raise ValueError(f"h_prelude must be 3D [B, S, hc_hidden], got {tuple(h_prelude.shape)}")
        bsz, seq_len, hc_hidden = (int(x) for x in h_prelude.shape)
        if input_ids.shape != (bsz, seq_len):
            raise ValueError(
                f"input_ids shape {tuple(input_ids.shape)} != h_prelude[:2] {(bsz, seq_len)}"
            )
        if hc_count <= 0 or hc_hidden % hc_count != 0:
            raise ValueError(f"hc_hidden ({hc_hidden}) must be divisible by hc_count ({hc_count})")

        h_cpu = h_prelude.detach().cpu()
        if h_dtype is not None and h_cpu.dtype != h_dtype:
            h_cpu = h_cpu.to(h_dtype)
        h_cpu = h_cpu.contiguous()

        if check_finite and not bool(torch.isfinite(h_cpu).all().item()):
            raise ValueError("Non-finite values detected in h_prelude")

        ids_cpu = input_ids.detach().cpu().to(torch.int64).contiguous()
        if think_mask is None:
            tm_cpu = compute_thinking_token_mask(ids_cpu).to(torch.uint8).contiguous()
        else:
            if think_mask.shape != (bsz, seq_len):
                raise ValueError(
                    f"think_mask shape {tuple(think_mask.shape)} != {(bsz, seq_len)}"
                )
            tm_cpu = think_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous()

        tensors: Dict[str, torch.Tensor] = {
            "h_prelude": h_cpu,
            "input_ids": ids_cpu,
            "think_mask": tm_cpu,
        }

        has_teacher = (teacher_topk_ids is not None) or (teacher_topk_logprobs is not None)
        teacher_k = 0
        if has_teacher:
            if teacher_topk_ids is None or teacher_topk_logprobs is None:
                raise ValueError(
                    "Both teacher_topk_ids and teacher_topk_logprobs must be provided together"
                )
            if teacher_topk_ids.ndim != 3 or teacher_topk_ids.shape[:2] != (bsz, seq_len):
                raise ValueError(
                    f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)} incompatible with {(bsz, seq_len)}"
                )
            if teacher_topk_logprobs.shape != teacher_topk_ids.shape:
                raise ValueError(
                    f"teacher_topk_logprobs shape {tuple(teacher_topk_logprobs.shape)} != "
                    f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)}"
                )
            lp_cpu = teacher_topk_logprobs.detach().cpu().float().contiguous()
            if check_finite and not bool(torch.isfinite(lp_cpu).all().item()):
                raise ValueError("Non-finite values detected in teacher_topk_logprobs")
            tensors["teacher_topk_ids"] = teacher_topk_ids.detach().cpu().to(torch.int32).contiguous()
            tensors["teacher_topk_logprobs"] = lp_cpu
            teacher_k = int(teacher_topk_ids.shape[-1])

        if teacher_close_logprob is not None:
            if teacher_close_logprob.shape != (bsz, seq_len):
                raise ValueError(
                    f"teacher_close_logprob shape {tuple(teacher_close_logprob.shape)} != {(bsz, seq_len)}"
                )
            clp_cpu = teacher_close_logprob.detach().cpu().float().contiguous()
            if check_finite and not bool(torch.isfinite(clp_cpu).all().item()):
                raise ValueError("Non-finite values detected in teacher_close_logprob")
            tensors["teacher_close_logprob"] = clp_cpu

        if labels is not None:
            if labels.shape != (bsz, seq_len):
                raise ValueError(f"labels shape {tuple(labels.shape)} != {(bsz, seq_len)}")
            tensors["labels"] = labels.detach().cpu().to(torch.int32).contiguous()

        if ce_mask is not None:
            if ce_mask.shape != (bsz, seq_len):
                raise ValueError(f"ce_mask shape {tuple(ce_mask.shape)} != {(bsz, seq_len)}")
            tensors["ce_mask"] = ce_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous()

        if loss_mask is not None:
            if loss_mask.shape != (bsz, seq_len):
                raise ValueError(f"loss_mask shape {tuple(loss_mask.shape)} != {(bsz, seq_len)}")
            tensors["loss_mask"] = loss_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous()

        hidden_size = hc_hidden // int(hc_count)
        sf_path, json_path = _resolve_shard_paths(path)
        header_meta: Dict[str, str] = {
            "schema_version": str(cls.SCHEMA_VERSION),
            "core_start": str(int(core_start)),
            "hidden_size": str(hidden_size),
            "hc_count": str(int(hc_count)),
            "num_samples": str(bsz),
            "seq_len": str(seq_len),
            "has_teacher_topk": "1" if has_teacher else "0",
            "teacher_topk": str(teacher_k),
            "has_teacher_close_logprob": "1" if teacher_close_logprob is not None else "0",
            "has_labels": "1" if labels is not None else "0",
            "has_ce_mask": "1" if ce_mask is not None else "0",
        }
        if extra_meta:
            header_meta["extra_json"] = json.dumps(dict(extra_meta), separators=(",", ":"))

        sidecar_meta: Dict[str, Any] = {
            "schema_version": cls.SCHEMA_VERSION,
            "core_start": int(core_start),
            "hidden_size": hidden_size,
            "hc_count": int(hc_count),
            "hc_hidden": hc_hidden,
            "num_samples": bsz,
            "seq_len": seq_len,
            "h_dtype": str(h_cpu.dtype),
            "has_teacher_topk": has_teacher,
            "teacher_topk": teacher_k,
            "has_teacher_close_logprob": teacher_close_logprob is not None,
            "has_labels": labels is not None,
            "has_ce_mask": ce_mask is not None,
            "has_loss_mask": loss_mask is not None,
            "extra": dict(extra_meta) if extra_meta else {},
        }

        _atomic_save_safetensors(tensors, sf_path, metadata=header_meta)
        _atomic_write_json(json_path, sidecar_meta)
        return sf_path

    def _empty_slice(self, key: str) -> torch.Tensor:
        sl = self._handle.get_slice(key)
        shape = tuple(int(x) for x in sl.get_shape())
        dt_map = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F16": torch.float16,
            "F64": torch.float64,
            "I64": torch.int64,
            "I32": torch.int32,
            "I16": torch.int16,
            "I8": torch.int8,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        raw_dt = str(sl.get_dtype()).upper()
        dt = dt_map.get(raw_dt, torch.float32)
        return torch.empty((0, *shape[1:]), dtype=dt)

    def _slice_tensor(
        self,
        key: str,
        indices: Union[int, slice, Sequence[int], torch.Tensor],
    ) -> Tuple[torch.Tensor, List[int]]:
        self._open_handle()
        sl = self._handle.get_slice(key)
        n = self.num_samples

        if isinstance(indices, int):
            idx = indices if indices >= 0 else n + indices
            if idx < 0 or idx >= n:
                raise IndexError(f"Row index {indices} out of bounds for shard of length {n}")
            return sl[idx : idx + 1], [idx]

        if isinstance(indices, slice):
            start, stop, step = indices.indices(n)
            row_ids = list(range(start, stop, step))
            if not row_ids:
                return self._empty_slice(key), []
            if step == 1:
                return sl[start:stop], row_ids
            rows = [sl[i] for i in row_ids]
            return torch.stack(rows, dim=0), row_ids

        if isinstance(indices, torch.Tensor):
            raw_list = [int(x) for x in indices.detach().cpu().reshape(-1).tolist()]
        else:
            raw_list = [int(x) for x in indices]

        row_ids = [i if i >= 0 else n + i for i in raw_list]
        for i in row_ids:
            if i < 0 or i >= n:
                raise IndexError(f"Row index {i} out of bounds for shard of length {n}")
        if not row_ids:
            return self._empty_slice(key), []
        # Fast contiguous mmap slice when indices form a simple run [a, a+1, ..., b-1]
        if row_ids == list(range(row_ids[0], row_ids[0] + len(row_ids))):
            return sl[row_ids[0] : row_ids[0] + len(row_ids)], row_ids
        rows = [sl[i] for i in row_ids]
        return torch.stack(rows, dim=0), row_ids

    def read_batch(
        self,
        indices: Union[int, slice, Sequence[int], torch.Tensor],
        *,
        device: Union[str, torch.device] = "cpu",
        h_dtype: Optional[torch.dtype] = None,
    ) -> PreludeBatch:
        """Read a batch of rows lazily from disk mmap without loading the entire shard."""
        h, row_ids = self._slice_tensor("h_prelude", indices)
        ids, _ = self._slice_tensor("input_ids", indices)
        tm, _ = self._slice_tensor("think_mask", indices)

        if h_dtype is not None and h.dtype != h_dtype:
            h = h.to(h_dtype)
        h = h.to(device=device)
        ids = ids.to(device=device, dtype=torch.int64)
        tm = tm.to(device=device).to(torch.bool)

        tk_ids: Optional[torch.Tensor] = None
        tk_lp: Optional[torch.Tensor] = None
        if self.has_teacher_topk:
            raw_tk_ids, _ = self._slice_tensor("teacher_topk_ids", indices)
            raw_tk_lp, _ = self._slice_tensor("teacher_topk_logprobs", indices)
            tk_ids = raw_tk_ids.to(device=device, dtype=torch.int64)
            tk_lp = raw_tk_lp.to(device=device, dtype=torch.float32)

        lmask: Optional[torch.Tensor] = None
        if self.has_loss_mask:
            raw_lm, _ = self._slice_tensor("loss_mask", indices)
            lmask = raw_lm.to(device=device).to(torch.bool)

        t_close_lp: Optional[torch.Tensor] = None
        if self.has_teacher_close_logprob:
            raw_clp, _ = self._slice_tensor("teacher_close_logprob", indices)
            t_close_lp = raw_clp.to(device=device, dtype=torch.float32)

        lbl: Optional[torch.Tensor] = None
        if self.has_labels:
            raw_lbl, _ = self._slice_tensor("labels", indices)
            lbl = raw_lbl.to(device=device, dtype=torch.int64)

        cmask: Optional[torch.Tensor] = None
        if self.has_ce_mask:
            raw_cm, _ = self._slice_tensor("ce_mask", indices)
            cmask = raw_cm.to(device=device).to(torch.bool)

        return PreludeBatch(
            h_prelude=h,
            input_ids=ids,
            think_mask=tm,
            teacher_topk_ids=tk_ids,
            teacher_topk_logprobs=tk_lp,
            loss_mask=lmask,
            row_indices=row_ids,
            teacher_close_logprob=t_close_lp,
            labels=lbl,
            ce_mask=cmask,
        )

    def read(
        self,
        indices: Union[int, slice, Sequence[int], torch.Tensor] = slice(None),
        *,
        device: Union[str, torch.device] = "cpu",
        h_dtype: Optional[torch.dtype] = None,
    ) -> PreludeBatch:
        """Alias for :meth:`read_batch` (defaults to reading the entire shard)."""
        return self.read_batch(indices, device=device, h_dtype=h_dtype)

    def __getitem__(
        self, indices: Union[int, slice, Sequence[int], torch.Tensor]
    ) -> PreludeBatch:
        return self.read_batch(indices)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = False,
        seed: int = 0,
        device: Union[str, torch.device] = "cpu",
        h_dtype: Optional[torch.dtype] = None,
    ) -> Iterator[PreludeBatch]:
        bsz = int(batch_size)
        if bsz <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if shuffle:
            g = torch.Generator().manual_seed(int(seed))
            order = torch.randperm(self.num_samples, generator=g).tolist()
        else:
            order = list(range(self.num_samples))
        for start in range(0, self.num_samples, bsz):
            yield self.read_batch(order[start : start + bsz], device=device, h_dtype=h_dtype)


# =============================================================================
# 3. RouterOverlapMetrics, compute_expert_jaccard, route_margin_hinge
# =============================================================================


def _unique_first_mask(idx: torch.Tensor) -> torch.Tensor:
    """Boolean mask True at the first occurrence of each expert ID along the last dimension."""
    k = int(idx.shape[-1])
    if k <= 1:
        return torch.ones_like(idx, dtype=torch.bool)
    eq = idx.unsqueeze(-1) == idx.unsqueeze(-2)  # [..., K, K]
    tril = torch.tril(torch.ones((k, k), dtype=torch.bool, device=idx.device), diagonal=-1)
    has_prev = (eq & tril).any(dim=-1)
    return ~has_prev


def compute_expert_jaccard(
    topk_p0: torch.Tensor,
    topk_p1: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
    return_per_token: bool = False,
) -> Union[float, torch.Tensor]:
    """Compute exact pass-to-pass expert Jaccard overlap ``|E_p ∩ E_{p-1}| / |E_p ∪ E_{p-1}|``.

    Supports differing cardinalities ``k0 != k1`` (e.g. ``R2`` ``k_loop=6`` vs Pass-0 ``top_k=10``)
    and arbitrary leading token/batch dimensions ``[..., k]``.
    """
    if topk_p0.ndim < 1 or topk_p1.ndim < 1:
        raise ValueError(
            f"topk_p0 and topk_p1 must have ndim >= 1, got {topk_p0.ndim} and {topk_p1.ndim}"
        )
    if topk_p0.shape[:-1] != topk_p1.shape[:-1]:
        raise ValueError(
            f"Leading shape mismatch: topk_p0={tuple(topk_p0.shape)}, topk_p1={tuple(topk_p1.shape)}"
        )

    p0 = topk_p0.detach().to(torch.int64)
    p1 = topk_p1.detach().to(device=p0.device, dtype=torch.int64)

    u0 = _unique_first_mask(p0)
    u1 = _unique_first_mask(p1)
    size0 = u0.sum(dim=-1).float()
    size1 = u1.sum(dim=-1).float()

    in_p1 = (p0.unsqueeze(-1) == p1.unsqueeze(-2)).any(dim=-1)
    inter = (u0 & in_p1).sum(dim=-1).float()
    union = size0 + size1 - inter
    per_tok = torch.where(union > 0.0, inter / union.clamp_min(1.0), torch.ones_like(union))

    if return_per_token:
        return per_tok

    if per_tok.numel() == 0:
        return 0.0
    if mask is not None:
        m = mask.detach().to(device=per_tok.device, dtype=torch.bool)
        if m.shape != per_tok.shape:
            raise ValueError(f"mask shape {tuple(m.shape)} != token shape {tuple(per_tok.shape)}")
        cnt = int(m.sum().item())
        if cnt == 0:
            return 0.0
        return float(per_tok[m].mean().item())
    return float(per_tok.mean().item())


class RouterOverlapMetrics:
    """Running tracker for pass-to-pass MoE expert Jaccard overlap across layers and passes."""

    def __init__(self) -> None:
        self._sums: Dict[Tuple[int, int], float] = {}
        self._counts: Dict[Tuple[int, int], int] = {}

    def reset(self) -> None:
        self._sums.clear()
        self._counts.clear()

    def update(
        self,
        layer_idx: int,
        pass_idx: int,
        topk_prev: torch.Tensor,
        topk_cur: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
    ) -> float:
        """Record overlap between ``topk_prev`` (pass ``p-1``) and ``topk_cur`` (pass ``p``)."""
        per_tok = compute_expert_jaccard(topk_prev, topk_cur, return_per_token=True)
        assert isinstance(per_tok, torch.Tensor)
        if mask is not None:
            m = mask.detach().to(device=per_tok.device, dtype=torch.bool)
            if m.shape != per_tok.shape:
                raise ValueError(
                    f"mask shape {tuple(m.shape)} != token shape {tuple(per_tok.shape)}"
                )
            vals = per_tok[m]
        else:
            vals = per_tok.reshape(-1)

        n = int(vals.numel())
        if n == 0:
            return 0.0
        s = float(vals.sum().item())
        key = (int(layer_idx), int(pass_idx))
        self._sums[key] = self._sums.get(key, 0.0) + s
        self._counts[key] = self._counts.get(key, 0) + n
        return s / float(n)

    def merge(self, other: "RouterOverlapMetrics") -> None:
        for key, s in other._sums.items():
            self._sums[key] = self._sums.get(key, 0.0) + s
            self._counts[key] = self._counts.get(key, 0) + other._counts[key]

    @property
    def total_tokens(self) -> int:
        return sum(self._counts.values())

    def mean_for_layer_pass(self, layer_idx: int, pass_idx: int) -> float:
        key = (int(layer_idx), int(pass_idx))
        cnt = self._counts.get(key, 0)
        return (self._sums[key] / float(cnt)) if cnt > 0 else 0.0

    def mean_for_layer(self, layer_idx: int) -> float:
        lid = int(layer_idx)
        s = sum(v for (l, _), v in self._sums.items() if l == lid)
        c = sum(v for (l, _), v in self._counts.items() if l == lid)
        return (s / float(c)) if c > 0 else 0.0

    def mean_for_pass(self, pass_idx: int) -> float:
        pid = int(pass_idx)
        s = sum(v for (_, p), v in self._sums.items() if p == pid)
        c = sum(v for (_, p), v in self._counts.items() if p == pid)
        return (s / float(c)) if c > 0 else 0.0

    def overall_mean(self) -> float:
        c = sum(self._counts.values())
        return (sum(self._sums.values()) / float(c)) if c > 0 else 0.0

    def layer_means(self) -> Dict[int, float]:
        layers = sorted({l for l, _ in self._counts})
        return {l: self.mean_for_layer(l) for l in layers}

    def pass_means(self) -> Dict[int, float]:
        passes = sorted({p for _, p in self._counts})
        return {p: self.mean_for_pass(p) for p in passes}

    def summary(self) -> Dict[str, Any]:
        return {
            "overall_jaccard": self.overall_mean(),
            "total_tokens": self.total_tokens,
            "by_pass": {str(p): v for p, v in self.pass_means().items()},
            "by_layer": {str(l): v for l, v in self.layer_means().items()},
            "by_layer_pass": {
                f"L{l}_p{p}": self.mean_for_layer_pass(l, p)
                for l, p in sorted(self._counts)
            },
        }


def route_margin_hinge(
    router_logits: torch.Tensor,
    ref_top1_idx: torch.Tensor,
    margin: float = 0.25,
    *,
    mask: Optional[torch.Tensor] = None,
    normalize_by_margin: bool = False,
    use_probs: bool = False,
) -> torch.Tensor:
    """DREAM-MoE / HEAL route-margin hinge protecting frozen reference routing (e.g. ``L16..23``).

    Computes ``relu(margin - (min_{e in ref} s_e - max_{e not in ref} s_e))`` in FP32, where
    ``ref_top1_idx`` can be either a top-1 expert index tensor ``[...,]`` or a top-K set
    ``[..., K]``.
    """
    m_val = float(margin)
    if not (math.isfinite(m_val) and m_val > 0.0):
        raise ValueError(f"margin must be finite and > 0, got {margin!r}")
    if router_logits.ndim < 2:
        raise ValueError(
            f"router_logits must have shape [..., num_experts], got {tuple(router_logits.shape)}"
        )

    scores = torch.softmax(router_logits.float(), dim=-1) if use_probs else router_logits.float()
    num_experts = int(scores.shape[-1])
    lead_shape = scores.shape[:-1]

    if ref_top1_idx.ndim == scores.ndim - 1:
        if ref_top1_idx.shape != lead_shape:
            raise ValueError(
                f"ref_top1_idx shape {tuple(ref_top1_idx.shape)} != router lead shape {tuple(lead_shape)}"
            )
        ref_idx = ref_top1_idx.to(device=scores.device, dtype=torch.int64).unsqueeze(-1)
    elif ref_top1_idx.ndim == scores.ndim:
        if ref_top1_idx.shape[:-1] != lead_shape:
            raise ValueError(
                f"ref_top1_idx lead shape {tuple(ref_top1_idx.shape[:-1])} != {tuple(lead_shape)}"
            )
        ref_idx = ref_top1_idx.to(device=scores.device, dtype=torch.int64)
    else:
        raise ValueError(
            f"ref_top1_idx ndim ({ref_top1_idx.ndim}) incompatible with router_logits ndim ({scores.ndim})"
        )

    k_ref = int(ref_idx.shape[-1])
    if num_experts <= 1 or k_ref <= 0 or k_ref >= num_experts:
        return scores.sum() * 0.0

    ref_min = scores.gather(-1, ref_idx).min(dim=-1).values
    other_scores = scores.scatter(-1, ref_idx, float("-inf"))
    other_max = other_scores.max(dim=-1).values
    gap = ref_min - other_max
    hinge = F.relu(m_val - gap)
    if normalize_by_margin:
        hinge = hinge / m_val

    if mask is not None:
        m_t = mask.to(device=hinge.device, dtype=hinge.dtype)
        if m_t.shape != hinge.shape:
            raise ValueError(f"mask shape {tuple(m_t.shape)} != hinge shape {tuple(hinge.shape)}")
        denom = m_t.sum()
        if float(denom.detach().item()) <= 0.0:
            return hinge.sum() * 0.0
        return (hinge * m_t).sum() / denom
    return hinge.mean()


def coarse_topk_kl(
    logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    *,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Proper coarsened KL over teacher's top-K tokens plus one residual tail bucket (HEAL rule)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    tk_ids = teacher_topk_ids.to(device=logp.device, dtype=torch.int64)
    t_lp = teacher_topk_logprobs.to(device=logp.device, dtype=torch.float32)
    s_lp = logp.gather(-1, tk_ids)

    t_p = torch.exp(t_lp)
    s_p = torch.exp(s_lp)
    kl_head = (t_p * (t_lp - s_lp)).sum(dim=-1)

    t_tail = (1.0 - t_p.sum(dim=-1)).clamp_min(0.0)
    s_tail = (1.0 - s_p.sum(dim=-1)).clamp_min(1e-12)
    kl_tail = torch.where(
        t_tail > 1e-12,
        t_tail * (torch.log(t_tail.clamp_min(1e-12)) - torch.log(s_tail)),
        torch.zeros_like(t_tail),
    )
    kl = (kl_head + kl_tail).clamp_min(0.0)

    if mask is not None:
        m = mask.to(device=kl.device, dtype=kl.dtype)
        denom = m.sum()
        if float(denom.detach().item()) <= 0.0:
            return kl.sum() * 0.0
        return (kl * m).sum() / denom
    return kl.mean()


# =============================================================================
# 4. Qwen3.8-Flash-Next (qwen4_exp) Primitives & Frozen Trunk Implementations
# =============================================================================


def rmsnorm1p(
    x: torch.Tensor, w: torch.Tensor, eps: float, group: Optional[int] = None
) -> torch.Tensor:
    """``Qwen4ExpTextRMSNorm``: FP32 per-group RMSNorm multiplied by ``(1 + w)``."""
    orig_dtype = x.dtype
    xf = x.float()
    if group is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group)
    o = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    if group is not None:
        o = o.flatten(-2)
    return (o * (1.0 + w.to(device=x.device, dtype=torch.float32))).to(orig_dtype)


def gated_norm(
    x: torch.Tensor, gate: torch.Tensor, w: torch.Tensor, eps: float
) -> torch.Tensor:
    """``Qwen4ExpTextRMSNormGated``: ``w * norm(x) * sigmoid(gate)``."""
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    w_cast = w.to(device=x.device, dtype=dt)
    return ((w_cast * xf.to(dt)) * torch.sigmoid(gate.float())).to(dt)


def causal_conv1d(x: torch.Tensor, w: torch.Tensor, dilation: int = 1) -> torch.Tensor:
    """Depthwise causal 1D conv: ``x [B, S, C]``, ``w [C, K]`` -> ``[B, S, C]``."""
    c_dim, k_dim = int(w.shape[0]), int(w.shape[1])
    pad = (k_dim - 1) * int(dilation)
    w_cast = w.to(device=x.device, dtype=x.dtype)
    xt = F.pad(x.transpose(1, 2), (pad, 0))
    return F.conv1d(xt, w_cast.unsqueeze(1), groups=c_dim, dilation=int(dilation)).transpose(1, 2)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_partial_rope(
    seq_len: int,
    rot_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(cos, sin)`` of shape ``[1, 1, seq_len, rot_dim]`` for partial RoPE."""
    inv = 1.0 / (
        float(theta) ** (torch.arange(0, rot_dim, 2, device=device, dtype=torch.float32) / float(rot_dim))
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = pos.unsqueeze(-1) * inv.unsqueeze(0)  # [S, rot/2]
    emb = torch.cat((freqs, freqs), dim=-1)  # [S, rot]
    cos = emb.cos().to(dtype).view(1, 1, seq_len, rot_dim)
    sin = emb.sin().to(dtype).view(1, 1, seq_len, rot_dim)
    return cos, sin


def apply_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to the first ``cos.shape[-1]`` dims of ``x [B, H, S, head_dim]``."""
    r = int(cos.shape[-1])
    if r == 0:
        return x
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat((xr * cos + _rotate_half(xr) * sin, xp), dim=-1)


def _apply_optional_lora(
    base_out: torch.Tensor,
    x: torch.Tensor,
    lora_bank: Optional[LayerLoRABank],
    dotted_path: str,
    *,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
) -> torch.Tensor:
    if lora_bank is None:
        return base_out
    delta = lora_bank.delta(
        dotted_path,
        x,
        p_idx=p_idx,
        rem_idx=rem_idx,
        max_slot=max_slot,
        out_dtype=base_out.dtype,
    )
    if delta is None:
        return base_out
    tok_mask = getattr(lora_bank, "_active_token_mask", None)
    if tok_mask is not None:
        m = tok_mask.to(device=delta.device, dtype=delta.dtype)
        if delta.ndim == 3 and m.ndim == 2:
            delta = delta * m.unsqueeze(-1)
        elif delta.ndim == 2 and m.numel() == delta.shape[0]:
            delta = delta * m.reshape(-1, 1)
    return base_out + delta


def _gr_pre(
    x: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    norm_w: torch.Tensor,
    down_lin: FrozenEXL3Linear,
    up_lin: FrozenEXL3Linear,
    inject_lin: Optional[FrozenEXL3Linear] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    xn = rmsnorm1p(x, norm_w, eps, group=hidden_size)
    mid = down_lin(xn)
    mixw = torch.sigmoid(up_lin(F.silu(mid / float(hc_count))))
    mixed = (
        mixw.unflatten(-1, (hc_count, hidden_size))
        * xn.unflatten(-1, (hc_count, hidden_size))
    ).mean(dim=-2)
    if inject_lin is None:
        return mixed, None
    inj = 2.0 * torch.sigmoid(inject_lin(xn) / float(hc_count))
    return mixed, inj


def _gr_post(x: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    return x + (y.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


@runtime_checkable
class FrozenDecoderLayerProtocol(Protocol):
    """Uniform interface implemented by both ``TinySyntheticFrozenLayer`` and ``FnqcalibFrozenLayer``."""

    layer_idx: int
    is_linear: bool
    has_ple: bool

    def forward_layer(
        self,
        x: torch.Tensor,
        *,
        pass_idx: int,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        kv_mode: str,
        pass0_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        gdn_chunk_size: int,
        input_ids: Optional[torch.Tensor] = None,
        lora_p_idx: Optional[int] = None,
        lora_rem_idx: Optional[int] = None,
        lora_max_slot: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        """Run one decoder layer, returning ``(next_x, router_logits, topk_indices, kv_out)``."""
        ...


class TinySyntheticFrozenLayer(nn.Module):
    """Exact-topology frozen ``qwen4_exp`` decoder layer for fast CPU testing & grad verification.

    Implements 4-stream Hyper-Connection read/write, either differentiable WY GatedDeltaNet
    (``flash_loop.wy_scan.wy_gated_delta_update``) or gated QSA GQA attention (with ``R1``
    ``shared_prefix`` KV reuse), plus top-K MoE (with ``R2`` ``k_loop``) and sigmoid-gated
    shared expert. Every linear weight executes through ``FrozenEXL3Linear`` (``FrozenLinearFn``)
    so frozen trunk params stay strictly ``requires_grad=False``.
    """

    def __init__(
        self,
        cfg: LoopConfig,
        layer_idx: int,
        *,
        quantize_bits: Optional[int] = 4,
        conv_kernel_dim: int = 4,
        rope_theta: float = 10000.0,
        weight_scale: float = 0.06,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_linear = cfg.layer_is_linear(self.layer_idx)
        self.has_ple = (self.layer_idx + 1) in cfg.ple_layer_ids
        self.rope_theta = float(rope_theta)
        self.rot_dim = max(2, (cfg.head_dim // 4) & ~1)
        self.ple_calls: int = 0

        d = cfg.hidden_size
        hc = cfg.hc_count
        hc_h = cfg.hc_hidden
        hc_mid = max(16, d // 2)

        def _mk_lin(out_d: int, in_d: int, scale: float = weight_scale) -> FrozenEXL3Linear:
            w = torch.randn(out_d, in_d, dtype=torch.float32) * (scale / math.sqrt(max(1, in_d)))
            return FrozenEXL3Linear.from_dense(w, quantize_bits=quantize_bits)

        # Optional PLE sidecar (strictly in prelude: layer_idx + 1 in ple_layer_ids)
        if self.has_ple:
            self.ple_table = nn.Parameter(
                torch.randn(cfg.vocab_size, d, dtype=torch.float32) * 0.05,
                requires_grad=False,
            )
            self.ple_key = _mk_lin(hc_h, d, scale=0.25)
            self.ple_value = _mk_lin(d, d, scale=0.25)
            self.ple_norm_key = nn.Parameter(torch.zeros(hc_h), requires_grad=False)
            self.ple_norm_query = nn.Parameter(torch.zeros(hc_h), requires_grad=False)

        # 4-stream Hyper-Connection read/write gates (attn + mlp)
        self.attn_hc_norm = nn.Parameter(torch.zeros(hc_h), requires_grad=False)
        self.attn_hc_down = _mk_lin(hc_mid, hc_h, scale=0.5)
        self.attn_hc_up = _mk_lin(hc_h, hc_mid, scale=0.5)
        self.attn_hc_inject = _mk_lin(hc, hc_h, scale=0.5)

        self.mlp_hc_norm = nn.Parameter(torch.zeros(hc_h), requires_grad=False)
        self.mlp_hc_down = _mk_lin(hc_mid, hc_h, scale=0.5)
        self.mlp_hc_up = _mk_lin(hc_h, hc_mid, scale=0.5)
        self.mlp_hc_inject = _mk_lin(hc, hc_h, scale=0.5)

        # Sequence mixer: GDN vs QSA
        if self.is_linear:
            hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
            dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
            qkv_out = 2 * hk * dk + hv * dv
            val_dim = hv * dv
            self.in_proj_qkv = _mk_lin(qkv_out, d, scale=0.6)
            self.in_proj_z = _mk_lin(val_dim, d, scale=0.6)
            self.in_proj_b = _mk_lin(hv, d, scale=0.4)
            self.in_proj_a = _mk_lin(hv, d, scale=0.4)
            self.out_proj = _mk_lin(d, val_dim, scale=0.5)
            self.conv_w = nn.Parameter(
                torch.randn(qkv_out, int(conv_kernel_dim), dtype=torch.float32) * 0.2,
                requires_grad=False,
            )
            self.A_log = nn.Parameter(
                torch.full((hv,), -1.5, dtype=torch.float32), requires_grad=False
            )
            self.dt_bias = nn.Parameter(torch.zeros(hv, dtype=torch.float32), requires_grad=False)
            self.gdn_norm = nn.Parameter(torch.ones(dv, dtype=torch.float32), requires_grad=False)
        else:
            h_q, h_kv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            self.q_proj = _mk_lin(2 * h_q * hd, d, scale=0.6)
            self.k_proj = _mk_lin(h_kv * hd, d, scale=0.6)
            self.v_proj = _mk_lin(h_kv * hd, d, scale=0.6)
            self.o_proj = _mk_lin(d, h_q * hd, scale=0.5)
            self.q_norm = nn.Parameter(torch.zeros(hd, dtype=torch.float32), requires_grad=False)
            self.k_norm = nn.Parameter(torch.zeros(hd, dtype=torch.float32), requires_grad=False)

        # MoE router + routed experts + sigmoid-gated shared expert
        self.router = _mk_lin(cfg.num_experts, d, scale=0.8)
        e_inter = cfg.moe_intermediate_size
        self.expert_gate = nn.ModuleList([_mk_lin(e_inter, d, scale=0.5) for _ in range(cfg.num_experts)])
        self.expert_up = nn.ModuleList([_mk_lin(e_inter, d, scale=0.5) for _ in range(cfg.num_experts)])
        self.expert_down = nn.ModuleList([_mk_lin(d, e_inter, scale=0.5) for _ in range(cfg.num_experts)])

        se_inter = cfg.shared_expert_intermediate_size
        self.shared_gate_proj = _mk_lin(se_inter, d, scale=0.5)
        self.shared_up_proj = _mk_lin(se_inter, d, scale=0.5)
        self.shared_down_proj = _mk_lin(d, se_inter, scale=0.5)
        self.shared_gate = _mk_lin(1, d, scale=0.4)

    def _run_ple(self, x: torch.Tensor, input_ids: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.has_ple or input_ids is None:
            return x
        self.ple_calls += 1
        hc, d = self.cfg.hc_count, self.cfg.hidden_size
        ids = input_ids.to(device=x.device, dtype=torch.int64).clamp(0, self.cfg.vocab_size - 1)
        emb = F.embedding(ids, self.ple_table.to(device=x.device, dtype=x.dtype))
        key = rmsnorm1p(self.ple_key(emb), self.ple_norm_key, self.cfg.rms_norm_eps, group=d).unflatten(
            -1, (hc, d)
        )
        val = self.ple_value(emb)
        query = rmsnorm1p(x, self.ple_norm_query, self.cfg.rms_norm_eps, group=d).unflatten(-1, (hc, d))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(float(d))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
        return x + gv.to(x.dtype)

    def _run_gdn(
        self,
        h: torch.Tensor,
        lora_bank: Optional[LayerLoRABank],
        chunk_size: int,
        *,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h.shape
        hk, hv = self.cfg.linear_num_key_heads, self.cfg.linear_num_value_heads
        dk, dv = self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim
        lkw = dict(p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        mixed = _apply_optional_lora(self.in_proj_qkv(h), h, lora_bank, "linear_attn.in_proj_qkv", **lkw)
        z = _apply_optional_lora(self.in_proj_z(h), h, lora_bank, "linear_attn.in_proj_z", **lkw)
        b = _apply_optional_lora(self.in_proj_b(h), h, lora_bank, "linear_attn.in_proj_b", **lkw)
        a = _apply_optional_lora(self.in_proj_a(h), h, lora_bank, "linear_attn.in_proj_a", **lkw)

        m = F.silu(causal_conv1d(mixed, self.conv_w)).to(h.dtype)
        q, k, v = m.split([hk * dk, hk * dk, hv * dv], dim=-1)
        q = q.reshape(bsz, seq_len, hk, dk)
        k = k.reshape(bsz, seq_len, hk, dk)
        v = v.reshape(bsz, seq_len, hv, dv)

        o, _ = wy_gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log.to(device=h.device),
            self.dt_bias.to(device=h.device),
            chunk_size=chunk_size,
        )
        o_norm = gated_norm(
            o.reshape(-1, dv), z.reshape(-1, dv), self.gdn_norm, self.cfg.rms_norm_eps
        ).reshape(bsz, seq_len, hv * dv)
        return _apply_optional_lora(self.out_proj(o_norm), o_norm, lora_bank, "linear_attn.out_proj", **lkw)

    def _run_qsa(
        self,
        h: torch.Tensor,
        *,
        pass_idx: int,
        lora_bank: Optional[LayerLoRABank],
        kv_mode: str,
        pass0_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = h.shape
        h_q, h_kv, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        lkw = dict(p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        qg = _apply_optional_lora(self.q_proj(h), h, lora_bank, "self_attn.q_proj", **lkw).view(
            bsz, seq_len, h_q, 2 * hd
        )
        q_raw, gate = qg[..., :hd], qg[..., hd:].reshape(bsz, seq_len, h_q * hd)
        q = rmsnorm1p(q_raw, self.q_norm, self.cfg.rms_norm_eps)

        cos, sin = build_partial_rope(seq_len, self.rot_dim, self.rope_theta, h.device, h.dtype)
        qs = apply_partial_rope(q.transpose(1, 2), cos, sin)  # [B, H, S, hd]

        use_shared_prefix = (pass_idx >= 1) and (kv_mode == "shared_prefix") and (pass0_kv is not None)
        if use_shared_prefix:
            assert pass0_kv is not None
            ks, vs = pass0_kv
            ks = ks.to(device=h.device, dtype=h.dtype)
            vs = vs.to(device=h.device, dtype=h.dtype)
            kv_to_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        else:
            k_proj_out = _apply_optional_lora(self.k_proj(h), h, lora_bank, "self_attn.k_proj", **lkw).view(
                bsz, seq_len, h_kv, hd
            )
            k = rmsnorm1p(k_proj_out, self.k_norm, self.cfg.rms_norm_eps)
            v = _apply_optional_lora(self.v_proj(h), h, lora_bank, "self_attn.v_proj", **lkw).view(
                bsz, seq_len, h_kv, hd
            )
            ks = apply_partial_rope(k.transpose(1, 2), cos, sin)  # [B, KV, S, hd]
            vs = v.transpose(1, 2)
            kv_to_cache = (ks.detach(), vs.detach()) if pass_idx == 0 else None

        rep = h_q // h_kv
        ks_rep = ks.repeat_interleave(rep, dim=1) if rep > 1 else ks
        vs_rep = vs.repeat_interleave(rep, dim=1) if rep > 1 else vs

        attn_out = F.scaled_dot_product_attention(
            qs, ks_rep, vs_rep, is_causal=True, scale=hd ** -0.5
        )
        o = attn_out.transpose(1, 2).reshape(bsz, seq_len, h_q * hd) * torch.sigmoid(gate)
        y = _apply_optional_lora(self.o_proj(o), o, lora_bank, "self_attn.o_proj", **lkw)
        return y, kv_to_cache

    def _run_moe(
        self,
        h: torch.Tensor,
        *,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, d = h.shape
        n_tok = bsz * seq_len
        h_flat = h.reshape(n_tok, d)
        lkw = dict(p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)

        router_logits = _apply_optional_lora(self.router(h_flat), h_flat, lora_bank, "mlp.gate", **lkw)
        probs = torch.softmax(router_logits.float(), dim=-1)
        k_eff = max(1, min(int(top_k), self.cfg.num_experts))
        top = torch.topk(probs, k_eff, dim=-1)
        idx = top.indices
        w = top.values / top.values.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        out = torch.zeros_like(h_flat)
        flat_idx = idx.reshape(-1)
        order = torch.argsort(flat_idx, stable=True)
        counts = torch.bincount(flat_idx, minlength=self.cfg.num_experts).tolist()
        tok = order // k_eff
        slot = order % k_eff
        s0 = 0
        for e, cnt in enumerate(counts):
            if cnt == 0:
                continue
            rows = tok[s0 : s0 + cnt]
            sl = slot[s0 : s0 + cnt]
            s0 += cnt
            x_e = h_flat[rows]
            act = F.silu(self.expert_gate[e](x_e)) * self.expert_up[e](x_e)  # type: ignore[operator]
            y_e = self.expert_down[e](act)  # type: ignore[operator]
            we = w[rows, sl].unsqueeze(-1).to(y_e.dtype)
            out = out.index_add(0, rows, (y_e * we).to(out.dtype))

        sg_in = _apply_optional_lora(
            self.shared_gate_proj(h_flat), h_flat, lora_bank, "mlp.shared_expert.gate_proj", **lkw
        )
        su_in = _apply_optional_lora(
            self.shared_up_proj(h_flat), h_flat, lora_bank, "mlp.shared_expert.up_proj", **lkw
        )
        sa = F.silu(sg_in) * su_in
        sy = _apply_optional_lora(
            self.shared_down_proj(sa), sa, lora_bank, "mlp.shared_expert.down_proj", **lkw
        )
        sy = _apply_optional_lora(
            sy, h_flat, lora_bank, "mlp.shared_expert.residual", **lkw
        )
        sg = torch.sigmoid(self.shared_gate(h_flat))
        out = out + sg * sy

        return (
            out.reshape(bsz, seq_len, d),
            router_logits.reshape(bsz, seq_len, self.cfg.num_experts),
            idx.detach().reshape(bsz, seq_len, k_eff),
        )

    def forward_layer(
        self,
        x: torch.Tensor,
        *,
        pass_idx: int,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        kv_mode: str,
        pass0_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        gdn_chunk_size: int,
        input_ids: Optional[torch.Tensor] = None,
        lora_p_idx: Optional[int] = None,
        lora_rem_idx: Optional[int] = None,
        lora_max_slot: Optional[int] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        if self.has_ple and input_ids is not None:
            x = self._run_ple(x, input_ids)

        h_attn, inj_attn = _gr_pre(
            x,
            self.cfg.hc_count,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
            self.attn_hc_norm,
            self.attn_hc_down,
            self.attn_hc_up,
            self.attn_hc_inject,
        )
        assert inj_attn is not None
        kv_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self.is_linear:
            a_out = self._run_gdn(
                h_attn,
                lora_bank,
                chunk_size=gdn_chunk_size,
                p_idx=lora_p_idx,
                rem_idx=lora_rem_idx,
                max_slot=lora_max_slot,
            )
        else:
            a_out, kv_out = self._run_qsa(
                h_attn,
                pass_idx=pass_idx,
                lora_bank=lora_bank,
                kv_mode=kv_mode,
                pass0_kv=pass0_kv,
                p_idx=lora_p_idx,
                rem_idx=lora_rem_idx,
                max_slot=lora_max_slot,
            )
        x = _gr_post(x, a_out, inj_attn)

        h_mlp, inj_mlp = _gr_pre(
            x,
            self.cfg.hc_count,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
            self.mlp_hc_norm,
            self.mlp_hc_down,
            self.mlp_hc_up,
            self.mlp_hc_inject,
        )
        assert inj_mlp is not None
        m_out, router_logits, topk_idx = self._run_moe(
            h_mlp,
            top_k=top_k,
            lora_bank=lora_bank,
            p_idx=lora_p_idx,
            rem_idx=lora_rem_idx,
            max_slot=lora_max_slot,
        )
        x = _gr_post(x, m_out, inj_mlp)
        return x, router_logits, topk_idx, kv_out


class TinySyntheticFrozenTrunk(nn.Module):
    """Compact 100%-frozen synthetic ``Qwen3.8-Flash-Next`` trunk for CPU tests & gradchecks.

    Default geometry: ``hidden=64``, ``hc_count=4`` (``hc_hidden=256``), ``12`` layers =
    3 macro-blocks ``[GDN, GDN, GDN, QSA]`` (``core_start=4``, ``core_end=8``), ``16`` routed
    experts with ``top_k=4``, PLE on layer 2 (physical layer 1), differentiable WY GDN backward,
    and all frozen projections routed through ``FrozenEXL3Linear``.
    """

    def __init__(
        self,
        cfg: Optional[LoopConfig] = None,
        *,
        quantize_bits: Optional[int] = 4,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        if cfg is None:
            cfg = self.default_config()
        self.cfg = cfg

        rng_ctx = torch.random.fork_rng(devices=[]) if seed is not None else None
        if rng_ctx is not None:
            rng_ctx.__enter__()
            torch.manual_seed(int(seed))
        try:
            d = cfg.hidden_size
            hc_h = cfg.hc_hidden
            hc_mid = max(16, d // 2)

            self.embed_tokens = nn.Parameter(
                torch.randn(cfg.vocab_size, d, dtype=torch.float32) * 0.15,
                requires_grad=False,
            )
            self.layers = nn.ModuleList(
                [
                    TinySyntheticFrozenLayer(cfg, lid, quantize_bits=quantize_bits)
                    for lid in range(cfg.num_hidden_layers)
                ]
            )
            self.final_mix_norm = nn.Parameter(torch.zeros(hc_h), requires_grad=False)
            self.final_mix_down = FrozenEXL3Linear.from_dense(
                torch.randn(hc_mid, hc_h, dtype=torch.float32) * (0.5 / math.sqrt(hc_h)),
                quantize_bits=quantize_bits,
            )
            self.final_mix_up = FrozenEXL3Linear.from_dense(
                torch.randn(hc_h, hc_mid, dtype=torch.float32) * (0.5 / math.sqrt(hc_mid)),
                quantize_bits=quantize_bits,
            )
            self.lm_head = FrozenEXL3Linear.from_dense(
                torch.randn(cfg.vocab_size, d, dtype=torch.float32) * (0.3 / math.sqrt(d)),
                quantize_bits=quantize_bits,
            )
        finally:
            if rng_ctx is not None:
                rng_ctx.__exit__(None, None, None)

        # Guarantee every trunk parameter is strictly frozen.
        for p in self.parameters():
            p.requires_grad_(False)

        self.prelude_calls: int = 0
        self.core_calls: int = 0
        self.coda_calls: int = 0

    @staticmethod
    def default_config(**overrides: Any) -> LoopConfig:
        """Default tiny config: hidden=64, hc_count=4, 12L = 3x[GDN,GDN,GDN,QSA], 16 experts top_k=4."""
        defaults: Dict[str, Any] = dict(
            num_hidden_layers=12,
            core_start=4,
            core_end=8,
            coda_lora_layers=2,
            hidden_size=64,
            hc_count=4,
            entry_rank=16,
            mixer_rank=16,
            lora_rank=4,
            router_lora_rank=4,
            coda_lora_rank=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_experts=16,
            num_experts_per_tok=4,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            vocab_size=256,
            num_passes=3,
        )
        defaults.update(overrides)
        return LoopConfig.make_tiny(**defaults)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def reset_call_counters(self) -> None:
        self.prelude_calls = 0
        self.core_calls = 0
        self.coda_calls = 0
        for layer in self.layers:
            if isinstance(layer, TinySyntheticFrozenLayer):
                layer.ple_calls = 0

    def total_ple_calls(self) -> int:
        return sum(
            layer.ple_calls
            for layer in self.layers
            if isinstance(layer, TinySyntheticFrozenLayer)
        )

    def embed(self, input_ids: torch.Tensor, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        ids = input_ids.to(device=self.embed_tokens.device, dtype=torch.int64)
        e = F.embedding(ids, self.embed_tokens)
        if dtype is not None and e.dtype != dtype:
            e = e.to(dtype)
        return e.repeat(1, 1, self.cfg.hc_count)

    def get_layer(self, layer_idx: int) -> TinySyntheticFrozenLayer:
        return self.layers[layer_idx]  # type: ignore[return-value]

    def final_hidden(self, x: torch.Tensor) -> torch.Tensor:
        mixed, _ = _gr_pre(
            x,
            self.cfg.hc_count,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
            self.final_mix_norm,
            self.final_mix_down,
            self.final_mix_up,
            inject_lin=None,
        )
        return mixed

    def project_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_hidden(x))


class FnqcalibFrozenLayer:
    """Adapter wrapping one live ``fnqcalib`` EXL3 ``Layer`` / ``Pack`` for layer-streamed training.

    Materializes frozen linears through ``FrozenEXL3Linear`` so no ``grad_W`` is ever computed and
    no BF16 matrices are retained across layers. Uses ``flash_loop.wy_scan.wy_gated_delta_update``
    for differentiable GDN backward.
    """

    def __init__(
        self,
        cfg: LoopConfig,
        layer_idx: int,
        *,
        fnq_layer: Optional[Any] = None,
        exl3_pack: Optional[Any] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        rope_theta: float = 10000000.0,
        partial_rotary_factor: float = 0.25,
        prefix: str = "model.language_model.",
        expert_chunk_size: int = 64,
    ) -> None:
        if fnq_layer is None and exl3_pack is None:
            raise ValueError("Provide either fnq_layer or exl3_pack to FnqcalibFrozenLayer")
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self.is_linear = cfg.layer_is_linear(self.layer_idx)
        self.has_ple = (self.layer_idx + 1) in cfg.ple_layer_ids
        self.fnq_layer = fnq_layer
        self.exl3_pack = exl3_pack
        self.compute_dtype = compute_dtype
        self.rope_theta = float(rope_theta)
        self.rot_dim = int(cfg.head_dim * float(partial_rotary_factor))
        self.prefix = f"{prefix}layers.{self.layer_idx}."
        self.expert_chunk_size = max(1, int(expert_chunk_size))

    def _lin(self, layer_key: str, pack_subpath: str) -> Callable[[torch.Tensor], torch.Tensor]:
        if self.exl3_pack is not None:
            full_key = self.prefix + pack_subpath
            if hasattr(self.exl3_pack, "get_plain"):
                plain_w = self.exl3_pack.get_plain(full_key, dtype=self.compute_dtype)
                if plain_w is not None:
                    return lambda x, _w=plain_w: FrozenLinearFn.apply(x, _w, None)  # type: ignore[return-value]
            return FrozenEXL3Linear.from_fnqcalib_pack(
                self.exl3_pack, full_key, compute_dtype=self.compute_dtype
            )
        assert self.fnq_layer is not None
        return FrozenEXL3Linear.from_fnqcalib_layer(
            self.fnq_layer, layer_key, compute_dtype=self.compute_dtype
        )

    def _tensor(self, layer_key: str, pack_subpath: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.fnq_layer is not None and layer_key in self.fnq_layer.t:
            return self.fnq_layer.t[layer_key].detach()
        assert self.exl3_pack is not None
        w = self.exl3_pack.linear(self.prefix + pack_subpath, dtype=dtype).detach()
        if layer_key in ("conv", "ple_conv") and w.ndim == 3:
            w = w[:, 0, :]
        return w

    def _expert_linears(self, e: int) -> Tuple[FrozenEXL3Linear, FrozenEXL3Linear, FrozenEXL3Linear]:
        if self.exl3_pack is not None:
            base = f"{self.prefix}mlp.experts.{e}."
            return (
                FrozenEXL3Linear.from_fnqcalib_pack(self.exl3_pack, base + "gate_proj", compute_dtype=self.compute_dtype),
                FrozenEXL3Linear.from_fnqcalib_pack(self.exl3_pack, base + "up_proj", compute_dtype=self.compute_dtype),
                FrozenEXL3Linear.from_fnqcalib_pack(self.exl3_pack, base + "down_proj", compute_dtype=self.compute_dtype),
            )
        assert self.fnq_layer is not None
        return (
            FrozenEXL3Linear.from_dequant_fn(lambda e=e: self.fnq_layer.expert(e)[0], compute_dtype=self.compute_dtype),
            FrozenEXL3Linear.from_dequant_fn(lambda e=e: self.fnq_layer.expert(e)[1], compute_dtype=self.compute_dtype),
            FrozenEXL3Linear.from_dequant_fn(lambda e=e: self.fnq_layer.expert(e)[2], compute_dtype=self.compute_dtype),
        )

    def forward_layer(
        self,
        x: torch.Tensor,
        *,
        pass_idx: int,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        kv_mode: str,
        pass0_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        gdn_chunk_size: int,
        input_ids: Optional[torch.Tensor] = None,
        lora_p_idx: Optional[int] = None,
        lora_rem_idx: Optional[int] = None,
        lora_max_slot: Optional[int] = None,
        gdn_checkpoint: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[Tuple[torch.Tensor, torch.Tensor]],
    ]:
        del input_ids  # PLE runs strictly in prelude (captured via PreludeCacheShard or fnqcalib prelude)
        bsz, seq_len, _ = x.shape
        d = self.cfg.hidden_size
        lkw = dict(p_idx=lora_p_idx, rem_idx=lora_rem_idx, max_slot=lora_max_slot)

        h_attn, inj_attn = _gr_pre(
            x,
            self.cfg.hc_count,
            d,
            self.cfg.rms_norm_eps,
            self._tensor("attn_hc_norm", "attn_hyper_connection.hc_norm", torch.float32),
            self._lin("attn_hc_down", "attn_hyper_connection.input_mix_weight_down"),
            self._lin("attn_hc_up", "attn_hyper_connection.input_mix_weight_up"),
            self._lin("attn_hc_inject", "attn_hyper_connection.block_inject_weight"),
        )
        assert inj_attn is not None
        kv_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        if self.is_linear:
            hk, hv = self.cfg.linear_num_key_heads, self.cfg.linear_num_value_heads
            dk, dv = self.cfg.linear_key_head_dim, self.cfg.linear_value_head_dim
            mixed = _apply_optional_lora(
                self._lin("in_proj_qkv", "linear_attn.in_proj_qkv")(h_attn),
                h_attn,
                lora_bank,
                "linear_attn.in_proj_qkv",
                **lkw,
            )
            z = _apply_optional_lora(
                self._lin("in_proj_z", "linear_attn.in_proj_z")(h_attn),
                h_attn,
                lora_bank,
                "linear_attn.in_proj_z",
                **lkw,
            )
            b = _apply_optional_lora(
                self._lin("in_proj_b", "linear_attn.in_proj_b")(h_attn),
                h_attn,
                lora_bank,
                "linear_attn.in_proj_b",
                **lkw,
            )
            a = _apply_optional_lora(
                self._lin("in_proj_a", "linear_attn.in_proj_a")(h_attn),
                h_attn,
                lora_bank,
                "linear_attn.in_proj_a",
                **lkw,
            )
            conv_w = self._tensor("conv", "linear_attn.conv1d", h_attn.dtype)
            m = F.silu(causal_conv1d(mixed, conv_w)).to(h_attn.dtype)
            q, k, v = m.split([hk * dk, hk * dk, hv * dv], dim=-1)
            q_r = q.reshape(bsz, seq_len, hk, dk)
            k_r = k.reshape(bsz, seq_len, hk, dk)
            v_r = v.reshape(bsz, seq_len, hv, dv)
            a_log_t = self._tensor("A_log", "linear_attn.A_log", torch.float32).to(h_attn.device)
            dt_bias_t = self._tensor("dt_bias", "linear_attn.dt_bias", h_attn.dtype).to(h_attn.device)
            if gdn_checkpoint and torch.is_grad_enabled() and (
                q_r.requires_grad or k_r.requires_grad or v_r.requires_grad or a.requires_grad or b.requires_grad
            ):
                o = _torch_checkpoint(
                    lambda _q, _k, _v, _a, _b: wy_gated_delta_update(
                        _q, _k, _v, _a, _b, a_log_t, dt_bias_t, chunk_size=gdn_chunk_size
                    )[0],
                    q_r,
                    k_r,
                    v_r,
                    a,
                    b,
                    use_reentrant=False,
                )
            else:
                o, _ = wy_gated_delta_update(
                    q_r,
                    k_r,
                    v_r,
                    a,
                    b,
                    a_log_t,
                    dt_bias_t,
                    chunk_size=gdn_chunk_size,
                )
            gdn_nw = self._tensor("gdn_norm", "linear_attn.norm", h_attn.dtype)
            o_norm = gated_norm(
                o.reshape(-1, dv), z.reshape(-1, dv), gdn_nw, self.cfg.rms_norm_eps
            ).reshape(bsz, seq_len, hv * dv)
            a_out = _apply_optional_lora(
                self._lin("out_proj", "linear_attn.out_proj")(o_norm),
                o_norm,
                lora_bank,
                "linear_attn.out_proj",
                **lkw,
            )
        else:
            h_q, h_kv, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
            qg = _apply_optional_lora(
                self._lin("q_proj", "self_attn.q_proj")(h_attn),
                h_attn,
                lora_bank,
                "self_attn.q_proj",
                **lkw,
            ).view(bsz, seq_len, h_q, 2 * hd)
            q_raw, gate = qg[..., :hd], qg[..., hd:].reshape(bsz, seq_len, h_q * hd)
            q = rmsnorm1p(
                q_raw,
                self._tensor("q_norm", "self_attn.q_norm", torch.float32),
                self.cfg.rms_norm_eps,
            )
            cos, sin = build_partial_rope(
                seq_len, self.rot_dim, self.rope_theta, h_attn.device, h_attn.dtype
            )
            qs = apply_partial_rope(q.transpose(1, 2), cos, sin)

            if (pass_idx >= 1) and (kv_mode == "shared_prefix") and (pass0_kv is not None):
                ks = pass0_kv[0].to(device=h_attn.device, dtype=h_attn.dtype)
                vs = pass0_kv[1].to(device=h_attn.device, dtype=h_attn.dtype)
            else:
                k_raw = _apply_optional_lora(
                    self._lin("k_proj", "self_attn.k_proj")(h_attn),
                    h_attn,
                    lora_bank,
                    "self_attn.k_proj",
                    **lkw,
                ).view(bsz, seq_len, h_kv, hd)
                k = rmsnorm1p(
                    k_raw,
                    self._tensor("k_norm", "self_attn.k_norm", torch.float32),
                    self.cfg.rms_norm_eps,
                )
                v = _apply_optional_lora(
                    self._lin("v_proj", "self_attn.v_proj")(h_attn),
                    h_attn,
                    lora_bank,
                    "self_attn.v_proj",
                    **lkw,
                ).view(bsz, seq_len, h_kv, hd)
                ks = apply_partial_rope(k.transpose(1, 2), cos, sin)
                vs = v.transpose(1, 2)
                if pass_idx == 0:
                    kv_out = (ks.detach(), vs.detach())

            rep = h_q // h_kv
            ks_rep = ks.repeat_interleave(rep, dim=1) if rep > 1 else ks
            vs_rep = vs.repeat_interleave(rep, dim=1) if rep > 1 else vs
            attn_o = F.scaled_dot_product_attention(
                qs, ks_rep, vs_rep, is_causal=True, scale=hd ** -0.5
            )
            o_gated = attn_o.transpose(1, 2).reshape(bsz, seq_len, h_q * hd) * torch.sigmoid(gate)
            a_out = _apply_optional_lora(
                self._lin("o_proj", "self_attn.o_proj")(o_gated),
                o_gated,
                lora_bank,
                "self_attn.o_proj",
                **lkw,
            )

        x = _gr_post(x, a_out, inj_attn)

        h_mlp, inj_mlp = _gr_pre(
            x,
            self.cfg.hc_count,
            d,
            self.cfg.rms_norm_eps,
            self._tensor("mlp_hc_norm", "mlp_hyper_connection.hc_norm", torch.float32),
            self._lin("mlp_hc_down", "mlp_hyper_connection.input_mix_weight_down"),
            self._lin("mlp_hc_up", "mlp_hyper_connection.input_mix_weight_up"),
            self._lin("mlp_hc_inject", "mlp_hyper_connection.block_inject_weight"),
        )
        assert inj_mlp is not None
        n_tok = bsz * seq_len
        h_flat = h_mlp.reshape(n_tok, d)
        router_logits = _apply_optional_lora(
            self._lin("router", "mlp.gate")(h_flat), h_flat, lora_bank, "mlp.gate", **lkw
        )
        probs = torch.softmax(router_logits.float(), dim=-1)
        k_eff = max(1, min(int(top_k), self.cfg.num_experts))
        top = torch.topk(probs, k_eff, dim=-1)
        idx = top.indices
        w = top.values / top.values.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        sf_out: Optional[torch.Tensor] = None
        if (
            not torch.is_grad_enabled()
            and not h_flat.requires_grad
            and self.exl3_pack is not None
            and hasattr(self.exl3_pack, "forward_experts_nograd")
            and callable(self.exl3_pack.forward_experts_nograd)
        ):
            sf_out = self.exl3_pack.forward_experts_nograd(self.layer_idx, h_flat, idx, w)

        if sf_out is not None:
            out = sf_out
        else:
            out = torch.zeros_like(h_flat)
            flat_idx = idx.reshape(-1)
            order = torch.argsort(flat_idx, stable=True)
            tok = order // k_eff
            slot = order % k_eff
            if (
                self.exl3_pack is not None
                and hasattr(self.exl3_pack, "dequant_experts_batched")
                and callable(self.exl3_pack.dequant_experts_batched)
            ):
                sorted_e = flat_idx[order]
                uniq_e, uniq_counts = torch.unique_consecutive(sorted_e, return_counts=True)
                uniq_counts_list = uniq_counts.tolist()
                n_uniq = len(uniq_counts_list)
                chunk_sz = max(1, int(self.expert_chunk_size))
                row_off = 0
                pk = self.exl3_pack
                lid = self.layer_idx
                dt_comp = self.compute_dtype
                for c0 in range(0, n_uniq, chunk_sz):
                    c_ids = uniq_e[c0 : c0 + chunk_sz]
                    c_counts = tuple(int(v) for v in uniq_counts_list[c0 : c0 + chunk_sz])
                    m_chunk = sum(c_counts)
                    c_rows = tok[row_off : row_off + m_chunk]
                    c_slots = slot[row_off : row_off + m_chunk]
                    row_off += m_chunk

                    x_chunk = h_flat[c_rows]

                    def _deq_chunk(
                        part: str,
                        transpose_out: bool = True,
                        _ids=c_ids,
                        _lid=lid,
                        _pk=pk,
                        _dt=dt_comp,
                        _cs=chunk_sz,
                    ) -> torch.Tensor:
                        try:
                            return _pk.dequant_experts_batched(
                                _lid,
                                part,
                                _ids,
                                _dt,
                                chunk=_cs,
                                transpose_out=transpose_out,
                            )
                        except TypeError:
                            w_t = _pk.dequant_experts_batched(_lid, part, _ids, _dt, chunk=_cs)
                            return w_t if transpose_out else w_t.transpose(-1, -2)

                    _deq_chunk.supports_layout = True  # type: ignore[attr-defined]
                    y_chunk = FrozenBatchedExpertFn.apply(x_chunk, c_counts, _deq_chunk)
                    we = w[c_rows, c_slots].unsqueeze(-1).to(y_chunk.dtype)
                    out = out.index_add(0, c_rows, (y_chunk * we).to(out.dtype))
            else:
                counts = torch.bincount(flat_idx, minlength=self.cfg.num_experts).tolist()
                s0 = 0
                for e, cnt in enumerate(counts):
                    if cnt == 0:
                        continue
                    rows = tok[s0 : s0 + cnt]
                    sl = slot[s0 : s0 + cnt]
                    s0 += cnt
                    x_e = h_flat[rows]
                    glin, ulin, dlin = self._expert_linears(e)
                    y_e = dlin(F.silu(glin(x_e)) * ulin(x_e))
                    we = w[rows, sl].unsqueeze(-1).to(y_e.dtype)
                    out = out.index_add(0, rows, (y_e * we).to(out.dtype))

        sg_in = _apply_optional_lora(
            self._lin("shared_gate_proj", "mlp.shared_expert.gate_proj")(h_flat),
            h_flat,
            lora_bank,
            "mlp.shared_expert.gate_proj",
            **lkw,
        )
        su_in = _apply_optional_lora(
            self._lin("shared_up_proj", "mlp.shared_expert.up_proj")(h_flat),
            h_flat,
            lora_bank,
            "mlp.shared_expert.up_proj",
            **lkw,
        )
        sa = F.silu(sg_in) * su_in
        sy = _apply_optional_lora(
            self._lin("shared_down_proj", "mlp.shared_expert.down_proj")(sa),
            sa,
            lora_bank,
            "mlp.shared_expert.down_proj",
            **lkw,
        )
        sy = _apply_optional_lora(
            sy,
            h_flat,
            lora_bank,
            "mlp.shared_expert.residual",
            **lkw,
        )
        sg = torch.sigmoid(self._lin("shared_gate", "mlp.shared_expert_gate")(h_flat))
        out = (out + sg * sy).reshape(bsz, seq_len, d)

        x = _gr_post(x, out, inj_mlp)
        return (
            x,
            router_logits.reshape(bsz, seq_len, self.cfg.num_experts),
            idx.detach().reshape(bsz, seq_len, k_eff),
            kv_out,
        )


class FnqcalibFrozenTrunk:
    """Layer-streamed frozen trunk adapter wrapping live ``fnqcalib`` EXL3 layer lists or ``Pack``."""

    def __init__(
        self,
        cfg: LoopConfig,
        *,
        layers: Optional[Sequence[Any]] = None,
        exl3_pack: Optional[Any] = None,
        head: Optional[Any] = None,
        embed_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        prefix: str = "model.language_model.",
        expert_chunk_size: int = 64,
    ) -> None:
        if layers is None and exl3_pack is None:
            raise ValueError("Provide either layers or exl3_pack to FnqcalibFrozenTrunk")
        self.cfg = cfg
        self.exl3_pack = exl3_pack
        self.head = head
        self._embed_fn = embed_fn
        self.compute_dtype = compute_dtype
        self.prefix = prefix
        self.expert_chunk_size = max(1, int(expert_chunk_size))
        self._layers: List[FnqcalibFrozenLayer] = []
        if layers is not None:
            if len(layers) != cfg.num_hidden_layers:
                raise ValueError(
                    f"layers length ({len(layers)}) != num_hidden_layers ({cfg.num_hidden_layers})"
                )
            for lid, raw in enumerate(layers):
                if isinstance(raw, FnqcalibFrozenLayer):
                    self._layers.append(raw)
                else:
                    self._layers.append(
                        FnqcalibFrozenLayer(
                            cfg,
                            lid,
                            fnq_layer=raw,
                            compute_dtype=compute_dtype,
                            prefix=prefix,
                            expert_chunk_size=self.expert_chunk_size,
                        )
                    )
        else:
            for lid in range(cfg.num_hidden_layers):
                self._layers.append(
                    FnqcalibFrozenLayer(
                        cfg,
                        lid,
                        exl3_pack=exl3_pack,
                        compute_dtype=compute_dtype,
                        prefix=prefix,
                        expert_chunk_size=self.expert_chunk_size,
                    )
                )

    @property
    def num_layers(self) -> int:
        return len(self._layers)

    def get_layer(self, layer_idx: int) -> FnqcalibFrozenLayer:
        return self._layers[layer_idx]

    def embed(self, input_ids: torch.Tensor, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        dt = dtype or self.compute_dtype
        if self._embed_fn is not None:
            e = self._embed_fn(input_ids).to(dt)
        elif self.head is not None and hasattr(self.head, "embed"):
            e = self.head.embed(input_ids, dtype=dt)
        elif self.exl3_pack is not None and hasattr(self.exl3_pack, "read_rows"):
            e = self.exl3_pack.read_rows(
                self.prefix + "embed_tokens.weight", input_ids
            ).to(device=self.exl3_pack.device, dtype=dt)
        elif self.exl3_pack is not None:
            e = self.exl3_pack.ck.rows(
                self.prefix + "embed_tokens.weight", input_ids.flatten().cpu()
            ).view(*input_ids.shape, -1).to(device=self.exl3_pack.device, dtype=dt)
        else:
            raise RuntimeError("No embed_fn, head.embed, or exl3_pack available for embedding lookup")
        return e.repeat(1, 1, self.cfg.hc_count)

    def final_hidden(self, x: torch.Tensor) -> torch.Tensor:
        if self.head is not None and hasattr(self.head, "t"):
            mix_norm = self.head.t["mix_norm"].detach()
            mix_down: Any = FrozenEXL3Linear.from_dequant_fn(
                lambda: self.head.t["mix_down"], compute_dtype=self.compute_dtype
            )
            mix_up: Any = FrozenEXL3Linear.from_dequant_fn(
                lambda: self.head.t["mix_up"], compute_dtype=self.compute_dtype
            )
        elif self.exl3_pack is not None:
            q = self.prefix + "hyper_connection_mixer."
            mix_norm = self.exl3_pack.linear(q + "hc_norm", dtype=torch.float32).detach()
            plain_d = (
                self.exl3_pack.get_plain(q + "input_mix_weight_down", dtype=self.compute_dtype)
                if hasattr(self.exl3_pack, "get_plain")
                else None
            )
            plain_u = (
                self.exl3_pack.get_plain(q + "input_mix_weight_up", dtype=self.compute_dtype)
                if hasattr(self.exl3_pack, "get_plain")
                else None
            )
            mix_down = (
                (lambda t, _w=plain_d: FrozenLinearFn.apply(t, _w, None))
                if plain_d is not None
                else FrozenEXL3Linear.from_fnqcalib_pack(
                    self.exl3_pack, q + "input_mix_weight_down", compute_dtype=self.compute_dtype
                )
            )
            mix_up = (
                (lambda t, _w=plain_u: FrozenLinearFn.apply(t, _w, None))
                if plain_u is not None
                else FrozenEXL3Linear.from_fnqcalib_pack(
                    self.exl3_pack, q + "input_mix_weight_up", compute_dtype=self.compute_dtype
                )
            )
        else:
            raise RuntimeError("No head or exl3_pack available for final_hidden")
        mixed, _ = _gr_pre(
            x,
            self.cfg.hc_count,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
            mix_norm,
            mix_down,
            mix_up,
            inject_lin=None,
        )
        return mixed

    def project_logits(self, x: torch.Tensor) -> torch.Tensor:
        hfin = self.final_hidden(x)
        if self.head is not None and getattr(self.head, "lm_head", None) is not None:
            lm: Any = FrozenEXL3Linear.from_dequant_fn(
                lambda: self.head.lm_head, compute_dtype=self.compute_dtype
            )
            return lm(hfin)
        if self.exl3_pack is not None:
            if hasattr(self.exl3_pack, "get_plain"):
                plain_lm = self.exl3_pack.get_plain("lm_head", dtype=self.compute_dtype)
                if plain_lm is not None:
                    return FrozenLinearFn.apply(hfin, plain_lm, None)  # type: ignore[return-value]
            lm = FrozenEXL3Linear.from_fnqcalib_pack(
                self.exl3_pack, "lm_head", compute_dtype=self.compute_dtype
            )
            return lm(hfin)
        raise RuntimeError("No head.lm_head or exl3_pack available for project_logits")


# =============================================================================
# 5. Window-Resumable Atomic Checkpointing (60-min GB10 Window Discipline)
# =============================================================================


@dataclass
class WindowBudget:
    """Tracks elapsed wall-clock budget for 60-minute GB10 GPU windows (``rc=3`` pause contract)."""

    max_minutes: float = 52.0
    safety_margin_seconds: float = 60.0
    start_time: float = field(default_factory=time.monotonic)
    last_step_seconds: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.start_time

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_minutes * 60.0 - self.elapsed_seconds)

    def note_step(self, step_seconds: float) -> None:
        self.last_step_seconds = max(0.0, float(step_seconds))

    def should_pause(self, est_next_step_seconds: Optional[float] = None) -> bool:
        est = self.last_step_seconds if est_next_step_seconds is None else float(est_next_step_seconds)
        return (self.elapsed_seconds + est + self.safety_margin_seconds) >= (self.max_minutes * 60.0)


def _resolve_state_dir(path: Union[str, Path]) -> Tuple[Path, Path, Path, Path]:
    base = Path(path)
    if base.suffix in (".safetensors", ".pt", ".json"):
        base = base.with_suffix("")
    adapter_sf = base / "adapter.safetensors"
    trainer_pt = base / "trainer_state.pt"
    state_json = base / "state.json"
    return base, adapter_sf, trainer_pt, state_json


def _move_optimizer_state(
    optimizer: torch.optim.Optimizer, device: Union[str, torch.device]
) -> None:
    target = torch.device(device)
    for st in optimizer.state.values():
        for k, v in list(st.items()):
            if isinstance(v, torch.Tensor):
                st[k] = v.to(device=target)


def save_training_state(
    path: Union[str, Path],
    adapter: FlashLoopAdapter,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    metadata: Optional[Mapping[str, Any]] = None,
    *,
    scheduler: Optional[Any] = None,
    save_rng_state: bool = True,
    adapter_dtype: Optional[torch.dtype] = None,
) -> Path:
    """Atomically save adapter (via ``flash_loop.checkpoint.save_adapter``), optimizer, step, and metadata.

    Every file is written to a temporary sibling and promoted with ``os.replace`` so a 60-minute
    GB10 GPU window timeout or pause can never corrupt an existing checkpoint.
    """
    state_dir, adapter_sf, trainer_pt, state_json = _resolve_state_dir(path)
    state_dir.mkdir(parents=True, exist_ok=True)

    meta_dict = dict(metadata) if metadata else {}
    meta_dict["step"] = int(step)

    # 1. Atomic canonical adapter save (.safetensors + .json) via temp staging
    tmp_adapter = state_dir / "_tmp_adapter.safetensors"
    tmp_adapter_json = tmp_adapter.with_suffix(".json")
    save_adapter(
        adapter,
        tmp_adapter,
        extra_meta=meta_dict,
        dtype=adapter_dtype,
        check_finite=True,
    )
    os.replace(tmp_adapter, adapter_sf)
    if tmp_adapter_json.exists():
        os.replace(tmp_adapter_json, adapter_sf.with_suffix(".json"))

    # 2. Atomic optimizer / scheduler / RNG trainer state save
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "step": int(step),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metadata": meta_dict,
    }
    if save_rng_state:
        payload["cpu_rng_state"] = torch.get_rng_state()
        if torch.cuda.is_available():
            payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    tmp_pt = trainer_pt.with_name(trainer_pt.name + ".tmp")
    torch.save(payload, str(tmp_pt))
    os.replace(tmp_pt, trainer_pt)

    # 3. Atomic top-level state manifest (commit point)
    manifest = {
        "schema_version": 1,
        "step": int(step),
        "geometry_id": adapter.cfg.geometry_id,
        "adapter_file": adapter_sf.name,
        "trainer_state_file": trainer_pt.name,
        "metadata": meta_dict,
    }
    _atomic_write_json(state_json, manifest)
    return state_dir


def load_training_state(
    path: Union[str, Path],
    adapter: FlashLoopAdapter,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    scheduler: Optional[Any] = None,
    device: Union[str, torch.device] = "cpu",
    strict: bool = True,
    restore_rng_state: bool = True,
) -> Dict[str, Any]:
    """Restore adapter (via ``flash_loop.checkpoint.load_adapter``), optimizer, step, and metadata."""
    state_dir, adapter_sf, trainer_pt, state_json = _resolve_state_dir(path)
    if not adapter_sf.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found in training state dir: {adapter_sf}")
    if not trainer_pt.exists():
        raise FileNotFoundError(f"Trainer state file not found: {trainer_pt}")

    cfg, _tensors, adapter_info = load_adapter(
        adapter_sf, adapter=adapter, strict=strict, device=device, check_finite=True
    )

    try:
        payload = torch.load(str(trainer_pt), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(trainer_pt), map_location="cpu")

    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        _move_optimizer_state(optimizer, device)

    if scheduler is not None and payload.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(payload["scheduler_state_dict"])

    if restore_rng_state:
        cpu_rng = payload.get("cpu_rng_state")
        if isinstance(cpu_rng, torch.Tensor):
            torch.set_rng_state(cpu_rng)
        cuda_rng = payload.get("cuda_rng_state_all")
        if cuda_rng is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_rng)

    manifest: Dict[str, Any] = {}
    if state_json.exists():
        with open(state_json, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    step = int(payload.get("step", manifest.get("step", 0)))
    metadata = dict(payload.get("metadata") or manifest.get("metadata") or {})
    return {
        "step": step,
        "config": cfg,
        "metadata": metadata,
        "adapter_info": adapter_info,
        "state_dir": str(state_dir),
    }


# =============================================================================
# 6. FlashLoopTrainingRunner (Layer-Streamed Checkpointed T-Pass Core + Coda)
# =============================================================================


@dataclass
class RunnerForwardOutput:
    """Structured output of ``FlashLoopTrainingRunner.forward``."""

    hidden: torch.Tensor
    logits: Optional[torch.Tensor]
    anchor: torch.Tensor
    core_outs: List[torch.Tensor]
    passes_run: int
    top_k_per_pass: List[int]
    router_overlap: RouterOverlapMetrics
    route_hinge_loss: Optional[torch.Tensor] = None
    router_topk_by_pass: Dict[Tuple[int, int], torch.Tensor] = field(default_factory=dict)
    pass0_kv_reused_layers: int = 0
    prelude_skipped: bool = False
    loop_router_logits: Optional[List[torch.Tensor]] = None
    ref_router_logits: Optional[List[torch.Tensor]] = None


@dataclass
class RunnerStepResult:
    """Step result returned by ``FlashLoopTrainingRunner.forward_step`` for ``train_sft_gb10``."""

    loop_logits: torch.Tensor
    ref_logits: Optional[torch.Tensor] = None
    loop_router_logits: Optional[List[torch.Tensor]] = None
    ref_router_logits: Optional[List[torch.Tensor]] = None
    route_hinge_loss: Optional[torch.Tensor] = None
    mtp_aux: Optional[torch.Tensor] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)


class FlashLoopTrainingRunner:
    """Layer-streamed frozen-EXL3 training runner for Looped Qwen3.8-Flash-Next.

    Supports:
      * Geometry Docket ``G0..G3`` (any ``LoopConfig`` aligned to ``full_attention_interval``)
      * Radical flags ``R1`` (``kv_mode="shared_prefix"`` + ``loop_span="think_only"``) and
        ``R2`` (``k_loop`` on extra passes ``p >= 1``, full ``num_experts_per_tok`` on ``T=1``/``p=0``)
      * ``no_grad`` prelude execution OR pre-captured ``PreludeCacheShard`` (keeping 39 GB PLE off GPU)
      * RAM/VRAM-resident ``ResidentEXL3Pack`` (zero NVMe reads per step) OR streamed ``fnqcalib`` pack
      * Activation-checkpointed ``T``-pass core + coda with ``FrozenEXL3Linear`` (zero ``grad_W``)
      * Pass-to-pass ``RouterOverlapMetrics`` and optional DREAM-MoE/HEAL ``route_margin_hinge``
    """

    def __init__(
        self,
        cfg: LoopConfig,
        adapter: Optional[FlashLoopAdapter] = None,
        trunk: Optional[Union[TinySyntheticFrozenTrunk, FnqcalibFrozenTrunk, Any]] = None,
        *,
        model_dir: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        compute_dtype: torch.dtype = torch.bfloat16,
        activation_checkpointing: bool = True,
        checkpoint_mode: Optional[str] = None,
        gdn_chunk_size: int = 64,
        route_margin_layers: Optional[Sequence[int]] = None,
        route_margin: float = 0.25,
        resident_exl3: bool = True,
        resident_layer_start: Optional[int] = None,
        expert_chunk_size: Optional[int] = None,
        cache_dense_dtype: Optional[torch.dtype] = None,
        prelude_extractor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        allow_ple_skip: bool = False,
    ) -> None:
        if adapter is None:
            adapter = FlashLoopAdapter(cfg)
            if device is not None:
                adapter = adapter.to(device)
        if adapter.cfg != cfg:
            # Allow logically identical configs created separately; check critical dims/spans.
            if (
                adapter.cfg.hidden_size != cfg.hidden_size
                or adapter.cfg.hc_count != cfg.hc_count
                or adapter.cfg.core_start != cfg.core_start
                or adapter.cfg.core_end != cfg.core_end
                or adapter.cfg.num_hidden_layers != cfg.num_hidden_layers
            ):
                raise ValueError("adapter.cfg geometry does not match runner cfg")
        dev_obj = torch.device(device) if device is not None else torch.device("cpu")
        eff_chunk_size = (
            int(expert_chunk_size)
            if expert_chunk_size is not None
            else (512 if dev_obj.type == "cuda" else 64)
        )
        eff_dense_cache = (
            cache_dense_dtype
            if cache_dense_dtype is not None
            else (compute_dtype if (dev_obj.type == "cuda" and resident_exl3) else None)
        )
        if trunk is None:
            if model_dir is not None:
                dev_str = str(dev_obj)
                if resident_exl3:
                    l_start = (
                        int(cfg.core_start)
                        if resident_layer_start is None
                        else int(resident_layer_start)
                    )
                    pk: Any = ResidentEXL3Pack(
                        model_dir,
                        device=dev_str,
                        layer_start=l_start,
                        layer_end=cfg.num_hidden_layers,
                        load_head=True,
                        cache_dense_dtype=eff_dense_cache,
                    )
                else:
                    from fnqcalib import exl3 as _fnq_exl3  # type: ignore[import-not-found]

                    pk = _fnq_exl3.Pack(model_dir, device=dev_str)
                trunk = FnqcalibFrozenTrunk(
                    cfg,
                    exl3_pack=pk,
                    compute_dtype=compute_dtype,
                    expert_chunk_size=eff_chunk_size,
                )
            else:
                trunk = TinySyntheticFrozenTrunk(cfg)
                if device is not None:
                    trunk = trunk.to(device)
        self.cfg = cfg
        self.adapter = adapter
        self.trunk = trunk
        self.resident_exl3 = bool(resident_exl3)
        if checkpoint_mode is not None:
            cm = str(checkpoint_mode).strip().lower()
            if cm not in ("auto", "none", "gdn", "layer"):
                raise ValueError(
                    f"checkpoint_mode must be 'auto', 'none', 'gdn', or 'layer', got {checkpoint_mode!r}"
                )
            self.checkpoint_mode: str = cm
            self.activation_checkpointing = cm == "layer"
        else:
            self.activation_checkpointing = bool(activation_checkpointing)
            self.checkpoint_mode = "layer" if self.activation_checkpointing else "none"
        self.gdn_chunk_size = int(gdn_chunk_size)
        self.prelude_extractor = prelude_extractor
        self.allow_ple_skip = bool(allow_ple_skip)
        self.route_margin = float(route_margin)
        self.route_margin_layers: frozenset[int] = (
            frozenset(int(i) for i in route_margin_layers)
            if route_margin_layers is not None
            else frozenset(range(cfg.core_start, cfg.core_end))
        )

    def _get_layer(self, layer_idx: int) -> Any:
        if hasattr(self.trunk, "get_layer"):
            return self.trunk.get_layer(layer_idx)
        return self.trunk[layer_idx]

    @torch.no_grad()
    def run_prelude(
        self,
        input_ids: torch.Tensor,
        *,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """Run frozen embedding + prelude layers ``0 .. core_start - 1`` strictly under ``no_grad``.

        When ``self.prelude_extractor`` is supplied (e.g. routed through SparkFold ``forward.py``
        with exact Layer-2 PLE), delegates directly to it. Refuses to silently run a real EXL3
        ``FnqcalibFrozenTrunk`` past ``ple_layer_ids`` without PLE unless ``allow_ple_skip=True``.
        """
        if hasattr(self.trunk, "prelude_calls"):
            self.trunk.prelude_calls += 1
        if self.prelude_extractor is not None:
            h_ext = self.prelude_extractor(input_ids)
            if dtype is not None and h_ext.dtype != dtype:
                h_ext = h_ext.to(dtype=dtype)
            return h_ext.detach()
        if (
            isinstance(self.trunk, FnqcalibFrozenTrunk)
            and self.trunk.exl3_pack is not None
            and bool(self.cfg.ple_layer_ids)
            and not self.allow_ple_skip
        ):
            raise RuntimeError(
                f"Refusing silent Layer-{self.cfg.ple_layer_ids} PLE skip in FnqcalibFrozenTrunk.run_prelude()! "
                "FnqcalibFrozenLayer drops the 36.36 GiB PLE table (`del input_ids`). Pass exact SparkFold-captured "
                "`h_prelude` (via PreludeCacheShard / --prelude-cache) or a SparkFold `prelude_extractor`, "
                "or explicitly pass `allow_ple_skip=True` for diagnostics."
            )
        h = self.trunk.embed(input_ids, dtype=dtype)
        for lid in range(0, self.cfg.core_start):
            layer = self._get_layer(lid)
            h, _rlog, _topk, _kv = layer.forward_layer(
                h,
                pass_idx=0,
                top_k=self.cfg.num_experts_per_tok,
                lora_bank=None,
                kv_mode="full_pass",
                pass0_kv=None,
                gdn_chunk_size=self.gdn_chunk_size,
                input_ids=input_ids,
            )
        return h.detach()

    @torch.no_grad()
    def capture_prelude_shard(
        self,
        path: Union[str, Path],
        input_ids: torch.Tensor,
        *,
        think_mask: Optional[torch.Tensor] = None,
        teacher_topk: int = 0,
        labels: Optional[torch.Tensor] = None,
        ce_mask: Optional[torch.Tensor] = None,
        close_id: Optional[int] = None,
        capture_close_logprob: Optional[bool] = None,
        loss_mask: Optional[torch.Tensor] = None,
        h_dtype: Optional[torch.dtype] = torch.bfloat16,
        extra_meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Capture frozen prelude ``h_{core_start - 1}`` (and optional ``T=1`` teacher stats) to disk."""
        h_prelude = self.run_prelude(input_ids)
        tk_ids: Optional[torch.Tensor] = None
        tk_lp: Optional[torch.Tensor] = None
        t_close_lp: Optional[torch.Tensor] = None

        want_close = (
            (close_id is not None)
            if capture_close_logprob is None
            else bool(capture_close_logprob)
        )
        if int(teacher_topk) > 0 or want_close:
            was_training = self.adapter.training
            self.adapter.eval()
            try:
                out_t1 = self.forward(
                    h_prelude=h_prelude,
                    think_mask=think_mask,
                    num_passes=1,
                    return_logits=True,
                    track_router_overlap=False,
                    compute_route_hinge=False,
                )
            finally:
                if was_training:
                    self.adapter.train()
            assert out_t1.logits is not None
            logits_f = out_t1.logits.float()
            vocab_sz = int(logits_f.shape[-1])
            if int(teacher_topk) > 0:
                lp = F.log_softmax(logits_f, dim=-1)
                k_cap = min(int(teacher_topk), vocab_sz)
                vals, inds = torch.topk(lp, k_cap, dim=-1)
                tk_ids = inds
                tk_lp = vals
            if want_close:
                cid = THINK_CLOSE_ID if close_id is None else int(close_id)
                if not (0 <= cid < vocab_sz):
                    raise ValueError(
                        f"close_id={cid} out of range for vocab_size={vocab_sz}"
                    )
                t_close_lp = logits_f[..., cid] - torch.logsumexp(logits_f, dim=-1)

        return PreludeCacheShard.write(
            path,
            h_prelude=h_prelude,
            input_ids=input_ids,
            think_mask=think_mask,
            teacher_topk_ids=tk_ids,
            teacher_topk_logprobs=tk_lp,
            teacher_close_logprob=t_close_lp,
            labels=labels,
            ce_mask=ce_mask,
            loss_mask=loss_mask,
            core_start=self.cfg.core_start,
            hc_count=self.cfg.hc_count,
            h_dtype=h_dtype,
            extra_meta=extra_meta,
        )

    def _effective_checkpoint_mode(self, seq_len: int) -> str:
        cm = getattr(self, "checkpoint_mode", "layer" if self.activation_checkpointing else "none")
        if cm == "auto":
            return "none" if int(seq_len) <= 1024 else "gdn"
        return cm

    def _run_layer_maybe_ckpt(
        self,
        layer: Any,
        x: torch.Tensor,
        *,
        pass_idx: int,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        kv_mode: str,
        pass0_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
        step_idx: Optional[int],
        m_prev: Optional[torch.Tensor],
        num_passes: int,
        apply_mixer: bool,
        lora_p_idx: Optional[int] = None,
        lora_rem_idx: Optional[int] = None,
        lora_max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Execute optional cross-pass mixer + frozen layer with optional activation checkpointing."""
        eff_mode = self._effective_checkpoint_mode(int(x.shape[1]))
        use_gdn_ckpt = (eff_mode == "gdn") and isinstance(layer, FnqcalibFrozenLayer)

        def _body(
            x_in: torch.Tensor, m_in: Optional[torch.Tensor]
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            cur = x_in
            if apply_mixer and step_idx is not None and m_in is not None:
                cur = self.adapter.apply_mixer(
                    step_idx, cur, m_in, pass_idx=pass_idx, num_passes=num_passes
                )
            if lora_bank is not None:
                lora_bank.set_active(True)
            fwd_kw: Dict[str, Any] = dict(
                pass_idx=pass_idx,
                top_k=top_k,
                lora_bank=lora_bank,
                kv_mode=kv_mode,
                pass0_kv=pass0_kv,
                gdn_chunk_size=self.gdn_chunk_size,
                input_ids=None,
                lora_p_idx=lora_p_idx,
                lora_rem_idx=lora_rem_idx,
                lora_max_slot=lora_max_slot,
            )
            if use_gdn_ckpt:
                fwd_kw["gdn_checkpoint"] = True
            next_x, r_logits, topk_idx, _kv = layer.forward_layer(cur, **fwd_kw)
            return next_x, r_logits, topk_idx

        needs_ckpt = (
            (eff_mode == "layer")
            and torch.is_grad_enabled()
            and (
                x.requires_grad
                or (m_prev is not None and m_prev.requires_grad)
                or (lora_bank is not None)
                or apply_mixer
            )
        )
        if needs_ckpt:
            if m_prev is not None:
                return _torch_checkpoint(_body, x, m_prev, use_reentrant=False)  # type: ignore[return-value]
            return _torch_checkpoint(
                lambda x_in: _body(x_in, None), x, use_reentrant=False
            )  # type: ignore[return-value]
        return _body(x, m_prev)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        *,
        h_prelude: Optional[torch.Tensor] = None,
        think_mask: Optional[Union[bool, torch.Tensor]] = None,
        num_passes: Optional[int] = None,
        return_logits: bool = True,
        track_router_overlap: bool = True,
        compute_route_hinge: bool = False,
        ref_router_top1: Optional[Mapping[int, torch.Tensor]] = None,
        route_margin: Optional[float] = None,
        ablate_adapters: bool = False,
        collect_router_logits: bool = False,
    ) -> RunnerForwardOutput:
        """Run ``Prelude (no_grad or cached) -> T-pass Core -> Coda -> lm_head``."""
        if input_ids is None and h_prelude is None:
            raise ValueError("Provide either input_ids or pre-captured h_prelude")

        cfg = self.cfg
        t_req = cfg.num_passes if num_passes is None else int(num_passes)
        if t_req < 1 or t_req > cfg.max_passes:
            raise ValueError(f"num_passes={t_req} outside [1, {cfg.max_passes}]")

        # 1. Prelude: skip entirely if h_prelude is supplied from PreludeCacheShard
        prelude_skipped = h_prelude is not None
        if h_prelude is not None:
            anchor = h_prelude.detach()
        else:
            assert input_ids is not None
            anchor = self.run_prelude(input_ids)

        # Resolve R1 think_only gating
        effective_t = t_req
        token_think_mask: Optional[torch.Tensor] = None
        if cfg.loop_span == "think_only":
            if isinstance(think_mask, bool):
                if not think_mask:
                    effective_t = 1
            elif isinstance(think_mask, torch.Tensor):
                token_think_mask = think_mask.to(device=anchor.device, dtype=torch.bool)
                if not bool(token_think_mask.any().item()):
                    effective_t = 1
            elif input_ids is not None:
                token_think_mask = compute_thinking_token_mask(
                    input_ids,
                    think_start_id=THINK_OPEN_ID,
                    think_end_id=THINK_CLOSE_ID,
                ).to(
                    device=anchor.device, dtype=torch.bool
                )
                if not bool(token_think_mask.any().item()):
                    effective_t = 1

        t1_ctrl_active = bool(
            cfg.t1_lora_control
            and effective_t == 1
            and not ablate_adapters
            and (
                cfg.loop_span != "think_only"
                or (isinstance(think_mask, bool) and think_mask)
                or (token_think_mask is not None and bool(token_think_mask.any().item()))
            )
        )

        overlap = RouterOverlapMetrics()
        router_topk_by_pass: Dict[Tuple[int, int], torch.Tensor] = {}
        pass0_kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        pass0_top1: Dict[int, torch.Tensor] = {}
        ref_rlogs: Dict[int, torch.Tensor] = {}
        last_rlogs: Dict[int, torch.Tensor] = {}
        top_k_history: List[int] = []
        core_outs: List[torch.Tensor] = []
        pass0_kv_reused_layers = 0

        # 2. Core Pass 0: ALWAYS frozen + zero LoRA in normal looped mode;
        # under opt-in RT-06 t1_lora_control, runs trainable think-gated core LoRAs in 1 single pass!
        k0 = cfg.effective_top_k(0, effective_t)
        top_k_history.append(k0)
        if t1_ctrl_active:
            self.adapter.set_core_lora_state(active=True, p_idx=0, rem_idx=0)
            t1_tok_mask = token_think_mask if cfg.loop_span == "think_only" else None
            h_p0 = anchor
            try:
                for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
                    if hasattr(self.trunk, "core_calls"):
                        self.trunk.core_calls += 1
                    layer = self._get_layer(lid)
                    bank: Optional[LayerLoRABank] = self.adapter.core_steps[step_idx].layer  # type: ignore[assignment]
                    if bank is not None:
                        setattr(bank, "_active_token_mask", t1_tok_mask)
                    h_p0, rlog0, topk0 = self._run_layer_maybe_ckpt(
                        layer,
                        h_p0,
                        pass_idx=0,
                        top_k=k0,
                        lora_bank=bank,
                        kv_mode="full_pass",
                        pass0_kv=None,
                        step_idx=None,
                        m_prev=None,
                        num_passes=1,
                        apply_mixer=False,
                        lora_p_idx=0,
                        lora_rem_idx=0,
                        lora_max_slot=cfg.max_trained_slot,
                    )
                    router_topk_by_pass[(lid, 0)] = topk0
                    pass0_top1[lid] = topk0[..., 0]
                    if collect_router_logits:
                        ref_rlogs[lid] = rlog0.detach()
                        last_rlogs[lid] = rlog0.detach()
            finally:
                for step in self.adapter.core_steps:
                    if hasattr(step.layer, "_active_token_mask"):
                        delattr(step.layer, "_active_token_mask")
        else:
            self.adapter.set_core_lora_state(active=False)
            with torch.no_grad():
                h_p0 = anchor
                for lid in range(cfg.core_start, cfg.core_end):
                    if hasattr(self.trunk, "core_calls"):
                        self.trunk.core_calls += 1
                    layer = self._get_layer(lid)
                    h_p0, rlog0, topk0, kv0 = layer.forward_layer(
                        h_p0,
                        pass_idx=0,
                        top_k=k0,
                        lora_bank=None,
                        kv_mode=cfg.kv_mode,
                        pass0_kv=None,
                        gdn_chunk_size=self.gdn_chunk_size,
                        input_ids=None,
                    )
                    if kv0 is not None:
                        pass0_kv_cache[lid] = kv0
                    router_topk_by_pass[(lid, 0)] = topk0
                    pass0_top1[lid] = topk0[..., 0]
                    if collect_router_logits or (compute_route_hinge and lid in self.route_margin_layers):
                        ref_rlogs[lid] = rlog0.detach()
                h_p0 = h_p0.detach()
        core_outs.append(h_p0)

        # 3. Core Extra Passes p = 1 .. effective_t - 1 (trainable adapters + checkpointing)
        # Under R1 (loop_span="think_only"), trailing tokens strictly after the last <think>
        # position are replaced by h_p0 and cannot causally influence any earlier position,
        # so slicing extra passes to [:t_end] is 100% mathematically lossless.
        seq_len_full = int(anchor.shape[1])
        loop_t_end = seq_len_full
        if effective_t > 1 and token_think_mask is not None and cfg.loop_span == "think_only":
            nz_think = token_think_mask.any(dim=0).nonzero(as_tuple=False)
            if nz_think.numel() > 0:
                loop_t_end = int(nz_think[-1].item()) + 1
        slice_loop = (effective_t > 1) and (loop_t_end < seq_len_full)

        anchor_loop = anchor[:, :loop_t_end] if slice_loop else anchor
        m_prev = h_p0[:, :loop_t_end] if slice_loop else h_p0
        tm_loop = token_think_mask[:, :loop_t_end] if (slice_loop and token_think_mask is not None) else token_think_mask

        hinge_terms: List[torch.Tensor] = []
        margin_val = self.route_margin if route_margin is None else float(route_margin)

        if effective_t > 1:
            for p in range(1, effective_t):
                p_idx = p - 1
                rem_idx = effective_t - 1 - p
                kp = cfg.effective_top_k(p, effective_t)
                top_k_history.append(kp)

                if ablate_adapters:
                    self.adapter.set_core_lora_state(active=False)
                    x = anchor_loop if cfg.mode in ("gated_workspace", "anchor_reset") else m_prev
                else:
                    self.adapter.set_core_lora_state(active=True, p_idx=p_idx, rem_idx=rem_idx)
                    x = self.adapter.apply_entry(
                        anchor_loop, m_prev, pass_idx=p, num_passes=effective_t
                    )

                cur_rlogs: Dict[int, torch.Tensor] = {}
                for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
                    if hasattr(self.trunk, "core_calls"):
                        self.trunk.core_calls += 1
                    layer = self._get_layer(lid)
                    bank: Optional[LayerLoRABank] = (
                        None
                        if ablate_adapters
                        else self.adapter.core_steps[step_idx].layer  # type: ignore[assignment]
                    )
                    p0_kv = pass0_kv_cache.get(lid) if cfg.kv_mode == "shared_prefix" else None
                    if p0_kv is not None and slice_loop:
                        p0_kv = (p0_kv[0][:, :, :loop_t_end], p0_kv[1][:, :, :loop_t_end])
                    if p0_kv is not None and not layer.is_linear:
                        pass0_kv_reused_layers += 1

                    x, r_logits, topk_p = self._run_layer_maybe_ckpt(
                        layer,
                        x,
                        pass_idx=p,
                        top_k=kp,
                        lora_bank=bank,
                        kv_mode=cfg.kv_mode,
                        pass0_kv=p0_kv,
                        step_idx=step_idx,
                        m_prev=m_prev,
                        num_passes=effective_t,
                        apply_mixer=not ablate_adapters,
                        lora_p_idx=p_idx if not ablate_adapters else None,
                        lora_rem_idx=rem_idx if not ablate_adapters else None,
                        lora_max_slot=cfg.max_trained_slot if not ablate_adapters else None,
                    )

                    if collect_router_logits:
                        if slice_loop:
                            cur_rlogs[lid] = torch.cat(
                                [r_logits.detach(), ref_rlogs[lid][:, loop_t_end:]], dim=1
                            )
                        else:
                            cur_rlogs[lid] = r_logits.detach()
                    if slice_loop:
                        prev_tk_full = router_topk_by_pass[(lid, p - 1)]
                        if track_router_overlap:
                            overlap.update(
                                lid,
                                p,
                                prev_tk_full[:, :loop_t_end],
                                topk_p,
                                mask=tm_loop,
                            )
                        router_topk_by_pass[(lid, p)] = torch.cat(
                            [topk_p, router_topk_by_pass[(lid, 0)][:, loop_t_end:, : topk_p.shape[-1]]],
                            dim=1,
                        )
                    else:
                        router_topk_by_pass[(lid, p)] = topk_p
                        if track_router_overlap and (lid, p - 1) in router_topk_by_pass:
                            overlap.update(
                                lid,
                                p,
                                router_topk_by_pass[(lid, p - 1)],
                                topk_p,
                                mask=token_think_mask,
                            )

                    if compute_route_hinge and lid in self.route_margin_layers:
                        if lid in ref_rlogs and ref_router_top1 is None:
                            from training.losses import compute_route_margin_hinge as _prob_route_hinge

                            r_ref = ref_rlogs[lid][:, :loop_t_end] if slice_loop else ref_rlogs[lid]
                            hinge_terms.append(
                                _prob_route_hinge(
                                    r_logits,
                                    r_ref,
                                    top_k=kp,
                                    margin=margin_val,
                                    mask=tm_loop,
                                )
                            )
                        else:
                            ref_idx = (
                                ref_router_top1[lid]
                                if (ref_router_top1 is not None and lid in ref_router_top1)
                                else pass0_top1[lid]
                            )
                            if slice_loop:
                                ref_idx = ref_idx[:, :loop_t_end]
                            hinge_terms.append(
                                route_margin_hinge(
                                    r_logits, ref_idx, margin=margin_val, mask=tm_loop, use_probs=True
                                )
                            )

                if not ablate_adapters and cfg.mode == "residual_refine":
                    x = self.adapter.apply_residual_gate(x, m_prev, pass_idx=p)

                m_prev = x
                if slice_loop:
                    x_full = torch.cat([x, h_p0[:, loop_t_end:]], dim=1)
                    core_outs.append(x_full)
                else:
                    core_outs.append(x)
                if collect_router_logits:
                    last_rlogs = cur_rlogs

        h_core = core_outs[-1]
        if (
            effective_t > 1
            and token_think_mask is not None
            and cfg.loop_span == "think_only"
        ):
            h_core = torch.where(token_think_mask.unsqueeze(-1), h_core, h_p0)

        if effective_t > 1 and not ablate_adapters and not self.adapter.training:
            h_core = self.adapter.apply_loop_cd(
                core_outs[:-1] + [h_core],
                thinking=token_think_mask if token_think_mask is not None else (
                    think_mask if isinstance(think_mask, bool) else True
                ),
                return_stats=False,
            )  # type: ignore[assignment]

        # 4. Coda (core_end .. num_hidden_layers - 1)
        # Under R1 think_only, gate Coda LoRAs strictly to token_think_mask so post-</think>
        # visible tokens execute 100% stock T=1 in BOTH training and serving!
        coda_active = bool((effective_t > 1 or t1_ctrl_active) and not ablate_adapters)
        self.adapter.set_coda_lora_active(coda_active)
        coda_tok_mask = (
            token_think_mask
            if (coda_active and token_think_mask is not None and cfg.loop_span == "think_only")
            else None
        )
        h = h_core
        try:
            for coda_idx, lid in enumerate(range(cfg.core_end, cfg.num_hidden_layers)):
                if hasattr(self.trunk, "coda_calls"):
                    self.trunk.coda_calls += 1
                layer = self._get_layer(lid)
                bank = (
                    self.adapter.coda[coda_idx]  # type: ignore[assignment]
                    if (coda_active and coda_idx < len(self.adapter.coda))
                    else None
                )
                if bank is not None:
                    setattr(bank, "_active_token_mask", coda_tok_mask)
                h, _rlog_c, _topk_c = self._run_layer_maybe_ckpt(
                    layer,
                    h,
                    pass_idx=0,
                    top_k=cfg.num_experts_per_tok,
                    lora_bank=bank,
                    kv_mode="full_pass",
                    pass0_kv=None,
                    step_idx=None,
                    m_prev=None,
                    num_passes=effective_t,
                    apply_mixer=False,
                )
        finally:
            for bank in self.adapter.coda:
                if hasattr(bank, "_active_token_mask"):
                    delattr(bank, "_active_token_mask")

        # 5. Final mixer + frozen lm_head
        logits_out: Optional[torch.Tensor] = None
        if return_logits:
            eff_cm = self._effective_checkpoint_mode(int(h.shape[1]))
            if eff_cm == "layer" and torch.is_grad_enabled() and h.requires_grad:
                logits_out = _torch_checkpoint(
                    self.trunk.project_logits, h, use_reentrant=False
                )  # type: ignore[assignment]
            else:
                logits_out = self.trunk.project_logits(h)

        route_hinge_loss: Optional[torch.Tensor] = None
        if compute_route_hinge:
            if hinge_terms:
                route_hinge_loss = torch.stack(hinge_terms).mean()
            else:
                route_hinge_loss = h.sum() * 0.0

        ref_router_list: Optional[List[torch.Tensor]] = None
        loop_router_list: Optional[List[torch.Tensor]] = None
        if collect_router_logits:
            core_ids = range(cfg.core_start, cfg.core_end)
            ref_router_list = [ref_rlogs[lid] for lid in core_ids]
            loop_router_list = (
                [last_rlogs[lid] for lid in core_ids] if last_rlogs else list(ref_router_list)
            )

        return RunnerForwardOutput(
            hidden=h,
            logits=logits_out,
            anchor=anchor,
            core_outs=core_outs,
            passes_run=len(core_outs),
            top_k_per_pass=top_k_history,
            router_overlap=overlap,
            route_hinge_loss=route_hinge_loss,
            router_topk_by_pass=router_topk_by_pass,
            pass0_kv_reused_layers=pass0_kv_reused_layers,
            prelude_skipped=prelude_skipped,
            loop_router_logits=loop_router_list,
            ref_router_logits=ref_router_list,
        )

    def forward_step(
        self,
        adapter: Optional[FlashLoopAdapter],
        input_ids: Optional[torch.Tensor] = None,
        *,
        num_passes: int,
        labels: Optional[torch.Tensor] = None,
        think_mask: Optional[Union[bool, torch.Tensor]] = None,
        h_prelude: Optional[torch.Tensor] = None,
        compute_ref_logits: bool = False,
        compute_route_hinge: bool = True,
    ) -> RunnerStepResult:
        """Trainer-facing step interface directly compatible with ``train_sft_gb10._invoke_runner``."""
        del labels
        prev_adapter = self.adapter
        if adapter is not None:
            self.adapter = adapter
        try:
            out = self.forward(
                input_ids=input_ids,
                h_prelude=h_prelude,
                think_mask=think_mask,
                num_passes=num_passes,
                return_logits=True,
                track_router_overlap=True,
                compute_route_hinge=compute_route_hinge,
                collect_router_logits=True,
            )
            assert out.logits is not None

            ref_logits: Optional[torch.Tensor] = None
            if compute_ref_logits:
                if out.passes_run == 1 and not self.cfg.t1_lora_control:
                    ref_logits = out.logits.detach()
                elif self.cfg.t1_lora_control:
                    with torch.no_grad():
                        ref_out = self.forward(
                            input_ids=input_ids,
                            h_prelude=out.anchor,
                            think_mask=False,
                            num_passes=1,
                            ablate_adapters=True,
                            return_logits=True,
                            track_router_overlap=False,
                            compute_route_hinge=False,
                            collect_router_logits=False,
                        )
                        ref_logits = ref_out.logits.detach() if ref_out.logits is not None else out.logits.detach()
                else:
                    # Reuse Pass-0 core state h_p0 without re-running prelude or pass-0 core!
                    with torch.no_grad():
                        self.adapter.set_coda_lora_active(False)
                        h_ref = out.core_outs[0].detach()
                        for lid in range(self.cfg.core_end, self.cfg.num_hidden_layers):
                            if hasattr(self.trunk, "coda_calls"):
                                self.trunk.coda_calls += 1
                            layer = self._get_layer(lid)
                            h_ref, _rl, _tk, _kv = layer.forward_layer(
                                h_ref,
                                pass_idx=0,
                                top_k=self.cfg.num_experts_per_tok,
                                lora_bank=None,
                                kv_mode="full_pass",
                                pass0_kv=None,
                                gdn_chunk_size=self.gdn_chunk_size,
                                input_ids=None,
                            )
                        ref_logits = self.trunk.project_logits(h_ref).detach()

            expert_jaccard = (
                out.router_overlap.overall_mean()
                if out.router_overlap.total_tokens > 0
                else 1.0
            )
            return RunnerStepResult(
                loop_logits=out.logits,
                ref_logits=ref_logits,
                loop_router_logits=out.loop_router_logits,
                ref_router_logits=out.ref_router_logits,
                route_hinge_loss=out.route_hinge_loss,
                mtp_aux=None,
                extra_metrics={
                    "expert_jaccard": float(expert_jaccard),
                    "prelude_skipped": bool(out.prelude_skipped),
                    "passes_run": int(out.passes_run),
                    "pass0_kv_reused_layers": int(out.pass0_kv_reused_layers),
                },
            )
        finally:
            self.adapter = prev_adapter

    def compute_training_loss(
        self,
        out: RunnerForwardOutput,
        *,
        input_ids: Optional[torch.Tensor] = None,
        teacher_topk_ids: Optional[torch.Tensor] = None,
        teacher_topk_logprobs: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        lam_route: float = 0.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute LM cross-entropy or teacher top-K coarse KL + optional route-margin hinge."""
        if out.logits is None:
            raise ValueError("RunnerForwardOutput.logits is None; call forward(..., return_logits=True)")

        metrics: Dict[str, float] = {}
        if teacher_topk_ids is not None and teacher_topk_logprobs is not None:
            main_loss = coarse_topk_kl(
                out.logits, teacher_topk_ids, teacher_topk_logprobs, mask=loss_mask
            )
            metrics["kl_loss"] = float(main_loss.detach().item())
        elif input_ids is not None:
            shift_logits = out.logits[:, :-1, :].float()
            shift_targets = input_ids[:, 1:].to(device=shift_logits.device, dtype=torch.int64)
            per_tok = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_targets.reshape(-1),
                reduction="none",
            ).view_as(shift_targets)
            if loss_mask is not None:
                m = loss_mask[:, 1:].to(device=per_tok.device, dtype=per_tok.dtype)
                denom = m.sum()
                main_loss = (
                    (per_tok * m).sum() / denom
                    if float(denom.detach().item()) > 0.0
                    else (per_tok.sum() * 0.0)
                )
            else:
                main_loss = per_tok.mean()
            metrics["ce_loss"] = float(main_loss.detach().item())
        else:
            raise ValueError(
                "Provide either (teacher_topk_ids, teacher_topk_logprobs) or input_ids for loss"
            )

        total_loss = main_loss
        if float(lam_route) > 0.0 and out.route_hinge_loss is not None:
            total_loss = total_loss + float(lam_route) * out.route_hinge_loss
            metrics["route_hinge"] = float(out.route_hinge_loss.detach().item())

        metrics["total_loss"] = float(total_loss.detach().item())
        metrics["router_jaccard"] = out.router_overlap.overall_mean()
        return total_loss, metrics


__all__ = [
    "FnqcalibFrozenLayer",
    "FnqcalibFrozenTrunk",
    "FlashLoopTrainingRunner",
    "FrozenBatchedExpertFn",
    "FrozenDecoderLayerProtocol",
    "FrozenEXL3Linear",
    "FrozenLinearFn",
    "PreludeBatch",
    "PreludeCacheShard",
    "ResidentEXL3Pack",
    "RouterOverlapMetrics",
    "RunnerForwardOutput",
    "RunnerStepResult",
    "TinySyntheticFrozenLayer",
    "TinySyntheticFrozenTrunk",
    "WindowBudget",
    "apply_partial_rope",
    "build_partial_rope",
    "causal_conv1d",
    "coarse_topk_kl",
    "compute_expert_jaccard",
    "exl3_dequant",
    "exl3_dequant_linear",
    "exl3_hadamard",
    "exl3_mul1_table",
    "exl3_unpack",
    "gated_norm",
    "load_training_state",
    "rmsnorm1p",
    "route_margin_hinge",
    "save_training_state",
]
