#!/usr/bin/env python3
"""Fast SparkFold-powered Phase 2 prelude & T=1 teacher capturer for Looped Qwen3.8-Flash-Next.

Captures BOTH:
  1. Frozen prelude 4-stream hidden states ``h_{core_start - 1}`` (``[N, S, 4 * hidden]`` BF16)
     materialized via SparkFold's delayed-HC ``_writeback`` right after layer ``core_start - 1``.
  2. Exact ``T = 1`` per-position teacher ``teacher_topk_ids`` (``[N, S, K]`` int32),
     ``teacher_topk_logprobs`` (``[N, S, K]`` float32), AND exact ``teacher_close_logprob``
     (``[N, S]`` float32 for ``</think>`` = 248069) across ALL ``S`` positions by running
     SparkFold's final ``_readout`` + chunked ``lm_head`` matmul (``head_chunk_rows=128``) so
     a full ``[S, 248320]`` logits tensor is NEVER materialized in VRAM.

Does NOT modify ``worktrees/sparkfold-loop`` — invokes SparkFold's existing ``forward.py``
primitives (``stage``, ``_embed``, ``image_rows.embed``, ``layer_forward``, ``_writeback``,
``_readout``, ``_mm``, ``commit``) purely from Python.

Writes an atomic ``.safetensors`` + ``.json`` shard compatible with
``training.fnq_heal_runner.PreludeCacheShard`` containing:
  * ``h_prelude``             ``[N, S, hc_count * hidden]`` BF16
  * ``input_ids``             ``[N, S]`` int64
  * ``labels``                ``[N, S]`` int32 on disk / int64 via ``PreludeCacheShard`` (``-100`` on prompt & pad)
  * ``think_mask``            ``[N, S]`` uint8 (boolean mask over ``<think>`` interior)
  * ``ce_mask``               ``[N, S]`` uint8 (boolean mask with short-``xhigh`` ``</think>`` masked)
  * ``loss_mask``             ``[N, S]`` uint8 (compat alias for ``ce_mask``)
  * ``teacher_topk_ids``      ``[N, S, K]`` int32
  * ``teacher_topk_logprobs`` ``[N, S, K]`` float32
  * ``teacher_close_logprob`` ``[N, S]`` float32
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from safetensors.torch import save_file
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.fnq_heal_runner import PreludeCacheShard
from training.qwen38_tokens import QWEN38_ARCH_PROFILE, QWEN38_GEOMETRY_DOCKET as GEOMETRY_DOCKET
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID
from training.losses import (
    EffortBucket,
    bucket_reasoning_effort,
    build_loss_masks,
    count_think_interior_tokens,
)


SHARD_SCHEMA_VERSION: int = 1
DEFAULT_MODEL_DIR: str = os.environ.get("SPARKFOLD_MODEL_DIR", "/path/to/model")
DEFAULT_CAND_TREE: str = os.environ.get("SPARKFOLD_CAND_TREE", "/path/to/engine")
DEFAULT_CAND_EXT: str = os.environ.get("SPARKFOLD_CAND_EXT", "/path/to/torch-ext")
DEFAULT_BASE_TREE: str = os.environ.get("SPARKFOLD_BASE_TREE", "/path/to/base-engine")

DEFAULT_TOPK: int = 64
DEFAULT_HEAD_CHUNK_ROWS: int = 128
DEFAULT_MAX_SEQ_LEN: int = 1024
DEFAULT_PAD_ID: int = 0
DEFAULT_IGNORE_INDEX: int = -100
DEFAULT_XHIGH_MIN_THINK: int = 2048
DEFAULT_SYNTHETIC_HIDDEN: int = 64

LIVE_CAPTURE_ENV: Dict[str, str] = {
    "TF_LOOP_ENABLED": "0",
    "TF_EXL3_HC_FP8": "1",
    "TF_EXL3_MOE_WINDOW": "4096",
    "TF_NGRAM_LOCK": "",
    "TF_NGRAM_REFRESH": "0",
    "TENSORFOLD_PREFILL_ROWS": "4096",
}


# =============================================================================
# 1. File, Hashing & Memory Helpers
# =============================================================================


def compute_file_sha256(path: Union[str, Path], chunk_bytes: int = 1 << 20) -> str:
    """Compute streaming hex SHA256 digest of a file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {p}")
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _resolve_shard_paths(path: Union[str, Path]) -> Tuple[Path, Path]:
    p = Path(path)
    if p.is_dir():
        sf = p / "prelude_shard.safetensors"
    elif p.suffix == ".safetensors":
        sf = p
    else:
        sf = p.with_suffix(".safetensors")
    return sf, sf.with_suffix(".json")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_save_safetensors(
    tensors: Dict[str, torch.Tensor],
    path: Path,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        save_file(tensors, str(tmp), metadata=metadata)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def read_mem_available_gib(meminfo_path: Union[str, Path] = "/proc/meminfo") -> Optional[float]:
    """Read Linux ``MemAvailable`` from ``/proc/meminfo`` in GiB."""
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


# =============================================================================
# 2. Chunked lm_head Top-K + Exact close_id Logprob Extraction
# =============================================================================


@torch.no_grad()
def extract_chunked_head_logprobs(
    mixed: torch.Tensor,
    head_fn: Callable[[torch.Tensor, int, int], torch.Tensor],
    *,
    topk: int = DEFAULT_TOPK,
    close_id: int = THINK_CLOSE_ID,
    chunk_rows: int = DEFAULT_HEAD_CHUNK_ROWS,
    out_device: Union[str, torch.device] = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact FP32 top-K logprobs and exact ``close_id`` logprob over ``mixed [S, D]`` in row chunks.

    Peaks at ``chunk_rows * V`` FP32 logits instead of ``S * V`` and matches full-vocab
    ``F.log_softmax`` bit-for-bit. ``teacher_close_logprob`` is indexed directly from each chunk's
    full-vocabulary log-probabilities before top-K truncation, so it stays exact even when
    ``close_id`` is outside top-K.

    Returns:
      * ``teacher_topk_ids``: ``[S, eff_topk]`` ``torch.int32``
      * ``teacher_topk_logprobs``: ``[S, eff_topk]`` ``torch.float32``
      * ``teacher_close_logprob``: ``[S]`` ``torch.float32``
    """
    if mixed.ndim != 2:
        raise ValueError(f"mixed must be 2D [S, D], got shape {tuple(mixed.shape)}")
    S = int(mixed.shape[0])
    if S <= 0:
        raise ValueError("mixed must contain at least 1 row")
    c_rows = int(chunk_rows)
    if c_rows <= 0:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")
    k_req = int(topk)
    if k_req <= 0:
        raise ValueError(f"topk must be >= 1, got {topk}")
    cid = int(close_id)

    top_ids_out: Optional[torch.Tensor] = None
    top_lp_out: Optional[torch.Tensor] = None
    close_lp_out: Optional[torch.Tensor] = None
    eff_k = 0
    vocab_size = 0

    for r0 in range(0, S, c_rows):
        r1 = min(S, r0 + c_rows)
        n = r1 - r0
        logits_chunk = head_fn(mixed[r0:r1], r0, r1)
        if logits_chunk.ndim != 2 or int(logits_chunk.shape[0]) != n:
            raise ValueError(
                f"head_fn returned shape {tuple(logits_chunk.shape)} for chunk [{r0}:{r1}] (expected ({n}, V))"
            )

        if top_ids_out is None:
            vocab_size = int(logits_chunk.shape[1])
            if not (0 <= cid < vocab_size):
                raise ValueError(f"close_id={cid} out of range for vocab_size={vocab_size}")
            eff_k = min(k_req, vocab_size)
            top_ids_out = torch.empty((S, eff_k), dtype=torch.int32, device=out_device)
            top_lp_out = torch.empty((S, eff_k), dtype=torch.float32, device=out_device)
            close_lp_out = torch.empty((S,), dtype=torch.float32, device=out_device)
        elif int(logits_chunk.shape[1]) != vocab_size:
            raise ValueError(
                f"Inconsistent vocab dim from head_fn: got {logits_chunk.shape[1]}, expected {vocab_size}"
            )

        log_p = F.log_softmax(logits_chunk.float(), dim=-1)
        top_lp, top_idx = torch.topk(log_p, k=eff_k, dim=-1, largest=True, sorted=True)
        close_lp = log_p[:, cid]

        if not (
            bool(torch.isfinite(top_lp).all().item())
            and bool(torch.isfinite(close_lp).all().item())
        ):
            raise FloatingPointError(f"Non-finite logprobs encountered in lm_head chunk [{r0}:{r1}]")

        assert top_lp_out is not None and close_lp_out is not None
        top_ids_out[r0:r1].copy_(top_idx.to(device=out_device, dtype=torch.int32))
        top_lp_out[r0:r1].copy_(top_lp.to(device=out_device, dtype=torch.float32))
        close_lp_out[r0:r1].copy_(close_lp.to(device=out_device, dtype=torch.float32))

    assert top_ids_out is not None and top_lp_out is not None and close_lp_out is not None
    return top_ids_out, top_lp_out, close_lp_out


# =============================================================================
# 3. Live T=1 SparkFold Sequence Prelude + Teacher Capture
# =============================================================================


def _resolve_sparkfold_primitives(
    primitives: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> Dict[str, Any]:
    if primitives is not None:
        required = ("stage", "_embed", "layer_forward", "_writeback", "_readout", "_mm", "commit")
        missing = [k for k in required if k not in primitives]
        if missing:
            raise ValueError(f"Custom primitives missing required keys: {missing}")
        out = dict(primitives)
        out.setdefault("image_embed", None)
        return out

    from tensorfold.families.qwen4_exp.cuda import forward as sf_forward  # type: ignore[import-not-found]
    from tensorfold.families.qwen4_exp.cuda import image_rows as sf_image_rows  # type: ignore[import-not-found]

    return {
        "stage": sf_forward.stage,
        "_embed": sf_forward._embed,
        "image_embed": sf_image_rows.embed,
        "layer_forward": sf_forward.layer_forward,
        "_writeback": sf_forward._writeback,
        "_readout": sf_forward._readout,
        "_mm": sf_forward._mm,
        "commit": sf_forward.commit,
    }


def _unwrap_sparkfold_engine(engine: Any) -> Tuple[Any, Any]:
    """Accept either a ``FlashNextEngine`` wrapper (``.e``, ``.w``) or an inner ``Engine``."""
    inner = getattr(engine, "e", None)
    if inner is not None:
        w = getattr(engine, "w", None) or getattr(inner, "w", None)
        return inner, w
    return engine, getattr(engine, "w", None)


@torch.no_grad()
def capture_sequence_with_sparkfold(
    engine: Any,
    input_ids: Union[Sequence[int], torch.Tensor],
    *,
    core_start: int = 16,
    topk: int = DEFAULT_TOPK,
    close_id: int = THINK_CLOSE_ID,
    head_chunk_rows: int = DEFAULT_HEAD_CHUNK_ROWS,
    primitives: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> Dict[str, torch.Tensor]:
    """Run exact ``T=1`` SparkFold prefill on one sequence and capture prelude + per-position teacher.

    Calls SparkFold's existing ``forward.py`` primitives directly (zero edits to
    ``worktrees/sparkfold-loop``):
      1. Runs layers ``0 .. core_start - 1``, invokes ``_writeback(pb.h, pb, R, c, pending)``,
         and snapshots ``h_{core_start - 1}`` (``[S, hc_count * hidden]`` BF16).
      2. Continues layers ``core_start .. num_layers - 1`` with ``pending = None`` (bit-identical
         to fused writeback because ``_hc_writeback`` rounds to BF16 before computing ``pss``).
      3. Runs final writeback into ``pb.streams[:R]`` + ``_readout`` over ALL ``R`` rows (rather
         than SparkFold's default ``finish()``, which only heads ``ends``).
      4. Evaluates ``_mm(..., w.head, ...)`` in chunks of ``head_chunk_rows`` to extract exact
         ``teacher_topk_ids`` (``[S, K]`` int32), ``teacher_topk_logprobs`` (``[S, K]`` float32),
         and ``teacher_close_logprob`` (``[S]`` float32) without materializing ``[S, V]`` logits.
    """
    if isinstance(input_ids, torch.Tensor):
        if input_ids.ndim != 1:
            raise ValueError(f"input_ids must be 1D [S], got shape {tuple(input_ids.shape)}")
        seq = [int(x) for x in input_ids.detach().cpu().tolist()]
    else:
        seq = [int(x) for x in input_ids]

    S = len(seq)
    if S <= 0:
        raise ValueError("input_ids must be non-empty")

    e, w = _unwrap_sparkfold_engine(engine)
    if w is None:
        raise ValueError("SparkFold engine must expose Weights via .w or .e.w")
    if getattr(w, "comm", None) is not None:
        raise ValueError("Prelude capture requires single-GPU (tp=1) SparkFold weights (w.comm is None)")

    st = e.st
    pb = e.pbuf
    c = w.cfg
    num_layers = len(w.layers)
    cs = int(core_start)
    if not (0 <= cs <= num_layers):
        raise ValueError(f"core_start={cs} outside [0, {num_layers}]")
    if int(topk) <= 0:
        raise ValueError(f"topk must be >= 1, got {topk}")
    if int(head_chunk_rows) <= 0:
        raise ValueError(f"head_chunk_rows must be >= 1, got {head_chunk_rows}")

    prims = _resolve_sparkfold_primitives(primitives)
    stage_fn = prims["stage"]
    embed_fn = prims["_embed"]
    image_embed_fn = prims["image_embed"]
    layer_fn = prims["layer_forward"]
    writeback_fn = prims["_writeback"]
    readout_fn = prims["_readout"]
    mm_fn = prims["_mm"]
    commit_fn = prims["commit"]

    hc_hidden = int(c.streams) * int(c.hidden)
    vocab_size = int(getattr(w.head, "n", getattr(c, "vocab", 0)))
    if not (0 <= int(close_id) < vocab_size):
        raise ValueError(f"close_id={close_id} out of range for vocab_size={vocab_size}")
    eff_topk = min(int(topk), vocab_size)

    # Fresh sequence state; guard against any attached loop_state so commit() stays pure T=1.
    e.reset()
    if hasattr(st, "ensure") and S > int(getattr(st, "capacity", S)):
        st.ensure(S)

    saved_loop_state = getattr(st, "loop_state", None)
    if saved_loop_state is not None:
        st.loop_state = None

    chunk_limit = min(int(getattr(e, "prefill_rows", pb.rows)), int(pb.rows))
    if chunk_limit <= 0:
        raise ValueError(f"Invalid prefill chunk_limit={chunk_limit}")

    h_prelude_out = torch.empty((S, hc_hidden), dtype=torch.bfloat16, device="cpu")
    topk_ids_out = torch.empty((S, eff_topk), dtype=torch.int32, device="cpu")
    topk_lp_out = torch.empty((S, eff_topk), dtype=torch.float32, device="cpu")
    close_lp_out = torch.empty((S,), dtype=torch.float32, device="cpu")

    head_buf_rows = min(int(head_chunk_rows), min(S, chunk_limit))
    head_out = torch.empty((head_buf_rows, vocab_size), dtype=pb.mixed.dtype, device=pb.mixed.device)

    try:
        for s0 in range(0, S, chunk_limit):
            s1 = min(S, s0 + chunk_limit)
            chunk = seq[s0:s1]
            segs = stage_fn(w, pb, [(st, chunk)])
            R = int(segs[-1][2])
            if R != (s1 - s0):
                raise RuntimeError(f"stage returned R={R} rows for chunk of length {s1 - s0}")

            embed_fn(w, pb.ids[:R], c.streams, pb.h[:R])
            if getattr(pb, "prefill", False) and image_embed_fn is not None:
                image_embed_fn(segs, pb, c.streams)

            pending = None
            for layer in w.layers[:cs]:
                pending = layer_fn(layer, w, segs, pb, R, pending)

            if pending is not None:
                writeback_fn(pb.h, pb, R, c, pending)
                pending = None
            h_prelude_out[s0:s1].copy_(pb.h[:R].detach().to(device="cpu", dtype=torch.bfloat16))

            for layer in w.layers[cs:]:
                pending = layer_fn(layer, w, segs, pb, R, pending)

            pb.streams[:R].copy_(pb.h[:R])
            if pending is not None:
                writeback_fn(pb.streams, pb, R, c, pending)
            readout_fn(w.mixer, pb, pb.streams, R, c.eps, c.streams, c.low, None)

            def _head_chunk(mixed_slice: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
                n = r1 - r0
                xs_slice = pb.xs_mixed[r0:r1] if getattr(pb, "xs_mixed", None) is not None else None
                return mm_fn(mixed_slice, w.head, xs_slice, head_out[:n], pb)

            tk_ids, tk_lp, cl_lp = extract_chunked_head_logprobs(
                pb.mixed[:R],
                _head_chunk,
                topk=eff_topk,
                close_id=close_id,
                chunk_rows=head_chunk_rows,
                out_device="cpu",
            )
            topk_ids_out[s0:s1].copy_(tk_ids)
            topk_lp_out[s0:s1].copy_(tk_lp)
            close_lp_out[s0:s1].copy_(cl_lp)

            commit_fn(w, st, pb, R, R)

        if pb.h.is_cuda:
            torch.cuda.synchronize()
    finally:
        if saved_loop_state is not None:
            st.loop_state = saved_loop_state

    return {
        "h_prelude": h_prelude_out,
        "teacher_topk_ids": topk_ids_out,
        "teacher_topk_logprobs": topk_lp_out,
        "teacher_close_logprob": close_lp_out,
    }


@torch.no_grad()
def capture_prelude_only_with_sparkfold(
    engine: Any,
    input_ids: Union[Sequence[int], torch.Tensor],
    *,
    core_start: int = 16,
    primitives: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> torch.Tensor:
    """Run exact ``T=1`` SparkFold prelude layers ``0 .. core_start - 1`` (WITH exact Layer-2 PLE).

    Skips layers ``core_start .. num_layers - 1``, ``_readout``, and ``lm_head`` completely so
    rollout prelude capture for GSPO RLVR takes ~15 ms/sequence with zero PLE-skip distortion.
    Returns ``h_prelude`` of shape ``[S, hc_count * hidden]`` in ``torch.bfloat16`` on CPU.
    """
    if isinstance(input_ids, torch.Tensor):
        if input_ids.ndim == 2 and int(input_ids.shape[0]) == 1:
            seq = [int(x) for x in input_ids[0].detach().cpu().tolist()]
        elif input_ids.ndim == 1:
            seq = [int(x) for x in input_ids.detach().cpu().tolist()]
        else:
            raise ValueError(f"input_ids must be 1D [S] or [1, S], got shape {tuple(input_ids.shape)}")
    else:
        seq = [int(x) for x in input_ids]

    S = len(seq)
    if S <= 0:
        raise ValueError("input_ids must be non-empty")

    e, w = _unwrap_sparkfold_engine(engine)
    if w is None:
        raise ValueError("SparkFold engine must expose Weights via .w or .e.w")
    if getattr(w, "comm", None) is not None:
        raise ValueError("Prelude capture requires single-GPU (tp=1) SparkFold weights (w.comm is None)")

    st = e.st
    pb = e.pbuf
    c = w.cfg
    num_layers = len(w.layers)
    cs = int(core_start)
    if not (0 <= cs <= num_layers):
        raise ValueError(f"core_start={cs} outside [0, {num_layers}]")

    prims = _resolve_sparkfold_primitives(primitives)
    stage_fn = prims["stage"]
    embed_fn = prims["_embed"]
    image_embed_fn = prims["image_embed"]
    layer_fn = prims["layer_forward"]
    writeback_fn = prims["_writeback"]
    commit_fn = prims["commit"]

    hc_hidden = int(c.streams) * int(c.hidden)
    e.reset()
    if hasattr(st, "ensure") and S > int(getattr(st, "capacity", S)):
        st.ensure(S)

    saved_loop_state = getattr(st, "loop_state", None)
    if saved_loop_state is not None:
        st.loop_state = None

    chunk_limit = min(int(getattr(e, "prefill_rows", pb.rows)), int(pb.rows))
    if chunk_limit <= 0:
        raise ValueError(f"Invalid prefill chunk_limit={chunk_limit}")

    h_prelude_out = torch.empty((S, hc_hidden), dtype=torch.bfloat16, device="cpu")
    try:
        for s0 in range(0, S, chunk_limit):
            s1 = min(S, s0 + chunk_limit)
            chunk = seq[s0:s1]
            segs = stage_fn(w, pb, [(st, chunk)])
            R = int(segs[-1][2])
            if R != (s1 - s0):
                raise RuntimeError(f"stage returned R={R} rows for chunk of length {s1 - s0}")

            embed_fn(w, pb.ids[:R], c.streams, pb.h[:R])
            if getattr(pb, "prefill", False) and image_embed_fn is not None:
                image_embed_fn(segs, pb, c.streams)

            pending = None
            for layer in w.layers[:cs]:
                pending = layer_fn(layer, w, segs, pb, R, pending)

            if pending is not None:
                writeback_fn(pb.h, pb, R, c, pending)
                pending = None
            h_prelude_out[s0:s1].copy_(pb.h[:R].detach().to(device="cpu", dtype=torch.bfloat16))

            commit_fn(w, st, pb, R, R)

        if pb.h.is_cuda:
            torch.cuda.synchronize()
    finally:
        if saved_loop_state is not None:
            st.loop_state = saved_loop_state

    return h_prelude_out


# =============================================================================
# 4. Deterministic Synthetic CPU Capture (--synthetic-smoke)
# =============================================================================


@torch.no_grad()
def _capture_sequence_synthetic(
    ids_t: torch.Tensor,
    think_mask_t: torch.Tensor,
    *,
    hc_count: int,
    hidden_size: int,
    vocab_size: int,
    topk: int,
    open_id: int,
    close_id: int,
    seed: int,
    row_index: int,
) -> Dict[str, torch.Tensor]:
    """Memory-frugal, deterministic CPU mock capture supporting full 248,320 vocab in <10 MiB RAM."""
    L = int(ids_t.shape[0])
    D = int(hidden_size)
    S_hc = int(hc_count)
    V = int(vocab_size)
    K = min(int(topk), V)

    basis_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1337)
    basis_size = min(V, 1024)
    basis = torch.randn((basis_size, D), generator=basis_gen, dtype=torch.float32) * (D ** -0.5)

    row_gen = torch.Generator(device="cpu").manual_seed(int(seed) * 1009 + int(row_index) * 37 + 17)
    base_emb = basis[ids_t % basis_size]
    stream_scales = torch.linspace(0.85, 1.15, S_hc, dtype=torch.float32).view(1, S_hc, 1)
    think_shift = think_mask_t.float().view(L, 1, 1) * 0.15
    noise = torch.randn((L, S_hc, D), generator=row_gen, dtype=torch.float32) * 0.05
    h_f32 = (base_emb.unsqueeze(1) * stream_scales + think_shift + noise).reshape(L, S_hc * D)
    h_prelude = h_f32.to(torch.bfloat16)

    mean_h = h_prelude.float().view(L, S_hc, D).mean(dim=1)  # [L, D]
    next_ids = torch.empty((L,), dtype=torch.int64)
    if L > 1:
        next_ids[:-1] = ids_t[1:]
        next_ids[-1] = ids_t[-1]
    else:
        next_ids[0] = ids_t[0]

    # Build a compact unique candidate vocabulary pool guaranteed to contain close_id, open_id,
    # and every next_id in this sequence, with exact analytical tail LSE over the rest of V.
    cand_set: Dict[int, int] = {}
    cand_list: List[int] = []

    def _add_cand(tid: int) -> None:
        t_i = int(tid)
        if 0 <= t_i < V and t_i not in cand_set:
            cand_set[t_i] = len(cand_list)
            cand_list.append(t_i)

    _add_cand(close_id)
    _add_cand(open_id)
    for t in next_ids.tolist():
        _add_cand(t)
    target_cand = min(V, max(K * 2, 128, len(cand_list)))
    cursor = 0
    while len(cand_list) < target_cand and cursor < V:
        _add_cand(cursor)
        cursor += 1

    cand_ids = torch.tensor(cand_list, dtype=torch.int64)
    cand_count = int(cand_ids.shape[0])
    head_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 2026)
    w_cand = torch.randn((cand_count, D), generator=head_gen, dtype=torch.float32) * (D ** -0.5)
    cand_logits = (mean_h @ w_cand.t()) * 2.0

    # Boost next-token target; keep </think> suppressed on interior <think> positions where
    # next token is not </think> so teacher_close_logprob realistically exercises out-of-topK too.
    close_col = cand_set[int(close_id)]
    for t in range(L):
        nt = int(next_ids[t].item())
        if nt in cand_set:
            cand_logits[t, cand_set[nt]] += 4.0
        if bool(think_mask_t[t].item()) and nt != int(close_id):
            cand_logits[t, close_col] -= 6.0

    cand_lse = torch.logsumexp(cand_logits, dim=-1)
    rem_count = V - cand_count
    if rem_count > 0:
        bg_logit = cand_logits.min(dim=-1).values - 8.0
        tail_lse = bg_logit + math.log(float(rem_count))
        lse = torch.logaddexp(cand_lse, tail_lse)
    else:
        lse = cand_lse

    top_vals, top_cols = torch.topk(cand_logits, k=K, dim=-1, largest=True, sorted=True)
    top_ids = cand_ids[top_cols].to(torch.int32)
    top_lp = (top_vals - lse.unsqueeze(-1)).to(torch.float32)
    close_lp = (cand_logits[:, close_col] - lse).to(torch.float32)

    return {
        "h_prelude": h_prelude,
        "teacher_topk_ids": top_ids,
        "teacher_topk_logprobs": top_lp,
        "teacher_close_logprob": close_lp,
    }


# =============================================================================
# 5. JSONL Dataset Loading & PreludeCacheShard-Compatible Atomic Writer
# =============================================================================


def _load_jsonl_records(
    jsonl_path: Union[str, Path],
    *,
    max_seq_len: int,
    max_items: Optional[int],
    open_id: int,
    close_id: int,
    xhigh_min_think: int,
    ignore_index: int,
) -> List[Dict[str, Any]]:
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenized JSONL dataset not found: {p}")

    records: List[Dict[str, Any]] = []
    limit = None if max_items is None else int(max_items)
    if limit is not None and limit <= 0:
        raise ValueError(f"max_items must be >= 1 when set, got {max_items}")

    with open(p, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            raw_ids = obj.get("input_ids", obj.get("tokens"))
            if raw_ids is None:
                raise ValueError(f"{p}:{line_no}: record missing 'input_ids'")
            ids_list = [int(x) for x in raw_ids]
            if len(ids_list) < 2:
                raise ValueError(f"{p}:{line_no}: trace must have >= 2 tokens, got {len(ids_list)}")

            if "labels" in obj and obj["labels"] is not None:
                lbl_list = [int(x) for x in obj["labels"]]
                if len(lbl_list) != len(ids_list):
                    raise ValueError(
                        f"{p}:{line_no}: labels length ({len(lbl_list)}) != input_ids length ({len(ids_list)})"
                    )
            else:
                lbl_list = list(ids_list)
                prompt_len = int(obj.get("prompt_len", 0))
                for i in range(min(prompt_len, len(lbl_list))):
                    lbl_list[i] = int(ignore_index)

            if len(ids_list) > int(max_seq_len):
                ids_list = ids_list[: int(max_seq_len)]
                lbl_list = lbl_list[: int(max_seq_len)]

            ids_t = torch.tensor(ids_list, dtype=torch.int64)
            lbl_t = torch.tensor(lbl_list, dtype=torch.int64)

            think_count = count_think_interior_tokens(
                ids_t,
                open_id=open_id,
                close_id=close_id,
                labels=lbl_t,
                ignore_index=ignore_index,
            )[0]

            raw_effort = obj.get("effort", obj.get("reasoning_effort"))
            if raw_effort is None or str(raw_effort).strip().lower() in ("", "auto"):
                effort = bucket_reasoning_effort(think_count)
            else:
                effort = EffortBucket.normalize(str(raw_effort))

            masks = build_loss_masks(
                ids_t,
                lbl_t,
                effort_bucket=effort,
                open_id=open_id,
                close_id=close_id,
                xhigh_min_think=xhigh_min_think,
                ignore_index=ignore_index,
            )

            close_masked = int(
                ((lbl_t == int(close_id)) & (lbl_t != int(ignore_index)) & (~masks.ce_mask)).sum().item()
            )

            records.append(
                {
                    "ids": ids_list,
                    "ids_t": ids_t,
                    "lbl_t": lbl_t,
                    "effort": effort,
                    "think_count": int(think_count),
                    "think_mask": masks.think_mask,
                    "ce_mask": masks.ce_mask,
                    "xhigh_close_masked": close_masked > 0,
                }
            )
            if limit is not None and len(records) >= limit:
                break

    if not records:
        raise ValueError(f"JSONL dataset is empty: {p}")
    return records


def _load_sparkfold_engine_for_capture(
    *,
    model_dir: Union[str, Path],
    cand_tree: Union[str, Path],
    cand_ext: Union[str, Path],
    max_seq_len: int,
) -> Any:
    """Load stock T=1 SparkFold EXL3 engine with isolated ``TORCH_EXTENSIONS_DIR``."""
    ext_dir = Path(cand_ext)
    ext_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(ext_dir)
    os.environ["TF_LOOP_ENABLED"] = "0"
    for key, val in LIVE_CAPTURE_ENV.items():
        if key != "TF_LOOP_ENABLED":
            os.environ.setdefault(key, val)

    cand_src = str(Path(cand_tree).resolve() / "src")
    base_src = str(Path(DEFAULT_BASE_TREE).resolve() / "src")
    sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(base_src)]
    if cand_src not in sys.path:
        sys.path.insert(0, cand_src)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Live SparkFold prelude capture requires a CUDA GPU (use --synthetic-smoke on CPU)"
        )

    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine  # type: ignore[import-not-found]

    engine_cap = max(int(max_seq_len) + 64, 2048)
    return FlashNextEngine(
        Path(model_dir),
        depth=0,
        max_len=engine_cap,
        context_explicit=True,
        prefetch=False,
        graphs=False,
        streams=1,
    )


def _write_prelude_shard_atomic(
    out_shard_path: Union[str, Path],
    *,
    h_prelude: torch.Tensor,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    think_mask: torch.Tensor,
    ce_mask: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    teacher_close_logprob: torch.Tensor,
    core_start: int,
    hc_count: int,
    extra_meta: Mapping[str, Any],
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Atomically write a ``PreludeCacheShard``-compatible ``.safetensors`` + ``.json`` manifest.

    Uses ``PreludeCacheShard.write`` directly when it accepts ``teacher_close_logprob``,
    ``labels``, and ``ce_mask``; otherwise writes the identical safetensors/JSON schema
    atomically with all extended tensors included so both existing and updated readers work.
    """
    sf_path, json_path = _resolve_shard_paths(out_shard_path)

    bsz, seq_len, hc_hidden = (int(x) for x in h_prelude.shape)
    hidden_size = hc_hidden // int(hc_count)
    teacher_k = int(teacher_topk_ids.shape[-1])

    # Defensive check for finite floating tensors before writing anything to disk
    for name, ten in (
        ("h_prelude", h_prelude),
        ("teacher_topk_logprobs", teacher_topk_logprobs),
        ("teacher_close_logprob", teacher_close_logprob),
    ):
        if not bool(torch.isfinite(ten).all().item()):
            raise ValueError(f"Non-finite values detected in {name}")

    write_params = inspect.signature(PreludeCacheShard.write).parameters
    supports_extended = (
        "teacher_close_logprob" in write_params
        and "labels" in write_params
        and "ce_mask" in write_params
    )

    if supports_extended:
        call_kwargs: Dict[str, Any] = {
            "h_prelude": h_prelude,
            "input_ids": input_ids,
            "labels": labels,
            "think_mask": think_mask,
            "ce_mask": ce_mask,
            "teacher_topk_ids": teacher_topk_ids,
            "teacher_topk_logprobs": teacher_topk_logprobs,
            "teacher_close_logprob": teacher_close_logprob,
            "core_start": int(core_start),
            "hc_count": int(hc_count),
            "h_dtype": torch.bfloat16,
            "extra_meta": dict(extra_meta),
            "check_finite": True,
        }
        if "loss_mask" in write_params:
            call_kwargs["loss_mask"] = ce_mask
        sf_path = PreludeCacheShard.write(sf_path, **call_kwargs)
        json_path = sf_path.with_suffix(".json")
        sidecar: Dict[str, Any] = {}
        if json_path.is_file():
            with open(json_path, "r", encoding="utf-8") as f:
                sidecar = json.load(f)
    else:
        tensors: Dict[str, torch.Tensor] = {
            "h_prelude": h_prelude.detach().cpu().to(torch.bfloat16).contiguous(),
            "input_ids": input_ids.detach().cpu().to(torch.int64).contiguous(),
            "labels": labels.detach().cpu().to(torch.int32).contiguous(),
            "think_mask": think_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous(),
            "ce_mask": ce_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous(),
            "loss_mask": ce_mask.detach().cpu().to(torch.bool).to(torch.uint8).contiguous(),
            "teacher_topk_ids": teacher_topk_ids.detach().cpu().to(torch.int32).contiguous(),
            "teacher_topk_logprobs": teacher_topk_logprobs.detach().cpu().to(torch.float32).contiguous(),
            "teacher_close_logprob": teacher_close_logprob.detach().cpu().to(torch.float32).contiguous(),
        }
        header_meta: Dict[str, str] = {
            "schema_version": str(SHARD_SCHEMA_VERSION),
            "core_start": str(int(core_start)),
            "hidden_size": str(hidden_size),
            "hc_count": str(int(hc_count)),
            "num_samples": str(bsz),
            "seq_len": str(seq_len),
            "has_teacher_topk": "1",
            "teacher_topk": str(teacher_k),
            "has_teacher_close_logprob": "1",
            "has_labels": "1",
            "has_ce_mask": "1",
            "has_loss_mask": "1",
            "extra_json": json.dumps(dict(extra_meta), separators=(",", ":")),
        }
        _atomic_save_safetensors(tensors, sf_path, metadata=header_meta)
        sidecar = {
            "schema_version": SHARD_SCHEMA_VERSION,
            "core_start": int(core_start),
            "hidden_size": hidden_size,
            "hc_count": int(hc_count),
            "hc_hidden": hc_hidden,
            "num_samples": bsz,
            "seq_len": seq_len,
            "h_dtype": "torch.bfloat16",
            "has_teacher_topk": True,
            "teacher_topk": teacher_k,
            "has_teacher_close_logprob": True,
            "has_labels": True,
            "has_ce_mask": True,
            "has_loss_mask": True,
            "extra": dict(extra_meta),
        }

    sha256 = compute_file_sha256(sf_path)
    byte_size = int(sf_path.stat().st_size)

    sidecar.update(
        {
            "schema_version": int(sidecar.get("schema_version", SHARD_SCHEMA_VERSION)),
            "shard_path": str(sf_path),
            "manifest_path": str(json_path),
            "sha256": sha256,
            "byte_size": byte_size,
            "core_start": int(core_start),
            "hidden_size": hidden_size,
            "hc_count": int(hc_count),
            "hc_hidden": hc_hidden,
            "num_samples": bsz,
            "seq_len": seq_len,
            "has_teacher_topk": True,
            "teacher_topk": teacher_k,
            "has_teacher_close_logprob": True,
            "has_labels": True,
            "has_ce_mask": True,
            "has_loss_mask": True,
            "extra": dict(extra_meta),
        }
    )
    _atomic_write_json(json_path, sidecar)
    return sf_path, json_path, sidecar


def capture_dataset_to_shard(
    jsonl_path: Union[str, Path],
    out_shard_path: Union[str, Path],
    *,
    geometry: str = "G0",
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_items: Optional[int] = None,
    topk: int = DEFAULT_TOPK,
    synthetic_smoke: bool = False,
    model_dir: Union[str, Path] = DEFAULT_MODEL_DIR,
    cand_tree: Union[str, Path] = DEFAULT_CAND_TREE,
    cand_ext: Union[str, Path] = DEFAULT_CAND_EXT,
    head_chunk_rows: int = DEFAULT_HEAD_CHUNK_ROWS,
    pad_id: int = DEFAULT_PAD_ID,
    ignore_index: int = DEFAULT_IGNORE_INDEX,
    open_id: int = THINK_OPEN_ID,
    close_id: int = THINK_CLOSE_ID,
    xhigh_min_think: int = DEFAULT_XHIGH_MIN_THINK,
    seed: int = 42,
    hidden_size: Optional[int] = None,
    vocab_size: Optional[int] = None,
    mem_floor_gib: Optional[float] = None,
    engine: Optional[Any] = None,
    primitives: Optional[Mapping[str, Callable[..., Any]]] = None,
) -> Dict[str, Any]:
    """Capture frozen prelude states + exact ``T=1`` teacher targets for a JSONL dataset into one shard."""
    t0 = time.monotonic()
    geom = str(geometry).upper()
    if geom not in GEOMETRY_DOCKET:
        raise ValueError(
            f"Unknown geometry {geometry!r}; expected one of {tuple(GEOMETRY_DOCKET)}"
        )
    if int(max_seq_len) < 2:
        raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
    if int(topk) < 1:
        raise ValueError(f"topk must be >= 1, got {topk}")

    core_start = int(GEOMETRY_DOCKET[geom]["core_start"])
    core_end = int(GEOMETRY_DOCKET[geom]["core_end"])
    S = int(max_seq_len)

    records = _load_jsonl_records(
        jsonl_path,
        max_seq_len=S,
        max_items=max_items,
        open_id=open_id,
        close_id=close_id,
        xhigh_min_think=xhigh_min_think,
        ignore_index=ignore_index,
    )
    N = len(records)

    owns_engine = False
    active_engine = engine
    if not synthetic_smoke:
        if active_engine is None:
            active_engine = _load_sparkfold_engine_for_capture(
                model_dir=model_dir,
                cand_tree=cand_tree,
                cand_ext=cand_ext,
                max_seq_len=S,
            )
            owns_engine = True
        _, w = _unwrap_sparkfold_engine(active_engine)
        hc_count = int(w.cfg.streams)
        eff_hidden = int(w.cfg.hidden)
        eff_vocab = int(getattr(w.head, "n", getattr(w.cfg, "vocab", 248320)))
    else:
        hc_count = 4
        eff_hidden = DEFAULT_SYNTHETIC_HIDDEN if hidden_size is None else int(hidden_size)
        max_tok = max(max(r["ids"]) for r in records)
        eff_vocab = (
            max(248320, max_tok + 1, int(open_id) + 1, int(close_id) + 1)
            if vocab_size is None
            else int(vocab_size)
        )

    hc_hidden = hc_count * eff_hidden
    eff_topk = min(int(topk), eff_vocab)
    eff_mem_floor = (
        (0.0 if synthetic_smoke else 6.0)
        if mem_floor_gib is None
        else float(mem_floor_gib)
    )

    # Pre-allocate once so we NEVER double peak RAM via torch.stack on large GB10 shards.
    h_prelude = torch.zeros((N, S, hc_hidden), dtype=torch.bfloat16, device="cpu")
    input_ids_all = torch.full((N, S), int(pad_id), dtype=torch.int64, device="cpu")
    labels_all = torch.full((N, S), int(ignore_index), dtype=torch.int64, device="cpu")
    think_mask_all = torch.zeros((N, S), dtype=torch.bool, device="cpu")
    ce_mask_all = torch.zeros((N, S), dtype=torch.bool, device="cpu")
    teacher_topk_ids = (
        torch.arange(eff_topk, dtype=torch.int32, device="cpu")
        .view(1, 1, eff_topk)
        .expand(N, S, eff_topk)
        .clone()
    )
    teacher_topk_logprobs = torch.full(
        (N, S, eff_topk),
        -math.log(float(eff_topk)),
        dtype=torch.float32,
        device="cpu",
    )
    teacher_close_logprob = torch.full(
        (N, S),
        -math.log(float(eff_vocab)),
        dtype=torch.float32,
        device="cpu",
    )

    effort_counts: Dict[str, int] = {}
    xhigh_close_masked_count = 0
    total_real_tokens = 0
    captured_n = 0
    stopped_early_mem = False

    try:
        for i, rec in enumerate(records):
            L = len(rec["ids"])
            input_ids_all[i, :L].copy_(rec["ids_t"])
            labels_all[i, :L].copy_(rec["lbl_t"])
            think_mask_all[i, :L].copy_(rec["think_mask"])
            ce_mask_all[i, :L].copy_(rec["ce_mask"])

            if synthetic_smoke:
                seq_out = _capture_sequence_synthetic(
                    rec["ids_t"],
                    rec["think_mask"],
                    hc_count=hc_count,
                    hidden_size=eff_hidden,
                    vocab_size=eff_vocab,
                    topk=eff_topk,
                    open_id=open_id,
                    close_id=close_id,
                    seed=seed,
                    row_index=i,
                )
            else:
                seq_out = capture_sequence_with_sparkfold(
                    active_engine,
                    rec["ids"],
                    core_start=core_start,
                    topk=eff_topk,
                    close_id=close_id,
                    head_chunk_rows=head_chunk_rows,
                    primitives=primitives,
                )

            h_prelude[i, :L].copy_(seq_out["h_prelude"])
            teacher_topk_ids[i, :L].copy_(seq_out["teacher_topk_ids"])
            teacher_topk_logprobs[i, :L].copy_(seq_out["teacher_topk_logprobs"])
            teacher_close_logprob[i, :L].copy_(seq_out["teacher_close_logprob"])

            eff = str(rec["effort"])
            effort_counts[eff] = effort_counts.get(eff, 0) + 1
            if rec["xhigh_close_masked"]:
                xhigh_close_masked_count += 1
            total_real_tokens += L
            captured_n = i + 1

            if (not synthetic_smoke) and eff_mem_floor > 0.0 and captured_n < N:
                mem_gib = read_mem_available_gib()
                if captured_n == 1 or captured_n % 25 == 0:
                    dt_s = max(1e-6, time.monotonic() - t0)
                    print(
                        f"[capture_prelude_shard] {captured_n}/{N} ({dt_s:.1f}s, "
                        f"{total_real_tokens / dt_s:.0f} tok/s, "
                        f"MemAvail={mem_gib if mem_gib is not None else -1.0:.2f} GiB)",
                        flush=True,
                    )
                if mem_gib is not None and mem_gib < eff_mem_floor:
                    stopped_early_mem = True
                    print(
                        f"[capture_prelude_shard] MemAvailable={mem_gib:.2f} GiB < {eff_mem_floor:.2f} GiB "
                        f"after {captured_n}/{N} sequences; stopping cleanly and saving shard.",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
    finally:
        if owns_engine and active_engine is not None:
            del active_engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if captured_n < N:
        h_prelude = h_prelude[:captured_n].contiguous()
        input_ids_all = input_ids_all[:captured_n].contiguous()
        labels_all = labels_all[:captured_n].contiguous()
        think_mask_all = think_mask_all[:captured_n].contiguous()
        ce_mask_all = ce_mask_all[:captured_n].contiguous()
        teacher_topk_ids = teacher_topk_ids[:captured_n].contiguous()
        teacher_topk_logprobs = teacher_topk_logprobs[:captured_n].contiguous()
        teacher_close_logprob = teacher_close_logprob[:captured_n].contiguous()

    elapsed_s = round(time.monotonic() - t0, 3)
    extra_meta: Dict[str, Any] = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "geometry": geom,
        "core_start": core_start,
        "core_end": core_end,
        "dataset_path": str(jsonl_path),
        "model_dir": None if synthetic_smoke else str(model_dir),
        "cand_tree": None if synthetic_smoke else str(cand_tree),
        "cand_ext": None if synthetic_smoke else str(cand_ext),
        "synthetic_smoke": bool(synthetic_smoke),
        "vocab_size": eff_vocab,
        "pad_id": int(pad_id),
        "ignore_index": int(ignore_index),
        "open_id": int(open_id),
        "close_id": int(close_id),
        "xhigh_min_think": int(xhigh_min_think),
        "head_chunk_rows": int(head_chunk_rows),
        "effort_counts": effort_counts,
        "xhigh_close_masked_count": int(xhigh_close_masked_count),
        "total_real_tokens": int(total_real_tokens),
        "total_think_tokens": int(think_mask_all.sum().item()),
        "total_ce_tokens": int(ce_mask_all.sum().item()),
        "stopped_early_mem_floor": bool(stopped_early_mem),
        "elapsed_s": elapsed_s,
    }

    sf_path, json_path, manifest = _write_prelude_shard_atomic(
        out_shard_path,
        h_prelude=h_prelude,
        input_ids=input_ids_all,
        labels=labels_all,
        think_mask=think_mask_all,
        ce_mask=ce_mask_all,
        teacher_topk_ids=teacher_topk_ids,
        teacher_topk_logprobs=teacher_topk_logprobs,
        teacher_close_logprob=teacher_close_logprob,
        core_start=core_start,
        hc_count=hc_count,
        extra_meta=extra_meta,
    )

    return {
        "shard_path": str(sf_path),
        "manifest_path": str(json_path),
        "sha256": manifest["sha256"],
        "byte_size": manifest["byte_size"],
        "geometry": geom,
        "core_start": core_start,
        "core_end": core_end,
        "num_samples": captured_n,
        "seq_len": S,
        "hidden_size": eff_hidden,
        "hc_count": hc_count,
        "hc_hidden": hc_hidden,
        "teacher_topk": eff_topk,
        "synthetic_smoke": bool(synthetic_smoke),
        "effort_counts": effort_counts,
        "xhigh_close_masked_count": int(xhigh_close_masked_count),
        "total_real_tokens": int(total_real_tokens),
        "total_think_tokens": int(think_mask_all.sum().item()),
        "total_ce_tokens": int(ce_mask_all.sum().item()),
        "elapsed_s": elapsed_s,
    }


# =============================================================================
# 6. CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Capture frozen prelude states h_{core_start - 1} + exact T=1 teacher top-K & "
            "</think> logprobs into a PreludeCacheShard safetensors + JSON manifest."
        )
    )
    ap.add_argument("--dataset", required=True, help="Input tokenized JSONL trace dataset")
    ap.add_argument("--out", required=True, help="Output shard path (.safetensors; writes sibling .json)")
    ap.add_argument(
        "--geometry",
        default="G0",
        choices=sorted(GEOMETRY_DOCKET.keys()),
        help="Core Geometry Docket preset determining core_start (G0/G1=16, G2/G3=20; default: G0)",
    )
    ap.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN, help="Uniform sequence length S (default: 1024)")
    ap.add_argument("--max-items", type=int, default=None, help="Optional cap on number of traces to capture")
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK, help="Teacher top-K logprobs per position (default: 64)")
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run 100%% CPU-only deterministic mock capture without loading SparkFold or touching GPU",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="Path to SparkFold EXL3 model pack")
    ap.add_argument("--cand-tree", default=DEFAULT_CAND_TREE, help="Path to isolated worktrees/sparkfold-loop")
    ap.add_argument("--cand-ext", default=DEFAULT_CAND_EXT, help="Isolated TORCH_EXTENSIONS_DIR cache path")
    ap.add_argument(
        "--head-chunk-rows",
        type=int,
        default=DEFAULT_HEAD_CHUNK_ROWS,
        help="Row chunk size for lm_head log_softmax (default: 128; avoids [S, 248320] VRAM spike)",
    )
    ap.add_argument(
        "--xhigh-min-think",
        type=int,
        default=DEFAULT_XHIGH_MIN_THINK,
        help="Minimum BPE <think> interior tokens before allowing CE on </think> for xhigh traces (default: 2048)",
    )
    ap.add_argument("--pad-id", type=int, default=DEFAULT_PAD_ID, help="Padding token ID (default: 0)")
    ap.add_argument("--mem-floor-gib", type=float, default=None, help="Optional MemAvailable GiB floor on live capture")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for --synthetic-smoke")
    ap.add_argument(
        "--synthetic-hidden",
        type=int,
        default=DEFAULT_SYNTHETIC_HIDDEN,
        help="Per-stream hidden size in --synthetic-smoke mode (default: 64 -> hc_hidden=256)",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = capture_dataset_to_shard(
        args.dataset,
        args.out,
        geometry=args.geometry,
        max_seq_len=args.max_seq_len,
        max_items=args.max_items,
        topk=args.topk,
        synthetic_smoke=bool(args.synthetic_smoke),
        model_dir=args.model,
        cand_tree=args.cand_tree,
        cand_ext=args.cand_ext,
        head_chunk_rows=args.head_chunk_rows,
        pad_id=args.pad_id,
        xhigh_min_think=args.xhigh_min_think,
        seed=args.seed,
        hidden_size=args.synthetic_hidden if args.synthetic_smoke else None,
        mem_floor_gib=args.mem_floor_gib,
    )
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_BASE_TREE",
    "DEFAULT_CAND_EXT",
    "DEFAULT_CAND_TREE",
    "DEFAULT_HEAD_CHUNK_ROWS",
    "DEFAULT_IGNORE_INDEX",
    "DEFAULT_MAX_SEQ_LEN",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_PAD_ID",
    "DEFAULT_SYNTHETIC_HIDDEN",
    "DEFAULT_TOPK",
    "DEFAULT_XHIGH_MIN_THINK",
    "LIVE_CAPTURE_ENV",
    "SHARD_SCHEMA_VERSION",
    "build_arg_parser",
    "capture_dataset_to_shard",
    "capture_sequence_with_sparkfold",
    "compute_file_sha256",
    "extract_chunked_head_logprobs",
    "main",
    "read_mem_available_gib",
]
