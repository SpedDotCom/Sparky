#!/usr/bin/env python3
"""Phase 3 looped 4-stream capture tool for RTX 5090 speculative-overlap MTP calibration.

Captures pre-mixer 4-stream hidden states (``streams`` ``[S, hc_count * hidden_size]`` BF16,
matching SparkFold's ``[T, 10240]`` schema), token IDs (``int32``), sparse top-K (``K=64``)
target logit IDs + values + full-vocab ``lse``, and ``<think>`` token masks from a looped
(``T=2/3``) SparkFold engine — or from a deterministic CPU synthetic generator in
``--synthetic`` / ``--dry-run`` mode for unit testing.

Writes a portable shard directory::

    <out_dir>/
      manifest.json                 # LoopConfig provenance, adapter SHA256, shard index
      shards/
        shard_00000.safetensors     # streams, tokens, top_i, top_v, lse, think_mask, ...
        shard_00001.safetensors

This directory is directly consumable by ``training/train_mtp_overlap_5090.py`` and safe to
``rsync`` directly to a secondary GPU host without copying the full EXL3 model.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flash_loop.checkpoint import inspect_checkpoint
from flash_loop.config import LoopConfig
from training.qwen38_tokens import QWEN38_ARCH_PROFILE, QWEN38_GEOMETRY_DOCKET as GEOMETRY_DOCKET
from flash_loop.guards import compute_thinking_token_mask
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID


CAPTURE_SCHEMA_VERSION: int = 1
CAPTURE_FORMAT: str = "flash-loop-mtp-streams"
DEFAULT_TOPK: int = 64
DEFAULT_MAXREC: int = 2048 + 8
DEFAULT_HEAD_ROWS: int = 512

REQUIRED_SHARD_TENSORS: Tuple[str, ...] = (
    "streams",
    "tokens",
    "top_i",
    "top_v",
    "lse",
    "think_mask",
    "gen_mask",
    "seq_ids",
    "positions",
)


# =============================================================================
# 1. Provenance, SHA256 & Validation Helpers
# =============================================================================


def compute_file_sha256(path: Union[str, Path], chunk_bytes: int = 1 << 20) -> str:
    """Compute hex SHA256 digest of a file in streaming chunks (tiny RAM)."""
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


def build_loop_provenance(
    cfg: LoopConfig,
    *,
    adapter_path: Optional[Union[str, Path]] = None,
    adapter_sha256: Optional[str] = None,
    model_dir: Optional[Union[str, Path]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build canonical loop-adapter provenance metadata for shard & MTP head tracing."""
    resolved_adapter: Optional[str] = None
    sha = adapter_sha256
    if adapter_path is not None:
        ap = Path(adapter_path)
        resolved_adapter = str(ap)
        if sha is None and ap.is_file():
            sha = compute_file_sha256(ap)

    prov: Dict[str, Any] = {
        "schema_version": CAPTURE_SCHEMA_VERSION,
        "format": CAPTURE_FORMAT,
        "geometry_id": str(cfg.geometry_id or "custom"),
        "core_start": int(cfg.core_start),
        "core_end": int(cfg.core_end),
        "num_passes": int(cfg.num_passes),
        "kv_mode": str(cfg.kv_mode),
        "loop_span": str(cfg.loop_span),
        "k_loop": int(cfg.k_loop) if cfg.k_loop is not None else None,
        "mode": str(cfg.mode),
        "exit_tau": float(cfg.exit_tau) if cfg.exit_tau is not None else None,
        "loopcd_beta": float(cfg.loopcd_beta),
        "hidden_size": int(cfg.hidden_size),
        "hc_count": int(cfg.hc_count),
        "hc_hidden": int(cfg.hc_hidden),
        "vocab_size": int(cfg.vocab_size),
        "model_dir": str(model_dir) if model_dir is not None else None,
        "adapter_path": resolved_adapter,
        "adapter_sha256": sha if sha is not None else "none",
        "loop_config": cfg.to_dict(),
    }
    if extra:
        prov["extra"] = dict(extra)
    return prov


def _provenance_header_meta(
    provenance: Mapping[str, Any],
    *,
    topk: int,
    synthetic: bool,
    uid: Optional[str] = None,
    split: str = "train",
    kind: str = "general",
) -> Dict[str, str]:
    """Serialize provenance fields into flat string-to-string safetensors header metadata."""
    hdr: Dict[str, str] = {
        "schema_version": str(CAPTURE_SCHEMA_VERSION),
        "format": CAPTURE_FORMAT,
        "synthetic": "true" if synthetic else "false",
        "geometry_id": str(provenance.get("geometry_id", "custom")),
        "core_start": str(provenance.get("core_start", "")),
        "core_end": str(provenance.get("core_end", "")),
        "num_passes": str(provenance.get("num_passes", 1)),
        "kv_mode": str(provenance.get("kv_mode", "full_pass")),
        "loop_span": str(provenance.get("loop_span", "all")),
        "k_loop": "none" if provenance.get("k_loop") is None else str(provenance["k_loop"]),
        "mode": str(provenance.get("mode", "gated_workspace")),
        "hidden_size": str(provenance.get("hidden_size", 2560)),
        "hc_count": str(provenance.get("hc_count", 4)),
        "hc_hidden": str(provenance.get("hc_hidden", 10240)),
        "vocab_size": str(provenance.get("vocab_size", 248320)),
        "adapter_sha256": str(provenance.get("adapter_sha256", "none")),
        "topk": str(int(topk)),
        "split": str(split),
        "kind": str(kind),
    }
    if uid is not None:
        hdr["uid"] = str(uid)
    if provenance.get("adapter_path"):
        hdr["adapter_path"] = str(provenance["adapter_path"])
    if provenance.get("model_dir"):
        hdr["model_dir"] = str(provenance["model_dir"])
    if "loop_config" in provenance:
        hdr["loop_config_json"] = json.dumps(provenance["loop_config"], separators=(",", ":"))
    return hdr


def validate_stream_tensors(
    tensors: Mapping[str, torch.Tensor],
    *,
    expected_hc_hidden: Optional[int] = None,
    expected_topk: Optional[int] = None,
    vocab_size: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Validate shapes, dtypes, finiteness, and probability invariants of a stream shard.

    Returns ``(num_tokens, hc_hidden, topk)``.
    """
    missing = [k for k in REQUIRED_SHARD_TENSORS if k not in tensors]
    if missing:
        raise ValueError(f"Stream shard missing required tensors: {missing}")

    streams = tensors["streams"]
    tokens = tensors["tokens"]
    top_i = tensors["top_i"]
    top_v = tensors["top_v"]
    lse = tensors["lse"]
    think_mask = tensors["think_mask"]
    gen_mask = tensors["gen_mask"]
    seq_ids = tensors["seq_ids"]
    positions = tensors["positions"]

    if streams.ndim != 2:
        raise ValueError(f"streams must be 2D [S, hc_hidden], got shape {tuple(streams.shape)}")
    S, hc_hidden = int(streams.shape[0]), int(streams.shape[1])
    if S <= 0:
        raise ValueError("Stream shard must contain at least 1 token row")
    if expected_hc_hidden is not None and hc_hidden != int(expected_hc_hidden):
        raise ValueError(f"streams dim {hc_hidden} != expected {expected_hc_hidden}")
    if streams.dtype != torch.bfloat16:
        raise ValueError(f"streams dtype must be bfloat16, got {streams.dtype}")

    for name, t in (
        ("tokens", tokens),
        ("lse", lse),
        ("think_mask", think_mask),
        ("gen_mask", gen_mask),
        ("seq_ids", seq_ids),
        ("positions", positions),
    ):
        if t.shape != (S,):
            raise ValueError(f"{name} shape {tuple(t.shape)} != ({S},)")

    if top_i.ndim != 2 or top_v.ndim != 2 or top_i.shape != top_v.shape or top_i.shape[0] != S:
        raise ValueError(
            f"top_i {tuple(top_i.shape)} and top_v {tuple(top_v.shape)} must match ({S}, K)"
        )
    K = int(top_i.shape[1])
    if K <= 0:
        raise ValueError("topk must be >= 1")
    if expected_topk is not None and K != int(expected_topk):
        raise ValueError(f"topk {K} != expected {expected_topk}")

    for name, t in (("streams", streams), ("top_v", top_v), ("lse", lse)):
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Non-finite values detected in {name}")

    if vocab_size is not None:
        v_lim = int(vocab_size)
        if int(tokens.min().item()) < 0 or int(tokens.max().item()) >= v_lim:
            raise ValueError(f"tokens out of range [0, {v_lim})")
        if int(top_i.min().item()) < 0 or int(top_i.max().item()) >= v_lim:
            raise ValueError(f"top_i out of range [0, {v_lim})")

    top_max = top_v.float().max(dim=-1).values
    if bool((lse.float() + 1e-3 < top_max).any().item()):
        raise ValueError("Invalid lse: found lse < max(top_v)")

    prob_sum = torch.exp(top_v.float() - lse.float().unsqueeze(-1)).sum(dim=-1)
    if bool((prob_sum > 1.0 + 1e-3).any().item()):
        raise ValueError(
            f"Invalid top_v/lse: sparse probability sum exceeds 1.0 (max={float(prob_sum.max().item()):.6f})"
        )

    return S, hc_hidden, K


# =============================================================================
# 2. Portable .safetensors + manifest.json Shard I/O
# =============================================================================


def write_stream_shard(
    out_dir: Union[str, Path],
    shard_idx: int,
    record: Mapping[str, Any],
    provenance: Mapping[str, Any],
    *,
    synthetic: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    """Write one stream shard to ``<out_dir>/shards/shard_XXXXX.safetensors``."""
    root = Path(out_dir)
    shards_dir = root / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    shard_id = f"shard_{int(shard_idx):05d}"
    rel_file = f"shards/{shard_id}.safetensors"
    shard_path = root / rel_file

    def _as_tensor(val: Any, dtype: torch.dtype) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().to(dtype=dtype).contiguous()
        return torch.as_tensor(val, dtype=dtype).cpu().contiguous()

    streams = _as_tensor(record["streams"], torch.bfloat16)
    tokens = _as_tensor(record["tokens"], torch.int32)
    top_i = _as_tensor(record["top_i"], torch.int32)
    top_v = _as_tensor(record["top_v"], torch.float32)
    lse = _as_tensor(record["lse"], torch.float32)
    think_mask = _as_tensor(record["think_mask"], torch.uint8)
    gen_mask = _as_tensor(record["gen_mask"], torch.uint8)
    seq_ids = _as_tensor(record["seq_ids"], torch.int32)
    positions = _as_tensor(record["positions"], torch.int32)

    tensors: Dict[str, torch.Tensor] = {
        "streams": streams,
        "tokens": tokens,
        "top_i": top_i,
        "top_v": top_v,
        "lse": lse,
        "think_mask": think_mask,
        "gen_mask": gen_mask,
        "seq_ids": seq_ids,
        "positions": positions,
    }

    if verify:
        validate_stream_tensors(
            tensors,
            expected_hc_hidden=int(provenance["hc_hidden"]) if "hc_hidden" in provenance else None,
            vocab_size=int(provenance["vocab_size"]) if "vocab_size" in provenance else None,
        )

    rec_meta = dict(record.get("meta") or {})
    uid = str(rec_meta.get("uid", shard_id))
    split = str(rec_meta.get("split", "train"))
    kind = str(rec_meta.get("kind", "synthetic" if synthetic else "captured"))

    header_meta = _provenance_header_meta(
        provenance,
        topk=int(top_i.shape[1]),
        synthetic=synthetic,
        uid=uid,
        split=split,
        kind=kind,
    )
    save_file(tensors, str(shard_path), metadata=header_meta)

    uniq_seq, seq_counts = torch.unique_consecutive(seq_ids, return_counts=True)
    seq_lengths = [int(c) for c in seq_counts.tolist()]

    entry: Dict[str, Any] = {
        "shard_id": shard_id,
        "file": rel_file,
        "uid": uid,
        "split": split,
        "kind": kind,
        "num_tokens": int(streams.shape[0]),
        "num_sequences": int(uniq_seq.numel()),
        "seq_lengths": seq_lengths,
        "topk": int(top_i.shape[1]),
        "hc_hidden": int(streams.shape[1]),
        "think_tokens": int((think_mask > 0).sum().item()),
        "gen_tokens": int((gen_mask > 0).sum().item()),
        "prompt_len": int(rec_meta.get("prompt_len", 0)),
        "row0": int(rec_meta.get("row0", 0)),
        "byte_size": int(shard_path.stat().st_size),
        "sha256": compute_file_sha256(shard_path),
    }
    return entry


def write_manifest(
    out_dir: Union[str, Path],
    shard_entries: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
    *,
    topk: int,
    synthetic: bool,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Write top-level portable ``manifest.json`` for the captured shard directory."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "schema_version": CAPTURE_SCHEMA_VERSION,
        "format": CAPTURE_FORMAT,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "synthetic": bool(synthetic),
        "topk": int(topk),
        "num_shards": len(shard_entries),
        "total_tokens": sum(int(e["num_tokens"]) for e in shard_entries),
        "total_think_tokens": sum(int(e.get("think_tokens", 0)) for e in shard_entries),
        "total_gen_tokens": sum(int(e.get("gen_tokens", 0)) for e in shard_entries),
        "loop_provenance": dict(provenance),
        "shards": [dict(e) for e in shard_entries],
    }
    if extra:
        manifest["extra"] = dict(extra)
    manifest_path = root / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest_path


def load_manifest(shard_dir: Union[str, Path]) -> Dict[str, Any]:
    """Load and lightly validate ``manifest.json`` from a capture shard directory."""
    p = Path(shard_dir)
    manifest_path = p if p.is_file() else (p / "manifest.json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Capture manifest not found: {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("format") != CAPTURE_FORMAT:
        raise ValueError(
            f"Unsupported capture manifest format {manifest.get('format')!r}; expected {CAPTURE_FORMAT!r}"
        )
    return manifest


def load_stream_shard(
    shard_path: Union[str, Path],
    *,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, str]]:
    """Load one ``.safetensors`` stream shard and its header provenance metadata.

    Returns ``(tensors, header_metadata)`` with ``think_mask`` and ``gen_mask`` restored to
    ``torch.bool`` while preserving ``streams`` (BF16), ``tokens`` (int32), ``top_i`` (int32),
    ``top_v`` (float32), ``lse`` (float32), ``seq_ids`` (int32), and ``positions`` (int32).
    """
    p = Path(shard_path)
    if not p.is_file():
        raise FileNotFoundError(f"Stream shard not found: {p}")
    with safe_open(str(p), framework="pt", device="cpu") as f:
        header_meta = dict(f.metadata() or {})
    raw = load_file(str(p), device=str(device))
    out: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k in ("think_mask", "gen_mask"):
            out[k] = v.to(dtype=torch.bool)
        else:
            out[k] = v
    return out, header_meta


def load_capture_dataset(
    shard_dir: Union[str, Path],
    *,
    splits: Optional[Sequence[str]] = None,
    device: Union[str, torch.device] = "cpu",
    verify_sha256: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Load manifest + shard records from a capture shard directory."""
    root = Path(shard_dir)
    if root.is_file():
        root = root.parent
    manifest = load_manifest(root)
    allowed_splits = set(splits) if splits is not None else None
    loaded: List[Dict[str, Any]] = []
    for entry in manifest.get("shards", []):
        if allowed_splits is not None and entry.get("split", "train") not in allowed_splits:
            continue
        sp = root / entry["file"]
        if verify_sha256 and "sha256" in entry:
            actual = compute_file_sha256(sp)
            if actual != entry["sha256"]:
                raise ValueError(
                    f"Shard SHA256 mismatch for {sp}: expected {entry['sha256']}, got {actual}"
                )
        tensors, hdr = load_stream_shard(sp, device=device)
        loaded.append(
            {
                "entry": dict(entry),
                "path": str(sp),
                "tensors": tensors,
                "header_metadata": hdr,
            }
        )
    return manifest, loaded


# =============================================================================
# 3. Deterministic Synthetic Stream Generator (--synthetic / --dry-run)
# =============================================================================


def _synthetic_think_token_ids(vocab_size: int) -> Tuple[int, int]:
    """Return ``(think_open_id, think_close_id)`` fitting inside ``vocab_size``."""
    if vocab_size > max(THINK_OPEN_ID, THINK_CLOSE_ID):
        return THINK_OPEN_ID, THINK_CLOSE_ID
    if vocab_size < 8:
        raise ValueError(f"vocab_size must be >= 8 for synthetic capture, got {vocab_size}")
    return vocab_size - 2, vocab_size - 1


def generate_synthetic_stream_record(
    cfg: LoopConfig,
    *,
    seq_len: int = 64,
    num_seqs: int = 2,
    topk: int = DEFAULT_TOPK,
    seed: int = 0,
    prompt_len: Optional[int] = None,
    think_fraction: float = 0.4,
    split: str = "train",
    uid: str = "synth_00000",
    teacher_embed: Optional[torch.Tensor] = None,
    teacher_head: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Generate a deterministic, learnable synthetic looped 4-stream shard record on CPU.

    Produces coherent token transitions with explicit ``<think>...</think>`` spans,
    4-stream BF16 hidden states ``[S, hc_count * hidden_size]``, and exact sparse top-K
    target logits + full-vocab ``lse`` so downstream MTP overlap training reduces loss and
    increases expected speculative acceptance cleanly on CPU.
    """
    if seq_len < 8:
        raise ValueError(f"seq_len must be >= 8, got {seq_len}")
    if num_seqs < 1:
        raise ValueError(f"num_seqs must be >= 1, got {num_seqs}")

    V = int(cfg.vocab_size)
    D = int(cfg.hidden_size)
    S_hc = int(cfg.hc_count)
    K = min(int(topk), V)
    think_open, think_close = _synthetic_think_token_ids(V)
    content_vocab = min(V - 2, think_open)

    p_len = max(2, seq_len // 4) if prompt_len is None else min(int(prompt_len), seq_len - 4)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # Build structured token sequences containing prompt -> <think>...</think> -> visible reply.
    # Deterministic cyclic bigram transitions inside active buckets make multi-step MTP rollouts learnable.
    active_span = min(content_vocab, max(K, 32))
    seq_token_list: List[torch.Tensor] = []
    seq_id_list: List[torch.Tensor] = []
    pos_list: List[torch.Tensor] = []
    gen_mask_list: List[torch.Tensor] = []

    for s_idx in range(num_seqs):
        toks = torch.empty((seq_len,), dtype=torch.int64)
        start_tok = int(torch.randint(0, active_span, (1,), generator=gen).item())
        stride = 1 + (s_idx % max(1, min(5, active_span - 1)))
        for t in range(seq_len):
            toks[t] = (start_tok + t * stride) % active_span

        reply_len = seq_len - p_len
        think_len = max(2, min(reply_len - 2, int(round(reply_len * float(think_fraction)))))
        t_open_pos = p_len
        t_close_pos = min(seq_len - 2, t_open_pos + think_len)
        toks[t_open_pos] = think_open
        toks[t_close_pos] = think_close

        gmask = torch.zeros((seq_len,), dtype=torch.bool)
        gmask[p_len:] = True

        seq_token_list.append(toks)
        seq_id_list.append(torch.full((seq_len,), s_idx, dtype=torch.int32))
        pos_list.append(torch.arange(seq_len, dtype=torch.int32))
        gen_mask_list.append(gmask)

    tokens = torch.cat(seq_token_list, dim=0)  # [total_S] int64
    seq_ids = torch.cat(seq_id_list, dim=0)
    positions = torch.cat(pos_list, dim=0)
    gen_mask = torch.cat(gen_mask_list, dim=0)
    total_S = int(tokens.shape[0])

    # Compute exact <think> mask using flash_loop.guards with sequence-boundary resets!
    seq_start_mask = positions == 0
    think_mask = compute_thinking_token_mask(
        tokens,
        think_start_id=think_open,
        think_end_id=think_close,
        seq_start_mask=seq_start_mask,
        default_thinking=False,
        include_end_token=True,
    )

    # Construct coherent 4-stream BF16 hidden states correlated with tokens + <think> state
    if teacher_embed is not None and teacher_embed.shape == (V, D):
        base_emb = teacher_embed.detach().cpu().float()[tokens]
    else:
        # Low-memory hash-projected token basis (avoids allocating [248320, 2560] on CPU!)
        basis_gen = torch.Generator(device="cpu").manual_seed(1337)
        basis_size = min(V, 1024)
        basis = torch.randn((basis_size, D), generator=basis_gen, dtype=torch.float32) * (D ** -0.5)
        base_emb = basis[tokens % basis_size]

    stream_scales = torch.linspace(0.85, 1.15, S_hc, dtype=torch.float32).view(1, S_hc, 1)
    noise = torch.randn((total_S, S_hc, D), generator=gen, dtype=torch.float32) * 0.05
    think_shift = think_mask.float().view(total_S, 1, 1) * 0.15
    streams_f32 = (base_emb.unsqueeze(1) * stream_scales + think_shift + noise).reshape(total_S, S_hc * D)
    streams = streams_f32.to(torch.bfloat16)

    # Next-token targets within each sequence (clamped at sequence end)
    next_tokens = tokens.clone()
    for s_idx in range(num_seqs):
        off = s_idx * seq_len
        next_tokens[off : off + seq_len - 1] = tokens[off + 1 : off + seq_len]
        next_tokens[off + seq_len - 1] = (tokens[off + seq_len - 1] + 1) % active_span

    mean_stream = streams.float().view(total_S, S_hc, D).mean(dim=1)  # [total_S, D]

    if V <= 4096:
        if teacher_head is not None and teacher_head.shape == (V, D):
            w_head = teacher_head.detach().cpu().float()
        else:
            head_gen = torch.Generator(device="cpu").manual_seed(2026)
            w_head = torch.randn((V, D), generator=head_gen, dtype=torch.float32) * (D ** -0.5)
        logits_full = (mean_stream @ w_head.t()) * 2.0
        # Add strong structured next-token target peak + secondary neighbor peak for realistic entropy
        row_idx = torch.arange(total_S)
        logits_full[row_idx, next_tokens] += 4.5
        alt_tokens = (next_tokens + 1) % active_span
        logits_full[row_idx, alt_tokens] += 2.0
        top_v, top_i = torch.topk(logits_full, K, dim=-1)
        lse = torch.logsumexp(logits_full, dim=-1)
    else:
        # Large-vocab (e.g. 248,320) memory-safe exact sparse top-K + analytical tail LSE (< 10 MiB RAM!)
        cand_count = min(V, max(K * 2, 256))
        cand_ids = torch.arange(cand_count, dtype=torch.int64)
        # Ensure special think tokens appear in candidate pool
        cand_ids[-2] = think_open
        cand_ids[-1] = think_close
        head_gen = torch.Generator(device="cpu").manual_seed(2026)
        w_cand = torch.randn((cand_count, D), generator=head_gen, dtype=torch.float32) * (D ** -0.5)
        cand_logits = (mean_stream @ w_cand.t()) * 2.0
        # Map next_tokens into candidate pool columns cleanly
        tok_to_col = {int(tid): c for c, tid in enumerate(cand_ids.tolist())}
        for r in range(total_S):
            nt = int(next_tokens[r].item())
            if nt in tok_to_col:
                cand_logits[r, tok_to_col[nt]] += 4.5
            at = int((nt + 1) % active_span)
            if at in tok_to_col:
                cand_logits[r, tok_to_col[at]] += 2.0
        top_v, top_col = torch.topk(cand_logits, K, dim=-1)
        top_i = cand_ids[top_col]
        cand_lse = torch.logsumexp(cand_logits, dim=-1)
        rem_count = V - cand_count
        if rem_count > 0:
            bg_logit = cand_logits.min(dim=-1).values - 8.0
            tail_lse = bg_logit + math.log(float(rem_count))
            lse = torch.logaddexp(cand_lse, tail_lse)
        else:
            lse = cand_lse

    return {
        "streams": streams,
        "tokens": tokens.to(torch.int32),
        "top_i": top_i.to(torch.int32),
        "top_v": top_v.to(torch.float32),
        "lse": lse.to(torch.float32),
        "think_mask": think_mask,
        "gen_mask": gen_mask,
        "seq_ids": seq_ids,
        "positions": positions,
        "meta": {
            "uid": uid,
            "split": split,
            "kind": "synthetic",
            "prompt_len": p_len,
            "row0": 0,
        },
    }


def generate_synthetic_shard_dir(
    out_dir: Union[str, Path],
    cfg: LoopConfig,
    *,
    num_shards: int = 2,
    seqs_per_shard: int = 2,
    seq_len: int = 64,
    topk: int = DEFAULT_TOPK,
    seed: int = 42,
    adapter_path: Optional[Union[str, Path]] = None,
    adapter_sha256: Optional[str] = None,
    teacher_embed: Optional[torch.Tensor] = None,
    teacher_head: Optional[torch.Tensor] = None,
) -> Path:
    """Generate a full portable synthetic shard directory (``shards/*.safetensors`` + ``manifest.json``)."""
    prov = build_loop_provenance(
        cfg,
        adapter_path=adapter_path,
        adapter_sha256=adapter_sha256,
    )
    eff_topk = min(int(topk), int(cfg.vocab_size))
    entries: List[Dict[str, Any]] = []
    for idx in range(int(num_shards)):
        rec = generate_synthetic_stream_record(
            cfg,
            seq_len=seq_len,
            num_seqs=seqs_per_shard,
            topk=eff_topk,
            seed=int(seed) + idx * 101,
            split="train",
            uid=f"synth_{idx:05d}",
            teacher_embed=teacher_embed,
            teacher_head=teacher_head,
        )
        entries.append(write_stream_shard(out_dir, idx, rec, prov, synthetic=True, verify=True))
    return write_manifest(out_dir, entries, prov, topk=eff_topk, synthetic=True)


# =============================================================================
# 4. Live Looped SparkFold Capture Path (T = 2/3, GPU)
# =============================================================================


def _ensure_sparkfold_on_path(sparkfold_src: Optional[Union[str, Path]] = None) -> Path:
    """Resolve external runtime engine ``src/`` directory (via argument or ``SPARKFOLD_ENGINE_SRC``)."""
    candidates: List[Path] = []
    if sparkfold_src is not None:
        candidates.append(Path(sparkfold_src))
    env_src = os.environ.get("SPARKFOLD_ENGINE_SRC", "").strip()
    if env_src:
        candidates.append(Path(env_src))
    candidates.append(_REPO_ROOT / "src")
    for c in candidates:
        if c.is_dir():
            s = str(c)
            if s not in sys.path:
                sys.path.insert(0, s)
            return c
    raise FileNotFoundError(
        f"SparkFold src directory not found in {[str(c) for c in candidates]}"
    )


def _plan_uniform_think_chunks(
    full_think: torch.Tensor,
    end: int,
    max_chunk: int,
    *,
    think_only: bool,
) -> List[Tuple[int, int, bool]]:
    """Split ``[0, end)`` into contiguous chunks uniform in ``in_think`` (<= ``max_chunk`` rows).

    Under ``R1`` (``think_only=True``), splitting at ``False <-> True`` boundaries guarantees:
      1. Prompt & visible spans execute strictly at scalar ``in_think=False`` (bit-exact ``T=1``).
      2. ``<think>`` spans execute strictly at scalar ``in_think=True`` AFTER seeding Pass-1..T-1
         GDN states from Pass-0's committed prompt state — matching live R1 decode 100%!
    """
    end_i = int(end)
    step = max(1, int(max_chunk))
    if end_i <= 0:
        return []
    if not think_only:
        return [(s0, min(end_i, s0 + step), True) for s0 in range(0, end_i, step)]

    flags = [bool(x) for x in full_think[:end_i].tolist()]
    out: List[Tuple[int, int, bool]] = []
    pos = 0
    while pos < end_i:
        cur_flag = flags[pos]
        run_end = pos + 1
        while run_end < end_i and flags[run_end] == cur_flag and (run_end - pos) < step:
            run_end += 1
        out.append((pos, run_end, cur_flag))
        pos = run_end
    return out


def _teacher_force_looped_sequence(
    fe: Any,
    runtime: Any,
    seq: Sequence[int],
    *,
    prompt_len: int = 0,
    row0: int = 0,
    topk: int = DEFAULT_TOPK,
    max_rec: int = DEFAULT_MAXREC,
    head_rows: int = DEFAULT_HEAD_ROWS,
    uid: str = "seq_00000",
    split: str = "train",
    kind: str = "captured",
) -> Dict[str, Any]:
    """Teacher-force one token sequence through looped SparkFold and capture 4-stream h + top-K + lse."""
    from tensorfold.families.qwen4_exp.cuda.forward import (  # type: ignore[import-not-found]
        _mm,
        _readout,
        _writeback,
        commit,
        stage,
    )
    from backends.sparkfold_hook import LoopPassState, looped_compute

    e, w = fe.e, fe.w
    st, pb = e.st, e.pbuf
    end = min(len(seq), int(row0) + int(max_rec))
    N = end - int(row0)
    if N <= 0:
        raise ValueError(f"Empty capture window for {uid}: len(seq)={len(seq)}, row0={row0}")

    hc_hidden = int(w.cfg.streams * w.cfg.hidden)
    streams_buf = torch.empty((N, hc_hidden), dtype=torch.bfloat16, device="cpu")
    top_v_buf = torch.empty((N, topk), dtype=torch.float32, device="cpu")
    top_i_buf = torch.empty((N, topk), dtype=torch.int32, device="cpu")
    lse_buf = torch.empty((N,), dtype=torch.float32, device="cpu")
    head_out = torch.empty((head_rows, w.head.n), dtype=torch.bfloat16, device="cuda")

    full_toks = torch.tensor(seq[:end], dtype=torch.long, device="cpu")
    full_think = compute_thinking_token_mask(
        full_toks,
        think_start_id=THINK_OPEN_ID,
        think_end_id=THINK_CLOSE_ID,
        default_thinking=False,
        include_end_token=False,
    )

    def _finish_all(weights: Any, mixer: Any, b: Any, R: int, pending: Any, *, logits: bool = False, ends: Sequence[int] = ()) -> None:
        c = weights.cfg
        b.streams[:R].copy_(b.h[:R])
        _writeback(b.streams, b, R, c, pending)
        _readout(mixer, b, b.streams, R, c.eps, c.streams, c.low, None)

    kv_factory = None
    scratch_factory = None
    try:
        from tensorfold.families.qwen4_exp.cuda import gdn as gdn_mod  # type: ignore[import-not-found]
        from tensorfold.families.qwen4_exp.cuda import kvcache  # type: ignore[import-not-found]

        kv_factory = kvcache.KVCache
        scratch_factory = gdn_mod.GDNScratch
    except ImportError:
        pass

    e.reset()
    loop_state = getattr(st, "loop_state", None)
    if runtime is not None and runtime.is_active:
        if loop_state is None:
            loop_state = LoopPassState.from_sparkfold_state(
                st,
                runtime.cfg,
                max_rows=int(getattr(e, "prefill_rows", 512)),
                kv_factory=kv_factory,
                scratch_factory=scratch_factory,
            )
            st.loop_state = loop_state
        else:
            loop_state.reset()
        if isinstance(getattr(w, "meta", None), dict):
            w.meta["loop_runtime"] = runtime
    else:
        loop_state = None
        if hasattr(st, "loop_state"):
            st.loop_state = None

    is_think_only = bool(runtime is not None and runtime.cfg.loop_span == "think_only")
    chunk_plan = _plan_uniform_think_chunks(
        full_think, end, int(e.prefill_rows), think_only=is_think_only
    )

    with torch.no_grad():
        for s0, s1, in_think in chunk_plan:
            chunk = list(seq[s0:s1])
            segs = stage(w, pb, [(st, chunk)])
            R = int(segs[-1][2])

            # Match live R1 decode RT-01: seed extra-pass GDN states from committed Pass-0 state
            # immediately upon entering a <think> span (False -> True transition)!
            if (
                in_think
                and loop_state is not None
                and not loop_state._gdn_synced_in_think
            ):
                loop_state.seed_gdn_from_base(st)

            looped_compute(
                runtime,
                w,
                segs,
                pb,
                logits=False,
                in_think=in_think,
                loop_state=loop_state,
                finish_fn=_finish_all,
            )

            keep0 = max(0, int(row0) - s0)
            if keep0 < R:
                dst_a = s0 + keep0 - int(row0)
                dst_b = s0 + R - int(row0)
                streams_buf[dst_a:dst_b].copy_(pb.streams[keep0:R].cpu())
                for r0 in range(0, R, head_rows):
                    r1 = min(R, r0 + head_rows)
                    if r1 <= keep0:
                        continue
                    lg = _mm(pb.mixed[r0:r1], w.head, pb.xs_mixed[r0:r1], head_out[: r1 - r0], pb)
                    q0 = max(r0, keep0)
                    lf = lg[q0 - r0 :].float()
                    v, idx = torch.topk(lf, topk, dim=-1)
                    sl = slice(s0 + q0 - int(row0), s0 + r1 - int(row0))
                    top_v_buf[sl].copy_(v.cpu())
                    top_i_buf[sl].copy_(idx.to(torch.int32).cpu())
                    lse_buf[sl].copy_(torch.logsumexp(lf, dim=-1).cpu())

            commit(w, st, pb, R, R)
            if loop_state is not None:
                loop_state.commit(R, R, prefill=True)

        torch.cuda.synchronize()

    tokens_win = full_toks[row0:end].to(torch.int32)
    think_win = full_think[row0:end]
    gen_win = torch.zeros((N,), dtype=torch.bool)
    gen_start = max(0, int(prompt_len) - int(row0))
    if gen_start < N:
        gen_win[gen_start:] = True

    return {
        "streams": streams_buf,
        "tokens": tokens_win,
        "top_i": top_i_buf,
        "top_v": top_v_buf,
        "lse": lse_buf,
        "think_mask": think_win,
        "gen_mask": gen_win,
        "seq_ids": torch.zeros((N,), dtype=torch.int32),
        "positions": torch.arange(int(row0), end, dtype=torch.int32),
        "meta": {
            "uid": uid,
            "split": split,
            "kind": kind,
            "prompt_len": max(0, int(prompt_len) - int(row0)),
            "row0": int(row0),
        },
    }


def capture_from_sparkfold_engine(
    model_dir: Union[str, Path],
    out_dir: Union[str, Path],
    cfg: LoopConfig,
    items: Sequence[Mapping[str, Any]],
    *,
    adapter_path: Optional[Union[str, Path]] = None,
    topk: int = DEFAULT_TOPK,
    max_rec: int = DEFAULT_MAXREC,
    max_len: int = 8192,
    sparkfold_src: Optional[Union[str, Path]] = None,
    verify: bool = True,
) -> Path:
    """Run live looped SparkFold capture over tokenized/text items and write portable shards."""
    _ensure_sparkfold_on_path(sparkfold_src)
    from tokenizers import Tokenizer  # type: ignore[import-not-found]
    from tensorfold.families.qwen4_exp.cuda.engine import FlashNextEngine  # type: ignore[import-not-found]
    from backends.sparkfold_hook import SparkFoldLoopRuntime

    m_dir = Path(model_dir)
    tok = Tokenizer.from_file(str(m_dir / "tokenizer.json"))
    fe = FlashNextEngine(m_dir, max_len=int(max_len), context_explicit=True, graphs=False, prefetch=False)
    runtime = SparkFoldLoopRuntime(
        cfg,
        adapter_path=adapter_path,
        enabled=(cfg.num_passes > 1),
    )
    if runtime.is_active:
        runtime.ensure_adapter(device="cuda", dtype=torch.bfloat16)

    prov = build_loop_provenance(cfg, adapter_path=adapter_path, model_dir=m_dir)
    entries: List[Dict[str, Any]] = []

    for idx, item in enumerate(items):
        uid = str(item.get("uid", f"seq_{idx:05d}"))
        split = str(item.get("split", "train"))
        kind = str(item.get("kind", "captured"))
        row0 = int(item.get("row0", 0))
        if "tokens" in item and item["tokens"] is not None:
            seq = [int(t) for t in item["tokens"]]
            prompt_len = int(item.get("prompt_len", 0))
        elif "text" in item:
            seq = list(tok.encode(str(item["text"])).ids)
            prompt_len = int(item.get("prompt_len", 0))
        elif "prompt" in item:
            p_ids = list(tok.encode(str(item["prompt"])).ids)
            r_ids = list(tok.encode(str(item.get("response", ""))).ids) if item.get("response") else []
            seq = p_ids + r_ids
            prompt_len = len(p_ids)
        else:
            raise ValueError(f"Capture item {uid!r} must provide 'tokens', 'text', or 'prompt'")

        if len(seq) > max_len:
            seq = seq[:max_len]
        rec = _teacher_force_looped_sequence(
            fe,
            runtime,
            seq,
            prompt_len=prompt_len,
            row0=row0,
            topk=topk,
            max_rec=max_rec,
            uid=uid,
            split=split,
            kind=kind,
        )
        entries.append(write_stream_shard(out_dir, idx, rec, prov, synthetic=False, verify=verify))

    return write_manifest(out_dir, entries, prov, topk=topk, synthetic=False)


# =============================================================================
# 5. CLI
# =============================================================================


def _resolve_loop_config(args: argparse.Namespace) -> LoopConfig:
    overrides: Dict[str, Any] = {
        "num_passes": int(args.num_passes),
        "kv_mode": str(args.kv_mode),
        "loop_span": str(args.loop_span),
        "k_loop": int(args.k_loop) if args.k_loop is not None else None,
        "exit_tau": float(args.exit_tau) if args.exit_tau is not None else None,
        "loopcd_beta": float(args.loopcd_beta),
    }
    if overrides["num_passes"] > 8:
        overrides["max_passes"] = overrides["num_passes"]

    if args.tiny:
        if args.geometry is not None:
            overrides["geometry_id"] = args.geometry.upper()
        return LoopConfig.make_tiny(**overrides)

    if args.adapter is not None and Path(args.adapter).is_file():
        info = inspect_checkpoint(args.adapter)
        if info.get("config") is not None:
            base_cfg: LoopConfig = info["config"]
            if args.geometry is not None and args.geometry.upper() != base_cfg.geometry_id:
                raise ValueError(
                    f"--geometry {args.geometry.upper()} does not match adapter geometry {base_cfg.geometry_id}"
                )
            if overrides["num_passes"] > base_cfg.max_passes:
                overrides["max_passes"] = overrides["num_passes"]
            return base_cfg.with_overrides(**overrides)

    geom = (args.geometry or "G0").upper()
    if geom not in GEOMETRY_DOCKET:
        raise ValueError(f"Unknown geometry {geom!r}; expected one of {tuple(GEOMETRY_DOCKET)}")
    return LoopConfig.from_preset(geom, **overrides)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Capture looped 4-stream hidden states + sparse top-K logits for MTP calibration."
    )
    ap.add_argument("--out", "-o", required=True, help="Output shard directory (portable for rsync to RTX 5090)")
    ap.add_argument(
        "--synthetic",
        "--dry-run",
        dest="synthetic",
        action="store_true",
        help="Generate deterministic synthetic shards on CPU without touching GPU or SparkFold",
    )
    ap.add_argument("--tiny", action="store_true", help="Use tiny LoopConfig dimensions with --synthetic")
    ap.add_argument("--model", default=None, help="SparkFold checkpoint directory (required for live capture)")
    ap.add_argument("--adapter", default=None, help="Looped adapter .safetensors checkpoint (stamped via SHA256)")
    ap.add_argument("--geometry", default=None, choices=sorted(GEOMETRY_DOCKET.keys()), help="Geometry preset G0..G3")
    ap.add_argument("--passes", "--num-passes", dest="num_passes", type=int, default=3, help="Loop passes T (e.g. 2 or 3)")
    ap.add_argument("--kv-mode", default="full_pass", choices=("full_pass", "shared_prefix"))
    ap.add_argument("--loop-span", default="all", choices=("all", "think_only"))
    ap.add_argument("--k-loop", type=int, default=None, help="Optional R2 reduced expert top-k on passes p >= 1")
    ap.add_argument("--exit-tau", type=float, default=None, help="Optional R3 early-exit convergence threshold")
    ap.add_argument("--loopcd-beta", type=float, default=0.0, help="Optional R3 LoopCD-Hidden beta")
    ap.add_argument("--topk", type=int, default=DEFAULT_TOPK, help="Sparse target top-K logits to store (default 64)")
    ap.add_argument("--max-rec", type=int, default=DEFAULT_MAXREC, help="Max rows recorded per sequence")
    ap.add_argument("--max-len", type=int, default=8192, help="Max engine sequence length")
    ap.add_argument("--input-jsonl", "--prompts", dest="input_jsonl", default=None, help="Input JSONL traces for live capture")
    ap.add_argument("--num-shards", type=int, default=2, help="Number of shards in --synthetic mode")
    ap.add_argument("--seqs-per-shard", type=int, default=2, help="Sequences per shard in --synthetic mode")
    ap.add_argument("--seq-len", type=int, default=64, help="Tokens per sequence in --synthetic mode")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for --synthetic mode")
    ap.add_argument("--sparkfold-src", default=None, help="Optional path to SparkFold src/ directory")
    ap.add_argument("--no-verify", action="store_true", help="Skip post-capture tensor verification")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t0 = time.time()
    cfg = _resolve_loop_config(args)

    if args.synthetic:
        manifest_path = generate_synthetic_shard_dir(
            args.out,
            cfg,
            num_shards=args.num_shards,
            seqs_per_shard=args.seqs_per_shard,
            seq_len=args.seq_len,
            topk=args.topk,
            seed=args.seed,
            adapter_path=args.adapter,
        )
    else:
        if not args.model:
            raise ValueError("--model is required unless --synthetic / --dry-run is set")
        if not args.input_jsonl:
            raise ValueError("--input-jsonl / --prompts is required for live SparkFold capture")
        items: List[Dict[str, Any]] = []
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        if not items:
            raise ValueError(f"No capture records found in {args.input_jsonl}")
        manifest_path = capture_from_sparkfold_engine(
            args.model,
            args.out,
            cfg,
            items,
            adapter_path=args.adapter,
            topk=args.topk,
            max_rec=args.max_rec,
            max_len=args.max_len,
            sparkfold_src=args.sparkfold_src,
            verify=not args.no_verify,
        )

    manifest = load_manifest(manifest_path)
    summary = {
        "manifest": str(manifest_path),
        "synthetic": manifest["synthetic"],
        "num_shards": manifest["num_shards"],
        "total_tokens": manifest["total_tokens"],
        "geometry_id": manifest["loop_provenance"]["geometry_id"],
        "num_passes": manifest["loop_provenance"]["num_passes"],
        "kv_mode": manifest["loop_provenance"]["kv_mode"],
        "k_loop": manifest["loop_provenance"]["k_loop"],
        "adapter_sha256": manifest["loop_provenance"]["adapter_sha256"],
        "elapsed_s": round(time.time() - t0, 3),
    }
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
