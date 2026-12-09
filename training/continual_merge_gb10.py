"""Frozen-Scaffold Continual Merge & R1-UNLOOP Trainer for Looped Qwen3.8-Flash-Next (GB10).

Implements two $0 single-GB10 continual adaptation recipes inspired by
``sliderforthewin/Looped-Qwen3.8-Flash-Next`` and ``alesha-pro/Strata`` directly on our
frozen EXL3 4.05 trainer (``FlashLoopTrainingRunner``, ``FlashLoopAdapter``, ``training.losses``):

1. **Strict Frozen Recurrence Scaffold:**
   Freezes 100% of ``workspace_entry.*``, all ``core_steps.*.mixer.*``, all ``*.pass_delta`` /
   ``*.rem_delta``, ``residual_gates.*`` (if present), and any preserved ``dflash_bridges.*``
   tensors from external ``alesha-v3`` checkpoints. Excludes all frozen parameters from AdamW
   and asserts ``max_abs_diff == 0.0`` across every frozen tensor before every checkpoint save.

2. **Readout Protection:**
   Trains ONLY Core LoRAs (``core_steps.*.layer.*.lora_{a,b}``) and pre-readout Coda LoRAs
   (``coda.{j}.*.lora_{a,b}``), keeping the final readout macro-blocks 100% frozen
   (``L36..47`` for ``G0``, ``L40..47`` for ``G1``).

3. **``sqrt`` Per-Document CE Normalization (``ce_doc_norm="sqrt"``):**
   Weights each trace's valid tokens by ``1 / sqrt(n_valid_tokens)`` (so each trace contributes
   weight ``sqrt(n_valid_tokens)``), balancing short and long tasks cleanly across packed bins
   and gradient-accumulated micro-batches.

4. **Two Merge Modes (``--merge-mode``):**
   * ``r1-unloop``: Takes a ``full_pass`` RLVR adapter (e.g.
     ``build/external_mit/sliderforthewin/ckpt_final.safetensors``), runs the frozen unmodified
     ``full_pass`` adapter as an online teacher under ``torch.no_grad()``, and trains ONLY
     Core/Coda LoRAs under ``R1`` (``kv_mode="shared_prefix", loop_span="think_only"``) with
     online KL (``lam_kl=1.0``, ``lam_stop=0.30``) + optional verified concise/tool CE
     (``ce_doc_norm="sqrt"``), converting a ``full_pass`` RLVR adapter into zero-TTFT 128K ``R1``.
   * ``domain-merge``: Interleaves 50/50 verified target CE (``ce_doc_norm="sqrt"``,
     ``lam_kl=0.15`` vs frozen stock ``T=1``) with pure ``<think>`` retention KL
     (``ce=0``, ``lam_kl=1.0``, ``lam_stop=0.30`` vs unmodified frozen teacher adapter).

Supports ``--synthetic-smoke`` (100% CPU end-to-end test), ``--resume``,
``--max-window-minutes``, ``--mem-floor-gib 8.0``, ``--prelude-shard`` (single file or
multi-shard directory), and atomic checkpointing via ``flash_loop.checkpoint.save_adapter``.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
for _p in (str(Path(_REPO_ROOT) / "src"), _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    TinySyntheticFrozenTrunk,
)
from flash_loop.adapter import FlashLoopAdapter
from flash_loop.checkpoint import DEFAULT_ARCH_NAME, inspect_checkpoint, save_adapter
from flash_loop.config import (
    LoopConfig,
    VALID_KV_MODES,
    VALID_LOOP_SPANS,
    VALID_MODES,
)
from training.qwen38_tokens import (
    QWEN38_ARCH_PROFILE,
    QWEN38_GEOMETRY_DOCKET as GEOMETRY_DOCKET,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
)
from training.losses import (
    EffortBucket,
    build_loss_masks,
    compute_anchor_kl_loss,
    compute_coarse_topk_kl_loss,
    compute_think_stop_kl_loss,
)
from training.train_sft_gb10 import (
    JSONLTraceDataset,
    PreludeShardDataset,
    SyntheticTraceDataset,
    _parse_passes,
    _prune_metrics_file,
    _save_trainer_state_atomic,
    _trim_trailing_padding,
    compute_lr_scale,
    read_mem_available_gib,
)

VALID_MERGE_MODES = ("r1-unloop", "domain-merge")
VALID_CE_DOC_NORMS = ("sqrt", "none", "doc")

_FROZEN_SCAFFOLD_PREFIXES = (
    "workspace_entry.",
    "residual_gates.",
    "dflash_bridges.",
)
_FROZEN_SCAFFOLD_SUBSTRINGS = (
    ".mixer.",
    ".pass_delta",
    ".rem_delta",
)


# =============================================================================
# 1. Frozen Recurrence Scaffold, Readout Protection, & Bridge-Safe Checkpoint I/O
# =============================================================================


def get_readout_start_layer(cfg: LoopConfig) -> int:
    """Return the first final-readout layer index that MUST remain 100% frozen.

    For canonical 48-layer Qwen3.8-Flash-Next geometries:
      * ``G0`` (``core_end == 28``): ``L36..47`` (12 layers / 3 macro-blocks) stay 100% frozen.
      * ``G1`` (``core_end == 32``): ``L40..47`` (8 layers / 2 macro-blocks) stay 100% frozen.
      * Other 48-layer geometries: at least the final 2 macro-blocks (``L40..47``) stay frozen.
      * Smaller synthetic configs: protects at least the final macro-block.
    """
    if cfg.num_hidden_layers == 48:
        if cfg.geometry_id == "G0" or cfg.core_end == 28:
            return 36
        if cfg.geometry_id == "G1" or cfg.core_end == 32:
            return 40
        return min(cfg.num_hidden_layers - 8, cfg.core_end + 8)
    protected = min(cfg.coda_len, cfg.full_attention_interval)
    return max(cfg.core_end, cfg.num_hidden_layers - protected)


def is_protected_readout_key(name: str, cfg: LoopConfig) -> bool:
    """Return ``True`` if parameter ``name`` lies inside a protected final readout layer."""
    if not name.startswith("coda."):
        return False
    parts = name.split(".")
    if len(parts) < 2 or not parts[1].isdigit():
        return False
    coda_idx = int(parts[1])
    layer_idx = int(cfg.core_end) + coda_idx
    return layer_idx >= get_readout_start_layer(cfg)


def is_frozen_scaffold_key(name: str, cfg: Optional[LoopConfig] = None) -> bool:
    """Return ``True`` for any recurrence scaffold or preserved bridge tensor key."""
    if any(name.startswith(pref) for pref in _FROZEN_SCAFFOLD_PREFIXES):
        return True
    if any(sub in name for sub in _FROZEN_SCAFFOLD_SUBSTRINGS):
        return True
    if cfg is not None and is_protected_readout_key(name, cfg):
        return True
    return False


def is_trainable_merge_lora_key(name: str, cfg: LoopConfig) -> bool:
    """Return ``True`` strictly for Core/Coda ``lora_a`` & ``lora_b`` outside readout protection."""
    if is_frozen_scaffold_key(name, cfg):
        return False
    if not (name.endswith(".lora_a") or name.endswith(".lora_b")):
        return False
    if name.startswith("core_steps.") and ".layer." in name:
        return True
    if name.startswith("coda.") and not is_protected_readout_key(name, cfg):
        return True
    return False


def freeze_recurrence_scaffold(
    adapter: FlashLoopAdapter,
    *,
    freeze_scaffold: bool = True,
) -> Tuple[List[str], List[str]]:
    """Apply readout protection and (optionally) strict frozen recurrence scaffold in-place.

    When ``freeze_scaffold=True`` (always required for continual merge & ``R1-UNLOOP``),
    freezes 100% of ``workspace_entry.*``, ``core_steps.*.mixer.*``, ``*.pass_delta``,
    ``*.rem_delta``, ``residual_gates.*``, and any protected readout coda layers, leaving
    ONLY Core/Coda ``lora_a`` and ``lora_b`` trainable.

    When ``freeze_scaffold=False`` (optional full-adapter RLVR mode), keeps recurrence
    scaffold trainable while still enforcing 100% readout protection on ``L36..47`` / ``L40..47``.

    Returns ``(trainable_param_names, frozen_param_names)``.
    """
    trainable: List[str] = []
    frozen: List[str] = []
    for name, param in adapter.named_parameters():
        if freeze_scaffold:
            allow = is_trainable_merge_lora_key(name, adapter.cfg)
        else:
            allow = not is_protected_readout_key(name, adapter.cfg)
        param.requires_grad_(allow)
        if allow:
            trainable.append(name)
        else:
            frozen.append(name)
    return trainable, frozen


def snapshot_frozen_tensors(
    adapter: FlashLoopAdapter,
    preserved_bridges: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Capture detached FP32/CPU clones of every frozen adapter parameter and preserved bridge."""
    snap: Dict[str, torch.Tensor] = {}
    for name, param in adapter.named_parameters():
        if not param.requires_grad:
            snap[name] = param.detach().cpu().clone()
    if preserved_bridges:
        for name, tensor in preserved_bridges.items():
            snap[name] = tensor.detach().cpu().clone()
    return snap


def assert_frozen_scaffold_unchanged(
    adapter: FlashLoopAdapter,
    snapshot: Mapping[str, torch.Tensor],
    preserved_bridges: Optional[Mapping[str, torch.Tensor]] = None,
) -> float:
    """Assert bit-exact ``max_abs_diff == 0.0`` on every frozen scaffold & bridge tensor."""
    named = dict(adapter.named_parameters())
    bridges = dict(preserved_bridges) if preserved_bridges else {}

    max_diff = 0.0
    worst_key = ""
    for key, ref_t in snapshot.items():
        if key in named:
            cur_t = named[key].detach().cpu()
        elif key in bridges:
            cur_t = bridges[key].detach().cpu()
        else:
            raise AssertionError(f"Frozen tensor {key!r} missing from adapter/bridges during verification")
        if tuple(cur_t.shape) != tuple(ref_t.shape):
            raise AssertionError(
                f"Frozen tensor {key!r} shape mutated: {tuple(cur_t.shape)} != {tuple(ref_t.shape)}"
            )
        diff = float((cur_t.float() - ref_t.float()).abs().max().item()) if cur_t.numel() > 0 else 0.0
        if diff > max_diff:
            max_diff = diff
            worst_key = key

    if max_diff != 0.0:
        raise AssertionError(
            f"Frozen recurrence scaffold / bridge tensor mutated! "
            f"key={worst_key!r} max_abs_diff={max_diff:.6e} (required == 0.0)"
        )
    return max_diff


def load_adapter_preserving_bridges(
    path: Union[str, Path],
    *,
    adapter: Optional[FlashLoopAdapter] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
    device: Union[str, torch.device] = "cpu",
    check_finite: bool = True,
) -> Tuple[FlashLoopAdapter, Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load canonical OR external ``alesha-v3`` checkpoint while preserving ``dflash_bridges.*``.

    Supports both our canonical ``schema_version=4`` checkpoints (``flash_loop.checkpoint``)
    and external MIT ``alesha-v3`` checkpoints such as
    ``build/external_mit/sliderforthewin/ckpt_final.safetensors``.
    """
    sf_path = Path(path)
    if sf_path.is_dir():
        sf_path = sf_path / "flash_loop_adapter.safetensors"
    if sf_path.suffix != ".safetensors":
        sf_path = sf_path.with_suffix(".safetensors")
    if not sf_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {sf_path}")

    info = inspect_checkpoint(sf_path)
    hdr = info.get("header_metadata") or {}
    is_alesha_v3 = (hdr.get("format") == "alesha-v3") or (int(info.get("schema_version", 0)) == 3)
    arch = str(info.get("arch") or DEFAULT_ARCH_NAME)
    if (
        not is_alesha_v3
        and adapter is not None
        and arch not in (DEFAULT_ARCH_NAME, "runtime", adapter.cfg.arch_name)
        and adapter.cfg.arch_name not in (DEFAULT_ARCH_NAME, "runtime")
    ):
        raise ValueError(
            f"Unsupported adapter arch {arch!r}; expected {adapter.cfg.arch_name!r}"
        )

    cfg: Optional[LoopConfig] = info.get("config")
    if cfg is None:
        if adapter is not None:
            cfg = adapter.cfg
        else:
            raise ValueError(f"No LoopConfig metadata found in {sf_path} or sidecar .json")
    if config_overrides:
        cfg = cfg.with_overrides(**config_overrides)

    raw_tensors = load_file(str(sf_path), device="cpu")
    if check_finite:
        for k, v in raw_tensors.items():
            if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                raise ValueError(f"Non-finite values detected in checkpoint tensor {k!r}")

    preserved_bridges: Dict[str, torch.Tensor] = {}
    adapter_tensors: Dict[str, torch.Tensor] = {}
    for k, v in raw_tensors.items():
        if k.startswith("dflash_bridges."):
            preserved_bridges[k] = v.detach().cpu().clone().contiguous()
        else:
            adapter_tensors[k] = v

    if adapter is None:
        adapter = FlashLoopAdapter(cfg)
    else:
        adapter.cfg = cfg

    expected = adapter.state_dict()
    missing = sorted(set(expected.keys()) - set(adapter_tensors.keys()))
    unexpected = sorted(set(adapter_tensors.keys()) - set(expected.keys()))
    if missing or unexpected:
        raise ValueError(
            f"Adapter key mismatch loading {sf_path}: missing={missing[:5]} (n={len(missing)}), "
            f"unexpected={unexpected[:5]} (n={len(unexpected)})"
        )

    casted: Dict[str, torch.Tensor] = {}
    for k, cur_t in expected.items():
        v = adapter_tensors[k]
        if tuple(v.shape) != tuple(cur_t.shape):
            raise ValueError(
                f"Adapter shape mismatch for {k!r}: ckpt={tuple(v.shape)} vs model={tuple(cur_t.shape)}"
            )
        casted[k] = v.to(device=cur_t.device, dtype=cur_t.dtype)

    adapter.load_state_dict(casted, strict=True)
    adapter = adapter.to(device=device, dtype=torch.float32)
    return adapter, preserved_bridges, info


def save_adapter_with_bridges_atomic(
    adapter: FlashLoopAdapter,
    path: Union[str, Path],
    *,
    preserved_bridges: Optional[Mapping[str, torch.Tensor]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Path:
    """Atomically save ``FlashLoopAdapter`` (plus any preserved ``dflash_bridges.*``) via ``save_adapter``."""
    target = Path(path)
    if target.suffix != ".safetensors":
        target = target.with_suffix(".safetensors")
    target.parent.mkdir(parents=True, exist_ok=True)
    target_json = target.with_suffix(".json")

    tmp_sf = target.with_name(f".{target.stem}.tmp.{os.getpid()}.{time.time_ns()}.safetensors")
    tmp_json = tmp_sf.with_suffix(".json")

    meta_out = dict(extra_meta or {})
    if preserved_bridges:
        meta_out["preserved_dflash_bridges"] = sorted(preserved_bridges.keys())

    try:
        if preserved_bridges:
            merged_state: Dict[str, torch.Tensor] = dict(adapter.state_dict())
            for bk, bv in preserved_bridges.items():
                merged_state[bk] = bv.detach().cpu().contiguous()
            save_adapter(
                merged_state,
                tmp_sf,
                config=adapter.cfg,
                extra_meta=meta_out,
                dtype=dtype,
                check_finite=True,
            )
        else:
            save_adapter(
                adapter,
                tmp_sf,
                extra_meta=meta_out,
                dtype=dtype,
                check_finite=True,
            )
        os.replace(tmp_sf, target)
        if tmp_json.exists():
            os.replace(tmp_json, target_json)
    except Exception:
        for p in (tmp_sf, tmp_json):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise
    return target


# =============================================================================
# 2. sqrt Per-Document CE Normalization & KL Helpers
# =============================================================================


def compute_doc_ce_weight_sum(
    n_valid_tokens: int,
    *,
    ce_doc_norm: str = "sqrt",
) -> float:
    """Return total document weight for a single document of ``n_valid_tokens`` CE tokens.

    * ``"sqrt"``: per-token weight ``1 / sqrt(n)`` -> total doc weight ``sqrt(n)``.
    * ``"none"``: per-token weight ``1.0`` -> total doc weight ``n``.
    * ``"doc"``:  per-token weight ``1 / n`` -> total doc weight ``1.0``.
    """
    if ce_doc_norm not in VALID_CE_DOC_NORMS:
        raise ValueError(f"Unknown ce_doc_norm {ce_doc_norm!r}; expected one of {VALID_CE_DOC_NORMS}")
    n = int(n_valid_tokens)
    if n <= 0:
        return 0.0
    if ce_doc_norm == "sqrt":
        return math.sqrt(float(n))
    if ce_doc_norm == "doc":
        return 1.0
    return float(n)


def compute_doc_norm_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ce_mask: Optional[torch.Tensor] = None,
    *,
    doc_ids: Optional[torch.Tensor] = None,
    ce_doc_norm: str = "sqrt",
    ignore_index: int = -100,
    shift_logits: bool = True,
) -> Tuple[torch.Tensor, int, float]:
    """Compute per-document normalized CE loss (default ``ce_doc_norm="sqrt"``).

    Each valid token inside document ``d`` (which has ``N_d`` valid supervised tokens)
    receives token weight:
      * ``"sqrt"``: ``1 / sqrt(N_d)`` (doc weight sum = ``sqrt(N_d)``)
      * ``"doc"``:  ``1 / N_d`` (doc weight sum = ``1.0``)
      * ``"none"``: ``1.0`` (doc weight sum = ``N_d``)

    Returns ``(ce_loss, n_valid_tokens, total_doc_weight)``.
    """
    if ce_doc_norm not in VALID_CE_DOC_NORMS:
        raise ValueError(f"Unknown ce_doc_norm {ce_doc_norm!r}; expected one of {VALID_CE_DOC_NORMS}")
    if logits.ndim not in (2, 3):
        raise ValueError(f"logits must be 2D [S, V] or 3D [B, S, V], got {tuple(logits.shape)}")

    logits_3d = logits.unsqueeze(0) if logits.ndim == 2 else logits
    labels_2d = (labels.unsqueeze(0) if labels.ndim == 1 else labels).to(device=logits_3d.device)
    if ce_mask is not None:
        mask_2d = (ce_mask.unsqueeze(0) if ce_mask.ndim == 1 else ce_mask).to(
            device=logits_3d.device, dtype=torch.bool
        )
    else:
        mask_2d = labels_2d != int(ignore_index)

    doc_2d = (
        (doc_ids.unsqueeze(0) if doc_ids.ndim == 1 else doc_ids).to(device=logits_3d.device)
        if doc_ids is not None
        else None
    )

    if shift_logits:
        if logits_3d.shape[1] < 2:
            zero = torch.zeros((), device=logits_3d.device, dtype=torch.float32)
            if logits_3d.requires_grad and logits_3d.numel() > 0:
                zero = zero + logits_3d.reshape(-1)[0].float() * 0.0
            return zero, 0, 0.0
        pred = logits_3d[:, :-1, :]
        tgt = labels_2d[:, 1:]
        valid = mask_2d[:, 1:] & (tgt != int(ignore_index))
        d_ids = doc_2d[:, 1:] if doc_2d is not None else None
    else:
        pred = logits_3d
        tgt = labels_2d
        valid = mask_2d & (tgt != int(ignore_index))
        d_ids = doc_2d

    n_valid = int(valid.sum().item())
    if n_valid == 0:
        zero = torch.zeros((), device=pred.device, dtype=torch.float32)
        if pred.requires_grad and pred.numel() > 0:
            zero = zero + pred.reshape(-1)[0].float() * 0.0
        return zero, 0, 0.0

    masked_tgt = torch.where(
        valid, tgt.long(), torch.full_like(tgt, int(ignore_index), dtype=torch.long)
    )
    per_tok = F.cross_entropy(
        pred.float().reshape(-1, pred.shape[-1]),
        masked_tgt.reshape(-1),
        ignore_index=int(ignore_index),
        reduction="none",
    ).reshape(tgt.shape)

    tok_weights = torch.zeros_like(per_tok, dtype=torch.float32)
    bsz = tgt.shape[0]
    for b in range(bsz):
        row_valid = valid[b]
        if not bool(row_valid.any().item()):
            continue
        if d_ids is None:
            nd = int(row_valid.sum().item())
            if ce_doc_norm == "sqrt":
                w_val = 1.0 / math.sqrt(float(nd))
            elif ce_doc_norm == "doc":
                w_val = 1.0 / float(nd)
            else:
                w_val = 1.0
            tok_weights[b] = torch.where(row_valid, torch.full_like(tok_weights[b], w_val), tok_weights[b])
        else:
            row_docs = d_ids[b]
            unique_docs = torch.unique(row_docs[row_valid])
            for did in unique_docs.tolist():
                if int(did) < 0:
                    continue
                d_mask = row_valid & (row_docs == int(did))
                nd = int(d_mask.sum().item())
                if nd <= 0:
                    continue
                if ce_doc_norm == "sqrt":
                    w_val = 1.0 / math.sqrt(float(nd))
                elif ce_doc_norm == "doc":
                    w_val = 1.0 / float(nd)
                else:
                    w_val = 1.0
                tok_weights[b] = torch.where(d_mask, torch.full_like(tok_weights[b], w_val), tok_weights[b])

    denom_w = tok_weights.sum()
    denom_val = float(denom_w.detach().item())
    if denom_val <= 0.0:
        zero = torch.zeros((), device=pred.device, dtype=torch.float32)
        if pred.requires_grad and pred.numel() > 0:
            zero = zero + pred.reshape(-1)[0].float() * 0.0
        return zero, 0, 0.0

    ce_loss = (per_tok * tok_weights).sum() / denom_w
    return ce_loss, n_valid, denom_val


@torch.no_grad()
def _compress_teacher_logits(
    teacher_logits: torch.Tensor,
    *,
    close_id: int,
    teacher_topk: Optional[int],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Return full logits when small, else compact ``(topk_ids, topk_logprobs, close_logprob)``."""
    vocab = int(teacher_logits.shape[-1])
    if teacher_topk is None or int(teacher_topk) <= 0 or vocab <= int(teacher_topk):
        return teacher_logits.detach(), None, None, None
    lf = teacher_logits.detach().float()
    logp = F.log_softmax(lf, dim=-1)
    k = min(int(teacher_topk), vocab)
    tk_lp, tk_ids = torch.topk(logp, k=k, dim=-1)
    close_lp = logp[..., int(close_id)]
    return None, tk_ids.detach(), tk_lp.detach(), close_lp.detach()


def _compute_teacher_kl_and_stop(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    think_mask: torch.Tensor,
    *,
    teacher_logits: Optional[torch.Tensor] = None,
    teacher_topk_ids: Optional[torch.Tensor] = None,
    teacher_topk_logprobs: Optional[torch.Tensor] = None,
    teacher_close_logprob: Optional[torch.Tensor] = None,
    kl_mask: Optional[torch.Tensor] = None,
    lam_kl: float = 1.0,
    lam_stop: float = 0.30,
    close_id: int = THINK_CLOSE_ID,
    stop_mode: str = "one_sided",
    kl_temperature: float = 1.0,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute shifted forward KL and standalone one-sided ``</think>`` stop-guard."""
    if student_logits.shape[1] < 2:
        zero = torch.zeros((), device=student_logits.device, dtype=torch.float32)
        if student_logits.requires_grad and student_logits.numel() > 0:
            zero = zero + student_logits.reshape(-1)[0].float() * 0.0
        return zero, zero

    pred_s = student_logits[:, :-1, :]
    pred_t = teacher_logits[:, :-1, :] if teacher_logits is not None else None
    pred_tk_ids = teacher_topk_ids[:, :-1, :] if teacher_topk_ids is not None else None
    pred_tk_lp = teacher_topk_logprobs[:, :-1, :] if teacher_topk_logprobs is not None else None
    pred_close_lp = teacher_close_logprob[:, :-1] if teacher_close_logprob is not None else None
    tgt_lbl = labels[:, 1:]
    pred_think = think_mask[:, :-1].to(device=pred_s.device, dtype=torch.bool)

    if kl_mask is not None:
        eff_kl_mask: Optional[torch.Tensor] = kl_mask[:, :-1].to(device=pred_s.device)
    else:
        sup = tgt_lbl != int(ignore_index)
        eff_kl_mask = sup if bool(sup.any().item()) else None

    if float(lam_kl) > 0.0 and (
        pred_t is not None or (pred_tk_ids is not None and pred_tk_lp is not None)
    ):
        if pred_t is not None:
            kl_loss = compute_anchor_kl_loss(
                pred_s, pred_t, mask=eff_kl_mask, temperature=kl_temperature
            )
        else:
            assert pred_tk_ids is not None and pred_tk_lp is not None
            kl_loss = compute_coarse_topk_kl_loss(
                pred_s, pred_tk_ids, pred_tk_lp, mask=eff_kl_mask
            )
    else:
        kl_loss = torch.zeros((), device=pred_s.device, dtype=torch.float32)
        if pred_s.requires_grad and pred_s.numel() > 0:
            kl_loss = kl_loss + pred_s.reshape(-1)[0].float() * 0.0

    if float(lam_stop) > 0.0 and (pred_t is not None or pred_close_lp is not None):
        stop_loss = compute_think_stop_kl_loss(
            pred_s,
            pred_t,
            pred_think,
            close_id=close_id,
            mode=stop_mode,
            ref_close_logprob=pred_close_lp,
        )
    else:
        stop_loss = torch.zeros((), device=pred_s.device, dtype=torch.float32)
        if pred_s.requires_grad and pred_s.numel() > 0:
            stop_loss = stop_loss + pred_s.reshape(-1)[0].float() * 0.0

    return kl_loss, stop_loss


# =============================================================================
# 3. Configuration & Synthetic Helpers
# =============================================================================


@dataclass
class ContinualMergeConfig:
    """Configuration for Frozen-Scaffold Continual Merge & ``R1-UNLOOP`` training."""

    merge_mode: str = "r1-unloop"  # "r1-unloop" or "domain-merge"
    geometry: str = "G0"
    passes: Tuple[int, ...] = (2, 3)
    kv_mode: Optional[str] = None
    loop_span: Optional[str] = None
    k_loop: Optional[int] = None
    mode: str = "gated_workspace"
    lora_shared_expert: bool = True

    # Optimization (strictly Core + pre-readout Coda LoRA_A / LoRA_B ONLY)
    lora_lr: float = 1.5e-5
    weight_decay: float = 0.01
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 4
    total_steps: int = 24
    grad_accum: int = 1

    # Loss hyper-parameters
    ce_doc_norm: str = "sqrt"
    # r1-unloop weights
    r1_lam_kl: float = 1.0
    r1_lam_stop: float = 0.30
    r1_ce_weight: float = 0.0
    # domain-merge weights (50/50 sup + ret)
    sup_lam_kl: float = 0.15
    ret_lam_kl: float = 1.0
    ret_lam_stop: float = 0.30
    stop_mode: str = "one_sided"
    kl_temperature: float = 1.0
    teacher_topk: Optional[int] = 128
    xhigh_min_think: int = 2048
    open_id: int = THINK_OPEN_ID
    close_id: int = THINK_CLOSE_ID

    # GB10 window & memory safety
    max_window_minutes: Optional[float] = None
    mem_floor_gib: float = 8.0
    ckpt_every: int = 8

    # Checkpoints, data & runtime
    source_ckpt: Optional[str] = None
    resume_from: Optional[str] = None
    out_dir: str = "runs/continual_merge_gb10"
    data_path: Optional[str] = None
    sup_data_path: Optional[str] = None
    ret_data_path: Optional[str] = None
    prelude_shard: Optional[str] = None
    sup_prelude_shard: Optional[str] = None
    ret_prelude_shard: Optional[str] = None
    model_dir: Optional[str] = None
    resident_exl3: bool = True
    checkpoint_mode: str = "auto"
    expert_chunk_size: Optional[int] = None
    unpad_sequences: bool = True
    seq_len: int = 2048
    seed: int = 42
    synthetic_smoke: bool = False
    device: Optional[str] = None

    def __post_init__(self) -> None:
        self.merge_mode = str(self.merge_mode).strip().lower()
        if self.merge_mode not in VALID_MERGE_MODES:
            raise ValueError(
                f"Unknown merge_mode {self.merge_mode!r}; expected one of {VALID_MERGE_MODES}"
            )
        self.ce_doc_norm = str(self.ce_doc_norm).strip().lower()
        if self.ce_doc_norm not in VALID_CE_DOC_NORMS:
            raise ValueError(
                f"Unknown ce_doc_norm {self.ce_doc_norm!r}; expected one of {VALID_CE_DOC_NORMS}"
            )
        self.geometry = str(self.geometry).upper()
        if self.geometry not in GEOMETRY_DOCKET:
            raise ValueError(
                f"Unknown geometry {self.geometry!r}; expected one of {tuple(GEOMETRY_DOCKET)}"
            )
        self.passes = _parse_passes(self.passes)
        if self.kv_mode is not None and self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"Unknown kv_mode {self.kv_mode!r}; expected one of {VALID_KV_MODES}")
        if self.loop_span is not None and self.loop_span not in VALID_LOOP_SPANS:
            raise ValueError(
                f"Unknown loop_span {self.loop_span!r}; expected one of {VALID_LOOP_SPANS}"
            )
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.k_loop is not None:
            self.k_loop = int(self.k_loop)
            if self.k_loop < 1:
                raise ValueError(f"k_loop must be >= 1 when set, got {self.k_loop}")
        self.checkpoint_mode = str(self.checkpoint_mode).strip().lower()
        if self.checkpoint_mode not in ("auto", "none", "gdn", "layer"):
            raise ValueError(f"Invalid checkpoint_mode {self.checkpoint_mode!r}")
        if not (math.isfinite(float(self.lora_lr)) and float(self.lora_lr) > 0.0):
            raise ValueError(f"lora_lr must be finite and > 0, got {self.lora_lr!r}")
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.max_window_minutes is not None:
            self.max_window_minutes = float(self.max_window_minutes)
            if not (math.isfinite(self.max_window_minutes) and self.max_window_minutes >= 0.0):
                raise ValueError(f"max_window_minutes must be finite and >= 0, got {self.max_window_minutes!r}")
        if not (math.isfinite(float(self.mem_floor_gib)) and float(self.mem_floor_gib) >= 0.0):
            raise ValueError(f"mem_floor_gib must be finite and >= 0, got {self.mem_floor_gib!r}")

    def build_loop_config(self, *, tiny: bool = False) -> LoopConfig:
        max_t = max(self.passes)
        max_p = max(8, max_t)
        t_max = max_t if max_t >= 2 else None
        eff_kv = (
            "shared_prefix"
            if self.merge_mode == "r1-unloop"
            else (self.kv_mode or "full_pass")
        )
        eff_span = (
            "think_only"
            if self.merge_mode == "r1-unloop"
            else (self.loop_span or "all")
        )
        if not tiny:
            return LoopConfig.from_preset(
                self.geometry,
                arch_profile=QWEN38_ARCH_PROFILE,
                num_passes=max_t,
                max_passes=max_p,
                t_max=t_max,
                mode=self.mode,
                kv_mode=eff_kv,
                loop_span=eff_span,
                k_loop=self.k_loop,
                lora_shared_expert=bool(self.lora_shared_expert),
            )

        spec = GEOMETRY_DOCKET[self.geometry]
        n_experts = max(8, int(self.k_loop) if self.k_loop is not None else 0)
        top_k = min(2, n_experts)
        vocab = (
            max(64, int(self.open_id) + 2, int(self.close_id) + 2)
            if (self.open_id < 1024 and self.close_id < 1024)
            else 64
        )
        return LoopConfig.make_tiny(
            geometry_id=self.geometry,
            num_hidden_layers=48,
            core_start=spec["core_start"],
            core_end=spec["core_end"],
            coda_lora_layers=spec["coda_lora_layers"],
            hidden_size=16,
            hc_count=4,
            entry_rank=4,
            mixer_rank=4,
            lora_rank=2,
            router_lora_rank=2,
            coda_lora_rank=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            num_experts=n_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            vocab_size=vocab,
            num_passes=max_t,
            max_passes=max_p,
            t_max=t_max,
            mode=self.mode,
            kv_mode=eff_kv,
            loop_span=eff_span,
            k_loop=self.k_loop,
            lora_shared_expert=bool(self.lora_shared_expert),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["passes"] = list(self.passes)
        return d


def init_synthetic_warmstart_adapter(
    adapter: FlashLoopAdapter,
    *,
    seed: int = 42,
    gate_std: float = 0.12,
    lora_b_std: float = 0.05,
) -> None:
    """Give a freshly constructed tiny adapter realistic non-zero scaffold & LoRA weights for smoke runs."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777)
    with torch.no_grad():
        for name, param in adapter.named_parameters():
            if any(
                k in name
                for k in (
                    "g_state_base",
                    "g_mix_base",
                    "g_state_pass",
                    "g_state_rem",
                    "g_mix_pass",
                    "g_mix_rem",
                    "gamma",
                    "delta_kappa",
                    "dkappa_",
                    "pass_delta",
                    "rem_delta",
                    "residual_gates",
                )
            ):
                noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * float(gate_std)
                param.copy_(noise.to(device=param.device, dtype=param.dtype))
            elif name.endswith(".lora_b"):
                noise = torch.randn(param.shape, generator=gen, dtype=torch.float32) * float(lora_b_std)
                param.copy_(noise.to(device=param.device, dtype=param.dtype))
    adapter.mark_dirty()


class _SubsetDataset:
    """Lightweight index view over a sequence dataset (avoids loading shards into RAM)."""

    def __init__(self, base: Sequence[Dict[str, Any]], indices: Sequence[int]) -> None:
        self._base = base
        self._indices = [int(i) for i in indices]

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._base[self._indices[idx]]


class _SyntheticMixedLengthDataset:
    """Synthetic dataset with varied valid lengths to exercise ``sqrt`` per-document CE norm."""

    def __init__(
        self,
        *,
        num_samples: int = 8,
        vocab_size: int = 64,
        open_id: int = 62,
        close_id: int = 63,
        direct: bool = True,
        seed: int = 0,
    ) -> None:
        rng = random.Random(int(seed) + (101 if direct else 202))
        usable_hi = min(open_id, close_id)
        self._samples: List[Dict[str, Any]] = []
        lengths = (12, 16, 20, 28)
        for i in range(num_samples):
            seq_len = lengths[i % len(lengths)]
            if direct:
                ids = [1, 2, 3] + [rng.randrange(4, usable_hi) for _ in range(seq_len - 3)]
                lbl = [-100, -100, -100] + ids[3:]
                self._samples.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "labels": torch.tensor(lbl, dtype=torch.long),
                        "effort": EffortBucket.DIRECT.value,
                        "think_token_count": 0,
                        "has_think": False,
                    }
                )
            else:
                n_think = max(4, (seq_len - 4) // 2)
                n_ans = max(2, seq_len - 3 - n_think - 1)
                think_toks = [rng.randrange(4, usable_hi) for _ in range(n_think)]
                ans_toks = [rng.randrange(4, usable_hi) for _ in range(n_ans)]
                ids = [1, 2, open_id] + think_toks + [close_id] + ans_toks
                lbl = [-100, -100, -100] + ids[3:]
                self._samples.append(
                    {
                        "input_ids": torch.tensor(ids, dtype=torch.long),
                        "labels": torch.tensor(lbl, dtype=torch.long),
                        "effort": EffortBucket.MEDIUM.value,
                        "think_token_count": n_think,
                        "has_think": True,
                    }
                )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._samples[idx]


# =============================================================================
# 4. Batch Preparation & Continual Merge / R1-UNLOOP Runner
# =============================================================================


def _prepare_sample(
    sample: Mapping[str, Any],
    *,
    device: torch.device,
    open_id: int,
    close_id: int,
    xhigh_min_think: int,
    unpad_sequences: bool,
) -> Dict[str, Any]:
    input_ids = sample["input_ids"]
    labels = sample["labels"]
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids, dtype=torch.long)
    if not isinstance(labels, torch.Tensor):
        labels = torch.tensor(labels, dtype=torch.long)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if labels.ndim == 1:
        labels = labels.unsqueeze(0)
    input_ids = input_ids.to(device=device, dtype=torch.long)
    labels = labels.to(device=device, dtype=torch.long)

    raw_hp = sample.get("h_prelude")
    h_prelude: Optional[torch.Tensor] = None
    if raw_hp is not None:
        hp = raw_hp if isinstance(raw_hp, torch.Tensor) else torch.as_tensor(raw_hp)
        if hp.ndim == 2:
            hp = hp.unsqueeze(0)
        h_prelude = hp.to(device=device)

    raw_tk_ids = sample.get("teacher_topk_ids")
    raw_tk_lp = sample.get("teacher_topk_logprobs")
    teacher_topk_ids: Optional[torch.Tensor] = None
    teacher_topk_logprobs: Optional[torch.Tensor] = None
    if raw_tk_ids is not None and raw_tk_lp is not None:
        tki = raw_tk_ids if isinstance(raw_tk_ids, torch.Tensor) else torch.as_tensor(raw_tk_ids)
        tkl = raw_tk_lp if isinstance(raw_tk_lp, torch.Tensor) else torch.as_tensor(raw_tk_lp)
        if tki.ndim == 2:
            tki = tki.unsqueeze(0)
        if tkl.ndim == 2:
            tkl = tkl.unsqueeze(0)
        teacher_topk_ids = tki.to(device=device, dtype=torch.int64)
        teacher_topk_logprobs = tkl.to(device=device, dtype=torch.float32)

    raw_close_lp = sample.get("teacher_close_logprob")
    teacher_close_logprob: Optional[torch.Tensor] = None
    if raw_close_lp is not None:
        clp = raw_close_lp if isinstance(raw_close_lp, torch.Tensor) else torch.as_tensor(raw_close_lp)
        if clp.ndim == 1:
            clp = clp.unsqueeze(0)
        teacher_close_logprob = clp.to(device=device, dtype=torch.float32)

    effort = sample.get("effort")
    raw_tm = sample.get("think_mask")
    raw_cm = sample.get("ce_mask")
    if raw_tm is not None and raw_cm is not None:
        tm_t = raw_tm if isinstance(raw_tm, torch.Tensor) else torch.as_tensor(raw_tm)
        cm_t = raw_cm if isinstance(raw_cm, torch.Tensor) else torch.as_tensor(raw_cm)
        if tm_t.ndim == 1:
            tm_t = tm_t.unsqueeze(0)
        if cm_t.ndim == 1:
            cm_t = cm_t.unsqueeze(0)
        eff_think_mask = tm_t.to(device=device, dtype=torch.bool)
        eff_ce_mask = cm_t.to(device=device, dtype=torch.bool)
    else:
        masks = build_loss_masks(
            input_ids,
            labels,
            effort_bucket=effort,
            open_id=open_id,
            close_id=close_id,
            xhigh_min_think=xhigh_min_think,
        )
        eff_think_mask = (
            (raw_tm if isinstance(raw_tm, torch.Tensor) else torch.as_tensor(raw_tm))
            .reshape_as(masks.think_mask)
            .to(device=device, dtype=torch.bool)
            if raw_tm is not None
            else masks.think_mask
        )
        eff_ce_mask = (
            (raw_cm if isinstance(raw_cm, torch.Tensor) else torch.as_tensor(raw_cm))
            .reshape_as(masks.ce_mask)
            .to(device=device, dtype=torch.bool)
            if raw_cm is not None
            else masks.ce_mask
        )

    if unpad_sequences:
        (
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        ) = _trim_trailing_padding(
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        )

    doc_ids = sample.get("doc_ids")
    if doc_ids is not None:
        d_t = doc_ids if isinstance(doc_ids, torch.Tensor) else torch.as_tensor(doc_ids, dtype=torch.long)
        if d_t.ndim == 1:
            d_t = d_t.unsqueeze(0)
        doc_ids = d_t[:, : input_ids.shape[1]].to(device=device, dtype=torch.long)

    n_valid_ce = int((eff_ce_mask[:, 1:] & (labels[:, 1:] != -100)).sum().item()) if labels.shape[1] > 1 else 0
    return {
        "input_ids": input_ids,
        "labels": labels,
        "h_prelude": h_prelude,
        "think_mask": eff_think_mask,
        "ce_mask": eff_ce_mask,
        "teacher_topk_ids": teacher_topk_ids,
        "teacher_topk_logprobs": teacher_topk_logprobs,
        "teacher_close_logprob": teacher_close_logprob,
        "doc_ids": doc_ids,
        "n_valid_ce": n_valid_ce,
    }


def _build_lora_only_optimizer(
    adapter: FlashLoopAdapter,
    cfg: ContinualMergeConfig,
) -> Tuple[torch.optim.Optimizer, List[nn.Parameter]]:
    """Create FP32 AdamW strictly over trainable Core/Coda LoRA parameters ONLY."""
    adapter.float()
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    all_trainable: List[nn.Parameter] = []

    for name, param in adapter.named_parameters():
        if not param.requires_grad:
            continue
        if not is_trainable_merge_lora_key(name, adapter.cfg):
            raise RuntimeError(
                f"Non-LoRA / protected parameter {name!r} has requires_grad=True in continual merge!"
            )
        all_trainable.append(param)
        if FlashLoopAdapter.is_no_weight_decay_key(name):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    if not all_trainable:
        raise RuntimeError("No trainable Core/Coda LoRA parameters found after freezing scaffold!")

    groups: List[Dict[str, Any]] = []
    if decay_params:
        groups.append(
            {
                "params": decay_params,
                "lr": float(cfg.lora_lr),
                "base_lr": float(cfg.lora_lr),
                "weight_decay": float(cfg.weight_decay),
            }
        )
    if no_decay_params:
        groups.append(
            {
                "params": no_decay_params,
                "lr": float(cfg.lora_lr),
                "base_lr": float(cfg.lora_lr),
                "weight_decay": 0.0,
            }
        )
    opt = torch.optim.AdamW(groups, lr=float(cfg.lora_lr), betas=(0.9, 0.95), eps=1e-8)
    return opt, all_trainable


def _resolve_resume_paths(resume_from: str) -> Tuple[Path, Optional[Path]]:
    p = Path(resume_from)
    if p.is_dir():
        adapter_ckpt = p / "flash_loop_adapter.safetensors"
        state_ckpt = p / "trainer_state.pt"
    else:
        adapter_ckpt = p if p.suffix == ".safetensors" else p.with_suffix(".safetensors")
        state_ckpt = adapter_ckpt.parent / "trainer_state.pt"
    if not adapter_ckpt.exists():
        raise FileNotFoundError(f"Resume adapter checkpoint not found: {adapter_ckpt}")
    return adapter_ckpt, (state_ckpt if state_ckpt.exists() else None)


@dataclass
class ContinualMergeResult:
    """Structured result returned by :func:`run_continual_merge`."""

    merge_mode: str
    out_dir: Path
    adapter_path: Path
    metrics_path: Path
    trainer_state_path: Path
    start_step: int
    last_step: int
    steps_run: int
    completed: bool
    stop_reason: str
    exit_code: int
    frozen_scaffold_max_abs_diff: float
    trainable_param_count: int
    frozen_param_count: int
    preserved_bridge_keys: List[str]
    loss_history: List[float]
    metrics_history: List[Dict[str, Any]]


def run_continual_merge(
    cfg: ContinualMergeConfig,
    *,
    adapter: Optional[FlashLoopAdapter] = None,
    teacher_adapter: Optional[FlashLoopAdapter] = None,
    preserved_bridges: Optional[Dict[str, torch.Tensor]] = None,
    trunk: Optional[Any] = None,
    dataset: Optional[Sequence[Dict[str, Any]]] = None,
    sup_dataset: Optional[Sequence[Dict[str, Any]]] = None,
    ret_dataset: Optional[Sequence[Dict[str, Any]]] = None,
    time_fn: Optional[Callable[[], float]] = None,
    mem_available_fn: Optional[Callable[[], Optional[float]]] = None,
) -> ContinualMergeResult:
    """Execute Frozen-Scaffold Continual Merge (``domain-merge``) or ``R1-UNLOOP`` (``r1-unloop``)."""
    clock = time_fn if time_fn is not None else time.monotonic
    mem_probe = mem_available_fn if mem_available_fn is not None else read_mem_available_gib
    window_start = clock()

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_path = out_dir / "flash_loop_adapter.safetensors"
    metrics_path = out_dir / "metrics.jsonl"
    trainer_state_path = out_dir / "trainer_state.pt"

    if cfg.device is not None:
        device = torch.device(cfg.device)
    elif cfg.synthetic_smoke:
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    py_rng = random.Random(int(cfg.seed))
    torch.manual_seed(int(cfg.seed))

    # ------------------------------------------------------------------
    # 1. Load or instantiate student & unmodified frozen teacher adapters
    # ------------------------------------------------------------------
    start_step = 0
    resume_state: Optional[Dict[str, Any]] = None
    bridges: Dict[str, torch.Tensor] = (
        {k: v.detach().cpu().clone() for k, v in preserved_bridges.items()}
        if preserved_bridges
        else {}
    )

    if cfg.resume_from:
        resume_adapter_ckpt, resume_state_ckpt = _resolve_resume_paths(cfg.resume_from)
        if resume_state_ckpt is not None:
            resume_state = torch.load(resume_state_ckpt, map_location="cpu", weights_only=False)
            start_step = int(resume_state.get("next_step", 0))
        loaded_student, loaded_bridges, _ = load_adapter_preserving_bridges(
            resume_adapter_ckpt, adapter=adapter, device="cpu"
        )
        adapter = loaded_student
        if loaded_bridges and not bridges:
            bridges = loaded_bridges
        # Load unmodified teacher from explicit --source-ckpt or recorded source_ckpt if available
        src_for_teacher = cfg.source_ckpt or (
            resume_state.get("source_ckpt") if resume_state is not None else None
        )
        if teacher_adapter is None:
            if src_for_teacher and Path(src_for_teacher).exists():
                teacher_adapter, _, _ = load_adapter_preserving_bridges(
                    src_for_teacher, device="cpu"
                )
            else:
                teacher_adapter = copy.deepcopy(adapter)
    elif cfg.source_ckpt:
        loaded_student, loaded_bridges, _ = load_adapter_preserving_bridges(
            cfg.source_ckpt, adapter=adapter, device="cpu"
        )
        adapter = loaded_student
        if loaded_bridges and not bridges:
            bridges = loaded_bridges
        if teacher_adapter is None:
            teacher_adapter = copy.deepcopy(adapter)
    elif adapter is None:
        loop_cfg = cfg.build_loop_config(tiny=cfg.synthetic_smoke)
        adapter = FlashLoopAdapter(loop_cfg)
        if cfg.synthetic_smoke:
            init_synthetic_warmstart_adapter(adapter, seed=cfg.seed)
        if teacher_adapter is None:
            teacher_adapter = copy.deepcopy(adapter)
    else:
        if teacher_adapter is None:
            teacher_adapter = copy.deepcopy(adapter)

    assert adapter is not None and teacher_adapter is not None

    # Resolve canonical student & teacher LoopConfigs
    max_t = max(cfg.passes)
    base_cfg = adapter.cfg
    if cfg.merge_mode == "r1-unloop":
        teacher_cfg = base_cfg.with_overrides(
            num_passes=max_t,
            max_passes=max(base_cfg.max_passes, max_t),
            kv_mode="full_pass",
            loop_span="all",
        )
        student_cfg = base_cfg.with_overrides(
            num_passes=max_t,
            max_passes=max(base_cfg.max_passes, max_t),
            kv_mode="shared_prefix",
            loop_span="think_only",
            k_loop=cfg.k_loop if cfg.k_loop is not None else base_cfg.k_loop,
        )
    else:
        eff_kv = cfg.kv_mode if cfg.kv_mode is not None else base_cfg.kv_mode
        eff_span = cfg.loop_span if cfg.loop_span is not None else base_cfg.loop_span
        teacher_cfg = base_cfg.with_overrides(
            num_passes=max_t,
            max_passes=max(base_cfg.max_passes, max_t),
            kv_mode=eff_kv,
            loop_span=eff_span,
        )
        student_cfg = base_cfg.with_overrides(
            num_passes=max_t,
            max_passes=max(base_cfg.max_passes, max_t),
            kv_mode=eff_kv,
            loop_span=eff_span,
            k_loop=cfg.k_loop if cfg.k_loop is not None else base_cfg.k_loop,
        )

    adapter.cfg = student_cfg
    teacher_adapter.cfg = teacher_cfg

    adapter = adapter.to(device=device, dtype=torch.float32)
    teacher_adapter = teacher_adapter.to(device=device, dtype=torch.float32)
    teacher_adapter.eval()
    for p in teacher_adapter.parameters():
        p.requires_grad_(False)

    # ------------------------------------------------------------------
    # 2. Enforce Strict Frozen Recurrence Scaffold & Readout Protection
    # ------------------------------------------------------------------
    adapter.train()
    trainable_names, frozen_names = freeze_recurrence_scaffold(adapter, freeze_scaffold=True)
    scaffold_snapshot = snapshot_frozen_tensors(adapter, bridges)
    trainable_param_count = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    frozen_param_count = sum(p.numel() for p in adapter.parameters() if not p.requires_grad) + sum(
        t.numel() for t in bridges.values()
    )

    optimizer, trainable_params = _build_lora_only_optimizer(adapter, cfg)
    if resume_state is not None:
        if "optimizer" in resume_state:
            optimizer.load_state_dict(resume_state["optimizer"])
            for st in optimizer.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[k] = v.to(device=device)
        if "py_rng_state" in resume_state:
            py_rng.setstate(resume_state["py_rng_state"])
        if "torch_rng_state" in resume_state:
            t_rng = resume_state["torch_rng_state"]
            if isinstance(t_rng, torch.Tensor):
                torch.set_rng_state(t_rng.cpu())

    # Resolve effective <think> / </think> token IDs
    eff_open_id = int(cfg.open_id)
    eff_close_id = int(cfg.close_id)
    if eff_open_id >= student_cfg.vocab_size or eff_close_id >= student_cfg.vocab_size:
        if cfg.synthetic_smoke:
            eff_open_id = student_cfg.vocab_size - 2
            eff_close_id = student_cfg.vocab_size - 1
        else:
            raise ValueError(
                f"open_id={eff_open_id} / close_id={eff_close_id} out of range for vocab_size={student_cfg.vocab_size}"
            )

    # ------------------------------------------------------------------
    # 3. Datasets (PreludeShardDataset single/dir, JSONL, or Synthetic Smoke)
    # ------------------------------------------------------------------
    owned_shards: List[PreludeShardDataset] = []

    def _open_ds(
        shard_path: Optional[str],
        jsonl_path: Optional[str],
    ) -> Optional[Sequence[Dict[str, Any]]]:
        if shard_path is not None:
            ds = PreludeShardDataset(shard_path, open_id=eff_open_id, close_id=eff_close_id)
            owned_shards.append(ds)
            return ds
        if jsonl_path is not None:
            return JSONLTraceDataset(
                jsonl_path,
                max_seq_len=cfg.seq_len,
                open_id=eff_open_id,
                close_id=eff_close_id,
            )
        return None

    try:
        if cfg.merge_mode == "r1-unloop":
            if dataset is None:
                dataset = _open_ds(cfg.prelude_shard, cfg.data_path)
            if dataset is None:
                if cfg.synthetic_smoke:
                    dataset = _SyntheticMixedLengthDataset(
                        num_samples=max(8, cfg.grad_accum * 4),
                        vocab_size=student_cfg.vocab_size,
                        open_id=eff_open_id,
                        close_id=eff_close_id,
                        direct=False,
                        seed=cfg.seed,
                    )
                else:
                    raise ValueError(
                        "r1-unloop requires --prelude-shard, --data, an explicit dataset, or --synthetic-smoke"
                    )
            if len(dataset) == 0:
                raise ValueError("r1-unloop dataset is empty")
        else:
            # domain-merge requires sup_dataset (target CE) and ret_dataset (<think> retention)
            if sup_dataset is None:
                sup_dataset = _open_ds(cfg.sup_prelude_shard, cfg.sup_data_path)
            if ret_dataset is None:
                ret_dataset = _open_ds(cfg.ret_prelude_shard, cfg.ret_data_path)
            if sup_dataset is None or ret_dataset is None:
                shared = dataset if dataset is not None else _open_ds(cfg.prelude_shard, cfg.data_path)
                if shared is not None and len(shared) > 0:
                    sup_idx: List[int] = []
                    ret_idx: List[int] = []
                    for i in range(len(shared)):
                        row = shared[i]
                        tm = row.get("think_mask")
                        has_th = (
                            bool(tm.any().item())
                            if isinstance(tm, torch.Tensor)
                            else bool(row.get("has_think", False))
                        )
                        if has_th:
                            ret_idx.append(i)
                        else:
                            sup_idx.append(i)
                    if sup_dataset is None:
                        sup_dataset = _SubsetDataset(shared, sup_idx) if sup_idx else shared
                    if ret_dataset is None:
                        ret_dataset = _SubsetDataset(shared, ret_idx) if ret_idx else shared
            if sup_dataset is None or ret_dataset is None:
                if cfg.synthetic_smoke:
                    if sup_dataset is None:
                        sup_dataset = _SyntheticMixedLengthDataset(
                            num_samples=max(8, cfg.grad_accum * 4),
                            vocab_size=student_cfg.vocab_size,
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            direct=True,
                            seed=cfg.seed,
                        )
                    if ret_dataset is None:
                        ret_dataset = _SyntheticMixedLengthDataset(
                            num_samples=max(8, cfg.grad_accum * 4),
                            vocab_size=student_cfg.vocab_size,
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            direct=False,
                            seed=cfg.seed + 17,
                        )
                else:
                    raise ValueError(
                        "domain-merge requires --sup-data/--ret-data, --prelude-shard, or --synthetic-smoke"
                    )
            if len(sup_dataset) == 0 or len(ret_dataset) == 0:
                raise ValueError(
                    f"domain-merge requires non-empty sup ({len(sup_dataset)}) and ret ({len(ret_dataset)}) datasets"
                )

        # ------------------------------------------------------------------
        # 4. Shared Frozen Trunk -> Teacher & Student FlashLoopTrainingRunners
        # ------------------------------------------------------------------
        if trunk is None:
            if cfg.synthetic_smoke:
                trunk = TinySyntheticFrozenTrunk(
                    student_cfg, quantize_bits=None, seed=cfg.seed
                ).to(device)
                student_runner = FlashLoopTrainingRunner(
                    student_cfg,
                    adapter=adapter,
                    trunk=trunk,
                    device=str(device),
                    checkpoint_mode="none",
                    expert_chunk_size=cfg.expert_chunk_size,
                )
            else:
                # Build student runner first so it loads the single EXL3 trunk, then share trunk!
                student_runner = FlashLoopTrainingRunner(
                    student_cfg,
                    adapter=adapter,
                    model_dir=cfg.model_dir,
                    device=str(device),
                    resident_exl3=cfg.resident_exl3,
                    checkpoint_mode=cfg.checkpoint_mode,
                    expert_chunk_size=cfg.expert_chunk_size,
                )
                trunk = student_runner.trunk
        else:
            student_runner = FlashLoopTrainingRunner(
                student_cfg,
                adapter=adapter,
                trunk=trunk,
                device=str(device),
                checkpoint_mode="none" if cfg.synthetic_smoke else cfg.checkpoint_mode,
                expert_chunk_size=cfg.expert_chunk_size,
            )

        teacher_runner = FlashLoopTrainingRunner(
            teacher_cfg,
            adapter=teacher_adapter,
            trunk=trunk,
            device=str(device),
            checkpoint_mode="none",
            expert_chunk_size=cfg.expert_chunk_size,
        )

        def _checkpoint(next_step: int, reason: str, *, snapshot: bool = False) -> float:
            # Mandatory bit-exact frozen recurrence scaffold check BEFORE writing any checkpoint!
            max_diff = assert_frozen_scaffold_unchanged(adapter, scaffold_snapshot, bridges)
            meta = {
                "recipe": f"continual_merge_{cfg.merge_mode}",
                "merge_mode": cfg.merge_mode,
                "step": int(next_step),
                "total_steps": int(cfg.total_steps),
                "stop_reason": reason,
                "geometry": student_cfg.geometry_id,
                "kv_mode": student_cfg.kv_mode,
                "loop_span": student_cfg.loop_span,
                "ce_doc_norm": cfg.ce_doc_norm,
                "frozen_scaffold_max_abs_diff": float(max_diff),
                "trainable_param_count": int(trainable_param_count),
                "frozen_param_count": int(frozen_param_count),
                "readout_start_layer": int(get_readout_start_layer(student_cfg)),
            }
            save_adapter_with_bridges_atomic(
                adapter, adapter_path, preserved_bridges=bridges, extra_meta=meta
            )
            if snapshot:
                snap_path = out_dir / f"ckpt_step_{next_step:06d}.safetensors"
                save_adapter_with_bridges_atomic(
                    adapter, snap_path, preserved_bridges=bridges, extra_meta=meta
                )
            _save_trainer_state_atomic(
                {
                    "next_step": int(next_step),
                    "stop_reason": reason,
                    "source_ckpt": cfg.source_ckpt,
                    "optimizer": optimizer.state_dict(),
                    "py_rng_state": py_rng.getstate(),
                    "torch_rng_state": torch.get_rng_state(),
                    "merge_config": cfg.to_dict(),
                    "adapter_path": str(adapter_path),
                },
                trainer_state_path,
            )
            return max_diff

        _prune_metrics_file(metrics_path, start_step)

        loss_history: List[float] = []
        metrics_history: List[Dict[str, Any]] = []
        steps_run = 0
        last_step = start_step
        stop_reason = "completed"
        cursor = start_step * cfg.grad_accum
        last_max_diff = 0.0

        with open(metrics_path, "a", encoding="utf-8") as logf:
            for step in range(start_step, cfg.total_steps):
                # Pre-step memory & window safety guards
                mem_gib = mem_probe()
                if cfg.mem_floor_gib > 0.0 and mem_gib is not None and mem_gib < cfg.mem_floor_gib:
                    stop_reason = "mem_floor"
                    last_max_diff = _checkpoint(step, stop_reason)
                    break
                elapsed_pre = clock() - window_start
                if cfg.max_window_minutes is not None and elapsed_pre >= cfg.max_window_minutes * 60.0:
                    stop_reason = "window_timeout"
                    last_max_diff = _checkpoint(step, stop_reason)
                    break

                step_t0 = clock()
                optimizer.zero_grad(set_to_none=True)

                # Deterministic alternating / curriculum pass depth T for this step
                T_cur = int(cfg.passes[step % len(cfg.passes)])

                acc_total = 0.0
                acc_ce = 0.0
                acc_kl = 0.0
                acc_stop = 0.0
                acc_sup_kl = 0.0
                acc_ret_kl = 0.0
                acc_ret_stop = 0.0
                pass0_kv_reused = 0

                if cfg.merge_mode == "r1-unloop":
                    assert dataset is not None
                    # Pre-prepare step micro-batches so sqrt doc-norm weights are exact across grad_accum!
                    prepared_batch = [
                        _prepare_sample(
                            dataset[(cursor + m) % len(dataset)],
                            device=device,
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            xhigh_min_think=cfg.xhigh_min_think,
                            unpad_sequences=cfg.unpad_sequences,
                        )
                        for m in range(cfg.grad_accum)
                    ]
                    cursor += cfg.grad_accum

                    doc_weights = [
                        compute_doc_ce_weight_sum(b["n_valid_ce"], ce_doc_norm=cfg.ce_doc_norm)
                        for b in prepared_batch
                    ]
                    sum_doc_w = sum(doc_weights)

                    for m_idx, b in enumerate(prepared_batch):
                        # 1. Frozen full_pass teacher forward under torch.no_grad()
                        with torch.no_grad():
                            t_out = teacher_runner.forward(
                                input_ids=b["input_ids"],
                                h_prelude=b["h_prelude"],
                                think_mask=b["think_mask"],
                                num_passes=T_cur,
                                return_logits=True,
                                track_router_overlap=False,
                                compute_route_hinge=False,
                            )
                            assert t_out.logits is not None
                            t_full, t_tk_ids, t_tk_lp, t_close_lp = _compress_teacher_logits(
                                t_out.logits,
                                close_id=eff_close_id,
                                teacher_topk=cfg.teacher_topk,
                            )
                            # Reuse frozen anchor h_prelude so student skips Prelude too!
                            anchor_cached = t_out.anchor.detach()
                            del t_out

                        # 2. Student R1 (shared_prefix + think_only) forward with gradients into LoRA ONLY
                        s_out = student_runner.forward(
                            input_ids=b["input_ids"],
                            h_prelude=anchor_cached,
                            think_mask=b["think_mask"],
                            num_passes=T_cur,
                            return_logits=True,
                            track_router_overlap=False,
                            compute_route_hinge=False,
                        )
                        assert s_out.logits is not None
                        pass0_kv_reused += int(s_out.pass0_kv_reused_layers)

                        # Online KL + one-sided </think> stop-guard against full_pass teacher
                        kl_val, stop_val = _compute_teacher_kl_and_stop(
                            s_out.logits,
                            b["labels"],
                            b["think_mask"],
                            teacher_logits=t_full,
                            teacher_topk_ids=t_tk_ids,
                            teacher_topk_logprobs=t_tk_lp,
                            teacher_close_logprob=t_close_lp,
                            lam_kl=cfg.r1_lam_kl,
                            lam_stop=cfg.r1_lam_stop,
                            close_id=eff_close_id,
                            stop_mode=cfg.stop_mode,
                            kl_temperature=cfg.kl_temperature,
                        )

                        inv_g = 1.0 / float(cfg.grad_accum)
                        micro_loss = (float(cfg.r1_lam_kl) * kl_val + float(cfg.r1_lam_stop) * stop_val) * inv_g

                        ce_v = 0.0
                        if float(cfg.r1_ce_weight) > 0.0 and sum_doc_w > 0.0 and doc_weights[m_idx] > 0.0:
                            ce_t, _, _ = compute_doc_norm_ce_loss(
                                s_out.logits,
                                b["labels"],
                                b["ce_mask"],
                                doc_ids=b["doc_ids"],
                                ce_doc_norm=cfg.ce_doc_norm,
                                shift_logits=True,
                            )
                            ce_scale = float(cfg.r1_ce_weight) * (doc_weights[m_idx] / sum_doc_w)
                            micro_loss = micro_loss + ce_scale * ce_t
                            ce_v = float(ce_t.detach().item()) * (doc_weights[m_idx] / sum_doc_w)

                        if not bool(torch.isfinite(micro_loss).all().item()):
                            raise FloatingPointError(f"Non-finite r1-unloop loss at step {step}")
                        if micro_loss.requires_grad:
                            micro_loss.backward()

                        acc_total += float(micro_loss.detach().item())
                        acc_ce += ce_v
                        acc_kl += float(kl_val.detach().item()) * inv_g
                        acc_stop += float(stop_val.detach().item()) * inv_g

                        del s_out, t_full, t_tk_ids, t_tk_lp, t_close_lp, micro_loss
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                else:
                    # domain-merge: 50/50 interleaved verified target CE (sqrt doc-norm, 0.15 KL vs T=1)
                    #               + pure <think> retention KL (1.0 KL + 0.30 stop vs unmodified teacher)
                    assert sup_dataset is not None and ret_dataset is not None
                    sup_prepared = [
                        _prepare_sample(
                            sup_dataset[(cursor + m) % len(sup_dataset)],
                            device=device,
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            xhigh_min_think=cfg.xhigh_min_think,
                            unpad_sequences=cfg.unpad_sequences,
                        )
                        for m in range(cfg.grad_accum)
                    ]
                    ret_prepared = [
                        _prepare_sample(
                            ret_dataset[(cursor + m) % len(ret_dataset)],
                            device=device,
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            xhigh_min_think=cfg.xhigh_min_think,
                            unpad_sequences=cfg.unpad_sequences,
                        )
                        for m in range(cfg.grad_accum)
                    ]
                    cursor += cfg.grad_accum

                    sup_doc_w = [
                        compute_doc_ce_weight_sum(b["n_valid_ce"], ce_doc_norm=cfg.ce_doc_norm)
                        for b in sup_prepared
                    ]
                    sum_sup_w = sum(sup_doc_w)
                    inv_g = 1.0 / float(cfg.grad_accum)

                    for m_idx in range(cfg.grad_accum):
                        # --- Micro-batch A (50%): Verified Target CE (sqrt doc-norm) + 0.15 KL vs Stock T=1 ---
                        b_sup = sup_prepared[m_idx]
                        need_t1_ref = (
                            float(cfg.sup_lam_kl) > 0.0
                            and (
                                b_sup["teacher_topk_ids"] is None
                                or b_sup["teacher_topk_logprobs"] is None
                            )
                        )
                        sup_step = student_runner.forward_step(
                            adapter,
                            b_sup["input_ids"],
                            num_passes=T_cur,
                            think_mask=b_sup["think_mask"],
                            h_prelude=b_sup["h_prelude"],
                            compute_ref_logits=need_t1_ref,
                            compute_route_hinge=False,
                        )
                        ce_sup, _, _ = compute_doc_norm_ce_loss(
                            sup_step.loop_logits,
                            b_sup["labels"],
                            b_sup["ce_mask"],
                            doc_ids=b_sup["doc_ids"],
                            ce_doc_norm=cfg.ce_doc_norm,
                            shift_logits=True,
                        )
                        kl_sup, _ = _compute_teacher_kl_and_stop(
                            sup_step.loop_logits,
                            b_sup["labels"],
                            b_sup["think_mask"],
                            teacher_logits=sup_step.ref_logits,
                            teacher_topk_ids=b_sup["teacher_topk_ids"],
                            teacher_topk_logprobs=b_sup["teacher_topk_logprobs"],
                            lam_kl=cfg.sup_lam_kl,
                            lam_stop=0.0,
                            close_id=eff_close_id,
                            kl_temperature=cfg.kl_temperature,
                        )
                        w_ce_frac = (
                            (sup_doc_w[m_idx] / sum_sup_w) if sum_sup_w > 0.0 else inv_g
                        )
                        loss_sup = 0.5 * (w_ce_frac * ce_sup + inv_g * float(cfg.sup_lam_kl) * kl_sup)
                        if not bool(torch.isfinite(loss_sup).all().item()):
                            raise FloatingPointError(f"Non-finite domain-merge sup loss at step {step}")
                        if loss_sup.requires_grad:
                            loss_sup.backward()

                        acc_total += float(loss_sup.detach().item())
                        acc_ce += float(ce_sup.detach().item()) * w_ce_frac
                        acc_sup_kl += float(kl_sup.detach().item()) * inv_g
                        del sup_step, ce_sup, kl_sup, loss_sup

                        # --- Micro-batch B (50%): Pure <think> Retention KL + Stop vs Unmodified Teacher ---
                        b_ret = ret_prepared[m_idx]
                        with torch.no_grad():
                            t_ret_out = teacher_runner.forward(
                                input_ids=b_ret["input_ids"],
                                h_prelude=b_ret["h_prelude"],
                                think_mask=b_ret["think_mask"],
                                num_passes=T_cur,
                                return_logits=True,
                                track_router_overlap=False,
                                compute_route_hinge=False,
                            )
                            assert t_ret_out.logits is not None
                            tr_full, tr_tk_ids, tr_tk_lp, tr_close_lp = _compress_teacher_logits(
                                t_ret_out.logits,
                                close_id=eff_close_id,
                                teacher_topk=cfg.teacher_topk,
                            )
                            ret_anchor = t_ret_out.anchor.detach()
                            del t_ret_out

                        s_ret_out = student_runner.forward(
                            input_ids=b_ret["input_ids"],
                            h_prelude=ret_anchor,
                            think_mask=b_ret["think_mask"],
                            num_passes=T_cur,
                            return_logits=True,
                            track_router_overlap=False,
                            compute_route_hinge=False,
                        )
                        assert s_ret_out.logits is not None
                        kl_ret, stop_ret = _compute_teacher_kl_and_stop(
                            s_ret_out.logits,
                            b_ret["labels"],
                            b_ret["think_mask"],
                            teacher_logits=tr_full,
                            teacher_topk_ids=tr_tk_ids,
                            teacher_topk_logprobs=tr_tk_lp,
                            teacher_close_logprob=tr_close_lp,
                            lam_kl=cfg.ret_lam_kl,
                            lam_stop=cfg.ret_lam_stop,
                            close_id=eff_close_id,
                            stop_mode=cfg.stop_mode,
                            kl_temperature=cfg.kl_temperature,
                        )
                        loss_ret = (
                            0.5
                            * inv_g
                            * (float(cfg.ret_lam_kl) * kl_ret + float(cfg.ret_lam_stop) * stop_ret)
                        )
                        if not bool(torch.isfinite(loss_ret).all().item()):
                            raise FloatingPointError(f"Non-finite domain-merge ret loss at step {step}")
                        if loss_ret.requires_grad:
                            loss_ret.backward()

                        acc_total += float(loss_ret.detach().item())
                        acc_ret_kl += float(kl_ret.detach().item()) * inv_g
                        acc_ret_stop += float(stop_ret.detach().item()) * inv_g
                        acc_kl += float(kl_ret.detach().item()) * inv_g
                        acc_stop += float(stop_ret.detach().item()) * inv_g

                        del s_ret_out, tr_full, tr_tk_ids, tr_tk_lp, tr_close_lp, kl_ret, stop_ret, loss_ret
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                # Gradient clipping strictly over trainable LoRA parameters ONLY
                if cfg.grad_clip > 0.0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            trainable_params, max_norm=float(cfg.grad_clip)
                        ).item()
                    )
                else:
                    sq = sum(
                        float(p.grad.detach().float().pow(2).sum().item())
                        for p in trainable_params
                        if p.grad is not None
                    )
                    grad_norm = math.sqrt(sq)

                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite grad_norm ({grad_norm}) at step {step}")

                lr_scale = compute_lr_scale(
                    step, cfg.total_steps, cfg.warmup_steps, cfg.min_lr_ratio
                )
                for grp in optimizer.param_groups:
                    grp["lr"] = float(grp["base_lr"]) * lr_scale

                optimizer.step()

                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()

                step_s = max(0.0, clock() - step_t0)
                elapsed_post = max(0.0, clock() - window_start)
                post_mem_gib = mem_probe()
                last_step = step + 1
                steps_run += 1

                rec: Dict[str, Any] = {
                    "step": int(step),
                    "global_step": int(last_step),
                    "merge_mode": cfg.merge_mode,
                    "T": int(T_cur),
                    "loss_total": float(acc_total),
                    "ce_loss": float(acc_ce),
                    "kl_loss": float(acc_kl),
                    "stop_loss": float(acc_stop),
                    "sup_kl_stock": float(acc_sup_kl),
                    "ret_kl_teacher": float(acc_ret_kl),
                    "ret_stop_teacher": float(acc_ret_stop),
                    "pass0_kv_reused_layers": int(pass0_kv_reused),
                    "grad_norm": float(grad_norm),
                    "lr": float(cfg.lora_lr * lr_scale),
                    "lr_scale": float(lr_scale),
                    "mem_available_gib": post_mem_gib,
                    "step_s": float(step_s),
                    "elapsed_s": float(elapsed_post),
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                loss_history.append(float(acc_total))
                metrics_history.append(rec)

                if (
                    cfg.ckpt_every > 0
                    and (last_step % cfg.ckpt_every == 0)
                    and last_step < cfg.total_steps
                ):
                    last_max_diff = _checkpoint(last_step, "periodic", snapshot=True)

                if last_step < cfg.total_steps:
                    if (
                        cfg.mem_floor_gib > 0.0
                        and post_mem_gib is not None
                        and post_mem_gib < cfg.mem_floor_gib
                    ):
                        stop_reason = "mem_floor"
                        last_max_diff = _checkpoint(last_step, stop_reason)
                        break
                    if (
                        cfg.max_window_minutes is not None
                        and elapsed_post >= cfg.max_window_minutes * 60.0
                    ):
                        stop_reason = "window_timeout"
                        last_max_diff = _checkpoint(last_step, stop_reason)
                        break

        completed = stop_reason == "completed"
        if completed:
            last_max_diff = _checkpoint(last_step, "completed")
    finally:
        for sh in owned_shards:
            sh.close()

    return ContinualMergeResult(
        merge_mode=cfg.merge_mode,
        out_dir=out_dir,
        adapter_path=adapter_path,
        metrics_path=metrics_path,
        trainer_state_path=trainer_state_path,
        start_step=start_step,
        last_step=last_step,
        steps_run=steps_run,
        completed=completed,
        stop_reason=stop_reason,
        exit_code=0,
        frozen_scaffold_max_abs_diff=float(last_max_diff),
        trainable_param_count=int(trainable_param_count),
        frozen_param_count=int(frozen_param_count),
        preserved_bridge_keys=sorted(bridges.keys()),
        loss_history=loss_history,
        metrics_history=metrics_history,
    )


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Frozen-Scaffold Continual Merge & R1-UNLOOP Trainer for Looped Qwen3.8-Flash-Next (GB10)"
    )
    ap.add_argument(
        "--merge-mode",
        default="r1-unloop",
        choices=list(VALID_MERGE_MODES),
        help="Training recipe: 'r1-unloop' (full_pass -> R1 shared_prefix think_only) or 'domain-merge' (50/50 CE + retention)",
    )
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a 100%% CPU zero-dependency end-to-end smoke run on TinySyntheticFrozenTrunk",
    )
    ap.add_argument(
        "--source-ckpt",
        default=None,
        help="Path to warm-start adapter .safetensors (canonical v4 or alesha-v3 with dflash_bridges.*)",
    )
    ap.add_argument(
        "--geometry",
        default="G0",
        choices=sorted(GEOMETRY_DOCKET.keys()),
        help="Geometry preset when no --source-ckpt is provided (G0..G3)",
    )
    ap.add_argument("--passes", default="2,3", help="Comma-separated pass depth curriculum (e.g. '2,3')")
    ap.add_argument("--kv-mode", default=None, choices=list(VALID_KV_MODES))
    ap.add_argument("--loop-span", default=None, choices=list(VALID_LOOP_SPANS))
    ap.add_argument("--k-loop", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None, help="Total optimizer steps (default: 24, or 3 in smoke)")
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lora-lr", type=float, default=None, help="Peak LoRA learning rate (default: 1.5e-5)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument(
        "--ce-doc-norm",
        default="sqrt",
        choices=list(VALID_CE_DOC_NORMS),
        help="Per-document CE normalization ('sqrt', 'none', or 'doc'; default: 'sqrt')",
    )
    ap.add_argument("--lam-kl", type=float, default=1.0, help="Online teacher KL weight (r1-unloop & domain-merge ret)")
    ap.add_argument("--lam-stop", type=float, default=0.30, help="One-sided </think> stop-guard weight")
    ap.add_argument("--sup-lam-kl", type=float, default=0.15, help="Stock T=1 anchor KL weight on domain-merge sup")
    ap.add_argument("--ce-weight", type=float, default=0.0, help="Optional verified concise/tool CE weight in r1-unloop")
    ap.add_argument("--teacher-topk", type=int, default=128, help="Compact top-K KL on large vocab (<=0 for exact full vocab)")
    ap.add_argument("--data", default=None, help="Pre-tokenized JSONL trace dataset")
    ap.add_argument("--sup-data", default=None, help="Verified target CE JSONL for domain-merge")
    ap.add_argument("--ret-data", default=None, help="<think> retention JSONL for domain-merge")
    ap.add_argument(
        "--prelude-shard",
        default=None,
        help="Path to PreludeCacheShard (.safetensors file OR multi-shard directory)",
    )
    ap.add_argument("--sup-prelude-shard", default=None, help="Prelude shard/dir for domain-merge sup")
    ap.add_argument("--ret-prelude-shard", default=None, help="Prelude shard/dir for domain-merge ret")
    ap.add_argument("--model-dir", default=None, help="Frozen EXL3 model pack path for GB10 runner")
    ap.add_argument("--resident-exl3", dest="resident_exl3", action="store_true", default=True)
    ap.add_argument("--stream-exl3", dest="resident_exl3", action="store_false")
    ap.add_argument("--checkpoint-mode", default="auto", choices=("auto", "none", "gdn", "layer"))
    ap.add_argument("--expert-chunk-size", type=int, default=None)
    ap.add_argument("--no-unpad", dest="unpad_sequences", action="store_false", default=True)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--max-window-minutes", type=float, default=None)
    ap.add_argument("--mem-floor-gib", type=float, default=None)
    ap.add_argument("--ckpt-every", type=int, default=8)
    ap.add_argument("--resume", default=None, help="Resume directory or .safetensors path")
    ap.add_argument("--out-dir", default="runs/continual_merge_gb10")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    return ap


def config_from_args(args: argparse.Namespace) -> ContinualMergeConfig:
    smoke = bool(args.synthetic_smoke)
    return ContinualMergeConfig(
        merge_mode=args.merge_mode,
        geometry=args.geometry,
        passes=_parse_passes(args.passes),
        kv_mode=args.kv_mode,
        loop_span=args.loop_span,
        k_loop=args.k_loop,
        lora_lr=(2e-3 if smoke else 1.5e-5) if args.lora_lr is None else float(args.lora_lr),
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        warmup_steps=(1 if smoke else 4) if args.warmup_steps is None else int(args.warmup_steps),
        total_steps=(3 if smoke else 24) if args.steps is None else int(args.steps),
        grad_accum=int(args.grad_accum),
        ce_doc_norm=args.ce_doc_norm,
        r1_lam_kl=float(args.lam_kl),
        r1_lam_stop=float(args.lam_stop),
        r1_ce_weight=float(args.ce_weight),
        sup_lam_kl=float(args.sup_lam_kl),
        ret_lam_kl=float(args.lam_kl),
        ret_lam_stop=float(args.lam_stop),
        teacher_topk=int(args.teacher_topk) if args.teacher_topk is not None else None,
        max_window_minutes=args.max_window_minutes,
        mem_floor_gib=(0.0 if smoke else 8.0) if args.mem_floor_gib is None else float(args.mem_floor_gib),
        ckpt_every=int(args.ckpt_every),
        source_ckpt=args.source_ckpt,
        resume_from=args.resume,
        out_dir=args.out_dir,
        data_path=args.data,
        sup_data_path=args.sup_data,
        ret_data_path=args.ret_data,
        prelude_shard=args.prelude_shard,
        sup_prelude_shard=args.sup_prelude_shard,
        ret_prelude_shard=args.ret_prelude_shard,
        model_dir=args.model_dir,
        resident_exl3=bool(args.resident_exl3),
        checkpoint_mode=args.checkpoint_mode,
        expert_chunk_size=args.expert_chunk_size,
        unpad_sequences=bool(args.unpad_sequences),
        seq_len=(28 if smoke else int(args.seq_len)),
        seed=int(args.seed),
        synthetic_smoke=smoke,
        device=("cpu" if smoke else args.device) if args.device is None else args.device,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    res = run_continual_merge(cfg)
    summary = {
        "merge_mode": res.merge_mode,
        "out_dir": str(res.out_dir),
        "adapter_path": str(res.adapter_path),
        "metrics_path": str(res.metrics_path),
        "start_step": res.start_step,
        "last_step": res.last_step,
        "steps_run": res.steps_run,
        "completed": res.completed,
        "stop_reason": res.stop_reason,
        "frozen_scaffold_max_abs_diff": res.frozen_scaffold_max_abs_diff,
        "trainable_param_count": res.trainable_param_count,
        "frozen_param_count": res.frozen_param_count,
        "preserved_bridge_keys": res.preserved_bridge_keys,
    }
    print(json.dumps(summary), flush=True)
    return int(res.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ContinualMergeConfig",
    "ContinualMergeResult",
    "VALID_CE_DOC_NORMS",
    "VALID_MERGE_MODES",
    "assert_frozen_scaffold_unchanged",
    "build_arg_parser",
    "compute_doc_ce_weight_sum",
    "compute_doc_norm_ce_loss",
    "config_from_args",
    "freeze_recurrence_scaffold",
    "get_readout_start_layer",
    "init_synthetic_warmstart_adapter",
    "is_frozen_scaffold_key",
    "is_protected_readout_key",
    "is_trainable_merge_lora_key",
    "load_adapter_preserving_bridges",
    "main",
    "run_continual_merge",
    "save_adapter_with_bridges_atomic",
    "snapshot_frozen_tensors",
]
