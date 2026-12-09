#!/usr/bin/env python3
"""Phase 3 RTX 5090 4-step speculative overlap-loss MTP draft-head calibrator.

Implements prestonlogan's 4-step speculative overlap objective::

    L_total = KL(p || q) + alpha_overlap * (1 - sum_x min(p_x, q_x))

with exact tail-mass accounting from SparkFold's sparse top-K (``K=64``) logits + full-vocab
``lse``, chained across ``4`` autoregressive MTP rollout steps to maximize multi-step
speculative acceptance ``E[min(1, p / q)]``.

Exports drop-in ``.safetensors`` draft heads directly consumable by SparkFold's
``TF_MTP_HEAD`` / ``TF_MTP_HEAD_LONG`` (``heads.py`` / ``exl3.py``) while leaving stock
``v4`` strictly untouched.

House & RTX 5090 safety:
  * Runs read-only ``check_rtx5090_preflight()`` before touching GPU memory; cleanly aborts
    with exit code ``4`` if game mode or insufficient free VRAM is detected (never disables
    game mode unasked).
  * Refuses to overwrite ``--base-mtp``.
  * ``--synthetic-smoke`` runs a tiny 100% CPU end-to-end training + export smoke check.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flash_loop.config import LoopConfig
from training.capture_loop_streams import (
    build_loop_provenance,
    compute_file_sha256,
    generate_synthetic_shard_dir,
    load_capture_dataset,
)


PREFLIGHT_ABORT_EXIT_CODE: int = 4

# Exact SparkFold MTP head parameter layout (matches tools/draft_head/sources.py & exl3.py)
SPARKFOLD_MTP_EXL3_LINEARS: Tuple[str, ...] = (
    "fc_embedding",
    "fc_hidden",
    "layers.0.attn_hyper_connection.input_mix_weight_down",
    "layers.0.attn_hyper_connection.input_mix_weight_up",
    "layers.0.attn_hyper_connection.block_inject_weight",
    "layers.0.mlp_hyper_connection.input_mix_weight_down",
    "layers.0.mlp_hyper_connection.input_mix_weight_up",
    "layers.0.mlp_hyper_connection.block_inject_weight",
    "hyper_connection_mixer.input_mix_weight_down",
    "hyper_connection_mixer.input_mix_weight_up",
    "layers.0.self_attn.q_proj",
    "layers.0.self_attn.k_proj",
    "layers.0.self_attn.v_proj",
    "layers.0.self_attn.o_proj",
    "layers.0.mlp.shared_expert_gate",
    "layers.0.mlp.gate",
)

SPARKFOLD_MTP_SHARED_EXPERT_LINEARS: Tuple[str, ...] = (
    "layers.0.mlp.shared_expert.gate_proj",
    "layers.0.mlp.shared_expert.up_proj",
    "layers.0.mlp.shared_expert.down_proj",
)

SPARKFOLD_MTP_ALL_LINEARS: Tuple[str, ...] = (
    SPARKFOLD_MTP_EXL3_LINEARS + SPARKFOLD_MTP_SHARED_EXPERT_LINEARS
)

SPARKFOLD_MTP_NORMS: Tuple[str, ...] = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "layers.0.attn_hyper_connection.hc_norm.weight",
    "layers.0.mlp_hyper_connection.hc_norm.weight",
    "hyper_connection_mixer.hc_norm.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
)

# Exact 23 keys in SparkFold EXL3 TF_MTP_HEAD / TF_MTP_HEAD_LONG files (e.g. mtp_head-exl3-4.05-v4.safetensors)
SPARKFOLD_MTP_EXL3_KEYS: Tuple[str, ...] = tuple(
    sorted(
        [f"mtp.{n}.weight" for n in SPARKFOLD_MTP_EXL3_LINEARS]
        + [f"mtp.{n}" for n in SPARKFOLD_MTP_NORMS]
    )
)

# Exact 26 keys in SparkFold ModelOpt TF_MTP_HEAD files
SPARKFOLD_MTP_MODELOPT_KEYS: Tuple[str, ...] = tuple(
    sorted(
        [f"mtp.{n}.weight" for n in SPARKFOLD_MTP_ALL_LINEARS]
        + [f"mtp.{n}" for n in SPARKFOLD_MTP_NORMS]
    )
)

DEFAULT_GAME_BLOCKER_PROCS: Tuple[str, ...] = (
    "gamescope",
    "steam_app_",
    "wine64-preloader",
    "wineserver",
)


# =============================================================================
# 1. Exact Speculative Overlap Loss & 4-Step Chained Rollout Objective
# =============================================================================


def speculative_overlap_loss(
    student_logits: torch.Tensor,
    target_topk_ids: torch.Tensor,
    target_topk_vals: torch.Tensor,
    target_lse: torch.Tensor,
    *,
    temperature: float = 1.0,
    alpha_overlap: float = 1.0,
    mask: Optional[torch.Tensor] = None,
    vocab_col_map: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute forward KL + exact speculative rejection loss ``1 - sum min(p, q)``.

    Properly accounts for tail probability mass outside the sparse top-K support using
    full-vocabulary ``target_lse`` so ``sum_k p_k + p_tail == 1`` holds exactly:

    * Forward KL on the coarse-grained simplex ``(p_1..p_K, p_tail)`` vs ``(q_1..q_K, q_tail)``:
      strictly non-negative (Gibbs' inequality) and equals exact full-vocab ``KL(p || q)``
      whenever ``p_tail == 0``.
    * Expected speculative acceptance:
      ``E[min(1, p/q)] = sum_{k in S} min(p_k, q_k) + min(p_tail, q_tail)``
      so ``overlap_loss = 1 - expected_accept == 0.5 * ||p_tilde - q_tilde||_1`` (exact
      Total Variation distance).

    Args:
        student_logits: ``[..., V]`` student logits (full vocab or draft vocab).
        target_topk_ids: ``[..., K]`` integer target token IDs for top-K logits.
        target_topk_vals: ``[..., K]`` float target top-K logit values.
        target_lse: ``[...]`` (or ``[..., 1]``) full-vocab log-sum-exp of target logits.
        temperature: Positive temperature scaling applied to both distributions.
        alpha_overlap: Weight on the ``1 - sum min(p, q)`` speculative overlap term.
        mask: Optional ``[...]`` boolean or non-negative float row weight mask.
        vocab_col_map: Optional ``[V_full]`` mapping full token IDs -> draft column ``[0..V-1]``
            or ``-1`` if absent from the draft vocabulary.
        eps: Numerical floor for tail log-probabilities.

    Returns:
        ``(total_loss, kl_loss, overlap_loss, mean_expected_accept)`` as scalar FP32 tensors.
    """
    tau = float(temperature)
    if not (math.isfinite(tau) and tau > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    alpha = float(alpha_overlap)
    if not (math.isfinite(alpha) and alpha >= 0.0):
        raise ValueError(f"alpha_overlap must be finite and >= 0, got {alpha_overlap!r}")

    if student_logits.ndim < 2:
        raise ValueError(f"student_logits must have shape [..., V], got {tuple(student_logits.shape)}")

    V = int(student_logits.shape[-1])
    K = int(target_topk_ids.shape[-1])
    if V <= 0 or K <= 0:
        raise ValueError(f"student vocab V={V} and topk K={K} must be positive")

    leading_shape = tuple(student_logits.shape[:-1])
    if tuple(target_topk_ids.shape[:-1]) != leading_shape or tuple(target_topk_vals.shape) != (*leading_shape, K):
        raise ValueError(
            f"Shape mismatch: student_logits={tuple(student_logits.shape)}, "
            f"target_topk_ids={tuple(target_topk_ids.shape)}, target_topk_vals={tuple(target_topk_vals.shape)}"
        )

    lse_clean = target_lse.squeeze(-1) if (target_lse.ndim == target_topk_vals.ndim and target_lse.shape[-1] == 1) else target_lse
    if tuple(lse_clean.shape) != leading_shape:
        raise ValueError(
            f"target_lse shape {tuple(target_lse.shape)} incompatible with leading shape {leading_shape}"
        )

    logits_2d = student_logits.reshape(-1, V).float()
    ids_2d = target_topk_ids.reshape(-1, K).to(device=logits_2d.device, dtype=torch.long)
    vals_2d = target_topk_vals.reshape(-1, K).to(device=logits_2d.device, dtype=torch.float32)
    lse_1d = lse_clean.reshape(-1).to(device=logits_2d.device, dtype=torch.float32)
    N = int(logits_2d.shape[0])

    if N == 0:
        zero = logits_2d.sum() * 0.0
        return zero, zero, zero, zero

    # 1. Exact target probabilities on sparse top-K + tail probability mass from target_lse
    valid_val = torch.isfinite(vals_2d) & (vals_2d > -1e30)
    neg_big = torch.full_like(vals_2d, -1e9)
    safe_vals = torch.where(valid_val, vals_2d, neg_big)
    top_lse_1 = torch.logsumexp(safe_vals, dim=-1)
    lse_1_eff = torch.maximum(lse_1d, top_lse_1)

    if tau == 1.0:
        raw_log_p = torch.where(valid_val, vals_2d - lse_1_eff.unsqueeze(-1), neg_big)
    else:
        p_supp_1 = torch.where(
            valid_val, torch.exp((vals_2d - lse_1_eff.unsqueeze(-1)).clamp(max=0.0)), torch.zeros_like(vals_2d)
        ).sum(dim=-1)
        p_tail_1 = (1.0 - p_supp_1).clamp(min=0.0)
        vals_t = torch.where(valid_val, vals_2d / tau, neg_big)
        top_lse_t = torch.logsumexp(vals_t, dim=-1)

        has_tail_1 = p_tail_1 > 1e-7
        safe_pt1 = torch.where(has_tail_1, p_tail_1, torch.ones_like(p_tail_1))
        tail_lse_1 = lse_1_eff + torch.log(safe_pt1)
        pos_inf = torch.full_like(vals_2d, float("inf"))
        z_min = torch.where(valid_val, vals_2d, pos_inf).min(dim=-1).values
        z_min = torch.where(torch.isfinite(z_min), z_min, torch.zeros_like(z_min))
        tail_lse_t = tail_lse_1 + z_min * (1.0 / tau - 1.0)
        lse_t_eff = torch.where(has_tail_1, torch.logaddexp(top_lse_t, tail_lse_t), top_lse_t)
        raw_log_p = torch.where(valid_val, vals_t - lse_t_eff.unsqueeze(-1), neg_big)

    p_k = torch.where(valid_val, torch.exp(raw_log_p.clamp(max=0.0)), torch.zeros_like(vals_2d))
    # Guard against 1-ULP float32 sum > 1.0 so sum(p_k) + p_tail == 1.0 strictly
    over = p_k.sum(dim=-1).clamp(min=1.0)
    p_k = p_k / over.unsqueeze(-1)
    log_p_k = torch.where(valid_val, raw_log_p - torch.log(over).unsqueeze(-1), torch.zeros_like(vals_2d))
    p_all_sum = p_k.sum(dim=-1).clamp(min=0.0, max=1.0)
    p_tail = (1.0 - p_all_sum).clamp(min=0.0)

    # 2. Student log-probabilities & probabilities on top-K support + tail
    log_q_full = F.log_softmax(logits_2d / tau, dim=-1)
    if vocab_col_map is not None:
        col_map = vocab_col_map.to(device=logits_2d.device, dtype=torch.long)
        safe_full_ids = ids_2d.clamp(min=0, max=col_map.shape[0] - 1)
        col = col_map[safe_full_ids]
        in_vocab = valid_val & (ids_2d >= 0) & (ids_2d < col_map.shape[0]) & (col >= 0) & (col < V)
        gather_idx = col.clamp(min=0, max=V - 1)
    else:
        if bool((valid_val & ((ids_2d < 0) | (ids_2d >= V))).any().item()):
            raise ValueError(f"target_topk_ids contains index outside student vocab [0, {V})")
        in_vocab = valid_val
        gather_idx = ids_2d.clamp(min=0, max=V - 1)

    log_q_k = torch.gather(log_q_full, dim=-1, index=gather_idx)
    q_k = torch.where(in_vocab, torch.exp(log_q_k), torch.zeros_like(log_q_k))
    q_supp_sum = q_k.sum(dim=-1).clamp(min=0.0, max=1.0)
    q_tail = (1.0 - q_supp_sum).clamp(min=0.0)

    # 3. Sparse-support + lumped-tail forward KL(p || q) >= 0 (NaN-free backward via safe operands)
    kl_supp = torch.where(in_vocab, p_k * (log_p_k - log_q_k), torch.zeros_like(p_k)).sum(dim=-1)
    if vocab_col_map is None:
        p_tail_kl = p_tail
    else:
        p_in_sum = torch.where(in_vocab, p_k, torch.zeros_like(p_k)).sum(dim=-1).clamp(min=0.0, max=1.0)
        p_tail_kl = (1.0 - p_in_sum).clamp(min=0.0)

    tail_eps = max(float(eps), 1e-6)
    has_tail_kl = p_tail_kl > tail_eps
    safe_pt = torch.where(has_tail_kl, p_tail_kl, torch.ones_like(p_tail_kl))
    safe_qt = torch.where(has_tail_kl, q_tail.clamp(min=float(eps)), torch.ones_like(q_tail))
    kl_tail = torch.where(
        has_tail_kl,
        safe_pt * (torch.log(safe_pt) - torch.log(safe_qt)),
        torch.zeros_like(p_tail_kl),
    )
    kl_per_row = (kl_supp + kl_tail).clamp(min=0.0)

    # 4. Exact expected speculative acceptance E[min(1, p/q)] = sum min(p, q) and TV overlap loss
    supp_overlap = torch.where(in_vocab, torch.minimum(p_k, q_k), torch.zeros_like(p_k)).sum(dim=-1)
    tail_overlap = torch.minimum(p_tail, q_tail)
    raw_accept = supp_overlap + tail_overlap
    accept_per_row = raw_accept.clamp(min=0.0, max=1.0)
    overlap_per_row = (1.0 - raw_accept).clamp(min=0.0, max=1.0)

    # 5. Reduction (optional per-row mask / weights)
    if mask is not None:
        if tuple(mask.shape) != leading_shape:
            raise ValueError(f"mask shape {tuple(mask.shape)} != leading shape {leading_shape}")
        w = mask.reshape(-1).to(device=logits_2d.device, dtype=torch.float32).clamp(min=0.0)
        denom = w.sum().clamp(min=1e-8)
        kl_loss = (kl_per_row * w).sum() / denom
        overlap_loss = (overlap_per_row * w).sum() / denom
        mean_expected_accept = (accept_per_row * w).sum() / denom
    else:
        kl_loss = kl_per_row.mean()
        overlap_loss = overlap_per_row.mean()
        mean_expected_accept = accept_per_row.mean()

    total_loss = kl_loss + alpha * overlap_loss
    return total_loss, kl_loss, overlap_loss, mean_expected_accept


def chained_mtp_overlap_loss(
    step_logits_list: Sequence[torch.Tensor],
    target_ids_list: Sequence[torch.Tensor],
    target_vals_list: Sequence[torch.Tensor],
    target_lse_list: Sequence[torch.Tensor],
    *,
    step_weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
    alpha_overlap: float = 1.0,
    temperature: float = 1.0,
    step_masks: Optional[Sequence[Optional[torch.Tensor]]] = None,
    vocab_col_map: Optional[torch.Tensor] = None,
    normalize_weights: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """4-step chained MTP rollout objective maximizing multi-step speculative acceptance.

    Evaluates ``speculative_overlap_loss`` at each chained rollout depth ``d = 1..D``,
    aggregates with ``step_weights``, and reports per-step losses plus analytical expected
    accepted draft tokens ``sum_{d=1}^D prod_{j=1}^d alpha_j``.
    """
    num_steps = len(step_logits_list)
    if num_steps < 1:
        raise ValueError("step_logits_list must be non-empty")
    if not (
        len(target_ids_list) == num_steps
        and len(target_vals_list) == num_steps
        and len(target_lse_list) == num_steps
    ):
        raise ValueError(
            f"All step lists must have identical length ({num_steps}); got "
            f"ids={len(target_ids_list)}, vals={len(target_vals_list)}, lse={len(target_lse_list)}"
        )
    if step_masks is not None and len(step_masks) != num_steps:
        raise ValueError(f"step_masks length ({len(step_masks)}) != num_steps ({num_steps})")
    if len(step_weights) < num_steps:
        raise ValueError(f"step_weights has {len(step_weights)} entries for {num_steps} rollout steps")

    weights = [float(w) for w in step_weights[:num_steps]]
    if any((not math.isfinite(w)) or w < 0.0 for w in weights):
        raise ValueError(f"step_weights must be finite and >= 0, got {weights}")
    w_total = sum(weights)
    if w_total <= 0.0:
        raise ValueError(f"step_weights must sum to > 0, got {weights}")
    norm_div = w_total if normalize_weights else 1.0

    dev = step_logits_list[0].device
    total_acc = torch.zeros((), dtype=torch.float32, device=dev)
    kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ov_acc = torch.zeros((), dtype=torch.float32, device=dev)
    accept_acc = torch.zeros((), dtype=torch.float32, device=dev)

    per_step_total: List[float] = []
    per_step_kl: List[float] = []
    per_step_overlap: List[float] = []
    per_step_accept: List[float] = []

    for d in range(num_steps):
        sm = None if step_masks is None else step_masks[d]
        t_d, kl_d, ov_d, acc_d = speculative_overlap_loss(
            step_logits_list[d],
            target_ids_list[d],
            target_vals_list[d],
            target_lse_list[d],
            temperature=temperature,
            alpha_overlap=alpha_overlap,
            mask=sm,
            vocab_col_map=vocab_col_map,
        )
        wd = weights[d] / norm_div
        if wd > 0.0:
            total_acc = total_acc + wd * t_d
            kl_acc = kl_acc + wd * kl_d
            ov_acc = ov_acc + wd * ov_d
            accept_acc = accept_acc + wd * acc_d
        per_step_total.append(float(t_d.detach().item()))
        per_step_kl.append(float(kl_d.detach().item()))
        per_step_overlap.append(float(ov_d.detach().item()))
        per_step_accept.append(float(acc_d.detach().item()))

    survival = 1.0
    expected_accepted_tokens = 0.0
    for a in per_step_accept:
        survival *= max(0.0, min(1.0, a))
        expected_accepted_tokens += survival

    metrics: Dict[str, Any] = {
        "total_loss": float(total_acc.detach().item()),
        "kl_loss": float(kl_acc.detach().item()),
        "overlap_loss": float(ov_acc.detach().item()),
        "mean_expected_accept": float(accept_acc.detach().item()),
        "expected_accepted_tokens": float(expected_accepted_tokens),
        "per_step_total": per_step_total,
        "per_step_kl": per_step_kl,
        "per_step_overlap": per_step_overlap,
        "per_step_accept": per_step_accept,
        "step_weights": weights,
    }
    return total_acc, metrics


# =============================================================================
# 2. StandaloneMTPHead (Matches SparkFold tools/draft_head/mtp_head.py Layout)
# =============================================================================


@dataclass
class MTPHeadConfig:
    """Architecture config for ``StandaloneMTPHead`` (defaults match Qwen3.8-Flash-Next)."""

    hidden_size: int = 2560
    hc_count: int = 4
    hc_low: int = 320
    num_attention_heads: int = 24
    num_key_value_heads: int = 2
    head_dim: int = 256
    rotary_dim: int = 64
    num_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 640
    shared_expert_intermediate_size: int = 640
    vocab_size: int = 248320
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e7
    train_shared_expert: bool = False  # False for EXL3 packs (shared expert lives in grouped EXL3 table)
    use_routed_experts: bool = True
    bf16_ste: bool = True

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.hc_count <= 0 or self.hc_low <= 0:
            raise ValueError("hidden_size, hc_count, and hc_low must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0 or self.rotary_dim > self.head_dim:
            raise ValueError(f"rotary_dim ({self.rotary_dim}) must be even and in (0, head_dim={self.head_dim}]")
        if self.num_experts <= 0 or self.num_experts_per_tok <= 0:
            raise ValueError("num_experts and num_experts_per_tok must be positive")

    @property
    def hc_hidden(self) -> int:
        return self.hc_count * self.hidden_size

    @classmethod
    def from_loop_config(cls, cfg: LoopConfig, **overrides: Any) -> "MTPHeadConfig":
        hc_low = 320 if cfg.hidden_size >= 2560 else max(8, min(320, cfg.hc_hidden // 8))
        rot = 64 if cfg.head_dim >= 256 else max(2, min(64, (cfg.head_dim // 2) * 2))
        kwargs: Dict[str, Any] = dict(
            hidden_size=cfg.hidden_size,
            hc_count=cfg.hc_count,
            hc_low=hc_low,
            num_attention_heads=cfg.num_attention_heads,
            num_key_value_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            rotary_dim=rot,
            num_experts=cfg.num_experts,
            num_experts_per_tok=cfg.num_experts_per_tok,
            moe_intermediate_size=cfg.moe_intermediate_size,
            shared_expert_intermediate_size=cfg.shared_expert_intermediate_size,
            vocab_size=cfg.vocab_size,
            rms_norm_eps=cfg.rms_norm_eps,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def make_tiny(cls, **overrides: Any) -> "MTPHeadConfig":
        defaults: Dict[str, Any] = dict(
            hidden_size=32,
            hc_count=4,
            hc_low=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rotary_dim=8,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            vocab_size=64,
            train_shared_expert=False,
            use_routed_experts=True,
            bf16_ste=False,
        )
        defaults.update(overrides)
        return cls(**defaults)


def expected_sparkfold_mtp_shapes(
    cfg: MTPHeadConfig,
    *,
    target_format: str = "exl3",
) -> Dict[str, Tuple[int, ...]]:
    """Return exact ``mtp.*`` tensor names and shapes expected by SparkFold's MTP head loader."""
    if target_format not in ("exl3", "modelopt"):
        raise ValueError(f"Unsupported target_format {target_format!r}; expected 'exl3' or 'modelopt'")

    D = cfg.hidden_size
    S = cfg.hc_count
    SD = S * D
    LOW = cfg.hc_low
    H = cfg.num_attention_heads
    KV = cfg.num_key_value_heads
    HD = cfg.head_dim
    E = cfg.num_experts
    NI = cfg.shared_expert_intermediate_size

    shapes: Dict[str, Tuple[int, ...]] = {
        "mtp.fc_embedding.weight": (D, D),
        "mtp.fc_hidden.weight": (D, D),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": (LOW, SD),
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": (SD, LOW),
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": (S, SD),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": (LOW, SD),
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": (SD, LOW),
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": (S, SD),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": (LOW, SD),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": (SD, LOW),
        "mtp.layers.0.self_attn.q_proj.weight": (2 * H * HD, D),
        "mtp.layers.0.self_attn.k_proj.weight": (KV * HD, D),
        "mtp.layers.0.self_attn.v_proj.weight": (KV * HD, D),
        "mtp.layers.0.self_attn.o_proj.weight": (D, H * HD),
        "mtp.layers.0.mlp.shared_expert_gate.weight": (1, D),
        "mtp.layers.0.mlp.gate.weight": (E, D),
        # 7 centred RMSNorm weights
        "mtp.pre_fc_norm_embedding.weight": (D,),
        "mtp.pre_fc_norm_hidden.weight": (SD,),
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": (SD,),
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": (SD,),
        "mtp.hyper_connection_mixer.hc_norm.weight": (SD,),
        "mtp.layers.0.self_attn.q_norm.weight": (HD,),
        "mtp.layers.0.self_attn.k_norm.weight": (HD,),
    }
    if target_format == "modelopt":
        shapes["mtp.layers.0.mlp.shared_expert.gate_proj.weight"] = (NI, D)
        shapes["mtp.layers.0.mlp.shared_expert.up_proj.weight"] = (NI, D)
        shapes["mtp.layers.0.mlp.shared_expert.down_proj.weight"] = (D, NI)
    return shapes


def _pdict_key(name: str) -> str:
    return name.replace(".", "__")


def _rms_norm(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    *,
    group: Optional[int] = None,
) -> torch.Tensor:
    shp = x.shape
    y = x.float()
    if group is not None:
        y = y.reshape(*shp[:-1], -1, group)
        scale = scale.reshape(-1, group)
    y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps) * scale
    return y.reshape(shp).to(x.dtype)


def _apply_rope(
    x: torch.Tensor,
    pos: torch.Tensor,
    rotary_dim: int,
    theta: float,
) -> torch.Tensor:
    half = rotary_dim // 2
    inv = theta ** (-torch.arange(half, device=x.device, dtype=torch.float64) / half)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    cos = ang.cos().float()[:, None, :]
    sin = ang.sin().float()[:, None, :]
    xf = x.float()
    a, b = xf[..., :half], xf[..., half:rotary_dim]
    if rotary_dim < xf.shape[-1]:
        out = torch.cat([a * cos - b * sin, b * cos + a * sin, xf[..., rotary_dim:]], dim=-1)
    else:
        out = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
    return out.to(x.dtype)


class StandaloneMTPHead(nn.Module):
    """Differentiable PyTorch MTP draft head matching SparkFold ``tools/draft_head/mtp_head.py``.

    Stores FP32 master parameters for all trainable linears (``fc_embedding``, ``fc_hidden``,
    the 3 Hyper-Connection mixers/injects, QSA projections, router gate, shared-expert gate,
    and optionally shared expert linears) and all 7 centred RMSNorm weights (``scale = 1 + w``).
    Routed experts, token embedding table, and LM / draft readout head stay strictly frozen.
    """

    def __init__(
        self,
        cfg: MTPHeadConfig,
        *,
        embed_weight: Optional[torch.Tensor] = None,
        lm_head: Optional[torch.Tensor] = None,
        routed_experts: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        vocab_col_map: Optional[torch.Tensor] = None,
        embed_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self._external_embed_fn = embed_fn

        gen: Optional[torch.Generator] = None
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))

        def _randn(shape: Tuple[int, ...], std: float) -> torch.Tensor:
            t = torch.randn(shape, generator=gen, dtype=torch.float32)
            return t * std

        all_shapes = expected_sparkfold_mtp_shapes(cfg, target_format="modelopt")
        trainable_linears = set(
            SPARKFOLD_MTP_ALL_LINEARS if cfg.train_shared_expert else SPARKFOLD_MTP_EXL3_LINEARS
        )

        lin_params: Dict[str, nn.Parameter] = {}
        for name in SPARKFOLD_MTP_ALL_LINEARS:
            sh = all_shapes[f"mtp.{name}.weight"]
            fan_in = sh[1]
            if name.endswith("block_inject_weight") or name.endswith("input_mix_weight_up"):
                init_t = _randn(sh, 0.02 * (fan_in ** -0.5))
            elif name in ("fc_embedding", "fc_hidden") and sh[0] == sh[1]:
                init_t = 0.5 * torch.eye(sh[0], dtype=torch.float32) + _randn(sh, 0.25 * (fan_in ** -0.5))
            else:
                init_t = _randn(sh, fan_in ** -0.5)

            k = _pdict_key(name)
            if name in trainable_linears:
                lin_params[k] = nn.Parameter(init_t)
            else:
                self.register_buffer("frozen_" + k, init_t, persistent=False)

        self.lin = nn.ParameterDict(lin_params)
        self.norms = nn.ParameterDict(
            {
                _pdict_key(n): nn.Parameter(torch.zeros(all_shapes[f"mtp.{n}"], dtype=torch.float32))
                for n in SPARKFOLD_MTP_NORMS
            }
        )

        # Frozen embedding table (optional if external embed_fn provided by SparkFold Source)
        if embed_weight is not None:
            self.register_buffer("embed_weight", embed_weight.detach().clone(), persistent=False)
        elif embed_fn is None:
            self.register_buffer(
                "embed_weight",
                _randn((cfg.vocab_size, cfg.hidden_size), cfg.hidden_size ** -0.5),
                persistent=False,
            )
        else:
            self.embed_weight = None  # type: ignore[assignment]

        # Frozen LM / draft readout head [V_draft, D]
        if lm_head is not None:
            self.register_buffer("lm_head", lm_head.detach().clone(), persistent=False)
        else:
            self.register_buffer(
                "lm_head",
                _randn((cfg.vocab_size, cfg.hidden_size), cfg.hidden_size ** -0.5),
                persistent=False,
            )

        # Optional full-vocab -> draft-vocab column map
        if vocab_col_map is not None:
            self.register_buffer("vocab_col_map", vocab_col_map.detach().to(torch.long), persistent=False)
        else:
            self.vocab_col_map = None  # type: ignore[assignment]

        # Optional frozen routed experts [E, NI, D] x2 and [E, D, NI]
        if routed_experts is not None:
            eg, eu, ed = routed_experts
            self.register_buffer("eg", eg.detach(), persistent=False)
            self.register_buffer("eu", eu.detach(), persistent=False)
            self.register_buffer("ed", ed.detach(), persistent=False)
        elif cfg.use_routed_experts:
            E, NI, D = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
            self.register_buffer("eg", _randn((E, NI, D), D ** -0.5), persistent=False)
            self.register_buffer("eu", _randn((E, NI, D), D ** -0.5), persistent=False)
            self.register_buffer("ed", _randn((E, D, NI), NI ** -0.5), persistent=False)
        else:
            self.eg = None  # type: ignore[assignment]
            self.eu = None  # type: ignore[assignment]
            self.ed = None  # type: ignore[assignment]

    @classmethod
    def from_sparkfold_source(
        cls,
        model_dir: Union[str, Path],
        *,
        base_mtp_path: Optional[Union[str, Path]] = None,
        draft_vocab_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        sparkfold_tools_dir: Optional[Union[str, Path]] = None,
    ) -> "StandaloneMTPHead":
        """Construct a production ``StandaloneMTPHead`` from a SparkFold checkpoint (read-only).

        Warm-starts trainable MTP weights from ``base_mtp_path`` (e.g. stock ``v4``) when given,
        while keeping the checkpoint and base MTP file strictly read-only.
        """
        tools_dir = (
            Path(sparkfold_tools_dir)
            if sparkfold_tools_dir is not None
            else Path(os.environ.get("SPARKFOLD_DRAFT_HEAD_DIR", "/path/to/tools/draft_head"))
        )
        src_dir = tools_dir.parents[1] / "src"
        for p in (tools_dir, src_dir):
            if p.is_dir() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

        import sources as SRC  # type: ignore[import-not-found]

        m_dir = Path(model_dir)
        dev_str = str(device)
        src = SRC.source(m_dir, device=dev_str)

        dv_path = (
            Path(draft_vocab_path)
            if draft_vocab_path is not None
            else (src_dir / "tensorfold/families/qwen4_exp/cuda/draft_vocab.txt")
        )
        draft_ids_np = np.unique(np.loadtxt(str(dv_path), dtype=np.int64).reshape(-1))
        draft_ids = torch.from_numpy(draft_ids_np).to(dev_str)
        draft_head = src.draft_rows(draft_ids)
        col = torch.full((248320,), -1, dtype=torch.long, device=dev_str)
        col[draft_ids] = torch.arange(len(draft_ids), device=dev_str, dtype=torch.long)

        eg, eu, ed = src.experts()
        cfg = MTPHeadConfig(
            train_shared_expert=(src.kind != "exl3"),
            use_routed_experts=True,
            bf16_ste=True,
        )
        mod = cls(
            cfg,
            embed_weight=None,
            lm_head=draft_head,
            routed_experts=(eg, eu, ed),
            vocab_col_map=col,
            embed_fn=src.embed_rows,
        ).to(dev_str)

        ov = src.read_head(Path(base_mtp_path)) if base_mtp_path is not None else {}
        with torch.no_grad():
            for name in SPARKFOLD_MTP_ALL_LINEARS:
                val = (ov[name] if name in ov else src.linear(name)).float().to(dev_str)
                k = _pdict_key(name)
                if k in mod.lin:
                    mod.lin[k].copy_(val)
                else:
                    getattr(mod, "frozen_" + k).copy_(val.to(torch.bfloat16))
            for name in SPARKFOLD_MTP_NORMS:
                val = (ov[name] if name in ov else src.norm(name)).float().to(dev_str)
                mod.norms[_pdict_key(name)].copy_(val)
        return mod

    def export_portable_bundle(self, out_path: Union[str, Path]) -> Path:
        """Save all frozen + warm-start MTP tensors to a single OS-portable ``.safetensors`` file.

        Enables pure-PyTorch RTX 5090 Windows training with ZERO Linux ``tensorfold`` / ``O_DIRECT``
        dependencies while preserving 100% exact EXL3 embeddings, draft_head, and 512 routed experts.
        """
        from dataclasses import asdict as _dc_asdict
        from safetensors.torch import save_file

        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        if self.embed_weight is not None:
            tensors["portable.embed_weight"] = self.embed_weight.detach().to(torch.bfloat16).cpu().contiguous()
        elif self._external_embed_fn is not None:
            all_ids = torch.arange(self.cfg.vocab_size, dtype=torch.long, device=self.lm_head.device)
            chunks = [self._external_embed_fn(all_ids[i : i + 16384]).to(torch.bfloat16).cpu() for i in range(0, self.cfg.vocab_size, 16384)]
            tensors["portable.embed_weight"] = torch.cat(chunks, dim=0).contiguous()
        tensors["portable.lm_head"] = self.lm_head.detach().to(torch.bfloat16).cpu().contiguous()
        if self.vocab_col_map is not None:
            tensors["portable.vocab_col_map"] = self.vocab_col_map.detach().to(torch.int32).cpu().contiguous()
        if self.eg is not None and self.eu is not None and self.ed is not None:
            tensors["portable.routed_eg"] = self.eg.detach().to(torch.bfloat16).cpu().contiguous()
            tensors["portable.routed_eu"] = self.eu.detach().to(torch.bfloat16).cpu().contiguous()
            tensors["portable.routed_ed"] = self.ed.detach().to(torch.bfloat16).cpu().contiguous()
        for name in SPARKFOLD_MTP_ALL_LINEARS:
            k = _pdict_key(name)
            if k in self.lin:
                tensors[f"mtp.{name}.weight"] = self.lin[k].detach().to(torch.bfloat16).cpu().contiguous()
            elif hasattr(self, "frozen_" + k):
                tensors[f"mtp.{name}.weight"] = getattr(self, "frozen_" + k).detach().to(torch.bfloat16).cpu().contiguous()
        for name in SPARKFOLD_MTP_NORMS:
            k = _pdict_key(name)
            tensors[f"mtp.{name}"] = self.norms[k].detach().to(torch.bfloat16).cpu().contiguous()
        save_file(
            tensors,
            str(p),
            metadata={"format": "portable_mtp_bundle_v1", "mtp_cfg_json": json.dumps(_dc_asdict(self.cfg))},
        )
        return p

    @classmethod
    def from_portable_bundle(
        cls,
        bundle_path: Union[str, Path],
        *,
        base_mtp_path: Optional[Union[str, Path]] = None,
        device: Union[str, torch.device] = "cuda",
        target_format: str = "exl3",
    ) -> "StandaloneMTPHead":
        """Load a complete ``StandaloneMTPHead`` from a single portable ``.safetensors`` bundle (OS-agnostic)."""
        from safetensors import safe_open
        from safetensors.torch import load_file

        meta: Dict[str, str] = {}
        with safe_open(str(bundle_path), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
        raw = load_file(str(bundle_path), device="cpu")
        dev_str = str(device)
        emb = raw["portable.embed_weight"].to(device=dev_str, dtype=torch.bfloat16)
        head = raw["portable.lm_head"].to(device=dev_str, dtype=torch.bfloat16)
        col = raw["portable.vocab_col_map"].to(device=dev_str, dtype=torch.long) if "portable.vocab_col_map" in raw else None
        experts = None
        if all(k in raw for k in ("portable.routed_eg", "portable.routed_eu", "portable.routed_ed")):
            experts = (
                raw["portable.routed_eg"].to(device=dev_str, dtype=torch.bfloat16),
                raw["portable.routed_eu"].to(device=dev_str, dtype=torch.bfloat16),
                raw["portable.routed_ed"].to(device=dev_str, dtype=torch.bfloat16),
            )
        if "mtp_cfg_json" in meta:
            cfg_d = json.loads(meta["mtp_cfg_json"])
            cfg_d["train_shared_expert"] = target_format != "exl3"
            cfg_d["use_routed_experts"] = experts is not None
            cfg_d["bf16_ste"] = torch.device(dev_str).type == "cuda"
            cfg = MTPHeadConfig(**cfg_d)
        else:
            cfg = MTPHeadConfig(
                vocab_size=int(emb.shape[0]),
                hidden_size=int(emb.shape[1]),
                train_shared_expert=(target_format != "exl3"),
                use_routed_experts=(experts is not None),
                bf16_ste=(torch.device(dev_str).type == "cuda"),
            )
        mod = cls(
            cfg,
            embed_weight=emb,
            lm_head=head,
            routed_experts=experts,
            vocab_col_map=col,
        ).to(dev_str)
        with torch.no_grad():
            for name in SPARKFOLD_MTP_ALL_LINEARS:
                tk = f"mtp.{name}.weight"
                if tk in raw:
                    k = _pdict_key(name)
                    if k in mod.lin:
                        mod.lin[k].copy_(raw[tk].float().to(dev_str))
                    elif hasattr(mod, "frozen_" + k):
                        getattr(mod, "frozen_" + k).copy_(raw[tk].to(device=dev_str, dtype=torch.bfloat16))
            for name in SPARKFOLD_MTP_NORMS:
                tk = f"mtp.{name}"
                if tk in raw:
                    mod.norms[_pdict_key(name)].copy_(raw[tk].float().to(dev_str))
        if base_mtp_path is not None:
            mod.load_sparkfold_mtp_safetensors(base_mtp_path, strict=False)
        return mod

    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.lin.parameters()) + list(self.norms.parameters())

    def _compute_dtype(self, x: torch.Tensor) -> torch.dtype:
        return torch.bfloat16 if x.device.type == "cuda" else torch.float32

    def W(self, name: str, compute_dtype: torch.dtype) -> torch.Tensor:
        k = _pdict_key(name)
        if k not in self.lin:
            w = getattr(self, "frozen_" + k)
            return w.to(dtype=compute_dtype)
        w = self.lin[k]
        if compute_dtype == torch.bfloat16:
            return w.to(torch.bfloat16)
        if self.cfg.bf16_ste:
            wq = w.detach().to(torch.bfloat16).float()
            return w + (wq - w).detach()
        return w

    def N(self, name: str) -> torch.Tensor:
        w = self.norms[_pdict_key(name)]
        if self.cfg.bf16_ste:
            wq = w.detach().to(torch.bfloat16).float()
            return 1.0 + (w + (wq - w).detach())
        return 1.0 + w.float()

    def L(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.linear(x, self.W(name, x.dtype))

    def embed_rows(self, tokens: torch.Tensor, compute_dtype: torch.dtype) -> torch.Tensor:
        if self._external_embed_fn is not None:
            return self._external_embed_fn(tokens).to(dtype=compute_dtype)
        return self.embed_weight[tokens].to(dtype=compute_dtype)

    def hc(self, h: torch.Tensor, base: str, inject: bool):
        D, S = self.cfg.hidden_size, self.cfg.hc_count
        compute_dtype = h.dtype
        normed = _rms_norm(h, self.N(base + ".hc_norm.weight"), self.cfg.rms_norm_eps, group=D)
        mix = F.silu(self.L(normed, base + ".input_mix_weight_down").float() / float(S))
        mix = torch.sigmoid(self.L(mix.to(compute_dtype), base + ".input_mix_weight_up").float())
        mixed = (mix.view(-1, S, D) * normed.float().view(-1, S, D)).mean(dim=1).to(compute_dtype)
        if not inject:
            return mixed
        inj = 2.0 * torch.sigmoid(self.L(normed, base + ".block_inject_weight").float() / float(S))
        return mixed, inj

    def write_back(self, h: torch.Tensor, branch: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        D, S = self.cfg.hidden_size, self.cfg.hc_count
        compute_dtype = h.dtype
        add = (branch.float()[:, None, :] * inj[:, :, None]).to(compute_dtype)
        return (h.float().view(-1, S, D) + add.float()).to(compute_dtype).view(h.shape)

    def attn_proj(
        self, x: torch.Tensor, pos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        T = int(x.shape[0])
        H, KV, HD = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        q = self.L(x, "layers.0.self_attn.q_proj").view(T, H, 2 * HD)
        qq, gate = q[..., :HD], q[..., HD:].reshape(T, H * HD)
        qq = _apply_rope(
            _rms_norm(qq, self.N("layers.0.self_attn.q_norm.weight"), self.cfg.rms_norm_eps),
            pos,
            self.cfg.rotary_dim,
            self.cfg.rope_theta,
        )
        k = _apply_rope(
            _rms_norm(
                self.L(x, "layers.0.self_attn.k_proj").view(T, KV, HD),
                self.N("layers.0.self_attn.k_norm.weight"),
                self.cfg.rms_norm_eps,
            ),
            pos,
            self.cfg.rotary_dim,
            self.cfg.rope_theta,
        )
        v = self.L(x, "layers.0.self_attn.v_proj").view(T, KV, HD)
        return qq, gate, k, v

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        T, D = int(x.shape[0]), int(x.shape[1])
        if T == 0:
            return x
        compute_dtype = x.dtype
        probs = torch.softmax(F.linear(x.float(), self.W("layers.0.mlp.gate", compute_dtype).float()), dim=-1)
        k_top = min(self.cfg.num_experts_per_tok, self.cfg.num_experts)
        wts, ex = torch.topk(probs, k_top, dim=-1)
        wts = wts / wts.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        routed = torch.zeros((T, D), dtype=torch.float32, device=x.device)
        if self.eg is not None and self.eu is not None and self.ed is not None:
            flat = ex.reshape(-1)
            order = torch.argsort(flat)
            counts = torch.bincount(flat, minlength=self.cfg.num_experts).tolist()
            rows = order // k_top
            xs = x[rows]
            outs: List[torch.Tensor] = []
            at = 0
            for e, c in enumerate(counts):
                if c == 0:
                    continue
                xe = xs[at : at + c]
                eg_e = self.eg[e] if self.eg.dtype == compute_dtype else self.eg[e].to(compute_dtype)
                eu_e = self.eu[e] if self.eu.dtype == compute_dtype else self.eu[e].to(compute_dtype)
                ed_e = self.ed[e] if self.ed.dtype == compute_dtype else self.ed[e].to(compute_dtype)
                g = F.linear(xe, eg_e)
                u = F.linear(xe, eu_e)
                outs.append(F.linear((F.silu(g.float()) * u.float()).to(compute_dtype), ed_e))
                at += c
            if outs:
                y = torch.cat(outs, dim=0)
                wsorted = wts.reshape(-1)[order]
                routed = routed.index_add(0, rows, y.float() * wsorted[:, None])

        sg = self.L(x, "layers.0.mlp.shared_expert.gate_proj")
        su = self.L(x, "layers.0.mlp.shared_expert.up_proj")
        sh = self.L((F.silu(sg.float()) * su.float()).to(compute_dtype), "layers.0.mlp.shared_expert.down_proj")
        sh_gate = torch.sigmoid(
            F.linear(x.float(), self.W("layers.0.mlp.shared_expert_gate", compute_dtype).float())
        )
        return (routed + sh.float() * sh_gate).to(compute_dtype)

    def forward(
        self,
        streams: torch.Tensor,
        tokens: torch.Tensor,
        seq_id: torch.Tensor,
        pos: torch.Tensor,
        depth: int = 4,
        valid: Optional[Sequence[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        """Run ``depth`` chained MTP rollout steps, returning ``depth`` mixed tensors ``[T, D]``."""
        T = int(streams.shape[0])
        D, S = self.cfg.hidden_size, self.cfg.hc_count
        H, KV, HD = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        dev = streams.device
        compute_dtype = self._compute_dtype(streams)

        tok_l = tokens.to(device=dev, dtype=torch.long)
        sid_l = seq_id.to(device=dev, dtype=torch.long)
        pos_l = pos.to(device=dev, dtype=torch.long)

        if valid is None:
            valid_list = compute_chain_valid_masks(sid_l, depth)
        else:
            valid_list = [v.to(device=dev, dtype=torch.bool) for v in valid]

        outs: List[torch.Tensor] = []
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        h_in = streams.to(dtype=compute_dtype)

        same = sid_l[:, None] == sid_l[None, :]
        causal = same & (pos_l[None, :] <= pos_l[:, None])
        eye = torch.eye(T, dtype=torch.bool, device=dev)
        row_ar = torch.arange(T, device=dev, dtype=torch.long)
        zeros_tok = torch.zeros_like(tok_l)

        for d in range(1, int(depth) + 1):
            idx = torch.clamp(row_ar + d, max=T - 1)
            nxt = torch.where(valid_list[d - 1], tok_l[idx], zeros_tok)
            e = self.L(
                _rms_norm(
                    self.embed_rows(nxt, compute_dtype),
                    self.N("pre_fc_norm_embedding.weight"),
                    self.cfg.rms_norm_eps,
                ),
                "fc_embedding",
            )
            hn = _rms_norm(h_in, self.N("pre_fc_norm_hidden.weight"), self.cfg.rms_norm_eps)
            hs = self.L(hn.view(T * S, D), "fc_hidden").view(T, S, D)
            x = (e.float()[:, None, :] + hs.float()).to(compute_dtype).view(T, S * D)

            mixed, inj = self.hc(x, "layers.0.attn_hyper_connection", True)
            q, gate, k, v = self.attn_proj(mixed, pos_l + (d - 1))
            ks.append(k)
            vs.append(v)
            K_cat = torch.cat(ks, dim=0)
            V_cat = torch.cat(vs, dim=0)
            mask = torch.cat([causal] + [eye] * (d - 1), dim=1)

            qh = q.permute(1, 0, 2).unsqueeze(0)
            kh = K_cat.permute(1, 0, 2).unsqueeze(0).repeat_interleave(H // KV, dim=1)
            vh = V_cat.permute(1, 0, 2).unsqueeze(0).repeat_interleave(H // KV, dim=1)
            o = F.scaled_dot_product_attention(
                qh, kh, vh, attn_mask=mask.unsqueeze(0).unsqueeze(0), scale=HD ** -0.5
            )
            o = o[0].permute(1, 0, 2).reshape(T, H * HD)
            branch = self.L((o.float() * torch.sigmoid(gate.float())).to(compute_dtype), "layers.0.self_attn.o_proj")
            x = self.write_back(x, branch, inj)

            mixed_mlp, inj_mlp = self.hc(x, "layers.0.mlp_hyper_connection", True)
            x = self.write_back(x, self.moe(mixed_mlp), inj_mlp)
            outs.append(self.hc(x, "hyper_connection_mixer", False))
            h_in = x

        return outs

    def logits(self, mixed: torch.Tensor) -> torch.Tensor:
        w_head = self.lm_head if self.lm_head.dtype == mixed.dtype else self.lm_head.to(mixed.dtype)
        return F.linear(mixed, w_head).float()

    def canonical_tensors(self, *, include_frozen_shared: bool = False) -> Dict[str, torch.Tensor]:
        """Return canonical FP32 tensors ``{name: tensor}`` matching SparkFold ``MTPHead.tensors()``."""
        out: Dict[str, torch.Tensor] = {}
        for name in SPARKFOLD_MTP_ALL_LINEARS:
            k = _pdict_key(name)
            if k in self.lin:
                out[name] = self.lin[k].detach()
            elif include_frozen_shared:
                out[name] = getattr(self, "frozen_" + k).detach()
        for name in SPARKFOLD_MTP_NORMS:
            out[name] = self.norms[_pdict_key(name)].detach()
        return out

    def load_sparkfold_mtp_safetensors(
        self,
        path: Union[str, Path],
        *,
        norm_offset: float = 0.0,
        strict: bool = False,
    ) -> Dict[str, str]:
        """Read-only warm-start from a SparkFold ``TF_MTP_HEAD`` ``.safetensors`` file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Base MTP safetensors not found: {p}")
        with safe_open(str(p), framework="pt", device="cpu") as f:
            hdr = dict(f.metadata() or {})
        sd = load_file(str(p), device="cpu")
        loaded_keys = set()
        with torch.no_grad():
            for raw_k, val in sd.items():
                k = raw_k[len("language_model.") :] if raw_k.startswith("language_model.") else raw_k
                if not k.startswith("mtp."):
                    raise ValueError(f"{p}: unexpected non-mtp key {raw_k!r}")
                stem = k[len("mtp.") :]
                if stem in SPARKFOLD_MTP_NORMS:
                    pk = _pdict_key(stem)
                    target_p = self.norms[pk]
                    if tuple(val.shape) != tuple(target_p.shape):
                        raise ValueError(
                            f"{p}: shape mismatch for {raw_k}: {tuple(val.shape)} vs {tuple(target_p.shape)}"
                        )
                    target_p.copy_(val.float().to(target_p.device) - float(norm_offset))
                    loaded_keys.add(stem)
                elif stem.endswith(".weight"):
                    lname = stem[: -len(".weight")]
                    pk = _pdict_key(lname)
                    if pk in self.lin:
                        target_p = self.lin[pk]
                        if tuple(val.shape) != tuple(target_p.shape):
                            raise ValueError(
                                f"{p}: shape mismatch for {raw_k}: {tuple(val.shape)} vs {tuple(target_p.shape)}"
                            )
                        target_p.copy_(val.float().to(target_p.device))
                        loaded_keys.add(lname)
                    elif hasattr(self, "frozen_" + pk):
                        buf = getattr(self, "frozen_" + pk)
                        if tuple(val.shape) != tuple(buf.shape):
                            raise ValueError(
                                f"{p}: shape mismatch for {raw_k}: {tuple(val.shape)} vs {tuple(buf.shape)}"
                            )
                        buf.copy_(val.to(device=buf.device, dtype=buf.dtype))
                        loaded_keys.add(lname)
                    elif strict:
                        raise ValueError(f"{p}: unexpected MTP linear key {raw_k!r}")
                elif strict:
                    raise ValueError(f"{p}: unrecognized MTP key {raw_k!r}")
        if strict:
            expected_names = set(SPARKFOLD_MTP_EXL3_LINEARS) | set(SPARKFOLD_MTP_NORMS)
            missing = sorted(expected_names - loaded_keys)
            if missing:
                raise ValueError(f"{p}: missing required MTP tensors: {missing[:5]}")
        return hdr


def export_sparkfold_mtp_safetensors(
    module: StandaloneMTPHead,
    out_path: Union[str, Path],
    *,
    base_mtp_path: Optional[Union[str, Path]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    target_format: str = "exl3",
    norm_offset: float = 0.0,
) -> Path:
    """Export a drop-in SparkFold ``TF_MTP_HEAD`` / ``TF_MTP_HEAD_LONG`` ``.safetensors`` file.

    * Strictly refuses to overwrite ``base_mtp_path`` (so stock ``v4`` is never modified).
    * For ``target_format="exl3"`` (default): exports the exact 23 BF16 ``mtp.*`` tensors
      accepted by SparkFold's ``exl3_head()`` loader (centred norms, no ``.shared_expert.``,
      ``.experts.``, or ``.indexer.`` keys).
    * For ``target_format="modelopt"``: exports all 26 BF16 ``mtp.*`` tensors (including the
      3 ``shared_expert.{gate,up,down}_proj`` linears).
    """
    if target_format not in ("exl3", "modelopt"):
        raise ValueError(f"Unsupported target_format {target_format!r}; expected 'exl3' or 'modelopt'")

    dst = Path(out_path)
    if base_mtp_path is not None:
        base_p = Path(base_mtp_path)
        if dst.resolve() == base_p.resolve():
            raise ValueError(
                f"Refusing to overwrite base MTP head file {base_p}; choose a distinct --out path"
            )

    expected_shapes = expected_sparkfold_mtp_shapes(module.cfg, target_format=target_format)
    export_linears = (
        SPARKFOLD_MTP_EXL3_LINEARS if target_format == "exl3" else SPARKFOLD_MTP_ALL_LINEARS
    )

    out_tensors: Dict[str, torch.Tensor] = {}

    # Optional read-only passthrough from base_mtp_path for any allowed keys not overridden by module
    base_sha: Optional[str] = None
    if base_mtp_path is not None and Path(base_mtp_path).is_file():
        base_sha = compute_file_sha256(base_mtp_path)
        base_sd = load_file(str(base_mtp_path), device="cpu")
        for raw_k, val in base_sd.items():
            k = raw_k[len("language_model.") :] if raw_k.startswith("language_model.") else raw_k
            if k in expected_shapes and tuple(val.shape) == expected_shapes[k]:
                out_tensors[k] = val.to(torch.bfloat16).cpu().contiguous()

    canon = module.canonical_tensors(include_frozen_shared=(target_format == "modelopt"))
    for name in export_linears:
        if name not in canon:
            raise ValueError(f"Module missing linear tensor {name!r} required for {target_format} export")
        k = f"mtp.{name}.weight"
        t = canon[name].to(torch.bfloat16).cpu().contiguous()
        if tuple(t.shape) != expected_shapes[k]:
            raise ValueError(f"Export shape mismatch for {k}: {tuple(t.shape)} != {expected_shapes[k]}")
        out_tensors[k] = t

    for name in SPARKFOLD_MTP_NORMS:
        if name not in canon:
            raise ValueError(f"Module missing norm tensor {name!r} required for {target_format} export")
        k = f"mtp.{name}"
        t = (canon[name].float() + float(norm_offset)).to(torch.bfloat16).cpu().contiguous()
        if tuple(t.shape) != expected_shapes[k]:
            raise ValueError(f"Export shape mismatch for {k}: {tuple(t.shape)} != {expected_shapes[k]}")
        out_tensors[k] = t

    # Final safety & finiteness checks matching SparkFold's exl3_head() contract
    if set(out_tensors.keys()) != set(expected_shapes.keys()):
        raise ValueError(
            f"Export key mismatch: missing={sorted(set(expected_shapes) - set(out_tensors))}, "
            f"unexpected={sorted(set(out_tensors) - set(expected_shapes))}"
        )
    for k, v in out_tensors.items():
        if not bool(torch.isfinite(v).all().item()):
            raise ValueError(f"Non-finite values in exported MTP tensor {k!r}")

    hdr_meta: Dict[str, str] = {
        "format": "tensorfold-mtp-head",
        "source": target_format,
        "trainer": "train_mtp_overlap_5090",
        "loss": "kl+speculative_overlap",
    }
    if base_mtp_path is not None:
        hdr_meta["base_mtp_path"] = str(base_mtp_path)
    if base_sha is not None:
        hdr_meta["base_mtp_sha256"] = base_sha
    if metadata:
        for mk, mv in metadata.items():
            if mv is None:
                continue
            hdr_meta[str(mk)] = mv if isinstance(mv, str) else json.dumps(mv, separators=(",", ":"))

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(dst), metadata=hdr_meta)
    return dst


# =============================================================================
# 3. Read-Only RTX 5090 Preflight Check (Game Mode + Free VRAM Guard)
# =============================================================================


@dataclass
class PreflightResult:
    ok: bool
    exit_code: int
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


def _list_linux_process_names() -> List[str]:
    """Read-only scan of ``/proc/<pid>/comm`` (no subprocesses, < 1 ms)."""
    names: List[str] = []
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return names
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        comm = entry / "comm"
        try:
            names.append(comm.read_text(encoding="utf-8", errors="ignore").strip())
        except OSError:
            continue
    return names


def _is_truthy_flag(raw: Optional[str]) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "yes", "on", "active", "enabled")


def check_rtx5090_preflight(
    *,
    min_free_vram_gb: float = 8.0,
    env: Optional[Mapping[str, str]] = None,
    game_mode_flag_path: Optional[Union[str, Path]] = None,
    blocker_processes: Sequence[str] = DEFAULT_GAME_BLOCKER_PROCS,
    gpu_mem_fn: Optional[Callable[[], Tuple[int, int]]] = None,
    process_list_fn: Optional[Callable[[], Sequence[str]]] = None,
    allow_cpu: bool = False,
) -> PreflightResult:
    """Read-only RTX 5090 safety check: verifies game mode is inactive and VRAM is free.

    NEVER disables game mode, NEVER kills processes, NEVER writes system files.
    Returns ``PreflightResult(ok=False, exit_code=4, ...)`` if blocked.
    """
    src_env = os.environ if env is None else env
    details: Dict[str, Any] = {
        "min_free_vram_gb": float(min_free_vram_gb),
        "allow_cpu": bool(allow_cpu),
    }

    # 1. Check GAME_MODE_FLAG env var (boolean toggle OR filesystem flag path)
    for var_name in ("GAME_MODE_FLAG", "RTX5090_GAME_MODE", "GAMEMODE_ACTIVE"):
        raw = src_env.get(var_name)
        if raw is None or raw.strip() == "":
            continue
        val = raw.strip()
        if _is_truthy_flag(val):
            details["game_mode_env"] = f"{var_name}={val}"
            return PreflightResult(
                ok=False,
                exit_code=PREFLIGHT_ABORT_EXIT_CODE,
                reason=f"Game mode active ({var_name}={val}); refusing to touch RTX 5090",
                details=details,
            )
        # If the env var points to a flag file path, inspect it read-only
        p = Path(val)
        if p.exists():
            content = ""
            try:
                content = p.read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                pass
            if content not in ("0", "false", "no", "off", "inactive"):
                details["game_mode_flag_file"] = str(p)
                return PreflightResult(
                    ok=False,
                    exit_code=PREFLIGHT_ABORT_EXIT_CODE,
                    reason=f"Game mode flag file present ({p}); refusing to touch RTX 5090",
                    details=details,
                )

    # 2. Check optional explicit flag path
    flag_path_raw = game_mode_flag_path or src_env.get("GAME_MODE_FLAG_PATH")
    if flag_path_raw:
        fp = Path(flag_path_raw)
        if fp.exists():
            content = ""
            try:
                content = fp.read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                pass
            if content not in ("0", "false", "no", "off", "inactive"):
                details["game_mode_flag_file"] = str(fp)
                return PreflightResult(
                    ok=False,
                    exit_code=PREFLIGHT_ABORT_EXIT_CODE,
                    reason=f"Game mode flag file active ({fp}); refusing to touch RTX 5090",
                    details=details,
                )

    # 3. Read-only running process check for active gaming workloads
    proc_names = list(process_list_fn()) if process_list_fn is not None else _list_linux_process_names()
    matched_procs: List[str] = []
    lower_blockers = [b.lower() for b in blocker_processes if b]
    for pname in proc_names:
        pl = pname.lower()
        if any(b in pl for b in lower_blockers):
            matched_procs.append(pname)
    if matched_procs:
        details["matched_processes"] = matched_procs[:8]
        return PreflightResult(
            ok=False,
            exit_code=PREFLIGHT_ABORT_EXIT_CODE,
            reason=f"Active gaming/display blocker process detected: {matched_procs[:3]}",
            details=details,
        )

    # 4. Read-only GPU free VRAM check (skipped only when allow_cpu=True)
    if allow_cpu:
        return PreflightResult(ok=True, exit_code=0, reason="CPU mode allowed; game-mode checks passed", details=details)

    if gpu_mem_fn is not None:
        free_b, total_b = gpu_mem_fn()
    else:
        if not torch.cuda.is_available():
            return PreflightResult(
                ok=False,
                exit_code=PREFLIGHT_ABORT_EXIT_CODE,
                reason="CUDA GPU not available for RTX 5090 calibration",
                details=details,
            )
        free_b, total_b = torch.cuda.mem_get_info()

    free_gb = float(free_b) / float(1 << 30)
    total_gb = float(total_b) / float(1 << 30)
    details["free_vram_gb"] = round(free_gb, 3)
    details["total_vram_gb"] = round(total_gb, 3)
    if free_gb < float(min_free_vram_gb):
        return PreflightResult(
            ok=False,
            exit_code=PREFLIGHT_ABORT_EXIT_CODE,
            reason=f"Insufficient free VRAM: {free_gb:.2f} GiB < required {min_free_vram_gb:.2f} GiB",
            details=details,
        )

    return PreflightResult(
        ok=True,
        exit_code=0,
        reason=f"RTX 5090 preflight OK ({free_gb:.2f}/{total_gb:.2f} GiB VRAM free)",
        details=details,
    )


# =============================================================================
# 4. Chained Rollout Batching, Training Loop & Synthetic Smoke Runner
# =============================================================================


def compute_chain_valid_masks(seq_ids: torch.Tensor, depth: int) -> List[torch.Tensor]:
    """For each rollout depth ``d = 1..depth``, mask rows ``i`` whose ``i + d`` stays in the same sequence."""
    T = int(seq_ids.shape[0])
    dev = seq_ids.device
    ar = torch.arange(T, device=dev, dtype=torch.long)
    masks: List[torch.Tensor] = []
    for d in range(1, int(depth) + 1):
        in_bounds = (ar + d) < T
        idx = torch.clamp(ar + d, max=max(0, T - 1))
        same_seq = seq_ids[idx] == seq_ids
        masks.append(in_bounds & same_seq)
    return masks


def _compute_shard_step_loss(
    model: StandaloneMTPHead,
    tensors: Mapping[str, torch.Tensor],
    *,
    chain_steps: int = 4,
    step_weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
    alpha_overlap: float = 1.0,
    temperature: float = 1.0,
    prompt_weight: float = 0.1,
    think_weight: float = 1.5,
    chunk_rows: int = 512,
    use_checkpoint: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Forward one stream shard through ``chain_steps`` MTP rollouts and compute overlap loss."""
    streams = tensors["streams"]
    tokens = tensors["tokens"]
    top_i = tensors["top_i"]
    top_v = tensors["top_v"]
    lse = tensors["lse"]
    think_mask = tensors["think_mask"]
    gen_mask = tensors["gen_mask"]
    seq_ids = tensors["seq_ids"]
    positions = tensors["positions"]

    T = int(streams.shape[0])
    dev = streams.device
    sid_l = seq_ids.to(device=dev, dtype=torch.long)
    valid = compute_chain_valid_masks(sid_l, chain_steps)

    mixed_list = model(streams, tokens, sid_l, positions, depth=chain_steps, valid=valid)
    ar = torch.arange(T, device=dev, dtype=torch.long)

    target_ids_list: List[torch.Tensor] = []
    target_vals_list: List[torch.Tensor] = []
    target_lse_list: List[torch.Tensor] = []
    step_masks: List[torch.Tensor] = []

    for d in range(1, int(chain_steps) + 1):
        tgt = torch.clamp(ar + d, max=T - 1)
        nxt_pred = torch.clamp(ar + d + 1, max=T - 1)
        nxt_in_seq = ((ar + d + 1) < T) & (sid_l[nxt_pred] == sid_l)
        reply = torch.where(nxt_in_seq, gen_mask[nxt_pred], gen_mask[tgt])
        w_row = valid[d - 1].float() * torch.where(
            reply, torch.ones((), device=dev), torch.tensor(float(prompt_weight), device=dev)
        )
        w_row = w_row * torch.where(
            think_mask[tgt],
            torch.tensor(float(think_weight), device=dev),
            torch.ones((), device=dev),
        )
        target_ids_list.append(top_i[tgt])
        target_vals_list.append(top_v[tgt])
        target_lse_list.append(lse[tgt])
        step_masks.append(w_row)

    # Fast path (unchunked): exact chained_mtp_overlap_loss call
    if T <= int(chunk_rows) and not use_checkpoint:
        step_logits_list = [model.logits(m) for m in mixed_list]
        return chained_mtp_overlap_loss(
            step_logits_list,
            target_ids_list,
            target_vals_list,
            target_lse_list,
            step_weights=step_weights,
            alpha_overlap=alpha_overlap,
            temperature=temperature,
            step_masks=step_masks,
            vocab_col_map=model.vocab_col_map,
        )

    # Memory-bounded chunked path for large sequences / 79K draft vocab on RTX 5090 (< 8 GB VRAM)
    weights = [float(w) for w in step_weights[:chain_steps]]
    w_total = sum(weights)
    total_acc = torch.zeros((), dtype=torch.float32, device=dev)
    kl_acc = torch.zeros((), dtype=torch.float32, device=dev)
    ov_acc = torch.zeros((), dtype=torch.float32, device=dev)
    accept_acc = torch.zeros((), dtype=torch.float32, device=dev)
    per_step_total: List[float] = []
    per_step_kl: List[float] = []
    per_step_overlap: List[float] = []
    per_step_accept: List[float] = []

    def _chunk_fn(
        mixed_c: torch.Tensor,
        ids_c: torch.Tensor,
        vals_c: torch.Tensor,
        lse_c: torch.Tensor,
        w_c: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lg = model.logits(mixed_c)
        return speculative_overlap_loss(
            lg,
            ids_c,
            vals_c,
            lse_c,
            temperature=temperature,
            alpha_overlap=alpha_overlap,
            mask=w_c,
            vocab_col_map=model.vocab_col_map,
        )

    for d in range(int(chain_steps)):
        w_full = step_masks[d]
        w_step_sum = w_full.sum().clamp(min=1e-8)
        t_sum = torch.zeros((), dtype=torch.float32, device=dev)
        kl_sum = torch.zeros((), dtype=torch.float32, device=dev)
        ov_sum = torch.zeros((), dtype=torch.float32, device=dev)
        ac_sum = torch.zeros((), dtype=torch.float32, device=dev)

        for r0 in range(0, T, int(chunk_rows)):
            sl = slice(r0, min(T, r0 + int(chunk_rows)))
            wc = w_full[sl]
            wc_sum = wc.sum()
            if float(wc_sum.detach().item()) <= 0.0:
                continue
            if use_checkpoint and torch.is_grad_enabled():
                tc, klc, ovc, acc = grad_checkpoint(
                    _chunk_fn,
                    mixed_list[d][sl],
                    target_ids_list[d][sl],
                    target_vals_list[d][sl],
                    target_lse_list[d][sl],
                    wc,
                    use_reentrant=False,
                )
            else:
                tc, klc, ovc, acc = _chunk_fn(
                    mixed_list[d][sl],
                    target_ids_list[d][sl],
                    target_vals_list[d][sl],
                    target_lse_list[d][sl],
                    wc,
                )
            frac = wc_sum / w_step_sum
            t_sum = t_sum + frac * tc
            kl_sum = kl_sum + frac * klc
            ov_sum = ov_sum + frac * ovc
            ac_sum = ac_sum + frac * acc

        wd = weights[d] / w_total
        if wd > 0.0:
            total_acc = total_acc + wd * t_sum
            kl_acc = kl_acc + wd * kl_sum
            ov_acc = ov_acc + wd * ov_sum
            accept_acc = accept_acc + wd * ac_sum
        per_step_total.append(float(t_sum.detach().item()))
        per_step_kl.append(float(kl_sum.detach().item()))
        per_step_overlap.append(float(ov_sum.detach().item()))
        per_step_accept.append(float(ac_sum.detach().item()))

    survival = 1.0
    expected_accepted_tokens = 0.0
    for a in per_step_accept:
        survival *= max(0.0, min(1.0, a))
        expected_accepted_tokens += survival

    return total_acc, {
        "total_loss": float(total_acc.detach().item()),
        "kl_loss": float(kl_acc.detach().item()),
        "overlap_loss": float(ov_acc.detach().item()),
        "mean_expected_accept": float(accept_acc.detach().item()),
        "expected_accepted_tokens": float(expected_accepted_tokens),
        "per_step_total": per_step_total,
        "per_step_kl": per_step_kl,
        "per_step_overlap": per_step_overlap,
        "per_step_accept": per_step_accept,
        "step_weights": weights,
    }


def _evaluate_shards(
    model: StandaloneMTPHead,
    shards: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    chain_steps: int,
    step_weights: Sequence[float],
    alpha_overlap: float,
    temperature: float,
    prompt_weight: float,
    think_weight: float,
    chunk_rows: int,
) -> Dict[str, float]:
    """Evaluate average loss & expected speculative acceptance over a list of shards."""
    model.eval()
    totals, kls, ovs, accs, exp_toks = [], [], [], [], []
    with torch.no_grad():
        for sh in shards:
            td = {k: v.to(device=device) for k, v in sh["tensors"].items()}
            _, m = _compute_shard_step_loss(
                model,
                td,
                chain_steps=chain_steps,
                step_weights=step_weights,
                alpha_overlap=alpha_overlap,
                temperature=temperature,
                prompt_weight=prompt_weight,
                think_weight=think_weight,
                chunk_rows=chunk_rows,
                use_checkpoint=False,
            )
            totals.append(m["total_loss"])
            kls.append(m["kl_loss"])
            ovs.append(m["overlap_loss"])
            accs.append(m["mean_expected_accept"])
            exp_toks.append(m["expected_accepted_tokens"])
    n = max(1, len(totals))
    return {
        "total_loss": sum(totals) / n,
        "kl_loss": sum(kls) / n,
        "overlap_loss": sum(ovs) / n,
        "mean_expected_accept": sum(accs) / n,
        "expected_accepted_tokens": sum(exp_toks) / n,
    }


def train_mtp_overlap(
    model: StandaloneMTPHead,
    shard_dir: Union[str, Path],
    out_path: Union[str, Path],
    *,
    base_mtp_path: Optional[Union[str, Path]] = None,
    steps: int = 150,
    lr: float = 5e-5,
    warmup: int = 10,
    alpha_overlap: float = 1.0,
    temperature: float = 1.0,
    chain_steps: int = 4,
    step_weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
    prompt_weight: float = 0.1,
    think_weight: float = 1.5,
    grad_clip: float = 1.0,
    chunk_rows: int = 512,
    target_format: str = "exl3",
    device: Union[str, torch.device] = "cpu",
    seed: int = 0,
    log_jsonl: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Train ``StandaloneMTPHead`` with 4-step speculative overlap loss and export to ``.safetensors``."""
    dev = torch.device(device)
    model = model.to(dev)
    manifest, shards = load_capture_dataset(shard_dir, splits=("train",), device="cpu")
    if not shards:
        manifest, shards = load_capture_dataset(shard_dir, splits=None, device="cpu")
    if not shards:
        raise ValueError(f"No stream shards found in {shard_dir}")

    params = model.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=float(lr), betas=(0.9, 0.98), weight_decay=0.0)
    rng = random.Random(int(seed))

    def _lr_at(step_idx: int) -> float:
        if warmup > 0 and step_idx < warmup:
            return float(lr) * float(step_idx + 1) / float(warmup)
        denom = max(1, int(steps) - int(warmup))
        prog = min(1.0, float(step_idx - warmup) / float(denom))
        return float(lr) * 0.5 * (1.0 + math.cos(math.pi * prog))

    eval_subset = shards[: min(4, len(shards))]
    initial_eval = _evaluate_shards(
        model,
        eval_subset,
        device=dev,
        chain_steps=chain_steps,
        step_weights=step_weights,
        alpha_overlap=alpha_overlap,
        temperature=temperature,
        prompt_weight=prompt_weight,
        think_weight=think_weight,
        chunk_rows=chunk_rows,
    )

    log_fh = None
    if log_jsonl is not None:
        lp = Path(log_jsonl)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(lp, "a", encoding="utf-8")

    history: List[Dict[str, Any]] = []
    use_ckpt = dev.type == "cuda"
    try:
        for step in range(int(steps)):
            model.train()
            cur_lr = _lr_at(step)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            sh = shards[step % len(shards)] if int(steps) <= len(shards) * 4 else rng.choice(shards)
            td = {k: v.to(device=dev) for k, v in sh["tensors"].items()}
            t0 = time.perf_counter()
            loss, metrics = _compute_shard_step_loss(
                model,
                td,
                chain_steps=chain_steps,
                step_weights=step_weights,
                alpha_overlap=alpha_overlap,
                temperature=temperature,
                prompt_weight=prompt_weight,
                think_weight=think_weight,
                chunk_rows=chunk_rows,
                use_checkpoint=use_ckpt,
            )
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, float(grad_clip)).item())
            opt.step()

            rec = {
                "step": step + 1,
                "lr": cur_lr,
                "total_loss": round(metrics["total_loss"], 6),
                "kl_loss": round(metrics["kl_loss"], 6),
                "overlap_loss": round(metrics["overlap_loss"], 6),
                "mean_expected_accept": round(metrics["mean_expected_accept"], 6),
                "expected_accepted_tokens": round(metrics["expected_accepted_tokens"], 6),
                "gnorm": round(gnorm, 6),
                "s": round(time.perf_counter() - t0, 4),
            }
            history.append(rec)
            if log_fh is not None:
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
    finally:
        if log_fh is not None:
            log_fh.close()

    final_eval = _evaluate_shards(
        model,
        eval_subset,
        device=dev,
        chain_steps=chain_steps,
        step_weights=step_weights,
        alpha_overlap=alpha_overlap,
        temperature=temperature,
        prompt_weight=prompt_weight,
        think_weight=think_weight,
        chunk_rows=chunk_rows,
    )

    prov = dict(manifest.get("loop_provenance") or {})
    export_meta: Dict[str, Any] = {
        "steps": str(steps),
        "chain_steps": str(chain_steps),
        "alpha_overlap": str(alpha_overlap),
        "temperature": str(temperature),
        "geometry_id": str(prov.get("geometry_id", "custom")),
        "num_passes": str(prov.get("num_passes", 1)),
        "kv_mode": str(prov.get("kv_mode", "full_pass")),
        "loop_span": str(prov.get("loop_span", "all")),
        "k_loop": "none" if prov.get("k_loop") is None else str(prov["k_loop"]),
        "adapter_sha256": str(prov.get("adapter_sha256", "none")),
        "initial_loss": f"{initial_eval['total_loss']:.6f}",
        "final_loss": f"{final_eval['total_loss']:.6f}",
        "initial_expected_accept": f"{initial_eval['mean_expected_accept']:.6f}",
        "final_expected_accept": f"{final_eval['mean_expected_accept']:.6f}",
        "final_expected_accepted_tokens": f"{final_eval['expected_accepted_tokens']:.6f}",
    }
    if prov.get("adapter_path"):
        export_meta["adapter_path"] = str(prov["adapter_path"])
    if prov.get("loop_config"):
        export_meta["loop_config_json"] = json.dumps(prov["loop_config"], separators=(",", ":"))

    exported_path = export_sparkfold_mtp_safetensors(
        model,
        out_path,
        base_mtp_path=base_mtp_path,
        metadata=export_meta,
        target_format=target_format,
    )

    return {
        "out_path": str(exported_path),
        "steps": int(steps),
        "initial_loss": float(initial_eval["total_loss"]),
        "final_loss": float(final_eval["total_loss"]),
        "initial_kl_loss": float(initial_eval["kl_loss"]),
        "final_kl_loss": float(final_eval["kl_loss"]),
        "initial_overlap_loss": float(initial_eval["overlap_loss"]),
        "final_overlap_loss": float(final_eval["overlap_loss"]),
        "initial_expected_accept": float(initial_eval["mean_expected_accept"]),
        "final_expected_accept": float(final_eval["mean_expected_accept"]),
        "initial_expected_accepted_tokens": float(initial_eval["expected_accepted_tokens"]),
        "final_expected_accepted_tokens": float(final_eval["expected_accepted_tokens"]),
        "history": history,
        "provenance": prov,
        "export_metadata": export_meta,
    }


def run_synthetic_smoke(
    out_path: Union[str, Path],
    *,
    shard_dir: Optional[Union[str, Path]] = None,
    steps: int = 3,
    lr: float = 5e-3,
    chain_steps: int = 4,
    alpha_overlap: float = 1.0,
    temperature: float = 1.0,
    step_weights: Sequence[float] = (1.0, 0.8, 0.6, 0.4),
    target_format: str = "exl3",
    seed: int = 0,
    adapter_sha256: str = "0" * 64,
) -> Dict[str, Any]:
    """Run a fast, tiny 100% CPU end-to-end synthetic calibration + SparkFold export smoke test."""
    torch.manual_seed(int(seed))
    loop_cfg = LoopConfig.make_tiny(
        geometry_id="G0",
        num_passes=3,
        kv_mode="shared_prefix",
        loop_span="think_only",
        k_loop=4,
        hidden_size=32,
        hc_count=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        vocab_size=64,
    )
    mtp_cfg = MTPHeadConfig.from_loop_config(
        loop_cfg,
        hc_low=16,
        rotary_dim=8,
        train_shared_expert=(target_format == "modelopt"),
        use_routed_experts=True,
        bf16_ste=False,
    )
    model = StandaloneMTPHead(mtp_cfg, seed=int(seed))

    out_p = Path(out_path)
    s_dir = Path(shard_dir) if shard_dir is not None else (out_p.parent / f"{out_p.stem}_synthetic_shards")
    if not (s_dir / "manifest.json").is_file():
        generate_synthetic_shard_dir(
            s_dir,
            loop_cfg,
            num_shards=1,
            seqs_per_shard=2,
            seq_len=32,
            topk=16,
            seed=int(seed) + 7,
            adapter_sha256=adapter_sha256,
            teacher_embed=model.embed_weight,
            teacher_head=model.lm_head,
        )

    return train_mtp_overlap(
        model,
        s_dir,
        out_p,
        steps=int(steps),
        lr=float(lr),
        warmup=0,
        alpha_overlap=float(alpha_overlap),
        temperature=float(temperature),
        chain_steps=int(chain_steps),
        step_weights=step_weights,
        prompt_weight=0.25,
        think_weight=1.5,
        grad_clip=1.0,
        chunk_rows=128,
        target_format=target_format,
        device="cpu",
        seed=int(seed),
    )


# =============================================================================
# 5. CLI
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="RTX 5090 4-step speculative overlap-loss MTP draft-head calibrator."
    )
    ap.add_argument("--shards", default=None, help="Captured stream shard directory (from capture_loop_streams.py)")
    ap.add_argument("--out", required=True, help="Output SparkFold TF_MTP_HEAD .safetensors path")
    ap.add_argument("--base-mtp", default=None, help="Optional warm-start base MTP .safetensors (never modified)")
    ap.add_argument("--model", default=None, help="Optional SparkFold checkpoint dir (for frozen experts/embed/draft_head)")
    ap.add_argument("--portable-init", default=None, help="Optional OS-portable MTP init .safetensors bundle (for Windows RTX 5090)")
    ap.add_argument("--export-portable-init", default=None, help="Export OS-portable MTP bundle from --model and exit 0")
    ap.add_argument("--draft-vocab", default=None, help="Optional path to SparkFold draft_vocab.txt")
    ap.add_argument("--steps", type=int, default=None, help="Optimizer steps (default: 150, or 3 in --synthetic-smoke)")
    ap.add_argument("--lr", type=float, default=None, help="Peak learning rate (default: 5e-5, or 5e-3 in --synthetic-smoke)")
    ap.add_argument("--warmup", type=int, default=10, help="Linear LR warmup steps")
    ap.add_argument("--alpha-overlap", type=float, default=1.0, help="Weight on (1 - sum min(p, q)) overlap loss")
    ap.add_argument("--temperature", type=float, default=1.0, help="Distillation temperature")
    ap.add_argument("--chain-steps", type=int, default=4, help="Number of chained MTP rollout steps (default 4)")
    ap.add_argument(
        "--step-weights",
        type=float,
        nargs="+",
        default=[1.0, 0.8, 0.6, 0.4],
        help="Per-step rollout weights",
    )
    ap.add_argument("--prompt-weight", type=float, default=0.1, help="Row weight on prompt tokens")
    ap.add_argument("--think-weight", type=float, default=1.5, help="Row weight multiplier on <think> tokens")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 clip norm")
    ap.add_argument("--chunk-rows", type=int, default=512, help="Head logit chunk size for < 8 GiB VRAM")
    ap.add_argument("--target-format", default="exl3", choices=("exl3", "modelopt"))
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--min-free-vram-gb", type=float, default=8.0, help="Minimum free VRAM required by preflight")
    ap.add_argument("--skip-preflight", action="store_true", help="Skip RTX 5090 preflight check")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run tiny 100%% CPU end-to-end smoke calibration")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-jsonl", default=None, help="Optional JSONL training log path")
    ap.add_argument("--sparkfold-tools-dir", default=None, help="Optional path to SparkFold tools/draft_head/")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.synthetic_smoke:
        if not args.skip_preflight:
            pf = check_rtx5090_preflight(allow_cpu=True)
            if not pf.ok:
                print(f"[preflight-abort] {pf.reason}", file=sys.stderr)
                return pf.exit_code
        result = run_synthetic_smoke(
            args.out,
            shard_dir=args.shards,
            steps=3 if args.steps is None else int(args.steps),
            lr=5e-3 if args.lr is None else float(args.lr),
            chain_steps=int(args.chain_steps),
            alpha_overlap=float(args.alpha_overlap),
            temperature=float(args.temperature),
            step_weights=args.step_weights,
            target_format=args.target_format,
            seed=int(args.seed),
        )
        print(json.dumps({k: v for k, v in result.items() if k != "history"}))
        return 0

    if args.export_portable_init:
        if not args.model:
            raise ValueError("--model is required with --export-portable-init")
        dev_exp = "cpu" if args.device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu")
        model = StandaloneMTPHead.from_sparkfold_source(
            args.model,
            base_mtp_path=args.base_mtp,
            draft_vocab_path=args.draft_vocab,
            device=dev_exp,
            sparkfold_tools_dir=args.sparkfold_tools_dir,
        )
        out_b = model.export_portable_bundle(args.export_portable_init)
        print(json.dumps({"exported_portable_bundle": str(out_b), "bytes": out_b.stat().st_size}))
        return 0

    if not args.shards:
        raise ValueError("--shards is required unless --synthetic-smoke is set")

    use_cpu = args.device == "cpu"
    if not args.skip_preflight:
        pf = check_rtx5090_preflight(
            min_free_vram_gb=float(args.min_free_vram_gb),
            allow_cpu=use_cpu,
        )
        if not pf.ok:
            print(f"[preflight-abort] {pf.reason}", file=sys.stderr)
            return pf.exit_code

    dev_str = "cpu" if use_cpu else ("cuda" if (args.device == "cuda" or torch.cuda.is_available()) else "cpu")
    torch.manual_seed(int(args.seed))

    if args.portable_init:
        model = StandaloneMTPHead.from_portable_bundle(
            args.portable_init,
            base_mtp_path=args.base_mtp,
            device=dev_str,
            target_format=args.target_format,
        )
    elif args.model:
        model = StandaloneMTPHead.from_sparkfold_source(
            args.model,
            base_mtp_path=args.base_mtp,
            draft_vocab_path=args.draft_vocab,
            device=dev_str,
            sparkfold_tools_dir=args.sparkfold_tools_dir,
        )
    else:
        manifest, _ = load_capture_dataset(args.shards, splits=None, device="cpu")
        prov = manifest.get("loop_provenance") or {}
        if "loop_config" in prov:
            lcfg = LoopConfig.from_dict(prov["loop_config"])
            mcfg = MTPHeadConfig.from_loop_config(
                lcfg,
                train_shared_expert=(args.target_format == "modelopt"),
                bf16_ste=(dev_str == "cuda"),
            )
        else:
            mcfg = MTPHeadConfig(
                train_shared_expert=(args.target_format == "modelopt"),
                bf16_ste=(dev_str == "cuda"),
            )
        model = StandaloneMTPHead(mcfg, seed=int(args.seed)).to(dev_str)
        if args.base_mtp:
            model.load_sparkfold_mtp_safetensors(args.base_mtp, strict=False)

    result = train_mtp_overlap(
        model,
        args.shards,
        args.out,
        base_mtp_path=args.base_mtp,
        steps=150 if args.steps is None else int(args.steps),
        lr=5e-5 if args.lr is None else float(args.lr),
        warmup=int(args.warmup),
        alpha_overlap=float(args.alpha_overlap),
        temperature=float(args.temperature),
        chain_steps=int(args.chain_steps),
        step_weights=args.step_weights,
        prompt_weight=float(args.prompt_weight),
        think_weight=float(args.think_weight),
        grad_clip=float(args.grad_clip),
        chunk_rows=int(args.chunk_rows),
        target_format=args.target_format,
        device=dev_str,
        seed=int(args.seed),
        log_jsonl=args.log_jsonl,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
