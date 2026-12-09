"""Phase 2 SFT loss suite for Looped Qwen3.8-Flash-Next (GB10 local training).

Provides:
  * Strict BPE token-count effort bucketing (``EffortBucket``, ``EffortThresholds``,
    ``bucket_reasoning_effort``).
  * Sequence loss mask builder (``LossMasks``, ``build_loss_masks``) using
    ``flash_loop.guards.compute_thinking_token_mask`` and explicitly masking CE on
    ``</think>`` for short traces tagged ``"xhigh"`` to prevent premature collapse.
  * One-sided ``</think>`` stopping-token KL guard (``compute_think_stop_kl_loss``)
    that fixes ``loopedqwen``'s dead ``--lam-stop`` branch by firing across ALL
    ``<think>`` interior positions independently of ``lam_kl``.
  * Anchor distillation KL ``KL(p_ref || p_loop)`` (``compute_anchor_kl_loss``) to
    preserve ``T = 1`` visible answers and tool-call JSON.
  * MoE routing margin hinge & expert Jaccard overlap telemetry
    (``compute_route_margin_hinge``, ``compute_expert_jaccard``).
  * Unified step loss combiner (``SFTLossOutput``, ``compute_sft_step_loss``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Dict, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from flash_loop.guards import compute_thinking_token_mask
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID

EffortLike = Union[str, "EffortBucket"]


class EffortBucket(str, Enum):
    """Strict BPE token-count reasoning effort buckets."""

    DIRECT = "direct"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"

    @classmethod
    def normalize(cls, value: EffortLike) -> str:
        if isinstance(value, cls):
            return value.value
        key = str(value).strip().lower()
        for member in cls:
            if member.value == key:
                return member.value
        valid = tuple(m.value for m in cls)
        raise ValueError(f"Unknown effort bucket {value!r}; expected one of {valid}")


@dataclass(frozen=True)
class EffortThresholds:
    """Configurable upper-exclusive BPE token-count boundaries for effort buckets.

    Mapping:
      * ``0`` -> ``"direct"``
      * ``1 .. low_max - 1`` -> ``"low"``
      * ``low_max .. medium_max - 1`` -> ``"medium"``
      * ``medium_max .. high_max - 1`` -> ``"high"``
      * ``>= high_max`` -> ``"xhigh"``
    """

    low_max: int = 512
    medium_max: int = 2048
    high_max: int = 8192

    def __post_init__(self) -> None:
        if not (0 < int(self.low_max) < int(self.medium_max) < int(self.high_max)):
            raise ValueError(
                f"Require 0 < low_max < medium_max < high_max, got "
                f"({self.low_max}, {self.medium_max}, {self.high_max})"
            )


DEFAULT_EFFORT_THRESHOLDS = EffortThresholds()


def bucket_reasoning_effort(
    think_token_count: int,
    *,
    thresholds: Optional[EffortThresholds] = None,
    low_max: Optional[int] = None,
    medium_max: Optional[int] = None,
    high_max: Optional[int] = None,
) -> str:
    """Assign a reasoning effort bucket strictly from BPE ``<think>`` token count."""
    count = int(think_token_count)
    if count < 0:
        raise ValueError(f"think_token_count must be >= 0, got {count}")

    base = thresholds if thresholds is not None else DEFAULT_EFFORT_THRESHOLDS
    eff = EffortThresholds(
        low_max=base.low_max if low_max is None else int(low_max),
        medium_max=base.medium_max if medium_max is None else int(medium_max),
        high_max=base.high_max if high_max is None else int(high_max),
    )

    if count == 0:
        return EffortBucket.DIRECT.value
    if count < eff.low_max:
        return EffortBucket.LOW.value
    if count < eff.medium_max:
        return EffortBucket.MEDIUM.value
    if count < eff.high_max:
        return EffortBucket.HIGH.value
    return EffortBucket.XHIGH.value


class LossMasks(NamedTuple):
    """Boolean masks produced by :func:`build_loss_masks`.

    ``think_mask`` marks positions inside active ``<think>`` spans (including ``<think>``
    where the next-token distribution predicts the first interior thought token, and
    excluding ``</think>`` and all visible/prompt tokens).
    ``ce_mask`` marks positions eligible for cross-entropy supervision, explicitly masking
    out ``</think>`` on short traces tagged ``"xhigh"``.
    """

    think_mask: torch.Tensor
    ce_mask: torch.Tensor


def count_think_interior_tokens(
    input_ids: torch.Tensor,
    *,
    open_id: int = THINK_OPEN_ID,
    close_id: int = THINK_CLOSE_ID,
    labels: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
) -> Tuple[int, ...]:
    """Count strictly interior BPE tokens between ``<think>`` and ``</think>`` per row."""
    if input_ids.ndim not in (1, 2):
        raise ValueError(f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
    ids_2d = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
    raw_mask = compute_thinking_token_mask(
        ids_2d,
        think_start_id=int(open_id),
        think_end_id=int(close_id),
        default_thinking=False,
        include_end_token=False,
    )
    interior = raw_mask & (ids_2d != int(open_id)) & (ids_2d != int(close_id))
    if labels is not None:
        lbl_2d = labels.unsqueeze(0) if labels.ndim == 1 else labels
        if lbl_2d.shape != ids_2d.shape:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} != input_ids shape {tuple(input_ids.shape)}"
            )
        has_sup = (lbl_2d != int(ignore_index)).any(dim=-1, keepdim=True)
        interior = torch.where(has_sup, interior & (lbl_2d != int(ignore_index)), interior)
    counts = interior.sum(dim=-1).detach().cpu().tolist()
    return tuple(int(c) for c in counts)


def _normalize_row_efforts(
    effort_bucket: Optional[Union[EffortLike, Sequence[EffortLike]]],
    batch_size: int,
    think_counts: Tuple[int, ...],
    thresholds: Optional[EffortThresholds] = None,
) -> Tuple[str, ...]:
    if effort_bucket is None:
        return tuple(bucket_reasoning_effort(c, thresholds=thresholds) for c in think_counts)
    if isinstance(effort_bucket, (str, EffortBucket)):
        norm = EffortBucket.normalize(effort_bucket)
        return (norm,) * batch_size
    items = list(effort_bucket)
    if len(items) != batch_size:
        raise ValueError(
            f"effort_bucket sequence length ({len(items)}) != batch size ({batch_size})"
        )
    return tuple(EffortBucket.normalize(x) for x in items)


def build_loss_masks(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    effort_bucket: Optional[Union[EffortLike, Sequence[EffortLike]]],
    open_id: int = THINK_OPEN_ID,
    close_id: int = THINK_CLOSE_ID,
    xhigh_min_think: int = 2048,
    ignore_index: int = -100,
    thresholds: Optional[EffortThresholds] = None,
) -> LossMasks:
    """Build ``(think_mask, ce_mask)`` for Looped Flash-Next SFT training.

    * ``think_mask``: boolean mask over ``<think>`` interior positions computed via
      :func:`flash_loop.guards.compute_thinking_token_mask` with ``default_thinking=False``
      and ``include_end_token=False`` (so the ``</think>`` token itself, which predicts
      the first visible answer token, is excluded, while ``<think>`` and all interior
      reasoning tokens are included to prevent premature or empty ``</think>`` collapse).
    * ``ce_mask``: boolean mask over supervised positions (``labels != ignore_index``),
      with CE on ``labels == close_id`` explicitly masked to ``False`` for any sequence
      tagged ``effort_bucket == "xhigh"`` whose BPE ``<think>`` interior token count is
      strictly below ``xhigh_min_think``.
    """
    if input_ids.ndim not in (1, 2):
        raise ValueError(f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
    if labels.shape != input_ids.shape:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} != input_ids shape {tuple(input_ids.shape)}"
        )
    if int(xhigh_min_think) < 0:
        raise ValueError(f"xhigh_min_think must be >= 0, got {xhigh_min_think}")

    was_1d = input_ids.ndim == 1
    ids_2d = input_ids.unsqueeze(0) if was_1d else input_ids
    lbl_2d = labels.unsqueeze(0) if was_1d else labels
    bsz = ids_2d.shape[0]

    think_2d = compute_thinking_token_mask(
        ids_2d,
        think_start_id=int(open_id),
        think_end_id=int(close_id),
        default_thinking=False,
        include_end_token=False,
    )

    think_counts = count_think_interior_tokens(
        ids_2d,
        open_id=open_id,
        close_id=close_id,
        labels=lbl_2d,
        ignore_index=ignore_index,
    )
    row_efforts = _normalize_row_efforts(
        effort_bucket,
        batch_size=bsz,
        think_counts=think_counts,
        thresholds=thresholds,
    )

    ce_2d = (lbl_2d != int(ignore_index)).to(dtype=torch.bool)
    min_think = int(xhigh_min_think)
    cid = int(close_id)
    for b in range(bsz):
        if row_efforts[b] == EffortBucket.XHIGH.value and think_counts[b] < min_think:
            ce_2d[b] = ce_2d[b] & (lbl_2d[b] != cid)

    if was_1d:
        return LossMasks(think_mask=think_2d.squeeze(0), ce_mask=ce_2d.squeeze(0))
    return LossMasks(think_mask=think_2d, ce_mask=ce_2d)


def _zero_scalar_like(t: torch.Tensor) -> torch.Tensor:
    z = torch.zeros((), device=t.device, dtype=torch.float32)
    if t.requires_grad and t.numel() > 0:
        return z + (t.reshape(-1)[0].float() * 0.0)
    return z


def _log1mexp(log_p: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(log_p))`` for ``log_p <= 0`` (Maechler 2012)."""
    half = -0.6931471805599453
    lp = log_p.clamp(max=-1e-7)
    lo_branch = torch.log1p(-torch.exp(lp.clamp(max=half)))
    hi_branch = torch.log((-torch.expm1(lp.clamp(min=half))).clamp_min(1e-30))
    return torch.where(lp < half, lo_branch, hi_branch)


VALID_STOP_MODES = ("one_sided", "one_sided_l1", "bernoulli_kl")


def compute_think_stop_kl_loss(
    loop_logits: torch.Tensor,
    ref_logits: Optional[torch.Tensor],
    think_mask: torch.Tensor,
    *,
    close_id: int = THINK_CLOSE_ID,
    mode: str = "one_sided",
    ref_close_logprob: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """One-sided ``</think>`` stopping-token KL guard across ALL ``<think>`` interior positions.

    Fixes ``loopedqwen``'s dead ``--lam-stop`` branch: operates standalone on every position
    where ``think_mask == True`` (no dependence on ``lam_kl`` or tail-window slicing),
    penalizing ONLY positive excess ``</think>`` log-probability / close probability of
    ``loop_logits`` above frozen ``ref_logits`` (or pre-captured ``ref_close_logprob``):

    * ``mode == "one_sided"`` (default):
      ``mean_{t in think} relu(log p_loop(</think>|h_t) - log p_ref(</think>|h_t))^2``
    * ``mode == "one_sided_l1"``:
      ``mean_{t in think} relu(log p_loop(</think>|h_t) - log p_ref(</think>|h_t))``
    * ``mode == "bernoulli_kl"``:
      one-sided ``KL(Bern(p_loop(</think>)) || Bern(p_ref(</think>)))`` active iff
      ``log p_loop(</think>) > log p_ref(</think>)``.

    When ``ref_close_logprob`` (shape ``loop_logits.shape[:-1]``, e.g. ``[B, S]`` from
    ``PreludeCacheShard.teacher_close_logprob``) is supplied, full ``[B, S, V]`` ``ref_logits``
    may be omitted (``None``) while preserving bit/FP32-exact stop-guard values.

    Guaranteed strictly ``0.0`` (with zero gradient) whenever ``loop`` is equal to or less
    eager to emit ``</think>`` than ``ref``, and strictly ``0.0`` on all non-think tokens.
    """
    if ref_logits is None and ref_close_logprob is None:
        raise ValueError("Provide either ref_logits or ref_close_logprob to compute_think_stop_kl_loss")
    if loop_logits.ndim < 1:
        raise ValueError(f"loop_logits must have at least 1 dimension, got {loop_logits.ndim}")
    if ref_logits is not None and loop_logits.shape != ref_logits.shape:
        raise ValueError(
            f"loop_logits shape {tuple(loop_logits.shape)} != ref_logits shape {tuple(ref_logits.shape)}"
        )
    if ref_close_logprob is not None and ref_close_logprob.shape != loop_logits.shape[:-1]:
        raise ValueError(
            f"ref_close_logprob shape {tuple(ref_close_logprob.shape)} != "
            f"logits leading shape {tuple(loop_logits.shape[:-1])}"
        )
    if think_mask.shape != loop_logits.shape[:-1]:
        raise ValueError(
            f"think_mask shape {tuple(think_mask.shape)} != logits leading shape {tuple(loop_logits.shape[:-1])}"
        )
    cid = int(close_id)
    vocab = loop_logits.shape[-1]
    if not (0 <= cid < vocab):
        raise ValueError(f"close_id={cid} out of range for vocab_size={vocab}")
    if mode not in VALID_STOP_MODES:
        raise ValueError(f"Unknown stop mode {mode!r}; expected one of {VALID_STOP_MODES}")

    mask_bool = think_mask.to(device=loop_logits.device, dtype=torch.bool)
    denom = mask_bool.sum()
    if int(denom.item()) == 0:
        return _zero_scalar_like(loop_logits)

    loop_f = loop_logits.float()
    log_p_loop = loop_f[..., cid] - torch.logsumexp(loop_f, dim=-1)
    if ref_close_logprob is not None:
        log_p_ref = ref_close_logprob.detach().to(device=loop_logits.device, dtype=torch.float32)
    else:
        assert ref_logits is not None
        ref_f = ref_logits.detach().float()
        log_p_ref = ref_f[..., cid] - torch.logsumexp(ref_f, dim=-1)
    diff = log_p_loop - log_p_ref

    if mode == "one_sided":
        excess = torch.relu(diff)
        per_tok = excess * excess
    elif mode == "one_sided_l1":
        per_tok = torch.relu(diff)
    else:
        # One-sided Bernoulli KL on close vs non-close event: KL(Bern(p_loop) || Bern(p_ref))
        p_loop = torch.exp(log_p_loop.clamp(max=-1e-7))
        log_1m_loop = _log1mexp(log_p_loop)
        log_1m_ref = _log1mexp(log_p_ref)
        kl_bern = (p_loop * diff + (1.0 - p_loop) * (log_1m_loop - log_1m_ref)).clamp_min(0.0)
        per_tok = torch.where(diff > 0.0, kl_bern, torch.zeros_like(kl_bern))

    masked = torch.where(mask_bool, per_tok, torch.zeros_like(per_tok))
    return masked.sum() / denom.to(torch.float32)


def compute_coarse_topk_kl_loss(
    loop_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_logprobs: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Coarsened forward anchor KL over teacher top-K tokens plus one residual tail bucket (HEAL rule)."""
    if loop_logits.ndim < 1:
        raise ValueError(f"loop_logits must have at least 1 dimension, got {loop_logits.ndim}")
    if teacher_topk_ids.shape[:-1] != loop_logits.shape[:-1]:
        raise ValueError(
            f"teacher_topk_ids lead shape {tuple(teacher_topk_ids.shape[:-1])} != "
            f"loop_logits lead shape {tuple(loop_logits.shape[:-1])}"
        )
    if teacher_topk_logprobs.shape != teacher_topk_ids.shape:
        raise ValueError(
            f"teacher_topk_logprobs shape {tuple(teacher_topk_logprobs.shape)} != "
            f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)}"
        )
    if loop_logits.numel() == 0:
        return _zero_scalar_like(loop_logits)

    logp = F.log_softmax(loop_logits.float(), dim=-1)
    tk_ids = teacher_topk_ids.detach().to(device=logp.device, dtype=torch.int64)
    t_lp = teacher_topk_logprobs.detach().to(device=logp.device, dtype=torch.float32)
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
    per_tok = (kl_head + kl_tail).clamp_min(0.0)

    if mask is None:
        return per_tok.mean()

    if mask.shape != loop_logits.shape[:-1]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} != logits leading shape {tuple(loop_logits.shape[:-1])}"
        )

    if mask.dtype == torch.bool:
        mask_b = mask.to(device=loop_logits.device, dtype=torch.bool)
        denom = mask_b.sum()
        if int(denom.item()) == 0:
            return _zero_scalar_like(loop_logits)
        return torch.where(mask_b, per_tok, torch.zeros_like(per_tok)).sum() / denom.to(torch.float32)

    weights = mask.to(device=loop_logits.device, dtype=torch.float32)
    denom_w = weights.sum()
    if float(denom_w.item()) <= 0.0:
        return _zero_scalar_like(loop_logits)
    return (per_tok * weights).sum() / denom_w


def compute_anchor_kl_loss(
    loop_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Forward anchor KL ``KL(p_ref || p_loop)`` in FP32 preserving ``T = 1`` answers & tool JSON."""
    if loop_logits.shape != ref_logits.shape:
        raise ValueError(
            f"loop_logits shape {tuple(loop_logits.shape)} != ref_logits shape {tuple(ref_logits.shape)}"
        )
    if loop_logits.ndim < 1:
        raise ValueError(f"loop_logits must have at least 1 dimension, got {loop_logits.ndim}")
    temp = float(temperature)
    if not (math.isfinite(temp) and temp > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    if loop_logits.numel() == 0:
        return _zero_scalar_like(loop_logits)

    ref_f = ref_logits.detach().float() / temp
    loop_f = loop_logits.float() / temp

    log_p_ref = F.log_softmax(ref_f, dim=-1)
    log_p_loop = F.log_softmax(loop_f, dim=-1)
    p_ref = torch.exp(log_p_ref)
    per_tok = (p_ref * (log_p_ref - log_p_loop)).sum(dim=-1)

    if mask is None:
        return per_tok.mean()

    if mask.shape != loop_logits.shape[:-1]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} != logits leading shape {tuple(loop_logits.shape[:-1])}"
        )

    if mask.dtype == torch.bool:
        mask_b = mask.to(device=loop_logits.device, dtype=torch.bool)
        denom = mask_b.sum()
        if int(denom.item()) == 0:
            return _zero_scalar_like(loop_logits)
        return torch.where(mask_b, per_tok, torch.zeros_like(per_tok)).sum() / denom.to(torch.float32)

    weights = mask.to(device=loop_logits.device, dtype=torch.float32)
    denom_w = weights.sum()
    if float(denom_w.item()) <= 0.0:
        return _zero_scalar_like(loop_logits)
    return (per_tok * weights).sum() / denom_w


def _normalize_router_pairs(
    loop_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
    ref_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], ...]:
    if isinstance(loop_router_logits, torch.Tensor):
        if not isinstance(ref_router_logits, torch.Tensor):
            raise ValueError("loop_router_logits is a Tensor but ref_router_logits is not")
        return ((loop_router_logits, ref_router_logits),)
    if isinstance(ref_router_logits, torch.Tensor):
        raise ValueError("ref_router_logits is a Tensor but loop_router_logits is a sequence")
    loops = tuple(loop_router_logits)
    refs = tuple(ref_router_logits)
    if len(loops) != len(refs):
        raise ValueError(
            f"Router layer count mismatch: len(loop)={len(loops)} != len(ref)={len(refs)}"
        )
    return tuple(zip(loops, refs))


def compute_route_margin_hinge(
    loop_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
    ref_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    top_k: int = 10,
    margin: float = 0.02,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DREAM-MoE / HEAL end-to-end routing margin hinge protecting ``T=1`` top-k expert sets.

    Penalizes reductions in ``min_{e in E_ref} p_loop(e) - max_{e not in E_ref} p_loop(e)``
    below ``min(margin, ref_gap)`` so zero-init (``loop == ref``) yields strictly ``0.0``.
    """
    m = float(margin)
    if not (math.isfinite(m) and m > 0.0):
        raise ValueError(f"margin must be finite and > 0, got {margin!r}")

    pairs = _normalize_router_pairs(loop_router_logits, ref_router_logits)
    if not pairs:
        return torch.zeros((), dtype=torch.float32)

    terms = []
    for l_lg, r_lg in pairs:
        if l_lg.shape != r_lg.shape:
            raise ValueError(
                f"Router logits shape mismatch: {tuple(l_lg.shape)} vs {tuple(r_lg.shape)}"
            )
        num_experts = l_lg.shape[-1]
        eff_k = min(int(top_k), num_experts - 1)
        if eff_k <= 0 or l_lg.numel() == 0:
            terms.append(_zero_scalar_like(l_lg))
            continue

        r_probs = F.softmax(r_lg.detach().float(), dim=-1)
        l_probs = F.softmax(l_lg.float(), dim=-1)
        ref_topk = torch.topk(r_probs, k=eff_k, dim=-1).indices

        ref_in = r_probs.gather(-1, ref_topk).min(dim=-1).values
        ref_out = r_probs.scatter(-1, ref_topk, float("-inf")).max(dim=-1).values
        ref_gap = ref_in - ref_out
        target_margin = torch.minimum(torch.full_like(ref_gap, m), ref_gap)

        loop_in = l_probs.gather(-1, ref_topk).min(dim=-1).values
        loop_out = l_probs.scatter(-1, ref_topk, float("-inf")).max(dim=-1).values
        loop_gap = loop_in - loop_out

        per_tok = torch.relu(target_margin - loop_gap) / m

        if mask is None:
            terms.append(per_tok.mean())
        else:
            if mask.shape != l_lg.shape[:-1]:
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} != router leading shape {tuple(l_lg.shape[:-1])}"
                )
            mb = mask.to(device=l_lg.device, dtype=torch.bool)
            denom = mb.sum()
            if int(denom.item()) == 0:
                terms.append(_zero_scalar_like(l_lg))
            else:
                terms.append(torch.where(mb, per_tok, torch.zeros_like(per_tok)).sum() / denom.to(torch.float32))

    return torch.stack(terms).mean()


@torch.no_grad()
def compute_expert_jaccard(
    loop_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
    ref_router_logits: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    top_k: int = 10,
    mask: Optional[torch.Tensor] = None,
) -> float:
    """Mean pass-to-pass top-k MoE expert Jaccard overlap ``|E_loop & E_ref| / |E_loop | E_ref|``."""
    pairs = _normalize_router_pairs(loop_router_logits, ref_router_logits)
    if not pairs:
        return 1.0

    vals = []
    for l_lg, r_lg in pairs:
        if l_lg.shape != r_lg.shape or l_lg.numel() == 0:
            continue
        num_experts = l_lg.shape[-1]
        eff_k = min(int(top_k), num_experts)
        if eff_k <= 0:
            continue
        r_idx = torch.topk(r_lg.detach().float(), k=eff_k, dim=-1).indices
        l_idx = torch.topk(l_lg.detach().float(), k=eff_k, dim=-1).indices
        inter = (l_idx.unsqueeze(-1) == r_idx.unsqueeze(-2)).any(dim=-1).sum(dim=-1).float()
        union = (2.0 * float(eff_k) - inter).clamp_min(1.0)
        jacc = inter / union
        if mask is not None and mask.shape == l_lg.shape[:-1]:
            mb = mask.to(device=l_lg.device, dtype=torch.bool)
            denom = mb.sum()
            if int(denom.item()) > 0:
                vals.append(float((torch.where(mb, jacc, torch.zeros_like(jacc)).sum() / denom.float()).item()))
        else:
            vals.append(float(jacc.mean().item()))

    return float(sum(vals) / len(vals)) if vals else 1.0


@dataclass
class SFTLossOutput:
    """Structured output of :func:`compute_sft_step_loss`."""

    total: torch.Tensor
    ce: torch.Tensor
    kl_anchor: torch.Tensor
    stop_guard: torch.Tensor
    route_hinge: torch.Tensor
    mtp_aux: torch.Tensor
    metrics_dict: Dict[str, float]


def compute_sft_step_loss(
    loop_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ref_logits: Optional[torch.Tensor] = None,
    teacher_topk_ids: Optional[torch.Tensor] = None,
    teacher_topk_logprobs: Optional[torch.Tensor] = None,
    ref_close_logprob: Optional[torch.Tensor] = None,
    input_ids: Optional[torch.Tensor] = None,
    think_mask: Optional[torch.Tensor] = None,
    ce_mask: Optional[torch.Tensor] = None,
    kl_mask: Optional[torch.Tensor] = None,
    effort_bucket: Optional[Union[EffortLike, Sequence[EffortLike]]] = None,
    lam_kl: float = 0.1,
    lam_stop: float = 0.25,
    lam_route: float = 0.0,
    lam_mtp: float = 0.0,
    route_hinge: Optional[torch.Tensor] = None,
    route_hinge_override: Optional[torch.Tensor] = None,
    mtp_aux: Optional[torch.Tensor] = None,
    close_id: int = THINK_CLOSE_ID,
    open_id: int = THINK_OPEN_ID,
    xhigh_min_think: int = 2048,
    kl_temperature: float = 1.0,
    stop_mode: str = "one_sided",
    ignore_index: int = -100,
    shift_logits: bool = True,
    close_token_weight: float = 1.0,
    stop_guard_exclude_target_close: bool = False,
) -> SFTLossOutput:
    """Combine SFT cross-entropy, anchor KL, one-sided ``</think>`` stop-guard, routing hinge, and MTP aux.

    Total loss:
      ``total = ce + lam_kl * kl_anchor + lam_stop * stop_guard + lam_route * route_hinge + lam_mtp * mtp_aux``

    Supports both full ``ref_logits`` and memory-lean ``PreludeCacheShard`` training via
    ``(teacher_topk_ids, teacher_topk_logprobs)`` (coarsened top-K anchor KL) +
    ``ref_close_logprob`` (exact standalone one-sided ``--lam-stop``) + ``route_hinge_override``.

    Note that ``stop_guard`` fires across all ``<think>`` interior positions whenever
    ``(ref_logits is not None or ref_close_logprob is not None) and lam_stop > 0`` —
    completely independent of ``lam_kl``.
    """
    if loop_logits.ndim not in (2, 3):
        raise ValueError(
            f"loop_logits must be 2D [S, V] or 3D [B, S, V], got shape {tuple(loop_logits.shape)}"
        )
    was_2d = loop_logits.ndim == 2
    loop_3d = loop_logits.unsqueeze(0) if was_2d else loop_logits
    ref_3d = (ref_logits.unsqueeze(0) if (was_2d and ref_logits.ndim == 2) else ref_logits) if ref_logits is not None else None
    lbl_2d = labels.unsqueeze(0) if labels.ndim == 1 else labels
    ids_2d = (input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids) if input_ids is not None else None

    if (teacher_topk_ids is None) != (teacher_topk_logprobs is None):
        raise ValueError(
            "teacher_topk_ids and teacher_topk_logprobs must both be provided or both be None"
        )
    tk_ids_3d: Optional[torch.Tensor] = None
    tk_lp_3d: Optional[torch.Tensor] = None
    if teacher_topk_ids is not None and teacher_topk_logprobs is not None:
        tk_ids_3d = (
            teacher_topk_ids.unsqueeze(0)
            if (was_2d and teacher_topk_ids.ndim == 2)
            else teacher_topk_ids
        )
        tk_lp_3d = (
            teacher_topk_logprobs.unsqueeze(0)
            if (was_2d and teacher_topk_logprobs.ndim == 2)
            else teacher_topk_logprobs
        )
        if tk_ids_3d.ndim != 3 or tk_ids_3d.shape[:2] != loop_3d.shape[:2]:
            raise ValueError(
                f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)} incompatible with "
                f"loop_logits {tuple(loop_logits.shape)}"
            )
        if tk_lp_3d.shape != tk_ids_3d.shape:
            raise ValueError(
                f"teacher_topk_logprobs shape {tuple(teacher_topk_logprobs.shape)} != "
                f"teacher_topk_ids shape {tuple(teacher_topk_ids.shape)}"
            )

    ref_close_2d: Optional[torch.Tensor] = None
    if ref_close_logprob is not None:
        ref_close_2d = (
            ref_close_logprob.unsqueeze(0)
            if ref_close_logprob.ndim == 1
            else ref_close_logprob
        )
        if ref_close_2d.shape != loop_3d.shape[:2]:
            raise ValueError(
                f"ref_close_logprob shape {tuple(ref_close_logprob.shape)} incompatible with "
                f"loop_logits {tuple(loop_logits.shape)}"
            )

    if lbl_2d.shape != loop_3d.shape[:2]:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} incompatible with loop_logits {tuple(loop_logits.shape)}"
        )
    if ref_3d is not None and ref_3d.shape != loop_3d.shape:
        raise ValueError(
            f"ref_logits shape {tuple(ref_logits.shape)} != loop_logits shape {tuple(loop_logits.shape)}"
        )

    dev = loop_3d.device
    lbl_2d = lbl_2d.to(device=dev)
    if ids_2d is not None:
        ids_2d = ids_2d.to(device=dev)

    if think_mask is None or ce_mask is None:
        if ids_2d is not None:
            built = build_loss_masks(
                ids_2d,
                lbl_2d,
                effort_bucket=effort_bucket,
                open_id=open_id,
                close_id=close_id,
                xhigh_min_think=xhigh_min_think,
                ignore_index=ignore_index,
            )
            t_mask_2d = built.think_mask if think_mask is None else (
                think_mask.unsqueeze(0) if think_mask.ndim == 1 else think_mask
            )
            c_mask_2d = built.ce_mask if ce_mask is None else (
                ce_mask.unsqueeze(0) if ce_mask.ndim == 1 else ce_mask
            )
        else:
            t_mask_2d = (
                torch.zeros(lbl_2d.shape, dtype=torch.bool, device=dev)
                if think_mask is None
                else (think_mask.unsqueeze(0) if think_mask.ndim == 1 else think_mask)
            )
            c_mask_2d = (
                (lbl_2d != int(ignore_index)).to(dtype=torch.bool, device=dev)
                if ce_mask is None
                else (ce_mask.unsqueeze(0) if ce_mask.ndim == 1 else ce_mask)
            )
    else:
        t_mask_2d = think_mask.unsqueeze(0) if think_mask.ndim == 1 else think_mask
        c_mask_2d = ce_mask.unsqueeze(0) if ce_mask.ndim == 1 else ce_mask

    t_mask_2d = t_mask_2d.to(device=dev, dtype=torch.bool)
    c_mask_2d = c_mask_2d.to(device=dev, dtype=torch.bool)
    k_mask_2d = (
        (kl_mask.unsqueeze(0) if kl_mask.ndim == 1 else kl_mask).to(device=dev)
        if kl_mask is not None
        else None
    )

    seqlen = loop_3d.shape[1]
    if shift_logits:
        if seqlen < 2:
            zero = _zero_scalar_like(loop_3d)
            return SFTLossOutput(
                total=zero,
                ce=zero,
                kl_anchor=zero,
                stop_guard=zero,
                route_hinge=zero,
                mtp_aux=zero,
                metrics_dict={
                    "loss_total": 0.0,
                    "ce_loss": 0.0,
                    "kl_anchor": 0.0,
                    "think_stop_loss": 0.0,
                    "route_hinge": 0.0,
                    "mtp_aux": 0.0,
                    "ce_tokens": 0.0,
                    "think_tokens": 0.0,
                },
            )
        pred_loop = loop_3d[:, :-1, :]
        pred_ref = ref_3d[:, :-1, :] if ref_3d is not None else None
        pred_tk_ids = tk_ids_3d[:, :-1, :] if tk_ids_3d is not None else None
        pred_tk_lp = tk_lp_3d[:, :-1, :] if tk_lp_3d is not None else None
        pred_ref_close_lp = ref_close_2d[:, :-1] if ref_close_2d is not None else None
        tgt_labels = lbl_2d[:, 1:]
        tgt_ce_mask = c_mask_2d[:, 1:]
        pred_think_mask = t_mask_2d[:, :-1]
        pred_kl_mask = k_mask_2d[:, :-1] if k_mask_2d is not None else None
    else:
        pred_loop = loop_3d
        pred_ref = ref_3d
        pred_tk_ids = tk_ids_3d
        pred_tk_lp = tk_lp_3d
        pred_ref_close_lp = ref_close_2d
        tgt_labels = lbl_2d
        tgt_ce_mask = c_mask_2d
        pred_think_mask = t_mask_2d
        pred_kl_mask = k_mask_2d

    # 1. Masked cross-entropy loss (optional close-token upweighting for concise </think> cueing)
    valid_ce = tgt_ce_mask & (tgt_labels != int(ignore_index))
    ce_tok_count = valid_ce.sum()
    if int(ce_tok_count.item()) > 0:
        masked_targets = torch.where(
            valid_ce,
            tgt_labels.long(),
            torch.full_like(tgt_labels, int(ignore_index), dtype=torch.long),
        )
        if abs(float(close_token_weight) - 1.0) > 1e-6:
            per_tok_ce = F.cross_entropy(
                pred_loop.float().reshape(-1, pred_loop.shape[-1]),
                masked_targets.reshape(-1),
                ignore_index=int(ignore_index),
                reduction="none",
            ).reshape(tgt_labels.shape)
            tok_w = valid_ce.to(torch.float32)
            close_pos = valid_ce & (tgt_labels == int(close_id))
            tok_w = torch.where(close_pos, tok_w * float(close_token_weight), tok_w)
            ce_loss = (per_tok_ce * tok_w).sum() / tok_w.sum().clamp_min(1.0)
        else:
            ce_loss = F.cross_entropy(
                pred_loop.float().reshape(-1, pred_loop.shape[-1]),
                masked_targets.reshape(-1),
                ignore_index=int(ignore_index),
                reduction="mean",
            )
    else:
        ce_loss = _zero_scalar_like(pred_loop)

    # 2. Forward anchor KL(p_ref || p_loop) (full ref_logits OR coarsened top-K teacher)
    if float(lam_kl) > 0.0 and (
        pred_ref is not None or (pred_tk_ids is not None and pred_tk_lp is not None)
    ):
        if pred_kl_mask is not None:
            eff_kl_mask: Optional[torch.Tensor] = pred_kl_mask
        else:
            sup_mask = tgt_labels != int(ignore_index)
            eff_kl_mask = sup_mask if bool(sup_mask.any().item()) else None
        if pred_ref is not None:
            kl_anchor = compute_anchor_kl_loss(
                pred_loop,
                pred_ref,
                mask=eff_kl_mask,
                temperature=kl_temperature,
            )
        else:
            assert pred_tk_ids is not None and pred_tk_lp is not None
            kl_anchor = compute_coarse_topk_kl_loss(
                pred_loop,
                pred_tk_ids,
                pred_tk_lp,
                mask=eff_kl_mask,
            )
    else:
        kl_anchor = _zero_scalar_like(pred_loop)

    # 3. Standalone one-sided </think> stop-guard (independent of lam_kl!)
    if float(lam_stop) > 0.0 and (pred_ref is not None or pred_ref_close_lp is not None):
        eff_stop_mask = (
            pred_think_mask & (tgt_labels != int(close_id))
            if stop_guard_exclude_target_close
            else pred_think_mask
        )
        stop_guard = compute_think_stop_kl_loss(
            pred_loop,
            pred_ref,
            eff_stop_mask,
            close_id=close_id,
            mode=stop_mode,
            ref_close_logprob=pred_ref_close_lp,
        )
    else:
        stop_guard = _zero_scalar_like(pred_loop)

    # 4. Optional MoE routing margin hinge & MTP auxiliary loss
    eff_route_hinge = route_hinge_override if route_hinge_override is not None else route_hinge
    route_t = (
        eff_route_hinge.to(device=dev, dtype=torch.float32)
        if eff_route_hinge is not None
        else _zero_scalar_like(pred_loop)
    )
    mtp_t = mtp_aux.to(device=dev, dtype=torch.float32) if mtp_aux is not None else _zero_scalar_like(pred_loop)

    total = (
        ce_loss
        + float(lam_kl) * kl_anchor
        + float(lam_stop) * stop_guard
        + float(lam_route) * route_t
        + float(lam_mtp) * mtp_t
    )

    metrics_dict: Dict[str, float] = {
        "loss_total": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "kl_anchor": float(kl_anchor.detach().item()),
        "think_stop_loss": float(stop_guard.detach().item()),
        "route_hinge": float(route_t.detach().item()),
        "mtp_aux": float(mtp_t.detach().item()),
        "ce_tokens": float(ce_tok_count.detach().item()),
        "think_tokens": float(pred_think_mask.sum().detach().item()),
    }

    return SFTLossOutput(
        total=total,
        ce=ce_loss,
        kl_anchor=kl_anchor,
        stop_guard=stop_guard,
        route_hinge=route_t,
        mtp_aux=mtp_t,
        metrics_dict=metrics_dict,
    )


__all__ = [
    "DEFAULT_EFFORT_THRESHOLDS",
    "EffortBucket",
    "EffortThresholds",
    "LossMasks",
    "SFTLossOutput",
    "VALID_STOP_MODES",
    "bucket_reasoning_effort",
    "build_loss_masks",
    "compute_anchor_kl_loss",
    "compute_coarse_topk_kl_loss",
    "compute_expert_jaccard",
    "compute_route_margin_hinge",
    "compute_sft_step_loss",
    "compute_think_stop_kl_loss",
    "count_think_interior_tokens",
]
