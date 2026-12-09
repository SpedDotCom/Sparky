"""Local $0 GB10 GSPO RLVR Trainer for Looped Qwen3.8-Flash-Next.

Implements **Group Sequence Policy Optimization (GSPO)** with **Verifiable Rewards (RLVR)**
over our frozen EXL3 4.05 trunk (``training.fnq_heal_runner.FlashLoopTrainingRunner``),
updating ONLY ``FlashLoopAdapter`` parameters with mandatory readout protection
(``L36..47`` for ``G0``, ``L40..47`` for ``G1``) and optional strict recurrence scaffold
freezing (``--freeze-scaffold``).

Key components:
  1. **Deterministic Verifiable Reward Scorers:**
     * ``verify_math_reward``: strips ``<think>...</think>``, extracts ``\\boxed{...}``
       (balanced nested braces) or final numeric/fraction expression, and performs exact
       rational ``Fraction`` + tight float tolerance matching.
     * ``verify_code_reward``: strips ``<think>...</think>``, extracts Python code block,
       writes candidate + unit tests to a ``tempfile.TemporaryDirectory`` script (NEVER
       ``python -c``, so it can NEVER hit Linux's 128 KB ``MAX_ARG_STRLEN`` ``[Errno 7]``),
       and executes via ``subprocess.run`` with strict timeout and ``CUDA_VISIBLE_DEVICES=""``.
     * ``shape_group_rewards``: length-efficiency conciseness bonus rewarding shorter
       ``<think>`` traces ONLY when ``correct == 1.0``
       (``r = 1.0 + alpha_len * clip((mean_len - len_i) / max(mean_len, 1), -0.5, 0.5)``),
       while strictly returning ``0.0`` whenever ``correct == 0.0``.
  2. **Exact GSPO Objective (``compute_gspo_loss``):**
     * Sequence-level geometric-mean log-ratio
       ``s_i = exp((1 / |y_i|) * sum_t (log pi_theta(y_{i,t}) - log pi_old(y_{i,t})))``.
     * Clipped PPO/GSPO surrogate ``min(s_i * A_i, clip(s_i, 1 - eps, 1 + eps) * A_i)``
       with group-relative advantage ``A_i = (r_i - mean(r)) / (std(r) + 1e-6)``.
     * Completion-token KL penalty ``beta_kl * KL(pi_ref || pi_theta)`` (exact full-vocab
       forward KL when ``ref_logits`` are available, or unbiased Schulman k3 KL when only
       ``ref_logprobs`` are supplied).
  3. **Offline & Online Rollout Modes:**
     * Offline pre-generated grouped rollouts JSONL (e.g. generated at 68 tok/s via
       SparkFold ``v8.15``) via ``--rollouts-jsonl``.
     * Live online rollout generation on GPU via ``--prompts-jsonl --online-rollouts``.
     * 100% CPU end-to-end ``--synthetic-smoke`` mode, plus ``--resume``,
       ``--max-window-minutes``, ``--mem-floor-gib 8.0``, and atomic ``save_adapter`` I/O.
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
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

import torch
from torch import nn
import torch.nn.functional as F

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    TinySyntheticFrozenTrunk,
)
from flash_loop.adapter import FlashLoopAdapter
from flash_loop.config import LoopConfig, VALID_KV_MODES, VALID_LOOP_SPANS, VALID_MODES
from training.qwen38_tokens import QWEN38_ARCH_PROFILE, QWEN38_GEOMETRY_DOCKET as GEOMETRY_DOCKET
from flash_loop.guards import compute_thinking_token_mask
from training.qwen38_tokens import EOS_IDS, THINK_CLOSE_ID, THINK_OPEN_ID
from training.continual_merge_gb10 import (
    assert_frozen_scaffold_unchanged,
    freeze_recurrence_scaffold,
    get_readout_start_layer,
    init_synthetic_warmstart_adapter,
    is_protected_readout_key,
    load_adapter_preserving_bridges,
    save_adapter_with_bridges_atomic,
    snapshot_frozen_tensors,
)
from training.losses import count_think_interior_tokens
from training.train_sft_gb10 import (
    _parse_passes,
    _prune_metrics_file,
    _save_trainer_state_atomic,
    compute_lr_scale,
    read_mem_available_gib,
)


# =============================================================================
# 1. Deterministic Verifiable Reward Scorers (Math, Sandboxed Code, Conciseness)
# =============================================================================

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_ANY_RE = re.compile(r"```(?:\w*)\s*\n(.*?)```", re.DOTALL)
_GSM8K_HASH_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\$?([^\n$]+)",
    re.IGNORECASE,
)
_NUMBER_OR_FRAC_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:-?\s*\d+\s*/\s*\d+|-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])"
)
_LATEX_FRAC_RE = re.compile(
    r"^(?P<sign>[+-]?)\s*\\(?:d|t)?frac\s*\{(?P<num>[^{}]+)\}\s*\{(?P<den>[^{}]+)\}$"
)
_LATEX_TEXT_RE = re.compile(r"\\(?:text|mathrm|mathbf|operatorname)\s*\{([^{}]*)\}")


def _strip_think_prefix(text: str) -> str:
    """Return the visible post-``</think>`` portion of a response (or full text if absent)."""
    s = str(text or "")
    close_idx = s.rfind("</think>")
    if close_idx != -1:
        after = s[close_idx + len("</think>") :].strip()
        if after:
            return after
    cleaned = _THINK_BLOCK_RE.sub("", s).strip()
    return cleaned if cleaned else s.strip()


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract content of the LAST balanced ``\\boxed{...}`` or ``\\fbox{...}`` command."""
    s = str(text or "")
    matches: List[Tuple[int, str]] = []
    for cmd in ("\\boxed{", "\\fbox{"):
        pos = 0
        while True:
            idx = s.find(cmd, pos)
            if idx == -1:
                break
            start = idx + len(cmd)
            depth = 1
            cur = start
            while cur < len(s) and depth > 0:
                ch = s[cur]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                cur += 1
            if depth == 0:
                matches.append((idx, s[start : cur - 1].strip()))
                pos = cur
            else:
                pos = start
    if not matches:
        return None
    matches.sort(key=lambda pair: pair[0])
    return matches[-1][1]


def _normalize_math_expr(expr: str) -> str:
    s = str(expr or "").strip()
    # Unwrap outer \boxed{...} if caller passed gold="\\boxed{42}"
    inner = _extract_last_boxed(s)
    if inner is not None:
        s = inner
    # Strip math-mode delimiters & formatting commands
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = _LATEX_TEXT_RE.sub(r"\1", s)
    s = s.strip()
    while len(s) >= 2 and ((s[0] == "$" and s[-1] == "$") or (s[0] == "(" and s[-1] == ")")):
        s = s[1:-1].strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.rstrip(".,;:")
    return s.strip()


def parse_math_number(expr: str) -> Optional[Fraction]:
    """Parse an integer, decimal, rational ``a/b``, or LaTeX ``\\frac{a}{b}`` to an exact ``Fraction``."""
    s = _normalize_math_expr(expr)
    if not s:
        return None

    is_percent = False
    if s.endswith("\\%"):
        s = s[:-2].strip()
        is_percent = True
    elif s.endswith("%"):
        s = s[:-1].strip()
        is_percent = True

    # Handle LaTeX \frac{a}{b} (supports nested signs / simple fractions)
    m_frac = _LATEX_FRAC_RE.match(s)
    if m_frac is not None:
        sign = -1 if m_frac.group("sign") == "-" else 1
        num_f = parse_math_number(m_frac.group("num"))
        den_f = parse_math_number(m_frac.group("den"))
        if num_f is None or den_f is None or den_f == 0:
            return None
        val = sign * (num_f / den_f)
        return (val / Fraction(100, 1)) if is_percent else val

    # Handle plain rational a / b
    compact = s.replace(",", "").replace(" ", "")
    if "/" in compact and compact.count("/") == 1:
        num_s, den_s = compact.split("/", 1)
        try:
            num_d = Decimal(num_s)
            den_d = Decimal(den_s)
            if den_d == 0:
                return None
            val = Fraction(num_d) / Fraction(den_d)
            return (val / Fraction(100, 1)) if is_percent else val
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None

    # Handle integer / decimal / scientific notation
    try:
        dec = Decimal(compact)
        if not dec.is_finite():
            return None
        val = Fraction(dec)
        return (val / Fraction(100, 1)) if is_percent else val
    except (InvalidOperation, ValueError):
        return None


def extract_math_answer(text: str) -> Optional[str]:
    """Extract the final candidate math answer from a model completion."""
    visible = _strip_think_prefix(text)
    for scope in (visible, str(text or "")):
        boxed = _extract_last_boxed(scope)
        if boxed is not None and boxed.strip():
            return boxed.strip()
        m_hash = list(_GSM8K_HASH_RE.finditer(scope))
        if m_hash:
            cand = m_hash[-1].group(1).strip()
            if cand:
                return cand
        m_ans = list(_FINAL_ANS_RE.finditer(scope))
        if m_ans:
            cand = m_ans[-1].group(1).strip().rstrip(".,;:")
            if cand:
                if parse_math_number(cand) is not None:
                    return cand
                sub_nums = _NUMBER_OR_FRAC_RE.findall(cand)
                if sub_nums:
                    return sub_nums[0].strip()
                return cand
        nums = _NUMBER_OR_FRAC_RE.findall(scope)
        if nums:
            return nums[-1].strip()
    return None


def verify_math_reward(
    prediction: str,
    gold: Union[str, int, float, Fraction],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-6,
) -> float:
    """Deterministic symbolic/numeric exact math verifier returning ``1.0`` or ``0.0``.

    Extracts ``\\boxed{...}`` (balanced braces) or final number/fraction from ``prediction``
    (preferring the visible answer after ``</think>``) and compares against ``gold`` using
    exact rational ``Fraction`` equality with a tight float-tolerance fallback for rounded
    decimals, plus canonical string equality for non-numeric symbolic answers.
    """
    cand = extract_math_answer(prediction)
    if cand is None:
        return 0.0

    gold_str = str(gold).strip()
    if not gold_str:
        return 0.0

    pred_frac = parse_math_number(cand)
    gold_frac = gold if isinstance(gold, Fraction) else parse_math_number(gold_str)

    if pred_frac is not None and gold_frac is not None:
        if pred_frac == gold_frac:
            return 1.0
        try:
            if math.isclose(float(pred_frac), float(gold_frac), rel_tol=rel_tol, abs_tol=abs_tol):
                return 1.0
        except OverflowError:
            pass
        return 0.0

    norm_pred = re.sub(r"\s+", "", _normalize_math_expr(cand)).lower()
    norm_gold = re.sub(r"\s+", "", _normalize_math_expr(gold_str)).lower()
    return 1.0 if (norm_pred and norm_pred == norm_gold) else 0.0


def extract_python_code(text: str) -> str:
    """Extract Python solution source code from a model completion (stripping ``<think>``)."""
    visible = _strip_think_prefix(text)
    py_blocks = _CODE_FENCE_PY_RE.findall(visible)
    if py_blocks:
        for blk in reversed(py_blocks):
            if blk.strip():
                return blk.strip()
    any_blocks = _CODE_FENCE_ANY_RE.findall(visible)
    if any_blocks:
        for blk in reversed(any_blocks):
            if blk.strip():
                return blk.strip()
    return visible.strip()


def verify_code_reward_detailed(
    prediction: str,
    test_code: str,
    *,
    timeout_s: float = 5.0,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """Run ``tempfile``-sandboxed Python unit tests and return detailed verification telemetry.

    Writes candidate code + ``test_code`` to a temporary ``.py`` file inside a fresh
    ``tempfile.TemporaryDirectory`` rather than passing code via ``python -c``, guaranteeing
    that arbitrarily large solutions or test suites NEVER hit Linux's 128 KB
    ``MAX_ARG_STRLEN`` (``OSError: [Errno 7] Argument list too long``).
    """
    code = extract_python_code(prediction)
    if not code:
        return {
            "reward": 0.0,
            "passed": False,
            "returncode": -1,
            "timed_out": False,
            "stderr": "empty_code",
        }

    py_exe = python_executable or sys.executable
    combined_script = f"{code}\n\n# --- Verifier Unit Tests ---\n{test_code}\n"

    with tempfile.TemporaryDirectory(prefix="gspo_code_verify_") as tmpdir:
        script_path = Path(tmpdir) / "candidate_test.py"
        script_path.write_text(combined_script, encoding="utf-8")

        safe_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [py_exe, "-I", str(script_path)],
                cwd=tmpdir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
            passed = proc.returncode == 0
            return {
                "reward": 1.0 if passed else 0.0,
                "passed": passed,
                "returncode": int(proc.returncode),
                "timed_out": False,
                "stderr": (proc.stderr or "")[:1000],
            }
        except subprocess.TimeoutExpired:
            return {
                "reward": 0.0,
                "passed": False,
                "returncode": -9,
                "timed_out": True,
                "stderr": f"timeout_after_{timeout_s}s",
            }
        except OSError as exc:
            return {
                "reward": 0.0,
                "passed": False,
                "returncode": -1,
                "timed_out": False,
                "stderr": f"os_error:{exc}",
            }


def verify_code_reward(
    prediction: str,
    test_code: str,
    *,
    timeout_s: float = 5.0,
    python_executable: Optional[str] = None,
) -> float:
    """``tempfile``-sandboxed Python code unit-test verifier returning ``1.0`` (pass) or ``0.0`` (fail)."""
    res = verify_code_reward_detailed(
        prediction,
        test_code,
        timeout_s=timeout_s,
        python_executable=python_executable,
    )
    return float(res["reward"])


def verify_tool_reward(
    prediction: str,
    expected_tool_calls: Sequence[Mapping[str, Any]],
) -> float:
    """Deterministic full-argument XML/JSON ``<tool_call>`` verifier returning ``1.0`` (pass) or ``0.0`` (fail).

    Strips any ``<think>...</think>`` prefix first and validates exact function sequence
    and normalized argument values via ``flash_loop.cert_loop.parse_inline_tool_calls``.
    """
    from flash_loop.cert_loop import parse_inline_tool_calls

    visible = _strip_think_prefix(prediction)
    parsed, ok = parse_inline_tool_calls(visible)
    if not ok or len(parsed) != len(expected_tool_calls):
        return 0.0
    for (got_name, got_args), exp in zip(parsed, expected_tool_calls):
        exp_name = str(exp.get("function") or exp.get("name") or "")
        exp_args = exp.get("params") if "params" in exp else (exp.get("arguments", {}) or {})
        if got_name != exp_name:
            return 0.0
        if not isinstance(got_args, Mapping) or len(got_args) != len(exp_args):
            return 0.0
        for k, ev in exp_args.items():
            if k not in got_args:
                return 0.0
            gv = got_args[k]
            if gv != ev and str(gv).strip() != str(ev).strip():
                return 0.0
    return 1.0


def shape_group_rewards(
    correctness: Sequence[float],
    think_lengths: Sequence[int],
    *,
    alpha_len: float = 0.20,
) -> List[float]:
    """Apply length-efficiency conciseness shaping within a rollout group.

    * When ``correct == 1.0`` (``>= 0.5``):
      ``r_i = 1.0 + alpha_len * clip((mean_len - len_i) / max(mean_len, 1.0), -0.5, 0.5)``
    * When ``correct == 0.0`` (``< 0.5``):
      ``r_i = 0.0`` (NEVER incentivizes short wrong answers!).
    """
    if len(correctness) != len(think_lengths):
        raise ValueError(
            f"correctness length ({len(correctness)}) != think_lengths length ({len(think_lengths)})"
        )
    n = len(correctness)
    if n == 0:
        return []

    mean_len = sum(float(max(0, int(l))) for l in think_lengths) / float(n)
    denom = max(mean_len, 1.0)
    alpha = float(alpha_len)

    shaped: List[float] = []
    for corr, t_len in zip(correctness, think_lengths):
        if float(corr) >= 0.5:
            raw_delta = (mean_len - float(max(0, int(t_len)))) / denom
            clipped = max(-0.5, min(0.5, raw_delta))
            shaped.append(1.0 + alpha * clipped)
        else:
            shaped.append(0.0)
    return shaped


# =============================================================================
# 2. Exact GSPO Objective (Group Sequence Policy Optimization)
# =============================================================================


@dataclass
class GSPOLossOutput:
    """Structured output returned by :func:`compute_gspo_loss`."""

    total: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    advantages: torch.Tensor
    seq_ratios: torch.Tensor
    clip_fraction: float
    metrics_dict: Dict[str, float]


def compute_group_advantages(
    rewards: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute group-relative advantages ``A_i = (r_i - mean(r)) / (std(r) + eps)``."""
    r = rewards.detach().float().reshape(-1)
    if r.numel() == 0:
        return r
    mean_r = r.mean()
    std_r = r.std(unbiased=False)
    return (r - mean_r) / (std_r + float(eps))


def gather_token_logprobs(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    *,
    shift_logits: bool = True,
) -> torch.Tensor:
    """Compute per-token ``log pi(target_ids_t | context)`` in FP32."""
    if logits.ndim == 2:
        logits_3d = logits.unsqueeze(0)
        tgt_2d = target_ids.unsqueeze(0) if target_ids.ndim == 1 else target_ids
        squeeze_out = True
    else:
        logits_3d = logits
        tgt_2d = target_ids
        squeeze_out = False

    if shift_logits:
        pred = logits_3d[:, :-1, :].float()
        tgt = tgt_2d[:, 1:].to(device=pred.device, dtype=torch.long)
    else:
        pred = logits_3d.float()
        tgt = tgt_2d.to(device=pred.device, dtype=torch.long)

    logp = F.log_softmax(pred, dim=-1)
    gathered = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    return gathered.squeeze(0) if squeeze_out else gathered


def compute_gspo_loss(
    policy_logits: Optional[torch.Tensor] = None,
    target_ids: Optional[torch.Tensor] = None,
    completion_mask: Optional[torch.Tensor] = None,
    old_logprobs: Optional[torch.Tensor] = None,
    rewards: Optional[torch.Tensor] = None,
    *,
    policy_logprobs: Optional[torch.Tensor] = None,
    ref_logits: Optional[torch.Tensor] = None,
    ref_logprobs: Optional[torch.Tensor] = None,
    clip_eps: float = 0.2,
    clip_eps_high: Optional[float] = None,
    beta_kl: float = 0.04,
    adv_eps: float = 1e-6,
    max_log_ratio: float = 20.0,
    shift_logits: bool = True,
    advantages: Optional[torch.Tensor] = None,
) -> GSPOLossOutput:
    """Compute the exact Group Sequence Policy Optimization (GSPO) loss.

    Equations:
      * Group-relative advantage:
        ``A_i = (r_i - mean(r)) / (std(r) + 1e-6)``
      * Sequence-level geometric-mean importance ratio over completion tokens ``y_i``:
        ``s_i = exp((1 / |y_i|) * sum_{t in y_i} (log pi_theta(y_{i,t}) - log pi_old(y_{i,t})))``
      * Clipped GSPO surrogate (maximized -> negated for minimization):
        ``L_policy = -mean_i min(s_i * A_i, clip(s_i, 1 - eps_lo, 1 + eps_hi) * A_i)``
      * Completion-token KL penalty:
        ``L_kl = KL(pi_ref || pi_theta)`` (exact forward KL over vocab when ``ref_logits``
        is supplied; unbiased Schulman k3 KL ``exp(log_r) - log_r - 1`` when only
        ``ref_logprobs`` is supplied).
      * Total loss:
        ``L = L_policy + beta_kl * L_kl``.

    Accepts either ``(policy_logits, target_ids)`` or pre-gathered ``policy_logprobs``.
    """
    if completion_mask is None:
        raise ValueError("completion_mask is required for compute_gspo_loss")
    if old_logprobs is None:
        raise ValueError("old_logprobs is required for compute_gspo_loss")
    if rewards is None and advantages is None:
        raise ValueError("Provide either rewards or precomputed advantages to compute_gspo_loss")

    eps_lo = float(clip_eps)
    eps_hi = float(clip_eps) if clip_eps_high is None else float(clip_eps_high)
    if not (math.isfinite(eps_lo) and eps_lo >= 0.0 and math.isfinite(eps_hi) and eps_hi >= 0.0):
        raise ValueError(f"clip_eps values must be finite and >= 0, got ({eps_lo}, {eps_hi})")
    if not (math.isfinite(float(beta_kl)) and float(beta_kl) >= 0.0):
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl!r}")

    pred_logits: Optional[torch.Tensor] = None
    pred_ref_logits: Optional[torch.Tensor] = None

    if policy_logits is not None:
        if target_ids is None:
            raise ValueError("target_ids must be provided when policy_logits is supplied")
        logits_3d = policy_logits.unsqueeze(0) if policy_logits.ndim == 2 else policy_logits
        tgt_2d = target_ids.unsqueeze(0) if target_ids.ndim == 1 else target_ids
        mask_2d = completion_mask.unsqueeze(0) if completion_mask.ndim == 1 else completion_mask
        old_2d = old_logprobs.unsqueeze(0) if old_logprobs.ndim == 1 else old_logprobs

        if shift_logits:
            pred_logits = logits_3d[:, :-1, :]
            tgt_eff = tgt_2d[:, 1:].to(device=pred_logits.device, dtype=torch.long)
            mask_eff = mask_2d[:, 1:].to(device=pred_logits.device, dtype=torch.bool)
            if old_2d.shape[1] == logits_3d.shape[1]:
                old_eff = old_2d[:, 1:]
            else:
                old_eff = old_2d
            if ref_logits is not None:
                rl_3d = ref_logits.unsqueeze(0) if ref_logits.ndim == 2 else ref_logits
                pred_ref_logits = rl_3d[:, :-1, :]
            if ref_logprobs is not None:
                rlp_2d = ref_logprobs.unsqueeze(0) if ref_logprobs.ndim == 1 else ref_logprobs
                ref_lp_eff: Optional[torch.Tensor] = (
                    rlp_2d[:, 1:] if rlp_2d.shape[1] == logits_3d.shape[1] else rlp_2d
                )
            else:
                ref_lp_eff = None
        else:
            pred_logits = logits_3d
            tgt_eff = tgt_2d.to(device=pred_logits.device, dtype=torch.long)
            mask_eff = mask_2d.to(device=pred_logits.device, dtype=torch.bool)
            old_eff = old_2d
            if ref_logits is not None:
                pred_ref_logits = ref_logits.unsqueeze(0) if ref_logits.ndim == 2 else ref_logits
            ref_lp_eff = (
                (ref_logprobs.unsqueeze(0) if ref_logprobs.ndim == 1 else ref_logprobs)
                if ref_logprobs is not None
                else None
            )

        log_p_theta = F.log_softmax(pred_logits.float(), dim=-1).gather(
            -1, tgt_eff.unsqueeze(-1)
        ).squeeze(-1)
    elif policy_logprobs is not None:
        log_p_theta = (
            policy_logprobs.unsqueeze(0) if policy_logprobs.ndim == 1 else policy_logprobs
        ).float()
        mask_2d = completion_mask.unsqueeze(0) if completion_mask.ndim == 1 else completion_mask
        old_2d = old_logprobs.unsqueeze(0) if old_logprobs.ndim == 1 else old_logprobs
        mask_eff = mask_2d.to(device=log_p_theta.device, dtype=torch.bool)
        old_eff = old_2d
        ref_lp_eff = (
            (ref_logprobs.unsqueeze(0) if ref_logprobs.ndim == 1 else ref_logprobs)
            if ref_logprobs is not None
            else None
        )
    else:
        raise ValueError("Provide either policy_logits or policy_logprobs to compute_gspo_loss")

    dev = log_p_theta.device
    old_eff = old_eff.detach().to(device=dev, dtype=torch.float32)
    if old_eff.shape != log_p_theta.shape:
        raise ValueError(
            f"old_logprobs shape {tuple(old_eff.shape)} != policy logprobs shape {tuple(log_p_theta.shape)}"
        )
    if mask_eff.shape != log_p_theta.shape:
        raise ValueError(
            f"completion_mask shape {tuple(mask_eff.shape)} != policy logprobs shape {tuple(log_p_theta.shape)}"
        )

    G = log_p_theta.shape[0]
    if advantages is not None:
        adv = advantages.detach().to(device=dev, dtype=torch.float32).reshape(-1)
    else:
        assert rewards is not None
        adv = compute_group_advantages(rewards.to(device=dev), eps=adv_eps)
    if adv.shape[0] != G:
        raise ValueError(f"advantages length ({adv.shape[0]}) != group size ({G})")

    def _zero_like_policy() -> torch.Tensor:
        z = torch.zeros((), device=dev, dtype=torch.float32)
        if log_p_theta.requires_grad and log_p_theta.numel() > 0:
            return z + log_p_theta.reshape(-1)[0] * 0.0
        return z

    # 1. Sequence-level geometric-mean log-ratio s_i
    valid_counts = mask_eff.sum(dim=-1)  # [G]
    has_tokens = valid_counts > 0
    token_log_diff = torch.where(mask_eff, log_p_theta - old_eff, torch.zeros_like(log_p_theta))
    mean_log_ratio = token_log_diff.sum(dim=-1) / valid_counts.clamp_min(1).to(torch.float32)
    mean_log_ratio_clamped = mean_log_ratio.clamp(min=-float(max_log_ratio), max=float(max_log_ratio))
    seq_ratios = torch.exp(mean_log_ratio_clamped)  # [G]

    # 2. Clipped PPO/GSPO surrogate
    s_clipped = torch.clamp(seq_ratios, 1.0 - eps_lo, 1.0 + eps_hi)
    surr1 = seq_ratios * adv
    surr2 = s_clipped * adv
    obj_i = torch.minimum(surr1, surr2)

    n_active = has_tokens.sum()
    if int(n_active.item()) > 0:
        policy_loss = -(
            torch.where(has_tokens, obj_i, torch.zeros_like(obj_i)).sum()
            / n_active.to(torch.float32)
        )
    else:
        policy_loss = _zero_like_policy()

    # Clip fraction telemetry (sequences actively clipped with non-zero advantage)
    with torch.no_grad():
        nonzero_adv = has_tokens & (adv.abs() > 0.0)
        n_nz = int(nonzero_adv.sum().item())
        if n_nz > 0:
            clipped_mask = nonzero_adv & (
                ((adv > 0.0) & (seq_ratios > 1.0 + eps_hi))
                | ((adv < 0.0) & (seq_ratios < 1.0 - eps_lo))
            )
            clip_fraction = float(clipped_mask.sum().item()) / float(n_nz)
        else:
            clip_fraction = 0.0

    # 3. Completion-token KL penalty KL(pi_ref || pi_theta)
    if float(beta_kl) > 0.0 and int(n_active.item()) > 0:
        if pred_logits is not None and pred_ref_logits is not None:
            ref_f = pred_ref_logits.detach().to(device=dev, dtype=torch.float32)
            pol_f = pred_logits.float()
            log_p_ref = F.log_softmax(ref_f, dim=-1)
            log_p_pol = F.log_softmax(pol_f, dim=-1)
            p_ref = torch.exp(log_p_ref)
            kl_per_tok = (p_ref * (log_p_ref - log_p_pol)).sum(dim=-1).clamp_min(0.0)
            kl_masked = torch.where(mask_eff, kl_per_tok, torch.zeros_like(kl_per_tok))
            kl_per_seq = kl_masked.sum(dim=-1) / valid_counts.clamp_min(1).to(torch.float32)
            kl_loss = (
                torch.where(has_tokens, kl_per_seq, torch.zeros_like(kl_per_seq)).sum()
                / n_active.to(torch.float32)
            )
        elif ref_lp_eff is not None:
            ref_lp_t = ref_lp_eff.detach().to(device=dev, dtype=torch.float32)
            if ref_lp_t.shape != log_p_theta.shape:
                raise ValueError(
                    f"ref_logprobs shape {tuple(ref_lp_t.shape)} != policy logprobs shape {tuple(log_p_theta.shape)}"
                )
            log_r = (ref_lp_t - log_p_theta).clamp(min=-float(max_log_ratio), max=float(max_log_ratio))
            # Unbiased non-negative Schulman k3 KL estimator: E[exp(log_r) - log_r - 1]
            kl_per_tok = (torch.exp(log_r) - log_r - 1.0).clamp_min(0.0)
            kl_masked = torch.where(mask_eff, kl_per_tok, torch.zeros_like(kl_per_tok))
            kl_per_seq = kl_masked.sum(dim=-1) / valid_counts.clamp_min(1).to(torch.float32)
            kl_loss = (
                torch.where(has_tokens, kl_per_seq, torch.zeros_like(kl_per_seq)).sum()
                / n_active.to(torch.float32)
            )
        else:
            kl_loss = _zero_like_policy()
    else:
        kl_loss = _zero_like_policy()

    total = policy_loss + float(beta_kl) * kl_loss

    mean_reward = float(rewards.detach().float().mean().item()) if rewards is not None else 0.0
    metrics = {
        "loss_total": float(total.detach().item()),
        "policy_loss": float(policy_loss.detach().item()),
        "kl_loss": float(kl_loss.detach().item()),
        "mean_reward": mean_reward,
        "mean_seq_ratio": float(seq_ratios.detach().mean().item()) if seq_ratios.numel() > 0 else 1.0,
        "clip_fraction": float(clip_fraction),
        "completion_tokens": float(valid_counts.sum().detach().item()),
    }
    return GSPOLossOutput(
        total=total,
        policy_loss=policy_loss,
        kl_loss=kl_loss,
        advantages=adv.detach(),
        seq_ratios=seq_ratios.detach(),
        clip_fraction=float(clip_fraction),
        metrics_dict=metrics,
    )


# =============================================================================
# 3. Rollout Data Structures, Offline/Online Datasets & Live Sampler
# =============================================================================


@dataclass
class RolloutItem:
    """One sampled completion within a prompt's RLVR rollout group."""

    input_ids: List[int]
    prompt_len: int
    text: str = ""
    old_logprobs: Optional[List[float]] = None
    ref_logprobs: Optional[List[float]] = None
    correct: Optional[float] = None
    reward: Optional[float] = None
    think_token_count: Optional[int] = None
    prelude_key: Optional[str] = None


@dataclass
class RolloutGroup:
    """Grouped completions for one verifiable RLVR prompt."""

    prompt_id: str
    prompt_ids: List[int]
    task_type: str = "math"  # "math" | "code" | "tool" | "prescored"
    gold: Optional[str] = None
    test_code: Optional[str] = None
    expected_tool_calls: Optional[List[Dict[str, Any]]] = None
    rollouts: List[RolloutItem] = field(default_factory=list)


class RolloutPreludeStore:
    """Lazy ``safetensors`` reader for SparkFold-captured exact Layer-2 PLE rollout preludes.

    Accepts either a single ``.safetensors`` file or a directory of sharded ``.safetensors``
    files (mapping each ``prelude_key`` -> ``[S, hc_hidden]`` BF16 tensor). Only the requested
    rollout tensor is materialized into RAM/GPU per step, keeping memory overhead < 50 MiB.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        from safetensors import safe_open

        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Rollout prelude cache not found: {self.path}")
        if self.path.is_dir():
            files = sorted(self.path.glob("*.safetensors"))
            if not files:
                raise FileNotFoundError(f"No .safetensors prelude shards found in {self.path}")
        else:
            files = [self.path]

        self._files: List[Path] = files
        self._key_to_file: Dict[str, Path] = {}
        for fp in files:
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    self._key_to_file[k] = fp
        if not self._key_to_file:
            raise ValueError(f"Rollout prelude cache contains zero tensors: {self.path}")

    def __len__(self) -> int:
        return len(self._key_to_file)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._key_to_file

    def get(
        self,
        key: str,
        *,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        from safetensors import safe_open

        fp = self._key_to_file.get(key)
        if fp is None:
            raise KeyError(f"Rollout prelude key {key!r} not found in {self.path}")
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            t = f.get_tensor(key)
        if t.ndim == 3 and int(t.shape[0]) == 1:
            t = t[0]
        if t.ndim != 2 or int(t.shape[0]) < int(seq_len):
            raise ValueError(
                f"Prelude tensor {key!r} has shape {tuple(t.shape)}, need >= ({seq_len}, hc_hidden)"
            )
        return t[: int(seq_len)].unsqueeze(0).to(device=device, dtype=dtype).contiguous().detach()


def score_rollout_group(
    group: RolloutGroup,
    *,
    alpha_len: float = 0.20,
    open_id: int = THINK_OPEN_ID,
    close_id: int = THINK_CLOSE_ID,
    code_timeout_s: float = 5.0,
) -> Tuple[List[float], List[float], List[int]]:
    """Deterministically score & conciseness-shape all rollouts in ``group``.

    Returns ``(shaped_rewards, raw_correctness, think_lengths)``.
    """
    raw_corr: List[float] = []
    think_lens: List[int] = []
    prescored_rewards: List[Optional[float]] = []

    for item in group.rollouts:
        if item.think_token_count is not None:
            t_len = int(item.think_token_count)
        else:
            ids_t = torch.tensor(item.input_ids, dtype=torch.long)
            lbl_t = ids_t.clone()
            lbl_t[: item.prompt_len] = -100
            t_len = count_think_interior_tokens(
                ids_t, open_id=open_id, close_id=close_id, labels=lbl_t
            )[0]
        think_lens.append(int(t_len))

        if item.correct is not None:
            corr = 1.0 if float(item.correct) >= 0.5 else 0.0
        elif item.reward is not None:
            corr = 1.0 if float(item.reward) >= 0.5 else 0.0
        elif group.task_type == "tool" or (
            group.expected_tool_calls is not None and group.task_type not in ("math", "code")
        ):
            corr = verify_tool_reward(item.text, group.expected_tool_calls or [])
        elif group.task_type == "code" or (group.test_code is not None and group.task_type != "math"):
            corr = verify_code_reward(item.text, group.test_code or "", timeout_s=code_timeout_s)
        elif group.gold is not None:
            corr = verify_math_reward(item.text, group.gold)
        else:
            corr = 0.0
        raw_corr.append(float(corr))
        prescored_rewards.append(item.reward)

    # If all items already had explicit shaped rewards and no alpha_len rescoring requested, keep them;
    # otherwise compute deterministic conciseness-shaped rewards from raw correctness + think lengths!
    if all(r is not None for r in prescored_rewards) and all(
        item.correct is None for item in group.rollouts
    ):
        shaped = [float(r) for r in prescored_rewards if r is not None]
    else:
        shaped = shape_group_rewards(raw_corr, think_lens, alpha_len=alpha_len)
    return shaped, raw_corr, think_lens


class GroupedRolloutsDataset:
    """Offline pre-generated grouped rollouts JSONL loader (e.g. from SparkFold v8.15)."""

    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_seq_len: Optional[int] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Rollouts JSONL not found: {self.path}")
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else None
        self._groups: List[RolloutGroup] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line_idx, raw in enumerate(f):
                s = raw.strip()
                if not s:
                    continue
                obj = json.loads(s)
                prompt_ids = [int(x) for x in obj.get("prompt_ids", [])]
                items: List[RolloutItem] = []
                for r in obj.get("rollouts", []):
                    if "input_ids" in r and r["input_ids"] is not None:
                        ids = [int(x) for x in r["input_ids"]]
                        plen = int(r.get("prompt_len", len(prompt_ids)))
                    else:
                        comp = [int(x) for x in r["completion_ids"]]
                        ids = list(prompt_ids) + comp
                        plen = len(prompt_ids)
                    old_lp = [float(x) for x in r["old_logprobs"]] if r.get("old_logprobs") is not None else None
                    ref_lp = [float(x) for x in r["ref_logprobs"]] if r.get("ref_logprobs") is not None else None
                    if self.max_seq_len is not None and len(ids) > self.max_seq_len:
                        ids = ids[: self.max_seq_len]
                        if old_lp is not None and len(old_lp) > self.max_seq_len:
                            old_lp = old_lp[: self.max_seq_len]
                        if ref_lp is not None and len(ref_lp) > self.max_seq_len:
                            ref_lp = ref_lp[: self.max_seq_len]
                    if len(ids) <= plen:
                        continue
                    items.append(
                        RolloutItem(
                            input_ids=ids,
                            prompt_len=plen,
                            text=str(r.get("text", "")),
                            old_logprobs=old_lp,
                            ref_logprobs=ref_lp,
                            correct=r.get("correct"),
                            reward=r.get("reward"),
                            think_token_count=r.get("think_token_count"),
                            prelude_key=r.get("prelude_key"),
                        )
                    )
                if items:
                    self._groups.append(
                        RolloutGroup(
                            prompt_id=str(obj.get("prompt_id", f"group_{line_idx}")),
                            prompt_ids=prompt_ids,
                            task_type=str(obj.get("task_type", "math")),
                            gold=obj.get("gold"),
                            test_code=obj.get("test_code"),
                            expected_tool_calls=obj.get("expected_tool_calls"),
                            rollouts=items,
                        )
                    )
        if not self._groups:
            raise ValueError(f"No valid rollout groups found in {self.path}")

    def __len__(self) -> int:
        return len(self._groups)

    def __getitem__(self, idx: int) -> RolloutGroup:
        return self._groups[idx]


class PromptsDataset:
    """Prompts JSONL dataset for live online rollout generation on GB10."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Prompts JSONL not found: {self.path}")
        self._rows: List[Dict[str, Any]] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line_idx, raw in enumerate(f):
                s = raw.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "prompt_ids" not in obj or not obj["prompt_ids"]:
                    raise ValueError(f"Prompt row {line_idx} missing non-empty 'prompt_ids'")
                self._rows.append(obj)
        if not self._rows:
            raise ValueError(f"Prompts JSONL is empty: {self.path}")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._rows[idx]


class SyntheticRLVRDataset:
    """Zero-dependency synthetic grouped RLVR dataset for 100% CPU smoke tests."""

    def __init__(
        self,
        *,
        num_groups: int = 4,
        group_size: int = 4,
        vocab_size: int = 64,
        open_id: int = 62,
        close_id: int = 63,
        seed: int = 42,
    ) -> None:
        rng = random.Random(int(seed) + 313)
        usable_hi = min(open_id, close_id)
        self._groups: List[RolloutGroup] = []
        for g_idx in range(num_groups):
            prompt_ids = [1, 2, 3 + (g_idx % max(1, usable_hi - 4))]
            rollouts: List[RolloutItem] = []
            # Mix correct (short & long <think>) and incorrect rollouts so group advantages & shaping are non-zero!
            for r_idx in range(group_size):
                is_correct = (r_idx % 2 == 0)
                n_think = 3 + 2 * r_idx  # 3, 5, 7, 9 interior <think> tokens
                think_toks = [rng.randrange(4, usable_hi) for _ in range(n_think)]
                ans_toks = [rng.randrange(4, usable_hi) for _ in range(3)]
                ids = prompt_ids + [open_id] + think_toks + [close_id] + ans_toks
                gold_val = str(10 + g_idx)
                ans_str = f"\\boxed{{{gold_val}}}" if is_correct else f"\\boxed{{{999 + r_idx}}}"
                txt = f"<think>step {'x ' * n_think}</think> The final answer is {ans_str}."
                rollouts.append(
                    RolloutItem(
                        input_ids=ids,
                        prompt_len=len(prompt_ids),
                        text=txt,
                        correct=None,  # scored live by verify_math_reward!
                        reward=None,
                        think_token_count=n_think,
                    )
                )
            self._groups.append(
                RolloutGroup(
                    prompt_id=f"syn_math_{g_idx}",
                    prompt_ids=prompt_ids,
                    task_type="math",
                    gold=str(10 + g_idx),
                    rollouts=rollouts,
                )
            )

    def __len__(self) -> int:
        return len(self._groups)

    def __getitem__(self, idx: int) -> RolloutGroup:
        return self._groups[idx]


@torch.no_grad()
def generate_rollout_group(
    runner: FlashLoopTrainingRunner,
    prompt_row: Mapping[str, Any],
    *,
    group_size: int = 4,
    num_passes: int = 2,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_p: float = 0.95,
    eos_ids: Sequence[int] = EOS_IDS,
    open_id: int = THINK_OPEN_ID,
    close_id: int = THINK_CLOSE_ID,
    tokenizer: Optional[Any] = None,
    device: Optional[torch.device] = None,
) -> RolloutGroup:
    """Autoregressively sample ``group_size`` live rollouts on ``runner`` recording exact ``old_logprobs``."""
    was_training = runner.adapter.training
    runner.adapter.eval()
    dev = device if device is not None else next(runner.adapter.parameters()).device
    prompt_ids = [int(x) for x in prompt_row["prompt_ids"]]
    eos_set = set(int(x) for x in eos_ids)
    temp = max(1e-5, float(temperature))

    rollouts: List[RolloutItem] = []
    try:
        for _ in range(int(group_size)):
            cur = list(prompt_ids)
            # Align old_logprobs with full sequence length (prompt slots = 0.0)
            old_lps: List[float] = [0.0] * len(prompt_ids)
            for _step in range(int(max_new_tokens)):
                ids_t = torch.tensor([cur], dtype=torch.long, device=dev)
                tm_t = compute_thinking_token_mask(
                    ids_t,
                    think_start_id=open_id,
                    think_end_id=close_id,
                    default_thinking=False,
                    include_end_token=False,
                )
                out = runner.forward(
                    input_ids=ids_t,
                    think_mask=tm_t,
                    num_passes=num_passes,
                    return_logits=True,
                    track_router_overlap=False,
                    compute_route_hinge=False,
                )
                assert out.logits is not None
                next_logits = out.logits[0, -1, :].float()
                log_probs_raw = F.log_softmax(next_logits, dim=-1)

                scaled = next_logits / temp
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < float(top_p) < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs, descending=True)
                    cdf = torch.cumsum(sorted_p, dim=-1)
                    keep = (cdf - sorted_p) <= float(top_p)
                    keep[0] = True
                    filtered = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                    filtered = filtered / filtered.sum().clamp_min(1e-12)
                    choice = int(torch.multinomial(filtered, num_samples=1).item())
                    tok_id = int(sorted_idx[choice].item())
                else:
                    tok_id = int(torch.multinomial(probs, num_samples=1).item())

                cur.append(tok_id)
                old_lps.append(float(log_probs_raw[tok_id].item()))
                if tok_id in eos_set:
                    break

            comp_ids = cur[len(prompt_ids) :]
            text = ""
            if tokenizer is not None:
                if hasattr(tokenizer, "decode"):
                    text = str(tokenizer.decode(comp_ids, skip_special_tokens=False))
            rollouts.append(
                RolloutItem(
                    input_ids=cur,
                    prompt_len=len(prompt_ids),
                    text=text,
                    old_logprobs=old_lps,
                )
            )
    finally:
        if was_training:
            runner.adapter.train()

    return RolloutGroup(
        prompt_id=str(prompt_row.get("prompt_id", "online_prompt")),
        prompt_ids=prompt_ids,
        task_type=str(prompt_row.get("task_type", "math")),
        gold=prompt_row.get("gold"),
        test_code=prompt_row.get("test_code"),
        rollouts=rollouts,
    )


# =============================================================================
# 4. Configuration & Local GB10 GSPO RLVR Trainer
# =============================================================================


@dataclass
class GSPORLVRConfig:
    """Configuration for local $0 GB10 GSPO RLVR training."""

    geometry: str = "G0"
    passes: Tuple[int, ...] = (2,)
    kv_mode: str = "shared_prefix"
    loop_span: str = "think_only"
    k_loop: Optional[int] = None
    mode: str = "gated_workspace"
    lora_shared_expert: bool = True
    freeze_scaffold: bool = False

    # Optimization
    lr: float = 2e-5
    lora_lr: Optional[float] = None
    weight_decay: float = 0.01
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 5
    total_steps: int = 100
    grad_accum: int = 1
    ppo_epochs: int = 2

    # GSPO & Reward hyper-parameters
    clip_eps: float = 0.2
    clip_eps_high: Optional[float] = None
    beta_kl: float = 0.04
    alpha_len: float = 0.20
    ref_mode: str = "init_adapter"  # "init_adapter" or "stock_t1"
    code_timeout_s: float = 5.0
    open_id: int = THINK_OPEN_ID
    close_id: int = THINK_CLOSE_ID

    # Online rollout generation settings
    online_rollouts: bool = False
    group_size: int = 4
    max_new_tokens: int = 512
    temperature: float = 0.8
    top_p: float = 0.95
    tokenizer_path: Optional[str] = None

    # GB10 window & memory safety
    max_window_minutes: Optional[float] = None
    mem_floor_gib: float = 8.0
    ckpt_every: int = 20

    # I/O & runtime
    source_ckpt: Optional[str] = None
    resume_from: Optional[str] = None
    out_dir: str = "runs/rlvr_gspo_gb10"
    rollouts_jsonl: Optional[str] = None
    prelude_cache: Optional[str] = None
    allow_ple_skip: bool = False
    prompts_jsonl: Optional[str] = None
    model_dir: Optional[str] = None
    resident_exl3: bool = True
    checkpoint_mode: str = "auto"
    expert_chunk_size: Optional[int] = None
    max_seq_len: int = 4096
    seed: int = 42
    synthetic_smoke: bool = False
    device: Optional[str] = None

    def __post_init__(self) -> None:
        self.geometry = str(self.geometry).upper()
        if self.geometry not in GEOMETRY_DOCKET:
            raise ValueError(
                f"Unknown geometry {self.geometry!r}; expected one of {tuple(GEOMETRY_DOCKET)}"
            )
        self.passes = _parse_passes(self.passes)
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"Unknown kv_mode {self.kv_mode!r}; expected one of {VALID_KV_MODES}")
        if self.loop_span not in VALID_LOOP_SPANS:
            raise ValueError(
                f"Unknown loop_span {self.loop_span!r}; expected one of {VALID_LOOP_SPANS}"
            )
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.ref_mode not in ("init_adapter", "stock_t1"):
            raise ValueError(
                f"ref_mode must be 'init_adapter' or 'stock_t1', got {self.ref_mode!r}"
            )
        if not (math.isfinite(float(self.lr)) and float(self.lr) > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr!r}")
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.ppo_epochs < 1:
            raise ValueError(f"ppo_epochs must be >= 1, got {self.ppo_epochs}")
        if not (math.isfinite(float(self.clip_eps)) and float(self.clip_eps) >= 0.0):
            raise ValueError(f"clip_eps must be finite and >= 0, got {self.clip_eps!r}")
        if not (math.isfinite(float(self.beta_kl)) and float(self.beta_kl) >= 0.0):
            raise ValueError(f"beta_kl must be finite and >= 0, got {self.beta_kl!r}")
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
        if not tiny:
            return LoopConfig.from_preset(
                self.geometry,
                arch_profile=QWEN38_ARCH_PROFILE,
                num_passes=max_t,
                max_passes=max_p,
                t_max=t_max,
                mode=self.mode,
                kv_mode=self.kv_mode,
                loop_span=self.loop_span,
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
            kv_mode=self.kv_mode,
            loop_span=self.loop_span,
            k_loop=self.k_loop,
            lora_shared_expert=bool(self.lora_shared_expert),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["passes"] = list(self.passes)
        return d


def _build_rlvr_optimizer(
    adapter: FlashLoopAdapter,
    cfg: GSPORLVRConfig,
) -> Tuple[torch.optim.Optimizer, List[nn.Parameter]]:
    adapter.float()
    all_trainable: List[nn.Parameter] = []
    buckets: Dict[Tuple[bool, bool], List[nn.Parameter]] = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    for name, param in adapter.named_parameters():
        if not param.requires_grad:
            continue
        if is_protected_readout_key(name, adapter.cfg):
            raise RuntimeError(f"Protected readout parameter {name!r} has requires_grad=True!")
        all_trainable.append(param)
        is_lora = ("lora_" in name) or ("pass_delta" in name) or ("rem_delta" in name)
        use_wd = not FlashLoopAdapter.is_no_weight_decay_key(name)
        buckets[(is_lora, use_wd)].append(param)

    if not all_trainable:
        raise RuntimeError("No trainable FlashLoopAdapter parameters found for GSPO RLVR!")

    lora_lr_eff = float(cfg.lora_lr) if cfg.lora_lr is not None else float(cfg.lr)
    groups: List[Dict[str, Any]] = []
    for (is_lora, use_wd), params in buckets.items():
        if not params:
            continue
        base_lr = lora_lr_eff if is_lora else float(cfg.lr)
        groups.append(
            {
                "params": params,
                "lr": base_lr,
                "base_lr": base_lr,
                "weight_decay": float(cfg.weight_decay) if use_wd else 0.0,
            }
        )
    opt = torch.optim.AdamW(groups, lr=float(cfg.lr), betas=(0.9, 0.95), eps=1e-8)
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
class GSPORLVRResult:
    """Summary returned by :func:`run_gspo_rlvr`."""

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
    frozen_max_abs_diff: float
    trainable_param_count: int
    frozen_param_count: int
    loss_history: List[float]
    reward_history: List[float]
    metrics_history: List[Dict[str, Any]]


def run_gspo_rlvr(
    cfg: GSPORLVRConfig,
    *,
    adapter: Optional[FlashLoopAdapter] = None,
    ref_adapter: Optional[FlashLoopAdapter] = None,
    preserved_bridges: Optional[Dict[str, torch.Tensor]] = None,
    trunk: Optional[Any] = None,
    rollout_dataset: Optional[Sequence[RolloutGroup]] = None,
    prompts_dataset: Optional[Sequence[Mapping[str, Any]]] = None,
    prelude_extractor: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    tokenizer: Optional[Any] = None,
    time_fn: Optional[Callable[[], float]] = None,
    mem_available_fn: Optional[Callable[[], Optional[float]]] = None,
) -> GSPORLVRResult:
    """Run local $0 GB10 GSPO RLVR updating ONLY ``FlashLoopAdapter`` parameters."""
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

    # 1. Instantiate / load policy adapter + frozen reference adapter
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
        adapter, loaded_bridges, _ = load_adapter_preserving_bridges(
            resume_adapter_ckpt, adapter=adapter, device="cpu"
        )
        if loaded_bridges and not bridges:
            bridges = loaded_bridges
        src_ref = cfg.source_ckpt or (resume_state.get("source_ckpt") if resume_state is not None else None)
        if ref_adapter is None and cfg.ref_mode == "init_adapter":
            if src_ref and Path(src_ref).exists():
                ref_adapter, _, _ = load_adapter_preserving_bridges(src_ref, device="cpu")
            else:
                ref_adapter = copy.deepcopy(adapter)
    elif cfg.source_ckpt:
        adapter, loaded_bridges, _ = load_adapter_preserving_bridges(
            cfg.source_ckpt, adapter=adapter, device="cpu"
        )
        if loaded_bridges and not bridges:
            bridges = loaded_bridges
        if ref_adapter is None and cfg.ref_mode == "init_adapter":
            ref_adapter = copy.deepcopy(adapter)
    elif adapter is None:
        loop_cfg = cfg.build_loop_config(tiny=cfg.synthetic_smoke)
        adapter = FlashLoopAdapter(loop_cfg)
        if cfg.synthetic_smoke:
            init_synthetic_warmstart_adapter(adapter, seed=cfg.seed)
        if ref_adapter is None and cfg.ref_mode == "init_adapter":
            ref_adapter = copy.deepcopy(adapter)
    else:
        if ref_adapter is None and cfg.ref_mode == "init_adapter":
            ref_adapter = copy.deepcopy(adapter)

    assert adapter is not None
    max_t = max(cfg.passes)
    loop_cfg = adapter.cfg.with_overrides(
        num_passes=max_t,
        max_passes=max(adapter.cfg.max_passes, max_t),
        kv_mode=cfg.kv_mode,
        loop_span=cfg.loop_span,
        k_loop=cfg.k_loop if cfg.k_loop is not None else adapter.cfg.k_loop,
    )
    adapter.cfg = loop_cfg
    adapter = adapter.to(device=device, dtype=torch.float32)
    adapter.train()

    if ref_adapter is not None:
        ref_adapter.cfg = loop_cfg
        ref_adapter = ref_adapter.to(device=device, dtype=torch.float32)
        ref_adapter.eval()
        for p in ref_adapter.parameters():
            p.requires_grad_(False)

    # 2. Enforce Readout Protection + optional Frozen Recurrence Scaffold
    freeze_recurrence_scaffold(adapter, freeze_scaffold=bool(cfg.freeze_scaffold))
    frozen_snapshot = snapshot_frozen_tensors(adapter, bridges)
    trainable_param_count = sum(p.numel() for p in adapter.parameters() if p.requires_grad)
    frozen_param_count = sum(p.numel() for p in adapter.parameters() if not p.requires_grad) + sum(
        t.numel() for t in bridges.values()
    )

    optimizer, trainable_params = _build_rlvr_optimizer(adapter, cfg)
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

    eff_open_id = int(cfg.open_id)
    eff_close_id = int(cfg.close_id)
    if eff_open_id >= loop_cfg.vocab_size or eff_close_id >= loop_cfg.vocab_size:
        if cfg.synthetic_smoke:
            eff_open_id = loop_cfg.vocab_size - 2
            eff_close_id = loop_cfg.vocab_size - 1
        else:
            raise ValueError(
                f"open_id={eff_open_id} / close_id={eff_close_id} out of range for vocab_size={loop_cfg.vocab_size}"
            )

    # 3. Rollout / Prompt datasets
    if cfg.online_rollouts:
        if prompts_dataset is None:
            if cfg.prompts_jsonl is not None:
                prompts_dataset = PromptsDataset(cfg.prompts_jsonl)
            elif cfg.synthetic_smoke:
                prompts_dataset = [
                    {
                        "prompt_id": f"syn_online_{i}",
                        "prompt_ids": [1, 2, 3 + i, eff_open_id],
                        "task_type": "math",
                        "gold": "42",
                    }
                    for i in range(4)
                ]
            else:
                raise ValueError("--online-rollouts requires --prompts-jsonl or prompts_dataset")
        if tokenizer is None and cfg.tokenizer_path and Path(cfg.tokenizer_path).is_file():
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            tokenizer = Tokenizer.from_file(cfg.tokenizer_path)
    else:
        if rollout_dataset is None:
            if cfg.rollouts_jsonl is not None:
                rollout_dataset = GroupedRolloutsDataset(
                    cfg.rollouts_jsonl, max_seq_len=cfg.max_seq_len
                )
            elif cfg.synthetic_smoke:
                rollout_dataset = SyntheticRLVRDataset(
                    num_groups=max(4, cfg.grad_accum * 2),
                    group_size=cfg.group_size,
                    vocab_size=loop_cfg.vocab_size,
                    open_id=eff_open_id,
                    close_id=eff_close_id,
                    seed=cfg.seed,
                )
            else:
                raise ValueError(
                    "Provide --rollouts-jsonl, --prompts-jsonl --online-rollouts, rollout_dataset, or --synthetic-smoke"
                )
        if len(rollout_dataset) == 0:
            raise ValueError("rollout_dataset is empty")

    # 4. Shared Frozen Trunk -> Policy & Reference FlashLoopTrainingRunners
    prelude_store: Optional[RolloutPreludeStore] = None
    if cfg.prelude_cache is not None:
        prelude_store = RolloutPreludeStore(cfg.prelude_cache)
    prelude_source = (
        "sparkfold_prelude_cache"
        if prelude_store is not None
        else ("prelude_extractor" if prelude_extractor is not None else "runner_prelude")
    )

    if trunk is None:
        if cfg.synthetic_smoke:
            trunk = TinySyntheticFrozenTrunk(loop_cfg, quantize_bits=None, seed=cfg.seed).to(device)
            policy_runner = FlashLoopTrainingRunner(
                loop_cfg,
                adapter=adapter,
                trunk=trunk,
                device=str(device),
                checkpoint_mode="none",
                expert_chunk_size=cfg.expert_chunk_size,
                prelude_extractor=prelude_extractor,
                allow_ple_skip=bool(cfg.allow_ple_skip),
            )
        else:
            # Skip loading L0..core_start-1 into unified RAM whenever exact SparkFold preludes are cached!
            res_layer_start = (
                int(loop_cfg.core_start)
                if (prelude_store is not None or prelude_extractor is not None)
                else 0
            )
            policy_runner = FlashLoopTrainingRunner(
                loop_cfg,
                adapter=adapter,
                model_dir=cfg.model_dir,
                device=str(device),
                resident_exl3=cfg.resident_exl3,
                resident_layer_start=res_layer_start,
                checkpoint_mode=cfg.checkpoint_mode,
                expert_chunk_size=cfg.expert_chunk_size,
                prelude_extractor=prelude_extractor,
                allow_ple_skip=bool(cfg.allow_ple_skip),
            )
            trunk = policy_runner.trunk
    else:
        policy_runner = FlashLoopTrainingRunner(
            loop_cfg,
            adapter=adapter,
            trunk=trunk,
            device=str(device),
            checkpoint_mode="none" if cfg.synthetic_smoke else cfg.checkpoint_mode,
            expert_chunk_size=cfg.expert_chunk_size,
            prelude_extractor=prelude_extractor,
            allow_ple_skip=bool(cfg.allow_ple_skip),
        )

    ref_runner: Optional[FlashLoopTrainingRunner] = None
    if cfg.beta_kl > 0.0 and cfg.ref_mode == "init_adapter" and ref_adapter is not None:
        ref_runner = FlashLoopTrainingRunner(
            loop_cfg,
            adapter=ref_adapter,
            trunk=trunk,
            device=str(device),
            checkpoint_mode="none",
            expert_chunk_size=cfg.expert_chunk_size,
        )

    def _checkpoint(next_step: int, reason: str, *, snapshot: bool = False) -> float:
        max_diff = assert_frozen_scaffold_unchanged(adapter, frozen_snapshot, bridges)
        meta = {
            "recipe": "rlvr_gspo_gb10",
            "step": int(next_step),
            "total_steps": int(cfg.total_steps),
            "stop_reason": reason,
            "geometry": loop_cfg.geometry_id,
            "kv_mode": loop_cfg.kv_mode,
            "loop_span": loop_cfg.loop_span,
            "freeze_scaffold": bool(cfg.freeze_scaffold),
            "readout_start_layer": int(get_readout_start_layer(loop_cfg)),
            "frozen_max_abs_diff": float(max_diff),
            "clip_eps": float(cfg.clip_eps),
            "beta_kl": float(cfg.beta_kl),
            "alpha_len": float(cfg.alpha_len),
            "prelude_source": prelude_source,
            "exact_ple_prelude": bool(prelude_store is not None or prelude_extractor is not None),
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
                "rlvr_config": cfg.to_dict(),
                "adapter_path": str(adapter_path),
            },
            trainer_state_path,
        )
        return max_diff

    _prune_metrics_file(metrics_path, start_step)

    loss_history: List[float] = []
    reward_history: List[float] = []
    metrics_history: List[Dict[str, Any]] = []
    steps_run = 0
    last_step = start_step
    stop_reason = "completed"
    group_cursor = start_step * cfg.grad_accum
    last_max_diff = 0.0

    with open(metrics_path, "a", encoding="utf-8") as logf:
        for step in range(start_step, cfg.total_steps):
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
            T_cur = int(cfg.passes[step % len(cfg.passes)])

            # Gather `grad_accum` rollout groups for this outer step
            step_groups: List[RolloutGroup] = []
            for _ in range(cfg.grad_accum):
                if cfg.online_rollouts:
                    assert prompts_dataset is not None
                    prow = prompts_dataset[group_cursor % len(prompts_dataset)]
                    grp = generate_rollout_group(
                        policy_runner,
                        prow,
                        group_size=cfg.group_size,
                        num_passes=T_cur,
                        max_new_tokens=cfg.max_new_tokens,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        open_id=eff_open_id,
                        close_id=eff_close_id,
                        tokenizer=tokenizer,
                        device=device,
                    )
                else:
                    assert rollout_dataset is not None
                    grp = rollout_dataset[group_cursor % len(rollout_dataset)]
                group_cursor += 1
                step_groups.append(grp)

            # Prepare per-group tensors, deterministic rewards, advantages, cached anchors,
            # old_logprobs, and reference logprobs BEFORE PPO inner epochs!
            prepared_groups: List[Dict[str, Any]] = []
            all_rewards: List[float] = []
            all_correct: List[float] = []
            all_think_lens: List[int] = []

            for grp in step_groups:
                shaped_rewards, raw_corr, think_lens = score_rollout_group(
                    grp,
                    alpha_len=cfg.alpha_len,
                    open_id=eff_open_id,
                    close_id=eff_close_id,
                    code_timeout_s=cfg.code_timeout_s,
                )
                all_rewards.extend(shaped_rewards)
                all_correct.extend(raw_corr)
                all_think_lens.extend(think_lens)

                rewards_t = torch.tensor(shaped_rewards, dtype=torch.float32, device=device)
                adv_t = compute_group_advantages(rewards_t, eps=1e-6)

                rollout_records: List[Dict[str, Any]] = []
                for r_idx, item in enumerate(grp.rollouts):
                    ids_t = torch.tensor([item.input_ids], dtype=torch.long, device=device)
                    seq_l = int(ids_t.shape[1])
                    if seq_l < 2:
                        continue
                    comp_mask = torch.zeros((1, seq_l), dtype=torch.bool, device=device)
                    comp_mask[0, item.prompt_len :] = True
                    tm_t = compute_thinking_token_mask(
                        ids_t,
                        think_start_id=eff_open_id,
                        think_end_id=eff_close_id,
                        default_thinking=False,
                        include_end_token=False,
                    )

                    # Load exact SparkFold Layer-2 PLE prelude anchor if cached (otherwise run_prelude)
                    with torch.no_grad():
                        if prelude_store is not None:
                            if not item.prelude_key:
                                raise ValueError(
                                    f"Rollout {r_idx} in group {grp.prompt_id!r} missing prelude_key "
                                    f"required by --prelude-cache {cfg.prelude_cache}"
                                )
                            anchor_dtype = getattr(trunk, "compute_dtype", torch.bfloat16)
                            anchor_t = prelude_store.get(
                                item.prelude_key,
                                seq_len=seq_l,
                                device=device,
                                dtype=anchor_dtype,
                            )
                        else:
                            anchor_t = policy_runner.run_prelude(ids_t).detach()

                        # Compute pi_old token logprobs if not already present in offline JSONL
                        if item.old_logprobs is not None:
                            old_lp_t = torch.tensor(
                                [item.old_logprobs[:seq_l]], dtype=torch.float32, device=device
                            )
                            if old_lp_t.shape[1] == seq_l:
                                old_lp_shifted = old_lp_t[:, 1:]
                            else:
                                old_lp_shifted = old_lp_t
                        else:
                            old_out = policy_runner.forward(
                                input_ids=ids_t,
                                h_prelude=anchor_t,
                                think_mask=tm_t,
                                num_passes=T_cur,
                                return_logits=True,
                                track_router_overlap=False,
                                compute_route_hinge=False,
                            )
                            assert old_out.logits is not None
                            old_lp_shifted = gather_token_logprobs(
                                old_out.logits, ids_t, shift_logits=True
                            ).detach()

                        # Compute reference policy logprobs (or reuse offline ref_logprobs) for KL penalty
                        ref_lp_shifted: Optional[torch.Tensor] = None
                        if cfg.beta_kl > 0.0:
                            if item.ref_logprobs is not None:
                                rlp_t = torch.tensor(
                                    [item.ref_logprobs[:seq_l]], dtype=torch.float32, device=device
                                )
                                ref_lp_shifted = (
                                    rlp_t[:, 1:] if rlp_t.shape[1] == seq_l else rlp_t
                                )
                            elif cfg.ref_mode == "stock_t1":
                                ref_out = policy_runner.forward(
                                    input_ids=ids_t,
                                    h_prelude=anchor_t,
                                    think_mask=tm_t,
                                    num_passes=1,
                                    ablate_adapters=True,
                                    return_logits=True,
                                    track_router_overlap=False,
                                    compute_route_hinge=False,
                                )
                                assert ref_out.logits is not None
                                ref_lp_shifted = gather_token_logprobs(
                                    ref_out.logits, ids_t, shift_logits=True
                                ).detach()
                            elif ref_runner is not None:
                                ref_out = ref_runner.forward(
                                    input_ids=ids_t,
                                    h_prelude=anchor_t,
                                    think_mask=tm_t,
                                    num_passes=T_cur,
                                    return_logits=True,
                                    track_router_overlap=False,
                                    compute_route_hinge=False,
                                )
                                assert ref_out.logits is not None
                                ref_lp_shifted = gather_token_logprobs(
                                    ref_out.logits, ids_t, shift_logits=True
                                ).detach()

                    rollout_records.append(
                        {
                            "input_ids": ids_t,
                            "anchor": anchor_t,
                            "think_mask": tm_t,
                            "completion_mask": comp_mask,
                            "old_logprobs": old_lp_shifted,
                            "ref_logprobs": ref_lp_shifted,
                            "advantage": adv_t[r_idx : r_idx + 1],
                            "reward": rewards_t[r_idx : r_idx + 1],
                        }
                    )
                if rollout_records:
                    prepared_groups.append({"rollouts": rollout_records})

            # Execute `ppo_epochs` GSPO optimizer updates over the prepared rollout groups
            ep_loss_sum = 0.0
            ep_policy_sum = 0.0
            ep_kl_sum = 0.0
            ep_ratio_sum = 0.0
            ep_clip_sum = 0.0
            ep_ratio_cnt = 0
            last_grad_norm = 0.0

            lr_scale = compute_lr_scale(
                step, cfg.total_steps, cfg.warmup_steps, cfg.min_lr_ratio
            )
            for grp_pg in optimizer.param_groups:
                grp_pg["lr"] = float(grp_pg["base_lr"]) * lr_scale

            for _ppo_ep in range(cfg.ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                n_groups_active = max(1, len(prepared_groups))
                for pgrp in prepared_groups:
                    recs = pgrp["rollouts"]
                    g_sz = max(1, len(recs))
                    scale = 1.0 / float(n_groups_active * g_sz)

                    for rec_r in recs:
                        out = policy_runner.forward(
                            input_ids=rec_r["input_ids"],
                            h_prelude=rec_r["anchor"],
                            think_mask=rec_r["think_mask"],
                            num_passes=T_cur,
                            return_logits=True,
                            track_router_overlap=False,
                            compute_route_hinge=False,
                        )
                        assert out.logits is not None
                        gspo_out = compute_gspo_loss(
                            policy_logits=out.logits,
                            target_ids=rec_r["input_ids"],
                            completion_mask=rec_r["completion_mask"],
                            old_logprobs=rec_r["old_logprobs"],
                            rewards=rec_r["reward"],
                            ref_logprobs=rec_r["ref_logprobs"],
                            clip_eps=cfg.clip_eps,
                            clip_eps_high=cfg.clip_eps_high,
                            beta_kl=cfg.beta_kl,
                            shift_logits=True,
                            advantages=rec_r["advantage"],
                        )
                        scaled_loss = gspo_out.total * scale
                        if not bool(torch.isfinite(scaled_loss).all().item()):
                            raise FloatingPointError(f"Non-finite GSPO loss at step {step}")
                        if scaled_loss.requires_grad:
                            scaled_loss.backward()

                        ep_loss_sum += float(gspo_out.total.detach().item()) * scale / float(cfg.ppo_epochs)
                        ep_policy_sum += float(gspo_out.policy_loss.detach().item()) * scale / float(cfg.ppo_epochs)
                        ep_kl_sum += float(gspo_out.kl_loss.detach().item()) * scale / float(cfg.ppo_epochs)
                        ep_ratio_sum += float(gspo_out.seq_ratios.mean().item())
                        ep_clip_sum += float(gspo_out.clip_fraction)
                        ep_ratio_cnt += 1

                        del out, gspo_out, scaled_loss
                        if device.type == "cuda":
                            torch.cuda.empty_cache()

                if cfg.grad_clip > 0.0:
                    last_grad_norm = float(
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
                    last_grad_norm = math.sqrt(sq)

                if not math.isfinite(last_grad_norm):
                    raise FloatingPointError(f"Non-finite grad_norm ({last_grad_norm}) at step {step}")

                optimizer.step()

            if device.type == "cuda":
                gc.collect()
                torch.cuda.empty_cache()

            step_s = max(0.0, clock() - step_t0)
            elapsed_post = max(0.0, clock() - window_start)
            post_mem_gib = mem_probe()
            last_step = step + 1
            steps_run += 1

            mean_r = sum(all_rewards) / max(1, len(all_rewards))
            pass_rate = sum(all_correct) / max(1, len(all_correct))
            mean_think = sum(all_think_lens) / max(1, len(all_think_lens))

            rec_log: Dict[str, Any] = {
                "step": int(step),
                "global_step": int(last_step),
                "T": int(T_cur),
                "loss_total": float(ep_loss_sum),
                "policy_loss": float(ep_policy_sum),
                "kl_loss": float(ep_kl_sum),
                "mean_reward": float(mean_r),
                "pass_rate": float(pass_rate),
                "mean_think_tokens": float(mean_think),
                "mean_seq_ratio": float(ep_ratio_sum / max(1, ep_ratio_cnt)),
                "clip_fraction": float(ep_clip_sum / max(1, ep_ratio_cnt)),
                "grad_norm": float(last_grad_norm),
                "lr": float(cfg.lr * lr_scale),
                "mem_available_gib": post_mem_gib,
                "step_s": float(step_s),
                "elapsed_s": float(elapsed_post),
            }
            logf.write(json.dumps(rec_log) + "\n")
            logf.flush()
            loss_history.append(float(ep_loss_sum))
            reward_history.append(float(mean_r))
            metrics_history.append(rec_log)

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

    return GSPORLVRResult(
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
        frozen_max_abs_diff=float(last_max_diff),
        trainable_param_count=int(trainable_param_count),
        frozen_param_count=int(frozen_param_count),
        loss_history=loss_history,
        reward_history=reward_history,
        metrics_history=metrics_history,
    )


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Local $0 GB10 GSPO RLVR Trainer for Looped Qwen3.8-Flash-Next"
    )
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a 100%% CPU zero-dependency end-to-end GSPO RLVR smoke test",
    )
    ap.add_argument("--source-ckpt", default=None, help="Warm-start adapter checkpoint (.safetensors)")
    ap.add_argument("--geometry", default="G0", choices=sorted(GEOMETRY_DOCKET.keys()))
    ap.add_argument("--passes", default="2", help="Comma-separated recurrent pass curriculum (e.g. '2' or '2,3')")
    ap.add_argument("--kv-mode", default="shared_prefix", choices=list(VALID_KV_MODES))
    ap.add_argument("--loop-span", default="think_only", choices=list(VALID_LOOP_SPANS))
    ap.add_argument("--k-loop", type=int, default=None)
    ap.add_argument(
        "--freeze-scaffold",
        action="store_true",
        default=False,
        help="Freeze recurrence scaffold (workspace_entry, mixers, pass_delta, rem_delta) in addition to readout protection",
    )
    ap.add_argument("--steps", type=int, default=None, help="Total outer RLVR steps")
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--ppo-epochs", type=int, default=2, help="GSPO inner update epochs per rollout batch")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--lora-lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--clip-eps", type=float, default=0.2, help="GSPO PPO clipping epsilon")
    ap.add_argument("--clip-eps-high", type=float, default=None, help="Optional asymmetric upper clip epsilon")
    ap.add_argument("--beta-kl", type=float, default=0.04, help="Completion-token KL(pi_ref || pi_theta) weight")
    ap.add_argument("--alpha-len", type=float, default=0.20, help="Conciseness length-shaping weight for correct rollouts")
    ap.add_argument("--ref-mode", default="init_adapter", choices=("init_adapter", "stock_t1"))
    ap.add_argument("--code-timeout", type=float, default=5.0, help="Timeout (seconds) for sandboxed Python verifier")
    ap.add_argument("--rollouts-jsonl", default=None, help="Offline pre-generated grouped rollouts JSONL")
    ap.add_argument(
        "--prelude-cache",
        default=None,
        help="Exact SparkFold-captured Layer-2 PLE rollout prelude .safetensors file or shard directory",
    )
    ap.add_argument(
        "--allow-ple-skip",
        action="store_true",
        default=False,
        help="Explicitly allow diagnostic live FnqcalibFrozenTrunk prelude without Layer-2 PLE (NOT recommended)",
    )
    ap.add_argument("--prompts-jsonl", default=None, help="Prompts JSONL for live online rollouts")
    ap.add_argument("--online-rollouts", action="store_true", default=False)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--tokenizer", default=None, help="Optional tokenizer.json path for online rollout decoding")
    ap.add_argument("--model-dir", default=None, help="Frozen EXL3 model pack path for GB10 runner")
    ap.add_argument("--resident-exl3", dest="resident_exl3", action="store_true", default=True)
    ap.add_argument("--stream-exl3", dest="resident_exl3", action="store_false")
    ap.add_argument("--checkpoint-mode", default="auto", choices=("auto", "none", "gdn", "layer"))
    ap.add_argument("--expert-chunk-size", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--max-window-minutes", type=float, default=None)
    ap.add_argument("--mem-floor-gib", type=float, default=None)
    ap.add_argument("--ckpt-every", type=int, default=20)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--out-dir", default="runs/rlvr_gspo_gb10")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    return ap


def config_from_args(args: argparse.Namespace) -> GSPORLVRConfig:
    smoke = bool(args.synthetic_smoke)
    return GSPORLVRConfig(
        geometry=args.geometry,
        passes=_parse_passes(args.passes),
        kv_mode=args.kv_mode,
        loop_span=args.loop_span,
        k_loop=args.k_loop,
        freeze_scaffold=bool(args.freeze_scaffold),
        lr=(2e-3 if smoke else 2e-5) if args.lr is None else float(args.lr),
        lora_lr=args.lora_lr,
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        warmup_steps=(1 if smoke else 5) if args.warmup_steps is None else int(args.warmup_steps),
        total_steps=(3 if smoke else 100) if args.steps is None else int(args.steps),
        grad_accum=int(args.grad_accum),
        ppo_epochs=int(args.ppo_epochs),
        clip_eps=float(args.clip_eps),
        clip_eps_high=args.clip_eps_high,
        beta_kl=float(args.beta_kl),
        alpha_len=float(args.alpha_len),
        ref_mode=args.ref_mode,
        code_timeout_s=float(args.code_timeout),
        online_rollouts=bool(args.online_rollouts),
        group_size=int(args.group_size),
        max_new_tokens=(12 if smoke else int(args.max_new_tokens)),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        tokenizer_path=args.tokenizer,
        max_window_minutes=args.max_window_minutes,
        mem_floor_gib=(0.0 if smoke else 8.0) if args.mem_floor_gib is None else float(args.mem_floor_gib),
        ckpt_every=int(args.ckpt_every),
        source_ckpt=args.source_ckpt,
        resume_from=args.resume,
        out_dir=args.out_dir,
        rollouts_jsonl=args.rollouts_jsonl,
        prelude_cache=args.prelude_cache,
        allow_ple_skip=bool(args.allow_ple_skip),
        prompts_jsonl=args.prompts_jsonl,
        model_dir=args.model_dir,
        resident_exl3=bool(args.resident_exl3),
        checkpoint_mode=args.checkpoint_mode,
        expert_chunk_size=args.expert_chunk_size,
        max_seq_len=int(args.max_seq_len),
        seed=int(args.seed),
        synthetic_smoke=smoke,
        device=("cpu" if smoke else args.device) if args.device is None else args.device,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    res = run_gspo_rlvr(cfg)
    summary = {
        "out_dir": str(res.out_dir),
        "adapter_path": str(res.adapter_path),
        "metrics_path": str(res.metrics_path),
        "start_step": res.start_step,
        "last_step": res.last_step,
        "steps_run": res.steps_run,
        "completed": res.completed,
        "stop_reason": res.stop_reason,
        "frozen_max_abs_diff": res.frozen_max_abs_diff,
        "trainable_param_count": res.trainable_param_count,
        "frozen_param_count": res.frozen_param_count,
        "mean_reward_last": res.reward_history[-1] if res.reward_history else 0.0,
    }
    print(json.dumps(summary), flush=True)
    return int(res.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GSPOLossOutput",
    "GSPORLVRConfig",
    "GSPORLVRResult",
    "GroupedRolloutsDataset",
    "PromptsDataset",
    "RolloutGroup",
    "RolloutItem",
    "SyntheticRLVRDataset",
    "build_arg_parser",
    "compute_group_advantages",
    "compute_gspo_loss",
    "config_from_args",
    "extract_math_answer",
    "extract_python_code",
    "gather_token_logprobs",
    "generate_rollout_group",
    "main",
    "parse_math_number",
    "run_gspo_rlvr",
    "score_rollout_group",
    "shape_group_rewards",
    "verify_code_reward",
    "verify_code_reward_detailed",
    "verify_math_reward",
]
