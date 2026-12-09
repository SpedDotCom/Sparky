"""Phase 2 $0 local GB10 SFT training loop for Looped Qwen3.8-Flash-Next.

Trains ONLY ``FlashLoopAdapter`` parameters in FP32 with AdamW while keeping the base
trunk 100% frozen. Supports:
  * Geometry Docket (``G0..G3``) and Radical flags (``kv_mode``, ``loop_span``, ``k_loop``).
  * Multi-depth curriculum (e.g. random ``T in {2, 3}`` or fixed ``T``).
  * Standalone one-sided ``</think>`` stopping-token KL guard (``lam_stop``), anchor KL
    (``lam_kl``), DREAM-MoE / HEAL routing margin hinge (``lam_route``), and optional
    MTP auxiliary supervision (``lam_mtp``).
  * Streaming pre-tokenized JSONL trace dataset (``JSONLTraceDataset``) with automatic
    BPE-count effort bucketing & ``<think>`` span detection, plus zero-dependency
    ``SyntheticTraceDataset`` + ``SyntheticLoopedTrunk`` for ``--synthetic-smoke``.
  * Lazy integration with ``training.fnq_heal_runner.FlashLoopTrainingRunner`` or any
    custom ``runner`` / ``model_step_fn`` callback.
  * Graceful GB10 ``ops/gpu_window.sh`` auto-checkpointing & exit 0 on
    ``max_window_minutes`` expiry or ``/proc/meminfo`` ``MemAvailable < mem_floor_gib``,
    with exact optimizer + RNG resume.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import inspect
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
    Iterable,
    Iterator,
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

from flash_loop.adapter import FlashLoopAdapter, GroupedRMSNorm, LayerLoRABank
from flash_loop.checkpoint import inspect_checkpoint, load_adapter, save_adapter
from flash_loop.config import LoopConfig, VALID_KV_MODES, VALID_LOOP_SPANS, VALID_MODES
from training.qwen38_tokens import QWEN38_ARCH_PROFILE, QWEN38_GEOMETRY_DOCKET as GEOMETRY_DOCKET
from flash_loop.guards import compute_thinking_token_mask
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID
from training.losses import (
    EffortBucket,
    EffortThresholds,
    SFTLossOutput,
    bucket_reasoning_effort,
    build_loss_masks,
    compute_expert_jaccard,
    compute_route_margin_hinge,
    compute_sft_step_loss,
    count_think_interior_tokens,
)


# =============================================================================
# 1. Configuration & System Helpers
# =============================================================================


def _parse_passes(value: Union[int, str, Iterable[int]]) -> Tuple[int, ...]:
    if isinstance(value, int):
        out = (int(value),)
    elif isinstance(value, str):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        out = tuple(int(p) for p in parts)
    else:
        out = tuple(int(x) for x in value)
    if not out:
        raise ValueError("passes must contain at least one integer >= 1")
    for t in out:
        if t < 1:
            raise ValueError(f"Every pass count must be >= 1, got {t}")
    return out


@dataclass
class SFTTrainConfig:
    """Configuration for Phase 2 local GB10 SFT adapter training."""

    # Loop geometry & radical flags
    geometry: str = "G0"
    passes: Tuple[int, ...] = (2, 3)
    kv_mode: str = "full_pass"
    loop_span: str = "all"
    k_loop: Optional[int] = None
    mode: str = "gated_workspace"
    lora_shared_expert: bool = True
    shared_expert_lora_mode: str = "swiglu"
    t1_lora_control: bool = False

    # Optimization
    lr: float = 1e-4
    lora_lr: Optional[float] = None
    weight_decay: float = 0.01
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    warmup_steps: int = 20
    total_steps: int = 500
    grad_accum: int = 4

    # Loss weights & masks
    lam_kl: float = 0.1
    lam_stop: float = 0.25
    lam_route: float = 0.05
    lam_mtp: float = 0.0
    route_margin: float = 0.02
    kl_temperature: float = 1.0
    kl_visible_only: bool = False
    close_token_weight: float = 1.0
    stop_guard_exclude_target_close: bool = False
    stop_mode: str = "one_sided"
    xhigh_min_think: int = 2048
    open_id: int = THINK_OPEN_ID
    close_id: int = THINK_CLOSE_ID

    # GB10 window & memory safety
    max_window_minutes: Optional[float] = None
    mem_floor_gib: float = 8.0
    ckpt_every: int = 50

    # I/O & runtime
    resume_from: Optional[str] = None
    out_dir: str = "runs/sft_gb10"
    data_path: Optional[str] = None
    prelude_shard: Optional[str] = None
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
        self.resident_exl3 = bool(self.resident_exl3)
        self.unpad_sequences = bool(self.unpad_sequences)
        self.checkpoint_mode = str(self.checkpoint_mode).strip().lower()
        if self.checkpoint_mode not in ("auto", "none", "gdn", "layer"):
            raise ValueError(
                f"checkpoint_mode must be 'auto', 'none', 'gdn', or 'layer', got {self.checkpoint_mode!r}"
            )
        if self.expert_chunk_size is not None:
            self.expert_chunk_size = int(self.expert_chunk_size)
            if self.expert_chunk_size < 1:
                raise ValueError(f"expert_chunk_size must be >= 1, got {self.expert_chunk_size}")
        self.geometry = str(self.geometry).upper()
        if self.geometry not in GEOMETRY_DOCKET:
            raise ValueError(
                f"Unknown geometry {self.geometry!r}; expected one of {tuple(GEOMETRY_DOCKET)}"
            )
        self.passes = _parse_passes(self.passes)
        self.lora_shared_expert = bool(self.lora_shared_expert)
        self.shared_expert_lora_mode = str(self.shared_expert_lora_mode).strip().lower()
        if self.shared_expert_lora_mode not in ("swiglu", "linear_bypass", "down_only"):
            raise ValueError(
                f"Unknown shared_expert_lora_mode {self.shared_expert_lora_mode!r}; "
                "expected 'swiglu', 'linear_bypass', or 'down_only'"
            )
        self.t1_lora_control = bool(self.t1_lora_control)
        if self.t1_lora_control:
            self.passes = (1,)
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"Unknown kv_mode {self.kv_mode!r}; expected one of {VALID_KV_MODES}")
        if self.loop_span not in VALID_LOOP_SPANS:
            raise ValueError(
                f"Unknown loop_span {self.loop_span!r}; expected one of {VALID_LOOP_SPANS}"
            )
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.k_loop is not None:
            self.k_loop = int(self.k_loop)
            if self.k_loop < 1:
                raise ValueError(f"k_loop must be >= 1 when set, got {self.k_loop}")
        if not (math.isfinite(float(self.lr)) and float(self.lr) > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr!r}")
        if self.lora_lr is not None and not (math.isfinite(float(self.lora_lr)) and float(self.lora_lr) > 0.0):
            raise ValueError(f"lora_lr must be finite and > 0, got {self.lora_lr!r}")
        if self.total_steps < 0:
            raise ValueError(f"total_steps must be >= 0, got {self.total_steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.grad_accum < 1:
            raise ValueError(f"grad_accum must be >= 1, got {self.grad_accum}")
        if self.seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {self.seq_len}")
        if self.ckpt_every < 0:
            raise ValueError(f"ckpt_every must be >= 0, got {self.ckpt_every}")
        if self.max_window_minutes is not None:
            if not (math.isfinite(float(self.max_window_minutes)) and float(self.max_window_minutes) >= 0.0):
                raise ValueError(
                    f"max_window_minutes must be finite and >= 0, got {self.max_window_minutes!r}"
                )
            self.max_window_minutes = float(self.max_window_minutes)
        if not (math.isfinite(float(self.mem_floor_gib)) and float(self.mem_floor_gib) >= 0.0):
            raise ValueError(f"mem_floor_gib must be finite and >= 0, got {self.mem_floor_gib!r}")
        for name in ("lam_kl", "lam_stop", "lam_route", "lam_mtp"):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")

    def build_loop_config(self, *, tiny: bool = False) -> LoopConfig:
        """Construct canonical ``LoopConfig`` matching this training config."""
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
                shared_expert_lora_mode=self.shared_expert_lora_mode,
                t1_lora_control=bool(self.t1_lora_control),
            )

        spec = GEOMETRY_DOCKET[self.geometry]
        n_experts = max(12, int(self.k_loop) if self.k_loop is not None else 0)
        top_k = min(4, n_experts)
        if self.open_id < 1024 and self.close_id < 1024:
            vocab = max(64, int(self.open_id) + 2, int(self.close_id) + 2)
        else:
            vocab = 64
        return LoopConfig.make_tiny(
            geometry_id=self.geometry,
            num_hidden_layers=48,
            core_start=spec["core_start"],
            core_end=spec["core_end"],
            coda_lora_layers=spec["coda_lora_layers"],
            hidden_size=12,
            hc_count=4,
            entry_rank=4,
            mixer_rank=4,
            lora_rank=2,
            router_lora_rank=2,
            coda_lora_rank=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=6,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=6,
            linear_value_head_dim=6,
            num_experts=n_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=12,
            shared_expert_intermediate_size=12,
            vocab_size=vocab,
            num_passes=max_t,
            max_passes=max_p,
            t_max=t_max,
            mode=self.mode,
            kv_mode=self.kv_mode,
            loop_span=self.loop_span,
            k_loop=self.k_loop,
            lora_shared_expert=bool(self.lora_shared_expert),
            shared_expert_lora_mode=self.shared_expert_lora_mode,
            t1_lora_control=bool(self.t1_lora_control),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["passes"] = list(self.passes)
        return d


def read_mem_available_gib(meminfo_path: Union[str, Path] = "/proc/meminfo") -> Optional[float]:
    """Read Linux ``MemAvailable`` from ``/proc/meminfo`` in GiB (returns ``None`` if unavailable)."""
    try:
        with open(meminfo_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kib = float(parts[1])
                        return kib / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def compute_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Cosine learning-rate multiplier with linear warmup."""
    s = max(0, int(step))
    total = max(1, int(total_steps))
    w = min(max(0, int(warmup_steps)), total)
    min_r = float(min_lr_ratio)

    if w > 0 and s < w:
        return float(s + 1) / float(w)
    decay_steps = max(1, total - w)
    progress = min(1.0, max(0.0, float(s - w) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_r + (1.0 - min_r) * cosine


def save_adapter_atomic(
    adapter: FlashLoopAdapter,
    path: Union[str, Path],
    *,
    extra_meta: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Path:
    """Atomically write ``<path>.safetensors`` and its sidecar ``<path>.json`` via temp + ``os.replace``."""
    target = Path(path)
    if target.suffix != ".safetensors":
        target = target.with_suffix(".safetensors")
    target.parent.mkdir(parents=True, exist_ok=True)
    target_json = target.with_suffix(".json")

    tmp_sf = target.with_name(f".{target.stem}.tmp.{os.getpid()}.{time.time_ns()}.safetensors")
    tmp_json = tmp_sf.with_suffix(".json")
    try:
        save_adapter(adapter, tmp_sf, extra_meta=extra_meta, dtype=dtype, check_finite=True)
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


def _save_trainer_state_atomic(state: Dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.{time.time_ns()}{path.suffix}")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return path


# =============================================================================
# 2. Datasets (Streaming JSONL & Zero-Dependency Synthetic Smoke)
# =============================================================================


class JSONLTraceDataset:
    """Memory-frugal streaming dataset for pre-tokenized JSONL SFT traces.

    Each non-empty JSONL line has the schema::

        {"input_ids": [...], "labels": [...], "effort": "low"|"medium"|"high"|"xhigh"|"direct"}

    ``labels`` defaults to ``input_ids`` when omitted (with optional ``prompt_len`` masked to
    ``ignore_index``). Only file byte offsets are indexed in RAM; lines are read lazily on
    iteration or random access. Automatically computes BPE ``<think>`` token count and effort
    bucket via :func:`flash_loop.guards.compute_thinking_token_mask` and
    :func:`training.losses.bucket_reasoning_effort`.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        max_seq_len: Optional[int] = None,
        open_id: int = THINK_OPEN_ID,
        close_id: int = THINK_CLOSE_ID,
        ignore_index: int = -100,
        effort_thresholds: Optional[EffortThresholds] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"JSONL trace file not found: {self.path}")
        self.max_seq_len = int(max_seq_len) if max_seq_len is not None else None
        self.open_id = int(open_id)
        self.close_id = int(close_id)
        self.ignore_index = int(ignore_index)
        self.effort_thresholds = effort_thresholds

        self._offsets: List[int] = []
        with open(self.path, "rb") as f:
            while True:
                off = f.tell()
                raw = f.readline()
                if not raw:
                    break
                if raw.strip():
                    self._offsets.append(off)
        if not self._offsets:
            raise ValueError(f"JSONL trace file is empty: {self.path}")

    def __len__(self) -> int:
        return len(self._offsets)

    def _parse_record(self, raw_line: str) -> Dict[str, Any]:
        obj = json.loads(raw_line)
        ids_list = [int(x) for x in obj["input_ids"]]
        if len(ids_list) < 2:
            raise ValueError(f"Trace must have at least 2 tokens, got {len(ids_list)}")

        if "labels" in obj and obj["labels"] is not None:
            lbl_list = [int(x) for x in obj["labels"]]
            if len(lbl_list) != len(ids_list):
                raise ValueError(
                    f"labels length ({len(lbl_list)}) != input_ids length ({len(ids_list)})"
                )
        else:
            lbl_list = list(ids_list)
            prompt_len = int(obj.get("prompt_len", 0))
            for i in range(min(prompt_len, len(lbl_list))):
                lbl_list[i] = self.ignore_index

        if self.max_seq_len is not None and len(ids_list) > self.max_seq_len:
            ids_list = ids_list[: self.max_seq_len]
            lbl_list = lbl_list[: self.max_seq_len]

        input_ids = torch.tensor(ids_list, dtype=torch.long)
        labels = torch.tensor(lbl_list, dtype=torch.long)

        think_mask = compute_thinking_token_mask(
            input_ids,
            think_start_id=self.open_id,
            think_end_id=self.close_id,
            default_thinking=False,
            include_end_token=False,
        )
        think_count = count_think_interior_tokens(
            input_ids,
            open_id=self.open_id,
            close_id=self.close_id,
            labels=labels,
            ignore_index=self.ignore_index,
        )[0]
        auto_effort = bucket_reasoning_effort(think_count, thresholds=self.effort_thresholds)

        raw_effort = obj.get("effort", obj.get("reasoning_effort"))
        if raw_effort is None or str(raw_effort).strip().lower() in ("", "auto"):
            effort = auto_effort
        else:
            effort = EffortBucket.normalize(str(raw_effort))

        return {
            "input_ids": input_ids,
            "labels": labels,
            "effort": effort,
            "auto_effort": auto_effort,
            "think_token_count": think_count,
            "has_think": bool(think_mask.any().item()),
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        n = len(self._offsets)
        if idx < 0:
            idx += n
        if idx < 0 or idx >= n:
            raise IndexError(f"Index {idx} out of range for dataset of size {n}")
        with open(self.path, "rb") as f:
            f.seek(self._offsets[idx])
            raw = f.readline().decode("utf-8")
        return self._parse_record(raw)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield self._parse_record(line)


class SyntheticTraceDataset:
    """Zero-dependency synthetic trace dataset for fast CPU smoke runs & unit tests."""

    def __init__(
        self,
        *,
        num_samples: int = 16,
        seq_len: int = 24,
        vocab_size: int = 64,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        ignore_index: int = -100,
        efforts: Sequence[str] = ("low", "medium", "xhigh"),
        seed: int = 0,
    ) -> None:
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}")
        if seq_len < 8:
            raise ValueError(f"seq_len must be >= 8, got {seq_len}")
        if vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {vocab_size}")

        self.num_samples = int(num_samples)
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.open_id = (self.vocab_size - 2) if open_id is None else int(open_id)
        self.close_id = (self.vocab_size - 1) if close_id is None else int(close_id)
        self.ignore_index = int(ignore_index)
        self.efforts = tuple(EffortBucket.normalize(e) for e in efforts) if efforts else ("low",)
        self.seed = int(seed)

        self._samples: List[Dict[str, Any]] = []
        usable_hi = min(self.open_id, self.close_id)
        if usable_hi < 12:
            raise ValueError(
                f"open_id={self.open_id}, close_id={self.close_id} leave too few body tokens"
            )
        think_vocab = [4 + (i % max(4, (usable_hi - 4) // 2)) for i in range(6)]
        ans_base = 4 + max(4, (usable_hi - 4) // 2)
        ans_span = max(2, usable_hi - ans_base)
        ans_vocab = [ans_base + (i % ans_span) for i in range(4)]

        prompt_len = 3  # [1, 2, <think>]
        n_think = max(3, (self.seq_len - prompt_len - 1) // 2)
        n_ans = self.seq_len - prompt_len - n_think - 1

        for idx in range(self.num_samples):
            effort = self.efforts[idx % len(self.efforts)]
            if effort == EffortBucket.DIRECT.value:
                ids = [1, 2, 3] + [ans_vocab[(idx + j) % len(ans_vocab)] for j in range(self.seq_len - 3)]
                lbl = [self.ignore_index] * 3 + ids[3:]
                think_cnt = 0
                has_think = False
            else:
                think_toks = [think_vocab[j % len(think_vocab)] for j in range(n_think)]
                ans_toks = [ans_vocab[j % len(ans_vocab)] for j in range(n_ans)]
                ids = [1, 2, self.open_id] + think_toks + [self.close_id] + ans_toks
                lbl = [self.ignore_index] * prompt_len + ids[prompt_len:]
                think_cnt = n_think
                has_think = True

            self._samples.append(
                {
                    "input_ids": torch.tensor(ids, dtype=torch.long),
                    "labels": torch.tensor(lbl, dtype=torch.long),
                    "effort": effort,
                    "auto_effort": bucket_reasoning_effort(think_cnt),
                    "think_token_count": think_cnt,
                    "has_think": has_think,
                }
            )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self._samples[idx]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self._samples)


class PreludeShardDataset:
    """Lazy safetensors/mmap dataset wrapping a pre-captured ``PreludeCacheShard``.

    Loads ``(h_prelude, input_ids, labels, think_mask, ce_mask, teacher_topk_ids,
    teacher_topk_logprobs, teacher_close_logprob)`` directly from disk so training skips
    ``L0..15``, the 39 GB PLE table, and the stock ``T=1`` reference coda/lm_head completely.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        open_id: int = THINK_OPEN_ID,
        close_id: int = THINK_CLOSE_ID,
        ignore_index: int = -100,
        h_dtype: Optional[torch.dtype] = None,
    ) -> None:
        from training.fnq_heal_runner import PreludeCacheShard

        self.path = Path(path)
        self.shards: List[Any] = []
        self._offsets: List[int] = []
        if self.path.is_dir():
            sf_files = sorted(self.path.glob("*.safetensors"))
            if not sf_files:
                raise FileNotFoundError(f"No .safetensors shards found in directory: {self.path}")
            total = 0
            for sf in sf_files:
                sh = PreludeCacheShard.open(sf)
                self.shards.append(sh)
                self._offsets.append(total)
                total += len(sh)
            self._total_len = total
            self.shard = self.shards[0]
        else:
            sh = PreludeCacheShard.open(self.path)
            self.shards = [sh]
            self._offsets = [0]
            self._total_len = len(sh)
            self.shard = sh
        self.open_id = int(open_id)
        self.close_id = int(close_id)
        self.ignore_index = int(ignore_index)
        self.h_dtype = h_dtype
        if self._total_len == 0:
            self.close()
            raise ValueError(f"PreludeCacheShard is empty: {self.path}")

    def close(self) -> None:
        for sh in self.shards:
            sh.close()

    def __enter__(self) -> "PreludeShardDataset":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __len__(self) -> int:
        return self._total_len

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        i = int(idx)
        if i < 0:
            i += self._total_len
        if i < 0 or i >= self._total_len:
            raise IndexError(f"index {idx} out of range for PreludeShardDataset of len {self._total_len}")
        # Locate shard
        sh_idx = 0
        for k, off in enumerate(self._offsets):
            if off <= i:
                sh_idx = k
            else:
                break
        local_idx = i - self._offsets[sh_idx]
        batch = self.shards[sh_idx].read_batch(local_idx, device="cpu", h_dtype=self.h_dtype)
        input_ids = batch.input_ids.squeeze(0)
        h_prelude = batch.h_prelude.squeeze(0)
        think_mask = batch.think_mask.squeeze(0)
        labels = batch.labels.squeeze(0) if batch.labels is not None else input_ids.clone()

        ce_mask: Optional[torch.Tensor]
        if batch.ce_mask is not None:
            ce_mask = batch.ce_mask.squeeze(0)
        elif batch.loss_mask is not None:
            ce_mask = batch.loss_mask.squeeze(0) & (labels != self.ignore_index)
        else:
            ce_mask = None

        return {
            "h_prelude": h_prelude,
            "input_ids": input_ids,
            "labels": labels,
            "think_mask": think_mask,
            "ce_mask": ce_mask,
            "teacher_topk_ids": (
                batch.teacher_topk_ids.squeeze(0)
                if batch.teacher_topk_ids is not None
                else None
            ),
            "teacher_topk_logprobs": (
                batch.teacher_topk_logprobs.squeeze(0)
                if batch.teacher_topk_logprobs is not None
                else None
            ),
            "teacher_close_logprob": (
                batch.teacher_close_logprob.squeeze(0)
                if batch.teacher_close_logprob is not None
                else None
            ),
            "loss_mask": (
                batch.loss_mask.squeeze(0) if batch.loss_mask is not None else None
            ),
            "effort": None,
        }

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]


# =============================================================================
# 3. Runner Contract & Frozen Synthetic Looped Trunk (for --synthetic-smoke)
# =============================================================================


@dataclass
class ForwardStepResult:
    """Outputs returned by a training runner / ``model_step_fn`` for one micro-batch."""

    loop_logits: torch.Tensor
    ref_logits: Optional[torch.Tensor] = None
    loop_router_logits: Optional[Sequence[torch.Tensor]] = None
    ref_router_logits: Optional[Sequence[torch.Tensor]] = None
    route_hinge_loss: Optional[torch.Tensor] = None
    mtp_aux: Optional[torch.Tensor] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)


class _SyntheticFlashLayer(nn.Module):
    """Frozen tiny 4-stream Flash-Next layer exercising canonical LoRAs and MoE routing."""

    def __init__(self, cfg: LoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_linear = cfg.layer_is_linear(layer_idx)
        d = cfg.hidden_size
        hc_h = cfg.hc_hidden

        self.hc_read = nn.Linear(hc_h, d, bias=False)
        self.hc_write = nn.Linear(d, hc_h, bias=False)
        self.attn_in_proj = nn.Linear(d, d, bias=False)
        self.attn_out_proj = nn.Linear(d, d, bias=False)

        se_inter = cfg.shared_expert_intermediate_size
        self.se_gate = nn.Linear(d, se_inter, bias=False)
        self.se_up = nn.Linear(d, se_inter, bias=False)
        self.se_down = nn.Linear(se_inter, d, bias=False)

        self.router = nn.Linear(d, cfg.num_experts, bias=False)
        self.expert_w = nn.Parameter(torch.randn(cfg.num_experts, d, d) * 0.08)

        with torch.no_grad():
            for name, p in self.named_parameters():
                if name != "expert_w":
                    p.mul_(0.15)

    def forward(
        self,
        h_streams: torch.Tensor,
        *,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
        router_out: Optional[List[torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = self.hc_read(h_streams)

        attn_h = torch.tanh(self.attn_in_proj(x))
        if lora_bank is not None:
            proj_names = (
                (
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_b",
                    "linear_attn.in_proj_a",
                )
                if self.is_linear
                else ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
            )
            delta_acc = torch.zeros_like(attn_h)
            for p_name in proj_names:
                d_p = lora_bank.delta(p_name, x, out_dtype=x.dtype)
                if d_p is not None:
                    w = min(d_p.shape[-1], attn_h.shape[-1])
                    term = d_p[..., :w] * 0.05
                    if w < attn_h.shape[-1]:
                        term = F.pad(term, (0, attn_h.shape[-1] - w))
                    delta_acc = delta_acc + term
            attn_h = attn_h + delta_acc

        attn_out = self.attn_out_proj(attn_h)
        if lora_bank is not None:
            out_key = "linear_attn.out_proj" if self.is_linear else "self_attn.o_proj"
            out_lora = lora_bank.get(out_key)
            if out_lora is not None:
                rep = (out_lora.in_features + attn_h.shape[-1] - 1) // attn_h.shape[-1]
                in_rep = attn_h.repeat(1, 1, rep)[..., : out_lora.in_features]
                d_out = out_lora.delta(in_rep, out_dtype=attn_out.dtype)
                if d_out is not None:
                    attn_out = attn_out + d_out

        h_streams = h_streams + self.hc_write(attn_out)

        xm = self.hc_read(h_streams)
        g = self.se_gate(xm)
        u = self.se_up(xm)
        if lora_bank is not None:
            dg = lora_bank.delta("mlp.shared_expert.gate_proj", xm, out_dtype=g.dtype)
            if dg is not None:
                g = g + dg
            du = lora_bank.delta("mlp.shared_expert.up_proj", xm, out_dtype=u.dtype)
            if du is not None:
                u = u + du
        se_mid = F.silu(g) * u
        se_out = self.se_down(se_mid)
        if lora_bank is not None:
            dd = lora_bank.delta("mlp.shared_expert.down_proj", se_mid, out_dtype=se_out.dtype)
            if dd is not None:
                se_out = se_out + dd
            dres = lora_bank.delta("mlp.shared_expert.residual", xm, out_dtype=se_out.dtype)
            if dres is not None:
                se_out = se_out + dres

        router_logits = self.router(xm)
        if lora_bank is not None:
            dr = lora_bank.delta("mlp.gate", xm, out_dtype=router_logits.dtype)
            if dr is not None:
                router_logits = router_logits + dr

        if router_out is not None:
            router_out.append(router_logits)

        eff_k = min(int(top_k), router_logits.shape[-1])
        probs = F.softmax(router_logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=eff_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(xm.dtype)

        w_sel = self.expert_w[topk_idx]
        exp_out = torch.einsum("bsd,bskdo->bsko", xm, w_sel)
        routed = torch.einsum("bsk,bsko->bso", topk_w, exp_out)

        return h_streams + self.hc_write(se_out + routed)


class SyntheticLoopedTrunk(nn.Module):
    """Minimal 100%-frozen synthetic 4-stream Flash-Next trunk for CPU smoke tests.

    Mirrors the real GB10 training topology:
      * Prelude ``0 .. core_start - 1`` and pass-0 core + stock coda (``T=1`` reference)
        run strictly under ``torch.no_grad()``.
      * Passes ``p = 1 .. T - 1`` and coda run with autograd flowing ONLY into
        ``FlashLoopAdapter`` parameters.
      * Captures core-layer router logits for ``compute_route_margin_hinge`` and
        ``compute_expert_jaccard``.
    """

    def __init__(self, cfg: LoopConfig, *, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg

        prev_state = torch.get_rng_state()
        torch.manual_seed(int(seed) + 1337)
        try:
            self.embed = nn.Embedding(cfg.vocab_size, cfg.hc_hidden)
            nn.init.normal_(self.embed.weight, mean=0.0, std=0.25)
            self.layers = nn.ModuleList(
                [_SyntheticFlashLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
            )
            self.final_norm = GroupedRMSNorm(cfg.hc_hidden, cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.final_mix = nn.Linear(cfg.hc_hidden, cfg.hidden_size, bias=False)
            nn.init.normal_(self.final_mix.weight, mean=0.0, std=1.0 / math.sqrt(cfg.hc_hidden))
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=1.0 / math.sqrt(cfg.hidden_size))
        finally:
            torch.set_rng_state(prev_state)

        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def project_logits(self, h_streams: torch.Tensor) -> torch.Tensor:
        normed = self.final_norm(h_streams)
        mixed = self.final_mix(normed)
        return self.lm_head(mixed)

    def forward_step(
        self,
        adapter: FlashLoopAdapter,
        input_ids: torch.Tensor,
        *,
        num_passes: int,
        labels: Optional[torch.Tensor] = None,
        think_mask: Optional[torch.Tensor] = None,
        h_prelude: Optional[torch.Tensor] = None,
        compute_ref_logits: bool = True,
        compute_route_hinge: bool = True,
    ) -> ForwardStepResult:
        del labels, h_prelude, compute_ref_logits, compute_route_hinge
        cfg = adapter.cfg
        T = int(num_passes)
        if T < 1 or T > cfg.max_passes:
            raise ValueError(f"num_passes={T} outside [1, {cfg.max_passes}]")

        # 1. Frozen prelude + pass-0 core + stock T=1 reference coda (no_grad)
        ref_routers: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            h = self.embed(input_ids)
            for lid in range(0, cfg.core_start):
                h = self.layers[lid](h, top_k=cfg.num_experts_per_tok, lora_bank=None)
            anchor = h.detach()

            k0 = cfg.effective_top_k(0, T)
            h_p0 = anchor
            for lid in range(cfg.core_start, cfg.core_end):
                r_buf: List[torch.Tensor] = []
                h_p0 = self.layers[lid](h_p0, top_k=k0, lora_bank=None, router_out=r_buf)
                ref_routers[lid] = r_buf[0].detach()
            s0 = h_p0.detach()

            h_ref = s0
            for lid in range(cfg.core_end, cfg.num_hidden_layers):
                h_ref = self.layers[lid](h_ref, top_k=cfg.num_experts_per_tok, lora_bank=None)
            ref_logits = self.project_logits(h_ref).detach()

        if T == 1 and not cfg.t1_lora_control:
            ref_list = [ref_routers[lid] for lid in range(cfg.core_start, cfg.core_end)]
            return ForwardStepResult(
                loop_logits=ref_logits,
                ref_logits=ref_logits,
                loop_router_logits=ref_list,
                ref_router_logits=ref_list,
            )

        if T == 1 and cfg.t1_lora_control:
            adapter.set_core_lora_state(active=True, p_idx=0, rem_idx=0)
            x = anchor
            ctrl_routers: Dict[int, torch.Tensor] = {}
            for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
                bank: LayerLoRABank = adapter.core_steps[step_idx].layer  # type: ignore[assignment]
                r_buf = []
                x = self.layers[lid](x, top_k=k0, lora_bank=bank, router_out=r_buf)
                ctrl_routers[lid] = r_buf[0]
            adapter.set_core_lora_state(active=False)
            h_core = x
            if cfg.loop_span == "think_only" and think_mask is not None:
                tm = think_mask.to(device=h_core.device, dtype=torch.bool).unsqueeze(-1)
                h_core = torch.where(tm, h_core, s0)
            adapter.set_coda_lora_active(True)
            h_out = h_core
            for coda_idx, lid in enumerate(range(cfg.core_end, cfg.num_hidden_layers)):
                coda_bank: Optional[LayerLoRABank] = (
                    adapter.coda[coda_idx]  # type: ignore[assignment]
                    if coda_idx < len(adapter.coda)
                    else None
                )
                h_out = self.layers[lid](h_out, top_k=cfg.num_experts_per_tok, lora_bank=coda_bank)
            adapter.set_coda_lora_active(False)
            if cfg.loop_span == "think_only" and think_mask is not None:
                tm = think_mask.to(device=h_out.device, dtype=torch.bool).unsqueeze(-1)
                h_out = torch.where(tm, h_out, h_ref)
            core_ids = range(cfg.core_start, cfg.core_end)
            return ForwardStepResult(
                loop_logits=self.project_logits(h_out),
                ref_logits=ref_logits,
                loop_router_logits=[ctrl_routers[lid] for lid in core_ids],
                ref_router_logits=[ref_routers[lid] for lid in core_ids],
            )

        # 2. Looped extra passes p = 1 .. T - 1 + coda (gradients ONLY into adapter!)
        m_prev = s0
        loop_routers_last: Dict[int, torch.Tensor] = {}
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            kp = cfg.effective_top_k(p, T)
            adapter.set_core_lora_state(active=True, p_idx=p_idx, rem_idx=rem_idx)
            x = adapter.apply_entry(anchor, m_prev, pass_idx=p, num_passes=T)

            cur_routers: Dict[int, torch.Tensor] = {}
            for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
                x = adapter.apply_mixer(step_idx, x, m_prev, pass_idx=p, num_passes=T)
                bank: LayerLoRABank = adapter.core_steps[step_idx].layer  # type: ignore[assignment]
                r_buf = []
                x = self.layers[lid](x, top_k=kp, lora_bank=bank, router_out=r_buf)
                cur_routers[lid] = r_buf[0]

            if cfg.mode == "residual_refine":
                x = adapter.apply_residual_gate(x, m_prev, pass_idx=p)
            m_prev = x
            loop_routers_last = cur_routers

        adapter.set_core_lora_state(active=False)
        h_core = m_prev
        if cfg.loop_span == "think_only" and think_mask is not None:
            tm = think_mask.to(device=h_core.device, dtype=torch.bool).unsqueeze(-1)
            h_core = torch.where(tm, h_core, s0)

        adapter.set_coda_lora_active(True)
        h_out = h_core
        for coda_idx, lid in enumerate(range(cfg.core_end, cfg.num_hidden_layers)):
            coda_bank: Optional[LayerLoRABank] = (
                adapter.coda[coda_idx]  # type: ignore[assignment]
                if coda_idx < len(adapter.coda)
                else None
            )
            h_out = self.layers[lid](h_out, top_k=cfg.num_experts_per_tok, lora_bank=coda_bank)
        adapter.set_coda_lora_active(False)

        loop_logits = self.project_logits(h_out)
        core_ids = range(cfg.core_start, cfg.core_end)
        return ForwardStepResult(
            loop_logits=loop_logits,
            ref_logits=ref_logits,
            loop_router_logits=[loop_routers_last[lid] for lid in core_ids],
            ref_router_logits=[ref_routers[lid] for lid in core_ids],
        )


def _normalize_step_result(raw: Any) -> ForwardStepResult:
    if isinstance(raw, ForwardStepResult):
        return raw
    if isinstance(raw, torch.Tensor):
        return ForwardStepResult(loop_logits=raw)
    if isinstance(raw, Mapping):
        return ForwardStepResult(
            loop_logits=raw["loop_logits"],
            ref_logits=raw.get("ref_logits"),
            loop_router_logits=raw.get("loop_router_logits"),
            ref_router_logits=raw.get("ref_router_logits"),
            route_hinge_loss=raw.get("route_hinge_loss"),
            mtp_aux=raw.get("mtp_aux"),
            extra_metrics=dict(raw.get("extra_metrics") or {}),
        )
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], torch.Tensor):
        return ForwardStepResult(loop_logits=raw[0], ref_logits=raw[1])
    if hasattr(raw, "loop_logits"):
        return ForwardStepResult(
            loop_logits=getattr(raw, "loop_logits"),
            ref_logits=getattr(raw, "ref_logits", None),
            loop_router_logits=getattr(raw, "loop_router_logits", None),
            ref_router_logits=getattr(raw, "ref_router_logits", None),
            route_hinge_loss=getattr(raw, "route_hinge_loss", None),
            mtp_aux=getattr(raw, "mtp_aux", None),
            extra_metrics=dict(getattr(raw, "extra_metrics", None) or {}),
        )
    raise TypeError(
        f"Unsupported forward step return type {type(raw).__name__}; expected ForwardStepResult, "
        f"dict, (loop_logits, ref_logits), or Tensor"
    )


def _call_with_compatible_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **accepted)


def _invoke_runner(
    *,
    adapter: FlashLoopAdapter,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    num_passes: int,
    think_mask: torch.Tensor,
    runner: Optional[Any],
    model_step_fn: Optional[Callable[..., Any]],
    h_prelude: Optional[torch.Tensor] = None,
    compute_ref_logits: Optional[bool] = None,
    compute_route_hinge: Optional[bool] = None,
) -> ForwardStepResult:
    def _dispatch(fn: Callable[..., Any]) -> Any:
        call_kw: Dict[str, Any] = {
            "num_passes": num_passes,
            "labels": labels,
            "think_mask": think_mask,
        }
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        if h_prelude is not None:
            call_kw["h_prelude"] = h_prelude
        if compute_ref_logits is not None and "compute_ref_logits" in params:
            call_kw["compute_ref_logits"] = compute_ref_logits
        if compute_route_hinge is not None and "compute_route_hinge" in params:
            call_kw["compute_route_hinge"] = compute_route_hinge
        return _call_with_compatible_kwargs(fn, adapter, input_ids, **call_kw)

    if model_step_fn is not None:
        return _normalize_step_result(_dispatch(model_step_fn))

    assert runner is not None
    if hasattr(runner, "forward_step"):
        return _normalize_step_result(_dispatch(runner.forward_step))
    if hasattr(runner, "step_forward"):
        return _normalize_step_result(_dispatch(runner.step_forward))
    if callable(runner):
        return _normalize_step_result(_dispatch(runner))
    raise TypeError(
        f"runner {type(runner).__name__} must define forward_step(...), step_forward(...), or be callable"
    )


def _trim_trailing_padding(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    h_prelude: Optional[torch.Tensor],
    eff_think_mask: torch.Tensor,
    eff_ce_mask: torch.Tensor,
    teacher_topk_ids: Optional[torch.Tensor],
    teacher_topk_logprobs: Optional[torch.Tensor],
    teacher_close_logprob: Optional[torch.Tensor],
    *,
    ignore_index: int = -100,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Losslessly trim trailing pad tokens for ``B == 1`` causal sequences.

    Trims strictly beyond every supervised label (``labels != ignore_index`` or ``ce_mask``)
    and ``last_think_pos + 2`` (exact for ``shift_logits=True``). Only trims when at least
    one supervised target exists so ``kl_anchor`` mask semantics remain bit-identical.
    """
    if input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:
        return (
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        )
    seq_len = int(input_ids.shape[1])
    if seq_len <= 2:
        return (
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        )
    active_lbl = (labels[0] != int(ignore_index)) | eff_ce_mask[0]
    nz_lbl = active_lbl.nonzero(as_tuple=False)
    if nz_lbl.numel() == 0:
        return (
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        )
    end_lbl = int(nz_lbl[-1].item()) + 1
    nz_tm = eff_think_mask[0].nonzero(as_tuple=False)
    end_tm = (int(nz_tm[-1].item()) + 2) if nz_tm.numel() > 0 else 0
    real_len = min(seq_len, max(2, end_lbl, end_tm))
    if real_len >= seq_len:
        return (
            input_ids,
            labels,
            h_prelude,
            eff_think_mask,
            eff_ce_mask,
            teacher_topk_ids,
            teacher_topk_logprobs,
            teacher_close_logprob,
        )
    return (
        input_ids[:, :real_len],
        labels[:, :real_len],
        h_prelude[:, :real_len] if h_prelude is not None else None,
        eff_think_mask[:, :real_len],
        eff_ce_mask[:, :real_len],
        teacher_topk_ids[:, :real_len] if teacher_topk_ids is not None else None,
        teacher_topk_logprobs[:, :real_len] if teacher_topk_logprobs is not None else None,
        teacher_close_logprob[:, :real_len] if teacher_close_logprob is not None else None,
    )


def _build_default_runner(
    loop_cfg: LoopConfig,
    cfg: SFTTrainConfig,
    device: torch.device,
    *,
    adapter: Optional[FlashLoopAdapter] = None,
) -> Any:
    if cfg.synthetic_smoke:
        return SyntheticLoopedTrunk(loop_cfg, seed=cfg.seed).to(device)
    try:
        from training.fnq_heal_runner import FlashLoopTrainingRunner  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Real GB10 training requires training.fnq_heal_runner.FlashLoopTrainingRunner, "
            "an explicit `runner`/`model_step_fn` callback, or `--synthetic-smoke`."
        ) from exc
    return _call_with_compatible_kwargs(
        FlashLoopTrainingRunner,
        loop_cfg,
        adapter=adapter,
        model_dir=cfg.model_dir,
        device=str(device),
        resident_exl3=cfg.resident_exl3,
        checkpoint_mode=cfg.checkpoint_mode,
        expert_chunk_size=cfg.expert_chunk_size,
    )


# =============================================================================
# 4. Optimizer Builder & Training Loop
# =============================================================================


def _build_adapter_optimizer(
    adapter: FlashLoopAdapter,
    cfg: SFTTrainConfig,
) -> torch.optim.Optimizer:
    """Create FP32 AdamW strictly over ``FlashLoopAdapter`` parameters ONLY."""
    # Ensure every adapter parameter is FP32 & trainable
    adapter.float()
    for p in adapter.parameters():
        p.requires_grad_(True)

    param_groups: List[Dict[str, Any]] = []
    if cfg.lora_lr is None or float(cfg.lora_lr) == float(cfg.lr):
        for grp in adapter.optimizer_param_groups(weight_decay=cfg.weight_decay):
            param_groups.append(
                {
                    "params": grp["params"],
                    "lr": float(cfg.lr),
                    "base_lr": float(cfg.lr),
                    "weight_decay": float(grp["weight_decay"]),
                }
            )
    else:
        buckets: Dict[Tuple[bool, bool], List[nn.Parameter]] = {
            (False, True): [],   # gate_wd
            (False, False): [],  # gate_nowd
            (True, True): [],    # lora_wd
            (True, False): [],   # lora_nowd
        }
        for name, param in adapter.named_parameters():
            if not param.requires_grad:
                continue
            is_lora = ("lora_" in name) or ("pass_delta" in name) or ("rem_delta" in name)
            use_wd = not FlashLoopAdapter.is_no_weight_decay_key(name)
            buckets[(is_lora, use_wd)].append(param)

        for (is_lora, use_wd), params in buckets.items():
            if not params:
                continue
            base_lr = float(cfg.lora_lr) if is_lora else float(cfg.lr)
            param_groups.append(
                {
                    "params": params,
                    "lr": base_lr,
                    "base_lr": base_lr,
                    "weight_decay": float(cfg.weight_decay) if use_wd else 0.0,
                }
            )

    return torch.optim.AdamW(param_groups, lr=float(cfg.lr), betas=(0.9, 0.95), eps=1e-8)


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


def _prune_metrics_file(metrics_path: Path, start_step: int) -> None:
    if not metrics_path.exists():
        return
    if start_step <= 0:
        metrics_path.write_text("", encoding="utf-8")
        return
    kept: List[str] = []
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if int(rec.get("step", -1)) < start_step:
                    kept.append(s)
            except Exception:
                continue
    metrics_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


@dataclass
class SFTTrainResult:
    """Summary returned by :func:`run_sft_training`."""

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
    loss_history: List[float]
    metrics_history: List[Dict[str, Any]]


def run_sft_training(
    cfg: SFTTrainConfig,
    *,
    adapter: Optional[FlashLoopAdapter] = None,
    dataset: Optional[Sequence[Dict[str, Any]]] = None,
    runner: Optional[Any] = None,
    model_step_fn: Optional[Callable[..., Any]] = None,
    time_fn: Optional[Callable[[], float]] = None,
    mem_available_fn: Optional[Callable[[], Optional[float]]] = None,
) -> SFTTrainResult:
    """Run the Phase 2 FP32 AdamW SFT loop over ``FlashLoopAdapter`` parameters ONLY."""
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

    # 1. Instantiate or resume FlashLoopAdapter
    start_step = 0
    resume_state: Optional[Dict[str, Any]] = None
    if cfg.resume_from:
        resume_adapter_ckpt, resume_state_ckpt = _resolve_resume_paths(cfg.resume_from)
        if adapter is None:
            ckpt_info = inspect_checkpoint(resume_adapter_ckpt)
            loaded_cfg = ckpt_info.get("config")
            if loaded_cfg is None:
                loaded_cfg = cfg.build_loop_config(tiny=cfg.synthetic_smoke)
            adapter = FlashLoopAdapter(loaded_cfg)
        load_adapter(resume_adapter_ckpt, adapter=adapter, strict=True, device="cpu")
        if resume_state_ckpt is not None:
            resume_state = torch.load(resume_state_ckpt, map_location="cpu", weights_only=False)
            start_step = int(resume_state.get("next_step", 0))
    elif adapter is None:
        if runner is not None and isinstance(getattr(runner, "adapter", None), FlashLoopAdapter):
            adapter = runner.adapter
        else:
            loop_cfg = cfg.build_loop_config(tiny=cfg.synthetic_smoke)
            adapter = FlashLoopAdapter(loop_cfg)

    loop_cfg = adapter.cfg
    adapter = adapter.to(device=device, dtype=torch.float32)
    adapter.train()

    # Resolve effective <think> / </think> IDs (matching tiny synthetic vocab cleanly)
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

    # 2. Optimizer strictly over adapter parameters ONLY (base trunk never unfrozen)
    optimizer = _build_adapter_optimizer(adapter, cfg)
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

    # 3. Dataset
    owned_prelude_ds: Optional[PreludeShardDataset] = None
    if dataset is None:
        if cfg.prelude_shard is not None:
            owned_prelude_ds = PreludeShardDataset(
                cfg.prelude_shard,
                open_id=eff_open_id,
                close_id=eff_close_id,
            )
            dataset = owned_prelude_ds
        elif cfg.data_path is not None:
            dataset = JSONLTraceDataset(
                cfg.data_path,
                max_seq_len=cfg.seq_len,
                open_id=eff_open_id,
                close_id=eff_close_id,
            )
        elif cfg.synthetic_smoke:
            syn_seq = min(int(cfg.seq_len), 32)
            dataset = SyntheticTraceDataset(
                num_samples=max(8, cfg.grad_accum * 4),
                seq_len=max(12, syn_seq),
                vocab_size=loop_cfg.vocab_size,
                open_id=eff_open_id,
                close_id=eff_close_id,
                seed=cfg.seed,
            )
        else:
            raise ValueError(
                "Provide `prelude_shard`, `data_path` (JSONL), an explicit `dataset`, or `--synthetic-smoke`"
            )
    if len(dataset) == 0:
        if owned_prelude_ds is not None:
            owned_prelude_ds.close()
        raise ValueError("Training dataset is empty")

    # 4. Runner
    if model_step_fn is None and runner is None:
        try:
            runner = _build_default_runner(loop_cfg, cfg, device, adapter=adapter)
        except Exception:
            if owned_prelude_ds is not None:
                owned_prelude_ds.close()
            raise

    def _checkpoint(next_step: int, reason: str, *, snapshot: bool = False) -> None:
        meta = {
            "step": int(next_step),
            "total_steps": int(cfg.total_steps),
            "stop_reason": reason,
            "geometry": cfg.geometry,
            "passes": list(cfg.passes),
            "kv_mode": cfg.kv_mode,
            "k_loop": cfg.k_loop,
            "lam_kl": float(cfg.lam_kl),
            "lam_stop": float(cfg.lam_stop),
            "lam_route": float(cfg.lam_route),
            "lam_mtp": float(cfg.lam_mtp),
        }
        save_adapter_atomic(adapter, adapter_path, extra_meta=meta)
        if snapshot:
            snap_path = out_dir / f"ckpt_step_{next_step:06d}.safetensors"
            save_adapter_atomic(adapter, snap_path, extra_meta=meta)
        _save_trainer_state_atomic(
            {
                "next_step": int(next_step),
                "stop_reason": reason,
                "optimizer": optimizer.state_dict(),
                "py_rng_state": py_rng.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "train_config": cfg.to_dict(),
                "adapter_path": str(adapter_path),
            },
            trainer_state_path,
        )

    _prune_metrics_file(metrics_path, start_step)

    loss_history: List[float] = []
    metrics_history: List[Dict[str, Any]] = []
    steps_run = 0
    last_step = start_step
    stop_reason = "completed"
    sample_cursor = start_step * cfg.grad_accum

    try:
        with open(metrics_path, "a", encoding="utf-8") as logf:
            for step in range(start_step, cfg.total_steps):
                # Pre-step memory & window guards
                mem_gib = mem_probe()
                if cfg.mem_floor_gib > 0.0 and mem_gib is not None and mem_gib < cfg.mem_floor_gib:
                    stop_reason = "mem_floor"
                    _checkpoint(step, stop_reason)
                    break
                elapsed_pre = clock() - window_start
                if cfg.max_window_minutes is not None and elapsed_pre >= cfg.max_window_minutes * 60.0:
                    stop_reason = "window_timeout"
                    _checkpoint(step, stop_reason)
                    break

                step_t0 = clock()
                optimizer.zero_grad(set_to_none=True)

                sampled_passes: List[int] = []
                acc_total = 0.0
                acc_ce = 0.0
                acc_kl = 0.0
                acc_stop = 0.0
                acc_route = 0.0
                acc_mtp = 0.0
                acc_ce_toks = 0.0
                acc_think_toks = 0.0
                seq_lens_step: List[int] = []
                jaccard_vals: List[float] = []
                prelude_skipped_flags: List[bool] = []

                for _micro in range(cfg.grad_accum):
                    sample = dataset[sample_cursor % len(dataset)]
                    sample_cursor += 1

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

                    raw_h_prelude = sample.get("h_prelude")
                    h_prelude: Optional[torch.Tensor] = None
                    if raw_h_prelude is not None:
                        hp = (
                            raw_h_prelude
                            if isinstance(raw_h_prelude, torch.Tensor)
                            else torch.as_tensor(raw_h_prelude)
                        )
                        if hp.ndim == 2:
                            hp = hp.unsqueeze(0)
                        h_prelude = hp.to(device=device)

                    raw_tk_ids = sample.get("teacher_topk_ids")
                    raw_tk_lp = sample.get("teacher_topk_logprobs")
                    teacher_topk_ids: Optional[torch.Tensor] = None
                    teacher_topk_logprobs: Optional[torch.Tensor] = None
                    if raw_tk_ids is not None and raw_tk_lp is not None:
                        tki = (
                            raw_tk_ids
                            if isinstance(raw_tk_ids, torch.Tensor)
                            else torch.as_tensor(raw_tk_ids)
                        )
                        tkl = (
                            raw_tk_lp
                            if isinstance(raw_tk_lp, torch.Tensor)
                            else torch.as_tensor(raw_tk_lp)
                        )
                        if tki.ndim == 2:
                            tki = tki.unsqueeze(0)
                        if tkl.ndim == 2:
                            tkl = tkl.unsqueeze(0)
                        teacher_topk_ids = tki.to(device=device, dtype=torch.int64)
                        teacher_topk_logprobs = tkl.to(device=device, dtype=torch.float32)

                    raw_close_lp = sample.get("teacher_close_logprob")
                    teacher_close_logprob: Optional[torch.Tensor] = None
                    if raw_close_lp is not None:
                        clp = (
                            raw_close_lp
                            if isinstance(raw_close_lp, torch.Tensor)
                            else torch.as_tensor(raw_close_lp)
                        )
                        if clp.ndim == 1:
                            clp = clp.unsqueeze(0)
                        teacher_close_logprob = clp.to(device=device, dtype=torch.float32)

                    effort = sample.get("effort")
                    raw_think_mask = sample.get("think_mask")
                    raw_ce_mask = sample.get("ce_mask")
                    if raw_think_mask is not None and raw_ce_mask is not None:
                        tm_t = (
                            raw_think_mask
                            if isinstance(raw_think_mask, torch.Tensor)
                            else torch.as_tensor(raw_think_mask)
                        )
                        cm_t = (
                            raw_ce_mask
                            if isinstance(raw_ce_mask, torch.Tensor)
                            else torch.as_tensor(raw_ce_mask)
                        )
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
                            open_id=eff_open_id,
                            close_id=eff_close_id,
                            xhigh_min_think=cfg.xhigh_min_think,
                        )
                        if raw_think_mask is not None:
                            tm_t = (
                                raw_think_mask
                                if isinstance(raw_think_mask, torch.Tensor)
                                else torch.as_tensor(raw_think_mask)
                            )
                            if tm_t.ndim == 1:
                                tm_t = tm_t.unsqueeze(0)
                            eff_think_mask = tm_t.to(device=device, dtype=torch.bool)
                        else:
                            eff_think_mask = masks.think_mask
                        if raw_ce_mask is not None:
                            cm_t = (
                                raw_ce_mask
                                if isinstance(raw_ce_mask, torch.Tensor)
                                else torch.as_tensor(raw_ce_mask)
                            )
                            if cm_t.ndim == 1:
                                cm_t = cm_t.unsqueeze(0)
                            eff_ce_mask = cm_t.to(device=device, dtype=torch.bool)
                        else:
                            eff_ce_mask = masks.ce_mask

                    if cfg.unpad_sequences:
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
                    seq_lens_step.append(int(input_ids.shape[1]))

                    T = py_rng.choice(cfg.passes) if len(cfg.passes) > 1 else cfg.passes[0]
                    sampled_passes.append(int(T))

                    need_ref_logits = (
                        cfg.lam_kl > 0.0
                        and (teacher_topk_ids is None or teacher_topk_logprobs is None)
                    ) or (cfg.lam_stop > 0.0 and teacher_close_logprob is None)

                    fwd = _invoke_runner(
                        adapter=adapter,
                        input_ids=input_ids,
                        labels=labels,
                        num_passes=T,
                        think_mask=eff_think_mask,
                        h_prelude=h_prelude,
                        compute_ref_logits=need_ref_logits,
                        compute_route_hinge=(cfg.lam_route > 0.0),
                        runner=runner,
                        model_step_fn=model_step_fn,
                    )

                    route_loss_override: Optional[torch.Tensor] = fwd.route_hinge_loss
                    route_loss: Optional[torch.Tensor] = None
                    if (
                        route_loss_override is None
                        and fwd.loop_router_logits is not None
                        and fwd.ref_router_logits is not None
                    ):
                        top_k_eff = loop_cfg.effective_top_k(max(1, T - 1), T)
                        if cfg.lam_route > 0.0:
                            route_loss = compute_route_margin_hinge(
                                fwd.loop_router_logits,
                                fwd.ref_router_logits,
                                top_k=top_k_eff,
                                margin=cfg.route_margin,
                            )

                    if (
                        "expert_jaccard" in fwd.extra_metrics
                        and fwd.extra_metrics["expert_jaccard"] is not None
                    ):
                        jaccard_vals.append(float(fwd.extra_metrics["expert_jaccard"]))
                    elif (
                        fwd.loop_router_logits is not None
                        and fwd.ref_router_logits is not None
                    ):
                        top_k_eff = loop_cfg.effective_top_k(max(1, T - 1), T)
                        jaccard_vals.append(
                            compute_expert_jaccard(
                                fwd.loop_router_logits,
                                fwd.ref_router_logits,
                                top_k=top_k_eff,
                            )
                        )

                    if "prelude_skipped" in fwd.extra_metrics:
                        prelude_skipped_flags.append(bool(fwd.extra_metrics["prelude_skipped"]))
                    else:
                        prelude_skipped_flags.append(h_prelude is not None)

                    eff_kl_mask: Optional[torch.Tensor] = None
                    if cfg.kl_visible_only:
                        # Anchor KL strictly on post-</think> visible answer & tool-call tokens:
                        # shift-aligned because compute_sft_step_loss takes pred_kl_mask = kl_mask[:, :-1]
                        # matching tgt_labels = labels[:, 1:] and pred_think_mask = think_mask[:, :-1].
                        vis_next = torch.zeros_like(eff_think_mask, dtype=torch.bool)
                        if labels.shape[1] > 1:
                            vis_next[:, :-1] = (labels[:, 1:] != -100) & (~eff_think_mask[:, :-1])
                        eff_kl_mask = vis_next

                    loss_out: SFTLossOutput = compute_sft_step_loss(
                        fwd.loop_logits,
                        labels,
                        ref_logits=fwd.ref_logits,
                        teacher_topk_ids=teacher_topk_ids,
                        teacher_topk_logprobs=teacher_topk_logprobs,
                        ref_close_logprob=teacher_close_logprob,
                        input_ids=input_ids,
                        think_mask=eff_think_mask,
                        ce_mask=eff_ce_mask,
                        kl_mask=eff_kl_mask,
                        effort_bucket=effort,
                        lam_kl=cfg.lam_kl,
                        lam_stop=cfg.lam_stop,
                        lam_route=cfg.lam_route,
                        lam_mtp=cfg.lam_mtp,
                        route_hinge=route_loss,
                        route_hinge_override=route_loss_override,
                        mtp_aux=fwd.mtp_aux,
                        close_id=eff_close_id,
                        open_id=eff_open_id,
                        xhigh_min_think=cfg.xhigh_min_think,
                        kl_temperature=cfg.kl_temperature,
                        stop_mode=cfg.stop_mode,
                        shift_logits=True,
                        close_token_weight=cfg.close_token_weight,
                        stop_guard_exclude_target_close=cfg.stop_guard_exclude_target_close,
                    )

                    scaled_loss = loss_out.total / float(cfg.grad_accum)
                    if not bool(torch.isfinite(scaled_loss).all().item()):
                        raise FloatingPointError(
                            f"Non-finite loss encountered at step {step}: {loss_out.metrics_dict}"
                        )
                    if scaled_loss.requires_grad:
                        scaled_loss.backward()

                    m = loss_out.metrics_dict
                    if device.type == "cuda" and int(input_ids.shape[1]) > 1024:
                        del fwd, loss_out, scaled_loss
                        torch.cuda.empty_cache()
                    inv_acc = 1.0 / float(cfg.grad_accum)
                    acc_total += m["loss_total"] * inv_acc
                    acc_ce += m["ce_loss"] * inv_acc
                    acc_kl += m["kl_anchor"] * inv_acc
                    acc_stop += m["think_stop_loss"] * inv_acc
                    acc_route += m["route_hinge"] * inv_acc
                    acc_mtp += m["mtp_aux"] * inv_acc
                    acc_ce_toks += m["ce_tokens"]
                    acc_think_toks += m["think_tokens"]

                # Gradient clipping & LR schedule
                if cfg.grad_clip > 0.0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=float(cfg.grad_clip)).item()
                    )
                else:
                    sq = sum(
                        float(p.grad.detach().float().pow(2).sum().item())
                        for p in adapter.parameters()
                        if p.grad is not None
                    )
                    grad_norm = math.sqrt(sq)

                if not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite grad_norm ({grad_norm}) at step {step}")

                lr_scale = compute_lr_scale(step, cfg.total_steps, cfg.warmup_steps, cfg.min_lr_ratio)
                for grp in optimizer.param_groups:
                    grp["lr"] = float(grp["base_lr"]) * lr_scale

                optimizer.step()

                if device.type == "cuda":
                    _pre_mem = mem_probe()
                    if _pre_mem is not None and _pre_mem < max(cfg.mem_floor_gib + 4.0, 12.0):
                        torch.cuda.empty_cache()

                step_s = max(0.0, clock() - step_t0)
                elapsed_post = max(0.0, clock() - window_start)
                post_mem_gib = mem_probe()

                last_step = step + 1
                steps_run += 1

                rec: Dict[str, Any] = {
                    "step": int(step),
                    "global_step": int(last_step),
                    "passes": sampled_passes,
                    "loss_total": float(acc_total),
                    "ce_loss": float(acc_ce),
                    "kl_anchor": float(acc_kl),
                    "think_stop_loss": float(acc_stop),
                    "route_hinge": float(acc_route),
                    "mtp_aux": float(acc_mtp),
                    "expert_jaccard": (
                        float(sum(jaccard_vals) / len(jaccard_vals)) if jaccard_vals else None
                    ),
                    "prelude_skipped": (
                        bool(all(prelude_skipped_flags)) if prelude_skipped_flags else False
                    ),
                    "grad_norm": float(grad_norm),
                    "lr": float(cfg.lr * lr_scale),
                    "lr_scale": float(lr_scale),
                    "ce_tokens": int(acc_ce_toks),
                    "think_tokens": int(acc_think_toks),
                    "mean_seq_len": (
                        float(sum(seq_lens_step) / len(seq_lens_step)) if seq_lens_step else 0.0
                    ),
                    "mem_available_gib": post_mem_gib,
                    "step_s": float(step_s),
                    "elapsed_s": float(elapsed_post),
                }
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                loss_history.append(float(acc_total))
                metrics_history.append(rec)

                # Periodic checkpoint
                if cfg.ckpt_every > 0 and (last_step % cfg.ckpt_every == 0) and last_step < cfg.total_steps:
                    _checkpoint(last_step, "periodic", snapshot=True)

                # Post-step memory & window guards (before launching the next step)
                if last_step < cfg.total_steps:
                    if (
                        cfg.mem_floor_gib > 0.0
                        and post_mem_gib is not None
                        and post_mem_gib < cfg.mem_floor_gib
                    ):
                        stop_reason = "mem_floor"
                        _checkpoint(last_step, stop_reason)
                        break
                    if (
                        cfg.max_window_minutes is not None
                        and elapsed_post >= cfg.max_window_minutes * 60.0
                    ):
                        stop_reason = "window_timeout"
                        _checkpoint(last_step, stop_reason)
                        break

        completed = stop_reason == "completed"
        if completed:
            _checkpoint(last_step, "completed")
    finally:
        if owned_prelude_ds is not None:
            owned_prelude_ds.close()

    return SFTTrainResult(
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
        loss_history=loss_history,
        metrics_history=metrics_history,
    )


# =============================================================================
# 5. CLI Entrypoint
# =============================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 2 $0 local GB10 SFT trainer for Looped Qwen3.8-Flash-Next"
    )
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a zero-dependency CPU smoke loop with a frozen tiny synthetic Flash-Next trunk",
    )
    ap.add_argument(
        "--geometry",
        default="G0",
        choices=sorted(GEOMETRY_DOCKET.keys()),
        help="Core Geometry Docket preset (G0..G3)",
    )
    ap.add_argument(
        "--passes",
        default="2,3",
        help="Comma-separated recurrent pass curriculum (e.g. '2,3' or '3')",
    )
    ap.add_argument(
        "--kv-mode",
        default="full_pass",
        choices=list(VALID_KV_MODES),
        help="KV cache layout mode ('full_pass' or 'shared_prefix' for R1)",
    )
    ap.add_argument(
        "--loop-span",
        default="all",
        choices=list(VALID_LOOP_SPANS),
        help="Loop span ('all' or 'think_only' for R1)",
    )
    ap.add_argument(
        "--k-loop",
        type=int,
        default=None,
        help="Reduced MoE top-k on loop passes p>=1 (R2; T=1 and pass 0 always full)",
    )
    ap.add_argument(
        "--mode",
        default="gated_workspace",
        choices=list(VALID_MODES),
        help="Recurrent entry mode",
    )
    ap.add_argument(
        "--no-shared-expert-lora",
        dest="lora_shared_expert",
        action="store_false",
        default=True,
        help="Omit mlp.shared_expert.* LoRAs for 100%% exact train/serving parity with fused EXL3 MoE (RT-04)",
    )
    ap.add_argument(
        "--shared-expert-lora-mode",
        default="swiglu",
        choices=("swiglu", "linear_bypass", "down_only"),
        help="Shared-expert LoRA parameterization: 'linear_bypass' uses exact O(Delta) train/serving parity residual LoRA (P0.3)",
    )
    ap.add_argument(
        "--t1-lora-control",
        action="store_true",
        default=False,
        help="Opt-in Reviewer-2 matched-param T=1 think-gated LoRA control (RT-06; forces passes=1)",
    )
    ap.add_argument("--steps", type=int, default=None, help="Total optimizer steps")
    ap.add_argument("--warmup-steps", type=int, default=None, help="Linear LR warmup steps")
    ap.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation micro-batches")
    ap.add_argument("--lr", type=float, default=None, help="Peak learning rate")
    ap.add_argument("--lora-lr", type=float, default=None, help="Optional separate LR for LoRA params")
    ap.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay on 2D matrices")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient L2 clip norm")
    ap.add_argument("--lam-kl", type=float, default=0.1, help="Anchor KL(p_ref || p_loop) weight")
    ap.add_argument(
        "--lam-stop",
        type=float,
        default=0.25,
        help="One-sided </think> stopping-token KL guard weight (independent of lam-kl)",
    )
    ap.add_argument(
        "--lam-route",
        type=float,
        default=0.05,
        help="DREAM-MoE / HEAL routing margin hinge weight",
    )
    ap.add_argument("--lam-mtp", type=float, default=0.0, help="Optional joint MTP auxiliary weight")
    ap.add_argument(
        "--xhigh-min-think",
        type=int,
        default=2048,
        help="Minimum BPE <think> token count before allowing CE on </think> for xhigh traces",
    )
    ap.add_argument(
        "--max-window-minutes",
        type=float,
        default=None,
        help="Gracefully checkpoint & exit 0 before a GB10 ops/gpu_window.sh window expires",
    )
    ap.add_argument(
        "--mem-floor-gib",
        type=float,
        default=None,
        help="Checkpoint & pause if /proc/meminfo MemAvailable falls below this GiB floor",
    )
    ap.add_argument("--ckpt-every", type=int, default=50, help="Periodic checkpoint interval in steps")
    ap.add_argument("--data", default=None, help="Path to pre-tokenized JSONL trace dataset")
    ap.add_argument(
        "--prelude-shard",
        default=None,
        help="Path to pre-captured PreludeCacheShard (.safetensors or directory) to skip L0..15/PLE/T=1 ref",
    )
    ap.add_argument("--model-dir", default=None, help="Path to frozen EXL3 model pack (for GB10 runner)")
    ap.add_argument(
        "--resident-exl3",
        dest="resident_exl3",
        action="store_true",
        default=True,
        help="Keep L_core..47 EXL3 weights RAM/VRAM-resident via ResidentEXL3Pack (zero NVMe reads/step; default)",
    )
    ap.add_argument(
        "--stream-exl3",
        dest="resident_exl3",
        action="store_false",
        help="Stream EXL3 weights per-layer via fnqcalib.exl3.Pack instead of ResidentEXL3Pack",
    )
    ap.add_argument(
        "--checkpoint-mode",
        default="auto",
        choices=("auto", "none", "gdn", "layer"),
        help="Activation checkpointing policy ('auto': none <=1024 / gdn >1024, 'none', 'gdn', 'layer')",
    )
    ap.add_argument(
        "--expert-chunk-size",
        type=int,
        default=None,
        help="Active experts per batched dequant/grouped-GEMM chunk (default: 512 on CUDA, 64 on CPU)",
    )
    ap.add_argument(
        "--no-unpad",
        dest="unpad_sequences",
        action="store_false",
        default=True,
        help="Disable lossless trailing-pad trimming for B=1 sequences",
    )
    ap.add_argument(
        "--kl-visible-only",
        action="store_true",
        default=False,
        help="Restrict anchor KL strictly to post-</think> visible answer & tool-call tokens",
    )
    ap.add_argument(
        "--close-token-weight",
        type=float,
        default=1.0,
        help="CE weight multiplier on target </think> boundary tokens (default: 1.0)",
    )
    ap.add_argument(
        "--stop-guard-exclude-target-close",
        action="store_true",
        default=False,
        help="Exclude the ground-truth </think> target position from one-sided stop-guard suppression",
    )
    ap.add_argument("--seq-len", type=int, default=None, help="Maximum sequence length")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--device", default=None, help="Target device ('cpu' or 'cuda')")
    ap.add_argument("--out-dir", default="runs/sft_gb10", help="Output directory for checkpoints & telemetry")
    ap.add_argument("--resume", default=None, help="Resume from checkpoint directory or .safetensors path")
    return ap


def config_from_args(args: argparse.Namespace) -> SFTTrainConfig:
    smoke = bool(args.synthetic_smoke)
    return SFTTrainConfig(
        geometry=args.geometry,
        passes=_parse_passes(args.passes),
        kv_mode=args.kv_mode,
        loop_span=args.loop_span,
        k_loop=args.k_loop,
        mode=args.mode,
        lora_shared_expert=bool(args.lora_shared_expert),
        shared_expert_lora_mode=str(args.shared_expert_lora_mode),
        t1_lora_control=bool(args.t1_lora_control),
        lr=(1e-3 if smoke else 1e-4) if args.lr is None else float(args.lr),
        lora_lr=args.lora_lr,
        weight_decay=float(args.weight_decay),
        grad_clip=float(args.grad_clip),
        warmup_steps=(1 if smoke else 20) if args.warmup_steps is None else int(args.warmup_steps),
        total_steps=(3 if smoke else 500) if args.steps is None else int(args.steps),
        grad_accum=(1 if smoke else 4) if args.grad_accum is None else int(args.grad_accum),
        lam_kl=float(args.lam_kl),
        lam_stop=float(args.lam_stop),
        lam_route=float(args.lam_route),
        lam_mtp=float(args.lam_mtp),
        kl_visible_only=bool(args.kl_visible_only),
        close_token_weight=float(args.close_token_weight),
        stop_guard_exclude_target_close=bool(args.stop_guard_exclude_target_close),
        xhigh_min_think=int(args.xhigh_min_think),
        max_window_minutes=args.max_window_minutes,
        mem_floor_gib=(0.0 if smoke else 8.0) if args.mem_floor_gib is None else float(args.mem_floor_gib),
        ckpt_every=int(args.ckpt_every),
        resume_from=args.resume,
        out_dir=args.out_dir,
        data_path=args.data,
        prelude_shard=args.prelude_shard,
        model_dir=args.model_dir,
        resident_exl3=bool(args.resident_exl3),
        checkpoint_mode=str(args.checkpoint_mode),
        expert_chunk_size=args.expert_chunk_size,
        unpad_sequences=bool(args.unpad_sequences),
        seq_len=(24 if smoke else 2048) if args.seq_len is None else int(args.seq_len),
        seed=int(args.seed),
        synthetic_smoke=smoke,
        device=("cpu" if smoke else args.device) if args.device is None else args.device,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    res = run_sft_training(cfg)
    summary = {
        "out_dir": str(res.out_dir),
        "adapter_path": str(res.adapter_path),
        "metrics_path": str(res.metrics_path),
        "start_step": res.start_step,
        "last_step": res.last_step,
        "steps_run": res.steps_run,
        "completed": res.completed,
        "stop_reason": res.stop_reason,
    }
    print(json.dumps(summary), flush=True)
    return int(res.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ForwardStepResult",
    "JSONLTraceDataset",
    "PreludeShardDataset",
    "SFTTrainConfig",
    "SFTTrainResult",
    "SyntheticLoopedTrunk",
    "SyntheticTraceDataset",
    "build_arg_parser",
    "compute_lr_scale",
    "config_from_args",
    "main",
    "read_mem_available_gib",
    "run_sft_training",
    "save_adapter_atomic",
]
