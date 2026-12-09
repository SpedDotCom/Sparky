"""Local SFT and RLVR training package for SparkFold recurrent-depth adapters.

Uses PEP 562 lazy attribute loading so importing ``training`` does not eagerly pull in
heavy optional runtime/backend modules until accessed.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_SUBMODULES = ("losses", "train_sft_gb10")

_EXPORTS: Dict[str, Tuple[str, str]] = {
    # losses
    "DEFAULT_EFFORT_THRESHOLDS": (".losses", "DEFAULT_EFFORT_THRESHOLDS"),
    "EffortBucket": (".losses", "EffortBucket"),
    "EffortThresholds": (".losses", "EffortThresholds"),
    "LossMasks": (".losses", "LossMasks"),
    "SFTLossOutput": (".losses", "SFTLossOutput"),
    "bucket_reasoning_effort": (".losses", "bucket_reasoning_effort"),
    "build_loss_masks": (".losses", "build_loss_masks"),
    "compute_anchor_kl_loss": (".losses", "compute_anchor_kl_loss"),
    "compute_expert_jaccard": (".losses", "compute_expert_jaccard"),
    "compute_route_margin_hinge": (".losses", "compute_route_margin_hinge"),
    "compute_sft_step_loss": (".losses", "compute_sft_step_loss"),
    "compute_think_stop_kl_loss": (".losses", "compute_think_stop_kl_loss"),
    "count_think_interior_tokens": (".losses", "count_think_interior_tokens"),
    # train_sft_gb10
    "ForwardStepResult": (".train_sft_gb10", "ForwardStepResult"),
    "JSONLTraceDataset": (".train_sft_gb10", "JSONLTraceDataset"),
    "SFTTrainConfig": (".train_sft_gb10", "SFTTrainConfig"),
    "SFTTrainResult": (".train_sft_gb10", "SFTTrainResult"),
    "SyntheticLoopedTrunk": (".train_sft_gb10", "SyntheticLoopedTrunk"),
    "SyntheticTraceDataset": (".train_sft_gb10", "SyntheticTraceDataset"),
    "compute_lr_scale": (".train_sft_gb10", "compute_lr_scale"),
    "read_mem_available_gib": (".train_sft_gb10", "read_mem_available_gib"),
    "run_sft_training": (".train_sft_gb10", "run_sft_training"),
    "save_adapter_atomic": (".train_sft_gb10", "save_adapter_atomic"),
}

__all__ = list(_SUBMODULES) + list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    target = _EXPORTS.get(name)
    if target is not None:
        mod_path, attr = target
        mod = importlib.import_module(mod_path, __name__)
        val = getattr(mod, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals().keys()) | set(__all__))
