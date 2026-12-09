"""Example 4-stream hybrid MoE special token IDs (kept outside the model-agnostic ``flash_loop`` core).

``flash_loop`` / ``backends`` / ``kernels`` are 100% model-agnostic and resolve reasoning /
special tokens dynamically via ``flash_loop.guards.SpecialTokenProfile.from_tokenizer_json(...)``.
This module holds a reference token-ID profile used by training scripts and regression tests.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from flash_loop.config import ArchProfile, geometry_docket_for_arch
from flash_loop.guards import ReasoningTagProfile, SpecialTokenProfile

ENDOFTEXT_ID: int = 248044
IM_START_ID: int = 248045
IM_END_ID: int = 248046
TOOL_OPEN_ID: int = 248058
TOOL_CLOSE_ID: int = 248059
THINK_OPEN_ID: int = 248068
THINK_CLOSE_ID: int = 248069
EOS_IDS: Tuple[int, ...] = (IM_END_ID, ENDOFTEXT_ID)

NEWLINE_ID: int = 198
DOUBLE_NEWLINE_ID: int = 271
PERIOD_ID: int = 13
BOUNDARY_IDS: frozenset[int] = frozenset((NEWLINE_ID, DOUBLE_NEWLINE_ID, PERIOD_ID))
DEFAULT_FENCE_IDS: frozenset[int] = frozenset((71093, 52451))

QWEN38_SPECIAL_TOKEN_PROFILE: SpecialTokenProfile = SpecialTokenProfile(
    open_id=THINK_OPEN_ID,
    close_id=THINK_CLOSE_ID,
    eos_ids=EOS_IDS,
    tool_open_id=TOOL_OPEN_ID,
    tool_close_id=TOOL_CLOSE_ID,
    newline_id=NEWLINE_ID,
    double_newline_id=DOUBLE_NEWLINE_ID,
    period_id=PERIOD_ID,
    fence_ids=DEFAULT_FENCE_IDS,
    tags=ReasoningTagProfile.xml_default(),
)

QWEN38_ARCH_PROFILE: ArchProfile = ArchProfile(
    arch_name="qwen38_flash_next",
    adapter_spec="hybrid_gated_attn",
    hidden_size=2560,
    hc_count=4,
    num_hidden_layers=48,
    full_attention_interval=4,
    num_attention_heads=24,
    num_key_value_heads=2,
    head_dim=256,
    intermediate_size=0,
    attn_q_gate_multiplier=2,
    linear_num_key_heads=16,
    linear_num_value_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    num_experts=512,
    num_experts_per_tok=10,
    moe_intermediate_size=640,
    shared_expert_intermediate_size=640,
    ple_layer_ids=(2,),
    rms_norm_eps=1e-6,
    vocab_size=248320,
    layer_types=tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(48)),
)

QWEN38_GEOMETRY_DOCKET: Dict[str, Dict[str, Any]] = geometry_docket_for_arch(
    QWEN38_ARCH_PROFILE.num_hidden_layers,
    full_attention_interval=QWEN38_ARCH_PROFILE.full_attention_interval,
)

__all__ = [
    "BOUNDARY_IDS",
    "DEFAULT_FENCE_IDS",
    "DOUBLE_NEWLINE_ID",
    "ENDOFTEXT_ID",
    "EOS_IDS",
    "IM_END_ID",
    "IM_START_ID",
    "NEWLINE_ID",
    "PERIOD_ID",
    "QWEN38_ARCH_PROFILE",
    "QWEN38_GEOMETRY_DOCKET",
    "QWEN38_SPECIAL_TOKEN_PROFILE",
    "THINK_CLOSE_ID",
    "THINK_OPEN_ID",
    "TOOL_CLOSE_ID",
    "TOOL_OPEN_ID",
]
