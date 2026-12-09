"""Model-agnostic configuration, HuggingFace ``ArchProfile``, and pluggable ``ModelAdapterSpec``."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable


# Proportional Geometry Docket ratios (depth-agnostic; dynamically snapped via ``geometry_docket_for_arch``)
GEOMETRY_RATIOS: Dict[str, Dict[str, Any]] = {
    "G0": {
        "start_frac": 1.0 / 3.0,
        "end_frac": 7.0 / 12.0,
        "coda_frac": 1.0 / 6.0,
        "description": "Primary (25.0% depth core starting at 1/3 depth, 1/6-depth coda LoRA)",
    },
    "G1": {
        "start_frac": 1.0 / 3.0,
        "end_frac": 2.0 / 3.0,
        "coda_frac": 1.0 / 6.0,
        "description": "Reference (33.3% depth core starting at 1/3 depth, 1/6-depth coda LoRA)",
    },
    "G2": {
        "start_frac": 5.0 / 12.0,
        "end_frac": 2.0 / 3.0,
        "coda_frac": 1.0 / 6.0,
        "description": "Deep-Prelude (25.0% depth core starting at 5/12 depth, 1/6-depth coda LoRA)",
    },
    "G3": {
        "start_frac": 5.0 / 12.0,
        "end_frac": 7.0 / 12.0,
        "coda_frac": 1.0 / 6.0,
        "description": "Micro-Core (16.7% depth core starting at 5/12 depth, high-T challenger)",
    },
}

# Orthogonal Radical Mechanism Docket presets (composable with any geometry G0..G3).
RADICAL_DOCKET: Dict[str, Dict[str, Any]] = {
    "R1": {
        "kv_mode": "shared_prefix",
        "loop_span": "think_only",
    },
    "R2": {
        "k_loop": 4,
    },
    "R3": {
        "exit_tau": 0.25,
        "loopcd_beta": 0.10,
    },
}

VALID_MODES = ("gated_workspace", "anchor_reset", "residual_refine")
VALID_LORA_TARGETS = ("routing_and_out", "out_only")
VALID_SHARED_EXPERT_LORA_MODES = ("swiglu", "linear_bypass", "down_only")
VALID_KV_MODES = ("full_pass", "shared_prefix")
VALID_LOOP_SPANS = ("all", "think_only")
VALID_LOOPCD_REFS = ("prev", "first")
LINEAR_LAYER_TYPES = frozenset({"linear_attention", "linear", "mamba", "gdn", "ssm"})
FULL_ATTENTION_LAYER_TYPES = frozenset({"full_attention", "attention", "global_attention"})


def _normalize_layer_type(raw: str) -> str:
    s = str(raw).strip().lower()
    if s in ("linear", "linear_attention", "gdn"):
        return "linear_attention"
    if s in ("attention", "full_attention", "global_attention"):
        return "full_attention"
    if s in ("sliding", "sliding_attention", "local_attention", "swa"):
        return "sliding_attention"
    return s


def _is_periodic_layer_pattern(layer_types: Sequence[str], interval: int) -> bool:
    if interval <= 1 or len(layer_types) < interval:
        return False
    first_block = tuple(layer_types[:interval])
    if len(set(first_block)) <= 1:
        return False
    for i, lt in enumerate(layer_types):
        if lt != first_block[i % interval]:
            return False
    return True


def _snap_boundary(raw: float, step: int, lo: int, hi: int) -> int:
    s = max(1, int(step))
    snapped = int(round(raw / s)) * s
    snapped = max(lo, min(hi, snapped))
    if snapped % s != 0:
        snapped = ((snapped + s - 1) // s) * s
        if snapped > hi:
            snapped = (hi // s) * s
    return max(lo, min(hi, snapped))


def geometry_docket_for_arch(
    num_hidden_layers: int,
    *,
    full_attention_interval: int = 1,
    ple_layer_ids: Sequence[int] = (),
    align_step: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Compute depth-proportional G0..G3 geometry presets for any model depth & block cadence."""
    n_layers = int(num_hidden_layers)
    if n_layers < 3:
        raise ValueError(f"num_hidden_layers must be >= 3 to partition prelude/core/coda, got {n_layers}")
    step = max(1, int(align_step if align_step is not None else full_attention_interval))
    # 1-indexed PLE layers: early PLE layers bound core_start below, late PLE layers bound core_end above.
    early_ple = [int(pid) for pid in ple_layer_ids if (int(pid) - 1) < (n_layers // 2)]
    late_ple = [int(pid) - 1 for pid in ple_layer_ids if (int(pid) - 1) >= (n_layers // 2)]
    min_start = max(1, *early_ple) if early_ple else 1
    if min_start % step != 0:
        min_start = ((min_start + step - 1) // step) * step
    max_end_cap = min(n_layers - 1, *late_ple) if late_ple else (n_layers - 1)

    docket: Dict[str, Dict[str, Any]] = {}
    for gid, spec in GEOMETRY_RATIOS.items():
        max_end = (max_end_cap // step) * step if step > 1 else max_end_cap
        if max_end <= min_start:
            max_end = max_end_cap
            eff_step = 1
        else:
            eff_step = step

        cs = _snap_boundary(n_layers * float(spec["start_frac"]), eff_step, min_start, max(min_start, max_end - eff_step))
        ce = _snap_boundary(n_layers * float(spec["end_frac"]), eff_step, cs + eff_step, max_end)
        if ce <= cs:
            ce = min(n_layers - 1, cs + eff_step)
        coda_avail = max(0, n_layers - ce)
        coda_lora = min(coda_avail, max(1, int(round(n_layers * float(spec["coda_frac"]))))) if coda_avail > 0 else 0
        docket[gid] = {
            "core_start": cs,
            "core_end": ce,
            "coda_lora_layers": coda_lora,
            "description": spec["description"],
        }
    return docket


# =============================================================================
# Pluggable ModelAdapterSpec Registry
# =============================================================================


@runtime_checkable
class ModelAdapterSpec(Protocol):
    """Pluggable projection layout specification mapping a layer index to ``{proj_path: (in, out)}``."""

    name: str

    def projection_dims(self, cfg: "LoopConfig", layer_idx: int) -> Dict[str, Tuple[int, int]]: ...


class StandardTransformerAdapterSpec:
    """Standard decoder-only Transformer layout (dense MLP or MoE; full or sliding attention).

    Covers Apache-2.0 / clean-room standard-residual (``hc_count=1``) models including
    Gemma 4, gpt-oss, Llama-family, and dense/MoE hybrid models.
    """

    name: str = "standard"

    def projection_dims(self, cfg: "LoopConfig", layer_idx: int) -> Dict[str, Tuple[int, int]]:
        d = cfg.hidden_size
        dims: Dict[str, Tuple[int, int]] = {}
        if cfg.layer_is_linear(layer_idx):
            qkv_out = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + (
                cfg.linear_num_value_heads * cfg.linear_value_head_dim
            )
            val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            if val_dim > 0:
                if cfg.lora_targets == "routing_and_out":
                    dims["linear_attn.in_proj_qkv"] = (d, qkv_out)
                    dims["linear_attn.in_proj_z"] = (d, val_dim)
                    dims["linear_attn.in_proj_b"] = (d, cfg.linear_num_value_heads)
                    dims["linear_attn.in_proj_a"] = (d, cfg.linear_num_value_heads)
                dims["linear_attn.out_proj"] = (val_dim, d)
        else:
            q_mult = max(1, int(cfg.attn_q_gate_multiplier))
            q_out = q_mult * cfg.num_attention_heads * cfg.head_dim
            kv_out = cfg.num_key_value_heads * cfg.head_dim
            o_in = cfg.num_attention_heads * cfg.head_dim
            if cfg.lora_targets == "routing_and_out":
                dims["self_attn.q_proj"] = (d, q_out)
                dims["self_attn.k_proj"] = (d, kv_out)
                dims["self_attn.v_proj"] = (d, kv_out)
            dims["self_attn.o_proj"] = (o_in, d)

        if cfg.num_experts > 0:
            if cfg.lora_shared_expert and cfg.shared_expert_intermediate_size > 0:
                se_inter = cfg.shared_expert_intermediate_size
                if cfg.shared_expert_lora_mode == "linear_bypass":
                    dims["mlp.shared_expert.residual"] = (d, d)
                elif cfg.shared_expert_lora_mode == "down_only":
                    dims["mlp.shared_expert.down_proj"] = (se_inter, d)
                else:
                    if cfg.lora_targets == "routing_and_out":
                        dims["mlp.shared_expert.gate_proj"] = (d, se_inter)
                        dims["mlp.shared_expert.up_proj"] = (d, se_inter)
                    dims["mlp.shared_expert.down_proj"] = (se_inter, d)
            if cfg.lora_moe_router and cfg.lora_targets == "routing_and_out" and cfg.router_lora_rank > 0:
                dims["mlp.gate"] = (d, cfg.num_experts)
        elif cfg.lora_mlp and cfg.intermediate_size > 0:
            inter = cfg.intermediate_size
            if cfg.lora_targets == "routing_and_out":
                dims["mlp.gate_proj"] = (d, inter)
                dims["mlp.up_proj"] = (d, inter)
            dims["mlp.down_proj"] = (inter, d)

        return dims


class HybridGatedAttnAdapterSpec(StandardTransformerAdapterSpec):
    """Hybrid linear-attention + gated-query full-attention + MoE/shared-expert layout."""

    name: str = "hybrid_gated_attn"

    def projection_dims(self, cfg: "LoopConfig", layer_idx: int) -> Dict[str, Tuple[int, int]]:
        d = cfg.hidden_size
        dims: Dict[str, Tuple[int, int]] = {}
        if cfg.layer_is_linear(layer_idx):
            qkv_out = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + (
                cfg.linear_num_value_heads * cfg.linear_value_head_dim
            )
            val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            if cfg.lora_targets == "routing_and_out":
                dims["linear_attn.in_proj_qkv"] = (d, qkv_out)
                dims["linear_attn.in_proj_z"] = (d, val_dim)
                dims["linear_attn.in_proj_b"] = (d, cfg.linear_num_value_heads)
                dims["linear_attn.in_proj_a"] = (d, cfg.linear_num_value_heads)
            dims["linear_attn.out_proj"] = (val_dim, d)
        else:
            q_mult = max(2, int(cfg.attn_q_gate_multiplier))
            q_out = q_mult * cfg.num_attention_heads * cfg.head_dim
            kv_out = cfg.num_key_value_heads * cfg.head_dim
            o_in = cfg.num_attention_heads * cfg.head_dim
            if cfg.lora_targets == "routing_and_out":
                dims["self_attn.q_proj"] = (d, q_out)
                dims["self_attn.k_proj"] = (d, kv_out)
                dims["self_attn.v_proj"] = (d, kv_out)
            dims["self_attn.o_proj"] = (o_in, d)

        if cfg.lora_shared_expert and cfg.shared_expert_intermediate_size > 0:
            se_inter = cfg.shared_expert_intermediate_size
            if cfg.shared_expert_lora_mode == "linear_bypass":
                dims["mlp.shared_expert.residual"] = (d, d)
            elif cfg.shared_expert_lora_mode == "down_only":
                dims["mlp.shared_expert.down_proj"] = (se_inter, d)
            else:
                if cfg.lora_targets == "routing_and_out":
                    dims["mlp.shared_expert.gate_proj"] = (d, se_inter)
                    dims["mlp.shared_expert.up_proj"] = (d, se_inter)
                dims["mlp.shared_expert.down_proj"] = (se_inter, d)
        elif cfg.num_experts == 0 and cfg.lora_mlp and cfg.intermediate_size > 0:
            inter = cfg.intermediate_size
            if cfg.lora_targets == "routing_and_out":
                dims["mlp.gate_proj"] = (d, inter)
                dims["mlp.up_proj"] = (d, inter)
            dims["mlp.down_proj"] = (inter, d)

        if cfg.num_experts > 0 and cfg.lora_moe_router and cfg.lora_targets == "routing_and_out" and cfg.router_lora_rank > 0:
            dims["mlp.gate"] = (d, cfg.num_experts)

        return dims


MODEL_ADAPTER_SPECS: Dict[str, ModelAdapterSpec] = {
    "standard": StandardTransformerAdapterSpec(),
    "hybrid_gated_attn": HybridGatedAttnAdapterSpec(),
}


def register_adapter_spec(name: str, spec: ModelAdapterSpec) -> None:
    """Register a custom ``ModelAdapterSpec`` implementation under ``name``."""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("Adapter spec name must be non-empty")
    MODEL_ADAPTER_SPECS[key] = spec


def get_adapter_spec(name: str, cfg: Optional["LoopConfig"] = None) -> ModelAdapterSpec:
    """Resolve a registered ``ModelAdapterSpec`` (supporting ``'auto'`` dispatch)."""
    key = str(name or "auto").strip().lower()
    if key == "auto":
        if cfg is not None and (
            cfg.attn_q_gate_multiplier >= 2
            or any(lt in LINEAR_LAYER_TYPES for lt in (cfg.layer_types or ()))
            or cfg.linear_num_value_heads > 0
        ):
            return MODEL_ADAPTER_SPECS["hybrid_gated_attn"]
        return MODEL_ADAPTER_SPECS["standard"]
    if key not in MODEL_ADAPTER_SPECS:
        raise ValueError(f"Unknown adapter_spec {name!r}; registered: {sorted(MODEL_ADAPTER_SPECS)}")
    return MODEL_ADAPTER_SPECS[key]


# =============================================================================
# HuggingFace config.json-Driven ArchProfile
# =============================================================================


@dataclass(frozen=True)
class ArchProfile:
    """Model-agnostic trunk geometry profile constructed from HuggingFace ``config.json`` or live runtime config."""

    arch_name: str = "generic"
    hidden_size: int = 2048
    hc_count: int = 1
    num_hidden_layers: int = 24
    full_attention_interval: int = 1
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 8192
    attn_q_gate_multiplier: int = 1
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    ple_layer_ids: Tuple[int, ...] = ()
    vocab_size: int = 32768
    layer_types: Optional[Tuple[str, ...]] = None
    adapter_spec: str = "auto"

    def resolved_layer_types(self) -> Tuple[str, ...]:
        if self.layer_types is not None:
            return tuple(_normalize_layer_type(x) for x in self.layer_types)
        if self.full_attention_interval > 1:
            non_full = "linear_attention" if self.linear_num_value_heads > 0 else "sliding_attention"
            return tuple(
                non_full if (i + 1) % self.full_attention_interval else "full_attention"
                for i in range(self.num_hidden_layers)
            )
        return tuple("full_attention" for _ in range(self.num_hidden_layers))

    def geometry_docket(self) -> Dict[str, Dict[str, Any]]:
        lt = self.resolved_layer_types()
        step = self.full_attention_interval if _is_periodic_layer_pattern(lt, self.full_attention_interval) else 1
        return geometry_docket_for_arch(
            self.num_hidden_layers,
            full_attention_interval=self.full_attention_interval,
            ple_layer_ids=self.ple_layer_ids,
            align_step=step,
        )

    def to_loop_kwargs(self) -> Dict[str, Any]:
        return {
            "arch_name": self.arch_name,
            "adapter_spec": self.adapter_spec,
            "hidden_size": self.hidden_size,
            "hc_count": self.hc_count,
            "num_hidden_layers": self.num_hidden_layers,
            "full_attention_interval": self.full_attention_interval,
            "rms_norm_eps": self.rms_norm_eps,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "intermediate_size": self.intermediate_size,
            "attn_q_gate_multiplier": self.attn_q_gate_multiplier,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_value_head_dim": self.linear_value_head_dim,
            "num_experts": self.num_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "shared_expert_intermediate_size": self.shared_expert_intermediate_size,
            "ple_layer_ids": tuple(self.ple_layer_ids),
            "vocab_size": self.vocab_size,
            "layer_types": self.resolved_layer_types(),
        }

    @classmethod
    def from_config_json(
        cls,
        path_or_dir: Union[str, Path],
        *,
        arch_name: Optional[str] = None,
    ) -> "ArchProfile":
        """Load an ``ArchProfile`` from a model directory or ``config.json`` file path."""
        return cls.from_hf_config(path_or_dir, arch_name=arch_name)

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Union[Mapping[str, Any], str, Path],
        *,
        arch_name: Optional[str] = None,
    ) -> "ArchProfile":
        """Construct an ``ArchProfile`` from a HuggingFace ``config.json`` dict or path."""
        if isinstance(hf_config, (str, Path)):
            p = Path(hf_config)
            if p.is_dir():
                p = p / "config.json"
            raw = json.loads(p.read_text(encoding="utf-8"))
        else:
            raw = dict(hf_config)

        def _opt_int(mapping: Mapping[str, Any], *keys: str, default: int = 0) -> int:
            for k in keys:
                val = mapping.get(k)
                if val is not None:
                    return int(val)
            return int(default)

        t: Dict[str, Any] = dict(raw.get("text_config") or raw)
        resolved_arch = arch_name
        if not resolved_arch:
            resolved_arch = str(
                t.get("model_type")
                or raw.get("model_type")
                or (raw.get("architectures") or ["generic"])[0]
            )

        n_layers = int(t["num_hidden_layers"])
        hidden = int(t["hidden_size"])
        n_heads = int(t["num_attention_heads"])
        n_kv = _opt_int(t, "num_key_value_heads", default=n_heads)
        head_dim = _opt_int(t, "head_dim", default=(hidden // max(1, n_heads)))
        inter_size = _opt_int(t, "intermediate_size", default=0)
        hc_count = _opt_int(t, "hc_count", "num_streams", "hyper_connection_streams", default=1)

        lin_nk = _opt_int(t, "linear_num_key_heads", default=0)
        lin_nv = _opt_int(t, "linear_num_value_heads", default=0)
        lin_dk = _opt_int(t, "linear_key_head_dim", default=0)
        lin_dv = _opt_int(t, "linear_value_head_dim", default=0)

        num_experts = _opt_int(t, "num_local_experts", "n_routed_experts", "num_experts", default=0)
        top_k = _opt_int(t, "num_experts_per_tok", "top_k_experts", "experts_per_token", default=0)
        moe_inter = _opt_int(
            t,
            "moe_intermediate_size",
            "expert_intermediate_size",
            default=(inter_size if num_experts > 0 else 0),
        )
        se_inter = _opt_int(t, "shared_expert_intermediate_size", default=0)

        raw_lt = t.get("layer_types")
        layer_types: Optional[Tuple[str, ...]] = None
        if raw_lt is not None:
            layer_types = tuple(_normalize_layer_type(x) for x in raw_lt)
        elif t.get("local_layer_ids") is not None:
            local_set = {int(i) for i in t["local_layer_ids"]}
            layer_types = tuple(
                "sliding_attention" if i in local_set else "full_attention"
                for i in range(n_layers)
            )

        raw_interval = t.get("full_attention_interval", t.get("sliding_window_pattern"))
        if raw_interval is not None:
            interval = max(1, int(raw_interval))
        elif layer_types is not None:
            full_idx = [i for i, lt in enumerate(layer_types) if lt in FULL_ATTENTION_LAYER_TYPES]
            if len(full_idx) >= 2:
                diffs = {b - a for a, b in zip(full_idx, full_idx[1:])}
                interval = next(iter(diffs)) if len(diffs) == 1 else 1
            else:
                interval = 1
        else:
            interval = 1

        # Infer gated attention query projection multiplier (2 for hybrid GDN/QSA gated Q, 1 for standard)
        if "attn_q_gate_multiplier" in t:
            q_mult = int(t["attn_q_gate_multiplier"])
        elif lin_nv > 0 or (layer_types is not None and any(lt in LINEAR_LAYER_TYPES for lt in layer_types)):
            q_mult = 2 if bool(t.get("attn_output_gate", True)) else 1
        else:
            q_mult = 1

        raw_ple = t.get("ple_layer_ids", t.get("ngram_layer_ids", ()))
        ple_ids = tuple(sorted(set(int(x) for x in raw_ple))) if raw_ple else ()

        spec = str(t.get("adapter_spec", "hybrid_gated_attn" if (lin_nv > 0 or q_mult >= 2) else "standard"))
        return cls(
            arch_name=resolved_arch,
            hidden_size=hidden,
            hc_count=hc_count,
            num_hidden_layers=n_layers,
            full_attention_interval=interval,
            rms_norm_eps=float(t.get("rms_norm_eps", 1e-6)),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            intermediate_size=inter_size,
            attn_q_gate_multiplier=q_mult,
            linear_num_key_heads=lin_nk,
            linear_num_value_heads=lin_nv,
            linear_key_head_dim=lin_dk,
            linear_value_head_dim=lin_dv,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter,
            shared_expert_intermediate_size=se_inter,
            ple_layer_ids=ple_ids,
            vocab_size=int(t.get("vocab_size", raw.get("vocab_size", 32768))),
            layer_types=layer_types,
            adapter_spec=spec,
        )

    @classmethod
    def from_model_cfg(cls, model_cfg: Any, *, arch_name: Optional[str] = None) -> "ArchProfile":
        """Build an ``ArchProfile`` from a live engine config object (HF-style or compact runtime fields)."""
        if isinstance(model_cfg, ArchProfile):
            return model_cfg
        if isinstance(model_cfg, Mapping):
            return cls.from_hf_config(model_cfg, arch_name=arch_name)

        def _get(*names: str, default: Any = None) -> Any:
            for n in names:
                if hasattr(model_cfg, n):
                    val = getattr(model_cfg, n)
                    if val is not None:
                        return val
            return default

        raw_lt = _get("layer_types")
        layer_types = tuple(_normalize_layer_type(x) for x in raw_lt) if raw_lt is not None else None
        n_layers = int(_get("num_hidden_layers", "layers"))
        hidden = int(_get("hidden_size", "hidden"))
        n_heads = int(_get("num_attention_heads", "heads"))
        n_kv = int(_get("num_key_value_heads", "kv_heads", default=n_heads))
        head_dim = int(_get("head_dim", default=hidden // max(1, n_heads)))
        hc_count = int(_get("hc_count", "streams", default=1))
        lin_nk = int(_get("linear_num_key_heads", "nk", default=0))
        lin_nv = int(_get("linear_num_value_heads", "nv", default=0))
        lin_dk = int(_get("linear_key_head_dim", "dk", default=0))
        lin_dv = int(_get("linear_value_head_dim", "dv", default=0))
        num_experts = int(_get("num_experts", "experts", default=0))
        top_k = int(_get("num_experts_per_tok", "top_k", default=0))
        moe_inter = int(_get("moe_intermediate_size", "moe_width", default=0))
        se_inter = int(_get("shared_expert_intermediate_size", "shared_width", default=0))
        inter_size = int(_get("intermediate_size", default=0))

        # Engine configs may store 0-indexed `ple_layers` or 1-indexed `ple_layer_ids`.
        ple_ids_raw = _get("ple_layer_ids")
        if ple_ids_raw is not None:
            ple_ids = tuple(sorted(set(int(x) for x in ple_ids_raw)))
        else:
            ple_zero = _get("ple_layers", default=())
            ple_ids = tuple(sorted(set(int(x) + 1 for x in ple_zero))) if ple_zero else ()

        interval_raw = _get("full_attention_interval")
        if interval_raw is not None:
            interval = max(1, int(interval_raw))
        elif layer_types is not None:
            full_idx = [i for i, lt in enumerate(layer_types) if lt in FULL_ATTENTION_LAYER_TYPES]
            if len(full_idx) >= 2:
                diffs = {b - a for a, b in zip(full_idx, full_idx[1:])}
                interval = next(iter(diffs)) if len(diffs) == 1 else 1
            else:
                interval = 1
        else:
            interval = 1

        has_linear = lin_nv > 0 or (layer_types is not None and any(lt in LINEAR_LAYER_TYPES for lt in layer_types))
        q_mult = int(_get("attn_q_gate_multiplier", default=2 if has_linear else 1))
        resolved_arch = arch_name or str(_get("arch_name", "model_type", default="runtime"))
        spec = str(_get("adapter_spec", default="hybrid_gated_attn" if has_linear else "standard"))

        return cls(
            arch_name=resolved_arch,
            hidden_size=hidden,
            hc_count=hc_count,
            num_hidden_layers=n_layers,
            full_attention_interval=interval,
            rms_norm_eps=float(_get("rms_norm_eps", "eps", default=1e-6)),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv,
            head_dim=head_dim,
            intermediate_size=inter_size,
            attn_q_gate_multiplier=q_mult,
            linear_num_key_heads=lin_nk,
            linear_num_value_heads=lin_nv,
            linear_key_head_dim=lin_dk,
            linear_value_head_dim=lin_dv,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_intermediate_size=moe_inter,
            shared_expert_intermediate_size=se_inter,
            ple_layer_ids=ple_ids,
            vocab_size=int(_get("vocab_size", "vocab", default=32768)),
            layer_types=layer_types,
            adapter_spec=spec,
        )

    @classmethod
    def from_preset(cls, name: str) -> "ArchProfile":
        """Alias for ``ArchProfile.preset(name)``."""
        return cls.preset(name)

    @classmethod
    def preset(cls, name: str) -> "ArchProfile":
        """Built-in clean-room reference profiles (standard ``hc_count=1`` Apache-2.0 architectures)."""
        key = str(name).strip().lower().replace("-", "_")
        if key == "generic":
            return cls()
        if key == "gemma4":
            # Standard-residual (hc_count=1) sliding + full attention profile (Gemma 4 family)
            n = 34
            lt = tuple("full_attention" if (i + 1) % 6 == 0 or i == n - 1 else "sliding_attention" for i in range(n))
            return cls(
                arch_name="gemma4",
                hidden_size=3840,
                hc_count=1,
                num_hidden_layers=n,
                full_attention_interval=1,
                rms_norm_eps=1e-6,
                num_attention_heads=16,
                num_key_value_heads=8,
                head_dim=256,
                intermediate_size=15360,
                vocab_size=262144,
                layer_types=lt,
                adapter_spec="standard",
            )
        if key in ("gpt_oss", "gptoss"):
            # Standard-residual (hc_count=1) sparse MoE profile (gpt-oss family)
            n = 36
            lt = tuple("sliding_attention" if i % 2 == 0 else "full_attention" for i in range(n))
            return cls(
                arch_name="gpt_oss",
                hidden_size=2880,
                hc_count=1,
                num_hidden_layers=n,
                full_attention_interval=1,
                rms_norm_eps=1e-5,
                num_attention_heads=64,
                num_key_value_heads=8,
                head_dim=64,
                intermediate_size=2880,
                num_experts=128,
                num_experts_per_tok=4,
                moe_intermediate_size=2880,
                shared_expert_intermediate_size=0,
                vocab_size=201088,
                layer_types=lt,
                adapter_spec="standard",
            )
        if key in ("inkling2_mini", "inkling_2_mini", "inkling2"):
            # Standard-residual (hc_count=1) compact hybrid attention profile (Inkling-2-Mini)
            n = 28
            lt = tuple("linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(n))
            return cls(
                arch_name="inkling2_mini",
                hidden_size=2048,
                hc_count=1,
                num_hidden_layers=n,
                full_attention_interval=4,
                rms_norm_eps=1e-6,
                num_attention_heads=16,
                num_key_value_heads=4,
                head_dim=128,
                intermediate_size=6144,
                attn_q_gate_multiplier=1,
                linear_num_key_heads=8,
                linear_num_value_heads=16,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                vocab_size=65536,
                layer_types=lt,
                adapter_spec="standard",
            )
        raise ValueError(f"Unknown ArchProfile preset {name!r}; expected one of ('generic', 'gemma4', 'gpt_oss', 'inkling2_mini')")


# Default model-agnostic geometry docket (computed dynamically from default 24L generic ArchProfile)
GEOMETRY_DOCKET: Dict[str, Dict[str, Any]] = ArchProfile().geometry_docket()


@dataclass
class LoopConfig:
    """Model-agnostic configuration for recurrent-depth looping adapters (``hc_count >= 1``)."""

    # Trunk architecture (model-agnostic standard Transformer defaults; override via ArchProfile / HF config)
    arch_name: str = "generic"
    adapter_spec: str = "auto"
    hidden_size: int = 2048
    hc_count: int = 1
    num_hidden_layers: int = 24
    full_attention_interval: int = 1
    rms_norm_eps: float = 1e-6
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 8192
    attn_q_gate_multiplier: int = 1
    linear_num_key_heads: int = 0
    linear_num_value_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    ple_layer_ids: Tuple[int, ...] = ()
    vocab_size: int = 32768
    layer_types: Optional[Tuple[str, ...]] = None

    # Core loop geometry (default: G0 for 24L generic trunk = L8..13)
    geometry_id: Optional[str] = None
    core_start: int = 8
    core_end: int = 14
    num_passes: int = 3
    max_passes: int = 8
    t_max: Optional[int] = None
    mode: str = "gated_workspace"

    # Adapter ranks & targets
    entry_rank: int = 128
    mixer_rank: int = 128
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_targets: str = "routing_and_out"
    lora_mlp: bool = True
    lora_shared_expert: bool = True
    shared_expert_lora_mode: str = "swiglu"
    lora_moe_router: bool = True
    router_lora_rank: int = 16
    coda_lora_rank: int = 16
    coda_lora_layers: int = 4
    per_pass_conditioning: bool = True
    fp32_lora_eval: bool = False

    # Radical Mechanism Docket flags (R1..R3)
    # R1: Shared-Prefix Pass-0 KV + Think-Span-Only Looping
    kv_mode: str = "full_pass"
    loop_span: str = "all"
    # Scientific control arm: single-pass T=1 think-gated LoRA control (strictly opt-in; default False)
    t1_lora_control: bool = False
    # R2: Reduced-Expert Loop Passes (None -> full num_experts_per_tok; T=1/pass-0 always full)
    k_loop: Optional[int] = None
    # R3: Adaptive Convergence Early-Exit + LoopCD-Hidden
    exit_tau: Optional[float] = None
    exit_min_passes: int = 2
    exit_cos_min: float = 0.85
    loopcd_beta: float = 0.0
    loopcd_ref: str = "prev"
    loopcd_rms_match: bool = True
    loopcd_thinking_only: bool = True
    loopcd_outlier_rms_thresh: float = 8.0
    loopcd_per_stream_outlier: bool = True

    def __post_init__(self) -> None:
        self.arch_name = str(self.arch_name or "generic")
        self.ple_layer_ids = tuple(sorted(set(int(x) for x in self.ple_layer_ids)))
        if self.layer_types is None:
            if self.full_attention_interval > 1:
                non_full = "linear_attention" if self.linear_num_value_heads > 0 else "sliding_attention"
                self.layer_types = tuple(
                    non_full if (i + 1) % self.full_attention_interval else "full_attention"
                    for i in range(self.num_hidden_layers)
                )
            else:
                self.layer_types = tuple("full_attention" for _ in range(self.num_hidden_layers))
        else:
            self.layer_types = tuple(_normalize_layer_type(x) for x in self.layer_types)

        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        if self.hidden_size <= 0 or self.hc_count <= 0:
            raise ValueError("hidden_size and hc_count must be positive")
        if self.full_attention_interval <= 0:
            raise ValueError("full_attention_interval must be positive")
        if not (0 < self.core_start < self.core_end < self.num_hidden_layers):
            raise ValueError(
                f"require 0 < core_start < core_end < {self.num_hidden_layers}, "
                f"got core_start={self.core_start}, core_end={self.core_end}"
            )
        if (
            self.full_attention_interval > 1
            and _is_periodic_layer_pattern(self.layer_types, self.full_attention_interval)
            and (
                self.core_start % self.full_attention_interval != 0
                or self.core_end % self.full_attention_interval != 0
            )
        ):
            raise ValueError(
                f"core_start ({self.core_start}) and core_end ({self.core_end}) must be multiples of "
                f"full_attention_interval ({self.full_attention_interval}) for periodic hybrid trunks"
            )
        for pid in self.ple_layer_ids:
            phys = pid - 1
            if phys < 0 or phys >= self.num_hidden_layers or (self.core_start <= phys < self.core_end):
                raise ValueError(
                    f"PLE layer {pid} (0-indexed {phys}) must sit outside looped core "
                    f"[{self.core_start}, {self.core_end}) so the N-gram sidecar is never looped"
                )
        if self.num_passes < 1:
            raise ValueError(f"num_passes must be >= 1, got {self.num_passes}")
        if self.max_passes < 2:
            raise ValueError(f"max_passes must be >= 2, got {self.max_passes}")
        if self.num_passes > self.max_passes:
            raise ValueError(f"num_passes ({self.num_passes}) exceeds max_passes ({self.max_passes})")
        if self.t_max is not None and self.t_max < 2:
            raise ValueError(f"t_max must be >= 2 when set, got {self.t_max}")
        if self.mode not in VALID_MODES:
            raise ValueError(f"unknown mode {self.mode!r}; expected one of {VALID_MODES}")
        if self.lora_targets not in VALID_LORA_TARGETS:
            raise ValueError(f"unknown lora_targets {self.lora_targets!r}; expected one of {VALID_LORA_TARGETS}")
        if self.shared_expert_lora_mode not in VALID_SHARED_EXPERT_LORA_MODES:
            raise ValueError(
                f"unknown shared_expert_lora_mode {self.shared_expert_lora_mode!r}; "
                f"expected one of {VALID_SHARED_EXPERT_LORA_MODES}"
            )
        if self.kv_mode not in VALID_KV_MODES:
            raise ValueError(f"unknown kv_mode {self.kv_mode!r}; expected one of {VALID_KV_MODES}")
        if self.loop_span not in VALID_LOOP_SPANS:
            raise ValueError(f"unknown loop_span {self.loop_span!r}; expected one of {VALID_LOOP_SPANS}")
        if self.k_loop is not None:
            if self.num_experts <= 0:
                raise ValueError(f"k_loop={self.k_loop} requires num_experts > 0 (dense trunk has num_experts=0)")
            if not (1 <= int(self.k_loop) <= self.num_experts):
                raise ValueError(f"k_loop must lie in [1, {self.num_experts}], got {self.k_loop}")
            self.k_loop = int(self.k_loop)
        if self.exit_tau is not None:
            if not (math.isfinite(float(self.exit_tau)) and float(self.exit_tau) > 0.0):
                raise ValueError(f"exit_tau must be finite and > 0, got {self.exit_tau!r}")
            self.exit_tau = float(self.exit_tau)
        if self.exit_min_passes < 2:
            raise ValueError(f"exit_min_passes must be >= 2, got {self.exit_min_passes}")
        if not (-1.0 <= float(self.exit_cos_min) <= 1.0):
            raise ValueError(f"exit_cos_min must lie in [-1, 1], got {self.exit_cos_min}")
        if not math.isfinite(float(self.loopcd_beta)):
            raise ValueError(f"loopcd_beta must be finite, got {self.loopcd_beta!r}")
        if self.loopcd_ref not in VALID_LOOPCD_REFS:
            raise ValueError(f"unknown loopcd_ref {self.loopcd_ref!r}; expected one of {VALID_LOOPCD_REFS}")
        if not (math.isfinite(float(self.loopcd_outlier_rms_thresh)) and float(self.loopcd_outlier_rms_thresh) >= 0.0):
            raise ValueError(
                f"loopcd_outlier_rms_thresh must be finite and >= 0, got {self.loopcd_outlier_rms_thresh!r}"
            )
        if self.coda_lora_layers < 0 or self.coda_lora_layers > self.coda_len:
            raise ValueError(
                f"coda_lora_layers ({self.coda_lora_layers}) must lie in [0, coda_len={self.coda_len}]"
            )

        # Validate adapter_spec early
        get_adapter_spec(self.adapter_spec, self)

        if self.geometry_id is None:
            self.geometry_id = self._infer_geometry_id()

    def arch_profile(self) -> ArchProfile:
        """Return the ``ArchProfile`` corresponding to this configuration's trunk dimensions."""
        return ArchProfile(
            arch_name=self.arch_name,
            hidden_size=self.hidden_size,
            hc_count=self.hc_count,
            num_hidden_layers=self.num_hidden_layers,
            full_attention_interval=self.full_attention_interval,
            rms_norm_eps=self.rms_norm_eps,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            attn_q_gate_multiplier=self.attn_q_gate_multiplier,
            linear_num_key_heads=self.linear_num_key_heads,
            linear_num_value_heads=self.linear_num_value_heads,
            linear_key_head_dim=self.linear_key_head_dim,
            linear_value_head_dim=self.linear_value_head_dim,
            num_experts=self.num_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            moe_intermediate_size=self.moe_intermediate_size,
            shared_expert_intermediate_size=self.shared_expert_intermediate_size,
            ple_layer_ids=self.ple_layer_ids,
            vocab_size=self.vocab_size,
            layer_types=self.layer_types,
            adapter_spec=self.adapter_spec,
        )

    def _infer_geometry_id(self) -> str:
        docket = self.arch_profile().geometry_docket()
        for gid, spec in docket.items():
            if self.core_start == spec["core_start"] and self.core_end == spec["core_end"]:
                return gid
        return "custom"

    # ------------------------------------------------------------------ Derived properties
    @property
    def hc_hidden(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def prelude_len(self) -> int:
        return self.core_start

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def coda_len(self) -> int:
        return self.num_hidden_layers - self.core_end

    @property
    def max_extra_passes(self) -> int:
        return (self.max_passes - 1) if self.per_pass_conditioning else 0

    @property
    def max_trained_slot(self) -> Optional[int]:
        if self.t_max is None:
            return None
        return max(0, int(self.t_max) - 2)

    @property
    def loop_cd_omega(self) -> float:
        """Backward-compatible alias for ``loopcd_beta``."""
        return self.loopcd_beta

    def layer_is_linear(self, layer_idx: int) -> bool:
        assert self.layer_types is not None
        return self.layer_types[layer_idx] in LINEAR_LAYER_TYPES

    def layer_is_full_attention(self, layer_idx: int) -> bool:
        assert self.layer_types is not None
        return self.layer_types[layer_idx] in FULL_ATTENTION_LAYER_TYPES

    def effective_top_k(self, pass_idx: int, num_passes: Optional[int] = None) -> int:
        """Return MoE top-k for a given pass.

        Invariant (R2): ``T = 1`` and pass ``p = 0`` ALWAYS use full ``num_experts_per_tok``
        so base distribution & ``T = 1`` exactness are never altered.
        """
        t_val = self.num_passes if num_passes is None else int(num_passes)
        if t_val <= 1 or pass_idx <= 0 or self.k_loop is None:
            return self.num_experts_per_tok
        return self.k_loop

    def cache_layout(self, num_passes: Optional[int] = None) -> Dict[str, int]:
        """Compute exact linear-recurrent and attention KV cache slot counts for ``T`` passes."""
        t_val = self.num_passes if num_passes is None else int(num_passes)
        if t_val < 1:
            raise ValueError(f"num_passes must be >= 1, got {t_val}")

        pre_gdn = sum(1 for i in range(0, self.core_start) if self.layer_is_linear(i))
        pre_attn = self.prelude_len - pre_gdn
        core_gdn = sum(1 for i in range(self.core_start, self.core_end) if self.layer_is_linear(i))
        core_attn = self.core_len - core_gdn
        coda_gdn = sum(1 for i in range(self.core_end, self.num_hidden_layers) if self.layer_is_linear(i))
        coda_attn = self.coda_len - coda_gdn

        extra_passes = t_val - 1
        total_gdn = pre_gdn + t_val * core_gdn + coda_gdn
        if self.kv_mode == "shared_prefix":
            prefix_attn = pre_attn + core_attn + coda_attn
            extra_attn = extra_passes * core_attn if self.loop_span == "think_only" else 0
            total_attn = prefix_attn
        else:
            prefix_attn = pre_attn + t_val * core_attn + coda_attn
            extra_attn = extra_passes * core_attn
            total_attn = prefix_attn

        return {
            "num_passes": t_val,
            "prelude_gdn": pre_gdn,
            "prelude_qsa": pre_attn,
            "core_gdn": core_gdn,
            "core_qsa": core_attn,
            "coda_gdn": coda_gdn,
            "coda_qsa": coda_attn,
            "total_gdn_slots": total_gdn,
            "total_qsa_slots": total_attn,
            "shared_prefix_think_qsa_slots": extra_attn if self.kv_mode == "shared_prefix" else 0,
            "extra_passes": extra_passes,
        }

    # ------------------------------------------------------------------ Constructors & serialization
    @classmethod
    def from_arch_profile(
        cls,
        profile: ArchProfile,
        geometry: str = "G0",
        *radicals: str,
        **overrides: Any,
    ) -> "LoopConfig":
        """Build a ``LoopConfig`` from an ``ArchProfile`` + Geometry Docket ID (``G0``..``G3``) + Radicals."""
        gid = geometry.upper()
        docket = profile.geometry_docket()
        if gid not in docket:
            raise ValueError(f"Unknown geometry preset {geometry!r}; expected one of {tuple(docket)}")
        kwargs: Dict[str, Any] = profile.to_loop_kwargs()
        kwargs.update(
            {
                "geometry_id": gid,
                "core_start": docket[gid]["core_start"],
                "core_end": docket[gid]["core_end"],
                "coda_lora_layers": docket[gid]["coda_lora_layers"],
            }
        )
        for r in radicals:
            rid = r.upper()
            if rid not in RADICAL_DOCKET:
                raise ValueError(f"Unknown radical preset {r!r}; expected one of {tuple(RADICAL_DOCKET)}")
            if rid == "R2" and profile.num_experts <= 0 and "k_loop" not in overrides:
                continue
            rad_kw = dict(RADICAL_DOCKET[rid])
            if rid == "R2" and profile.num_experts > 0:
                rad_kw["k_loop"] = min(int(rad_kw["k_loop"]), profile.num_experts)
            kwargs.update(rad_kw)
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Union[Mapping[str, Any], str, Path],
        geometry: str = "G0",
        *radicals: str,
        arch_name: Optional[str] = None,
        **overrides: Any,
    ) -> "LoopConfig":
        """Build a ``LoopConfig`` directly from a HuggingFace ``config.json`` dict or path."""
        profile = ArchProfile.from_hf_config(hf_config, arch_name=arch_name)
        return cls.from_arch_profile(profile, geometry, *radicals, **overrides)

    @classmethod
    def from_preset(
        cls,
        geometry: str = "G0",
        *radicals: str,
        arch_profile: Optional[ArchProfile] = None,
        **overrides: Any,
    ) -> "LoopConfig":
        """Build a ``LoopConfig`` from a Geometry Docket ID (``G0``..``G3``) and optional Radicals.

        When ``arch_profile`` is omitted, derives geometry dynamically from ``overrides`` (or the
        clean-room generic ``ArchProfile``).
        """
        if arch_profile is not None:
            return cls.from_arch_profile(arch_profile, geometry, *radicals, **overrides)
        base_profile = ArchProfile()
        prof_fields = {f.name for f in fields(ArchProfile)}
        prof_overrides = {k: v for k, v in overrides.items() if k in prof_fields}
        if prof_overrides:
            if "ple_layer_ids" in prof_overrides:
                prof_overrides["ple_layer_ids"] = tuple(int(x) for x in prof_overrides["ple_layer_ids"])
            if "layer_types" in prof_overrides and prof_overrides["layer_types"] is not None:
                prof_overrides["layer_types"] = tuple(_normalize_layer_type(x) for x in prof_overrides["layer_types"])
            base_profile = replace(base_profile, **prof_overrides)
        return cls.from_arch_profile(base_profile, geometry, *radicals, **overrides)

    @classmethod
    def make_tiny(
        cls,
        *,
        arch_name: str = "tiny_hybrid",
        num_hidden_layers: int = 12,
        core_start: int = 4,
        core_end: int = 8,
        coda_lora_layers: int = 2,
        hidden_size: int = 32,
        hc_count: int = 4,
        entry_rank: int = 8,
        mixer_rank: int = 8,
        lora_rank: int = 4,
        router_lora_rank: int = 4,
        coda_lora_rank: int = 4,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        head_dim: int = 16,
        linear_num_key_heads: int = 2,
        linear_num_value_heads: int = 4,
        linear_key_head_dim: int = 16,
        linear_value_head_dim: int = 16,
        num_experts: int = 8,
        num_experts_per_tok: int = 3,
        moe_intermediate_size: int = 32,
        shared_expert_intermediate_size: int = 32,
        vocab_size: int = 256,
        **overrides: Any,
    ) -> "LoopConfig":
        """Create a tiny synthetic hybrid multi-stream MoE ``LoopConfig`` for fast CPU unit tests."""
        kwargs: Dict[str, Any] = dict(
            arch_name=arch_name,
            adapter_spec="hybrid_gated_attn",
            hidden_size=hidden_size,
            hc_count=hc_count,
            num_hidden_layers=num_hidden_layers,
            full_attention_interval=4,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=0,
            attn_q_gate_multiplier=2,
            linear_num_key_heads=linear_num_key_heads,
            linear_num_value_heads=linear_num_value_heads,
            linear_key_head_dim=linear_key_head_dim,
            linear_value_head_dim=linear_value_head_dim,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            moe_intermediate_size=moe_intermediate_size,
            shared_expert_intermediate_size=shared_expert_intermediate_size,
            ple_layer_ids=(2,),
            vocab_size=vocab_size,
            core_start=core_start,
            core_end=core_end,
            entry_rank=entry_rank,
            mixer_rank=mixer_rank,
            lora_rank=lora_rank,
            router_lora_rank=router_lora_rank,
            coda_lora_rank=coda_lora_rank,
            coda_lora_layers=coda_lora_layers,
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def with_overrides(self, **overrides: Any) -> "LoopConfig":
        return replace(self, **overrides)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ple_layer_ids"] = list(self.ple_layer_ids)
        d["layer_types"] = list(self.layer_types) if self.layer_types is not None else None
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], **overrides: Any) -> "LoopConfig":
        raw = dict(data)
        raw.update(overrides)
        # Accept legacy field aliases seamlessly
        if "loop_cd_omega" in raw and "loopcd_beta" not in raw:
            raw["loopcd_beta"] = raw.pop("loop_cd_omega")
        if "loop_cd_ref" in raw and "loopcd_ref" not in raw:
            raw["loopcd_ref"] = raw.pop("loop_cd_ref")
        if "loop_cd_rms_match" in raw and "loopcd_rms_match" not in raw:
            raw["loopcd_rms_match"] = raw.pop("loop_cd_rms_match")
        if "loop_cd_thinking" in raw and "loopcd_thinking_only" not in raw:
            raw["loopcd_thinking_only"] = raw.pop("loop_cd_thinking")
        if "T_max" in raw:
            t_max_alias = raw.pop("T_max")
            if t_max_alias is not None and raw.get("t_max") is None:
                raw["t_max"] = int(t_max_alias)
        if "max_trained_passes" in raw:
            mtp = raw.pop("max_trained_passes")
            if mtp is not None and raw.get("t_max") is None:
                raw["t_max"] = int(mtp)
        if "arch" in raw and "arch_name" not in raw:
            raw["arch_name"] = str(raw["arch"])

        valid_names = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in raw.items() if k in valid_names}
        # Sparse schema-v3 / legacy dicts omit trunk geometry fields and assume a 48-layer
        # 4-stream hybrid-MoE trunk; infer structural defaults cleanly when core_end >= 24
        # without hardcoding any model-family name.
        if "num_hidden_layers" not in filtered and int(filtered.get("core_end", 0) or 0) >= 24:
            ce = int(filtered["core_end"])
            legacy_defaults: Dict[str, Any] = dict(
                adapter_spec="hybrid_gated_attn",
                hidden_size=2560,
                hc_count=4,
                num_hidden_layers=max(48, ((ce + 16 + 3) // 4) * 4),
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
            )
            legacy_defaults.update(filtered)
            filtered = legacy_defaults
        if "ple_layer_ids" in filtered and filtered["ple_layer_ids"] is not None:
            filtered["ple_layer_ids"] = tuple(int(x) for x in filtered["ple_layer_ids"])
        if "layer_types" in filtered and filtered["layer_types"] is not None:
            filtered["layer_types"] = tuple(_normalize_layer_type(x) for x in filtered["layer_types"])
        # Preserve hybrid gated-Q multiplier when loading older checkpoints lacking explicit attn_q_gate_multiplier
        if "attn_q_gate_multiplier" not in filtered:
            has_lin = bool(filtered.get("linear_num_value_heads", 0)) or any(
                lt in LINEAR_LAYER_TYPES for lt in (filtered.get("layer_types") or ())
            )
            if has_lin:
                filtered["attn_q_gate_multiplier"] = 2
                filtered.setdefault("adapter_spec", "hybrid_gated_attn")
        return cls(**filtered)

    @classmethod
    def from_metadata(
        cls,
        meta: Mapping[str, Any],
        *,
        arch_profile: Optional[ArchProfile] = None,
        **overrides: Any,
    ) -> "LoopConfig":
        raw_lc = meta.get("loop_config")
        lc = dict(raw_lc) if isinstance(raw_lc, Mapping) else dict(meta)
        if arch_profile is not None:
            base = arch_profile.to_loop_kwargs()
            base.update(lc)
            lc = base
        elif "num_hidden_layers" not in lc:
            raw_ver = meta.get("version", meta.get("schema_version"))
            is_v3 = str(meta.get("format") or "") == "alesha-v3" or (
                raw_ver is not None and int(raw_ver) == 3
            )
            core_end_val = int(lc.get("core_end", 0) or 0)
            if is_v3 or core_end_val >= 24:
                legacy_defaults: Dict[str, Any] = dict(
                    adapter_spec="hybrid_gated_attn",
                    hidden_size=2560,
                    hc_count=4,
                    num_hidden_layers=max(48, ((core_end_val + 16 + 3) // 4) * 4),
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
                )
                legacy_defaults.update(lc)
                lc = legacy_defaults
        if "arch_name" not in lc and meta.get("arch"):
            lc["arch_name"] = str(meta["arch"])
        has_tmax = any(lc.get(k) is not None for k in ("t_max", "T_max", "max_trained_passes"))
        if not has_tmax:
            if meta.get("T_max") is not None:
                lc["t_max"] = int(meta["T_max"])
            elif meta.get("max_trained_passes") is not None:
                lc["t_max"] = int(meta["max_trained_passes"])
        return cls.from_dict(lc, **overrides)

    def projection_dims_for_layer(self, layer_idx: int) -> Dict[str, Tuple[int, int]]:
        """Canonical unfused ``(in_features, out_features)`` via the configured ``ModelAdapterSpec``."""
        spec = get_adapter_spec(self.adapter_spec, self)
        return spec.projection_dims(self, layer_idx)

    def estimate_adapter_params(self) -> Dict[str, int]:
        """Exact analytical trainable parameter breakdown for this configuration."""
        hc_h = self.hc_hidden
        max_extra = self.max_extra_passes

        entry_params = 0
        if self.mode == "gated_workspace":
            eff_r = min(self.entry_rank, hc_h)
            entry_params = (
                2 * hc_h  # norm_s, norm_a
                + eff_r * (2 * hc_h)  # entry_a
                + hc_h * eff_r  # entry_b
                + 2 * hc_h  # g_state_base, g_mix_base
                + (4 * max_extra * hc_h if max_extra > 0 else 0)
            )

        eff_mr = min(self.mixer_rank, hc_h)
        per_mixer = (
            hc_h  # norm
            + eff_mr * hc_h  # mix_a
            + hc_h * eff_mr  # mix_b
            + 2 * hc_h  # gamma, delta_kappa
            + (4 * max_extra * hc_h if max_extra > 0 else 0)
        )
        mixer_params = self.core_len * per_mixer

        residual_gate_params = (self.max_passes - 1) * hc_h if self.mode == "residual_refine" else 0

        core_lora_params = 0
        for lid in range(self.core_start, self.core_end):
            for proj_name, (in_d, out_d) in self.projection_dims_for_layer(lid).items():
                r = self.router_lora_rank if proj_name == "mlp.gate" else self.lora_rank
                eff_r = min(r, in_d, out_d) if r > 0 else 0
                if eff_r > 0:
                    core_lora_params += eff_r * (in_d + out_d) + (2 * max_extra * eff_r if max_extra > 0 else 0)

        coda_lora_params = 0
        for offset in range(self.coda_lora_layers):
            lid = self.core_end + offset
            for proj_name, (in_d, out_d) in self.projection_dims_for_layer(lid).items():
                r = self.router_lora_rank if proj_name == "mlp.gate" else self.coda_lora_rank
                eff_r = min(r, in_d, out_d) if r > 0 else 0
                if eff_r > 0:
                    coda_lora_params += eff_r * (in_d + out_d)

        total = entry_params + mixer_params + residual_gate_params + core_lora_params + coda_lora_params
        return {
            "entry": entry_params,
            "mixers": mixer_params,
            "residual_gates": residual_gate_params,
            "core_lora": core_lora_params,
            "coda_lora": coda_lora_params,
            "total": total,
        }
