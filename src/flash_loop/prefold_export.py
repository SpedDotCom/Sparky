"""Zero-dispatch pre-folded BF16 serving sidecar exporter & loader (model-agnostic).

Pre-folds ALL pass-conditioned scalars, gates, and LoRA scales ahead of time for a fixed
inference pass count ``T`` (extra passes ``p = 1 .. T-1``):
  * ``workspace_entry``: ``norm_s.weight``, ``norm_a.weight``, ``(entry_a, entry_b)``,
    and per-pass ``gs_eff = tanh(g_state_eff)``, ``gm_eff = g_mix_eff``.
  * ``core_steps.{s}.mixer``: ``norm.weight``, ``(mix_a, mix_b)``, and per-pass
    ``g_eff = gamma_eff``, ``dk_eff = delta_kappa_eff``.
  * ``core_steps.{s}.layer.{proj}``: shared ``lora_a`` and per-pass pre-scaled
    ``lora_b_eff = lora_b * scale * (1 + pass_delta[p_idx] + rem_delta[rem_idx])``.
  * ``coda.{j}.{proj}``: ``lora_a`` and pre-scaled ``lora_b_eff = lora_b * scale``.

Default ``layout="kernel"`` stores 2D matrices directly in contiguous ``[rank, in]`` /
``[out, rank]`` layout matching ``sm121_hc_loop_mix`` and ``sm121_batched_lora`` with
zero runtime transpose copies. Legacy ``layout="transposed"`` (``[in, rank]`` /
``[rank, out]``) sidecars remain 100% load-compatible and are normalized to kernel
layout once at load time.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from flash_loop.adapter import FlashLoopAdapter, LayerLoRABank, _clamp_slot, rms_per_stream
    from flash_loop.checkpoint import (
        DEFAULT_ARCH_NAME,
        _resolve_paths,
        _validate_finite,
        inspect_checkpoint,
        load_adapter,
    )
    from flash_loop.config import LoopConfig
else:
    from .adapter import FlashLoopAdapter, LayerLoRABank, _clamp_slot, rms_per_stream
    from .checkpoint import (
        DEFAULT_ARCH_NAME,
        _resolve_paths,
        _validate_finite,
        inspect_checkpoint,
        load_adapter,
    )
    from .config import LoopConfig


PREFOLD_SCHEMA_VERSION: int = 2
PREFOLD_FORMAT: str = "flash_loop_prefold_v2"
PREFOLD_LEGACY_FORMAT: str = "flash_loop_prefold_v1"
PREFOLD_SUPPORTED_FORMATS: Tuple[str, ...] = (PREFOLD_LEGACY_FORMAT, PREFOLD_FORMAT)
VALID_PREFOLD_LAYOUTS: Tuple[str, ...] = ("kernel", "transposed")

_STR_TO_DTYPE: Dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}

_DTYPE_TO_STR: Dict[torch.dtype, str] = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
}


def _parse_dtype(dtype: Union[str, torch.dtype]) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        if dtype not in _DTYPE_TO_STR:
            raise ValueError(f"Unsupported prefold dtype {dtype!r}; expected bfloat16, float16, or float32")
        return dtype
    key = str(dtype).strip().lower()
    if key not in _STR_TO_DTYPE:
        raise ValueError(f"Unsupported prefold dtype {dtype!r}; expected one of {sorted(_STR_TO_DTYPE)}")
    return _STR_TO_DTYPE[key]


def _dtype_to_str(dtype: torch.dtype) -> str:
    if dtype not in _DTYPE_TO_STR:
        raise ValueError(f"Unsupported prefold dtype {dtype!r}")
    return _DTYPE_TO_STR[dtype]


def _grouped_rmsnorm_fp32(
    x_fp32: torch.Tensor,
    weight: torch.Tensor,
    *,
    hc_count: int,
    eps: float,
) -> torch.Tensor:
    """Per-stream RMSNorm in FP32 matching ``GroupedRMSNorm.forward`` bit-for-bit."""
    orig_shape = x_fp32.shape
    if hc_count <= 0 or orig_shape[-1] % hc_count != 0:
        raise ValueError(f"Last dim {orig_shape[-1]} not divisible by hc_count={hc_count}")
    group_size = orig_shape[-1] // hc_count
    grouped = x_fp32.reshape(*orig_shape[:-1], hc_count, group_size)
    normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps))
    return normed.reshape(orig_shape) * weight.to(torch.float32)


# -----------------------------------------------------------------------------
# Structured zero-dispatch serving views (kernel-native [r, in] / [out, r])
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class PrefoldedEntry:
    """Pre-folded workspace entry tensors for a specific extra pass ``p >= 1``.

    Primary weight tensors ``entry_a [entry_rank, 2 * hc_hidden]`` and
    ``entry_b [hc_hidden, entry_rank]`` are contiguous in SM121 kernel layout.
    Properties ``entry_a_t`` and ``entry_b_t`` provide zero-copy transposed views.
    """

    norm_s_weight: torch.Tensor  # [hc_hidden]
    norm_a_weight: torch.Tensor  # [hc_hidden]
    entry_a: torch.Tensor  # [entry_rank, 2 * hc_hidden]
    entry_b: torch.Tensor  # [hc_hidden, entry_rank]
    gs_eff: torch.Tensor  # [hc_hidden], already passed through tanh()
    gm_eff: torch.Tensor  # [hc_hidden]

    @property
    def entry_a_t(self) -> torch.Tensor:
        return self.entry_a.t()

    @property
    def entry_b_t(self) -> torch.Tensor:
        return self.entry_b.t()


@dataclass(frozen=True)
class PrefoldedMixer:
    """Pre-folded cross-pass mixer tensors for one core step and extra pass ``p >= 1``.

    Primary weight tensors ``mix_a [mixer_rank, hc_hidden]`` and
    ``mix_b [hc_hidden, mixer_rank]`` are contiguous in SM121 kernel layout.
    """

    norm_weight: torch.Tensor  # [hc_hidden]
    mix_a: torch.Tensor  # [mixer_rank, hc_hidden]
    mix_b: torch.Tensor  # [hc_hidden, mixer_rank]
    g_eff: torch.Tensor  # [hc_hidden]
    dk_eff: torch.Tensor  # [hc_hidden]

    @property
    def mix_a_t(self) -> torch.Tensor:
        return self.mix_a.t()

    @property
    def mix_b_t(self) -> torch.Tensor:
        return self.mix_b.t()


@dataclass(frozen=True)
class PrefoldedLoRA:
    """Pre-folded LoRA projection pair with pass gate and alpha/rank scale folded into ``b_eff``.

    Primary weight tensors ``a [rank, in_features]`` and ``b_eff [out_features, rank]``
    are contiguous in SM121 kernel layout.
    """

    a: torch.Tensor  # [rank, in_features]
    b_eff: torch.Tensor  # [out_features, rank]

    @property
    def a_t(self) -> torch.Tensor:
        return self.a.t()

    @property
    def b_eff_t(self) -> torch.Tensor:
        return self.b_eff.t()


@dataclass(frozen=True)
class PrefoldedPass:
    """All pre-folded tensors needed to execute extra pass ``pass_idx`` (``1 .. T-1``)."""

    pass_idx: int
    p_idx: int
    rem_idx: int
    workspace_entry: Optional[PrefoldedEntry]
    mixers: List[PrefoldedMixer]
    core_loras: List[Dict[str, PrefoldedLoRA]]
    residual_gate: Optional[torch.Tensor] = None


@dataclass
class PrefoldedSidecar:
    """Loaded zero-dispatch pre-folded serving sidecar for ``num_passes == T``."""

    config: LoopConfig
    num_passes: int
    dtype: torch.dtype
    gate_dtype: torch.dtype
    passes: Dict[int, PrefoldedPass]
    coda_loras: List[Dict[str, PrefoldedLoRA]]
    manifest: Dict[str, Any]
    tensors: Dict[str, torch.Tensor]
    weight_layout: str = "kernel"
    path: Optional[Path] = None

    @property
    def num_tensors(self) -> int:
        return len(self.tensors)

    @property
    def num_params(self) -> int:
        return sum(int(t.numel()) for t in self.tensors.values())

    @property
    def byte_size(self) -> int:
        if self.path is not None and self.path.exists():
            return int(self.path.stat().st_size)
        return sum(int(t.numel()) * int(t.element_size()) for t in self.tensors.values())

    def get_pass(self, pass_idx: int) -> PrefoldedPass:
        p = int(pass_idx)
        if p not in self.passes:
            raise KeyError(f"pass_idx={p} not available in prefolded sidecar (available: {sorted(self.passes)})")
        return self.passes[p]

    def get_entry(self, pass_idx: int) -> Optional[PrefoldedEntry]:
        return self.get_pass(pass_idx).workspace_entry

    def get_mixer(self, step_idx: int, pass_idx: int) -> PrefoldedMixer:
        return self.get_pass(pass_idx).mixers[int(step_idx)]

    def get_core_lora(self, step_idx: int, proj_path: str, pass_idx: int) -> Optional[PrefoldedLoRA]:
        return self.get_pass(pass_idx).core_loras[int(step_idx)].get(proj_path)

    def get_coda_lora(self, coda_idx: int, proj_path: str) -> Optional[PrefoldedLoRA]:
        idx = int(coda_idx)
        if idx < 0 or idx >= len(self.coda_loras):
            return None
        return self.coda_loras[idx].get(proj_path)

    def get_layer_lora(self, layer_idx: int, proj_path: str, pass_idx: int) -> Optional[PrefoldedLoRA]:
        """Lookup pre-folded LoRA by physical decoder layer index (core or coda)."""
        lid = int(layer_idx)
        if self.config.core_start <= lid < self.config.core_end:
            if pass_idx <= 0:
                return None
            return self.get_core_lora(lid - self.config.core_start, proj_path, pass_idx)
        coda_idx = lid - self.config.core_end
        if 0 <= coda_idx < len(self.coda_loras):
            return self.get_coda_lora(coda_idx, proj_path)
        return None

    def to(self, device: Union[str, torch.device]) -> "PrefoldedSidecar":
        """Move all underlying sidecar tensors to ``device`` while preserving shared references."""
        dev = torch.device(device)
        moved = {k: v.to(device=dev).contiguous() for k, v in self.tensors.items()}
        core_proj_paths = self.manifest["core_proj_paths"]
        coda_proj_paths = self.manifest["coda_proj_paths"]
        passes, coda_loras, normalized = _build_sidecar_views(
            moved,
            cfg=self.config,
            num_passes=self.num_passes,
            core_proj_paths=core_proj_paths,
            coda_proj_paths=coda_proj_paths,
        )
        return PrefoldedSidecar(
            config=self.config,
            num_passes=self.num_passes,
            dtype=self.dtype,
            gate_dtype=self.gate_dtype,
            passes=passes,
            coda_loras=coda_loras,
            manifest=dict(self.manifest),
            tensors=normalized,
            weight_layout="kernel",
            path=self.path,
        )


def _require_tensor(tensors: Mapping[str, torch.Tensor], key: str) -> torch.Tensor:
    if key not in tensors:
        raise KeyError(f"Missing expected prefolded sidecar tensor {key!r}")
    return tensors[key]


def _get_kernel_mat(
    tensors: Mapping[str, torch.Tensor],
    kernel_key: str,
    transposed_key: str,
) -> torch.Tensor:
    """Return a contiguous kernel-layout 2D matrix ``[r, in]`` or ``[out, r]``.

    Directly returns ``tensors[kernel_key]`` for ``layout="kernel"`` sidecars (zero copy);
    transposes and makes contiguous once at load time for legacy ``layout="transposed"`` sidecars.
    """
    if kernel_key in tensors:
        return tensors[kernel_key].contiguous()
    if transposed_key in tensors:
        return tensors[transposed_key].t().contiguous()
    raise KeyError(f"Missing expected prefolded sidecar tensor {kernel_key!r} (or legacy {transposed_key!r})")


def _build_sidecar_views(
    tensors: Mapping[str, torch.Tensor],
    *,
    cfg: LoopConfig,
    num_passes: int,
    core_proj_paths: Sequence[Sequence[str]],
    coda_proj_paths: Sequence[Sequence[str]],
) -> Tuple[Dict[int, PrefoldedPass], List[Dict[str, PrefoldedLoRA]], Dict[str, torch.Tensor]]:
    normalized: Dict[str, torch.Tensor] = {}
    has_entry = cfg.mode == "gated_workspace" and (
        "workspace_entry.entry_a" in tensors or "workspace_entry.entry_a_t" in tensors
    )
    if has_entry:
        norm_s_w = _require_tensor(tensors, "workspace_entry.norm_s.weight").contiguous()
        norm_a_w = _require_tensor(tensors, "workspace_entry.norm_a.weight").contiguous()
        entry_a = _get_kernel_mat(tensors, "workspace_entry.entry_a", "workspace_entry.entry_a_t")
        entry_b = _get_kernel_mat(tensors, "workspace_entry.entry_b", "workspace_entry.entry_b_t")
        normalized["workspace_entry.norm_s.weight"] = norm_s_w
        normalized["workspace_entry.norm_a.weight"] = norm_a_w
        normalized["workspace_entry.entry_a"] = entry_a
        normalized["workspace_entry.entry_b"] = entry_b
    else:
        norm_s_w = norm_a_w = entry_a = entry_b = None

    core_len = cfg.core_len
    if len(core_proj_paths) != core_len:
        raise ValueError(f"Manifest core_proj_paths length ({len(core_proj_paths)}) != core_len ({core_len})")

    shared_mixer_norm: List[torch.Tensor] = []
    shared_mix_a: List[torch.Tensor] = []
    shared_mix_b: List[torch.Tensor] = []
    shared_core_a: List[Dict[str, torch.Tensor]] = []
    for step_idx in range(core_len):
        nw = _require_tensor(tensors, f"core_steps.{step_idx}.mixer.norm.weight").contiguous()
        ma = _get_kernel_mat(
            tensors,
            f"core_steps.{step_idx}.mixer.mix_a",
            f"core_steps.{step_idx}.mixer.mix_a_t",
        )
        mb = _get_kernel_mat(
            tensors,
            f"core_steps.{step_idx}.mixer.mix_b",
            f"core_steps.{step_idx}.mixer.mix_b_t",
        )
        normalized[f"core_steps.{step_idx}.mixer.norm.weight"] = nw
        normalized[f"core_steps.{step_idx}.mixer.mix_a"] = ma
        normalized[f"core_steps.{step_idx}.mixer.mix_b"] = mb
        shared_mixer_norm.append(nw)
        shared_mix_a.append(ma)
        shared_mix_b.append(mb)

        step_a: Dict[str, torch.Tensor] = {}
        for proj_path in core_proj_paths[step_idx]:
            la = _get_kernel_mat(
                tensors,
                f"core_steps.{step_idx}.layer.{proj_path}.lora_a",
                f"core_steps.{step_idx}.layer.{proj_path}.lora_a_t",
            )
            normalized[f"core_steps.{step_idx}.layer.{proj_path}.lora_a"] = la
            step_a[proj_path] = la
        shared_core_a.append(step_a)

    passes: Dict[int, PrefoldedPass] = {}
    for p in range(1, num_passes):
        p_idx = p - 1
        rem_idx = num_passes - 1 - p

        entry_view: Optional[PrefoldedEntry] = None
        if has_entry:
            assert norm_s_w is not None and norm_a_w is not None
            assert entry_a is not None and entry_b is not None
            gs_eff = _require_tensor(tensors, f"passes.{p}.workspace_entry.gs_eff").contiguous()
            gm_eff = _require_tensor(tensors, f"passes.{p}.workspace_entry.gm_eff").contiguous()
            normalized[f"passes.{p}.workspace_entry.gs_eff"] = gs_eff
            normalized[f"passes.{p}.workspace_entry.gm_eff"] = gm_eff
            entry_view = PrefoldedEntry(
                norm_s_weight=norm_s_w,
                norm_a_weight=norm_a_w,
                entry_a=entry_a,
                entry_b=entry_b,
                gs_eff=gs_eff,
                gm_eff=gm_eff,
            )

        res_key = f"passes.{p}.residual_gate"
        res_gate = tensors.get(res_key)
        if res_gate is not None:
            res_gate = res_gate.contiguous()
            normalized[res_key] = res_gate

        mixers: List[PrefoldedMixer] = []
        core_loras: List[Dict[str, PrefoldedLoRA]] = []
        for step_idx in range(core_len):
            g_eff = _require_tensor(tensors, f"passes.{p}.core_steps.{step_idx}.mixer.g_eff").contiguous()
            dk_eff = _require_tensor(tensors, f"passes.{p}.core_steps.{step_idx}.mixer.dk_eff").contiguous()
            normalized[f"passes.{p}.core_steps.{step_idx}.mixer.g_eff"] = g_eff
            normalized[f"passes.{p}.core_steps.{step_idx}.mixer.dk_eff"] = dk_eff
            mixers.append(
                PrefoldedMixer(
                    norm_weight=shared_mixer_norm[step_idx],
                    mix_a=shared_mix_a[step_idx],
                    mix_b=shared_mix_b[step_idx],
                    g_eff=g_eff,
                    dk_eff=dk_eff,
                )
            )
            step_loras: Dict[str, PrefoldedLoRA] = {}
            for proj_path in core_proj_paths[step_idx]:
                lb = _get_kernel_mat(
                    tensors,
                    f"passes.{p}.core_steps.{step_idx}.layer.{proj_path}.lora_b_eff",
                    f"passes.{p}.core_steps.{step_idx}.layer.{proj_path}.lora_b_eff_t",
                )
                normalized[f"passes.{p}.core_steps.{step_idx}.layer.{proj_path}.lora_b_eff"] = lb
                step_loras[proj_path] = PrefoldedLoRA(
                    a=shared_core_a[step_idx][proj_path],
                    b_eff=lb,
                )
            core_loras.append(step_loras)

        passes[p] = PrefoldedPass(
            pass_idx=p,
            p_idx=p_idx,
            rem_idx=rem_idx,
            workspace_entry=entry_view,
            mixers=mixers,
            core_loras=core_loras,
            residual_gate=res_gate,
        )

    coda_loras: List[Dict[str, PrefoldedLoRA]] = []
    for coda_idx, proj_list in enumerate(coda_proj_paths):
        bank_loras: Dict[str, PrefoldedLoRA] = {}
        for proj_path in proj_list:
            la = _get_kernel_mat(
                tensors,
                f"coda.{coda_idx}.{proj_path}.lora_a",
                f"coda.{coda_idx}.{proj_path}.lora_a_t",
            )
            lb = _get_kernel_mat(
                tensors,
                f"coda.{coda_idx}.{proj_path}.lora_b_eff",
                f"coda.{coda_idx}.{proj_path}.lora_b_eff_t",
            )
            normalized[f"coda.{coda_idx}.{proj_path}.lora_a"] = la
            normalized[f"coda.{coda_idx}.{proj_path}.lora_b_eff"] = lb
            bank_loras[proj_path] = PrefoldedLoRA(a=la, b_eff=lb)
        coda_loras.append(bank_loras)

    return passes, coda_loras, normalized


def _collect_folded_tensors(
    adapter_obj: FlashLoopAdapter,
    *,
    num_passes: int,
    mat_dtype: torch.dtype,
    vec_dtype: torch.dtype,
    layout: str,
    device: Optional[Union[str, torch.device]] = "cpu",
) -> Tuple[Dict[str, torch.Tensor], List[List[str]], List[List[str]]]:
    cfg = adapter_obj.cfg
    T = int(num_passes)
    max_slot = cfg.max_trained_slot
    is_transposed = layout == "transposed"
    suffix = "_t" if is_transposed else ""
    dev = torch.device(device) if device is not None else None

    def _finish(t: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        out = t.detach().float().to(target_dtype)
        if dev is not None:
            out = out.to(device=dev)
        return out.contiguous()

    def _finish_mat(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().float()
        if is_transposed:
            out = out.t()
        out = out.to(mat_dtype)
        if dev is not None:
            out = out.to(device=dev)
        return out.contiguous()

    tensors: Dict[str, torch.Tensor] = {}

    we = adapter_obj.workspace_entry
    if we is not None:
        tensors["workspace_entry.norm_s.weight"] = _finish(we.norm_s.weight, vec_dtype)
        tensors["workspace_entry.norm_a.weight"] = _finish(we.norm_a.weight, vec_dtype)
        tensors[f"workspace_entry.entry_a{suffix}"] = _finish_mat(we.entry_a)
        tensors[f"workspace_entry.entry_b{suffix}"] = _finish_mat(we.entry_b)

    core_proj_paths: List[List[str]] = []
    for step_idx, step in enumerate(adapter_obj.core_steps):
        mixer = step.mixer  # type: ignore[union-attr]
        tensors[f"core_steps.{step_idx}.mixer.norm.weight"] = _finish(mixer.norm.weight, vec_dtype)
        tensors[f"core_steps.{step_idx}.mixer.mix_a{suffix}"] = _finish_mat(mixer.mix_a)
        tensors[f"core_steps.{step_idx}.mixer.mix_b{suffix}"] = _finish_mat(mixer.mix_b)

        bank: LayerLoRABank = step.layer  # type: ignore[assignment]
        active_paths: List[str] = []
        for proj_path in bank.proj_paths:
            lora = bank.get(proj_path)
            if lora is None or lora.rank <= 0:
                continue
            active_paths.append(proj_path)
            tensors[f"core_steps.{step_idx}.layer.{proj_path}.lora_a{suffix}"] = _finish_mat(lora.lora_a)
        core_proj_paths.append(active_paths)

    for p in range(1, T):
        p_idx = p - 1
        rem_idx = T - 1 - p

        if we is not None:
            we_folded = we.fold_for_pass(p_idx, rem_idx, max_slot)
            tensors[f"passes.{p}.workspace_entry.gs_eff"] = _finish(we_folded["gs_eff"], vec_dtype)
            tensors[f"passes.{p}.workspace_entry.gm_eff"] = _finish(we_folded["gm_eff"], vec_dtype)

        if adapter_obj.residual_gates is not None:
            r_idx = _clamp_slot(p_idx, len(adapter_obj.residual_gates), max_slot)
            tensors[f"passes.{p}.residual_gate"] = _finish(adapter_obj.residual_gates[r_idx], vec_dtype)

        for step_idx, step in enumerate(adapter_obj.core_steps):
            mx_folded = step.mixer.fold_for_pass(p_idx, rem_idx, max_slot)  # type: ignore[union-attr]
            tensors[f"passes.{p}.core_steps.{step_idx}.mixer.g_eff"] = _finish(mx_folded["g_eff"], vec_dtype)
            tensors[f"passes.{p}.core_steps.{step_idx}.mixer.dk_eff"] = _finish(mx_folded["dk_eff"], vec_dtype)

            bank = step.layer  # type: ignore[assignment]
            for proj_path in core_proj_paths[step_idx]:
                lora = bank.get(proj_path)
                assert lora is not None
                _, b_eff_t = lora.fold_for_pass(p_idx, rem_idx, max_slot, dtype=mat_dtype)
                b_mat = b_eff_t if is_transposed else b_eff_t.t()
                if dev is not None:
                    b_mat = b_mat.to(device=dev)
                tensors[f"passes.{p}.core_steps.{step_idx}.layer.{proj_path}.lora_b_eff{suffix}"] = (
                    b_mat.detach().contiguous()
                )

    coda_proj_paths: List[List[str]] = []
    for coda_idx, bank_mod in enumerate(adapter_obj.coda):
        bank = bank_mod  # type: ignore[assignment]
        active_coda_paths: List[str] = []
        for proj_path in bank.proj_paths:
            lora = bank.get(proj_path)
            if lora is None or lora.rank <= 0:
                continue
            active_coda_paths.append(proj_path)
            a_t, b_eff_t = lora.fold_for_pass(None, None, None, dtype=mat_dtype)
            a_mat = a_t if is_transposed else a_t.t()
            b_mat = b_eff_t if is_transposed else b_eff_t.t()
            if dev is not None:
                a_mat = a_mat.to(device=dev)
                b_mat = b_mat.to(device=dev)
            tensors[f"coda.{coda_idx}.{proj_path}.lora_a{suffix}"] = a_mat.detach().contiguous()
            tensors[f"coda.{coda_idx}.{proj_path}.lora_b_eff{suffix}"] = b_mat.detach().contiguous()
        coda_proj_paths.append(active_coda_paths)

    return tensors, core_proj_paths, coda_proj_paths


# -----------------------------------------------------------------------------
# In-memory Folding, Export & Load API
# -----------------------------------------------------------------------------


@torch.no_grad()
def prefold_adapter(
    adapter: FlashLoopAdapter,
    *,
    num_passes: Optional[int] = None,
    dtype: Union[torch.dtype, str] = torch.bfloat16,
    gate_dtype: Union[torch.dtype, str] = torch.float32,
    device: Optional[Union[str, torch.device]] = None,
    check_finite: bool = False,
) -> PrefoldedSidecar:
    """Fold an in-memory ``FlashLoopAdapter`` directly into a kernel-layout ``PrefoldedSidecar``."""
    cfg = adapter.cfg
    T = int(cfg.num_passes if num_passes is None else num_passes)
    if T < 2:
        raise ValueError(f"num_passes must be >= 2 for pre-folded sidecar (got {T})")
    if T > cfg.max_passes:
        raise ValueError(f"num_passes={T} exceeds cfg.max_passes={cfg.max_passes}")

    mat_dtype = _parse_dtype(dtype)
    vec_dtype = _parse_dtype(gate_dtype)
    target_dev = device
    if target_dev is None:
        first_param = next(adapter.parameters(), None)
        target_dev = first_param.device if first_param is not None else "cpu"

    tensors, core_proj_paths, coda_proj_paths = _collect_folded_tensors(
        adapter,
        num_passes=T,
        mat_dtype=mat_dtype,
        vec_dtype=vec_dtype,
        layout="kernel",
        device=target_dev,
    )
    if check_finite:
        _validate_finite(tensors)

    passes, coda_loras, normalized = _build_sidecar_views(
        tensors,
        cfg=cfg,
        num_passes=T,
        core_proj_paths=core_proj_paths,
        coda_proj_paths=coda_proj_paths,
    )
    manifest: Dict[str, Any] = {
        "format": PREFOLD_FORMAT,
        "schema_version": PREFOLD_SCHEMA_VERSION,
        "arch": str(cfg.arch_name or DEFAULT_ARCH_NAME),
        "geometry_id": cfg.geometry_id,
        "num_passes": T,
        "extra_passes": list(range(1, T)),
        "dtype": _dtype_to_str(mat_dtype),
        "gate_dtype": _dtype_to_str(vec_dtype),
        "weight_layout": "kernel",
        "core_start": cfg.core_start,
        "core_end": cfg.core_end,
        "core_len": cfg.core_len,
        "coda_lora_layers": len(coda_proj_paths),
        "max_trained_slot": cfg.max_trained_slot,
        "num_tensors": len(normalized),
        "num_params": sum(int(t.numel()) for t in normalized.values()),
        "core_proj_paths": core_proj_paths,
        "coda_proj_paths": coda_proj_paths,
        "loop_config": cfg.to_dict(),
        "kernel_contract": {
            "hc_loop_mix": "sm121_hc_loop_mix",
            "batched_lora": "sm121_batched_lora",
            "gs_eff_pre_tanh": True,
            "lora_b_pre_scaled": True,
            "weight_layout": "kernel",
            "weights_transposed_for_x_at_w": False,
        },
    }
    return PrefoldedSidecar(
        config=cfg,
        num_passes=T,
        dtype=mat_dtype,
        gate_dtype=vec_dtype,
        passes=passes,
        coda_loras=coda_loras,
        manifest=manifest,
        tensors=normalized,
        weight_layout="kernel",
        path=None,
    )


@torch.no_grad()
def export_prefolded_sidecar(
    adapter: Union[FlashLoopAdapter, str, Path],
    out_path: Union[str, Path],
    *,
    num_passes: int = 2,
    dtype: Union[torch.dtype, str] = torch.bfloat16,
    gate_dtype: Union[torch.dtype, str] = torch.float32,
    layout: str = "kernel",
    check_finite: bool = True,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """Export a zero-dispatch pre-folded serving sidecar ``<out_path>.safetensors`` + ``.json``.

    ``layout="kernel"`` (default) stores 2D matrices directly as contiguous ``[r, in]`` / ``[out, r]``
    matching ``sm121_hc_loop_mix`` and ``sm121_batched_lora``. ``layout="transposed"`` preserves the
    legacy ``[in, r]`` / ``[r, out]`` representation.
    """
    norm_layout = str(layout).strip().lower()
    if norm_layout not in VALID_PREFOLD_LAYOUTS:
        raise ValueError(f"Unsupported prefold layout {layout!r}; expected one of {VALID_PREFOLD_LAYOUTS}")

    source_ckpt_path: Optional[str] = None
    if isinstance(adapter, (str, Path)):
        source_ckpt_path = str(adapter)
        cfg_loaded, _, _ = load_adapter(adapter, device="cpu")
        loaded_adapter = FlashLoopAdapter(cfg_loaded)
        load_adapter(adapter, adapter=loaded_adapter, strict=True, device="cpu")
        loaded_adapter.eval()
        adapter_obj = loaded_adapter
    elif isinstance(adapter, FlashLoopAdapter):
        adapter_obj = adapter
    else:
        raise TypeError(f"adapter must be a FlashLoopAdapter or checkpoint path, got {type(adapter).__name__}")

    cfg = adapter_obj.cfg
    T = int(num_passes)
    if T < 2:
        raise ValueError(f"num_passes must be >= 2 for pre-folded serving sidecar (got {T})")
    if T > cfg.max_passes:
        raise ValueError(f"num_passes={T} exceeds cfg.max_passes={cfg.max_passes}")

    mat_dtype = _parse_dtype(dtype)
    vec_dtype = _parse_dtype(gate_dtype)
    max_slot = cfg.max_trained_slot
    arch_name = str(cfg.arch_name or DEFAULT_ARCH_NAME)

    tensors, core_proj_paths, coda_proj_paths = _collect_folded_tensors(
        adapter_obj,
        num_passes=T,
        mat_dtype=mat_dtype,
        vec_dtype=vec_dtype,
        layout=norm_layout,
        device="cpu",
    )

    if check_finite:
        _validate_finite(tensors)

    sf_path, json_path = _resolve_paths(out_path)
    sf_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = PREFOLD_FORMAT if norm_layout == "kernel" else PREFOLD_LEGACY_FORMAT
    schema_v = PREFOLD_SCHEMA_VERSION if norm_layout == "kernel" else 1

    header_manifest = {
        "core_proj_paths": core_proj_paths,
        "coda_proj_paths": coda_proj_paths,
        "max_trained_slot": max_slot,
        "weight_layout": norm_layout,
    }
    header_meta: Dict[str, str] = {
        "format": fmt,
        "schema_version": str(schema_v),
        "arch": arch_name,
        "geometry_id": str(cfg.geometry_id or "custom"),
        "num_passes": str(T),
        "dtype": _dtype_to_str(mat_dtype),
        "gate_dtype": _dtype_to_str(vec_dtype),
        "weight_layout": norm_layout,
        "loop_config_json": json.dumps(cfg.to_dict(), separators=(",", ":")),
        "manifest_json": json.dumps(header_manifest, separators=(",", ":")),
    }
    if extra_meta:
        header_meta["extra_json"] = json.dumps(extra_meta, separators=(",", ":"))

    save_file(tensors, str(sf_path), metadata=header_meta)
    byte_size = int(sf_path.stat().st_size)

    manifest: Dict[str, Any] = {
        "format": fmt,
        "schema_version": schema_v,
        "arch": arch_name,
        "geometry_id": cfg.geometry_id,
        "num_passes": T,
        "extra_passes": list(range(1, T)),
        "dtype": _dtype_to_str(mat_dtype),
        "gate_dtype": _dtype_to_str(vec_dtype),
        "weight_layout": norm_layout,
        "core_start": cfg.core_start,
        "core_end": cfg.core_end,
        "core_len": cfg.core_len,
        "coda_lora_layers": len(coda_proj_paths),
        "max_trained_slot": max_slot,
        "num_tensors": len(tensors),
        "num_params": sum(int(t.numel()) for t in tensors.values()),
        "byte_size": byte_size,
        "core_proj_paths": core_proj_paths,
        "coda_proj_paths": coda_proj_paths,
        "loop_config": cfg.to_dict(),
        "kernel_contract": {
            "hc_loop_mix": "sm121_hc_loop_mix",
            "batched_lora": "sm121_batched_lora",
            "gs_eff_pre_tanh": True,
            "lora_b_pre_scaled": True,
            "weight_layout": norm_layout,
            "weights_transposed_for_x_at_w": norm_layout == "transposed",
        },
    }
    if source_ckpt_path is not None:
        manifest["source_checkpoint"] = source_ckpt_path
    if extra_meta:
        manifest["extra"] = dict(extra_meta)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return sf_path


def is_prefolded_sidecar(path: Union[str, Path]) -> bool:
    """Return True iff ``path`` points to a valid ``flash_loop_prefold_v1/v2`` sidecar."""
    sf_path, json_path = _resolve_paths(path)
    if not sf_path.exists():
        return False
    try:
        with safe_open(str(sf_path), framework="pt", device="cpu") as f:
            hdr = dict(f.metadata() or {})
        fmt = str(hdr.get("format") or "")
        if fmt in PREFOLD_SUPPORTED_FORMATS:
            return True
    except Exception:
        return False
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
            return str(manifest.get("format") or "") in PREFOLD_SUPPORTED_FORMATS
        except Exception:
            return False
    return False


def inspect_prefolded_sidecar(path: Union[str, Path]) -> Dict[str, Any]:
    """Read pre-folded sidecar metadata and ``LoopConfig`` without materializing tensors."""
    sf_path, json_path = _resolve_paths(path)
    if not sf_path.exists():
        raise FileNotFoundError(f"Prefolded sidecar not found: {sf_path}")
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        hdr = dict(f.metadata() or {})
        keys = list(f.keys())
    manifest: Dict[str, Any] = {}
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    fmt = str(hdr.get("format") or manifest.get("format") or "")
    if fmt not in PREFOLD_SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported prefolded sidecar format {fmt!r}; expected one of {PREFOLD_SUPPORTED_FORMATS}"
        )
    arch = str(hdr.get("arch") or manifest.get("arch") or DEFAULT_ARCH_NAME)
    cfg: Optional[LoopConfig] = None
    if "loop_config_json" in hdr:
        raw_lc = json.loads(hdr["loop_config_json"])
        if "arch_name" not in raw_lc and arch:
            raw_lc["arch_name"] = arch
        cfg = LoopConfig.from_dict(raw_lc)
    elif "loop_config" in manifest:
        raw_lc = dict(manifest["loop_config"])
        if "arch_name" not in raw_lc and arch:
            raw_lc["arch_name"] = arch
        cfg = LoopConfig.from_dict(raw_lc)
    num_passes = int(hdr.get("num_passes") or manifest.get("num_passes") or (cfg.num_passes if cfg else 1))
    return {
        "path": str(sf_path),
        "format": fmt,
        "arch": arch,
        "config": cfg,
        "num_passes": num_passes,
        "num_tensors": len(keys),
        "byte_size": int(sf_path.stat().st_size),
        "weight_layout": str(hdr.get("weight_layout") or manifest.get("weight_layout") or "transposed"),
        "manifest": manifest,
    }


def load_prefolded_sidecar(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    *,
    expected_arch: Optional[str] = None,
    check_finite: bool = False,
) -> PrefoldedSidecar:
    """Load a pre-folded serving sidecar ``.safetensors`` + ``.json`` into kernel-layout views.

    Seamlessly loads both ``v2`` (``layout="kernel"``) and legacy ``v1`` (``layout="transposed"``)
    sidecars, normalizing legacy matrices to contiguous kernel layout once at load time.
    """
    sf_path, json_path = _resolve_paths(path)
    if not sf_path.exists():
        raise FileNotFoundError(f"Prefolded sidecar not found: {sf_path}")

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        hdr = dict(f.metadata() or {})

    manifest: Dict[str, Any] = {}
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    fmt = str(hdr.get("format") or manifest.get("format") or "")
    if fmt not in PREFOLD_SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported prefolded sidecar format {fmt!r}; expected one of {PREFOLD_SUPPORTED_FORMATS}"
        )

    arch = str(hdr.get("arch") or manifest.get("arch") or DEFAULT_ARCH_NAME)
    if not arch:
        raise ValueError(f"Prefolded sidecar {sf_path} has empty arch metadata")
    if expected_arch is not None and arch != expected_arch:
        raise ValueError(f"Unsupported prefolded sidecar arch {arch!r}; expected {expected_arch!r}")

    if "loop_config_json" in hdr:
        raw_lc = json.loads(hdr["loop_config_json"])
        if "arch_name" not in raw_lc and arch:
            raw_lc["arch_name"] = arch
        cfg = LoopConfig.from_dict(raw_lc)
    elif "loop_config" in manifest:
        cfg = LoopConfig.from_metadata(manifest)
    else:
        raise ValueError(f"No loop_config found in prefolded sidecar {sf_path}")

    num_passes = int(hdr.get("num_passes", manifest.get("num_passes", 0)))
    if num_passes < 2:
        raise ValueError(f"Invalid num_passes={num_passes} in prefolded sidecar {sf_path}")

    mat_dtype = _parse_dtype(hdr.get("dtype", manifest.get("dtype", "bfloat16")))
    vec_dtype = _parse_dtype(hdr.get("gate_dtype", manifest.get("gate_dtype", "float32")))

    hdr_manifest: Dict[str, Any] = json.loads(hdr["manifest_json"]) if "manifest_json" in hdr else {}
    core_proj_paths: List[List[str]] = list(
        manifest.get("core_proj_paths") or hdr_manifest.get("core_proj_paths") or []
    )
    coda_proj_paths: List[List[str]] = list(
        manifest.get("coda_proj_paths") or hdr_manifest.get("coda_proj_paths") or []
    )
    if not core_proj_paths:
        core_proj_paths = [
            list(cfg.projection_dims_for_layer(lid).keys()) for lid in range(cfg.core_start, cfg.core_end)
        ]
    if not coda_proj_paths and cfg.coda_lora_layers > 0:
        coda_proj_paths = [
            list(cfg.projection_dims_for_layer(cfg.core_end + off).keys()) for off in range(cfg.coda_lora_layers)
        ]

    tensors = load_file(str(sf_path), device=str(device))
    if check_finite:
        _validate_finite(tensors)

    passes, coda_loras, normalized = _build_sidecar_views(
        tensors,
        cfg=cfg,
        num_passes=num_passes,
        core_proj_paths=core_proj_paths,
        coda_proj_paths=coda_proj_paths,
    )

    if not manifest:
        manifest = {
            "format": fmt,
            "schema_version": int(hdr.get("schema_version", PREFOLD_SCHEMA_VERSION)),
            "arch": arch,
            "geometry_id": cfg.geometry_id,
            "num_passes": num_passes,
            "extra_passes": list(range(1, num_passes)),
            "dtype": _dtype_to_str(mat_dtype),
            "gate_dtype": _dtype_to_str(vec_dtype),
            "weight_layout": "kernel",
            "core_start": cfg.core_start,
            "core_end": cfg.core_end,
            "core_len": cfg.core_len,
            "coda_lora_layers": len(coda_proj_paths),
            "max_trained_slot": cfg.max_trained_slot,
            "num_tensors": len(normalized),
            "num_params": sum(int(t.numel()) for t in normalized.values()),
            "byte_size": int(sf_path.stat().st_size),
            "core_proj_paths": core_proj_paths,
            "coda_proj_paths": coda_proj_paths,
            "loop_config": cfg.to_dict(),
        }

    return PrefoldedSidecar(
        config=cfg,
        num_passes=num_passes,
        dtype=mat_dtype,
        gate_dtype=vec_dtype,
        passes=passes,
        coda_loras=coda_loras,
        manifest=manifest,
        tensors=normalized,
        weight_layout="kernel",
        path=sf_path,
    )


# -----------------------------------------------------------------------------
# Reference zero-dispatch serving execution helpers
# -----------------------------------------------------------------------------


def apply_prefolded_entry(
    sidecar_or_entry: Union[PrefoldedSidecar, PrefoldedEntry, Mapping[str, torch.Tensor]],
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    *,
    pass_idx: Optional[int] = None,
    hc_count: Optional[int] = None,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """Apply pre-folded ``HCWorkspaceEntry`` for extra pass ``pass_idx >= 1`` (zero gate indexing)."""
    if isinstance(sidecar_or_entry, PrefoldedSidecar):
        if pass_idx is None:
            raise ValueError("pass_idx must be provided when calling apply_prefolded_entry with a PrefoldedSidecar")
        if pass_idx <= 0:
            return anchor
        cfg = sidecar_or_entry.config
        eff_hc = cfg.hc_count if hc_count is None else int(hc_count)
        eff_eps = cfg.rms_norm_eps if eps is None else float(eps)
        if cfg.mode == "anchor_reset":
            return anchor
        if cfg.mode == "residual_refine":
            return s_prev
        entry = sidecar_or_entry.get_entry(pass_idx)
        if entry is None:
            raise ValueError(f"Prefolded sidecar has no workspace_entry for mode={cfg.mode!r}")
    elif isinstance(sidecar_or_entry, PrefoldedEntry):
        entry = sidecar_or_entry
        eff_hc = 1 if hc_count is None else int(hc_count)
        eff_eps = 1e-6 if eps is None else float(eps)
    elif isinstance(sidecar_or_entry, Mapping):
        ea = (
            sidecar_or_entry["entry_a"]
            if "entry_a" in sidecar_or_entry
            else sidecar_or_entry["entry_a_t"].t().contiguous()
        )
        eb = (
            sidecar_or_entry["entry_b"]
            if "entry_b" in sidecar_or_entry
            else sidecar_or_entry["entry_b_t"].t().contiguous()
        )
        entry = PrefoldedEntry(
            norm_s_weight=sidecar_or_entry["norm_s.weight"],
            norm_a_weight=sidecar_or_entry["norm_a.weight"],
            entry_a=ea,
            entry_b=eb,
            gs_eff=sidecar_or_entry["gs_eff"],
            gm_eff=sidecar_or_entry["gm_eff"],
        )
        eff_hc = 1 if hc_count is None else int(hc_count)
        eff_eps = 1e-6 if eps is None else float(eps)
    else:
        raise TypeError(f"Unsupported sidecar_or_entry type: {type(sidecar_or_entry).__name__}")

    orig_dtype = anchor.dtype
    af = anchor.float()
    sf = s_prev.float()
    ns = _grouped_rmsnorm_fp32(sf, entry.norm_s_weight, hc_count=eff_hc, eps=eff_eps)
    na = _grouped_rmsnorm_fp32(af, entry.norm_a_weight, hc_count=eff_hc, eps=eff_eps)
    s_hat = ns * rms_per_stream(af, eff_hc, eps=eff_eps)

    cat = torch.cat([ns, na], dim=-1)
    mat_dtype = entry.entry_a.dtype
    delta = ((cat.to(mat_dtype) @ entry.entry_a.t()) @ entry.entry_b.t()).float()

    out = af + entry.gs_eff.float() * (s_hat - af) + entry.gm_eff.float() * delta
    return out.to(orig_dtype)


def apply_prefolded_mixer(
    sidecar_or_mixer: Union[PrefoldedSidecar, PrefoldedMixer, Mapping[str, torch.Tensor]],
    x: torch.Tensor,
    m_prev: torch.Tensor,
    *,
    step_idx: Optional[int] = None,
    pass_idx: Optional[int] = None,
    hc_count: Optional[int] = None,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """Apply pre-folded ``HCCrossPassMixer`` for core step ``step_idx`` and pass ``pass_idx >= 1``."""
    if isinstance(sidecar_or_mixer, PrefoldedSidecar):
        if pass_idx is not None and pass_idx <= 0:
            return x
        if step_idx is None or pass_idx is None:
            raise ValueError(
                "step_idx and pass_idx must be provided when calling apply_prefolded_mixer with a PrefoldedSidecar"
            )
        cfg = sidecar_or_mixer.config
        eff_hc = cfg.hc_count if hc_count is None else int(hc_count)
        eff_eps = cfg.rms_norm_eps if eps is None else float(eps)
        mixer = sidecar_or_mixer.get_mixer(step_idx, pass_idx)
    elif isinstance(sidecar_or_mixer, PrefoldedMixer):
        mixer = sidecar_or_mixer
        eff_hc = 1 if hc_count is None else int(hc_count)
        eff_eps = 1e-6 if eps is None else float(eps)
    elif isinstance(sidecar_or_mixer, Mapping):
        ma = (
            sidecar_or_mixer["mix_a"]
            if "mix_a" in sidecar_or_mixer
            else sidecar_or_mixer["mix_a_t"].t().contiguous()
        )
        mb = (
            sidecar_or_mixer["mix_b"]
            if "mix_b" in sidecar_or_mixer
            else sidecar_or_mixer["mix_b_t"].t().contiguous()
        )
        mixer = PrefoldedMixer(
            norm_weight=sidecar_or_mixer["norm.weight"],
            mix_a=ma,
            mix_b=mb,
            g_eff=sidecar_or_mixer["g_eff"],
            dk_eff=sidecar_or_mixer["dk_eff"],
        )
        eff_hc = 1 if hc_count is None else int(hc_count)
        eff_eps = 1e-6 if eps is None else float(eps)
    else:
        raise TypeError(f"Unsupported sidecar_or_mixer type: {type(sidecar_or_mixer).__name__}")

    orig_dtype = x.dtype
    u = _grouped_rmsnorm_fp32(m_prev.float(), mixer.norm_weight, hc_count=eff_hc, eps=eff_eps)
    mat_dtype = mixer.mix_a.dtype
    delta = ((u.to(mat_dtype) @ mixer.mix_a.t()) @ mixer.mix_b.t()).float()
    xf = x.float()
    out = xf + mixer.dk_eff.float() * xf + mixer.g_eff.float() * delta
    return out.to(orig_dtype)


def apply_prefolded_lora(
    sidecar_or_lora: Union[PrefoldedSidecar, PrefoldedLoRA, Tuple[torch.Tensor, torch.Tensor]],
    x: torch.Tensor,
    *,
    step_idx: Optional[int] = None,
    coda_idx: Optional[int] = None,
    proj_path: Optional[str] = None,
    pass_idx: Optional[int] = None,
    base_out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Compute pre-folded LoRA delta ``(x @ a.t()) @ b_eff.t()`` (optionally adding onto ``base_out``)."""
    if isinstance(sidecar_or_lora, PrefoldedSidecar):
        if proj_path is None:
            raise ValueError("proj_path must be provided when calling apply_prefolded_lora with a PrefoldedSidecar")
        if coda_idx is not None:
            lora = sidecar_or_lora.get_coda_lora(coda_idx, proj_path)
            if lora is None:
                raise KeyError(f"Coda LoRA not found for coda_idx={coda_idx}, proj_path={proj_path!r}")
        else:
            if step_idx is None or pass_idx is None:
                raise ValueError(
                    "step_idx and pass_idx (or coda_idx) must be provided when calling apply_prefolded_lora "
                    "with a PrefoldedSidecar"
                )
            lora = sidecar_or_lora.get_core_lora(step_idx, proj_path, pass_idx)
            if lora is None:
                raise KeyError(
                    f"Core LoRA not found for step_idx={step_idx}, proj_path={proj_path!r}, pass_idx={pass_idx}"
                )
        a_t, b_eff_t = lora.a.t(), lora.b_eff.t()
    elif isinstance(sidecar_or_lora, PrefoldedLoRA):
        a_t, b_eff_t = sidecar_or_lora.a.t(), sidecar_or_lora.b_eff.t()
    elif isinstance(sidecar_or_lora, tuple) and len(sidecar_or_lora) == 2:
        a_mat, b_mat = sidecar_or_lora
        if a_mat.shape[0] == x.shape[-1]:
            a_t, b_eff_t = a_mat, b_mat
        else:
            a_t, b_eff_t = a_mat.t(), b_mat.t()
    else:
        raise TypeError(f"Unsupported sidecar_or_lora type: {type(sidecar_or_lora).__name__}")

    mat_dtype = a_t.dtype
    delta = (x.to(mat_dtype) @ a_t) @ b_eff_t
    target_dtype = (
        out_dtype if out_dtype is not None else (base_out.dtype if base_out is not None else x.dtype)
    )
    delta_cast = delta.to(target_dtype)
    return delta_cast if base_out is None else (base_out + delta_cast)


def apply_prefolded_residual_gate(
    sidecar_or_gate: Union[PrefoldedSidecar, torch.Tensor],
    x_out: torch.Tensor,
    m_prev: torch.Tensor,
    *,
    pass_idx: Optional[int] = None,
) -> torch.Tensor:
    """Apply pre-folded ``residual_refine`` gate for extra pass ``pass_idx >= 1``."""
    if isinstance(sidecar_or_gate, PrefoldedSidecar):
        if sidecar_or_gate.config.mode != "residual_refine" or pass_idx is None or pass_idx <= 0:
            return x_out
        gate = sidecar_or_gate.get_pass(pass_idx).residual_gate
        if gate is None:
            return x_out
    else:
        gate = sidecar_or_gate
    mf = m_prev.float()
    return (mf + gate.float() * (x_out.float() - mf)).to(x_out.dtype)


# -----------------------------------------------------------------------------
# CLI entrypoint
# -----------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a zero-dispatch pre-folded BF16 serving sidecar from an unfused FlashLoopAdapter checkpoint.",
    )
    parser.add_argument(
        "--in-ckpt",
        required=True,
        help="Path to input unfused adapter checkpoint (.safetensors).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for pre-folded serving sidecar (.safetensors + .json).",
    )
    parser.add_argument(
        "--passes",
        "--num-passes",
        dest="passes",
        type=int,
        default=2,
        help="Target total pass count T >= 2 (folds extra passes p = 1..T-1; default: 2).",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bf16", "bfloat16", "fp16", "float16", "fp32", "float32"),
        help="Storage dtype for 2D projection matrices (default: bfloat16).",
    )
    parser.add_argument(
        "--gate-dtype",
        default="float32",
        choices=("fp32", "float32", "bf16", "bfloat16", "fp16", "float16"),
        help="Storage dtype for compact 1D norms and folded gates (default: float32).",
    )
    parser.add_argument(
        "--layout",
        default="kernel",
        choices=VALID_PREFOLD_LAYOUTS,
        help="2D weight layout: 'kernel' ([r, in]/[out, r] for SM121 kernels, default) or 'transposed' (legacy v1).",
    )
    parser.add_argument(
        "--geometry",
        default=None,
        help="Optional fallback Geometry Docket preset (G0..G3) if input checkpoint lacks config metadata.",
    )
    parser.add_argument(
        "--max-passes",
        type=int,
        default=None,
        help="Optional override for cfg.max_passes when exporting T > cfg.max_passes.",
    )
    parser.add_argument(
        "--no-check-finite",
        action="store_true",
        help="Skip finiteness validation on input/output tensors.",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    in_path = Path(args.in_ckpt)
    info = inspect_checkpoint(in_path)
    cfg: Optional[LoopConfig] = info["config"]
    if cfg is None:
        if args.geometry is None:
            raise ValueError(
                f"Input checkpoint {in_path} has no LoopConfig metadata; pass --geometry (e.g. G1)."
            )
        cfg = LoopConfig.from_preset(args.geometry)

    if args.max_passes is not None and int(args.max_passes) > cfg.max_passes:
        cfg = cfg.with_overrides(max_passes=int(args.max_passes))

    adapter = FlashLoopAdapter(cfg)
    load_adapter(
        in_path,
        adapter=adapter,
        strict=True,
        device="cpu",
        check_finite=not args.no_check_finite,
    )
    adapter.eval()

    mat_dtype = _parse_dtype(args.dtype)
    vec_dtype = _parse_dtype(args.gate_dtype)
    out_sf = export_prefolded_sidecar(
        adapter,
        args.out,
        num_passes=int(args.passes),
        dtype=mat_dtype,
        gate_dtype=vec_dtype,
        layout=str(args.layout),
        check_finite=not args.no_check_finite,
        extra_meta={"source_checkpoint": str(in_path)},
    )
    in_bytes = int(info["byte_size"])
    out_bytes = int(out_sf.stat().st_size)
    ratio = (float(out_bytes) / float(in_bytes)) if in_bytes > 0 else 0.0

    summary = {
        "in_ckpt": str(in_path),
        "out_sidecar": str(out_sf),
        "out_manifest": str(out_sf.with_suffix(".json")),
        "arch": cfg.arch_name,
        "geometry_id": cfg.geometry_id,
        "num_passes": int(args.passes),
        "dtype": _dtype_to_str(mat_dtype),
        "gate_dtype": _dtype_to_str(vec_dtype),
        "layout": str(args.layout),
        "in_bytes": in_bytes,
        "out_bytes": out_bytes,
        "in_mb": round(in_bytes / 1e6, 2),
        "out_mb": round(out_bytes / 1e6, 2),
        "size_ratio": round(ratio, 4),
    }
    if args.json_summary:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Exported prefolded sidecar: {out_sf} "
            f"(arch={cfg.arch_name}, geometry={cfg.geometry_id}, T={args.passes}, layout={args.layout}, "
            f"dtype={summary['dtype']}, gate_dtype={summary['gate_dtype']}, "
            f"{summary['in_mb']:.2f} MB -> {summary['out_mb']:.2f} MB [{ratio * 100:.1f}%])"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
