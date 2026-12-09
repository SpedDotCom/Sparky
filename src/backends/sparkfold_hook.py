"""Model-agnostic recurrent-depth loop overlay wiring ``flash_loop`` into inference engines via ``EngineLayerHooks``.

Design invariants:
  1. **Zero-overhead T=1 stock bypass:** When disabled or ``num_passes <= 1`` (or on visible tokens
     under ``R1`` ``loop_span="think_only"``), ``looped_compute`` delegates directly to the stock
     single-pass path with zero adapter calls, zero LoRA math, and ``max_abs == 0.0``.
  2. **Isolated per-pass state (``LoopPassState``):** Extra passes ``p = 1..T-1`` own independent
     GDN ``conv``, double-buffered ``rec`` (for exact speculative ``gdn_replay`` rollback),
     ``cur``, ``scratch``, and ``proj`` buffers. QSA extra passes allocate independent
     ``(kc, ikc, pooled)`` slots under ``kv_mode="full_pass"`` and **0** full-prefix caches under
     ``kv_mode="shared_prefix"`` (``R1``), reading Pass-0's committed prefix KV read-only.
  3. **Exact additive LoRA slices:** Hooks target fused GDN input projections, attention projections
     (strictly leaving trailing indexer columns untouched), output projections, MoE router logits
     (before top-k, leaving trailing shared-expert gate column untouched), and standalone low-rank
     shared-expert / dense MLP branches.
  4. **Opt-in ThinkGuard hook (``SparkFoldThinkGuardHook``):** Disabled by default (``TF_THINK_GUARD=0``);
     parameterized via ``SpecialTokenProfile`` for model-agnostic structural close masking and
     progressive soft-landing bias.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import torch
import torch.nn.functional as F

from flash_loop.adapter import FlashLoopAdapter, LayerLoRABank
from flash_loop.checkpoint import inspect_checkpoint, load_adapter
from flash_loop.config import GEOMETRY_DOCKET, GEOMETRY_RATIOS, ArchProfile, LoopConfig
from flash_loop.guards import (
    EarlyExitConfig,
    EarlyExitDecision,
    EarlyExitState,
    ReasoningTagProfile,
    SpecialTokenProfile,
    ThinkCloseState,
    ThinkCloseTables,
    ThinkGuard,
    ThinkGuardAction,
    ThinkGuardConfig,
    ThinkGuardState,
    check_early_exit,
    mask_think_close_sample,
    mask_think_close_verify,
)
from flash_loop.prefold_export import (
    PREFOLD_SUPPORTED_FORMATS,
    PrefoldedEntry,
    PrefoldedLoRA,
    PrefoldedMixer,
    PrefoldedPass,
    PrefoldedSidecar,
    inspect_prefolded_sidecar,
    is_prefolded_sidecar,
    load_prefolded_sidecar,
    prefold_adapter,
)
from kernels.loader import (
    create_echolock_conditional_graph,
    fused_echolock_set_conditional,
    fused_hc_cross_pass_mixer,
    fused_hc_workspace_entry,
    fused_loopcd_hidden_blend,
    fused_pass_lora_add,
)


# =============================================================================
# 0. Pluggable EngineLayerHooks Protocol (zero hardcoded engine imports)
# =============================================================================


@runtime_checkable
class EngineLayerHooks(Protocol):
    """Protocol decoupling ``backends.sparkfold_hook`` from concrete inference engine internals."""

    kv_factory: Optional[Callable[[int, int, int, Union[str, torch.device], str], Any]]
    gdn_replay: Optional[Callable[..., Any]]
    embed: Optional[Callable[..., Any]]
    layer_forward: Optional[Callable[..., Any]]
    writeback: Optional[Callable[..., Any]]
    finish: Optional[Callable[..., Any]]


@dataclass
class RegisteredEngineHooks:
    """Concrete mutable container implementing ``EngineLayerHooks``."""

    kv_factory: Optional[Callable[[int, int, int, Union[str, torch.device], str], Any]] = None
    gdn_replay: Optional[Callable[..., Any]] = None
    embed: Optional[Callable[..., Any]] = None
    layer_forward: Optional[Callable[..., Any]] = None
    writeback: Optional[Callable[..., Any]] = None
    finish: Optional[Callable[..., Any]] = None


_ENGINE_HOOKS: Optional[EngineLayerHooks] = None


def register_engine_hooks(hooks: EngineLayerHooks) -> None:
    """Register backend-specific engine callbacks (called by engine integration bridges)."""
    global _ENGINE_HOOKS
    _ENGINE_HOOKS = hooks


def get_engine_hooks() -> Optional[EngineLayerHooks]:
    """Return currently registered ``EngineLayerHooks``, if any."""
    return _ENGINE_HOOKS


def clear_engine_hooks() -> None:
    """Clear registered ``EngineLayerHooks`` (useful for isolated unit testing)."""
    global _ENGINE_HOOKS
    _ENGINE_HOOKS = None


# =============================================================================
# 1. Environment parsing & SparkFoldLoopRuntime
# =============================================================================


def _parse_bool_env(raw: Optional[str], default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_optional_int(raw: Optional[str]) -> Optional[int]:
    if raw is None or raw.strip() == "":
        return None
    return int(raw.strip())


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None or raw.strip() == "":
        return None
    return float(raw.strip())


def _cfg_attr(cfg: Any, *names: str, default: Any = None) -> Any:
    """Read an attribute from either a ``LoopConfig`` or a SparkFold ``Config``."""
    if cfg is None:
        return default
    for name in names:
        if hasattr(cfg, name):
            val = getattr(cfg, name)
            if val is not None:
                return val
    return default


@dataclass
class LoopComputeStats:
    """Lightweight per-forward telemetry populated by ``looped_compute``."""

    bypassed: bool
    effective_passes: int
    passes_run: int
    top_k_per_pass: List[int] = field(default_factory=list)
    early_exit_decisions: List[EarlyExitDecision] = field(default_factory=list)
    loopcd_info: Dict[str, Any] = field(default_factory=dict)


class ThinkSpanTracker:
    """Zero-masking O(1) reasoning-span tracker for ``R1`` ``think_only`` routing."""

    def __init__(
        self,
        in_think: bool = False,
        *,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        token_profile: Optional[SpecialTokenProfile] = None,
    ) -> None:
        self.in_think: bool = bool(in_think)
        self.open_id: int = (
            int(open_id)
            if open_id is not None
            else (token_profile.open_id if token_profile is not None else -1)
        )
        self.close_id: int = (
            int(close_id)
            if close_id is not None
            else (token_profile.close_id if token_profile is not None else -1)
        )
        self.emitted_count: int = 0

    @classmethod
    def from_prompt_ids(
        cls,
        prompt_ids: Sequence[int],
        *,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        token_profile: Optional[SpecialTokenProfile] = None,
        tail_window: int = 32,
    ) -> "ThinkSpanTracker":
        eff_open = (
            int(open_id)
            if open_id is not None
            else (token_profile.open_id if token_profile is not None else -1)
        )
        eff_close = (
            int(close_id)
            if close_id is not None
            else (token_profile.close_id if token_profile is not None else -1)
        )
        tail = prompt_ids[-tail_window:] if prompt_ids else ()
        last_open = -1
        last_close = -1
        for i, tid in enumerate(tail):
            t = int(tid)
            if eff_open >= 0 and t == eff_open:
                last_open = i
            elif eff_close >= 0 and t == eff_close:
                last_close = i
        return cls(in_think=last_open > last_close, open_id=eff_open, close_id=eff_close)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        prompt_ids: Sequence[int] = (),
        *,
        tags: Optional[ReasoningTagProfile] = None,
        tail_window: int = 32,
    ) -> "ThinkSpanTracker":
        prof = SpecialTokenProfile.from_tokenizer(tokenizer, tags=tags)
        return cls.from_prompt_ids(prompt_ids, token_profile=prof, tail_window=tail_window)

    def reset(self, prompt_ids: Sequence[int] = (), *, tail_window: int = 32) -> None:
        fresh = self.from_prompt_ids(
            prompt_ids, open_id=self.open_id, close_id=self.close_id, tail_window=tail_window
        )
        self.in_think = fresh.in_think
        self.emitted_count = 0

    def note_tokens(self, tokens: Sequence[int]) -> bool:
        for raw_tid in tokens:
            tid = int(raw_tid)
            if self.close_id >= 0 and tid == self.close_id:
                self.in_think = False
            elif self.open_id >= 0 and tid == self.open_id and self.emitted_count == 0:
                self.in_think = True
            self.emitted_count += 1
        return self.in_think


class LoopKernelScratch:
    """Caller-owned static device scratch eliminating all ``at::empty`` inside looped CUDA graphs."""

    def __init__(
        self,
        max_rows: int,
        hc_hidden: int,
        hc_count: int,
        *,
        max_passes: int = 8,
        max_hc_rank: int = 64,
        max_lora_rank: int = 64,
        dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cpu",
    ) -> None:
        dev = torch.device(device)
        m = max(1, int(max_rows))
        h = int(hc_hidden)
        hc = max(1, int(hc_count))
        mp = max(2, int(max_passes))
        r_hc = max(1, int(max_hc_rank))
        r_lora = max(1, int(max_lora_rank))

        self.max_rows: int = m
        self.hc_hidden: int = h
        self.hc_count: int = hc
        self.max_passes: int = mp
        self.max_hc_rank: int = r_hc
        self.max_lora_rank: int = r_lora
        self.dtype: torch.dtype = dtype
        self.device: torch.device = dev

        self.anchor = torch.empty((m, h), dtype=dtype, device=dev)
        self.pass_outs = torch.empty((mp, m, h), dtype=dtype, device=dev)
        self.cd_prev = torch.empty((m, h), dtype=dtype, device=dev)
        self.cd_last = torch.empty((m, h), dtype=dtype, device=dev)
        self.cat = torch.empty((m, 2 * h), dtype=torch.float32, device=dev)
        self.u = torch.empty((m, h), dtype=torch.float32, device=dev)
        self.rms_a = torch.empty((m, hc), dtype=torch.float32, device=dev)
        self.inv_rms_s = torch.empty((m, hc), dtype=torch.float32, device=dev)
        self.z = torch.empty((m, r_hc), dtype=torch.float32, device=dev)
        self.lora_tmp = torch.empty((m, r_lora), dtype=torch.float32, device=dev)
        self.echolock_conv = torch.zeros((mp,), dtype=torch.int32, device=dev)
        self.echolock_ratio = torch.zeros((mp,), dtype=torch.float32, device=dev)

    def can_serve(self, rows: int, num_passes: int) -> bool:
        return int(rows) <= self.max_rows and int(num_passes) <= self.max_passes


class PrefoldedLoRABank:
    """Mapping view over ``Dict[str, PrefoldedLoRA]`` carrying static ``scratch_tmp`` for zero-alloc LoRA."""

    def __init__(
        self,
        loras: Mapping[str, PrefoldedLoRA],
        *,
        scratch_tmp: Optional[torch.Tensor] = None,
    ) -> None:
        self._loras: Mapping[str, PrefoldedLoRA] = loras
        self.scratch_tmp: Optional[torch.Tensor] = scratch_tmp

    def get(self, key: str, default: Any = None) -> Any:
        return self._loras.get(key, default)

    def __contains__(self, key: object) -> bool:
        return key in self._loras

    def __len__(self) -> int:
        return len(self._loras)


class SparkFoldLoopRuntime:
    """Runtime controller wiring ``LoopConfig``, pre-folded sidecars, and SM121 decode kernels into engines.

    Environment variables supported by ``from_env()``:
      * ``TF_LOOP_ENABLED``: ``"1"`` to enable (default disabled).
      * ``TF_LOOP_GEOMETRY``: ``"G0"``..``"G3"`` (default ``"G0"``).
      * ``TF_LOOP_PASSES``: integer ``T`` (default ``1`` -> disabled).
      * ``TF_LOOP_KV_MODE``: ``"full_pass"`` | ``"shared_prefix"`` (default ``"full_pass"``).
      * ``TF_LOOP_SPAN``: ``"all"`` | ``"think_only"`` (default ``"all"``).
      * ``TF_LOOP_K_LOOP``: optional int reduced top-k for extra passes ``p >= 1`` (``R2``).
      * ``TF_LOOP_EXIT_TAU``: optional float convergence threshold for early-exit (``R3``).
      * ``TF_LOOP_CD_BETA``: float ``LoopCD-Hidden`` extrapolation coefficient (``R3``, default ``0.0``).
      * ``TF_LOOP_ADAPTER``: optional path to unfused ``.safetensors`` adapter or pre-folded sidecar.
      * ``TF_LOOP_SIDECAR``: optional path to pre-folded BF16 serving sidecar (``layout="kernel"`` or legacy).
      * ``TF_LOOP_SM121_KERNELS``: ``"1"`` (default) to use compiled SM121 decode kernels & prefolded path.
    """

    def __init__(
        self,
        config: LoopConfig,
        *,
        adapter: Optional[FlashLoopAdapter] = None,
        adapter_path: Optional[Union[str, Path]] = None,
        sidecar: Optional[PrefoldedSidecar] = None,
        sidecar_path: Optional[Union[str, Path]] = None,
        enabled: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
        use_sm121_kernels: bool = True,
    ) -> None:
        self.cfg: LoopConfig = config
        self.enabled: bool = bool(enabled)
        self.adapter: Optional[FlashLoopAdapter] = adapter
        self.adapter_path: Optional[Path] = Path(adapter_path) if adapter_path is not None else None
        self.sidecar: Optional[PrefoldedSidecar] = sidecar
        self.sidecar_path: Optional[Path] = Path(sidecar_path) if sidecar_path is not None else None
        self.compute_dtype: torch.dtype = compute_dtype
        self.use_sm121_kernels: bool = bool(use_sm121_kernels)
        self._folded_cache: Dict[Tuple[int, torch.dtype], Dict[str, Any]] = {}
        self._prefolded_cache: Dict[Tuple[int, str, torch.dtype], PrefoldedSidecar] = {}
        self._scratch_cache: Dict[Tuple[str, torch.dtype, bool], LoopKernelScratch] = {}
        self.last_stats: Optional[LoopComputeStats] = None

    @property
    def config(self) -> LoopConfig:
        return self.cfg

    @property
    def num_passes(self) -> int:
        return self.cfg.num_passes

    @property
    def is_active(self) -> bool:
        """False when disabled OR stock ``num_passes <= 1`` (unless opt-in ``t1_lora_control`` is set)."""
        return bool(self.enabled and (self.cfg.num_passes > 1 or self.cfg.t1_lora_control))

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        *,
        model_cfg: Any = None,
        arch_profile: Optional[ArchProfile] = None,
        **overrides: Any,
    ) -> "SparkFoldLoopRuntime":
        """Construct runtime strictly from ``TF_LOOP_*`` environment variables (disabled by default)."""
        src = os.environ if env is None else env
        enabled = _parse_bool_env(src.get("TF_LOOP_ENABLED"), default=False)
        raw_geom = (src.get("TF_LOOP_GEOMETRY") or "").strip()
        geom = raw_geom.upper() if raw_geom else "G0"
        passes_raw = src.get("TF_LOOP_PASSES")
        num_passes = int(passes_raw.strip()) if (passes_raw is not None and passes_raw.strip() != "") else 1
        if num_passes < 1:
            raise ValueError(f"TF_LOOP_PASSES must be >= 1, got {num_passes}")

        kv_mode = (src.get("TF_LOOP_KV_MODE") or "full_pass").strip().lower()
        loop_span = (src.get("TF_LOOP_SPAN") or "all").strip().lower()
        k_loop = _parse_optional_int(src.get("TF_LOOP_K_LOOP"))
        exit_tau = _parse_optional_float(src.get("TF_LOOP_EXIT_TAU"))
        cd_beta_raw = src.get("TF_LOOP_CD_BETA")
        loopcd_beta = float(cd_beta_raw.strip()) if (cd_beta_raw is not None and cd_beta_raw.strip() != "") else 0.0
        t1_lora_control = _parse_bool_env(src.get("TF_LOOP_T1_LORA_CONTROL"), default=False)
        use_sm121_kernels = _parse_bool_env(src.get("TF_LOOP_SM121_KERNELS"), default=True)
        adapter_raw = (src.get("TF_LOOP_ADAPTER") or "").strip()
        sidecar_raw = (src.get("TF_LOOP_SIDECAR") or "").strip()
        adapter_path: Optional[Path] = Path(adapter_raw) if adapter_raw else None
        sidecar_path: Optional[Path] = Path(sidecar_raw) if sidecar_raw else None

        # Auto-detect pre-folded sidecars passed via TF_LOOP_ADAPTER
        if sidecar_path is None and adapter_path is not None and adapter_path.exists():
            if is_prefolded_sidecar(adapter_path):
                sidecar_path = adapter_path
                adapter_path = None

        runtime_overrides: Dict[str, Any] = {
            "num_passes": num_passes,
            "kv_mode": kv_mode,
            "loop_span": loop_span,
            "k_loop": k_loop,
            "exit_tau": exit_tau,
            "loopcd_beta": loopcd_beta,
            "t1_lora_control": t1_lora_control,
        }
        if num_passes > 8:
            runtime_overrides["max_passes"] = num_passes
        runtime_overrides.update(overrides)

        cfg: Optional[LoopConfig] = None
        if sidecar_path is not None and not raw_geom and sidecar_path.exists():
            s_info = inspect_prefolded_sidecar(sidecar_path)
            if s_info.get("config") is not None:
                base_cfg: LoopConfig = s_info["config"]
                if passes_raw is None or passes_raw.strip() == "":
                    runtime_overrides["num_passes"] = int(s_info["num_passes"])
                if int(runtime_overrides["num_passes"]) > base_cfg.max_passes:
                    runtime_overrides["max_passes"] = int(runtime_overrides["num_passes"])
                cfg = base_cfg.with_overrides(**runtime_overrides)
        elif adapter_path is not None and not raw_geom and adapter_path.exists():
            info = inspect_checkpoint(adapter_path)
            if info.get("config") is not None:
                base_cfg = info["config"]
                if num_passes > base_cfg.max_passes:
                    runtime_overrides["max_passes"] = num_passes
                cfg = base_cfg.with_overrides(**runtime_overrides)

        if cfg is None:
            if geom not in GEOMETRY_RATIOS:
                raise ValueError(
                    f"Unknown TF_LOOP_GEOMETRY={geom!r}; expected one of {tuple(GEOMETRY_RATIOS)}"
                )
            resolved_profile = arch_profile
            if resolved_profile is None and model_cfg is not None:
                resolved_profile = ArchProfile.from_model_cfg(model_cfg)
            cfg = LoopConfig.from_preset(geom, arch_profile=resolved_profile, **runtime_overrides)

        return cls(
            cfg,
            adapter_path=adapter_path,
            sidecar_path=sidecar_path,
            enabled=enabled,
            use_sm121_kernels=use_sm121_kernels,
        )

    def effective_passes(
        self,
        *,
        in_think: Union[bool, torch.Tensor] = True,
        num_passes: Optional[int] = None,
    ) -> int:
        """Compute effective loop passes for the current step (1 = stock bypass)."""
        if not self.is_active:
            return 1
        t_val = self.cfg.num_passes if num_passes is None else int(num_passes)
        if t_val <= 1:
            return 1
        if t_val > self.cfg.max_passes:
            raise ValueError(f"num_passes={t_val} exceeds max_passes={self.cfg.max_passes}")
        if self.cfg.loop_span == "think_only":
            if isinstance(in_think, bool) and not in_think:
                return 1
            if isinstance(in_think, torch.Tensor) and not bool(in_think.any().item()):
                return 1
        return t_val

    def ensure_adapter(
        self,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.bfloat16,
    ) -> FlashLoopAdapter:
        """Lazily construct or load ``FlashLoopAdapter`` onto ``device`` (CPU or CUDA).

        Master adapter parameters stay in FP32 to match ``HCWorkspaceEntry`` and
        ``HCCrossPassMixer`` FP32 norm/gate semantics; ``dtype`` sets the runtime compute dtype
        used for pre-folded projections. Preserves pristine step-0 zero-init identity when no
        checkpoint is loaded.
        """
        dev = torch.device(device)
        self.compute_dtype = dtype
        if self.adapter is None:
            if self.adapter_path is not None:
                adapter = FlashLoopAdapter(self.cfg).to(device=dev)
                load_adapter(self.adapter_path, adapter=adapter, strict=True, device=dev)
                adapter.eval()
                self.adapter = adapter
            else:
                adapter = FlashLoopAdapter(self.cfg).to(device=dev)
                adapter.eval()
                self.adapter = adapter
            self._folded_cache.clear()
            self._prefolded_cache.clear()
            return self.adapter

        # Move existing adapter onto target device and ensure eval mode without dirtying _pristine_zero_init
        first_param = next(self.adapter.parameters(), None)
        if first_param is not None and first_param.device != dev:
            self.adapter.to(device=dev)
            self._folded_cache.clear()
            self._prefolded_cache.clear()
        if self.adapter.training:
            self.adapter.eval()
        return self.adapter

    def invalidate_folded(self) -> None:
        self._folded_cache.clear()
        self._prefolded_cache.clear()

    def ensure_prefolded(
        self,
        num_passes: Optional[int] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> PrefoldedSidecar:
        """Return a kernel-layout ``PrefoldedSidecar`` on ``device`` (loading sidecar or auto-folding)."""
        t_val = self.cfg.num_passes if num_passes is None else int(num_passes)
        dev = torch.device(device)
        dt = self.compute_dtype if dtype is None else dtype
        key = (t_val, str(dev), dt)
        cached = self._prefolded_cache.get(key)
        if cached is not None:
            return cached

        # 1. Explicit in-memory sidecar supplied to __init__
        if self.sidecar is not None and self.sidecar.num_passes == t_val:
            sc = self.sidecar.to(dev)
            self._prefolded_cache[key] = sc
            return sc

        # 2. Disk pre-folded sidecar (v2 kernel or v1 transposed normalized to contiguous kernel layout)
        if self.sidecar_path is not None:
            sc = load_prefolded_sidecar(self.sidecar_path, device=dev)
            if sc.num_passes != t_val:
                if self.adapter is None and self.adapter_path is None:
                    raise ValueError(
                        f"Prefolded sidecar {self.sidecar_path} was exported for T={sc.num_passes}, "
                        f"cannot serve T={t_val} without an unfused adapter"
                    )
            else:
                self.sidecar = sc
                self._prefolded_cache[key] = sc
                return sc

        # 3. Auto-fold unfused FlashLoopAdapter into kernel-layout PrefoldedSidecar
        adapter = self.ensure_adapter(dev, dtype=dt)
        sc = prefold_adapter(
            adapter,
            num_passes=t_val,
            dtype=dt,
            gate_dtype=torch.float32,
            device=dev,
        )
        self._prefolded_cache[key] = sc
        return sc

    def get_scratch(
        self,
        rows: int,
        device: Union[str, torch.device],
        dtype: torch.dtype,
        *,
        num_passes: Optional[int] = None,
        max_rows_hint: Optional[int] = None,
        is_prefill: bool = False,
    ) -> LoopKernelScratch:
        """Return reusable static ``LoopKernelScratch`` (zero allocations inside CUDA Graph capture)."""
        dev = torch.device(device)
        t_need = max(2, int(self.cfg.max_passes if num_passes is None else max(int(num_passes), self.cfg.num_passes)))
        key = (str(dev), dtype, bool(is_prefill))
        sc = self._scratch_cache.get(key)
        if sc is not None and sc.can_serve(rows, t_need):
            return sc
        max_rows = max(int(rows), int(max_rows_hint or 0), 8 if not is_prefill else int(rows))
        if sc is not None:
            max_rows = max(max_rows, sc.max_rows)
            t_need = max(t_need, sc.max_passes)
        max_hc_rank = max(int(self.cfg.entry_rank), int(self.cfg.mixer_rank), 1)
        max_lora_rank = max(
            int(self.cfg.lora_rank),
            int(self.cfg.router_lora_rank),
            int(self.cfg.coda_lora_rank),
            1,
        )
        sc = LoopKernelScratch(
            max_rows=max_rows,
            hc_hidden=self.cfg.hc_hidden,
            hc_count=self.cfg.hc_count,
            max_passes=t_need,
            max_hc_rank=max_hc_rank,
            max_lora_rank=max_lora_rank,
            dtype=dtype,
            device=dev,
        )
        self._scratch_cache[key] = sc
        return sc

    def get_folded(
        self,
        num_passes: Optional[int] = None,
        *,
        device: Union[str, torch.device] = "cpu",
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Return cached pass-folded tensors for static inference."""
        t_val = self.cfg.num_passes if num_passes is None else int(num_passes)
        dt = self.compute_dtype if dtype is None else dtype
        adapter = self.ensure_adapter(device, dtype=dt)
        key = (t_val, dt)
        got = self._folded_cache.get(key)
        if got is None:
            got = adapter.fold_for_num_passes(t_val, dtype=dt)
            self._folded_cache[key] = got
        return got

    def is_core_layer(self, layer_idx: int) -> bool:
        return self.cfg.core_start <= int(layer_idx) < self.cfg.core_end

    def core_step_index(self, layer_idx: int) -> Optional[int]:
        lid = int(layer_idx)
        if self.cfg.core_start <= lid < self.cfg.core_end:
            return lid - self.cfg.core_start
        return None

    def coda_lora_index(self, layer_idx: int) -> Optional[int]:
        lid = int(layer_idx)
        offset = lid - self.cfg.core_end
        if 0 <= offset < self.cfg.coda_lora_layers:
            return offset
        return None


# =============================================================================
# 2. Isolated Extra-Pass Cache State (LoopPassState)
# =============================================================================


KV_GROUP: int = 32
KV_SCALE_DTYPE: torch.dtype = torch.float16
KV_BITS: Dict[str, int] = {"bf16": 16, "int8": 8, "int4": 4, "fp8": 8}


def kv_row_bytes(kv_heads: int, head_dim: int, kv_dtype: str = "bf16") -> int:
    """Exact per-position KV cache bytes matching SparkFold ``kvcache.row_bytes``."""
    if kv_dtype not in KV_BITS:
        raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}; expected one of {tuple(KV_BITS)}")
    if kv_dtype == "bf16":
        return 2 * int(kv_heads) * int(head_dim) * 2
    val_bytes = int(head_dim) if kv_dtype in ("int8", "fp8") else (int(head_dim) // 2)
    return 2 * int(kv_heads) * val_bytes + 2 * int(kv_heads) * (int(head_dim) // KV_GROUP) * 2


class SimpleKVCache:
    """Pure-PyTorch drop-in mirror of SparkFold's ``kvcache.KVCache`` (CPU & CUDA safe)."""

    def __init__(
        self,
        capacity: int,
        kv_heads: int,
        head_dim: int,
        device: Union[str, torch.device],
        dtype: str = "bf16",
    ) -> None:
        if dtype not in KV_BITS:
            raise ValueError(f"Unsupported kv_dtype {dtype!r}; expected one of {tuple(KV_BITS)}")
        if dtype != "bf16" and int(head_dim) % KV_GROUP != 0:
            raise ValueError(f"Quantized KV cache needs head_dim divisible by {KV_GROUP}, got {head_dim}")
        self.dtype = dtype
        self.bits = KV_BITS[dtype]
        self.capacity = int(capacity)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        dev = torch.device(device)
        if dtype == "int8":
            shape = (self.capacity, self.kv_heads, self.head_dim)
            groups = (self.capacity, self.kv_heads, self.head_dim // KV_GROUP)
            self.k = torch.zeros(shape, dtype=torch.int8, device=dev)
            self.v = torch.zeros(shape, dtype=torch.int8, device=dev)
            self.ks = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
            self.vs = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
        elif dtype == "fp8":
            shape = (self.capacity, self.kv_heads, self.head_dim)
            groups = (self.capacity, self.kv_heads, self.head_dim // KV_GROUP)
            fp8_dt = getattr(torch, "float8_e4m3fn", torch.uint8)
            self.k = torch.zeros(shape, dtype=fp8_dt, device=dev)
            self.v = torch.zeros(shape, dtype=fp8_dt, device=dev)
            self.ks = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
            self.vs = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
        elif dtype == "int4":
            packed = (self.capacity, self.kv_heads, self.head_dim // 2)
            groups = (self.capacity, self.kv_heads, self.head_dim // KV_GROUP)
            self.k = torch.zeros(packed, dtype=torch.uint8, device=dev)
            self.v = torch.zeros(packed, dtype=torch.uint8, device=dev)
            self.ks = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
            self.vs = torch.zeros(groups, dtype=KV_SCALE_DTYPE, device=dev)
        else:
            shape = (self.capacity, self.kv_heads, self.head_dim)
            self.k = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
            self.v = torch.zeros(shape, dtype=torch.bfloat16, device=dev)
            self.ks = torch.zeros((1,), dtype=KV_SCALE_DTYPE, device=dev)
            self.vs = torch.zeros((1,), dtype=KV_SCALE_DTYPE, device=dev)

    @property
    def quantized(self) -> bool:
        return self.dtype != "bf16"

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes + self.ks.nbytes + self.vs.nbytes

    def resized(self, capacity: int, keep: int) -> "SimpleKVCache":
        other = SimpleKVCache(capacity, self.kv_heads, self.head_dim, self.k.device, self.dtype)
        keep_n = min(int(keep), self.capacity, int(capacity))
        if keep_n > 0:
            other.k[:keep_n].copy_(self.k[:keep_n])
            other.v[:keep_n].copy_(self.v[:keep_n])
            if self.quantized:
                other.ks[:keep_n].copy_(self.ks[:keep_n])
                other.vs[:keep_n].copy_(self.vs[:keep_n])
        return other

    def clone(self) -> "SimpleKVCache":
        other = object.__new__(SimpleKVCache)
        other.dtype = self.dtype
        other.bits = self.bits
        other.capacity = self.capacity
        other.kv_heads = self.kv_heads
        other.head_dim = self.head_dim
        other.k = self.k.clone()
        other.v = self.v.clone()
        other.ks = self.ks.clone()
        other.vs = self.vs.clone()
        return other


def _default_kv_factory(
    capacity: int,
    kv_heads: int,
    head_dim: int,
    device: Union[str, torch.device],
    kv_dtype: str,
) -> Any:
    """Use registered ``EngineLayerHooks.kv_factory`` when present; otherwise ``SimpleKVCache``."""
    hooks = _ENGINE_HOOKS
    if hooks is not None and hooks.kv_factory is not None:
        return hooks.kv_factory(capacity, kv_heads, head_dim, device, kv_dtype)
    return SimpleKVCache(capacity, kv_heads, head_dim, device, kv_dtype)


class LoopGDNScratch:
    """Per-slot speculative GDN replay scratch (exact field mirror of SparkFold's ``GDNScratch``)."""

    def __init__(
        self,
        rows: int,
        device: Union[str, torch.device],
        nk: int,
        nv: int,
        dk: int = 128,
        dv: int = 128,
    ) -> None:
        dev = torch.device(device)
        self.k = torch.zeros((int(rows), int(nk), int(dk)), dtype=torch.float32, device=dev)
        self.v = torch.zeros((int(rows), int(nv), int(dv)), dtype=torch.bfloat16, device=dev)
        self.g = torch.zeros((int(rows), int(nv)), dtype=torch.float32, device=dev)
        self.b = torch.zeros((int(rows), int(nv)), dtype=torch.float32, device=dev)

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes + self.g.nbytes + self.b.nbytes

    def zero_(self) -> None:
        self.k.zero_()
        self.v.zero_()
        self.g.zero_()
        self.b.zero_()

    def clone(self) -> "LoopGDNScratch":
        other = object.__new__(LoopGDNScratch)
        other.k = self.k.clone()
        other.v = self.v.clone()
        other.g = self.g.clone()
        other.b = self.b.clone()
        return other


def shift_windows_torch(old: torch.Tensor, new: torch.Tensor, keep: int, channels: int) -> None:
    """Exact pure-PyTorch mirror of SparkFold ``forward.shift_windows`` (CPU & CUDA).

    ``old`` has shape ``[L, T, C]`` (modified in-place); ``new`` has shape ``[L, R, W >= C]``.
    Row ``j`` in ``0..T-1`` becomes row ``keep + j`` of ``[old; new[:, :keep, :C]]``.
    """
    if keep <= 0 or old.shape[0] == 0:
        return
    taps = old.shape[1]
    combined = torch.cat([old[:, :, :channels], new[:, :keep, :channels].to(old.dtype)], dim=1)
    old[:, :, :channels].copy_(combined[:, keep : keep + taps, :])


def _resize_rows(t: torch.Tensor, rows: int, keep: int) -> torch.Tensor:
    other = torch.zeros((int(rows), *t.shape[1:]), dtype=t.dtype, device=t.device)
    k = min(int(keep), t.shape[0], int(rows))
    if k > 0:
        other[:k].copy_(t[:k])
    return other


@dataclass
class GDNPassSlot:
    """View of one isolated extra-pass GDN layer slot inside ``LoopPassState``."""

    slot_idx: int
    pass_idx: int
    layer_idx: int
    conv: torch.Tensor
    rec_in: torch.Tensor
    rec_out: torch.Tensor
    cur: int
    scratch: Any
    proj: torch.Tensor


@contextmanager
def read_only_kv_guard(
    kc: Any,
    ikc: Optional[torch.Tensor],
    pooled: Optional[torch.Tensor],
    pos: int,
    rows: int,
    ratio: int = 4,
) -> Iterator[None]:
    """Context manager protecting Pass-0's committed KV rows under ``R1`` ``shared_prefix``.

    Saves rows ``[pos : pos + rows]`` of ``kc``, ``ikc``, and affected ``pooled`` blocks before
    an extra pass runs ``attn_prep`` + ``attention``, and restores them identically on exit so
    Pass-0's committed prefix KV cache is never mutated by extra passes ``p >= 1``.
    """
    if kc is None or rows <= 0:
        yield
        return

    p0 = int(pos)
    p1 = min(int(kc.k.shape[0]), p0 + int(rows))
    k_bak = kc.k[p0:p1].clone()
    v_bak = kc.v[p0:p1].clone()
    quant = bool(getattr(kc, "quantized", False))
    ks_bak = kc.ks[p0:p1].clone() if quant else None
    vs_bak = kc.vs[p0:p1].clone() if quant else None
    ikc_bak = ikc[p0:p1].clone() if ikc is not None else None
    pb0 = p0 // max(1, int(ratio))
    pb1 = -(-p1 // max(1, int(ratio)))
    pooled_bak = pooled[pb0:pb1].clone() if pooled is not None else None

    try:
        yield
    finally:
        kc.k[p0:p1].copy_(k_bak)
        kc.v[p0:p1].copy_(v_bak)
        if quant and ks_bak is not None and vs_bak is not None:
            kc.ks[p0:p1].copy_(ks_bak)
            kc.vs[p0:p1].copy_(vs_bak)
        if ikc is not None and ikc_bak is not None:
            ikc[p0:p1].copy_(ikc_bak)
        if pooled is not None and pooled_bak is not None:
            pooled[pb0:pb1].copy_(pooled_bak)


class LoopPassState:
    """Isolated extra-pass cache container for passes ``p = 1..T_alloc - 1`` across ``core_start..core_end``.

    * GDN extra passes always own ``(T_alloc - 1) * core_gdn`` independent ``conv``,
      double-buffered ``rec`` ``[2, n_extra, nv, dv, dk]`` (exact speculative rollback),
      ``cur``, ``scratch``, and ``proj`` staging buffers.
    * QSA extra passes:
      - ``kv_mode == "full_pass"``: allocates ``(T_alloc - 1) * core_qsa`` independent
        ``(kc, ikc, pooled)`` caches via ``kv_factory``.
      - ``kv_mode == "shared_prefix"`` (``R1``): allocates **0** full-prefix extra QSA caches
        (``qsa_slot`` returns Pass-0's cache with ``read_only=True``) and tracks lightweight
        think-span KV metadata / bounded byte count (``< 50 MiB`` @ 128K).
    """

    def __init__(
        self,
        cfg: LoopConfig,
        capacity: int,
        max_rows: int,
        *,
        num_passes: Optional[int] = None,
        kv_dtype: str = "bf16",
        limit: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
        conv_kernel: int = 4,
        index_dim: int = 128,
        index_ratio: int = 4,
        kv_factory: Optional[Callable[[int, int, int, torch.device, str], Any]] = None,
        scratch_factory: Optional[Callable[[int, torch.device, int, int], Any]] = None,
        think_kv_window: int = 2048,
    ) -> None:
        if kv_dtype not in KV_BITS:
            raise ValueError(f"Unsupported kv_dtype {kv_dtype!r}; expected one of {tuple(KV_BITS)}")
        t_alloc = cfg.num_passes if num_passes is None else int(num_passes)
        if t_alloc < 1 or t_alloc > cfg.max_passes:
            raise ValueError(f"num_passes={t_alloc} outside [1, {cfg.max_passes}]")

        self.cfg: LoopConfig = cfg
        self.t_alloc: int = t_alloc
        self.extra_passes: int = max(0, t_alloc - 1)
        self.kv_mode: str = cfg.kv_mode
        self.kv_dtype: str = kv_dtype
        self.device: torch.device = torch.device(device)
        self.limit: int = int(capacity if limit is None else limit)
        self.capacity: int = min(int(capacity), self.limit)
        self.max_rows: int = int(max_rows)
        self.version: int = 0
        self.pos: int = 0

        self.conv_kernel: int = int(conv_kernel)
        self.index_dim: int = int(index_dim)
        self.ratio: int = int(index_ratio)
        self.nk: int = cfg.linear_num_key_heads
        self.nv: int = cfg.linear_num_value_heads
        self.dk: int = cfg.linear_key_head_dim
        self.dv: int = cfg.linear_value_head_dim
        self.conv_dim: int = 2 * self.nk * self.dk + self.nv * self.dv
        self.proj_width: int = self.conv_dim + self.nv * self.dv + 2 * self.nv

        self.core_gdn_layers: Tuple[int, ...] = tuple(
            lid for lid in range(cfg.core_start, cfg.core_end) if cfg.layer_is_linear(lid)
        )
        self.core_qsa_layers: Tuple[int, ...] = tuple(
            lid for lid in range(cfg.core_start, cfg.core_end) if not cfg.layer_is_linear(lid)
        )
        self.core_gdn_index: Dict[int, int] = {lid: i for i, lid in enumerate(self.core_gdn_layers)}
        self.core_qsa_index: Dict[int, int] = {lid: i for i, lid in enumerate(self.core_qsa_layers)}
        self.n_core_gdn: int = len(self.core_gdn_layers)
        self.n_core_qsa: int = len(self.core_qsa_layers)
        self.n_extra_gdn: int = self.extra_passes * self.n_core_gdn
        self.n_extra_qsa: int = (
            self.extra_passes * self.n_core_qsa if self.kv_mode == "full_pass" else 0
        )

        # GDN extra-pass independent caches & double-buffered recurrent states
        self.conv = torch.zeros(
            (self.n_extra_gdn, max(1, self.conv_kernel - 1), self.conv_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.rec = torch.zeros(
            (2, self.n_extra_gdn, self.nv, self.dv, self.dk),
            dtype=torch.float32,
            device=self.device,
        )
        self.cur: List[int] = [0] * self.n_extra_gdn

        if scratch_factory is not None:
            self.scratch: List[Any] = [
                scratch_factory(self.max_rows, self.device, self.nk, self.nv)
                for _ in range(self.n_extra_gdn)
            ]
        else:
            self.scratch = [
                LoopGDNScratch(self.max_rows, self.device, self.nk, self.nv, self.dk, self.dv)
                for _ in range(self.n_extra_gdn)
            ]

        self.proj = torch.zeros(
            (self.n_extra_gdn, self.max_rows, self.proj_width),
            dtype=torch.bfloat16,
            device=self.device,
        )

        # QSA extra-pass caches
        self.row_bytes: int = (
            kv_row_bytes(cfg.num_key_value_heads, cfg.head_dim, kv_dtype) + self.index_dim * 2
        )
        self._kv_factory = kv_factory if kv_factory is not None else _default_kv_factory
        nb = -(-self.capacity // self.ratio) if self.capacity > 0 else 0

        if self.kv_mode == "full_pass" and self.n_extra_qsa > 0:
            self.kc: List[Any] = [
                self._kv_factory(self.capacity, cfg.num_key_value_heads, cfg.head_dim, self.device, kv_dtype)
                for _ in range(self.n_extra_qsa)
            ]
            self.ikc: List[torch.Tensor] = [
                torch.zeros((self.capacity, self.index_dim), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.n_extra_qsa)
            ]
            self.pooled: List[torch.Tensor] = [
                torch.zeros((nb, self.index_dim), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.n_extra_qsa)
            ]
        else:
            # R1 shared_prefix: ZERO full-prefix extra QSA caches allocated!
            self.kc = []
            self.ikc = []
            self.pooled = []

        # Lightweight think-span metadata for R1 shared_prefix accounting
        self.shared_prefix_qsa_slots: int = (
            self.extra_passes * self.n_core_qsa if self.kv_mode == "shared_prefix" else 0
        )
        self.think_kv_window: int = int(think_kv_window)
        self.think_span_len: int = 0
        self._last_passes_run: Optional[int] = None
        self._last_in_think: bool = False
        self._gdn_synced_in_think: bool = False
        self._pending_cond_conv: List[Tuple[int, torch.Tensor]] = []

    def maybe_seed_gdn_before_step(self, base_state: Any, *, prefill: bool = False) -> int:
        """Seed extra-pass GDN states from Pass-0 once on ``<think>`` entry (strictly outside graph capture)."""
        if prefill or self._gdn_synced_in_think or self.n_extra_gdn == 0 or base_state is None:
            return 0
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return 0
        return self.seed_gdn_from_base(base_state)

    def set_pending_conditional_passes(
        self,
        max_passes: int,
        cond_conv_pairs: Sequence[Tuple[int, torch.Tensor]],
        *,
        in_think: bool = True,
    ) -> None:
        """Register device-side EchoLock convergence flags so ``commit()`` flips only executed passes."""
        self._last_passes_run = max(1, min(int(max_passes), self.t_alloc))
        self._last_in_think = bool(in_think)
        self._pending_cond_conv = [(int(p), t) for p, t in cond_conv_pairs]

    def seed_gdn_from_base(self, base_state: Any) -> int:
        """Seed extra-pass GDN ``conv`` and ``rec`` states from Pass-0's committed state.

        Eliminates GDN prompt-state amnesia when ``R1`` (``loop_span="think_only"``) runs
        prompt prefill at ``T=1`` and transitions into ``T>1`` inside ``<think>``.
        Costs a single ~0.2 ms GPU-to-GPU copy with 0% prefill TTFT overhead.
        """
        if self.n_extra_gdn == 0 or base_state is None:
            return 0
        lin_index = getattr(base_state, "lin_index", None)
        base_conv = getattr(base_state, "conv", None)
        base_rec = getattr(base_state, "rec", None)
        base_cur = getattr(base_state, "cur", None)
        if lin_index is None or base_conv is None or base_rec is None or base_cur is None:
            return 0
        copied = 0
        for p in range(1, self.extra_passes + 1):
            for lid in self.core_gdn_layers:
                base_li = lin_index.get(lid)
                if base_li is None:
                    continue
                si = self.gdn_slot_index(p, lid)
                self.conv[si].copy_(base_conv[base_li])
                src_rec = base_rec[base_cur[base_li], base_li]
                self.rec[self.cur[si], si].copy_(src_rec)
                self.rec[1 - self.cur[si], si].copy_(src_rec)
                copied += 1
        self._gdn_synced_in_think = True
        return copied

    @classmethod
    def from_sparkfold_state(
        cls,
        state: Any,
        cfg: LoopConfig,
        *,
        num_passes: Optional[int] = None,
        max_rows: Optional[int] = None,
        conv_kernel: Optional[int] = None,
        kv_factory: Optional[Callable[[int, int, int, torch.device, str], Any]] = None,
        scratch_factory: Optional[Callable[[int, torch.device, int, int], Any]] = None,
    ) -> "LoopPassState":
        """Construct an aligned ``LoopPassState`` directly from a SparkFold ``State`` instance."""
        dev = state.pos_dev.device
        inferred_max_rows = (
            int(max_rows)
            if max_rows is not None
            else (int(state.scratch[0].k.shape[0]) if getattr(state, "scratch", None) else 8)
        )
        inferred_conv_k = (
            int(conv_kernel)
            if conv_kernel is not None
            else (int(state.conv.shape[1]) + 1 if getattr(state, "conv", None) is not None else 4)
        )
        return cls(
            cfg=cfg,
            capacity=int(state.capacity),
            max_rows=inferred_max_rows,
            num_passes=num_passes,
            kv_dtype=str(getattr(state, "kv_dtype", "bf16")),
            limit=int(getattr(state, "limit", state.capacity)),
            device=dev,
            conv_kernel=inferred_conv_k,
            index_dim=int(getattr(state, "index_dim", 128)),
            index_ratio=int(getattr(state, "ratio", 4)),
            kv_factory=kv_factory,
            scratch_factory=scratch_factory,
        )

    def _validate_extra_pass(self, pass_idx: int) -> int:
        p = int(pass_idx)
        if not (1 <= p < self.t_alloc):
            raise ValueError(f"Extra pass index must lie in [1, {self.t_alloc - 1}], got {p}")
        return p

    def gdn_slot_index(self, pass_idx: int, layer_idx: int) -> int:
        p = self._validate_extra_pass(pass_idx)
        lid = int(layer_idx)
        if lid not in self.core_gdn_index:
            raise KeyError(f"Layer {lid} is not a core GDN layer (core GDN layers: {self.core_gdn_layers})")
        return (p - 1) * self.n_core_gdn + self.core_gdn_index[lid]

    def qsa_slot_index(self, pass_idx: int, layer_idx: int) -> int:
        p = self._validate_extra_pass(pass_idx)
        lid = int(layer_idx)
        if lid not in self.core_qsa_index:
            raise KeyError(f"Layer {lid} is not a core QSA layer (core QSA layers: {self.core_qsa_layers})")
        return (p - 1) * self.n_core_qsa + self.core_qsa_index[lid]

    def gdn_slot(self, pass_idx: int, layer_idx: int) -> GDNPassSlot:
        """Return isolated GDN state/scratch/proj view for extra pass ``pass_idx >= 1``."""
        si = self.gdn_slot_index(pass_idx, layer_idx)
        cur = self.cur[si]
        return GDNPassSlot(
            slot_idx=si,
            pass_idx=int(pass_idx),
            layer_idx=int(layer_idx),
            conv=self.conv[si],
            rec_in=self.rec[cur, si],
            rec_out=self.rec[1 - cur, si],
            cur=cur,
            scratch=self.scratch[si],
            proj=self.proj[si],
        )

    def qsa_slot(
        self,
        pass_idx: int,
        layer_idx: int,
        *,
        base_state: Any = None,
    ) -> Tuple[Any, Any, Any, bool]:
        """Return ``(kc, ikc, pooled, read_only)`` for ``(pass_idx, layer_idx)``.

        * ``pass_idx == 0``: returns ``base_state``'s Pass-0 cache with ``read_only=False``.
        * ``pass_idx >= 1`` under ``kv_mode == "full_pass"``: returns isolated extra-pass cache
          with ``read_only=False``.
        * ``pass_idx >= 1`` under ``kv_mode == "shared_prefix"`` (``R1``): returns ``base_state``'s
          Pass-0 cache (or ``(None, None, None)`` if ``base_state`` is omitted) with ``read_only=True``.
        """
        p = int(pass_idx)
        lid = int(layer_idx)
        if p == 0:
            if base_state is None:
                raise ValueError("base_state is required when requesting pass_idx == 0 QSA slot")
            ai = base_state.att_index[lid]
            return base_state.kc[ai], base_state.ikc[ai], base_state.pooled[ai], False

        qi = self.qsa_slot_index(p, lid)
        if self.kv_mode == "shared_prefix":
            if base_state is None:
                return None, None, None, True
            ai = base_state.att_index[lid]
            return base_state.kc[ai], base_state.ikc[ai], base_state.pooled[ai], True

        return self.kc[qi], self.ikc[qi], self.pooled[qi], False

    def layer_bytes(self, capacity: Optional[int] = None) -> int:
        """One extra QSA attention layer's byte cost at ``capacity`` rows."""
        rows = self.capacity if capacity is None else int(capacity)
        return rows * self.row_bytes + -(-rows // self.ratio) * self.index_dim * 2

    def extra_cache_bytes(self, capacity: Optional[int] = None) -> int:
        """Context-scaling extra QSA KV cache bytes at ``capacity`` rows.

        * ``full_pass``: ``(T_alloc - 1) * core_qsa * layer_bytes(capacity)``.
        * ``shared_prefix`` (``R1``): ``0`` full-prefix extra QSA cache bytes (only lightweight
          bounded think-span metadata is tracked; see ``think_span_kv_bytes``).
        """
        if self.kv_mode == "shared_prefix" or len(self.kc) == 0:
            return 0
        return len(self.kc) * self.layer_bytes(capacity)

    def think_span_kv_bytes(self, think_tokens: Optional[int] = None) -> int:
        """Bounded think-span KV metadata / scratch footprint estimate under ``R1`` (``< 50 MiB`` @ 128K)."""
        if self.shared_prefix_qsa_slots <= 0:
            return 0
        span = self.think_span_len if think_tokens is None else int(think_tokens)
        bounded = max(0, min(span, self.think_kv_window))
        if bounded == 0:
            return 0
        return self.shared_prefix_qsa_slots * self.layer_bytes(bounded)

    def gdn_state_bytes(self) -> int:
        """Fixed (context-independent) bytes held by extra-pass GDN recurrent/conv/proj/scratch buffers."""
        total = self.conv.nbytes + self.rec.nbytes + self.proj.nbytes
        for sc in self.scratch:
            if hasattr(sc, "nbytes"):
                total += int(sc.nbytes)
            else:
                for val in vars(sc).values():
                    if isinstance(val, torch.Tensor):
                        total += val.nbytes
        return total

    def ensure(self, rows: int, step: int = 8192) -> int:
        """Grow extra context caches to hold ``rows`` rows (in ``step`` increments up to ``limit``)."""
        rows = int(rows)
        if rows <= self.capacity:
            return 0
        if rows > self.limit:
            raise ValueError(f"context of {rows} rows past this sequence's {self.limit}-row limit")
        return self.resize(min(self.limit, -(-rows // int(step)) * int(step)))

    def resize(self, rows: int) -> int:
        """Reallocate extra QSA context caches to ``rows``, preserving committed rows ``0..pos-1``."""
        rows = int(rows)
        if rows < self.pos:
            raise ValueError(f"a {rows}-row cache can't keep {self.pos} committed rows")
        before = self.extra_cache_bytes()
        if self.kc:
            blocks = -(-rows // self.ratio)
            kept_blocks = -(-self.pos // self.ratio)
            for i in range(len(self.kc)):
                self.kc[i] = self.kc[i].resized(rows, self.pos)
                self.ikc[i] = _resize_rows(self.ikc[i], rows, self.pos)
                self.pooled[i] = _resize_rows(self.pooled[i], blocks, kept_blocks)
        self.capacity = rows
        self.version += 1
        return self.extra_cache_bytes() - before

    def reset(self) -> None:
        """Reset sequence state in-place without reallocating static buffers (CUDA-graph safe)."""
        self.conv.zero_()
        self.rec.zero_()
        self.proj.zero_()
        self.cur = [0] * self.n_extra_gdn
        self.pos = 0
        self.think_span_len = 0
        self._last_passes_run = None
        self._last_in_think = False
        self._gdn_synced_in_think = False
        self._pending_cond_conv.clear()

    def note_forward_passes(self, passes_run: int, *, in_think: bool = False) -> None:
        """Record how many total passes executed in the most recent forward so ``commit`` stays exact."""
        self._last_passes_run = max(1, min(int(passes_run), self.t_alloc))
        self._last_in_think = bool(in_think)
        self._pending_cond_conv.clear()

    def commit_prefill_gdn_slot(
        self,
        slot_idx: int,
        proj_rows: torch.Tensor,
        rows: int,
        *,
        shift_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int, int], None]] = None,
    ) -> None:
        """Commit one extra-pass GDN layer immediately during a prefill chunk."""
        si = int(slot_idx)
        self.cur[si] = 1 - self.cur[si]
        shifter = shift_windows_torch if shift_fn is None else shift_fn
        p_view = proj_rows.unsqueeze(0) if proj_rows.ndim == 2 else proj_rows
        shifter(self.conv[si : si + 1], p_view[:, : int(rows)], int(rows), self.conv_dim)

    def commit(
        self,
        R: int,
        keep: int,
        *,
        replay_fn: Optional[Callable[[torch.Tensor, Any, int, torch.Tensor], None]] = None,
        shift_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int, int], None]] = None,
        prefill: bool = False,
        at: int = 0,
        passes_run: Optional[int] = None,
        in_think: Optional[bool] = None,
    ) -> None:
        """Commit the first ``keep`` of ``R`` verified rows across extra passes (with exact GDN rollback).

        When ``keep < R`` on a speculative decode window, replays each active extra-pass GDN slot's
        ``rec[cur, si]`` through ``scratch[si]`` for ``keep`` rows into ``rec[1 - cur, si]`` before
        flipping ``cur[si]`` and shifting ``conv`` windows from ``self.proj[:, at:at+R]``.
        """
        R_i = int(R)
        keep_i = int(keep)
        if not 1 <= keep_i <= R_i or (prefill and keep_i != R_i):
            raise ValueError("keep must be in 1..R, and all of a prompt chunk")

        if passes_run is not None:
            eff_passes = int(passes_run)
        else:
            eff_passes = self._last_passes_run if self._last_passes_run is not None else self.t_alloc
            if self._pending_cond_conv:
                for halt_passes, conv_t in self._pending_cond_conv:
                    if int(conv_t.reshape(-1)[0].item()) != 0:
                        eff_passes = int(halt_passes)
                        break
        self._pending_cond_conv.clear()
        eff_passes = max(1, min(eff_passes, self.t_alloc))
        extra_ran = eff_passes - 1
        n_commit_gdn = extra_ran * self.n_core_gdn

        if not prefill and n_commit_gdn > 0:
            replayer = replay_fn
            if keep_i < R_i and replayer is None:
                hooks = _ENGINE_HOOKS
                if hooks is not None and hooks.gdn_replay is not None:
                    replayer = hooks.gdn_replay
                else:
                    raise RuntimeError(
                        "Speculative rollback (keep < R) requires replay_fn or a registered EngineLayerHooks.gdn_replay"
                    )

            for si in range(n_commit_gdn):
                cur = self.cur[si]
                if keep_i < R_i:
                    assert replayer is not None
                    replayer(self.rec[cur, si], self.scratch[si], keep_i, self.rec[1 - cur, si])
                self.cur[si] = 1 - cur

            shifter = shift_windows_torch if shift_fn is None else shift_fn
            shifter(
                self.conv[:n_commit_gdn],
                self.proj[:n_commit_gdn, int(at) : int(at) + R_i],
                keep_i,
                self.conv_dim,
            )

        self.pos += keep_i
        thinking_now = self._last_in_think if in_think is None else bool(in_think)
        if thinking_now:
            self.think_span_len += keep_i
        self._last_passes_run = None
        self._last_in_think = False
        # Preserve _gdn_synced_in_think across consecutive thinking decode steps so Pass 1+
        # GDN recurrent state evolves independently; only re-seed after prefill or exiting <think>.
        if prefill or extra_ran == 0 or not thinking_now:
            self._gdn_synced_in_think = False

    def snapshot(self) -> Dict[str, Any]:
        """Capture committed extra-pass recurrent state (safe even if passes early-exited at different steps)."""
        if self.n_extra_gdn > 0:
            rec_active = torch.stack(
                [self.rec[self.cur[i], i] for i in range(self.n_extra_gdn)], dim=0
            ).clone()
        else:
            rec_active = torch.empty((0, self.nv, self.dv, self.dk), dtype=torch.float32, device=self.device)
        return {
            "pos": int(self.pos),
            "rec": rec_active,
            "conv": self.conv.clone(),
            "think_span_len": int(self.think_span_len),
            "t_alloc": int(self.t_alloc),
            "kv_mode": self.kv_mode,
            "gdn_synced_in_think": bool(self._gdn_synced_in_think),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        """Restore committed extra-pass recurrent state from ``snapshot()``."""
        if int(snap.get("t_alloc", self.t_alloc)) != self.t_alloc:
            raise ValueError(
                f"Snapshot t_alloc ({snap.get('t_alloc')}) != LoopPassState t_alloc ({self.t_alloc})"
            )
        if self.n_extra_gdn > 0:
            self.rec[0].copy_(snap["rec"])
        self.cur = [0] * self.n_extra_gdn
        self.conv.copy_(snap["conv"])
        self.pos = int(snap["pos"])
        self.think_span_len = int(snap.get("think_span_len", 0))
        self._last_passes_run = None
        self._last_in_think = False
        self._gdn_synced_in_think = bool(snap.get("gdn_synced_in_think", False))

    def clone(self) -> "LoopPassState":
        other = copy.copy(self)
        other.conv = self.conv.clone()
        other.rec = self.rec.clone()
        other.proj = self.proj.clone()
        other.cur = list(self.cur)
        other.scratch = [
            sc.clone() if hasattr(sc, "clone") else copy.deepcopy(sc) for sc in self.scratch
        ]
        other.kc = [c.clone() for c in self.kc]
        other.ikc = [t.clone() for t in self.ikc]
        other.pooled = [t.clone() for t in self.pooled]
        return other


# =============================================================================
# 3. Additive LoRA Hooks Matching SparkFold's Fused Buffers
# =============================================================================


LoRABankLike = Union[LayerLoRABank, PrefoldedLoRABank, Mapping[str, Any]]


def _lora_out_features(lora: Any) -> int:
    if isinstance(lora, PrefoldedLoRA):
        return int(lora.b_eff.shape[0])
    return int(lora.out_features)


def _apply_lora_add_inplace(
    y: torch.Tensor,
    x: torch.Tensor,
    lora: Any,
    *,
    out_offset: int = 0,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    scratch_tmp: Optional[torch.Tensor] = None,
    token_mask: Optional[torch.Tensor] = None,
) -> bool:
    """Add a ``PrefoldedLoRA`` (via SM121 ``fused_pass_lora_add``) or ``PassConditionedLoRA`` onto ``y``."""
    if isinstance(lora, PrefoldedLoRA):
        if int(lora.a.shape[0]) <= 0 or int(lora.b_eff.shape[0]) <= 0:
            return False
        if token_mask is None:
            fused_pass_lora_add(
                y,
                x,
                lora.a,
                lora.b_eff,
                scale=1.0,
                out_offset=out_offset,
                scratch_tmp=scratch_tmp,
            )
            return True
        d = _eval_lora_delta(x, lora, out_dtype=y.dtype)
        if d is None:
            return False
    else:
        d = lora.delta(x, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=y.dtype)
        if d is None:
            return False
    rows = x.shape[0]
    if token_mask is not None:
        m = token_mask[:rows].to(device=d.device, dtype=d.dtype).reshape(rows, 1)
        d = d * m
    width = int(d.shape[-1])
    if y.ndim == 3:
        y[0, :rows, out_offset : out_offset + width].add_(d)
    else:
        y[:rows, out_offset : out_offset + width].add_(d)
    return True


def _eval_lora_delta(
    x: torch.Tensor,
    lora: Any,
    *,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    out_dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if isinstance(lora, PrefoldedLoRA):
        if int(lora.a.shape[0]) <= 0 or int(lora.b_eff.shape[0]) <= 0:
            return None
        h = x.float() @ lora.a.to(device=x.device, dtype=torch.float32).t()
        return (h @ lora.b_eff.to(device=x.device, dtype=torch.float32).t()).to(out_dtype)
    return lora.delta(x, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=out_dtype)


def apply_lora_to_gdn_proj(
    x: torch.Tensor,
    proj_buf: torch.Tensor,
    lora_bank: Optional[LoRABankLike],
    *,
    cfg: Optional[Any] = None,
    nk: Optional[int] = None,
    nv: Optional[int] = None,
    dk: Optional[int] = None,
    dv: Optional[int] = None,
    active: bool = True,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
) -> bool:
    """Add canonical GDN input LoRA deltas onto SparkFold's fused ``b.proj`` buffer in-place.

    Layout of ``proj_buf[:R]``:
      * ``[0 : qkv]`` -> ``linear_attn.in_proj_qkv``
      * ``[qkv : qkv + z]`` -> ``linear_attn.in_proj_z``
      * ``[qkv + z : qkv + z + b]`` -> ``linear_attn.in_proj_b``
      * ``[qkv + z + b : end]`` -> ``linear_attn.in_proj_a``

    Accepts ``LayerLoRABank``, ``PrefoldedLoRABank``, or ``Mapping[str, PrefoldedLoRA]``.
    Strict no-op when ``lora_bank is None`` or ``not active``.
    """
    if lora_bank is None or not active:
        return False

    nk_v = nk if nk is not None else _cfg_attr(cfg, "linear_num_key_heads", "nk")
    nv_v = nv if nv is not None else _cfg_attr(cfg, "linear_num_value_heads", "nv")
    dk_v = dk if dk is not None else _cfg_attr(cfg, "linear_key_head_dim", "dk")
    dv_v = dv if dv is not None else _cfg_attr(cfg, "linear_value_head_dim", "dv")

    qkv_lora = lora_bank.get("linear_attn.in_proj_qkv")
    z_lora = lora_bank.get("linear_attn.in_proj_z")
    b_lora = lora_bank.get("linear_attn.in_proj_b")
    a_lora = lora_bank.get("linear_attn.in_proj_a")

    if qkv_lora is None and z_lora is None and b_lora is None and a_lora is None:
        return False

    qkv_dim = (
        2 * int(nk_v) * int(dk_v) + int(nv_v) * int(dv_v)
        if None not in (nk_v, nv_v, dk_v, dv_v)
        else (_lora_out_features(qkv_lora) if qkv_lora is not None else 0)
    )
    z_dim = (
        int(nv_v) * int(dv_v)
        if None not in (nv_v, dv_v)
        else (_lora_out_features(z_lora) if z_lora is not None else 0)
    )
    b_dim = int(nv_v) if nv_v is not None else (_lora_out_features(b_lora) if b_lora is not None else 0)
    a_dim = int(nv_v) if nv_v is not None else (_lora_out_features(a_lora) if a_lora is not None else 0)

    total_w = qkv_dim + z_dim + b_dim + a_dim
    if proj_buf.shape[-1] < total_w:
        raise ValueError(f"GDN proj_buf width {proj_buf.shape[-1]} < expected {total_w}")

    scratch_tmp = getattr(lora_bank, "scratch_tmp", None)
    token_mask = getattr(lora_bank, "_active_token_mask", None)
    applied = False
    offsets = (
        (0, qkv_dim, qkv_lora),
        (qkv_dim, qkv_dim + z_dim, z_lora),
        (qkv_dim + z_dim, qkv_dim + z_dim + b_dim, b_lora),
        (qkv_dim + z_dim + b_dim, total_w, a_lora),
    )
    for start, end, lora in offsets:
        if lora is None or end <= start:
            continue
        out_f = _lora_out_features(lora)
        if out_f != (end - start):
            raise ValueError(f"GDN LoRA out_features ({out_f}) != slice width ({end - start})")
        if _apply_lora_add_inplace(
            proj_buf,
            x,
            lora,
            out_offset=start,
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            scratch_tmp=scratch_tmp,
            token_mask=token_mask,
        ):
            applied = True
    return applied


def apply_lora_to_attn_proj(
    x: torch.Tensor,
    pa_buf: torch.Tensor,
    lora_bank: Optional[LoRABankLike],
    *,
    cfg: Optional[Any] = None,
    heads: Optional[int] = None,
    kv_heads: Optional[int] = None,
    head_dim: Optional[int] = None,
    active: bool = True,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
) -> bool:
    """Add canonical QSA input LoRA deltas onto SparkFold's fused ``b.pa`` buffer in-place.

    Layout of ``pa_buf[:R]``:
      * ``[0 : 2 * H * hd]`` -> ``self_attn.q_proj`` (interleaved ``[q | sigmoid_gate]``)
      * ``[2 * H * hd : + kv * hd]`` -> ``self_attn.k_proj``
      * ``[.. : + kv * hd]`` -> ``self_attn.v_proj``
      * Trailing ``(index_heads + 1) * index_dim`` indexer columns are **strictly untouched**.

    Accepts ``LayerLoRABank``, ``PrefoldedLoRABank``, or ``Mapping[str, PrefoldedLoRA]``.
    Strict no-op when ``lora_bank is None`` or ``not active``.
    """
    if lora_bank is None or not active:
        return False

    q_lora = lora_bank.get("self_attn.q_proj")
    k_lora = lora_bank.get("self_attn.k_proj")
    v_lora = lora_bank.get("self_attn.v_proj")
    if q_lora is None and k_lora is None and v_lora is None:
        return False

    h_v = heads if heads is not None else _cfg_attr(cfg, "num_attention_heads", "heads")
    kv_v = kv_heads if kv_heads is not None else _cfg_attr(cfg, "num_key_value_heads", "kv_heads")
    hd_v = head_dim if head_dim is not None else _cfg_attr(cfg, "head_dim")

    q_dim = (
        2 * int(h_v) * int(hd_v)
        if None not in (h_v, hd_v)
        else (_lora_out_features(q_lora) if q_lora is not None else 0)
    )
    k_dim = (
        int(kv_v) * int(hd_v)
        if None not in (kv_v, hd_v)
        else (_lora_out_features(k_lora) if k_lora is not None else 0)
    )
    v_dim = (
        int(kv_v) * int(hd_v)
        if None not in (kv_v, hd_v)
        else (_lora_out_features(v_lora) if v_lora is not None else k_dim)
    )

    qkv_end = q_dim + k_dim + v_dim
    if pa_buf.shape[-1] < qkv_end:
        raise ValueError(f"QSA pa_buf width {pa_buf.shape[-1]} < expected QKV width {qkv_end}")

    scratch_tmp = getattr(lora_bank, "scratch_tmp", None)
    token_mask = getattr(lora_bank, "_active_token_mask", None)
    applied = False
    offsets = (
        (0, q_dim, q_lora),
        (q_dim, q_dim + k_dim, k_lora),
        (q_dim + k_dim, qkv_end, v_lora),
    )
    for start, end, lora in offsets:
        if lora is None or end <= start:
            continue
        out_f = _lora_out_features(lora)
        if out_f != (end - start):
            raise ValueError(f"QSA LoRA out_features ({out_f}) != slice width ({end - start})")
        if _apply_lora_add_inplace(
            pa_buf,
            x,
            lora,
            out_offset=start,
            p_idx=p_idx,
            rem_idx=rem_idx,
            max_slot=max_slot,
            scratch_tmp=scratch_tmp,
            token_mask=token_mask,
        ):
            applied = True
    return applied


def apply_lora_to_out(
    x: torch.Tensor,
    branch_buf: torch.Tensor,
    lora_bank: Optional[LoRABankLike],
    *,
    is_linear: bool,
    active: bool = True,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
) -> bool:
    """Add ``linear_attn.out_proj`` or ``self_attn.o_proj`` LoRA delta onto ``b.branch[:R]`` in-place.

    Supports both 2D ``[R, D]`` branches (mode 1) and 3D ``[SK, R, D]`` split/partial branches
    (mode 3/4, adding onto slice 0). Accepts ``LayerLoRABank``, ``PrefoldedLoRABank``, or
    ``Mapping[str, PrefoldedLoRA]``. Strict no-op when ``lora_bank is None`` or ``not active``.
    """
    if lora_bank is None or not active:
        return False

    key = "linear_attn.out_proj" if is_linear else "self_attn.o_proj"
    lora = lora_bank.get(key)
    if lora is None:
        return False

    scratch_tmp = getattr(lora_bank, "scratch_tmp", None)
    token_mask = getattr(lora_bank, "_active_token_mask", None)
    return _apply_lora_add_inplace(
        branch_buf,
        x,
        lora,
        out_offset=0,
        p_idx=p_idx,
        rem_idx=rem_idx,
        max_slot=max_slot,
        scratch_tmp=scratch_tmp,
        token_mask=token_mask,
    )


def apply_lora_to_moe_router(
    x: torch.Tensor,
    logits_buf: torch.Tensor,
    lora_bank: Optional[LoRABankLike],
    *,
    num_experts: Optional[int] = None,
    active: bool = True,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
) -> bool:
    """Add ``mlp.gate`` LoRA delta onto ``buf.logits[:R, :num_experts]`` BEFORE top-k routing.

    SparkFold's ``buf.logits`` has shape ``[rows, num_experts + 1]`` where column ``num_experts``
    is ``shared_expert_gate``; that trailing column is strictly left untouched.
    Accepts ``LayerLoRABank``, ``PrefoldedLoRABank``, or ``Mapping[str, PrefoldedLoRA]``.
    Strict no-op when ``lora_bank is None`` or ``not active``.
    """
    if lora_bank is None or not active:
        return False

    lora = lora_bank.get("mlp.gate")
    if lora is None:
        return False

    out_f = _lora_out_features(lora)
    n_exp = out_f if num_experts is None else int(num_experts)
    if out_f != n_exp:
        raise ValueError(f"Router LoRA out_features ({out_f}) != num_experts ({n_exp})")
    if logits_buf.shape[-1] < n_exp:
        raise ValueError(f"Router logits_buf width {logits_buf.shape[-1]} < num_experts {n_exp}")

    scratch_tmp = getattr(lora_bank, "scratch_tmp", None)
    token_mask = getattr(lora_bank, "_active_token_mask", None)
    return _apply_lora_add_inplace(
        logits_buf,
        x,
        lora,
        out_offset=0,
        p_idx=p_idx,
        rem_idx=rem_idx,
        max_slot=max_slot,
        scratch_tmp=scratch_tmp,
        token_mask=token_mask,
    )


def compute_shared_expert_lora_delta(
    x: torch.Tensor,
    lora_bank: Optional[LoRABankLike],
    *,
    active: bool = True,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    shared_gate_weight: Optional[torch.Tensor] = None,
    base_gate: Optional[torch.Tensor] = None,
    base_up: Optional[torch.Tensor] = None,
    base_act: Optional[torch.Tensor] = None,
    base_down_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Compute standalone tiny low-rank ``mlp.shared_expert`` additive delta alongside ``_exl3_moe``.

    Never modifies EXL3 routed kernels.
      * Standalone EXL3 path (no base intermediates): evaluates low-rank
        ``dg = Δ_gate(x)``, ``du = Δ_up(x)``, ``h_mid = silu(dg) * du``,
        ``delta = Δ_down(h_mid)``.
      * Exact SwiGLU path (when ``base_gate`` and ``base_up`` are provided): evaluates
        ``act_tot = silu(base_gate + dg) * (base_up + du)`` and returns
        ``base_down_fn(act_tot - act_base) + Δ_down(act_tot)``.
      * ``out_only`` path (when ``base_act`` is provided): evaluates ``Δ_down(base_act)``.
      * Optionally scales by ``shared_gate_weight`` (e.g. ``sigmoid(shared_expert_gate(x))``);
        when omitted, returns the ungated delta ready to add onto ``buf.y[:R, shared_slot]``.

    Strict no-op returning ``None`` when ``lora_bank is None`` or ``not active``.
    """
    if lora_bank is None or not active:
        return None

    gate_lora = lora_bank.get("mlp.shared_expert.gate_proj")
    up_lora = lora_bank.get("mlp.shared_expert.up_proj")
    down_lora = lora_bank.get("mlp.shared_expert.down_proj")
    res_lora = lora_bank.get("mlp.shared_expert.residual")
    if gate_lora is None and up_lora is None and down_lora is None and res_lora is None:
        return None

    target_dtype = x.dtype if out_dtype is None else out_dtype
    dg = (
        _eval_lora_delta(x, gate_lora, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=x.dtype)
        if gate_lora is not None
        else None
    )
    du = (
        _eval_lora_delta(x, up_lora, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=x.dtype)
        if up_lora is not None
        else None
    )

    delta: Optional[torch.Tensor] = None
    if base_gate is not None and base_up is not None:
        g_tot = base_gate.float() + (dg.float() if dg is not None else 0.0)
        u_tot = base_up.float() + (du.float() if du is not None else 0.0)
        act_tot = (F.silu(g_tot) * u_tot).to(x.dtype)
        if base_down_fn is not None:
            act_base = (F.silu(base_gate.float()) * base_up.float()).to(x.dtype)
            delta = base_down_fn(act_tot - act_base).to(target_dtype)
        if down_lora is not None:
            d_dn = _eval_lora_delta(
                act_tot, down_lora, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=target_dtype
            )
            if d_dn is not None:
                delta = d_dn if delta is None else (delta + d_dn)
    else:
        h_mid: Optional[torch.Tensor] = None
        if dg is not None and du is not None:
            h_mid = (F.silu(dg.float()) * du.float()).to(x.dtype)
        elif dg is not None:
            h_mid = F.silu(dg.float()).to(x.dtype)
        elif du is not None:
            h_mid = du

        if base_act is not None:
            h_in = base_act if h_mid is None else (base_act + h_mid)
        else:
            h_in = h_mid

        if h_in is not None:
            if down_lora is not None:
                delta = _eval_lora_delta(
                    h_in, down_lora, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=target_dtype
                )
            if base_down_fn is not None and h_mid is not None:
                d_base = base_down_fn(h_mid).to(target_dtype)
                delta = d_base if delta is None else (delta + d_base)

    # Linear dense shared-expert residual bypass (exact O(Delta) train/serving parity)
    if res_lora is not None:
        d_res = _eval_lora_delta(
            x, res_lora, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=target_dtype
        )
        if d_res is not None:
            delta = d_res if delta is None else (delta + d_res)

    if delta is None:
        return None

    token_mask = getattr(lora_bank, "_active_token_mask", None)
    if token_mask is not None:
        rows = delta.shape[0]
        m = token_mask[:rows].to(device=delta.device, dtype=delta.dtype).reshape(rows, 1)
        delta = delta * m

    if shared_gate_weight is not None:
        gw = shared_gate_weight.to(device=delta.device, dtype=torch.float32)
        while gw.ndim < delta.ndim:
            gw = gw.unsqueeze(-1)
        delta = (delta.float() * gw).to(target_dtype)

    return delta


def select_reduced_topk_rows(
    logits: torch.Tensor,
    pick_out: torch.Tensor,
    wts_out: torch.Tensor,
    *,
    top_k: int,
    num_experts: int,
    skip_id: Optional[int] = None,
) -> None:
    """Select ``top_k <= slots - 1`` routed experts + shared expert into fixed-width ``pick_out``/``wts_out``.

    Preserves SparkFold's static buffer shape ``[R, buf.slots]`` (CUDA-graph safe) under ``R2``
    reduced-expert passes: slots ``0..top_k-1`` hold top-``top_k`` routed experts with BF16-rounded
    softmax weights, slot ``top_k`` holds the shared expert (id ``num_experts``) with BF16-rounded
    sigmoid gate weight, and unused slots ``top_k+1..slots-1`` receive ``skip_id = num_experts + 1``
    (skipped by EXL3 ``routed``) and weight ``0.0``.
    """
    rows = logits.shape[0]
    slots = pick_out.shape[1]
    k = int(top_k)
    n_exp = int(num_experts)
    if not (1 <= k <= slots - 1):
        raise ValueError(f"top_k ({k}) must lie in [1, {slots - 1}]")
    if logits.shape[1] < n_exp + 1:
        raise ValueError(f"logits width ({logits.shape[1]}) < num_experts + 1 ({n_exp + 1})")

    routed_logits = logits[:rows, :n_exp].float()
    # Deterministic tie-breaking to lower expert id (matches SparkFold _topk_rows)
    vals, idx = torch.topk(routed_logits, k, dim=-1, largest=True, sorted=True)
    top_v = vals[:, :1]
    exs = torch.exp(vals - top_v)
    w = (exs / exs.sum(dim=-1, keepdim=True)).to(torch.bfloat16).float()

    sg = logits[:rows, n_exp].to(torch.bfloat16).float()
    sgw = torch.sigmoid(sg).to(torch.bfloat16).float()

    pad_expert = (n_exp + 1) if skip_id is None else int(skip_id)
    pick_out[:rows, :k].copy_(idx.to(pick_out.dtype))
    wts_out[:rows, :k].copy_(w.to(wts_out.dtype))
    pick_out[:rows, k].fill_(n_exp)
    wts_out[:rows, k].copy_(sgw.to(wts_out.dtype))
    if k + 1 < slots:
        pick_out[:rows, k + 1 :].fill_(pad_expert)
        wts_out[:rows, k + 1 :].zero_()


# =============================================================================
# 4. SparkFold-Faithful Looped Trunk Execution (looped_compute)
# =============================================================================


def _resolve_sparkfold_callbacks(
    embed_fn: Optional[Callable[..., Any]],
    layer_fn: Optional[Callable[..., Any]],
    writeback_fn: Optional[Callable[..., Any]],
    finish_fn: Optional[Callable[..., Any]],
) -> Tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    if None not in (embed_fn, layer_fn, writeback_fn, finish_fn):
        return embed_fn, layer_fn, writeback_fn, finish_fn  # type: ignore[return-value]
    hooks = _ENGINE_HOOKS
    res_embed = embed_fn or (hooks.embed if hooks is not None else None)
    res_layer = layer_fn or (hooks.layer_forward if hooks is not None else None)
    res_wb = writeback_fn or (hooks.writeback if hooks is not None else None)
    res_fin = finish_fn or (hooks.finish if hooks is not None else None)
    if None in (res_embed, res_layer, res_wb, res_fin):
        raise RuntimeError(
            "looped_compute requires explicit embed_fn/layer_fn/writeback_fn/finish_fn callbacks "
            "or registered EngineLayerHooks (via register_engine_hooks())"
        )
    return res_embed, res_layer, res_wb, res_fin  # type: ignore[return-value]


@torch.no_grad()
def looped_compute(
    runtime: Optional[SparkFoldLoopRuntime],
    w: Any,
    segs: Sequence[Any],
    b: Any,
    *,
    logits: bool = True,
    context: Optional[int] = None,
    ends: Sequence[int] = (),
    cuts: Sequence[Any] = (),
    features: Any = None,
    in_think: Union[bool, torch.Tensor] = True,
    num_passes: Optional[int] = None,
    early_exit_state: Optional[EarlyExitState] = None,
    loop_state: Optional[LoopPassState] = None,
    ablate_adapters: bool = False,
    embed_fn: Optional[Callable[..., Any]] = None,
    image_embed_fn: Optional[Callable[..., Any]] = None,
    layer_fn: Optional[Callable[..., Any]] = None,
    writeback_fn: Optional[Callable[..., Any]] = None,
    finish_fn: Optional[Callable[..., Any]] = None,
    stock_compute_fn: Optional[Callable[..., Any]] = None,
    return_stats: bool = False,
) -> Any:
    """SparkFold-faithful Prelude -> T-pass Core -> Coda execution using delayed-HC ``_writeback``.

    * When ``runtime is None``, ``not runtime.is_active``, or ``effective_T == 1`` (including
      ``R1`` ``loop_span="think_only"`` when ``in_think=False``): delegates directly to stock
      single-pass execution with ZERO adapter calls (``max_abs == 0.0``).
    * When active (``effective_T > 1``):
      1. Prelude ``0..core_start-1`` -> materialize ``pending`` via ``writeback_fn`` -> ``anchor``.
      2. Pass 0 (``core_start..core_end-1``): full ``top_k``, no LoRA, pass-0 caches ->
         materialize ``pending`` -> ``m_prev``.
      3. Extra passes ``p = 1..effective_T - 1``: ``apply_entry``, per-layer ``writeback_fn`` +
         ``apply_mixer`` + pass-``p`` isolated cache + ``R2`` ``effective_top_k(p, effective_T)`` +
         pass-``p`` core LoRAs, optional ``R3`` ``check_early_exit``.
      4. Optional ``LoopCD-Hidden`` (``apply_loop_cd``).
      5. Coda ``core_end..num_layers-1`` with coda LoRAs enabled, then ``finish_fn``.
    """
    c = w.cfg
    R = int(segs[-1][2])
    full_top_k = int(_cfg_attr(c, "top_k", "num_experts_per_tok", default=10))
    streams = int(_cfg_attr(c, "streams", "hc_count", default=4))
    effective_T = (
        1
        if runtime is None
        else runtime.effective_passes(in_think=in_think, num_passes=num_passes)
    )
    t1_ctrl_active = bool(
        runtime is not None
        and runtime.is_active
        and runtime.cfg.t1_lora_control
        and effective_T <= 1
        and not ablate_adapters
        and not (runtime.cfg.loop_span == "think_only" and isinstance(in_think, bool) and not in_think)
    )

    # ------------------------------------------------------------------ Stock T=1 bypass (0 adapter calls)
    if runtime is None or not runtime.is_active or (effective_T <= 1 and not t1_ctrl_active):
        if loop_state is not None:
            loop_state._gdn_synced_in_think = False
            loop_state.note_forward_passes(
                1, in_think=bool(in_think) if isinstance(in_think, bool) else True
            )
        stats = LoopComputeStats(
            bypassed=True,
            effective_passes=1,
            passes_run=1,
            top_k_per_pass=[full_top_k],
            loopcd_info={"applied": False, "outlier_count": 0, "thinking_gated": False},
        )
        if runtime is not None:
            runtime.last_stats = stats

        if stock_compute_fn is not None:
            out = stock_compute_fn(
                w, segs, b, logits=logits, context=context, ends=ends, cuts=cuts, features=features
            )
            return (out, stats) if return_stats else out

        emb, lay, _wb, fin = _resolve_sparkfold_callbacks(embed_fn, layer_fn, writeback_fn, finish_fn)
        emb(w, b.ids[:R], streams, b.h[:R])
        if getattr(b, "prefill", False) and image_embed_fn is not None:
            image_embed_fn(segs, b, streams)
        if features is not None:
            target, source = features
            b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, streams))
        pending = None
        for layer in w.layers:
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=full_top_k,
                lora_bank=None,
                context=context,
                cuts=cuts,
            )
        out = fin(w, w.mixer, b, R, pending, logits=logits, ends=ends)
        return (out, stats) if return_stats else out

    # ------------------------------------------------------------------ Opt-in T=1 Think-Gated LoRA Control (RT-06)
    if t1_ctrl_active:
        cfg = runtime.cfg
        emb, lay, _wb, fin = _resolve_sparkfold_callbacks(embed_fn, layer_fn, writeback_fn, finish_fn)
        adapter = runtime.ensure_adapter(b.h.device, dtype=b.h.dtype)
        adapter.set_core_lora_state(active=True, p_idx=0, rem_idx=0)
        adapter.set_coda_lora_active(True)
        emb(w, b.ids[:R], streams, b.h[:R])
        if getattr(b, "prefill", False) and image_embed_fn is not None:
            image_embed_fn(segs, b, streams)
        if features is not None:
            target, source = features
            b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, streams))
        pending = None
        for lid, layer in enumerate(w.layers):
            bank: Optional[LayerLoRABank] = None
            if cfg.core_start <= lid < cfg.core_end:
                bank = adapter.core_steps[lid - cfg.core_start].layer  # type: ignore[assignment]
            elif lid >= cfg.core_end and (lid - cfg.core_end) < len(adapter.coda):
                bank = adapter.coda[lid - cfg.core_end]  # type: ignore[assignment]
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=full_top_k,
                lora_bank=bank,
                context=context,
                cuts=cuts,
            )
        out = fin(w, w.mixer, b, R, pending, logits=logits, ends=ends)
        stats = LoopComputeStats(
            bypassed=False,
            effective_passes=1,
            passes_run=1,
            top_k_per_pass=[full_top_k],
            loopcd_info={"applied": False, "outlier_count": 0, "thinking_gated": False},
        )
        runtime.last_stats = stats
        return (out, stats) if return_stats else out

    # ------------------------------------------------------------------ Active T > 1 Looped Execution
    cfg = runtime.cfg
    capturing = bool(b.h.is_cuda and torch.cuda.is_current_stream_capturing())
    # Seed extra-pass GDN states from Pass-0 on False->True <think> entry (0% prefill TTFT, zero prompt amnesia)
    if loop_state is not None and not getattr(b, "prefill", False) and not capturing and segs:
        loop_state.maybe_seed_gdn_before_step(segs[0][0], prefill=False)
    emb, lay, wb, fin = _resolve_sparkfold_callbacks(embed_fn, layer_fn, writeback_fn, finish_fn)

    if len(w.layers) != cfg.num_hidden_layers:
        raise ValueError(
            f"Weights layer count ({len(w.layers)}) != LoopConfig.num_hidden_layers ({cfg.num_hidden_layers})"
        )

    use_prefold_path = bool(
        not ablate_adapters
        and runtime.use_sm121_kernels
        and (
            runtime.sidecar is not None
            or runtime.sidecar_path is not None
            or runtime.adapter is None
            or not runtime.adapter.training
        )
    )

    if use_prefold_path:
        sidecar = runtime.ensure_prefolded(effective_T, device=b.h.device, dtype=b.h.dtype)
        scratch = runtime.get_scratch(
            R,
            b.h.device,
            b.h.dtype,
            num_passes=effective_T,
            max_rows_hint=getattr(b, "rows", R),
            is_prefill=bool(getattr(b, "prefill", False)),
        )

        emb(w, b.ids[:R], streams, b.h[:R])
        if getattr(b, "prefill", False) and image_embed_fn is not None:
            image_embed_fn(segs, b, streams)
        if features is not None:
            target, source = features
            b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, streams))

        # 1. Prelude (0 .. core_start - 1): frozen, full top_k, pass 0, no LoRA
        pending = None
        for layer in w.layers[: cfg.core_start]:
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=full_top_k,
                lora_bank=None,
                context=context,
                cuts=cuts,
            )
        if pending is not None:
            wb(b.h, b, R, c, pending)
            pending = None
        scratch.anchor[:R].copy_(b.h[:R])
        anchor = scratch.anchor[:R]

        # 2. Core Pass 0 (core_start .. core_end - 1): frozen, full top_k, pass-0 caches, no LoRA
        k0 = cfg.effective_top_k(0, effective_T)
        top_k_history: List[int] = [k0]
        for layer in w.layers[cfg.core_start : cfg.core_end]:
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=k0,
                lora_bank=None,
                context=context,
                cuts=cuts,
            )
        if pending is not None:
            wb(b.h, b, R, c, pending)
            pending = None
        scratch.pass_outs[0, :R].copy_(b.h[:R])
        m_prev = scratch.pass_outs[0, :R]
        passes_run = 1

        # 3. Core Extra Passes p = 1 .. effective_T - 1 (pre-folded sidecar + SM121 kernels + static scratch)
        prev_delta: Optional[torch.Tensor] = None
        exit_decisions: List[EarlyExitDecision] = []
        exit_cfg = (
            EarlyExitConfig(
                tau=cfg.exit_tau,
                min_passes=cfg.exit_min_passes,
                max_passes=effective_T,
                cos_min=cfg.exit_cos_min,
                outlier_rms_thresh=cfg.loopcd_outlier_rms_thresh,
                hc_count=cfg.hc_count,
            )
            if (cfg.exit_tau is not None and effective_T > 1 and not capturing)
            else None
        )

        for p in range(1, effective_T):
            kp = cfg.effective_top_k(p, effective_T)
            top_k_history.append(kp)
            ppass = sidecar.get_pass(p)
            _run_prefolded_core_pass(
                cfg,
                ppass,
                w,
                segs,
                b,
                R,
                c,
                anchor=anchor,
                m_prev=m_prev,
                pass_idx=p,
                top_k=kp,
                scratch=scratch,
                context=context,
                lay=lay,
                wb=wb,
            )
            scratch.pass_outs[p, :R].copy_(b.h[:R])
            cur_out = scratch.pass_outs[p, :R]
            passes_run = p + 1

            if exit_cfg is not None and p < effective_T - 1:
                cur_delta = cur_out.float() - m_prev.float()
                dec = check_early_exit(
                    m_prev,
                    cur_out,
                    passes_run=passes_run,
                    prev_delta=prev_delta,
                    config=exit_cfg,
                    state=early_exit_state,
                    eps=cfg.rms_norm_eps,
                )
                exit_decisions.append(dec)
                m_prev = cur_out
                prev_delta = cur_delta
                if dec.should_halt:
                    break
            else:
                m_prev = cur_out

        in_think_bool = bool(in_think) if isinstance(in_think, bool) else True
        if loop_state is not None:
            loop_state.note_forward_passes(passes_run, in_think=in_think_bool)
        for seg in segs:
            ls = getattr(seg[0], "loop_state", None)
            if ls is not None and ls is not loop_state:
                ls.note_forward_passes(passes_run, in_think=in_think_bool)

        # 4. Optional LoopCD-Hidden (single-launch fused kernel, zero host sync during graph capture)
        thinking_gated = bool(cfg.loopcd_thinking_only and isinstance(in_think, bool) and not in_think)
        if cfg.loopcd_beta != 0.0 and passes_run >= 2 and not thinking_gated:
            h_last = scratch.pass_outs[passes_run - 1, :R]
            h_prev = scratch.pass_outs[passes_run - 2, :R]
            fused_loopcd_hidden_blend(
                h_last,
                h_prev,
                beta=cfg.loopcd_beta,
                rms_match=cfg.loopcd_rms_match,
                outlier_thresh=cfg.loopcd_outlier_rms_thresh,
                hc_count=cfg.hc_count,
                eps=cfg.rms_norm_eps,
                per_stream_outlier=cfg.loopcd_per_stream_outlier,
                per_stream_rms_match=cfg.loopcd_per_stream_rms_match,
                thinking_mask=(in_think if cfg.loopcd_thinking_only else None),
                out=b.h[:R],
            )
            outlier_cnt = 0
            if not capturing and return_stats and cfg.loopcd_outlier_rms_thresh > 0.0:
                hf = h_last.float()
                eff_hc = cfg.hc_count if (cfg.loopcd_per_stream_outlier and cfg.hc_count > 1) else 1
                if eff_hc > 1 and hf.shape[-1] % eff_hc == 0:
                    g = hf.reshape(*hf.shape[:-1], eff_hc, hf.shape[-1] // eff_hc)
                    rms_g = torch.sqrt(torch.mean(g * g, dim=-1, keepdim=True) + cfg.rms_norm_eps)
                    outlier_cnt = int((g.abs() > (cfg.loopcd_outlier_rms_thresh * rms_g)).sum().item())
                else:
                    rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + cfg.rms_norm_eps)
                    outlier_cnt = int((hf.abs() > (cfg.loopcd_outlier_rms_thresh * rms)).sum().item())
            loopcd_info = {
                "applied": True,
                "beta": float(cfg.loopcd_beta),
                "outlier_count": outlier_cnt,
                "thinking_gated": False,
            }
        else:
            loopcd_info = {
                "applied": False,
                "outlier_count": 0,
                "thinking_gated": thinking_gated,
            }

        # R1 mixed-tensor think_only guard: non-think rows retain exact Pass-0 core output
        # and skip Coda LoRAs (exact parity with live decode & multi-stream batching).
        coda_tok_mask: Optional[torch.Tensor] = None
        if cfg.loop_span == "think_only" and isinstance(in_think, torch.Tensor):
            tm_row = in_think[:R].to(device=b.h.device, dtype=torch.bool).reshape(-1)
            if not bool(tm_row.all().item()):
                coda_tok_mask = tm_row
                b.h[:R].copy_(torch.where(tm_row.unsqueeze(-1), b.h[:R], scratch.pass_outs[0, :R]))

        # 5. Coda (core_end .. num_layers - 1) with pre-folded coda LoRAs
        pending = None
        for coda_idx, layer in enumerate(w.layers[cfg.core_end :]):
            coda_bank: Optional[PrefoldedLoRABank] = (
                PrefoldedLoRABank(sidecar.coda_loras[coda_idx], scratch_tmp=scratch.lora_tmp)
                if coda_idx < len(sidecar.coda_loras)
                else None
            )
            if coda_bank is not None and coda_tok_mask is not None:
                setattr(coda_bank, "_active_token_mask", coda_tok_mask)
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=full_top_k,
                lora_bank=coda_bank,
                context=context,
                cuts=cuts,
            )

        out = fin(w, w.mixer, b, R, pending, logits=logits, ends=ends)
        stats = LoopComputeStats(
            bypassed=False,
            effective_passes=effective_T,
            passes_run=passes_run,
            top_k_per_pass=top_k_history,
            early_exit_decisions=exit_decisions,
            loopcd_info=loopcd_info,
        )
        runtime.last_stats = stats
        return (out, stats) if return_stats else out

    # Fallback unfused path (ablate_adapters=True, adapter.training=True, or TF_LOOP_SM121_KERNELS=0)
    adapter = runtime.ensure_adapter(b.h.device, dtype=b.h.dtype)

    emb(w, b.ids[:R], streams, b.h[:R])
    if getattr(b, "prefill", False) and image_embed_fn is not None:
        image_embed_fn(segs, b, streams)
    if features is not None:
        target, source = features
        b.h.index_copy_(0, target, source.to(b.h.dtype).repeat(1, streams))

    # 1. Prelude (0 .. core_start - 1): frozen, full top_k, pass 0, no LoRA
    pending = None
    for layer in w.layers[: cfg.core_start]:
        pending = lay(
            layer,
            w,
            segs,
            b,
            R,
            pending,
            pass_idx=0,
            top_k=full_top_k,
            lora_bank=None,
            context=context,
            cuts=cuts,
        )
    if pending is not None:
        wb(b.h, b, R, c, pending)
        pending = None
    anchor = b.h[:R].clone()

    # 2. Core Pass 0 (core_start .. core_end - 1): frozen, full top_k, pass-0 caches, no LoRA
    adapter.set_core_lora_state(active=False)
    k0 = cfg.effective_top_k(0, effective_T)
    top_k_history = [k0]
    for layer in w.layers[cfg.core_start : cfg.core_end]:
        pending = lay(
            layer,
            w,
            segs,
            b,
            R,
            pending,
            pass_idx=0,
            top_k=k0,
            lora_bank=None,
            context=context,
            cuts=cuts,
        )
    if pending is not None:
        wb(b.h, b, R, c, pending)
        pending = None
    m_prev = b.h[:R].clone()
    core_outs: List[torch.Tensor] = [m_prev]

    # 3. Core Extra Passes p = 1 .. effective_T - 1
    prev_delta = None
    exit_decisions = []
    exit_cfg = (
        EarlyExitConfig(
            tau=cfg.exit_tau,
            min_passes=cfg.exit_min_passes,
            max_passes=effective_T,
            cos_min=cfg.exit_cos_min,
            outlier_rms_thresh=cfg.loopcd_outlier_rms_thresh,
            hc_count=cfg.hc_count,
        )
        if (cfg.exit_tau is not None and effective_T > 1 and not adapter.training)
        else None
    )

    for p in range(1, effective_T):
        p_idx = p - 1
        rem_idx = effective_T - 1 - p
        kp = cfg.effective_top_k(p, effective_T)
        top_k_history.append(kp)

        if ablate_adapters:
            adapter.set_core_lora_state(active=False)
            x_entry = anchor if cfg.mode in ("gated_workspace", "anchor_reset") else m_prev
        else:
            adapter.set_core_lora_state(active=True, p_idx=p_idx, rem_idx=rem_idx)
            x_entry = adapter.apply_entry(anchor, m_prev, pass_idx=p, num_passes=effective_T)

        b.h[:R].copy_(x_entry)
        pending = None

        for step_idx, layer in enumerate(w.layers[cfg.core_start : cfg.core_end]):
            if not ablate_adapters:
                if pending is not None:
                    wb(b.h, b, R, c, pending)
                    pending = None
                mixed_h = adapter.apply_mixer(
                    step_idx, b.h[:R], m_prev, pass_idx=p, num_passes=effective_T
                )
                if mixed_h.data_ptr() != b.h[:R].data_ptr():
                    b.h[:R].copy_(mixed_h)
            bank: Optional[LayerLoRABank] = (
                None if ablate_adapters else adapter.core_steps[step_idx].layer  # type: ignore[assignment]
            )
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=p,
                top_k=kp,
                lora_bank=bank,
                context=context,
                cuts=(),
            )

        if pending is not None:
            wb(b.h, b, R, c, pending)
            pending = None

        if not ablate_adapters and cfg.mode == "residual_refine":
            gated = adapter.apply_residual_gate(b.h[:R], m_prev, pass_idx=p)
            if gated.data_ptr() != b.h[:R].data_ptr():
                b.h[:R].copy_(gated)

        cur_out = b.h[:R].clone()
        core_outs.append(cur_out)
        cur_delta = cur_out.float() - m_prev.float()

        if exit_cfg is not None and p < effective_T - 1:
            dec = check_early_exit(
                m_prev,
                cur_out,
                passes_run=p + 1,
                prev_delta=prev_delta,
                config=exit_cfg,
                state=early_exit_state,
                eps=cfg.rms_norm_eps,
            )
            exit_decisions.append(dec)
            m_prev = cur_out
            prev_delta = cur_delta
            if dec.should_halt:
                break
        else:
            m_prev = cur_out
            prev_delta = cur_delta

    passes_run = len(core_outs)
    in_think_bool = bool(in_think) if isinstance(in_think, bool) else True
    if loop_state is not None:
        loop_state.note_forward_passes(passes_run, in_think=in_think_bool)
    for seg in segs:
        ls = getattr(seg[0], "loop_state", None)
        if ls is not None and ls is not loop_state:
            ls.note_forward_passes(passes_run, in_think=in_think_bool)

    # 4. Optional LoopCD-Hidden (eval only, outlier-guarded, <think>-gated)
    if not ablate_adapters:
        h_core, loopcd_info = adapter.apply_loop_cd(
            core_outs,
            thinking=in_think,
            return_stats=True,
        )
        if h_core.data_ptr() != b.h[:R].data_ptr():
            b.h[:R].copy_(h_core)
    else:
        b.h[:R].copy_(core_outs[-1])
        loopcd_info = {"applied": False, "outlier_count": 0, "thinking_gated": False}

    # R1 mixed-tensor think_only guard: non-think rows retain exact Pass-0 core output
    # and skip Coda LoRAs (100% parity with live decode & training).
    coda_tok_mask_u: Optional[torch.Tensor] = None
    if cfg.loop_span == "think_only" and isinstance(in_think, torch.Tensor):
        tm_row = in_think[:R].to(device=b.h.device, dtype=torch.bool).reshape(-1)
        if not bool(tm_row.all().item()):
            coda_tok_mask_u = tm_row
            b.h[:R].copy_(torch.where(tm_row.unsqueeze(-1), b.h[:R], core_outs[0]))

    # 5. Coda (core_end .. num_layers - 1) with coda LoRAs active
    coda_active = not ablate_adapters
    adapter.set_coda_lora_active(coda_active)
    if coda_tok_mask_u is not None:
        for cb in adapter.coda:
            setattr(cb, "_active_token_mask", coda_tok_mask_u)
    pending = None
    try:
        for coda_idx, layer in enumerate(w.layers[cfg.core_end :]):
            bank = (
                adapter.coda[coda_idx]  # type: ignore[assignment]
                if (coda_active and coda_idx < len(adapter.coda))
                else None
            )
            pending = lay(
                layer,
                w,
                segs,
                b,
                R,
                pending,
                pass_idx=0,
                top_k=full_top_k,
                lora_bank=bank,
                context=context,
                cuts=cuts,
            )
    finally:
        if coda_tok_mask_u is not None:
            for cb in adapter.coda:
                if hasattr(cb, "_active_token_mask"):
                    delattr(cb, "_active_token_mask")

    out = fin(w, w.mixer, b, R, pending, logits=logits, ends=ends)
    stats = LoopComputeStats(
        bypassed=False,
        effective_passes=effective_T,
        passes_run=passes_run,
        top_k_per_pass=top_k_history,
        early_exit_decisions=exit_decisions,
        loopcd_info=loopcd_info,
    )
    runtime.last_stats = stats
    return (out, stats) if return_stats else out


def _run_prefolded_core_pass(
    cfg: LoopConfig,
    ppass: PrefoldedPass,
    w: Any,
    segs: Sequence[Any],
    b: Any,
    R: int,
    c: Any,
    *,
    anchor: torch.Tensor,
    m_prev: torch.Tensor,
    pass_idx: int,
    top_k: int,
    scratch: LoopKernelScratch,
    context: Optional[int],
    lay: Callable[..., Any],
    wb: Callable[..., Any],
) -> None:
    """Execute one extra core pass using pre-folded tensors, SM121 decode kernels, and static scratch."""
    if cfg.mode == "gated_workspace" and ppass.workspace_entry is not None:
        ent = ppass.workspace_entry
        fused_hc_workspace_entry(
            anchor,
            m_prev,
            ent.norm_s_weight,
            ent.norm_a_weight,
            ent.entry_a,
            ent.entry_b,
            ent.gs_eff,
            ent.gm_eff,
            hc_count=cfg.hc_count,
            eps=cfg.rms_norm_eps,
            gs_pre_tanh=True,
            out=b.h[:R],
            scratch_cat=scratch.cat,
            scratch_rms_a=scratch.rms_a,
            scratch_inv_rms_s=scratch.inv_rms_s,
            scratch_z=scratch.z,
        )
    elif cfg.mode == "anchor_reset":
        b.h[:R].copy_(anchor)
    else:
        b.h[:R].copy_(m_prev)

    pending = None
    for step_idx, layer in enumerate(w.layers[cfg.core_start : cfg.core_end]):
        if pending is not None:
            wb(b.h, b, R, c, pending)
            pending = None
        mix = ppass.mixers[step_idx]
        fused_hc_cross_pass_mixer(
            b.h[:R],
            m_prev,
            mix.norm_weight,
            mix.mix_a,
            mix.mix_b,
            mix.g_eff,
            mix.dk_eff,
            hc_count=cfg.hc_count,
            eps=cfg.rms_norm_eps,
            out=b.h[:R],
            scratch_u=scratch.u,
            scratch_z=scratch.z,
        )
        bank = PrefoldedLoRABank(ppass.core_loras[step_idx], scratch_tmp=scratch.lora_tmp)
        pending = lay(
            layer,
            w,
            segs,
            b,
            R,
            pending,
            pass_idx=pass_idx,
            top_k=top_k,
            lora_bank=bank,
            context=context,
            cuts=(),
        )

    if pending is not None:
        wb(b.h, b, R, c, pending)
        pending = None

    if cfg.mode == "residual_refine" and ppass.residual_gate is not None:
        g_res = ppass.residual_gate.to(device=b.h.device, dtype=torch.float32)
        b.h[:R].copy_((m_prev.float() + torch.tanh(g_res) * (b.h[:R].float() - m_prev.float())).to(b.h.dtype))


@torch.no_grad()
def capture_looped_conditional_graph(
    runtime: SparkFoldLoopRuntime,
    w: Any,
    segs: Sequence[Any],
    b: Any,
    *,
    logits: bool = True,
    context: Optional[int] = None,
    ends: Sequence[int] = (),
    cuts: Sequence[Any] = (),
    in_think: bool = True,
    num_passes: Optional[int] = None,
    embed_fn: Optional[Callable[..., Any]] = None,
    layer_fn: Optional[Callable[..., Any]] = None,
    writeback_fn: Optional[Callable[..., Any]] = None,
    finish_fn: Optional[Callable[..., Any]] = None,
    stream: Optional[torch.cuda.Stream] = None,
) -> Optional[Tuple[Any, List[Tuple[int, torch.Tensor]]]]:
    """Capture a CUDA 13 ``EchoLockConditionalGraph`` for ``T >= 3`` device-side early exit (PDL OFF).

    Returns ``(cond_graph, [(halt_passes, echolock_conv_tensor), ...])`` or ``None`` if the
    compiled CUDA 13 conditional graph runtime is unavailable or ``effective_T < 3``.
    """
    cfg = runtime.cfg
    effective_T = runtime.effective_passes(in_think=in_think, num_passes=num_passes)
    if effective_T < 3 or cfg.exit_tau is None or not b.h.is_cuda:
        return None
    cond_graph = create_echolock_conditional_graph()
    if cond_graph is None:
        return None

    import gc

    c = w.cfg
    R = int(segs[-1][2])
    full_top_k = int(_cfg_attr(c, "top_k", "num_experts_per_tok", default=10))
    streams = int(_cfg_attr(c, "streams", "hc_count", default=4))
    emb, lay, wb, fin = _resolve_sparkfold_callbacks(embed_fn, layer_fn, writeback_fn, finish_fn)
    sidecar = runtime.ensure_prefolded(effective_T, device=b.h.device, dtype=b.h.dtype)
    scratch = runtime.get_scratch(
        R,
        b.h.device,
        b.h.dtype,
        num_passes=effective_T,
        max_rows_hint=getattr(b, "rows", R),
        is_prefill=False,
    )

    min_p = max(2, min(int(cfg.exit_min_passes), effective_T))
    if min_p >= effective_T:
        return None

    handles = [cond_graph.create_conditional_handle(0, True) for _ in range(min_p, effective_T)]
    cond_conv_pairs: List[Tuple[int, torch.Tensor]] = [
        (p, scratch.echolock_conv[p - 1 : p]) for p in range(min_p, effective_T)
    ]

    torch.cuda.synchronize()
    cap_stream = stream if stream is not None else torch.cuda.Stream(device=b.h.device)
    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        with torch.cuda.stream(cap_stream):
            # Stage 0: Embed + Prelude + Pass 0 + Mandatory extra passes (1 .. min_p - 1) + EchoLock gate 0
            cond_graph.begin_stage_capture()
            emb(w, b.ids[:R], streams, b.h[:R])
            pending = None
            for layer in w.layers[: cfg.core_start]:
                pending = lay(
                    layer, w, segs, b, R, pending,
                    pass_idx=0, top_k=full_top_k, lora_bank=None, context=context, cuts=cuts,
                )
            if pending is not None:
                wb(b.h, b, R, c, pending)
                pending = None
            scratch.anchor[:R].copy_(b.h[:R])
            anchor = scratch.anchor[:R]

            k0 = cfg.effective_top_k(0, effective_T)
            for layer in w.layers[cfg.core_start : cfg.core_end]:
                pending = lay(
                    layer, w, segs, b, R, pending,
                    pass_idx=0, top_k=k0, lora_bank=None, context=context, cuts=cuts,
                )
            if pending is not None:
                wb(b.h, b, R, c, pending)
                pending = None
            scratch.pass_outs[0, :R].copy_(b.h[:R])

            for p in range(1, min_p):
                kp = cfg.effective_top_k(p, effective_T)
                _run_prefolded_core_pass(
                    cfg, sidecar.get_pass(p), w, segs, b, R, c,
                    anchor=anchor, m_prev=scratch.pass_outs[p - 1, :R],
                    pass_idx=p, top_k=kp, scratch=scratch, context=context, lay=lay, wb=wb,
                )
                scratch.pass_outs[p, :R].copy_(b.h[:R])

            if cfg.loopcd_beta != 0.0:
                scratch.cd_prev[:R].copy_(scratch.pass_outs[min_p - 2, :R])
                scratch.cd_last[:R].copy_(scratch.pass_outs[min_p - 1, :R])

            fused_echolock_set_conditional(
                scratch.pass_outs[min_p - 1, :R],
                scratch.pass_outs[min_p - 2, :R],
                float(cfg.exit_tau),
                scratch.echolock_conv[min_p - 1 : min_p],
                scratch.echolock_ratio[min_p - 1 : min_p],
                handles[0],
                eps=cfg.rms_norm_eps,
                cos_min=cfg.exit_cos_min,
                invert_to_continue=True,
            )
            cond_graph.end_stage_capture()

            # Conditional IF nodes for passes p = min_p .. effective_T - 1
            for idx, p in enumerate(range(min_p, effective_T)):
                cond_graph.begin_if_capture(handles[idx])
                kp = cfg.effective_top_k(p, effective_T)
                _run_prefolded_core_pass(
                    cfg, sidecar.get_pass(p), w, segs, b, R, c,
                    anchor=anchor, m_prev=scratch.pass_outs[p - 1, :R],
                    pass_idx=p, top_k=kp, scratch=scratch, context=context, lay=lay, wb=wb,
                )
                scratch.pass_outs[p, :R].copy_(b.h[:R])
                if cfg.loopcd_beta != 0.0:
                    scratch.cd_prev[:R].copy_(scratch.pass_outs[p - 1, :R])
                    scratch.cd_last[:R].copy_(scratch.pass_outs[p, :R])
                if idx + 1 < len(handles):
                    fused_echolock_set_conditional(
                        scratch.pass_outs[p, :R],
                        scratch.pass_outs[p - 1, :R],
                        float(cfg.exit_tau),
                        scratch.echolock_conv[p : p + 1],
                        scratch.echolock_ratio[p : p + 1],
                        handles[idx + 1],
                        eps=cfg.rms_norm_eps,
                        cos_min=cfg.exit_cos_min,
                        invert_to_continue=True,
                    )
                cond_graph.end_if_capture()

            # Final Stage: optional LoopCD-Hidden + Coda + finish
            cond_graph.begin_stage_capture()
            thinking_gated = bool(cfg.loopcd_thinking_only and not in_think)
            if cfg.loopcd_beta != 0.0 and not thinking_gated:
                fused_loopcd_hidden_blend(
                    scratch.cd_last[:R],
                    scratch.cd_prev[:R],
                    beta=cfg.loopcd_beta,
                    rms_match=cfg.loopcd_rms_match,
                    outlier_thresh=cfg.loopcd_outlier_rms_thresh,
                    hc_count=cfg.hc_count,
                    eps=cfg.rms_norm_eps,
                    per_stream_outlier=cfg.loopcd_per_stream_outlier,
                    per_stream_rms_match=cfg.loopcd_per_stream_rms_match,
                    thinking_mask=(in_think if cfg.loopcd_thinking_only else None),
                    out=b.h[:R],
                )
            pending = None
            for coda_idx, layer in enumerate(w.layers[cfg.core_end :]):
                coda_bank = (
                    PrefoldedLoRABank(sidecar.coda_loras[coda_idx], scratch_tmp=scratch.lora_tmp)
                    if coda_idx < len(sidecar.coda_loras)
                    else None
                )
                pending = lay(
                    layer, w, segs, b, R, pending,
                    pass_idx=0, top_k=full_top_k, lora_bank=coda_bank, context=context, cuts=cuts,
                )
            fin(w, w.mixer, b, R, pending, logits=logits, ends=ends)
            cond_graph.end_stage_capture()

        cond_graph.instantiate()
    finally:
        if gc_enabled:
            gc.enable()
    torch.cuda.synchronize()
    return cond_graph, cond_conv_pairs


# =============================================================================
# 5. Opt-in ThinkGuard + Structural </think> Hook (SparkFoldThinkGuardHook)
# =============================================================================


def _minimal_tables(
    open_id: Optional[int] = None,
    close_id: Optional[int] = None,
    eos_ids: Optional[Sequence[int]] = None,
    *,
    token_profile: Optional[SpecialTokenProfile] = None,
) -> ThinkCloseTables:
    """Minimal fallback tables when no full tokenizer vocab is supplied."""
    prof = token_profile or SpecialTokenProfile()
    eff_open = int(open_id) if open_id is not None else prof.open_id
    eff_close = int(close_id) if close_id is not None else prof.close_id
    eff_eos = tuple(int(e) for e in eos_ids if int(e) >= 0) if eos_ids is not None else prof.eos_ids
    vocab: Dict[str, int] = {}
    if eff_open >= 0:
        vocab[prof.tags.think_start] = eff_open
    if eff_close >= 0:
        vocab[prof.tags.think_end] = eff_close
    if prof.newline_id >= 0:
        vocab["\n"] = prof.newline_id
    if prof.double_newline_id >= 0:
        vocab["\n\n"] = prof.double_newline_id
    for i, eid in enumerate(eff_eos):
        vocab[f"<eos_{i}>"] = int(eid)
    return ThinkCloseTables.from_vocab(
        vocab,
        profile=prof,
        open_id=eff_open,
        close_id=eff_close,
        eos_ids=eff_eos,
    )


@dataclass
class ThinkGuardSession:
    """Per-request mutable state for ``SparkFoldThinkGuardHook``."""

    close_state: ThinkCloseState
    guard_state: ThinkGuardState
    last_token_id: int = 0
    max_new_tokens: int = 0
    ignore_eos: bool = False
    stop_token_ids: Tuple[int, ...] = ()
    last_action: Optional[ThinkGuardAction] = None

    @property
    def in_think(self) -> bool:
        return bool(self.close_state.in_think)


class SparkFoldThinkGuardHook:
    """Opt-in runtime wrapper over ``flash_loop.guards`` (disabled by default, tokenizer-agnostic).

    Environment variables (via ``from_env()``):
      * ``TF_THINK_GUARD``: ``"1"`` to enable (default ``"0"`` -> strict no-op).
      * ``TF_THINK_SOFT_BIAS``: float progressive soft-landing close-tag logit ramp max (default ``0.0``).
      * ``TF_THINK_SOFT_FIRM_BIAS``: float stage-2 firm ramp max (default ``16.0``).
      * ``TF_THINK_BUDGET_FRAC``: float hard budget fraction of ``max_new_tokens`` (default ``0.75``).
      * ``TF_THINK_MAX_TOKENS``: int absolute thinking token cap (default ``24576``).
    """

    def __init__(
        self,
        config: Optional[ThinkGuardConfig] = None,
        *,
        tables: Optional[ThinkCloseTables] = None,
        vocab: Optional[Mapping[str, int]] = None,
        token_profile: Optional[SpecialTokenProfile] = None,
        tokenizer: Any = None,
        tags: Optional[ReasoningTagProfile] = None,
    ) -> None:
        resolved_profile = token_profile
        if resolved_profile is None and tokenizer is not None:
            resolved_profile = SpecialTokenProfile.from_tokenizer(tokenizer, tags=tags)
        elif resolved_profile is None and vocab is not None:
            resolved_profile = SpecialTokenProfile.from_vocab(vocab, tags=tags)
        elif resolved_profile is None and config is not None and config.token_profile is not None:
            resolved_profile = config.token_profile

        if config is None:
            self.cfg: ThinkGuardConfig = ThinkGuardConfig(enabled=False, token_profile=resolved_profile)
        else:
            if resolved_profile is not None and config.token_profile is None:
                self.cfg = ThinkGuardConfig(
                    enabled=config.enabled,
                    open_id=config.open_id,
                    close_id=config.close_id,
                    eos_id=config.eos_id,
                    eos_ids=config.eos_ids,
                    tool_open_id=config.tool_open_id,
                    tool_close_id=config.tool_close_id,
                    fence_ids=config.fence_ids,
                    boundary_ids=config.boundary_ids,
                    nl2_id=config.nl2_id,
                    token_profile=resolved_profile,
                    budget_frac=config.budget_frac,
                    abs_max_think=config.abs_max_think,
                    budget_grace=config.budget_grace,
                    soft_bias_max=config.soft_bias_max,
                    soft_firm_bias=config.soft_firm_bias,
                    soft_start_abs=config.soft_start_abs,
                    soft_end_abs=config.soft_end_abs,
                    soft_firm_abs=config.soft_firm_abs,
                    soft_start_frac=config.soft_start_frac,
                    soft_end_frac=config.soft_end_frac,
                    soft_firm_frac=config.soft_firm_frac,
                )
            else:
                self.cfg = config

        self.token_profile: SpecialTokenProfile = resolved_profile or SpecialTokenProfile.from_ids(
            open_id=self.cfg.open_id,
            close_id=self.cfg.close_id,
            eos_ids=self.cfg.eos_ids,
            eos_id=self.cfg.eos_id,
            tool_open_id=self.cfg.tool_open_id,
            tool_close_id=self.cfg.tool_close_id,
            double_newline_id=self.cfg.nl2_id,
            boundary_ids=self.cfg.boundary_ids,
            fence_ids=self.cfg.fence_ids,
            tags=tags,
        )
        self.guard: ThinkGuard = ThinkGuard(self.cfg)
        if tables is not None:
            self.tables: ThinkCloseTables = tables
        elif vocab is not None:
            self.tables = ThinkCloseTables.from_vocab(
                vocab,
                profile=self.token_profile,
                open_id=self.cfg.open_id if self.cfg.open_id >= 0 else None,
                close_id=self.cfg.close_id if self.cfg.close_id >= 0 else None,
                eos_ids=self.cfg.eos_ids if self.cfg.eos_ids else None,
            )
        elif tokenizer is not None:
            self.tables = ThinkCloseTables.from_tokenizer(tokenizer, tags=tags, profile=self.token_profile)
        else:
            self.tables = _minimal_tables(
                open_id=self.cfg.open_id,
                close_id=self.cfg.close_id,
                eos_ids=self.cfg.eos_ids,
                token_profile=self.token_profile,
            )
        if self.tables.fence_token_ids:
            self.cfg.fence_ids = self.tables.fence_token_ids
        self._default_session: Optional[ThinkGuardSession] = None

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    @classmethod
    def from_env(
        cls,
        *,
        vocab: Optional[Mapping[str, int]] = None,
        tables: Optional[ThinkCloseTables] = None,
        token_profile: Optional[SpecialTokenProfile] = None,
        tokenizer: Any = None,
        tags: Optional[ReasoningTagProfile] = None,
        env: Optional[Mapping[str, str]] = None,
        prefix: str = "TF_THINK_",
    ) -> "SparkFoldThinkGuardHook":
        src = os.environ if env is None else env
        prof = token_profile
        if prof is None and tokenizer is not None:
            prof = SpecialTokenProfile.from_tokenizer(tokenizer, tags=tags)
        elif prof is None and vocab is not None:
            prof = SpecialTokenProfile.from_vocab(vocab, tags=tags)
        cfg = ThinkGuardConfig(
            enabled=_parse_bool_env(src.get(f"{prefix}GUARD"), default=False),
            token_profile=prof,
            soft_bias_max=float(src.get(f"{prefix}SOFT_BIAS") or "0.0"),
            soft_firm_bias=float(src.get(f"{prefix}SOFT_FIRM_BIAS") or "16.0"),
            budget_frac=float(src.get(f"{prefix}BUDGET_FRAC") or "0.75"),
            abs_max_think=int(src.get(f"{prefix}MAX_TOKENS") or "24576"),
        )
        return cls(cfg, tables=tables, vocab=vocab, token_profile=prof, tokenizer=tokenizer, tags=tags)

    def attach_vocab(
        self,
        vocab: Mapping[str, int],
        *,
        tags: Optional[ReasoningTagProfile] = None,
    ) -> None:
        prof = SpecialTokenProfile.from_vocab(vocab, tags=tags or self.token_profile.tags)
        self.token_profile = prof
        if self.cfg.open_id < 0:
            self.cfg.open_id = prof.open_id
        if self.cfg.close_id < 0:
            self.cfg.close_id = prof.close_id
        if self.cfg.eos_id < 0:
            self.cfg.eos_id = prof.eos_id
        if not self.cfg.eos_ids:
            self.cfg.eos_ids = prof.eos_ids
        if self.cfg.tool_open_id < 0:
            self.cfg.tool_open_id = prof.tool_open_id
        if self.cfg.tool_close_id < 0:
            self.cfg.tool_close_id = prof.tool_close_id
        if not self.cfg.boundary_ids:
            self.cfg.boundary_ids = prof.boundary_ids
        if self.cfg.nl2_id < 0:
            self.cfg.nl2_id = prof.double_newline_id if prof.double_newline_id >= 0 else prof.newline_id
        self.tables = ThinkCloseTables.from_vocab(
            vocab,
            profile=prof,
            open_id=self.cfg.open_id if self.cfg.open_id >= 0 else None,
            close_id=self.cfg.close_id if self.cfg.close_id >= 0 else None,
            eos_ids=self.cfg.eos_ids if self.cfg.eos_ids else None,
        )
        if self.tables.fence_token_ids:
            self.cfg.fence_ids = self.tables.fence_token_ids

    def begin_request(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 0,
        ignore_eos: bool = False,
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> ThinkGuardSession:
        eff_stops = self.cfg.eos_ids if stop_token_ids is None else tuple(int(t) for t in stop_token_ids)
        close_st = ThinkCloseState.from_prompt_ids(prompt_ids, self.tables)
        guard_st = ThinkGuardState.from_prompt_ids(
            prompt_ids, open_id=self.cfg.open_id, close_id=self.cfg.close_id
        )
        last_tok = int(prompt_ids[-1]) if prompt_ids else 0
        sess = ThinkGuardSession(
            close_state=close_st,
            guard_state=guard_st,
            last_token_id=last_tok,
            max_new_tokens=int(max_new_tokens),
            ignore_eos=bool(ignore_eos),
            stop_token_ids=eff_stops,
        )
        self._default_session = sess
        return sess

    def reset(
        self,
        prompt_ids: Sequence[int] = (),
        *,
        max_new_tokens: int = 0,
        ignore_eos: bool = False,
        stop_token_ids: Optional[Sequence[int]] = None,
    ) -> ThinkGuardSession:
        return self.begin_request(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            stop_token_ids=stop_token_ids,
        )

    def _resolve_sessions(
        self,
        session: Optional[Union[ThinkGuardSession, Sequence[ThinkGuardSession]]],
        batch_size: int,
    ) -> List[ThinkGuardSession]:
        if session is None:
            if self._default_session is None:
                self._default_session = self.begin_request(())
            sessions = [self._default_session]
        elif isinstance(session, ThinkGuardSession):
            sessions = [session]
        else:
            sessions = list(session)
        if len(sessions) != batch_size:
            raise ValueError(f"Expected {batch_size} ThinkGuardSession(s), got {len(sessions)}")
        return sessions

    def in_think(self, session: Optional[ThinkGuardSession] = None) -> bool:
        sess = self._default_session if session is None else session
        if sess is None:
            return False
        return sess.in_think

    def mask_sample_logits(
        self,
        logits: torch.Tensor,
        *,
        session: Optional[Union[ThinkGuardSession, Sequence[ThinkGuardSession]]] = None,
        prev_ids: Optional[Sequence[int]] = None,
        max_new_tokens: Optional[Union[int, Sequence[int]]] = None,
    ) -> bool:
        """Apply soft-landing ``</think>`` bias + structural ``</think>``/EOS mask on ``[B, V]`` decode logits.

        Ordering invariant: soft-landing bias is applied BEFORE structural masking so illegal
        positions (mid-line, open code fence/backtick/quote) stay strictly ``-inf``.
        Strict no-op returning ``False`` when disabled.
        """
        if not self.enabled:
            return False
        bsz = logits.shape[0]
        sessions = self._resolve_sessions(session, bsz)
        pids = (
            [int(p) for p in prev_ids]
            if prev_ids is not None
            else [s.last_token_id for s in sessions]
        )
        if max_new_tokens is None:
            mts = [s.max_new_tokens for s in sessions]
        elif isinstance(max_new_tokens, int):
            mts = [int(max_new_tokens)] * bsz
        else:
            mts = [int(m) for m in max_new_tokens]
        igns = [s.ignore_eos for s in sessions]

        biased = self.guard.apply_close_bias_(
            logits,
            [s.guard_state for s in sessions],
            mts,
            igns,
        )
        masked = mask_think_close_sample(
            logits,
            [s.close_state for s in sessions],
            pids,
            self.tables,
        )
        return bool(biased or masked)

    def mask_verify_logits(
        self,
        logits: torch.Tensor,
        drafts: Union[torch.Tensor, Sequence[int], Sequence[Sequence[int]]],
        *,
        session: Optional[Union[ThinkGuardSession, Sequence[ThinkGuardSession]]] = None,
        prev_ids: Optional[Sequence[int]] = None,
        max_new_tokens: Optional[Union[int, Sequence[int]]] = None,
    ) -> bool:
        """Apply sample/verify-identical soft-landing bias + structural mask on ``[B * (K + 1), V]`` verify logits.

        Strict no-op returning ``False`` when disabled.
        """
        if not self.enabled:
            return False

        if isinstance(drafts, torch.Tensor):
            drafts_2d = drafts.unsqueeze(0) if drafts.ndim == 1 else drafts
        else:
            if len(drafts) == 0:
                drafts_2d = torch.empty((1, 0), dtype=torch.long, device=logits.device)
            elif isinstance(drafts[0], (list, tuple)):
                drafts_2d = torch.tensor(drafts, dtype=torch.long, device=logits.device)
            else:
                drafts_2d = torch.tensor([list(drafts)], dtype=torch.long, device=logits.device)

        bsz, k = drafts_2d.shape
        stride = k + 1
        sessions = self._resolve_sessions(session, bsz)
        pids = (
            [int(p) for p in prev_ids]
            if prev_ids is not None
            else [s.last_token_id for s in sessions]
        )
        if max_new_tokens is None:
            mts = [s.max_new_tokens for s in sessions]
        elif isinstance(max_new_tokens, int):
            mts = [int(max_new_tokens)] * bsz
        else:
            mts = [int(m) for m in max_new_tokens]

        biased = False
        if self.cfg.soft_bias_max > 0.0 and self.cfg.close_id < logits.shape[-1]:
            draft_lists = drafts_2d.detach().cpu().tolist()
            biases = [0.0] * (bsz * stride)
            for b_i, sess in enumerate(sessions):
                sim_phase = sess.guard_state.phase
                sim_think_toks = sess.guard_state.think_tokens
                sim_total = sess.guard_state.total_output_tokens
                for j in range(stride):
                    row = b_i * stride + j
                    if sim_phase == "think":
                        probe = ThinkGuardState(phase="think", think_tokens=sim_think_toks)
                        biases[row] = self.guard.close_bias(
                            probe,
                            max_new_tokens=mts[b_i],
                            ignore_eos=sess.ignore_eos,
                        )
                    if j < k:
                        tok = int(draft_lists[b_i][j])
                        if sim_total == 0 and tok == self.cfg.open_id:
                            sim_phase = "think"
                        sim_total += 1
                        if sim_phase == "think":
                            sim_think_toks += 1
                            if tok == self.cfg.close_id:
                                sim_phase = "visible"
            if any(bv != 0.0 for bv in biases):
                b_t = torch.tensor(biases, dtype=logits.dtype, device=logits.device)
                logits[:, self.cfg.close_id].add_(b_t)
                biased = True

        masked = mask_think_close_verify(
            logits,
            [s.close_state for s in sessions],
            drafts_2d,
            pids,
            self.tables,
        )
        return bool(biased or masked)

    def on_commit(
        self,
        emitted_tokens: Sequence[int],
        *,
        session: Optional[ThinkGuardSession] = None,
        max_new_tokens: Optional[int] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        ignore_eos: Optional[bool] = None,
    ) -> ThinkGuardAction:
        """Inspect & advance guard state on committed tokens; returns possibly rewritten tokens.

        Strict no-op returning unchanged tokens when disabled.
        """
        toks = [int(t) for t in emitted_tokens]
        if not self.enabled:
            return ThinkGuardAction(tokens=toks)

        sess = self._resolve_sessions(session, 1)[0]
        action = self.guard.step(
            sess.guard_state,
            toks,
            max_new_tokens=sess.max_new_tokens if max_new_tokens is None else int(max_new_tokens),
            stop_token_ids=sess.stop_token_ids if stop_token_ids is None else stop_token_ids,
            ignore_eos=sess.ignore_eos if ignore_eos is None else bool(ignore_eos),
        )
        for tok in action.tokens:
            sess.close_state.note(tok, self.tables)
        if action.tokens:
            sess.last_token_id = int(action.tokens[-1])
        sess.last_action = action
        return action


__all__ = [
    "EngineLayerHooks",
    "GDNPassSlot",
    "KV_BITS",
    "KV_GROUP",
    "LoopComputeStats",
    "LoopGDNScratch",
    "LoopKernelScratch",
    "LoopPassState",
    "PrefoldedLoRABank",
    "RegisteredEngineHooks",
    "SimpleKVCache",
    "SparkFoldLoopRuntime",
    "SparkFoldThinkGuardHook",
    "ThinkGuardSession",
    "ThinkSpanTracker",
    "apply_lora_to_attn_proj",
    "apply_lora_to_gdn_proj",
    "apply_lora_to_moe_router",
    "apply_lora_to_out",
    "capture_looped_conditional_graph",
    "clear_engine_hooks",
    "compute_shared_expert_lora_delta",
    "get_engine_hooks",
    "kv_row_bytes",
    "looped_compute",
    "read_only_kv_guard",
    "register_engine_hooks",
    "select_reduced_topk_rows",
    "shift_windows_torch",
]
