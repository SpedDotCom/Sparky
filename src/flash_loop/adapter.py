"""Canonical engine-agnostic PyTorch/CUDA recurrent-depth loop adapter modules.

Implements exact single-stream or multi-stream Hyper-Connection looping components (``hc_count >= 1``):
  * ``GroupedRMSNorm`` (per-stream RMSNorm preserving BF16/FP32 dtype)
  * ``HCWorkspaceEntry`` (anchor-grounded recurrent entry gate with step-0 bit-identity)
  * ``HCCrossPassMixer`` (low-rank cross-pass message with step-0 bit-identity)
  * ``PassConditionedLoRA`` / ``LoRALinear`` / ``SlicedLoRALinear`` (zero-init B, T=1 exact off-switch)
  * ``FlashLoopAdapter`` (complete canonical unfused adapter for Geometry Docket G0..G3 & R1..R3)
  * ``run_looped_trunk`` (engine-agnostic reference orchestrator for T=1..max_passes, R1/R2/R3)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from .config import LoopConfig
from .guards import (
    EarlyExitConfig,
    EarlyExitDecision,
    EarlyExitState,
    check_early_exit,
    outlier_guarded_loopcd_hidden,
)


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def rms_per_stream(x: torch.Tensor, hc_count: int, eps: float = 1e-6) -> torch.Tensor:
    """Compute per-(token, stream) RMS ``[..., hc_count, 1]`` in FP32 and broadcast to ``x.shape``."""
    if hc_count <= 0 or x.shape[-1] % hc_count != 0:
        raise ValueError(f"Last dim {x.shape[-1]} not divisible by hc_count={hc_count}")
    xf = x.float()
    d = xf.shape[-1] // hc_count
    grouped = xf.reshape(*xf.shape[:-1], hc_count, d)
    rms = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps))
    return rms.expand_as(grouped).reshape(xf.shape)


class GroupedRMSNorm(nn.Module):
    """Per-stream RMSNorm over ``dims = hc_count * group_size``, preserving input dtype.

    Normalizes each stream independently in FP32 (or FP64 if input is FP64) and casts back to
    ``x.dtype`` so BF16 activations are never silently promoted when master ``weight`` is FP32.
    """

    def __init__(self, dims: int, group_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dims <= 0 or group_size <= 0 or dims % group_size != 0:
            raise ValueError(f"dims ({dims}) must be a positive multiple of group_size ({group_size})")
        self.dims = int(dims)
        self.group_size = int(group_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dims, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        grouped = x.to(compute_dtype).reshape(*orig_shape[:-1], -1, self.group_size)
        normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + self.eps)
        out = normed.reshape(orig_shape) * self.weight.to(compute_dtype)
        return out.to(orig_dtype)


class HCWorkspaceEntry(nn.Module):
    """Multi-stream Hyper-Connection anchor-grounded recurrent entry gate (pass ``p >= 1``).

    Operates on widened 4-stream states ``[..., hc_count * hidden_size]``:
        ns    = norm_s(s_prev)
        na    = norm_a(anchor)
        s_hat = ns * rms_per_stream(anchor, hc_count)
        delta = (cat([ns, na]) @ entry_a.T) @ entry_b.T
        out   = anchor + tanh(g_state_eff) * (s_hat - anchor) + g_mix_eff * delta

    At step-0 initialization, ``g_state_* == 0`` and ``g_mix_* == 0`` so ``out == anchor``
    bit-for-bit (preserving ``bf16(-0.0)`` in pristine eval mode) while maintaining non-zero
    step-0 gradients to ``g_state_base`` and ``g_mix_base`` during training.
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int = 0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.hc_hidden = self.hc_count * self.hidden_size
        self.rank = min(int(rank), self.hc_hidden)
        self.eps = float(eps)

        self.norm_s = GroupedRMSNorm(self.hc_hidden, self.hidden_size, eps=self.eps)
        self.norm_a = GroupedRMSNorm(self.hc_hidden, self.hidden_size, eps=self.eps)

        self.entry_a = nn.Parameter(
            torch.randn(self.rank, self.hc_hidden * 2, dtype=torch.float32)
            * (1.0 / math.sqrt(self.hc_hidden * 2))
        )
        self.entry_b = nn.Parameter(
            torch.randn(self.hc_hidden, self.rank, dtype=torch.float32) * 1e-3
        )

        self.g_state_base = nn.Parameter(torch.zeros(self.hc_hidden, dtype=torch.float32))
        self.g_mix_base = nn.Parameter(torch.zeros(self.hc_hidden, dtype=torch.float32))

        self.has_pass_gates = int(max_extra_passes) > 0
        if self.has_pass_gates:
            m = int(max_extra_passes)
            self.g_state_pass = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.g_state_rem = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.g_mix_pass = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.g_mix_rem = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))

        self._pristine_zero_init: bool = True

    def mark_dirty(self) -> None:
        self._pristine_zero_init = False

    def train(self, mode: bool = True) -> "HCWorkspaceEntry":
        if mode:
            self._pristine_zero_init = False
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.mark_dirty()
        super()._load_from_state_dict(*args, **kwargs)

    def _effective_gates(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gs = self.g_state_base
        gm = self.g_mix_base
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            n_slots = self.g_state_pass.shape[0]
            pi = _clamp_slot(p_idx, n_slots, max_slot)
            ri = _clamp_slot(rem_idx, n_slots, max_slot)
            gs = gs + self.g_state_pass[pi] + self.g_state_rem[ri]
            gm = gm + self.g_mix_pass[pi] + self.g_mix_rem[ri]
        return torch.tanh(gs), gm

    @torch.no_grad()
    def fold_for_pass(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Return pre-folded pass-specific FP32 tensors for zero-indexing CUDA-Graph / Zig inference."""
        gs_eff, gm_eff = self._effective_gates(p_idx, rem_idx, max_slot)
        return {
            "norm_s.weight": self.norm_s.weight.detach().float().contiguous(),
            "norm_a.weight": self.norm_a.weight.detach().float().contiguous(),
            "entry_a_t": self.entry_a.detach().float().t().contiguous(),
            "entry_b_t": self.entry_b.detach().float().t().contiguous(),
            "gs_eff": gs_eff.detach().float().contiguous(),
            "gm_eff": gm_eff.detach().float().contiguous(),
        }

    def forward(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        if not self.training and self._pristine_zero_init:
            return anchor
        orig_dtype = anchor.dtype
        af = anchor.float()
        sf = s_prev.float()
        ns = self.norm_s(sf)
        na = self.norm_a(af)
        s_hat = ns * rms_per_stream(af, self.hc_count, eps=self.eps)

        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a.t()) @ self.entry_b.t()

        gs_eff, gm = self._effective_gates(p_idx, rem_idx, max_slot)
        out = af + gs_eff * (s_hat - af) + gm * delta
        return out.to(orig_dtype)


class HCCrossPassMixer(nn.Module):
    """Multi-stream Hyper-Connection low-rank cross-pass message from pass ``p - 1``.

    Computes in FP32:
        u     = norm(m_prev)
        delta = (u @ mix_a.T) @ mix_b.T
        out   = x + delta_kappa_eff * x + gamma_eff * delta
    """

    def __init__(
        self,
        hidden_size: int,
        hc_count: int,
        rank: int,
        max_extra_passes: int = 0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.hc_count = int(hc_count)
        self.hc_hidden = self.hc_count * self.hidden_size
        self.rank = min(int(rank), self.hc_hidden)
        self.eps = float(eps)

        self.norm = GroupedRMSNorm(self.hc_hidden, self.hidden_size, eps=self.eps)
        self.mix_a = nn.Parameter(
            torch.randn(self.rank, self.hc_hidden, dtype=torch.float32)
            * (1.0 / math.sqrt(self.hc_hidden))
        )
        self.mix_b = nn.Parameter(
            torch.randn(self.hc_hidden, self.rank, dtype=torch.float32) * 1e-3
        )
        self.gamma = nn.Parameter(torch.zeros(self.hc_hidden, dtype=torch.float32))
        self.delta_kappa = nn.Parameter(torch.zeros(self.hc_hidden, dtype=torch.float32))

        self.has_pass_gates = int(max_extra_passes) > 0
        if self.has_pass_gates:
            m = int(max_extra_passes)
            self.gamma_pass = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.gamma_rem = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.dkappa_pass = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))
            self.dkappa_rem = nn.Parameter(torch.zeros(m, self.hc_hidden, dtype=torch.float32))

        self._pristine_zero_init: bool = True

    def mark_dirty(self) -> None:
        self._pristine_zero_init = False

    def train(self, mode: bool = True) -> "HCCrossPassMixer":
        if mode:
            self._pristine_zero_init = False
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.mark_dirty()
        super()._load_from_state_dict(*args, **kwargs)

    def _effective_gates(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        g = self.gamma
        dk = self.delta_kappa
        if self.has_pass_gates and p_idx is not None and rem_idx is not None:
            n_slots = self.gamma_pass.shape[0]
            pi = _clamp_slot(p_idx, n_slots, max_slot)
            ri = _clamp_slot(rem_idx, n_slots, max_slot)
            g = g + self.gamma_pass[pi] + self.gamma_rem[ri]
            dk = dk + self.dkappa_pass[pi] + self.dkappa_rem[ri]
        return g, dk

    @torch.no_grad()
    def fold_for_pass(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        g_eff, dk_eff = self._effective_gates(p_idx, rem_idx, max_slot)
        return {
            "norm.weight": self.norm.weight.detach().float().contiguous(),
            "mix_a_t": self.mix_a.detach().float().t().contiguous(),
            "mix_b_t": self.mix_b.detach().float().t().contiguous(),
            "g_eff": g_eff.detach().float().contiguous(),
            "dk_eff": dk_eff.detach().float().contiguous(),
        }

    def forward(
        self,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> torch.Tensor:
        if not self.training and self._pristine_zero_init:
            return x
        orig_dtype = x.dtype
        u = self.norm(m_prev.float())
        delta = (u @ self.mix_a.t()) @ self.mix_b.t()
        xf = x.float()
        g, dk = self._effective_gates(p_idx, rem_idx, max_slot)
        out = xf + dk * xf + g * delta
        return out.to(orig_dtype)


class PassConditionedLoRA(nn.Module):
    """Standalone canonical unfused pass-conditioned LoRA delta module (``B = 0`` init).

    Supports explicit ``(p_idx, rem_idx)`` rank modulation:
        gate  = 1 + pass_delta[p_idx] + rem_delta[rem_idx]
        delta = ((x @ lora_a.T) * gate) @ lora_b.T * scale

    When ``active=False`` (e.g. ``T = 1`` or pass ``p = 0``), ``delta()`` returns ``None``
    immediately for zero FLOPs and bit-exact base output.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float = 32.0,
        max_extra_passes: int = 0,
        fp32_eval: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        eff_rank = min(int(rank), self.in_features, self.out_features) if int(rank) > 0 else 0
        self.rank = eff_rank
        self.alpha = float(alpha)
        self.scale = (
            (self.alpha / float(eff_rank))
            if (eff_rank > 0 and self.alpha > 0.0)
            else (1.0 if eff_rank > 0 else 0.0)
        )
        self.fp32_eval = bool(fp32_eval)

        self.lora_a = nn.Parameter(
            torch.randn(eff_rank, self.in_features, dtype=torch.float32)
            * (1.0 / math.sqrt(self.in_features))
        )
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, eff_rank, dtype=torch.float32))

        self.has_pass_gates = bool(int(max_extra_passes) > 0 and eff_rank > 0)
        if self.has_pass_gates:
            m = int(max_extra_passes)
            self.pass_delta = nn.Parameter(torch.zeros(m, eff_rank, dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros(m, eff_rank, dtype=torch.float32))

        self._active: bool = True
        self._p_idx: Optional[int] = None
        self._rem_idx: Optional[int] = None
        self._max_slot: Optional[int] = None

    @property
    def active(self) -> bool:
        return self._active

    def set_active(self, active: bool) -> None:
        self._active = bool(active)

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        self._p_idx = int(p_idx) if p_idx is not None else None
        self._rem_idx = int(rem_idx) if rem_idx is not None else None
        self._max_slot = int(max_slot) if max_slot is not None else None

    def _gate_vector(
        self,
        p_idx: Optional[int],
        rem_idx: Optional[int],
        max_slot: Optional[int],
    ) -> Optional[torch.Tensor]:
        if not self.has_pass_gates or p_idx is None or rem_idx is None:
            return None
        n_slots = self.pass_delta.shape[0]
        pi = _clamp_slot(p_idx, n_slots, max_slot)
        ri = _clamp_slot(rem_idx, n_slots, max_slot)
        return 1.0 + self.pass_delta[pi] + self.rem_delta[ri]

    @torch.no_grad()
    def fold_for_pass(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-fold ``scale * gate`` into ``b_eff_t``, returning ``(a_t [in, r], b_eff_t [r, out])``."""
        a_t = self.lora_a.detach().float().t().to(dtype).contiguous()
        b = self.lora_b.detach().float()
        gate = self._gate_vector(p_idx, rem_idx, max_slot)
        if gate is not None:
            b_eff = b * (gate.detach().float() * self.scale).unsqueeze(0)
        else:
            b_eff = b * self.scale
        b_eff_t = b_eff.t().to(dtype).contiguous()
        return a_t, b_eff_t

    def delta(
        self,
        x: torch.Tensor,
        *,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        if not self._active or self.rank <= 0:
            return None
        pi = self._p_idx if p_idx is None else p_idx
        ri = self._rem_idx if rem_idx is None else rem_idx
        ms = self._max_slot if max_slot is None else max_slot
        target_dtype = x.dtype if out_dtype is None else out_dtype

        if self.training or self.fp32_eval:
            h = x.float() @ self.lora_a.t()
            gate = self._gate_vector(pi, ri, ms)
            if gate is not None:
                h = h * gate
            d = h @ self.lora_b.t()
            if self.scale != 1.0:
                d = d * self.scale
            return d.to(target_dtype)

        dt = x.dtype
        h = x @ self.lora_a.to(dt).t()
        gate = self._gate_vector(pi, ri, ms)
        if gate is not None:
            h = h * gate.to(dt)
        b_scaled = (self.lora_b * self.scale).to(dt)
        d = h @ b_scaled.t()
        return d.to(target_dtype)

    def forward(
        self,
        x: torch.Tensor,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        return self.delta(x, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot)


class LoRALinear(nn.Module):
    """Wraps a frozen linear module with a ``PassConditionedLoRA`` delta and exact T=1 off-switch."""

    def __init__(self, base: nn.Module, lora: PassConditionedLoRA) -> None:
        super().__init__()
        self.base = base
        self.lora = lora

    def set_active(self, active: bool) -> None:
        self.lora.set_active(active)

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        self.lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.lora.active:
            return out
        d = self.lora.delta(x, out_dtype=out.dtype)
        return out if d is None else (out + d)


class SlicedLoRALinear(nn.Module):
    """Wraps a frozen fused linear (e.g. QKV / GDN in_proj / gate_up) with per-slice LoRA deltas.

    Unlike legacy plugins that left coda LoRAs always active, provides a clean ``active`` toggle
    so ``T = 1`` executes ``self.base(x)`` untouched (0 FLOPs, bit-identical).
    """

    def __init__(
        self,
        base: nn.Module,
        slices: Sequence[Tuple[int, int, PassConditionedLoRA]],
    ) -> None:
        super().__init__()
        self.base = base
        self._ranges: List[Tuple[int, int]] = []
        self.loras = nn.ModuleList()
        seen: set[Tuple[int, int]] = set()
        for start, end, lora in slices:
            s_i, e_i = int(start), int(end)
            if s_i < 0 or s_i >= e_i:
                raise ValueError(f"Invalid slice range ({s_i}, {e_i})")
            if (s_i, e_i) in seen:
                raise ValueError(f"Duplicate slice range ({s_i}, {e_i})")
            if lora.out_features != (e_i - s_i):
                raise ValueError(
                    f"LoRA out_features ({lora.out_features}) != slice width ({e_i - s_i})"
                )
            seen.add((s_i, e_i))
            self._ranges.append((s_i, e_i))
            self.loras.append(lora)
        sorted_ranges = sorted(self._ranges)
        for prev_r, cur_r in zip(sorted_ranges, sorted_ranges[1:]):
            if prev_r[1] > cur_r[0]:
                raise ValueError(f"Overlapping slice ranges {prev_r} and {cur_r}")
        self._active: bool = True

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        for lora in self.loras:
            lora.set_active(self._active)  # type: ignore[operator]

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        for lora in self.loras:
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)  # type: ignore[operator]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self._active or len(self.loras) == 0:
            return out
        if len(self.loras) == 1 and self._ranges[0] == (0, out.shape[-1]):
            d = self.loras[0].delta(x, out_dtype=out.dtype)  # type: ignore[operator]
            return out if d is None else (out + d)
        out = out.clone()
        for (start, end), lora in zip(self._ranges, self.loras):
            d = lora.delta(x, out_dtype=out.dtype)  # type: ignore[operator]
            if d is not None:
                out[..., start:end] = out[..., start:end] + d
        return out


# -----------------------------------------------------------------------------
# Hierarchical canonical unfused LoRA container (keeps PyTorch state_dict keys exact)
# -----------------------------------------------------------------------------


class _NamespaceModule(nn.Module):
    """Lightweight attribute container so nested dotted projection paths map 1:1 to PyTorch state_dict keys."""


class LayerLoRABank(nn.Module):
    """Stores all canonical unfused ``PassConditionedLoRA`` modules for one decoder layer."""

    def __init__(
        self,
        proj_dims: Dict[str, Tuple[int, int]],
        *,
        rank: int,
        router_rank: int,
        alpha: float,
        max_extra_passes: int,
        fp32_eval: bool,
    ) -> None:
        super().__init__()
        self._proj_paths: Tuple[str, ...] = tuple(proj_dims.keys())
        self._flat_loras: List[PassConditionedLoRA] = []
        for dotted_path, (in_d, out_d) in proj_dims.items():
            r = router_rank if dotted_path == "mlp.gate" else rank
            if r <= 0:
                continue
            lora = PassConditionedLoRA(
                in_features=in_d,
                out_features=out_d,
                rank=r,
                alpha=alpha,
                max_extra_passes=max_extra_passes,
                fp32_eval=fp32_eval,
            )
            self._register_dotted(dotted_path, lora)
            self._flat_loras.append(lora)

    def _register_dotted(self, dotted_path: str, module: nn.Module) -> None:
        parts = dotted_path.split(".")
        cur: nn.Module = self
        for part in parts[:-1]:
            nxt = cur._modules.get(part)
            if nxt is None:
                nxt = _NamespaceModule()
                cur.add_module(part, nxt)
            cur = nxt
        cur.add_module(parts[-1], module)

    def get(self, dotted_path: str) -> Optional[PassConditionedLoRA]:
        cur: Any = self
        for part in dotted_path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                return None
        return cur if isinstance(cur, PassConditionedLoRA) else None

    @property
    def proj_paths(self) -> Tuple[str, ...]:
        return self._proj_paths

    def set_active(self, active: bool) -> None:
        for lora in self._flat_loras:
            lora.set_active(active)

    def set_pass_context(
        self,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
    ) -> None:
        for lora in self._flat_loras:
            lora.set_pass_context(p_idx, rem_idx, max_slot=max_slot)

    def delta(
        self,
        dotted_path: str,
        x: torch.Tensor,
        *,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        max_slot: Optional[int] = None,
        out_dtype: Optional[torch.dtype] = None,
    ) -> Optional[torch.Tensor]:
        lora = self.get(dotted_path)
        if lora is None:
            return None
        return lora.delta(x, p_idx=p_idx, rem_idx=rem_idx, max_slot=max_slot, out_dtype=out_dtype)


class CoreStepAdapter(nn.Module):
    """Canonical per-core-layer bundle exposing ``mixer.*`` and ``layer.<proj>.*`` keys."""

    def __init__(self, mixer: HCCrossPassMixer, layer_loras: LayerLoRABank) -> None:
        super().__init__()
        self.mixer = mixer
        self.layer = layer_loras


class FlashLoopAdapter(nn.Module):
    """Complete canonical model-agnostic recurrent-depth looping adapter.

    State-dict keys are 100% canonical and unfused:
      * ``workspace_entry.{norm_s,norm_a,entry_a,entry_b,g_state_*,g_mix_*}``
      * ``core_steps.{i}.mixer.{norm,mix_a,mix_b,gamma*,delta_kappa,dkappa_*}``
      * ``core_steps.{i}.layer.{linear_attn|self_attn|mlp}.*.{lora_a,lora_b,pass_delta,rem_delta}``
      * ``coda.{j}.{linear_attn|self_attn|mlp}.*.{lora_a,lora_b}``
      * ``residual_gates.{p}`` (only for ``mode == "residual_refine"``)
    """

    def __init__(self, cfg: LoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        max_extra = cfg.max_extra_passes

        self.workspace_entry: Optional[HCWorkspaceEntry] = (
            HCWorkspaceEntry(
                hidden_size=cfg.hidden_size,
                hc_count=cfg.hc_count,
                rank=cfg.entry_rank,
                max_extra_passes=max_extra,
                eps=cfg.rms_norm_eps,
            )
            if cfg.mode == "gated_workspace"
            else None
        )

        core_steps: List[CoreStepAdapter] = []
        for lid in range(cfg.core_start, cfg.core_end):
            mixer = HCCrossPassMixer(
                hidden_size=cfg.hidden_size,
                hc_count=cfg.hc_count,
                rank=cfg.mixer_rank,
                max_extra_passes=max_extra,
                eps=cfg.rms_norm_eps,
            )
            bank = LayerLoRABank(
                cfg.projection_dims_for_layer(lid),
                rank=cfg.lora_rank,
                router_rank=cfg.router_lora_rank,
                alpha=cfg.lora_alpha,
                max_extra_passes=max_extra,
                fp32_eval=cfg.fp32_lora_eval,
            )
            core_steps.append(CoreStepAdapter(mixer, bank))
        self.core_steps = nn.ModuleList(core_steps)

        coda_banks: List[LayerLoRABank] = []
        for offset in range(cfg.coda_lora_layers):
            lid = cfg.core_end + offset
            bank = LayerLoRABank(
                cfg.projection_dims_for_layer(lid),
                rank=cfg.coda_lora_rank,
                router_rank=cfg.router_lora_rank,
                alpha=cfg.lora_alpha,
                max_extra_passes=0,
                fp32_eval=cfg.fp32_lora_eval,
            )
            coda_banks.append(bank)
        self.coda = nn.ModuleList(coda_banks)

        if cfg.mode == "residual_refine":
            self.residual_gates: Optional[nn.ParameterList] = nn.ParameterList(
                [nn.Parameter(torch.zeros(cfg.hc_hidden, dtype=torch.float32)) for _ in range(cfg.max_passes - 1)]
            )
        else:
            self.residual_gates = None

        self._pristine_zero_init: bool = True
        self._extra_sidecar_tensors: Dict[str, torch.Tensor] = {}

    def mark_dirty(self) -> None:
        self._pristine_zero_init = False
        if self.workspace_entry is not None:
            self.workspace_entry.mark_dirty()
        for step in self.core_steps:
            step.mixer.mark_dirty()  # type: ignore[union-attr]

    def train(self, mode: bool = True) -> "FlashLoopAdapter":
        if mode:
            self.mark_dirty()
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.mark_dirty()
        super()._load_from_state_dict(*args, **kwargs)

    # ------------------------------------------------------------------ Accessors & pass control
    def get_core_step(self, step_idx: int) -> CoreStepAdapter:
        return self.core_steps[step_idx]  # type: ignore[return-value]

    def get_core_lora(self, step_idx: int, proj_path: str) -> Optional[PassConditionedLoRA]:
        return self.get_core_step(step_idx).layer.get(proj_path)

    def get_coda_lora(self, coda_idx: int, proj_path: str) -> Optional[PassConditionedLoRA]:
        if coda_idx < 0 or coda_idx >= len(self.coda):
            return None
        return self.coda[coda_idx].get(proj_path)  # type: ignore[union-attr]

    def set_core_lora_state(
        self,
        *,
        active: bool,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
    ) -> None:
        max_slot = self.cfg.max_trained_slot
        for step in self.core_steps:
            bank: LayerLoRABank = step.layer  # type: ignore[assignment]
            bank.set_active(active)
            bank.set_pass_context(p_idx if active else None, rem_idx if active else None, max_slot=max_slot)

    def set_coda_lora_active(self, active: bool) -> None:
        for bank in self.coda:
            bank.set_active(active)  # type: ignore[union-attr]

    def apply_entry(
        self,
        anchor: torch.Tensor,
        s_prev: torch.Tensor,
        *,
        pass_idx: int,
        num_passes: int,
    ) -> torch.Tensor:
        """Compute core entry state for extra pass ``pass_idx >= 1``."""
        if pass_idx <= 0:
            return anchor
        if self.cfg.mode == "gated_workspace":
            assert self.workspace_entry is not None
            return self.workspace_entry(
                anchor,
                s_prev,
                p_idx=pass_idx - 1,
                rem_idx=num_passes - 1 - pass_idx,
                max_slot=self.cfg.max_trained_slot,
            )
        if self.cfg.mode == "anchor_reset":
            return anchor
        return s_prev

    def apply_mixer(
        self,
        step_idx: int,
        x: torch.Tensor,
        m_prev: torch.Tensor,
        *,
        pass_idx: int,
        num_passes: int,
    ) -> torch.Tensor:
        if pass_idx <= 0:
            return x
        mixer: HCCrossPassMixer = self.core_steps[step_idx].mixer  # type: ignore[assignment]
        return mixer(
            x,
            m_prev,
            p_idx=pass_idx - 1,
            rem_idx=num_passes - 1 - pass_idx,
            max_slot=self.cfg.max_trained_slot,
        )

    def apply_residual_gate(
        self,
        x_out: torch.Tensor,
        m_prev: torch.Tensor,
        *,
        pass_idx: int,
    ) -> torch.Tensor:
        if self.cfg.mode != "residual_refine" or pass_idx <= 0 or self.residual_gates is None:
            return x_out
        if not self.training and self._pristine_zero_init:
            return m_prev
        idx = _clamp_slot(pass_idx - 1, len(self.residual_gates), self.cfg.max_trained_slot)
        g = self.residual_gates[idx]
        mf = m_prev.float()
        return (mf + g * (x_out.float() - mf)).to(x_out.dtype)

    def apply_loop_cd(
        self,
        core_outs: Sequence[torch.Tensor],
        *,
        thinking: Optional[Union[bool, torch.Tensor]] = None,
        beta_override: Optional[float] = None,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Apply outlier-guarded ratio-preserving ``LoopCD-Hidden`` across 4-stream core outputs."""
        final = core_outs[-1]
        beta = self.cfg.loopcd_beta if beta_override is None else float(beta_override)
        if self.training or len(core_outs) < 2 or beta == 0.0:
            info = {"applied": False, "outlier_count": 0, "thinking_gated": False}
            return (final, info) if return_stats else final

        if thinking is None:
            eff_thinking: Union[bool, torch.Tensor] = True if not self.cfg.loopcd_thinking_only else True
        else:
            eff_thinking = thinking if self.cfg.loopcd_thinking_only else True

        ref = core_outs[0] if self.cfg.loopcd_ref == "first" else core_outs[-2]
        out, info = outlier_guarded_loopcd_hidden(
            final,
            ref,
            beta=beta,
            rms_match_enabled=self.cfg.loopcd_rms_match,
            outlier_rms_thresh=self.cfg.loopcd_outlier_rms_thresh,
            hc_count=self.cfg.hc_count,
            per_stream_outlier=self.cfg.loopcd_per_stream_outlier,
            thinking=eff_thinking,
            eps=self.cfg.rms_norm_eps,
            return_stats=return_stats,
        )
        return (out, info) if return_stats else out

    # ------------------------------------------------------------------ Parameters & folding
    def num_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def is_no_weight_decay_key(key: str) -> bool:
        no_wd_parts = (
            "norm",
            "gamma",
            "delta_kappa",
            "dkappa_",
            "g_state",
            "g_mix",
            "pass_delta",
            "rem_delta",
            "residual_gates",
        )
        return any(part in key for part in no_wd_parts)

    def optimizer_param_groups(self, weight_decay: float = 0.01) -> List[Dict[str, Any]]:
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if self.is_no_weight_decay_key(name):
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        groups: List[Dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return groups

    @torch.no_grad()
    def fold_for_num_passes(
        self,
        num_passes: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> Dict[str, Any]:
        """Pre-fold all pass gates and LoRA scales for fast static inference in SparkFold / Zig."""
        T = int(num_passes)
        if T < 1 or T > self.cfg.max_passes:
            raise ValueError(f"num_passes={T} outside [1, {self.cfg.max_passes}]")
        max_slot = self.cfg.max_trained_slot
        passes: List[Dict[str, Any]] = []
        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p
            entry_folded = (
                self.workspace_entry.fold_for_pass(p_idx, rem_idx, max_slot)
                if self.workspace_entry is not None
                else None
            )
            step_mixers = [
                step.mixer.fold_for_pass(p_idx, rem_idx, max_slot)  # type: ignore[union-attr]
                for step in self.core_steps
            ]
            step_loras: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
            for step in self.core_steps:
                bank: LayerLoRABank = step.layer  # type: ignore[assignment]
                folded_bank: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
                for path in bank.proj_paths:
                    lora = bank.get(path)
                    if lora is not None:
                        folded_bank[path] = lora.fold_for_pass(p_idx, rem_idx, max_slot, dtype=dtype)
                step_loras.append(folded_bank)
            passes.append(
                {
                    "pass_idx": p,
                    "p_idx": p_idx,
                    "rem_idx": rem_idx,
                    "workspace_entry": entry_folded,
                    "mixers": step_mixers,
                    "core_loras": step_loras,
                }
            )

        coda_folded: List[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = []
        for bank in self.coda:
            folded_bank = {}
            for path in bank.proj_paths:  # type: ignore[union-attr]
                lora = bank.get(path)  # type: ignore[union-attr]
                if lora is not None:
                    folded_bank[path] = lora.fold_for_pass(None, None, None, dtype=dtype)
            coda_folded.append(folded_bank)

        return {
            "num_passes": T,
            "geometry_id": self.cfg.geometry_id,
            "core_start": self.cfg.core_start,
            "core_end": self.cfg.core_end,
            "passes": passes,
            "coda_loras": coda_folded,
        }


# -----------------------------------------------------------------------------
# Engine-agnostic reference loop orchestrator (for testing & backend contract)
# -----------------------------------------------------------------------------


@dataclass
class LoopForwardResult:
    hidden: torch.Tensor
    anchor: torch.Tensor
    core_outs: List[torch.Tensor]
    passes_run: int
    top_k_per_pass: List[int]
    early_exit_decisions: List[EarlyExitDecision] = field(default_factory=list)
    loopcd_info: Dict[str, Any] = field(default_factory=dict)


LayerCallback = Callable[
    [int, torch.Tensor, int, int, Optional[LayerLoRABank]],
    torch.Tensor,
]


def run_looped_trunk(
    h_embed: torch.Tensor,
    adapter: FlashLoopAdapter,
    run_layer: LayerCallback,
    *,
    num_passes: Optional[int] = None,
    in_think: Union[bool, torch.Tensor] = True,
    early_exit_state: Optional[EarlyExitState] = None,
    ablate_adapters: bool = False,
) -> LoopForwardResult:
    """Reference engine-agnostic execution of Prelude -> T-pass Core -> Coda.

    ``run_layer(layer_idx, x, pass_idx, top_k, lora_bank) -> next_x`` delegates the actual
    transformer layer execution to any backend (SparkFold, HuggingFace, or synthetic test trunk).

    Enforces all invariants:
      * ``T = 1`` (or non-think token under ``R1`` ``loop_span == "think_only"``) runs 1 pass
        with full ``num_experts_per_tok`` and ZERO adapter/LoRA calls (bit-identical to stock).
      * ``R2`` (``k_loop``) applies ONLY on loop passes ``p >= 1`` (never on ``p = 0`` or ``T = 1``).
      * ``R3`` (``exit_tau`` + ``loopcd_beta``) skips remaining passes once converged (eval only)
        and applies outlier-guarded ``LoopCD-Hidden`` before the coda.
    """
    cfg = adapter.cfg
    T = cfg.num_passes if num_passes is None else int(num_passes)
    if T < 1 or T > cfg.max_passes:
        raise ValueError(f"num_passes={T} outside [1, {cfg.max_passes}]")

    # R1: Think-span-only scalar bypass (when decoding a visible/tool token outside <think>)
    effective_T = T
    if cfg.loop_span == "think_only" and isinstance(in_think, bool) and not in_think:
        effective_T = 1

    # 1. Prelude (0 .. core_start - 1): always frozen, full top-k, no LoRA
    h = h_embed
    for lid in range(0, cfg.core_start):
        h = run_layer(lid, h, 0, cfg.num_experts_per_tok, None)
    anchor = h

    # 2. Core (core_start .. core_end - 1)
    adapter.set_core_lora_state(active=False)
    top_k_history: List[int] = []
    core_outs: List[torch.Tensor] = []
    exit_decisions: List[EarlyExitDecision] = []

    # Pass 0: ALWAYS frozen, full top-k, no workspace entry, no mixer, no LoRA
    k0 = cfg.effective_top_k(0, effective_T)
    top_k_history.append(k0)
    h_p = anchor
    for lid in range(cfg.core_start, cfg.core_end):
        h_p = run_layer(lid, h_p, 0, k0, None)
    core_outs.append(h_p)

    m_prev = h_p
    prev_delta: Optional[torch.Tensor] = None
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

    if effective_T > 1:
        for p in range(1, effective_T):
            p_idx = p - 1
            rem_idx = effective_T - 1 - p
            kp = cfg.effective_top_k(p, effective_T)
            top_k_history.append(kp)

            if ablate_adapters:
                adapter.set_core_lora_state(active=False)
                x = anchor if cfg.mode in ("gated_workspace", "anchor_reset") else m_prev
            else:
                adapter.set_core_lora_state(active=True, p_idx=p_idx, rem_idx=rem_idx)
                x = adapter.apply_entry(anchor, m_prev, pass_idx=p, num_passes=effective_T)

            for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
                if not ablate_adapters:
                    x = adapter.apply_mixer(step_idx, x, m_prev, pass_idx=p, num_passes=effective_T)
                bank: Optional[LayerLoRABank] = (
                    None if ablate_adapters else adapter.core_steps[step_idx].layer  # type: ignore[assignment]
                )
                x = run_layer(lid, x, p, kp, bank)

            if not ablate_adapters and cfg.mode == "residual_refine":
                x = adapter.apply_residual_gate(x, m_prev, pass_idx=p)

            core_outs.append(x)
            cur_delta = x.float() - m_prev.float()

            if exit_cfg is not None and p < effective_T - 1:
                dec = check_early_exit(
                    m_prev,
                    x,
                    passes_run=p + 1,
                    prev_delta=prev_delta,
                    config=exit_cfg,
                    state=early_exit_state,
                    eps=cfg.rms_norm_eps,
                )
                exit_decisions.append(dec)
                m_prev = x
                prev_delta = cur_delta
                if dec.should_halt:
                    break
            else:
                m_prev = x
                prev_delta = cur_delta

    # 3. Optional LoopCD-Hidden (eval only, T > 1)
    if effective_T > 1 and not ablate_adapters:
        h_core, loopcd_info = adapter.apply_loop_cd(
            core_outs,
            thinking=in_think,
            return_stats=True,
        )
    else:
        h_core = core_outs[-1]
        loopcd_info = {"applied": False, "outlier_count": 0, "thinking_gated": False}

    # 4. Coda (core_end .. num_hidden_layers - 1)
    coda_active = bool(effective_T > 1 and not ablate_adapters)
    adapter.set_coda_lora_active(coda_active)
    h = h_core
    for coda_idx, lid in enumerate(range(cfg.core_end, cfg.num_hidden_layers)):
        bank = (
            adapter.coda[coda_idx]  # type: ignore[assignment]
            if (coda_active and coda_idx < len(adapter.coda))
            else None
        )
        h = run_layer(lid, h, 0, cfg.num_experts_per_tok, bank)

    return LoopForwardResult(
        hidden=h,
        anchor=anchor,
        core_outs=core_outs,
        passes_run=len(core_outs),
        top_k_per_pass=top_k_history,
        early_exit_decisions=exit_decisions,
        loopcd_info=loopcd_info,
    )
