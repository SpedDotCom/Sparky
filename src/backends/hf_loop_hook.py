"""Clean-room Apache-2.0 HuggingFace / PyTorch runtime hook for ``flash_loop``.

Model-agnostic multi-layer adapter connecting standard ``hc_count=1`` decoder-only
HuggingFace transformers (e.g., Gemma-4, Inkling, Llama-style) to:
  * Looped core-span execution (``T = 1`` bit-exact bypass; ``T >= 2`` with SM121
    ``hc_count=1`` ``sm121_hc_loop_mix`` & ``sm121_batched_lora`` kernels + static scratch).
  * Track 6A: OCP ``FP8-E4M3FN`` KV cache compression (per-32 FP16 absmax scales).
  * Track 6C: Bit-exact persistent NVMe prefix cache (``LPCPrefixStore`` + cold-NVMe
    ``POSIX_FADV_DONTNEED`` helper).
  * Track 5B: Adaptive ``k=2..4`` confidence-gated suffix copy-drafting (``0.0000`` KL).

Zero dependencies on external serving frameworks or non-Apache-2.0 model families.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from flash_loop.config import ArchProfile, LoopConfig, geometry_docket_for_arch
from flash_loop.kv_fp8 import (
    FP8_KV_GROUP,
    dequantize_fp8_e4m3_tensor,
    quantize_fp8_e4m3_kv,
)
from flash_loop.lpc_cache import LPCConfig, LPCPrefixStore, evict_os_page_cache
from flash_loop.spec_draft import AdaptiveSuffixDrafter, SuffixDraftConfig


def discover_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the standard decoder layer ``nn.ModuleList`` across HF architectures."""
    candidates = (
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    )
    for chain in candidates:
        cur: Any = model
        ok = True
        for attr in chain:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur
    raise ValueError(f"Could not locate decoder layers on module {type(model).__name__}")


def _extract_hidden(layer_out: Any) -> Tuple[torch.Tensor, Optional[Tuple[Any, ...]]]:
    if isinstance(layer_out, tuple):
        return layer_out[0], layer_out[1:]
    return layer_out, None


def _repack_hidden(hidden: torch.Tensor, rest: Optional[Tuple[Any, ...]]) -> Any:
    if rest is None:
        return hidden
    return (hidden, *rest)


@dataclass(frozen=True)
class HFLoopConfig:
    """Model-agnostic configuration for ``HFLoopRuntime``."""

    arch: ArchProfile
    num_passes: int = 1
    geometry_id: str = "G1"
    use_sm121_kernels: bool = True
    kv_fp8_enabled: bool = False
    lpc_cfg: LPCConfig = LPCConfig()
    suffix_cfg: SuffixDraftConfig = SuffixDraftConfig(enabled=False)

    def core_span(self) -> Tuple[int, int]:
        docket = geometry_docket_for_arch(
            self.arch.num_hidden_layers,
            full_attention_interval=self.arch.full_attention_interval,
            ple_layer_ids=self.arch.ple_layer_ids,
        )
        spec = docket.get(self.geometry_id.upper()) or next(iter(docket.values()))
        return int(spec["core_start"]), int(spec["core_end"])

    @classmethod
    def from_config_json(
        cls,
        model_dir: str | Path,
        *,
        num_passes: int = 1,
        geometry_id: str = "G1",
        use_sm121_kernels: bool = True,
        kv_fp8_enabled: bool = False,
        lpc_dir: Optional[str | Path] = None,
        suffix_draft: bool = False,
    ) -> "HFLoopConfig":
        arch = ArchProfile.from_config_json(model_dir)
        lpc = LPCConfig(nvme_dir=Path(lpc_dir), min_tokens=1) if lpc_dir is not None else LPCConfig()
        suf = SuffixDraftConfig(enabled=bool(suffix_draft))
        return cls(
            arch=arch,
            num_passes=max(1, int(num_passes)),
            geometry_id=geometry_id,
            use_sm121_kernels=bool(use_sm121_kernels),
            kv_fp8_enabled=bool(kv_fp8_enabled),
            lpc_cfg=lpc,
            suffix_cfg=suf,
        )

    @classmethod
    def from_hf_config(
        cls,
        hf_config: Any,
        *,
        num_passes: int = 1,
        geometry_id: str = "G1",
        use_sm121_kernels: bool = True,
        kv_fp8_enabled: bool = False,
        lpc_dir: Optional[str | Path] = None,
        suffix_draft: bool = False,
    ) -> "HFLoopConfig":
        raw = hf_config.to_dict() if hasattr(hf_config, "to_dict") else dict(hf_config)
        arch = ArchProfile.from_hf_config(raw)
        lpc = LPCConfig(nvme_dir=Path(lpc_dir), min_tokens=1) if lpc_dir is not None else LPCConfig()
        suf = SuffixDraftConfig(enabled=bool(suffix_draft))
        return cls(
            arch=arch,
            num_passes=max(1, int(num_passes)),
            geometry_id=geometry_id,
            use_sm121_kernels=bool(use_sm121_kernels),
            kv_fp8_enabled=bool(kv_fp8_enabled),
            lpc_cfg=lpc,
            suffix_cfg=suf,
        )


class _HC1PassMixer(nn.Module):
    """Lightweight ``hc_count=1`` residual pass-entry/mixer using SM121 CUDA kernels when available."""

    def __init__(self, hidden_size: int, rank: int = 32, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.eps = float(eps)
        self.norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.proj_a = nn.Parameter(torch.zeros((rank, hidden_size), dtype=torch.bfloat16))
        self.proj_b = nn.Parameter(torch.zeros((hidden_size, rank), dtype=torch.bfloat16))
        self.gate = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self._scratch: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, ...]] = {}

    def _get_scratch(self, rows: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        key = (device, dtype)
        bufs = self._scratch.get(key)
        if bufs is None or bufs[0].shape[0] < rows:
            cap = max(rows, 16)
            bufs = (
                torch.empty((cap, self.hidden_size), dtype=dtype, device=device),
                torch.empty((cap, self.hidden_size), dtype=dtype, device=device),
                torch.empty((cap, self.rank), dtype=torch.float32, device=device),
            )
            self._scratch[key] = bufs
        return bufs

    @torch.no_grad()
    def apply_entry(self, h: torch.Tensor, *, use_sm121: bool = True) -> torch.Tensor:
        orig_shape = h.shape
        x2d = h.reshape(-1, self.hidden_size)
        m = int(x2d.shape[0])
        if m == 0:
            return h
        if use_sm121 and x2d.is_cuda and x2d.dtype == torch.bfloat16:
            try:
                from kernels.loader import try_load_extension

                ext = try_load_extension("sm121_hc_loop_mix")
                if ext is not None:
                    out_s, norm_s, tmp_s = self._get_scratch(m, x2d.device, x2d.dtype)
                    out_view = out_s[:m]
                    ext.fused_hc_entry_bf16(
                        x2d.contiguous(),
                        self.norm_w.to(device=x2d.device, dtype=torch.bfloat16),
                        self.proj_a.to(device=x2d.device, dtype=torch.bfloat16),
                        self.proj_b.to(device=x2d.device, dtype=torch.bfloat16),
                        float(torch.tanh(self.gate).item()),
                        1,
                        self.eps,
                        out_view,
                        norm_s[:m],
                        tmp_s[:m],
                        False,
                    )
                    return out_view.clone().reshape(orig_shape)
            except Exception:
                pass
        xf = x2d.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        xn = (xf * rms) * self.norm_w.to(device=x2d.device, dtype=torch.float32)
        delta = (xn @ self.proj_a.to(device=x2d.device, dtype=torch.float32).t()) @ self.proj_b.to(
            device=x2d.device, dtype=torch.float32
        ).t()
        y = xf + torch.tanh(self.gate.to(x2d.device)) * delta
        return y.to(x2d.dtype).reshape(orig_shape)


class HFLoopRuntime:
    """Clean-room runtime wrapping standard HF layers with SM121 looping + 6A/6C/5B multipliers."""

    def __init__(self, cfg: HFLoopConfig, *, rank: int = 32) -> None:
        self.cfg = cfg
        self.core_start, self.core_end = cfg.core_span()
        self.entry_mixer = _HC1PassMixer(cfg.arch.hidden_size, rank=rank, eps=cfg.arch.rms_norm_eps)
        self.lpc_store: Optional[LPCPrefixStore] = (
            LPCPrefixStore(cfg.lpc_cfg) if cfg.lpc_cfg.enabled else None
        )
        self.suffix_drafter = AdaptiveSuffixDrafter(cfg.suffix_cfg)
        self.passes_executed: int = 0

    def run_layers(
        self,
        layers: Sequence[nn.Module],
        hidden_states: torch.Tensor,
        layer_call: Callable[[nn.Module, torch.Tensor, int], Any],
        *,
        num_passes: Optional[int] = None,
    ) -> torch.Tensor:
        """Execute ``layers`` with ``T=1`` exact bypass or ``T>=2`` looped core-span passes.

        ``layer_call(layer, hidden, pass_idx)`` invokes a single HF decoder layer and returns
        its tensor or ``(hidden, *rest)`` tuple.
        """
        eff_t = self.cfg.num_passes if num_passes is None else max(1, int(num_passes))
        n_layers = len(layers)
        c_start = min(self.core_start, n_layers)
        c_end = min(max(self.core_end, c_start), n_layers)

        h = hidden_states
        # Strictly T=1 exact bypass: zero extra ops!
        if eff_t <= 1 or c_start >= c_end:
            for layer in layers:
                h, _ = _extract_hidden(layer_call(layer, h, 0))
            self.passes_executed += 1
            return h

        # Prelude
        for idx in range(0, c_start):
            h, _ = _extract_hidden(layer_call(layers[idx], h, 0))
        # Looped core (Pass 0..T-1)
        for p in range(eff_t):
            if p > 0:
                h = self.entry_mixer.apply_entry(h, use_sm121=self.cfg.use_sm121_kernels)
            for idx in range(c_start, c_end):
                h, _ = _extract_hidden(layer_call(layers[idx], h, p))
        # Coda
        for idx in range(c_end, n_layers):
            h, _ = _extract_hidden(layer_call(layers[idx], h, 0))
        self.passes_executed += eff_t
        return h

    # ------------------------------------------------------------------
    # Track 6A: OCP FP8-E4M3FN KV cache helper for standard HF K/V pairs
    # ------------------------------------------------------------------
    @staticmethod
    def compress_kv_fp8(
        past_key_values: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        *,
        group_size: int = FP8_KV_GROUP,
    ) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Quantize list of ``(k, v)`` tensors to ``(k_fp8, ks_fp16, v_fp8, vs_fp16)``."""
        return [quantize_fp8_e4m3_kv(k, v, group_size=group_size) for k, v in past_key_values]

    @staticmethod
    def decompress_kv_fp8(
        compressed_kv: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        group_size: int = FP8_KV_GROUP,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Dequantize ``(k_fp8, ks_fp16, v_fp8, vs_fp16)`` list back to ``(k, v)``."""
        return [
            (
                dequantize_fp8_e4m3_tensor(kc, ks, out_dtype=out_dtype, group_size=group_size),
                dequantize_fp8_e4m3_tensor(vc, vs, out_dtype=out_dtype, group_size=group_size),
            )
            for kc, ks, vc, vs in compressed_kv
        ]

    # ------------------------------------------------------------------
    # Track 6C: Persistent NVMe LPC save/restore for HF KV caches (0.0000 KL)
    # ------------------------------------------------------------------
    def save_kv_to_lpc(
        self,
        token_ids: Sequence[int],
        past_key_values: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        *,
        model_fingerprint: str,
        kv_dtype: str = "bf16",
        role: str = "system",
        force: bool = True,
    ):
        if self.lpc_store is None:
            return None
        bundle: Dict[str, torch.Tensor] = {}
        for i, (k, v) in enumerate(past_key_values):
            bundle[f"layer.{i}.k"] = k
            bundle[f"layer.{i}.v"] = v
        meta = {"num_layers": len(past_key_values), "num_tokens": len(token_ids)}
        return self.lpc_store.save_state(
            token_ids,
            bundle,
            meta,
            model_fingerprint=model_fingerprint,
            kv_dtype=kv_dtype,
            loop_fingerprint=f"T={self.cfg.num_passes}|G={self.cfg.geometry_id}",
            role=role,
            force=force,
        )

    def load_kv_from_lpc(
        self,
        prompt_ids: Sequence[int],
        *,
        model_fingerprint: str,
        kv_dtype: str = "bf16",
        device: str | torch.device = "cpu",
        evict_page_cache: bool = False,
    ) -> Optional[Tuple[List[Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any], Dict[str, float]]]:
        if self.lpc_store is None:
            return None
        rec = self.lpc_store.find_longest_prefix(
            prompt_ids,
            model_fingerprint=model_fingerprint,
            kv_dtype=kv_dtype,
            loop_fingerprint=f"T={self.cfg.num_passes}|G={self.cfg.geometry_id}",
            strict_proper_prefix=True,
        )
        if rec is None:
            return None
        if evict_page_cache:
            evict_os_page_cache(self.lpc_store.root / rec.filename)
        loaded, meta, io_stats = self.lpc_store.load_state(rec.key, device=device)
        n_layers = int(meta["num_layers"])
        kv = [(loaded[f"layer.{i}.k"], loaded[f"layer.{i}.v"]) for i in range(n_layers)]
        return kv, meta, io_stats

    # ------------------------------------------------------------------
    # Track 5B: Zero-KL Adaptive Suffix Copy-Draft helper
    # ------------------------------------------------------------------
    def verify_suffix_draft_greedy(
        self,
        prompt_ids: Sequence[int],
        next_token_fn: Callable[[Sequence[int]], int],
        *,
        max_new_tokens: int,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """Generate up to ``max_new_tokens`` with exact greedy verification (``0.0000`` KL)."""
        seq = list(prompt_ids)
        generated: List[int] = []
        self.suffix_drafter.reset(seq)
        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            prop = self.suffix_drafter.propose(max_draft_len=rem)
            if not prop.abstained and prop.tokens:
                accepted = 0
                for d_tok in prop.tokens:
                    exact_tok = int(next_token_fn(seq))
                    seq.append(exact_tok)
                    generated.append(exact_tok)
                    self.suffix_drafter.feed_tokens([exact_tok])
                    if exact_tok == d_tok:
                        accepted += 1
                    else:
                        break
                    if len(generated) >= max_new_tokens:
                        break
                self.suffix_drafter.note_accepted(accepted, used_suffix=True, draft_len=len(prop.tokens))
            else:
                exact_tok = int(next_token_fn(seq))
                seq.append(exact_tok)
                generated.append(exact_tok)
                self.suffix_drafter.feed_tokens([exact_tok])
        return generated, self.suffix_drafter.stats()


__all__ = [
    "HFLoopConfig",
    "HFLoopRuntime",
    "discover_decoder_layers",
]
