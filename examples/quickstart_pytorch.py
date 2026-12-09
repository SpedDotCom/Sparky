#!/usr/bin/env python3
"""Minimal standalone PyTorch quickstart for SparkFold.

Demonstrates:
  1. Building a model-agnostic ``ArchProfile`` + ``LoopConfig`` + ``FlashLoopAdapter``.
  2. Verifying exact ``T=1`` bit-identity (``max_abs == 0``) and ``T=3`` looped execution
     via ``run_looped_trunk``.
  3. Folding the adapter into a zero-dispatch BF16/FP32 ``PrefoldedSidecar`` with
     ``prefold_adapter`` and verifying exact numerical parity against eager math.
  4. Registering engine-agnostic callbacks via ``EngineLayerHooks`` / ``RegisteredEngineHooks``.
  5. Running ``ThinkGuard`` over a token stream to enforce reasoning-budget boundaries.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import List

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch
import torch.nn as nn

from backends.sparkfold_hook import (
    EngineLayerHooks,
    RegisteredEngineHooks,
    clear_engine_hooks,
    get_engine_hooks,
    register_engine_hooks,
)
from flash_loop import (
    ArchProfile,
    CertCircuitBreaker,
    CertLoopConfig,
    FlashLoopAdapter,
    LoopConfig,
    ReasoningTagProfile,
    SpecialTokenProfile,
    ThinkGuard,
    ThinkGuardConfig,
    ThinkGuardState,
    apply_prefolded_entry,
    apply_prefolded_mixer,
    export_prefolded_sidecar,
    load_prefolded_sidecar,
    prefold_adapter,
    run_looped_trunk,
    verify_structural_span,
)


def main() -> None:
    torch.manual_seed(42)

    # 1. Define a minimal decoder-only architecture profile (hc_count=1 standard residual stream)
    arch = ArchProfile.from_hf_config(
        {
            "model_type": "quickstart_decoder",
            "hidden_size": 64,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "vocab_size": 1024,
            "layer_types": ["full_attention"] * 8,
        }
    )
    cfg = LoopConfig.from_arch_profile(
        arch,
        core_start=2,
        core_end=6,
        num_passes=3,
        entry_rank=16,
        mixer_rank=16,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
    )
    adapter = FlashLoopAdapter(cfg).eval()

    # Build a tiny deterministic toy transformer trunk
    layers = nn.ModuleList(
        [
            nn.Sequential(
                nn.LayerNorm(cfg.hc_hidden),
                nn.Linear(cfg.hc_hidden, cfg.hc_hidden, bias=False),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
    ).eval()

    def toy_layer_forward(layer_idx: int, h: torch.Tensor, pass_idx: int, *_args) -> torch.Tensor:
        return h + 0.05 * layers[layer_idx](h)

    # 2. Verify exact T=1 bit-identity and T=3 recurrent-depth forward
    x_embed = torch.randn(1, 6, cfg.hc_hidden, dtype=torch.float32)
    with torch.no_grad():
        # Reference single-pass trunk without adapter
        h_ref = x_embed.clone()
        for lid in range(cfg.num_hidden_layers):
            h_ref = toy_layer_forward(lid, h_ref, 0)

        out_t1 = run_looped_trunk(x_embed, adapter, toy_layer_forward, num_passes=1)
        t1_max_abs = float((out_t1.hidden - h_ref).abs().max().item())
        assert t1_max_abs == 0.0, f"Expected exact T=1 identity, got max_abs={t1_max_abs}"

        # Perturb adapter weights to simulate a trained recurrent checkpoint, then run T=3
        for p in adapter.parameters():
            p.add_(0.05 * torch.randn_like(p))
        if adapter.workspace_entry is not None:
            adapter.workspace_entry.mark_dirty()
        for step in adapter.core_steps:
            step.mixer.mark_dirty()

        out_t3 = run_looped_trunk(x_embed, adapter, toy_layer_forward, num_passes=3, in_think=True)
        t3_delta = float((out_t3.hidden - h_ref).abs().max().item())
        assert t3_delta > 0.0, "Trained T=3 adapter should refine hidden state relative to T=1"

    print(f"[1/4] FlashLoopAdapter OK | T=1 max_abs={t1_max_abs:.1e} | T=3 refinement delta={t3_delta:.4f}")

    # 3. Fold adapter into zero-dispatch kernel-layout PrefoldedSidecar (memory + disk round-trip)
    with torch.no_grad():
        sidecar_mem = prefold_adapter(adapter, num_passes=3, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            sidecar_path = Path(tmpdir) / "quickstart_prefold_v2.safetensors"
            export_prefolded_sidecar(adapter, sidecar_path, num_passes=3, dtype=torch.float32, layout="kernel")
            sidecar_disk = load_prefolded_sidecar(sidecar_path, device="cpu")

        anchor = torch.randn(4, cfg.hc_hidden, dtype=torch.float32)
        s_prev = torch.randn(4, cfg.hc_hidden, dtype=torch.float32)

        y_entry_eager = adapter.apply_entry(anchor, s_prev, pass_idx=1, num_passes=3)
        y_entry_folded = apply_prefolded_entry(sidecar_disk, anchor, s_prev, pass_idx=1)
        entry_err = float((y_entry_eager - y_entry_folded).abs().max().item())
        assert entry_err < 1e-5, f"Prefolded entry mismatch: {entry_err}"

        y_mix_eager = adapter.apply_mixer(0, y_entry_eager, s_prev, pass_idx=1, num_passes=3)
        y_mix_folded = apply_prefolded_mixer(sidecar_mem, y_entry_eager, s_prev, step_idx=0, pass_idx=1)
        mix_err = float((y_mix_eager - y_mix_folded).abs().max().item())
        assert mix_err < 1e-5, f"Prefolded mixer mismatch: {mix_err}"

    print(f"[2/4] PrefoldedSidecar OK | entry_err={entry_err:.2e} | mixer_err={mix_err:.2e}")

    # 4. Register engine-agnostic callbacks via EngineLayerHooks protocol
    invoked_layers: List[int] = []

    def _hook_layer_forward(layer_idx: int, h: torch.Tensor) -> torch.Tensor:
        invoked_layers.append(layer_idx)
        return toy_layer_forward(layer_idx, h, 0)

    hooks: EngineLayerHooks = RegisteredEngineHooks(layer_forward=_hook_layer_forward)
    register_engine_hooks(hooks)
    try:
        active_hooks = get_engine_hooks()
        assert active_hooks is not None and active_hooks.layer_forward is not None
        with torch.no_grad():
            _ = active_hooks.layer_forward(cfg.core_start, x_embed)
        assert invoked_layers == [cfg.core_start]
    finally:
        clear_engine_hooks()

    print(f"[3/4] EngineLayerHooks OK | dispatched layer indices={invoked_layers}")

    # 5. Run ThinkGuard over a synthetic token stream + CERT-LOOP structural verification
    tok_profile = SpecialTokenProfile(
        open_id=40,
        close_id=41,
        eos_ids=(2,),
        newline_id=10,
        double_newline_id=11,
        period_id=12,
        fence_ids=frozenset({13}),
        tags=ReasoningTagProfile.xml_default(),
    )
    guard = ThinkGuard(
        ThinkGuardConfig(
            enabled=True,
            token_profile=tok_profile,
            budget_frac=0.5,
            budget_grace=8,
            abs_max_think=64,
        )
    )
    state = ThinkGuardState(phase="think")

    forced_close_step = None
    # Feed 64 unique reasoning tokens then a newline boundary to trigger clean budget close
    stream = [100 + i for i in range(64)] + [tok_profile.newline_id]
    for step_idx, tid in enumerate(stream, start=1):
        action = guard.step(state, [tid], max_new_tokens=128)
        if action.event is not None:
            forced_close_step = (step_idx, action.event, action.tokens)
            break

    assert forced_close_step is not None
    assert forced_close_step[1] == "budget"
    assert forced_close_step[2] == [tok_profile.close_id]
    assert state.phase == "visible"

    breaker = CertCircuitBreaker(
        CertLoopConfig(enabled=True, max_escalations_per_turn=1, max_escalations_per_request=3)
    )
    verdict = verify_structural_span(
        "```python\ndef add(a, b):\n    return a + b\n```",
        saw_reasoning_close=True,
        require_python_ast=True,
        required_entry_point="add",
    )
    assert verdict.passed is True
    assert breaker.can_escalate() is True

    print(
        f"[4/4] ThinkGuard + CERT-LOOP OK | closed at step={forced_close_step[0]} "
        f"(event={forced_close_step[1]}) | structural_verdict=PASS"
    )


if __name__ == "__main__":
    main()
