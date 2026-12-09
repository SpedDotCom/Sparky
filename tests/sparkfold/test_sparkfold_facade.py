"""Verify top-level ``sparkfold`` facade exports and parity with ``flash_loop`` / ``backends``."""

from __future__ import annotations

import backends.hf_loop_hook as hf_hook
import backends.qsa_draft_attn as qsa_attn
import backends.sparkfold_hook as sf_hook
import flash_loop
import sparkfold


def test_sparkfold_facade_reexports_core_symbols() -> None:
    assert sparkfold.__version__ == "0.7.0+sparky.1"
    assert sparkfold.FlashLoopAdapter is flash_loop.FlashLoopAdapter
    assert sparkfold.LoopConfig is flash_loop.LoopConfig
    assert sparkfold.ArchProfile is flash_loop.ArchProfile
    assert sparkfold.prefold_adapter is flash_loop.prefold_adapter
    assert sparkfold.ThinkGuard is flash_loop.ThinkGuard
    assert sparkfold.CertCircuitBreaker is flash_loop.CertCircuitBreaker
    assert sparkfold.LPCPrefixStore is flash_loop.LPCPrefixStore
    assert sparkfold.EngineLayerHooks is sf_hook.EngineLayerHooks
    assert sparkfold.SparkFoldLoopRuntime is sf_hook.SparkFoldLoopRuntime
    assert sparkfold.register_engine_hooks is sf_hook.register_engine_hooks
    assert sparkfold.HFLoopRuntime is hf_hook.HFLoopRuntime
    assert sparkfold.resolve_guide_layer is qsa_attn.resolve_guide_layer
