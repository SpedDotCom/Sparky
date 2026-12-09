"""SparkFold: Model-agnostic recurrent-depth looping adapters, runtime guards, and Blackwell kernels.

Re-exports the core ``flash_loop`` API alongside engine-agnostic runtime hooks from
``backends.sparkfold_hook``, ``backends.hf_loop_hook``, and ``backends.qsa_draft_attn``,
plus turnkey hardware presets from ``sparkfold.presets``.
"""

from __future__ import annotations

__version__ = "0.7.0+sparky.1"

_exported: list[str] = ["__version__"]

from sparkfold.presets import (  # noqa: E402
    PRESETS,
    HardwareReport,
    PresetSpec,
    ServePlan,
    build_serve_plan,
    detect_hardware,
    find_cpp_headers_dir,
    recommend_preset,
    resolve_preset,
)

_exported.extend(
    [
        "HardwareReport",
        "PRESETS",
        "PresetSpec",
        "ServePlan",
        "build_serve_plan",
        "detect_hardware",
        "find_cpp_headers_dir",
        "recommend_preset",
        "resolve_preset",
    ]
)

try:
    import flash_loop

    for _name in flash_loop.__all__:
        if hasattr(flash_loop, _name):
            globals()[_name] = getattr(flash_loop, _name)
            _exported.append(_name)
except ImportError:
    pass

try:
    from backends.sparkfold_hook import (
        EngineLayerHooks,
        GDNPassSlot,
        LoopComputeStats,
        LoopGDNScratch,
        LoopKernelScratch,
        LoopPassState,
        PrefoldedLoRABank,
        RegisteredEngineHooks,
        SimpleKVCache,
        SparkFoldLoopRuntime,
        SparkFoldThinkGuardHook,
        ThinkGuardSession,
        ThinkSpanTracker,
        capture_looped_conditional_graph,
        clear_engine_hooks,
        get_engine_hooks,
        looped_compute,
        read_only_kv_guard,
        register_engine_hooks,
    )
    from backends.hf_loop_hook import (
        HFLoopConfig,
        HFLoopRuntime,
        discover_decoder_layers,
    )
    from backends.qsa_draft_attn import (
        QSAGuideConfig,
        QSAGuideState,
        resolve_guide_layer,
    )

    _exported.extend(
        [
            "EngineLayerHooks",
            "GDNPassSlot",
            "HFLoopConfig",
            "HFLoopRuntime",
            "LoopComputeStats",
            "LoopGDNScratch",
            "LoopKernelScratch",
            "LoopPassState",
            "PrefoldedLoRABank",
            "QSAGuideConfig",
            "QSAGuideState",
            "RegisteredEngineHooks",
            "SimpleKVCache",
            "SparkFoldLoopRuntime",
            "SparkFoldThinkGuardHook",
            "ThinkGuardSession",
            "ThinkSpanTracker",
            "capture_looped_conditional_graph",
            "clear_engine_hooks",
            "discover_decoder_layers",
            "get_engine_hooks",
            "looped_compute",
            "read_only_kv_guard",
            "register_engine_hooks",
            "resolve_guide_layer",
        ]
    )
except ImportError:
    pass

__all__ = sorted(set(_exported))
