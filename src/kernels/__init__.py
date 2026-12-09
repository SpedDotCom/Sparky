"""SM121 CUDA decode kernels and exact PyTorch fallbacks for recurrent-depth looping."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from typing import Any, Optional

from .loader import (
    BATCHED_LORA_EXT_NAME,
    DEFAULT_EXTENSIONS_DIR,
    HC_LOOP_MIX_EXT_NAME,
    build_all_decode_extensions,
    collect_python_dev_include_paths,
    create_echolock_conditional_graph,
    ensure_build_env,
    fused_echolock_early_exit_check,
    fused_echolock_set_conditional,
    fused_grouped_rmsnorm,
    fused_grouped_rmsnorm_bf16,
    fused_hc_cross_pass_mixer,
    fused_hc_cross_pass_mixer_from_module,
    fused_hc_norm_gate_mix_epilogue,
    fused_hc_workspace_entry,
    fused_hc_workspace_entry_and_mix,
    fused_hc_workspace_entry_from_module,
    fused_loopcd_hidden_blend,
    fused_pass_lora_add,
    fused_pass_lora_add_from_module,
    get_decode_cuda_cflags,
    get_extensions_dir,
    load_batched_lora,
    load_hc_loop_mix,
)

_EXT_KERNELS_LOADED: bool = False
_EXT_KERNELS_MOD: Optional[Any] = None


def _load_shadowed_kernels_pkg() -> Optional[Any]:
    """If a third-party ``kernels`` package exists elsewhere on ``sys.path``, load it under a private alias."""
    global _EXT_KERNELS_LOADED, _EXT_KERNELS_MOD
    if _EXT_KERNELS_LOADED:
        return _EXT_KERNELS_MOD
    _EXT_KERNELS_LOADED = True

    own_dir = Path(__file__).resolve().parent
    alias = "_sparkfold_ext_kernels"
    for entry in list(sys.path):
        if not entry:
            continue
        cand_dir = Path(entry).resolve() / "kernels"
        cand_init = cand_dir / "__init__.py"
        if cand_dir == own_dir or not cand_init.is_file():
            continue
        # Allow absolute imports inside the third-party package (e.g. `from kernels._internals...`)
        # to locate its submodules after our own `src/kernels` directory.
        cand_str = str(cand_dir)
        if cand_str not in __path__:
            __path__.append(cand_str)
        spec = importlib.util.spec_from_file_location(
            alias,
            str(cand_init),
            submodule_search_locations=[cand_str],
        )
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules[alias] = mod
        try:
            spec.loader.exec_module(mod)
        except Exception:
            sys.modules.pop(alias, None)
            continue
        _EXT_KERNELS_MOD = mod
        return mod
    return None


def __getattr__(name: str) -> Any:
    if name.startswith("__") and name.endswith("__"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    ext = _load_shadowed_kernels_pkg()
    if ext is not None and hasattr(ext, name):
        return getattr(ext, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BATCHED_LORA_EXT_NAME",
    "DEFAULT_EXTENSIONS_DIR",
    "HC_LOOP_MIX_EXT_NAME",
    "build_all_decode_extensions",
    "collect_python_dev_include_paths",
    "create_echolock_conditional_graph",
    "ensure_build_env",
    "fused_echolock_early_exit_check",
    "fused_echolock_set_conditional",
    "fused_grouped_rmsnorm",
    "fused_grouped_rmsnorm_bf16",
    "fused_hc_cross_pass_mixer",
    "fused_hc_cross_pass_mixer_from_module",
    "fused_hc_norm_gate_mix_epilogue",
    "fused_hc_workspace_entry",
    "fused_hc_workspace_entry_and_mix",
    "fused_hc_workspace_entry_from_module",
    "fused_loopcd_hidden_blend",
    "fused_pass_lora_add",
    "fused_pass_lora_add_from_module",
    "get_decode_cuda_cflags",
    "get_extensions_dir",
    "load_batched_lora",
    "load_hc_loop_mix",
]
