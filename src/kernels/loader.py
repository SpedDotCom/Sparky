"""Lazy SM121 CUDA extension loader and exact PyTorch fallbacks for decode kernels.

Isolates all JIT extension builds into ``<repo>/build/torch-ext-loop`` (or the directory
specified by ``FLASH_LOOP_EXTENSIONS_DIR`` / ``TORCH_EXTENSIONS_DIR``), discovers Python
header include directories via ``sysconfig`` and optional ``FLASH_LOOP_PYTHON_INCLUDE``,
compiles with exact IEEE FP32 division/sqrt (``--use_fast_math`` strictly OFF, programmatic
dependent launch strictly OFF), and provides zero-overhead CPU/CUDA reference fallbacks
matching ``flash_loop.adapter`` & ``flash_loop.guards``.
"""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import sysconfig
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

_KERNELS_DIR: Path = Path(__file__).resolve().parent


def _resolve_repo_root() -> Path:
    """Resolve repository root when running from ``src/kernels``, else package parent."""
    parent = _KERNELS_DIR.parent
    if parent.name == "src" and (parent.parent / "pyproject.toml").is_file():
        return parent.parent
    if (parent / "pyproject.toml").is_file():
        return parent
    return parent


def _resolve_default_extensions_dir() -> Path:
    """Resolve isolated extension cache dir (in-repo ``build/torch-ext-loop`` or user cache when installed)."""
    parent = _KERNELS_DIR.parent
    if parent.name == "src" and (parent.parent / "pyproject.toml").is_file():
        return parent.parent / "build" / "torch-ext-loop"
    if (parent / "pyproject.toml").is_file():
        return parent / "build" / "torch-ext-loop"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_base = Path(xdg) if xdg else (Path.home() / ".cache")
    return cache_base / "sparky" / "torch-ext-loop"


_REPO_ROOT: Path = _resolve_repo_root()

DEFAULT_EXTENSIONS_DIR: Path = _resolve_default_extensions_dir()

HC_LOOP_MIX_EXT_NAME: str = "looped_sm121_hc_loop_mix"
BATCHED_LORA_EXT_NAME: str = "looped_sm121_batched_lora"

_EXT_CACHE: Dict[str, Any] = {}


def _is_disabled_by_env() -> bool:
    raw = os.environ.get("TF_LOOP_DISABLE_SM121_KERNELS", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _auto_build_env_enabled() -> bool:
    raw = os.environ.get("TF_LOOP_BUILD_KERNELS", "0").strip().lower()
    return raw in ("1", "true", "yes", "on")


def get_extensions_dir(override: Optional[Union[str, Path]] = None) -> Path:
    """Return the isolated ``TORCH_EXTENSIONS_DIR`` for looped kernel extensions.

    Resolution order: explicit ``override`` -> ``FLASH_LOOP_EXTENSIONS_DIR`` ->
    ``TORCH_EXTENSIONS_DIR`` (guarding against unrelated candidate build caches) ->
    ``<repo>/build/torch-ext-loop``.
    """
    if override is not None:
        return Path(override)
    fl_dir = os.environ.get("FLASH_LOOP_EXTENSIONS_DIR", "").strip()
    if fl_dir:
        return Path(fl_dir)
    env_dir = os.environ.get("TORCH_EXTENSIONS_DIR", "").strip()
    if env_dir and "torch-ext-cand" not in env_dir:
        return Path(env_dir)
    return DEFAULT_EXTENSIONS_DIR


def collect_python_dev_include_paths(
    root: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Discover existing Python header include directories via ``sysconfig`` and env overrides.

    Checks ``root`` (if passed), ``FLASH_LOOP_PYTHON_INCLUDE`` (os.pathsep-separated),
    ``sysconfig.get_path('include')``, ``sysconfig.get_path('platinclude')``, and
    ``<sys.base_prefix>/include``.
    """
    roots: List[Path] = []
    if root is not None:
        roots.append(Path(root))
    env_inc = os.environ.get("FLASH_LOOP_PYTHON_INCLUDE", "").strip()
    if env_inc:
        for item in env_inc.split(os.pathsep):
            if item.strip():
                roots.append(Path(item.strip()))

    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates: List[Path] = []
    for key in ("include", "platinclude"):
        p = sysconfig.get_path(key)
        if p:
            candidates.append(Path(p))
    base_inc = Path(sys.base_prefix) / "include"
    if base_inc.is_dir():
        candidates.append(base_inc)
        candidates.append(base_inc / py_ver)

    for r in roots:
        if not r.is_dir():
            continue
        candidates.extend([r, r / py_ver])
        for arch_dir in sorted(r.iterdir()):
            if arch_dir.is_dir() and (arch_dir / py_ver).is_dir():
                candidates.append(arch_dir / py_ver)

    seen: set[str] = set()
    result: List[str] = []
    for cand in candidates:
        s = str(cand)
        if cand.is_dir() and s not in seen:
            seen.add(s)
            result.append(s)
    return result


def ensure_build_env(
    extensions_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Configure isolated ``TORCH_EXTENSIONS_DIR``, ``CPATH``, and ``PATH`` for builds.

    Safe to call on CPU-only hosts without touching CUDA or invoking ``nvcc``.
    """
    ext_dir = get_extensions_dir(extensions_dir)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(ext_dir)

    extra_includes = collect_python_dev_include_paths()
    if extra_includes:
        existing = [p for p in os.environ.get("CPATH", "").split(os.pathsep) if p]
        merged: List[str] = []
        for p in [*extra_includes, *existing]:
            if p not in merged:
                merged.append(p)
        os.environ["CPATH"] = os.pathsep.join(merged)

    venv_bin = Path(sys.executable).resolve().parent
    if shutil.which("ninja") is None and (venv_bin / "ninja").is_file():
        os.environ["PATH"] = f"{venv_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    return {
        "extensions_dir": ext_dir,
        "extra_include_paths": extra_includes,
    }


def _arch_cuda_flags(arch: Optional[Tuple[int, int]] = None) -> List[str]:
    """Return exact SM gencode flags (defaulting to current GPU capability, e.g. SM121 on GB10)."""
    if arch is not None:
        major, minor = int(arch[0]), int(arch[1])
    elif torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
    else:
        major, minor = 12, 1
    return [f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"]


def get_decode_cuda_cflags(arch: Optional[Tuple[int, int]] = None) -> List[str]:
    """Canonical NVCC flags for Phase 4 SM121 decode kernels (no fast-math, no PDL)."""
    return [
        "-O3",
        "-std=c++17",
        "--prec-div=true",
        "--prec-sqrt=true",
        *_arch_cuda_flags(arch),
    ]


def _sources_for_extension(ext_name: str) -> List[Path]:
    if ext_name == HC_LOOP_MIX_EXT_NAME:
        return [
            _KERNELS_DIR / "sm121_hc_loop_mix.cpp",
            _KERNELS_DIR / "sm121_hc_loop_mix.cu",
        ]
    if ext_name == BATCHED_LORA_EXT_NAME:
        return [
            _KERNELS_DIR / "sm121_batched_lora.cpp",
            _KERNELS_DIR / "sm121_batched_lora.cu",
        ]
    raise ValueError(f"Unknown decode extension name: {ext_name!r}")


def _prebuilt_so_path(ext_name: str, extensions_dir: Optional[Union[str, Path]] = None) -> Path:
    ext_dir = get_extensions_dir(extensions_dir)
    return ext_dir / ext_name / f"{ext_name}.so"


def _is_prebuilt_fresh(so_path: Path, sources: List[Path]) -> bool:
    if not so_path.is_file():
        return False
    try:
        so_mtime = so_path.stat().st_mtime
        for src in sources:
            if src.is_file() and src.stat().st_mtime > so_mtime:
                return False
        return True
    except OSError:
        return False


def _import_so(ext_name: str, so_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to create import spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_extension(
    ext_name: str,
    *,
    build_if_missing: bool = False,
    verbose: bool = False,
    force_rebuild: bool = False,
    extensions_dir: Optional[Union[str, Path]] = None,
    arch: Optional[Tuple[int, int]] = None,
) -> Optional[Any]:
    if not force_rebuild and ext_name in _EXT_CACHE:
        return _EXT_CACHE[ext_name]

    sources = _sources_for_extension(ext_name)
    so_path = _prebuilt_so_path(ext_name, extensions_dir)

    if not force_rebuild and _is_prebuilt_fresh(so_path, sources):
        if torch.cuda.is_available():
            mod = _import_so(ext_name, so_path)
            _EXT_CACHE[ext_name] = mod
            return mod
        return None

    should_build = bool(build_if_missing or force_rebuild or _auto_build_env_enabled())
    if not should_build:
        return None

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Cannot compile CUDA extension {ext_name!r} without an available CUDA device"
        )

    env_info = ensure_build_env(extensions_dir)
    build_dir = env_info["extensions_dir"] / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)
    if force_rebuild and so_path.is_file():
        so_path.unlink(missing_ok=True)

    from torch.utils import cpp_extension

    # Optionally discover NVIDIA pip toolkit if system CUDA_HOME is missing (mirrors SparkFold build.py)
    extra_ldflags: List[str] = []
    if cpp_extension.CUDA_HOME is None and getattr(torch.version, "cuda", None):
        cu_major = torch.version.cuda.split(".")[0]
        pip_home = Path(torch.__file__).resolve().parents[1] / "nvidia" / f"cu{cu_major}"
        if (pip_home / "bin" / "nvcc").is_file():
            cpp_extension.CUDA_HOME = os.environ["CUDA_HOME"] = str(pip_home)
            os.environ["PATH"] = f"{pip_home / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
            versioned = sorted((pip_home / "lib").glob("libcudart.so.*"))
            if versioned and not (pip_home / "lib" / "libcudart.so").exists():
                links_dir = env_info["extensions_dir"] / "loop_cudart"
                links_dir.mkdir(parents=True, exist_ok=True)
                bare = links_dir / "libcudart.so"
                if not bare.is_symlink() or bare.resolve() != versioned[0].resolve():
                    bare.unlink(missing_ok=True)
                    try:
                        bare.symlink_to(versioned[0])
                    except FileExistsError:
                        pass
                extra_ldflags.append(f"-L{links_dir}")

    mod = cpp_extension.load(
        name=ext_name,
        sources=[str(p) for p in sources],
        build_directory=str(build_dir),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=get_decode_cuda_cflags(arch),
        extra_include_paths=env_info["extra_include_paths"],
        extra_ldflags=extra_ldflags,
        verbose=verbose,
    )
    _EXT_CACHE[ext_name] = mod
    return mod


def load_hc_loop_mix(
    *,
    build_if_missing: bool = False,
    verbose: bool = False,
    force_rebuild: bool = False,
    extensions_dir: Optional[Union[str, Path]] = None,
    arch: Optional[Tuple[int, int]] = None,
) -> Optional[Any]:
    """Lazily load (or build when requested) ``sm121_hc_loop_mix`` CUDA extension."""
    return _load_extension(
        HC_LOOP_MIX_EXT_NAME,
        build_if_missing=build_if_missing,
        verbose=verbose,
        force_rebuild=force_rebuild,
        extensions_dir=extensions_dir,
        arch=arch,
    )


def load_batched_lora(
    *,
    build_if_missing: bool = False,
    verbose: bool = False,
    force_rebuild: bool = False,
    extensions_dir: Optional[Union[str, Path]] = None,
    arch: Optional[Tuple[int, int]] = None,
) -> Optional[Any]:
    """Lazily load (or build when requested) ``sm121_batched_lora`` CUDA extension."""
    return _load_extension(
        BATCHED_LORA_EXT_NAME,
        build_if_missing=build_if_missing,
        verbose=verbose,
        force_rebuild=force_rebuild,
        extensions_dir=extensions_dir,
        arch=arch,
    )


def build_all_decode_extensions(
    *,
    verbose: bool = False,
    force_rebuild: bool = False,
    extensions_dir: Optional[Union[str, Path]] = None,
    arch: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Compile and load both Phase 4 SM121 decode CUDA extensions into the isolated cache.

    Intended to be invoked by the coordinator between GPU training windows.
    """
    hc_ext = load_hc_loop_mix(
        build_if_missing=True,
        verbose=verbose,
        force_rebuild=force_rebuild,
        extensions_dir=extensions_dir,
        arch=arch,
    )
    lora_ext = load_batched_lora(
        build_if_missing=True,
        verbose=verbose,
        force_rebuild=force_rebuild,
        extensions_dir=extensions_dir,
        arch=arch,
    )
    return {
        "sm121_hc_loop_mix": hc_ext,
        "sm121_batched_lora": lora_ext,
    }


def _should_use_cuda(
    tensor: torch.Tensor,
    ext_loader: Any,
    use_cuda_kernel: Optional[bool],
) -> Optional[Any]:
    if use_cuda_kernel is False:
        return None
    if not tensor.is_cuda:
        if use_cuda_kernel is True:
            raise RuntimeError("use_cuda_kernel=True requires CUDA tensors")
        return None
    if use_cuda_kernel is None and _is_disabled_by_env():
        return None
    ext = ext_loader(build_if_missing=False)
    if ext is None and use_cuda_kernel is True:
        raise RuntimeError(
            "SM121 CUDA extension is not built yet; call build_all_decode_extensions() first"
        )
    return ext


def _clamp_slot(idx: int, n_slots: int, max_slot: Optional[int] = None) -> int:
    cap = n_slots - 1
    if max_slot is not None:
        cap = min(cap, max(0, int(max_slot)))
    return max(0, min(int(idx), cap))


def _resolve_gate_row(
    gate_or_table: Optional[torch.Tensor],
    idx: Optional[int],
    max_slot: Optional[int],
) -> Optional[torch.Tensor]:
    if gate_or_table is None:
        return None
    if gate_or_table.ndim == 1:
        return gate_or_table.float().contiguous()
    if gate_or_table.ndim == 2:
        if idx is None:
            return None
        slot = _clamp_slot(idx, gate_or_table.shape[0], max_slot)
        return gate_or_table[slot].float().contiguous()
    raise ValueError(f"Expected 1D [H] or 2D [slots, H] gate tensor, got shape {tuple(gate_or_table.shape)}")


# =============================================================================
# 1. HC Loop Mix Wrappers (GroupedRMSNorm, Epilogue, WorkspaceEntry, CrossPassMixer)
# =============================================================================


def fused_grouped_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    hc_count: int = 4,
    *,
    out: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Multi-stream (``hc_count >= 1``) independent ``GroupedRMSNorm`` preserving input dtype.

    Uses ``sm121_hc_loop_mix.fused_grouped_rmsnorm_bf16`` on CUDA when compiled, and falls
    back to the exact FP32/FP64 reference matching ``flash_loop.adapter.GroupedRMSNorm``.
    """
    if hc_count <= 0 or x.shape[-1] % hc_count != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by hc_count={hc_count}")
    if weight.ndim != 1 or weight.shape[0] != x.shape[-1]:
        raise ValueError(f"weight shape {tuple(weight.shape)} != ({x.shape[-1]},)")

    orig_shape = x.shape
    orig_dtype = x.dtype
    ext = (
        _should_use_cuda(x, load_hc_loop_mix, use_cuda_kernel)
        if orig_dtype in (torch.bfloat16, torch.float32) and weight.dtype in (torch.bfloat16, torch.float32)
        else None
    )
    if ext is not None:
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_1d = weight.to(device=x.device).contiguous()
        out_2d = out.reshape(-1, orig_shape[-1]) if out is not None else None
        return ext.fused_grouped_rmsnorm_bf16(x_2d, w_1d, float(eps), int(hc_count), out_2d).reshape(orig_shape)

    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    group_size = orig_shape[-1] // int(hc_count)
    grouped = x.to(compute_dtype).reshape(*orig_shape[:-1], int(hc_count), group_size)
    normed = grouped * torch.rsqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps))
    res = (normed.reshape(orig_shape) * weight.to(device=x.device, dtype=compute_dtype)).to(orig_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


fused_grouped_rmsnorm_bf16 = fused_grouped_rmsnorm


def fused_hc_norm_gate_mix_epilogue(
    x_or_anchor: torch.Tensor,
    delta: torch.Tensor,
    gate_a_base: torch.Tensor,
    gate_b_base: torch.Tensor,
    *,
    s_hat: Optional[torch.Tensor] = None,
    gate_a_pass: Optional[torch.Tensor] = None,
    gate_a_rem: Optional[torch.Tensor] = None,
    gate_b_pass: Optional[torch.Tensor] = None,
    gate_b_rem: Optional[torch.Tensor] = None,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    is_workspace_entry: bool = False,
    gs_pre_tanh: bool = False,
    out: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Single-streaming-pass epilogue for ``HCWorkspaceEntry`` and ``HCCrossPassMixer``."""
    if x_or_anchor.shape != delta.shape:
        raise ValueError(f"Shape mismatch: x_or_anchor={tuple(x_or_anchor.shape)}, delta={tuple(delta.shape)}")
    if is_workspace_entry:
        if s_hat is None:
            raise ValueError("s_hat is required when is_workspace_entry=True")
        if s_hat.shape != x_or_anchor.shape:
            raise ValueError(f"Shape mismatch: s_hat={tuple(s_hat.shape)}, anchor={tuple(x_or_anchor.shape)}")

    dev = x_or_anchor.device
    ga_b = gate_a_base.to(device=dev, dtype=torch.float32).contiguous()
    gb_b = gate_b_base.to(device=dev, dtype=torch.float32).contiguous()
    ga_p = _resolve_gate_row(gate_a_pass.to(device=dev) if gate_a_pass is not None else None, p_idx, max_slot)
    ga_r = _resolve_gate_row(gate_a_rem.to(device=dev) if gate_a_rem is not None else None, rem_idx, max_slot)
    gb_p = _resolve_gate_row(gate_b_pass.to(device=dev) if gate_b_pass is not None else None, p_idx, max_slot)
    gb_r = _resolve_gate_row(gate_b_rem.to(device=dev) if gate_b_rem is not None else None, rem_idx, max_slot)

    orig_shape = x_or_anchor.shape
    orig_dtype = x_or_anchor.dtype
    ext = (
        _should_use_cuda(x_or_anchor, load_hc_loop_mix, use_cuda_kernel)
        if orig_dtype in (torch.bfloat16, torch.float32)
        and delta.dtype in (torch.bfloat16, torch.float32)
        and (s_hat is None or s_hat.dtype in (torch.bfloat16, torch.float32))
        else None
    )
    if ext is not None:
        h_dim = orig_shape[-1]
        x_2d = x_or_anchor.reshape(-1, h_dim).contiguous()
        d_2d = delta.reshape(-1, h_dim).contiguous()
        sh_2d = s_hat.reshape(-1, h_dim).contiguous() if (is_workspace_entry and s_hat is not None) else None
        out_2d_opt = out.reshape(-1, h_dim) if out is not None else None
        out_2d = ext.fused_hc_norm_gate_mix_epilogue(
            x_2d, d_2d, ga_b, gb_b, sh_2d, ga_p, ga_r, gb_p, gb_r,
            bool(is_workspace_entry), bool(gs_pre_tanh), out_2d_opt,
        )
        return out_2d.reshape(orig_shape)

    ga = ga_b
    if ga_p is not None:
        ga = ga + ga_p
    if ga_r is not None:
        ga = ga + ga_r

    gb = gb_b
    if gb_p is not None:
        gb = gb + gb_p
    if gb_r is not None:
        gb = gb + gb_r

    xf = x_or_anchor.float()
    df = delta.float()
    if is_workspace_entry:
        assert s_hat is not None
        gs = ga if gs_pre_tanh else torch.tanh(ga)
        res = (xf + gs * (s_hat.float() - xf) + gb * df).to(orig_dtype)
    else:
        res = (xf + ga * xf + gb * df).to(orig_dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def fused_hc_workspace_entry(
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    norm_s_weight: torch.Tensor,
    norm_a_weight: torch.Tensor,
    entry_a: torch.Tensor,
    entry_b: torch.Tensor,
    g_state_base: torch.Tensor,
    g_mix_base: torch.Tensor,
    *,
    g_state_pass: Optional[torch.Tensor] = None,
    g_state_rem: Optional[torch.Tensor] = None,
    g_mix_pass: Optional[torch.Tensor] = None,
    g_mix_rem: Optional[torch.Tensor] = None,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    hc_count: int = 4,
    eps: float = 1e-6,
    gs_pre_tanh: bool = False,
    out: Optional[torch.Tensor] = None,
    scratch_cat: Optional[torch.Tensor] = None,
    scratch_rms_a: Optional[torch.Tensor] = None,
    scratch_inv_rms_s: Optional[torch.Tensor] = None,
    scratch_z: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Fused small-M ``HCWorkspaceEntry`` matching ``flash_loop.adapter.HCWorkspaceEntry.forward``.

    When ``gs_pre_tanh=True`` (e.g. pre-folded sidecar ``PrefoldedEntry.gs_eff``), skips ``tanh()``.
    Passing caller-owned ``out`` and ``scratch_*`` buffers eliminates all ``at::empty`` calls for
    zero-allocation CUDA Graph capture.
    """
    if anchor.shape != s_prev.shape:
        raise ValueError(f"anchor {tuple(anchor.shape)} != s_prev {tuple(s_prev.shape)}")
    dev = anchor.device
    orig_shape = anchor.shape
    orig_dtype = anchor.dtype
    h_dim = orig_shape[-1]

    gs_b = g_state_base.to(device=dev, dtype=torch.float32).contiguous()
    gm_b = g_mix_base.to(device=dev, dtype=torch.float32).contiguous()
    gs_p = _resolve_gate_row(g_state_pass.to(device=dev) if g_state_pass is not None else None, p_idx, max_slot)
    gs_r = _resolve_gate_row(g_state_rem.to(device=dev) if g_state_rem is not None else None, rem_idx, max_slot)
    gm_p = _resolve_gate_row(g_mix_pass.to(device=dev) if g_mix_pass is not None else None, p_idx, max_slot)
    gm_r = _resolve_gate_row(g_mix_rem.to(device=dev) if g_mix_rem is not None else None, rem_idx, max_slot)

    ext = (
        _should_use_cuda(anchor, load_hc_loop_mix, use_cuda_kernel)
        if orig_dtype in (torch.bfloat16, torch.float32)
        and s_prev.dtype == orig_dtype
        and entry_a.dtype in (torch.bfloat16, torch.float32)
        and entry_b.dtype == entry_a.dtype
        and norm_s_weight.dtype in (torch.bfloat16, torch.float32)
        and norm_a_weight.dtype == norm_s_weight.dtype
        else None
    )
    if ext is not None:
        out_2d_opt = out.reshape(-1, h_dim) if out is not None else None
        out_2d = ext.fused_hc_workspace_entry_and_mix(
            anchor.reshape(-1, h_dim).contiguous(),
            s_prev.reshape(-1, h_dim).contiguous(),
            norm_s_weight.to(device=dev).contiguous(),
            norm_a_weight.to(device=dev).contiguous(),
            entry_a.to(device=dev).contiguous(),
            entry_b.to(device=dev).contiguous(),
            gs_b,
            gm_b,
            gs_p,
            gs_r,
            gm_p,
            gm_r,
            int(hc_count),
            float(eps),
            bool(gs_pre_tanh),
            out_2d_opt,
            scratch_cat,
            scratch_rms_a,
            scratch_inv_rms_s,
            scratch_z,
        )
        return out_2d.reshape(orig_shape)

    af = anchor.float()
    sf = s_prev.float()
    d = h_dim // int(hc_count)
    ns = fused_grouped_rmsnorm(sf, norm_s_weight.float(), eps=eps, hc_count=hc_count, use_cuda_kernel=False)
    na = fused_grouped_rmsnorm(af, norm_a_weight.float(), eps=eps, hc_count=hc_count, use_cuda_kernel=False)
    af_g = af.reshape(*orig_shape[:-1], int(hc_count), d)
    rms_a = torch.sqrt(torch.mean(af_g * af_g, dim=-1, keepdim=True) + float(eps)).expand_as(af_g).reshape(orig_shape)
    s_hat = ns * rms_a
    cat = torch.cat([ns, na], dim=-1)
    delta = (cat @ entry_a.to(device=dev, dtype=torch.float32).t()) @ entry_b.to(device=dev, dtype=torch.float32).t()
    return fused_hc_norm_gate_mix_epilogue(
        anchor,
        delta,
        gs_b,
        gm_b,
        s_hat=s_hat,
        gate_a_pass=gs_p,
        gate_a_rem=gs_r,
        gate_b_pass=gm_p,
        gate_b_rem=gm_r,
        is_workspace_entry=True,
        gs_pre_tanh=gs_pre_tanh,
        out=out,
        use_cuda_kernel=False,
    )


fused_hc_workspace_entry_and_mix = fused_hc_workspace_entry


def fused_hc_workspace_entry_from_module(
    module: Any,
    anchor: torch.Tensor,
    s_prev: torch.Tensor,
    *,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    scratch_cat: Optional[torch.Tensor] = None,
    scratch_rms_a: Optional[torch.Tensor] = None,
    scratch_inv_rms_s: Optional[torch.Tensor] = None,
    scratch_z: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Execute a ``flash_loop.adapter.HCWorkspaceEntry`` via the fused SM121 decode path."""
    if not module.training and getattr(module, "_pristine_zero_init", False):
        if out is not None and out.data_ptr() != anchor.data_ptr():
            out.copy_(anchor)
            return out
        return anchor
    has_pg = bool(getattr(module, "has_pass_gates", False)) and p_idx is not None and rem_idx is not None
    return fused_hc_workspace_entry(
        anchor,
        s_prev,
        module.norm_s.weight,
        module.norm_a.weight,
        module.entry_a,
        module.entry_b,
        module.g_state_base,
        module.g_mix_base,
        g_state_pass=module.g_state_pass if has_pg else None,
        g_state_rem=module.g_state_rem if has_pg else None,
        g_mix_pass=module.g_mix_pass if has_pg else None,
        g_mix_rem=module.g_mix_rem if has_pg else None,
        p_idx=p_idx,
        rem_idx=rem_idx,
        max_slot=max_slot,
        hc_count=module.hc_count,
        eps=module.eps,
        out=out,
        scratch_cat=scratch_cat,
        scratch_rms_a=scratch_rms_a,
        scratch_inv_rms_s=scratch_inv_rms_s,
        scratch_z=scratch_z,
        use_cuda_kernel=use_cuda_kernel,
    )


def fused_hc_cross_pass_mixer(
    x: torch.Tensor,
    m_prev: torch.Tensor,
    norm_weight: torch.Tensor,
    mix_a: torch.Tensor,
    mix_b: torch.Tensor,
    gamma_base: torch.Tensor,
    dkappa_base: torch.Tensor,
    *,
    gamma_pass: Optional[torch.Tensor] = None,
    gamma_rem: Optional[torch.Tensor] = None,
    dkappa_pass: Optional[torch.Tensor] = None,
    dkappa_rem: Optional[torch.Tensor] = None,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    hc_count: int = 4,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
    scratch_u: Optional[torch.Tensor] = None,
    scratch_z: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Fused small-M ``HCCrossPassMixer`` matching ``flash_loop.adapter.HCCrossPassMixer.forward``."""
    if x.shape != m_prev.shape:
        raise ValueError(f"x {tuple(x.shape)} != m_prev {tuple(m_prev.shape)}")
    dev = x.device
    orig_shape = x.shape
    orig_dtype = x.dtype
    h_dim = orig_shape[-1]

    g_b = gamma_base.to(device=dev, dtype=torch.float32).contiguous()
    dk_b = dkappa_base.to(device=dev, dtype=torch.float32).contiguous()
    g_p = _resolve_gate_row(gamma_pass.to(device=dev) if gamma_pass is not None else None, p_idx, max_slot)
    g_r = _resolve_gate_row(gamma_rem.to(device=dev) if gamma_rem is not None else None, rem_idx, max_slot)
    dk_p = _resolve_gate_row(dkappa_pass.to(device=dev) if dkappa_pass is not None else None, p_idx, max_slot)
    dk_r = _resolve_gate_row(dkappa_rem.to(device=dev) if dkappa_rem is not None else None, rem_idx, max_slot)

    ext = (
        _should_use_cuda(x, load_hc_loop_mix, use_cuda_kernel)
        if orig_dtype in (torch.bfloat16, torch.float32)
        and m_prev.dtype in (torch.bfloat16, torch.float32)
        and mix_a.dtype in (torch.bfloat16, torch.float32)
        and mix_b.dtype == mix_a.dtype
        and norm_weight.dtype in (torch.bfloat16, torch.float32)
        else None
    )
    if ext is not None:
        out_2d_opt = out.reshape(-1, h_dim) if out is not None else None
        out_2d = ext.fused_hc_cross_pass_mixer(
            x.reshape(-1, h_dim).contiguous(),
            m_prev.reshape(-1, h_dim).contiguous(),
            norm_weight.to(device=dev).contiguous(),
            mix_a.to(device=dev).contiguous(),
            mix_b.to(device=dev).contiguous(),
            g_b,
            dk_b,
            g_p,
            g_r,
            dk_p,
            dk_r,
            int(hc_count),
            float(eps),
            out_2d_opt,
            scratch_u,
            scratch_z,
        )
        return out_2d.reshape(orig_shape)

    u = fused_grouped_rmsnorm(m_prev.float(), norm_weight.float(), eps=eps, hc_count=hc_count, use_cuda_kernel=False)
    delta = (u @ mix_a.to(device=dev, dtype=torch.float32).t()) @ mix_b.to(device=dev, dtype=torch.float32).t()
    return fused_hc_norm_gate_mix_epilogue(
        x,
        delta,
        dk_b,
        g_b,
        gate_a_pass=dk_p,
        gate_a_rem=dk_r,
        gate_b_pass=g_p,
        gate_b_rem=g_r,
        is_workspace_entry=False,
        out=out,
        use_cuda_kernel=False,
    )


def fused_hc_cross_pass_mixer_from_module(
    module: Any,
    x: torch.Tensor,
    m_prev: torch.Tensor,
    *,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    scratch_u: Optional[torch.Tensor] = None,
    scratch_z: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Execute a ``flash_loop.adapter.HCCrossPassMixer`` via the fused SM121 decode path."""
    if not module.training and getattr(module, "_pristine_zero_init", False):
        if out is not None and out.data_ptr() != x.data_ptr():
            out.copy_(x)
            return out
        return x
    has_pg = bool(getattr(module, "has_pass_gates", False)) and p_idx is not None and rem_idx is not None
    return fused_hc_cross_pass_mixer(
        x,
        m_prev,
        module.norm.weight,
        module.mix_a,
        module.mix_b,
        module.gamma,
        module.delta_kappa,
        gamma_pass=module.gamma_pass if has_pg else None,
        gamma_rem=module.gamma_rem if has_pg else None,
        dkappa_pass=module.dkappa_pass if has_pg else None,
        dkappa_rem=module.dkappa_rem if has_pg else None,
        p_idx=p_idx,
        rem_idx=rem_idx,
        max_slot=max_slot,
        hc_count=module.hc_count,
        eps=module.eps,
        out=out,
        scratch_u=scratch_u,
        scratch_z=scratch_z,
        use_cuda_kernel=use_cuda_kernel,
    )


# =============================================================================
# 2. Batched LoRA + EchoLock Early-Exit + LoopCD-Hidden Wrappers
# =============================================================================


def fused_pass_lora_add(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scale_vec: Optional[Union[torch.Tensor, float, int]] = None,
    *,
    scale: float = 1.0,
    out_offset: int = 0,
    scratch_tmp: Optional[torch.Tensor] = None,
    split_m_threshold: int = 8,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """In-place adaptive pass-conditioned LoRA slice add into ``y``.

    Uses single-launch SMEM kernel for ``M < split_m_threshold`` (default 8) and split 2-kernel
    ``A`` + ``B`` specialization for ``M >= split_m_threshold`` (with optional caller-owned
    ``scratch_tmp`` for zero-allocation CUDA Graph capture).
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, in_dim], got shape {tuple(x.shape)}")
    if lora_a.ndim != 2 or lora_b.ndim != 2:
        raise ValueError("lora_a [r, in_dim] and lora_b [out_dim, r] must be 2D")
    rows, in_dim = x.shape
    rank, a_in = lora_a.shape
    out_dim, b_r = lora_b.shape
    if a_in != in_dim or b_r != rank:
        raise ValueError(
            f"LoRA shape mismatch: x={tuple(x.shape)}, lora_a={tuple(lora_a.shape)}, lora_b={tuple(lora_b.shape)}"
        )

    y_2d = y[0] if y.ndim == 3 else y
    if y_2d.ndim != 2:
        raise ValueError(f"y must be 2D [M_y, W] or 3D [SK, M_y, W], got shape {tuple(y.shape)}")
    off = int(out_offset)
    if off < 0 or y_2d.shape[0] < rows or y_2d.shape[1] < off + out_dim:
        raise ValueError(
            f"y shape {tuple(y_2d.shape)} cannot hold [{rows}, {off}:{off + out_dim}]"
        )
    if rows == 0 or rank == 0 or out_dim == 0:
        return y

    eff_scale = float(scale)
    sv_tensor: Optional[torch.Tensor] = None
    if scale_vec is not None:
        if isinstance(scale_vec, torch.Tensor):
            if scale_vec.ndim == 0:
                eff_scale *= float(scale_vec.item())
            else:
                if scale_vec.ndim != 1 or scale_vec.shape[0] != rank:
                    raise ValueError(f"scale_vec shape {tuple(scale_vec.shape)} != ({rank},)")
                sv_tensor = scale_vec.to(device=x.device).contiguous()
        else:
            eff_scale *= float(scale_vec)

    ext = (
        _should_use_cuda(x, load_batched_lora, use_cuda_kernel)
        if y_2d.is_cuda
        and y_2d.stride(1) == 1
        and y_2d.dtype in (torch.bfloat16, torch.float32)
        and x.dtype in (torch.bfloat16, torch.float32)
        and lora_a.dtype in (torch.bfloat16, torch.float32)
        and lora_b.dtype == lora_a.dtype
        and (sv_tensor is None or sv_tensor.dtype in (torch.bfloat16, torch.float32))
        else None
    )
    if ext is not None:
        ext.fused_pass_lora_add(
            y_2d,
            x.contiguous(),
            lora_a.to(device=x.device).contiguous(),
            lora_b.to(device=x.device).contiguous(),
            sv_tensor,
            eff_scale,
            off,
            scratch_tmp,
            int(split_m_threshold),
        )
        return y

    h = x.float() @ lora_a.to(device=x.device, dtype=torch.float32).t()
    if sv_tensor is not None:
        h = h * sv_tensor.float()
    if eff_scale != 1.0:
        h = h * eff_scale
    delta = h @ lora_b.to(device=x.device, dtype=torch.float32).t()
    target_slice = y_2d[:rows, off : off + out_dim]
    updated = (target_slice.float() + delta).to(target_slice.dtype)
    target_slice.copy_(updated)
    return y


def fused_pass_lora_add_from_module(
    y: torch.Tensor,
    x: torch.Tensor,
    lora: Any,
    *,
    p_idx: Optional[int] = None,
    rem_idx: Optional[int] = None,
    max_slot: Optional[int] = None,
    out_offset: int = 0,
    scratch_tmp: Optional[torch.Tensor] = None,
    split_m_threshold: int = 8,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Apply a ``flash_loop.adapter.PassConditionedLoRA`` directly onto ``y`` via fused slice add."""
    if not getattr(lora, "active", True) or int(getattr(lora, "rank", 0)) <= 0:
        return y
    pi = getattr(lora, "_p_idx", None) if p_idx is None else p_idx
    ri = getattr(lora, "_rem_idx", None) if rem_idx is None else rem_idx
    ms = getattr(lora, "_max_slot", None) if max_slot is None else max_slot
    gate = lora._gate_vector(pi, ri, ms)
    return fused_pass_lora_add(
        y,
        x,
        lora.lora_a,
        lora.lora_b,
        scale_vec=gate,
        scale=float(lora.scale),
        out_offset=out_offset,
        scratch_tmp=scratch_tmp,
        split_m_threshold=split_m_threshold,
        use_cuda_kernel=use_cuda_kernel,
    )


def create_echolock_conditional_graph() -> Optional[Any]:
    """Create a CUDA 13 ``EchoLockConditionalGraph`` when the compiled extension is available."""
    if not torch.cuda.is_available() or _is_disabled_by_env():
        return None
    ext = load_batched_lora(build_if_missing=False)
    if ext is None or not hasattr(ext, "EchoLockConditionalGraph"):
        return None
    return ext.EchoLockConditionalGraph()


def fused_echolock_set_conditional(
    h_cur: torch.Tensor,
    h_prev: torch.Tensor,
    tau: float,
    out_converged: torch.Tensor,
    out_ratio: torch.Tensor,
    cond_handle: int,
    *,
    eps: float = 1e-6,
    cos_min: float = -2.0,
    invert_to_continue: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run EchoLock convergence check on GPU and set a CUDA 13 ``cudaGraphConditionalHandle``."""
    ext = _should_use_cuda(h_cur, load_batched_lora, True)
    assert ext is not None
    ext.fused_echolock_set_conditional(
        h_cur.contiguous(),
        h_prev.contiguous(),
        float(tau),
        out_converged,
        out_ratio,
        int(cond_handle),
        float(eps),
        float(cos_min),
        bool(invert_to_continue),
    )
    return out_converged, out_ratio


def fused_echolock_early_exit_check(
    h_cur: torch.Tensor,
    h_prev: torch.Tensor,
    tau: float,
    out_converged: Optional[torch.Tensor] = None,
    out_ratio: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-6,
    cos_min: float = -2.0,
    use_cuda_kernel: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-launch CUDA-graph-safe convergence check (no host ``.item()`` sync).

    Computes ``ratio = ||h_cur - h_prev||_2 / max(||h_prev||_2, eps)`` and writes device-side
    ``out_converged [1] int32`` (``1`` iff finite, ``ratio < tau``, and ``cos >= cos_min`` when
    ``cos_min > -1.0``) and ``out_ratio [1] float32``.
    """
    if h_cur.shape != h_prev.shape or h_cur.numel() == 0:
        raise ValueError("h_cur and h_prev must share a non-empty shape")
    tau_f = float(tau)
    eps_f = float(eps)
    if not (math.isfinite(tau_f) and tau_f > 0.0):
        raise ValueError(f"tau must be finite > 0, got {tau!r}")
    if not (math.isfinite(eps_f) and eps_f > 0.0):
        raise ValueError(f"eps must be finite > 0, got {eps!r}")

    dev = h_cur.device
    if out_converged is None:
        out_converged = torch.empty((1,), dtype=torch.int32, device=dev)
    if out_ratio is None:
        out_ratio = torch.empty((1,), dtype=torch.float32, device=dev)

    ext = (
        _should_use_cuda(h_cur, load_batched_lora, use_cuda_kernel)
        if h_prev.is_cuda
        and h_cur.dtype == h_prev.dtype
        and h_cur.dtype in (torch.bfloat16, torch.float32)
        and out_converged.is_cuda
        and out_ratio.is_cuda
        and out_converged.dtype == torch.int32
        and out_ratio.dtype == torch.float32
        else None
    )
    if ext is not None:
        ext.fused_echolock_early_exit_check(
            h_cur.contiguous(),
            h_prev.contiguous(),
            tau_f,
            out_converged,
            out_ratio,
            eps_f,
            float(cos_min),
        )
        return out_converged, out_ratio

    cf = h_cur.to(torch.float64)
    pf = h_prev.to(torch.float64)
    df = cf - pf
    n_diff = torch.linalg.vector_norm(df)
    n_prev = torch.linalg.vector_norm(pf)
    n_cur = torch.linalg.vector_norm(cf)
    denom = torch.clamp_min(n_prev, eps_f)
    ratio_64 = n_diff / denom
    ratio_32 = ratio_64.to(torch.float32)

    finite_ok = torch.isfinite(cf).all() & torch.isfinite(pf).all() & torch.isfinite(ratio_32)
    conv = finite_ok & (ratio_64 < tau_f)
    if float(cos_min) > -1.0:
        dot = (pf * cf).sum()
        both_pos = (n_prev > 0.0) & (n_cur > 0.0)
        both_zero = (n_prev == 0.0) & (n_cur == 0.0)
        safe_denom = torch.where(both_pos, n_prev * n_cur, torch.ones_like(n_prev))
        raw_cos = torch.clamp(dot / safe_denom, -1.0, 1.0)
        exit_cos = torch.where(
            both_pos,
            raw_cos,
            torch.where(both_zero, torch.ones_like(raw_cos), torch.zeros_like(raw_cos)),
        )
        conv = conv & (exit_cos >= float(cos_min))

    out_ratio[:1].copy_(ratio_32.reshape(1).to(dtype=out_ratio.dtype, device=out_ratio.device))
    out_converged[:1].copy_(conv.to(dtype=out_converged.dtype, device=out_converged.device).reshape(1))
    return out_converged, out_ratio


def fused_loopcd_hidden_blend(
    h_curr: torch.Tensor,
    h_prev: torch.Tensor,
    beta: float,
    rms_match: bool = True,
    outlier_thresh: float = 8.0,
    *,
    hc_count: int = 4,
    eps: float = 1e-6,
    per_stream_outlier: bool = True,
    per_stream_rms_match: bool = False,
    thinking_mask: Optional[Union[bool, torch.Tensor]] = None,
    out: Optional[torch.Tensor] = None,
    use_cuda_kernel: Optional[bool] = None,
) -> torch.Tensor:
    """Single-launch ``LoopCD-Hidden`` extrapolation + outlier guard + RMS matching."""
    if h_curr.shape != h_prev.shape:
        raise ValueError(f"Shape mismatch: h_curr={tuple(h_curr.shape)}, h_prev={tuple(h_prev.shape)}")
    beta_f = float(beta)
    thresh_f = float(outlier_thresh)
    eps_f = float(eps)
    if not math.isfinite(beta_f):
        raise ValueError(f"beta must be finite, got {beta!r}")
    if not (math.isfinite(thresh_f) and thresh_f >= 0.0):
        raise ValueError(f"outlier_thresh must be finite >= 0, got {outlier_thresh!r}")
    if beta_f == 0.0 or (isinstance(thinking_mask, bool) and not thinking_mask):
        if out is not None:
            if out.data_ptr() != h_curr.data_ptr():
                out.copy_(h_curr)
            return out
        return h_curr.clone()

    orig_shape = h_curr.shape
    h_dim = orig_shape[-1]
    tmask_1d: Optional[torch.Tensor] = None
    if isinstance(thinking_mask, torch.Tensor):
        tmask_1d = thinking_mask.to(device=h_curr.device, dtype=torch.bool).reshape(-1).contiguous()
        rows = h_curr.numel() // h_dim if h_dim > 0 else 0
        if tmask_1d.numel() != rows:
            raise ValueError(f"thinking_mask length {tmask_1d.numel()} != leading rows {rows}")

    ext = (
        _should_use_cuda(h_curr, load_batched_lora, use_cuda_kernel)
        if h_prev.is_cuda
        and h_curr.dtype == h_prev.dtype
        and h_curr.dtype in (torch.bfloat16, torch.float32)
        else None
    )
    if ext is not None:
        out_2d_opt = out.reshape(-1, h_dim) if out is not None else None
        out_2d = ext.fused_loopcd_hidden_blend(
            h_curr.reshape(-1, h_dim).contiguous(),
            h_prev.reshape(-1, h_dim).contiguous(),
            beta_f,
            bool(rms_match),
            thresh_f,
            int(hc_count),
            eps_f,
            bool(per_stream_outlier),
            bool(per_stream_rms_match),
            tmask_1d,
            out_2d_opt,
        )
        return out_2d.reshape(orig_shape)

    mf = h_curr.float()
    rf = h_prev.float()
    eff_hc = int(hc_count) if (per_stream_outlier and int(hc_count) > 1 and h_dim % int(hc_count) == 0) else 1
    if thresh_f == 0.0:
        keep_mask = torch.ones_like(mf, dtype=torch.bool)
    elif eff_hc > 1:
        d = h_dim // eff_hc
        grouped = mf.reshape(*orig_shape[:-1], eff_hc, d)
        rms_g = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + eps_f)
        keep_mask = (torch.abs(grouped) <= (thresh_f * rms_g)).reshape(orig_shape)
    else:
        rms = torch.sqrt(torch.mean(mf * mf, dim=-1, keepdim=True) + eps_f)
        keep_mask = torch.abs(mf) <= (thresh_f * rms)

    if tmask_1d is not None:
        t_exp = tmask_1d.reshape(*orig_shape[:-1], 1)
        active_mask = keep_mask & t_exp
    else:
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + beta_f * delta

    if rms_match:
        rms_hc = int(hc_count) if (per_stream_rms_match and int(hc_count) > 1 and h_dim % int(hc_count) == 0) else 1
        if rms_hc > 1:
            d_r = h_dim // rms_hc
            km = keep_mask.to(dtype=mf.dtype).reshape(*orig_shape[:-1], rms_hc, d_r)
            cd_g = h_cd.reshape(*orig_shape[:-1], rms_hc, d_r)
            mf_g = mf.reshape(*orig_shape[:-1], rms_hc, d_r)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((cd_g * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf_g * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + eps_f) / torch.sqrt(src_ms + eps_f)
            h_scaled = torch.where(cnt > 0.0, cd_g * scale, cd_g).reshape(orig_shape)
            h_cd = torch.where(active_mask, h_scaled, mf)
        else:
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + eps_f) / torch.sqrt(src_ms + eps_f)
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    h_out = h_cd.to(h_curr.dtype)
    res = torch.where(active_mask, h_out, h_curr)
    if out is not None:
        out.copy_(res)
        return out
    return res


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
