"""Isolated loader and CPU/CUDA wrapper for the SM121 warp-specialized EXL3 prefill kernel.

Provides:
  * ``build_prefill_ws_extension``: isolated JIT builder into ``build/torch-ext-loop``
    targeting SM121a (GB10, cc 12.1a) with PDL strictly OFF (never invoked at import time).
  * ``exl3_prefill_ws_rot_in``: 128-wide Sylvester Hadamard input rotation (BF16).
  * ``exl3_prefill_ws_rot_in_mxfp8``: 128-wide Sylvester Hadamard input rotation +
    per-32-block ``ue8m0`` MXFP8-E4M3 quantization (dense projections only).
  * ``exl3_prefill_ws_linear``: dense EXL3 prefill projection (``[M, K] @ W_exl3 -> [M, N]``)
    for ``mul1`` 4-bit (``K2=8``) and 6-bit (``K2=12``) in ``precision="bf16"`` (default) or
    ``precision="mxfp8"`` (direct-codebook EXL3->MXFP8-E4M3 200 TOPS dense-only MMA), with
    exact PyTorch CPU reference fallbacks.
  * ``exl3_prefill_ws_grouped_linear``: batched/grouped MoE EXL3 prefill projection supporting
    mixed-width (4-bit routed + 6-bit shared) experts and ``tile_m=16`` (3 CTAs/SM for
    small-M 512-expert MoE) or ``tile_m=64`` in a single launch, plus exact CPU fallback.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from kernels.exl3_ref import (
    exl3_dequant_linear,
    exl3_hadamard,
    exl3_unpack,
)
from kernels.loader import (
    DEFAULT_EXTENSIONS_DIR as DEFAULT_TORCH_EXTENSIONS_DIR,
    _REPO_ROOT as REPO_ROOT,
    ensure_build_env,
    get_extensions_dir,
)

KERNELS_DIR: Path = Path(__file__).resolve().parent
EXTENSION_NAME: str = "sm121_exl3_prefill_ws"
SUPPORTED_K2: Tuple[int, ...] = (8, 12)
EXL3_HAD: int = 128
HAD_SCALE: float = 1.0 / math.sqrt(EXL3_HAD)

PREFILL_WS_TILE_CONFIG: Dict[str, Any] = {
    "BM": 64,
    "BN": 128,
    "BK": 32,
    "CH": 2,
    "NT": 8,
    "STAGES": 3,
    "PROD_WARPS": 2,
    "CONS_WARPS": 4,
    "CTA_WARPS": 6,
    "CTA_THREADS": 192,
    "EPILOGUE_STRIDE": 136,
    "SMEM_BYTES": 37120,
    "PDL": False,
}

PREFILL_WS_BM16_TILE_CONFIG: Dict[str, Any] = {
    "BM": 16,
    "BN": 128,
    "BK": 32,
    "CH": 2,
    "NT": 8,
    "STAGES": 3,
    "PROD_WARPS": 2,
    "CONS_WARPS": 1,
    "CTA_WARPS": 3,
    "CTA_THREADS": 96,
    "EPILOGUE_STRIDE": 136,
    "SMEM_BYTES": 27776,
    "PDL": False,
}

PREFILL_WS_MXFP8_TILE_CONFIG: Dict[str, Any] = {
    "BM": 64,
    "BN": 128,
    "BK": 32,
    "CH": 2,
    "NT": 8,
    "STAGES": 3,
    "PROD_WARPS": 2,
    "CONS_WARPS": 4,
    "CTA_WARPS": 6,
    "CTA_THREADS": 192,
    "EPILOGUE_STRIDE": 136,
    "SMEM_BYTES": 34816,
    "DENSE_ONLY": True,
    "WEIGHT_SCALE_UE8M0": 121,  # 2^-6 = 1/64 (exact inverse of 64x mul1 codebook)
    "PDL": False,
}

_EXT_CACHE: Optional[Any] = None


# =============================================================================
# Extension Discovery & Isolated SM121 Build Loader
# =============================================================================


def prefill_ws_sources() -> Tuple[Path, Path]:
    """Return ``(cpp_path, cu_path)`` for ``sm121_exl3_prefill_ws``."""
    cpp_path = KERNELS_DIR / f"{EXTENSION_NAME}.cpp"
    cu_path = KERNELS_DIR / f"{EXTENSION_NAME}.cu"
    return cpp_path, cu_path


def _resolve_build_dir(build_directory: Optional[Union[str, Path]] = None) -> Path:
    if build_directory is not None:
        return Path(build_directory)
    return get_extensions_dir() / EXTENSION_NAME


def _arch_gencode_flag(arch: Optional[str] = None) -> str:
    if arch is not None:
        clean = str(arch).strip().lower()
        if clean.startswith("sm_"):
            cc = clean[3:]
        elif clean.startswith("compute_"):
            cc = clean[8:]
        else:
            cc = clean
        return f"-gencode=arch=compute_{cc},code=sm_{cc}"
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        suffix = "a" if major >= 12 else ""
        return f"-gencode=arch=compute_{major}{minor}{suffix},code=sm_{major}{minor}{suffix}"
    return "-gencode=arch=compute_121a,code=sm_121a"


def prefill_ws_build_spec(
    build_directory: Optional[Union[str, Path]] = None,
    arch: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the deterministic isolated build specification without invoking ``nvcc``."""
    cpp_path, cu_path = prefill_ws_sources()
    bdir = _resolve_build_dir(build_directory)
    gencode_flag = _arch_gencode_flag(arch)
    mxfp8_enabled = ("sm_120a" in gencode_flag) or ("sm_121a" in gencode_flag)
    extra_cuda_cflags = [
        "-O3",
        "-std=c++17",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--expt-relaxed-constexpr",
        "-lineinfo",
        gencode_flag,
    ]
    if mxfp8_enabled:
        extra_cuda_cflags.append("-DSM121_MXFP8_ENABLED=1")
    return {
        "name": EXTENSION_NAME,
        "sources": [str(cpp_path), str(cu_path)],
        "build_directory": str(bdir),
        "torch_extensions_dir": str(bdir.parent),
        "extra_cflags": ["-O3", "-std=c++17"],
        "extra_cuda_cflags": extra_cuda_cflags,
        "mxfp8_enabled": mxfp8_enabled,
        "pdl_enabled": False,
    }


def try_load_prebuilt_prefill_ws(
    build_directory: Optional[Union[str, Path]] = None,
) -> Optional[Any]:
    """Load a pre-compiled ``sm121_exl3_prefill_ws`` shared library without invoking ``nvcc``."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    if not torch.cuda.is_available():
        return None
    bdir = _resolve_build_dir(build_directory)
    if not bdir.is_dir():
        return None
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        cand = bdir / f"{EXTENSION_NAME}{suffix}"
        if cand.is_file():
            spec = importlib.util.spec_from_file_location(EXTENSION_NAME, str(cand))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _EXT_CACHE = mod
                return mod
    return None


def is_prefill_ws_available(build_directory: Optional[Union[str, Path]] = None) -> bool:
    """Return True if CUDA is active and ``sm121_exl3_prefill_ws`` is loaded or prebuilt."""
    if not torch.cuda.is_available():
        return False
    return try_load_prebuilt_prefill_ws(build_directory) is not None


def exl3_prefill_ws_has_mxfp8(build_directory: Optional[Union[str, Path]] = None) -> bool:
    """Return True iff the loaded CUDA extension supports hardware SM120a/SM121a MXFP8 MMA."""
    ext = try_load_prebuilt_prefill_ws(build_directory)
    if ext is None or not hasattr(ext, "exl3_prefill_ws_has_mxfp8"):
        return False
    return bool(ext.exl3_prefill_ws_has_mxfp8())


def build_prefill_ws_extension(
    *,
    build_directory: Optional[Union[str, Path]] = None,
    arch: Optional[str] = None,
    verbose: bool = False,
    force_rebuild: bool = False,
) -> Any:
    """Compile (into isolated ``build/torch-ext-loop``) and load ``sm121_exl3_prefill_ws``.

    Never called automatically on import; intended for explicit offline/window builds.
    """
    global _EXT_CACHE
    if _EXT_CACHE is not None and not force_rebuild:
        return _EXT_CACHE
    if not torch.cuda.is_available():
        raise RuntimeError(
            "build_prefill_ws_extension() requires an active CUDA device "
            "(CPU fallback runs automatically via exl3_prefill_ws_linear without building)."
        )

    spec = prefill_ws_build_spec(build_directory=build_directory, arch=arch)
    cpp_path, cu_path = prefill_ws_sources()
    if not cpp_path.is_file() or not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA extension sources: {cpp_path}, {cu_path}")

    bdir = Path(spec["build_directory"])
    bdir.mkdir(parents=True, exist_ok=True)
    env_info = ensure_build_env(bdir.parent)

    from torch.utils import cpp_extension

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
        name=spec["name"],
        sources=spec["sources"],
        build_directory=str(bdir),
        extra_cflags=spec["extra_cflags"],
        extra_cuda_cflags=spec["extra_cuda_cflags"],
        extra_include_paths=env_info["extra_include_paths"],
        extra_ldflags=extra_ldflags,
        verbose=verbose,
    )
    _EXT_CACHE = mod
    return mod


# =============================================================================
# EXL3 Layout & Grouping Helpers
# =============================================================================


def infer_k2_from_trellis(trellis: torch.Tensor) -> int:
    """Infer EXL3 half-bits ``K2 = 2 * bits`` from trellis shape and dtype.

    Accepts:
      * ``stored`` int16 ``[K/16, N/16, 16*bits]`` (last dim ``8 * K2``)
      * ``stored`` int32 ``[K/16, N/16, 8*bits]`` (last dim ``4 * K2``)
      * ``strips`` int32 ``[N/128, K/16, 8, 8*bits]`` (last dim ``4 * K2``)
    """
    if trellis.dtype == torch.int16:
        last = int(trellis.shape[-1])
        if last <= 0 or last % 8 != 0:
            raise ValueError(f"int16 trellis last dim must be a positive multiple of 8, got {last}")
        k2 = last // 8
    elif trellis.dtype == torch.int32:
        last = int(trellis.shape[-1])
        if last <= 0 or last % 4 != 0:
            raise ValueError(f"int32 trellis last dim must be a positive multiple of 4, got {last}")
        k2 = last // 4
    else:
        raise TypeError(f"trellis must be torch.int16 or torch.int32, got {trellis.dtype}")
    if k2 < 2 or k2 > 16:
        raise ValueError(f"unsupported EXL3 K2={k2} (bits={k2 / 2.0})")
    return k2


def trellis_kn_from_tensor(trellis: torch.Tensor, layout: str = "stored") -> Tuple[int, int]:
    """Return ``(K, N)`` from a dense EXL3 trellis tensor."""
    if layout == "stored":
        if trellis.ndim != 3:
            raise ValueError(f"stored trellis must be 3D [K/16, N/16, W], got {tuple(trellis.shape)}")
        return int(trellis.shape[0]) * 16, int(trellis.shape[1]) * 16
    if layout == "strips":
        if trellis.ndim != 4 or int(trellis.shape[2]) != 8:
            raise ValueError(
                f"strips trellis must be 4D [N/128, K/16, 8, W], got {tuple(trellis.shape)}"
            )
        return int(trellis.shape[1]) * 16, int(trellis.shape[0]) * 128
    raise ValueError(f"layout must be 'stored' or 'strips', got {layout!r}")


def trellis_strides_u32(k: int, n: int, k2: int, layout: str = "stored") -> Tuple[int, int]:
    """Return ``(stride_k, stride_nb)`` in uint32 words matching ``sm121_exl3_prefill_ws.cu``."""
    tw = 4 * int(k2)
    if layout == "strips":
        return 8 * tw, (k // 16) * 8 * tw
    if layout == "stored":
        return (n // 16) * tw, 8 * tw
    raise ValueError(f"layout must be 'stored' or 'strips', got {layout!r}")


def trellis_to_strips(trellis: torch.Tensor) -> torch.Tensor:
    """Convert ``stored`` ``[K/16, N/16, 16*bits]`` int16 -> ``strips`` ``[N/128, K/16, 8, 8*bits]`` int32."""
    if trellis.ndim != 3:
        raise ValueError(f"expected 3D stored trellis, got shape {tuple(trellis.shape)}")
    words = trellis.contiguous().view(torch.int32) if trellis.dtype == torch.int16 else trellis.contiguous()
    kt, nt, w = words.shape
    if nt % 8 != 0:
        raise ValueError(f"N/16 ({nt}) must be a multiple of 8 (N multiple of 128)")
    return words.view(kt, nt // 8, 8, w).permute(1, 0, 2, 3).contiguous()


def trellis_from_strips(strips: torch.Tensor) -> torch.Tensor:
    """Convert ``strips`` ``[N/128, K/16, 8, 8*bits]`` int32 -> ``stored`` ``[K/16, N/16, 16*bits]`` int16."""
    if strips.ndim != 4 or int(strips.shape[2]) != 8:
        raise ValueError(f"expected 4D strips [N/128, K/16, 8, W], got shape {tuple(strips.shape)}")
    nb, kt, _, w = strips.shape
    words = strips.permute(1, 0, 2, 3).contiguous().view(kt, nb * 8, w)
    return words.view(torch.int16) if words.dtype == torch.int32 else words


def _as_stored_int16(trellis: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "strips":
        return trellis_from_strips(trellis)
    if trellis.dtype == torch.int32:
        return trellis.contiguous().view(torch.int16)
    return trellis.contiguous()


def build_grouped_prefill_items(
    counts: Sequence[int],
    *,
    tile_m: int = 64,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """Build int32 ``[num_items, 3]`` work items ``(expert_id, row_offset, row_count <= tile_m)``."""
    tm = int(tile_m)
    if tm <= 0 or tm > 64:
        raise ValueError(f"tile_m must be in 1..64, got {tm}")
    rows: List[Tuple[int, int, int]] = []
    offset = 0
    for e, raw_c in enumerate(counts):
        rem = int(raw_c)
        if rem < 0:
            raise ValueError(f"negative token count {rem} for expert {e}")
        while rem > 0:
            take = tm if rem > tm else rem
            rows.append((e, offset, take))
            offset += take
            rem -= take
    if not rows:
        return torch.empty((0, 3), dtype=torch.int32, device=device)
    return torch.tensor(rows, dtype=torch.int32, device=device)


def build_grouped_prefill_plan_from_picks(
    picks: torch.Tensor,
    num_experts: int,
    *,
    tile_m: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group routed picks ``[R, slots]`` or ``[P]`` into SparkFold-compatible prompt items.

    Returns ``(items [num_items, 3], active_items [1], members [total_active])`` on ``picks.device``,
    preserving pair order within each expert and skipping picks outside ``[0, num_experts)``.
    """
    tm = int(tile_m)
    if tm <= 0 or tm > 64:
        raise ValueError(f"tile_m must be in 1..64, got {tm}")
    flat = picks.reshape(-1).detach().to(device="cpu", dtype=torch.int64).tolist()
    by_expert: Dict[int, List[int]] = {}
    for p_idx, e_id in enumerate(flat):
        if 0 <= e_id < int(num_experts):
            by_expert.setdefault(e_id, []).append(p_idx)

    items_list: List[Tuple[int, int, int]] = []
    members_list: List[int] = []
    for e_id in sorted(by_expert.keys()):
        mems = by_expert[e_id]
        base = len(members_list)
        members_list.extend(mems)
        rem = len(mems)
        pos = base
        while rem > 0:
            take = tm if rem > tm else rem
            items_list.append((e_id, pos, take))
            pos += take
            rem -= take

    dev = picks.device
    if items_list:
        items_t = torch.tensor(items_list, dtype=torch.int32, device=dev)
        members_t = torch.tensor(members_list, dtype=torch.int32, device=dev)
    else:
        items_t = torch.empty((0, 3), dtype=torch.int32, device=dev)
        members_t = torch.empty((0,), dtype=torch.int32, device=dev)
    counts_t = torch.tensor([len(items_list)], dtype=torch.int32, device=dev)
    return items_t, counts_t, members_t


# =============================================================================
# Rotated-Domain Helpers & Core Prefill Wrappers
# =============================================================================


def _should_use_cuda_ext(
    device: torch.device,
    use_cuda_ext: Optional[bool],
    *,
    build_directory: Optional[Union[str, Path]] = None,
) -> Optional[Any]:
    if use_cuda_ext is False or device.type != "cuda":
        return None
    ext = try_load_prebuilt_prefill_ws(build_directory=build_directory)
    if ext is not None:
        return ext
    if use_cuda_ext is True:
        return build_prefill_ws_extension(build_directory=build_directory)
    return None


def exl3_prefill_ws_rot_in(
    x: torch.Tensor,
    suh: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    use_cuda_ext: Optional[bool] = None,
    build_directory: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Compute ``xh = fp16(((x * suh) @ H_128) / sqrt(128))`` for ``x [..., K]``."""
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(f"x must have >= 2 dims [..., K], got shape {tuple(orig_shape)}")
    k = int(orig_shape[-1])
    if k <= 0 or k % EXL3_HAD != 0:
        raise ValueError(f"K ({k}) must be a positive multiple of {EXL3_HAD}")
    if suh.numel() != k:
        raise ValueError(f"suh numel ({suh.numel()}) != K ({k})")

    x2d = x.reshape(-1, k).contiguous()
    m = int(x2d.shape[0])
    xh = (
        out.reshape(m, k)
        if out is not None
        else torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
    )

    ext = _should_use_cuda_ext(x.device, use_cuda_ext, build_directory=build_directory)
    if ext is not None and x2d.dtype in (torch.float16, torch.bfloat16, torch.float32):
        suh_f16 = suh.reshape(k).to(device=x.device, dtype=torch.float16).contiguous()
        ext.exl3_prefill_ws_rot_in(x2d, suh_f16, xh)
        return xh.reshape(*orig_shape)

    # Exact PyTorch CPU/CUDA reference matching rot_in_dense_kernel & exl3_ref (BF16 avoids FP16 65504 NaN overflow!).
    h = exl3_hadamard(str(x.device))  # [128, 128] FP32 normalized by 1/sqrt(128)
    scaled = x2d.float() * suh.reshape(1, k).to(device=x.device, dtype=torch.float32)
    rot = torch.matmul(scaled.view(m, k // EXL3_HAD, EXL3_HAD), h).reshape(m, k)
    xh.copy_(rot.to(torch.bfloat16))
    return xh.reshape(*orig_shape)


def exl3_prefill_ws_rot_in_mxfp8(
    x: torch.Tensor,
    suh: torch.Tensor,
    out_fp8: Optional[torch.Tensor] = None,
    out_scales: Optional[torch.Tensor] = None,
    *,
    use_cuda_ext: Optional[bool] = None,
    build_directory: Optional[Union[str, Path]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute fused Hadamard-128 input rotation + per-32-block ``ue8m0`` MXFP8-E4M3 quantization.

    Dense projections ONLY. Returns ``(xh_fp8 [..., K] uint8, xh_scales [..., K // 32] uint8)``.
    """
    orig_shape = x.shape
    if x.ndim < 2:
        raise ValueError(f"x must have >= 2 dims [..., K], got shape {tuple(orig_shape)}")
    k = int(orig_shape[-1])
    if k <= 0 or k % EXL3_HAD != 0:
        raise ValueError(f"K ({k}) must be a positive multiple of {EXL3_HAD}")
    if suh.numel() != k:
        raise ValueError(f"suh numel ({suh.numel()}) != K ({k})")

    x2d = x.reshape(-1, k).contiguous()
    m = int(x2d.shape[0])
    xh_fp8 = (
        out_fp8.reshape(m, k)
        if out_fp8 is not None
        else torch.empty((m, k), dtype=torch.uint8, device=x.device)
    )
    xh_scales = (
        out_scales.reshape(m, k // 32)
        if out_scales is not None
        else torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
    )
    if m == 0:
        return xh_fp8.reshape(*orig_shape), xh_scales.reshape(*orig_shape[:-1], k // 32)

    ext = _should_use_cuda_ext(x.device, use_cuda_ext, build_directory=build_directory)
    if (
        ext is not None
        and hasattr(ext, "exl3_prefill_ws_rot_in_mxfp8")
        and x2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        suh_f16 = suh.reshape(k).to(device=x.device, dtype=torch.float16).contiguous()
        ext.exl3_prefill_ws_rot_in_mxfp8(x2d, suh_f16, xh_fp8, xh_scales)
        return xh_fp8.reshape(*orig_shape), xh_scales.reshape(*orig_shape[:-1], k // 32)

    # Exact PyTorch CPU/CUDA reference matching rot_in_mxfp8_dense_kernel.
    h = exl3_hadamard(str(x.device))
    scaled = x2d.float() * suh.reshape(1, k).to(device=x.device, dtype=torch.float32)
    rot = torch.matmul(scaled.view(m, k // EXL3_HAD, EXL3_HAD), h).reshape(m, k // 32, 32)
    amax = rot.abs().amax(dim=-1)
    q = (amax * (1.0 / 448.0)).to(torch.float32)
    q_bits = q.view(torch.int32)
    exp_biased = ((q_bits >> 23) & 0xFF) + ((q_bits & 0x7FFFFF) != 0).to(torch.int32)
    exp_biased = torch.where(amax > 0.0, exp_biased.clamp(1, 253), torch.ones_like(exp_biased))
    inv_scale = ((254 - exp_biased) << 23).to(torch.int32).view(torch.float32)
    inv_scale = torch.where(amax > 0.0, inv_scale, torch.zeros_like(inv_scale))
    q_val = (rot * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    xh_fp8.copy_(q_val.view(torch.uint8).reshape(m, k))
    xh_scales.copy_(exp_biased.to(torch.uint8))
    return xh_fp8.reshape(*orig_shape), xh_scales.reshape(*orig_shape[:-1], k // 32)


def exl3_prefill_ws_unpack(
    trellis: torch.Tensor,
    *,
    layout: str = "stored",
    codebook: str = "mul1",
    use_cuda_ext: Optional[bool] = None,
    build_directory: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Decode EXL3 ``mul1`` trellis to rotated-domain ``W_q [K, N]`` FP16."""
    if codebook != "mul1":
        raise ValueError(f"Only 'mul1' codebook is supported, got {codebook!r}")
    k, n = trellis_kn_from_tensor(trellis, layout=layout)
    k2 = infer_k2_from_trellis(trellis)
    ext = _should_use_cuda_ext(trellis.device, use_cuda_ext, build_directory=build_directory)
    if ext is not None and k2 in SUPPORTED_K2:
        w = torch.empty((k, n), dtype=torch.float16, device=trellis.device)
        sk, snb = trellis_strides_u32(k, n, k2, layout=layout)
        ext.exl3_prefill_ws_unpack(trellis.contiguous(), sk, snb, w, k2)
        return w
    stored = _as_stored_int16(trellis, layout)
    return exl3_unpack(stored, codebook=codebook).to(torch.float16)


def exl3_prefill_ws_ref_kernel_math(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    layout: str = "stored",
    codebook: str = "mul1",
) -> torch.Tensor:
    """Reference mirroring the exact rotated-domain FP16-xh + FP32-MMA + FWHT128 kernel pipeline."""
    orig_shape = x.shape
    k, n = trellis_kn_from_tensor(trellis, layout=layout)
    x2d = x.reshape(-1, k).contiguous()
    m = int(x2d.shape[0])
    target_dtype = out_dtype or x.dtype

    xh = exl3_prefill_ws_rot_in(x2d, suh, use_cuda_ext=False)
    stored = _as_stored_int16(trellis, layout)
    wq = exl3_unpack(stored, codebook=codebook).to(torch.float16).to(device=x.device)
    acc = torch.matmul(xh.float(), wq.float())  # exact FP32 accumulation of FP16 MMA inputs
    h = exl3_hadamard(str(x.device))
    y = torch.matmul(acc.view(m, n // EXL3_HAD, EXL3_HAD), h).reshape(m, n)
    y = y * svh.reshape(1, n).to(device=x.device, dtype=torch.float32)
    if bias is not None:
        y = y + bias.reshape(1, n).to(device=x.device, dtype=torch.float32)
    return y.to(target_dtype).reshape(*orig_shape[:-1], n)


def exl3_prefill_ws_linear(
    x: torch.Tensor,
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    layout: str = "stored",
    codebook: str = "mul1",
    precision: str = "bf16",
    use_cuda_ext: Optional[bool] = None,
    build_directory: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Dense EXL3 prefill linear ``y = x @ W_exl3 + bias`` with SM121 WS CUDA kernel & exact CPU fallback.

    ``precision="bf16"`` (default): native SM121 BF16 MMA (100 TFLOPS); CPU fallback matches
    ``kernels.exl3_ref.exl3_dequant_linear`` exactly.
    ``precision="mxfp8"`` (dense-only): direct-codebook ``EXL3 -> MXFP8-E4M3`` block-scaled MMA
    (200 TOPS on SM120a/SM121a); CPU fallback simulates exact ``ue8m0`` per-32 activation +
    constant ``2^-6`` 64x-scaled codebook quantization.
    """
    if codebook != "mul1":
        raise ValueError(f"Only 'mul1' codebook is supported, got {codebook!r}")
    if precision not in ("bf16", "mxfp8"):
        raise ValueError(f"precision must be 'bf16' or 'mxfp8', got {precision!r}")
    if x.ndim < 2:
        raise ValueError(f"x must have >= 2 dims [..., K], got shape {tuple(x.shape)}")

    orig_shape = x.shape
    k, n = trellis_kn_from_tensor(trellis, layout=layout)
    if int(orig_shape[-1]) != k:
        raise ValueError(f"x last dim ({orig_shape[-1]}) != trellis K ({k})")
    if k % EXL3_HAD != 0 or n % EXL3_HAD != 0:
        raise ValueError(f"K ({k}) and N ({n}) must be multiples of {EXL3_HAD}")
    if suh.numel() != k or svh.numel() != n:
        raise ValueError(f"suh ({suh.numel()}) / svh ({svh.numel()}) mismatch K={k}, N={n}")
    if bias is not None and bias.numel() != n:
        raise ValueError(f"bias ({bias.numel()}) != N ({n})")

    k2 = infer_k2_from_trellis(trellis)
    x2d = x.reshape(-1, k).contiguous()
    m = int(x2d.shape[0])
    target_dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    y2d = (
        out.reshape(m, n)
        if out is not None
        else torch.empty((m, n), dtype=target_dtype, device=x.device)
    )
    if m == 0:
        return y2d.reshape(*orig_shape[:-1], n)

    ext = _should_use_cuda_ext(x.device, use_cuda_ext, build_directory=build_directory)
    if ext is not None and k2 in SUPPORTED_K2 and target_dtype in (torch.bfloat16, torch.float16, torch.float32):
        suh_f16 = suh.reshape(k).to(device=x.device, dtype=torch.float16).contiguous()
        svh_f16 = svh.reshape(n).to(device=x.device, dtype=torch.float16).contiguous()
        bias_f16 = (
            bias.reshape(n).to(device=x.device, dtype=torch.float16).contiguous()
            if bias is not None
            else None
        )
        sk, snb = trellis_strides_u32(k, n, k2, layout=layout)
        if (
            precision == "mxfp8"
            and hasattr(ext, "exl3_prefill_ws_has_mxfp8")
            and bool(ext.exl3_prefill_ws_has_mxfp8())
        ):
            xh_fp8 = torch.empty((m, k), dtype=torch.uint8, device=x.device)
            xh_scales = torch.empty((m, k // 32), dtype=torch.uint8, device=x.device)
            ext.exl3_prefill_ws_rot_in_mxfp8(x2d, suh_f16, xh_fp8, xh_scales)
            ext.exl3_prefill_ws_gemm_mxfp8(
                xh_fp8, xh_scales, trellis.contiguous(), sk, snb, svh_f16, bias_f16, y2d, k2
            )
            return y2d.reshape(*orig_shape[:-1], n)
        if precision == "bf16":
            xh = torch.empty((m, k), dtype=torch.bfloat16, device=x.device)
            ext.exl3_prefill_ws_rot_in(x2d, suh_f16, xh)
            ext.exl3_prefill_ws_gemm(xh, trellis.contiguous(), sk, snb, svh_f16, bias_f16, y2d, k2)
            return y2d.reshape(*orig_shape[:-1], n)

    if precision == "mxfp8":
        # Exact CPU/PyTorch simulation of the direct-codebook EXL3 -> MXFP8-E4M3 dense path.
        xh_fp8, xh_scales = exl3_prefill_ws_rot_in_mxfp8(x2d, suh, use_cuda_ext=False)
        scale_a = (xh_scales.to(torch.int32) << 23).view(torch.float32)  # 2^(e_a - 127)
        xh_sim = (
            xh_fp8.view(torch.float8_e4m3fn).float().view(m, k // 32, 32) * scale_a.unsqueeze(-1)
        ).reshape(m, k)
        stored = _as_stored_int16(trellis, layout).to(device=x.device)
        wq = exl3_unpack(stored, codebook=codebook).to(device=x.device, dtype=torch.float16)
        wq_sim = (wq.float() * 64.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * (1.0 / 64.0)
        acc = torch.matmul(xh_sim, wq_sim)
        h = exl3_hadamard(str(x.device))
        y_rot = torch.matmul(acc.view(m, n // EXL3_HAD, EXL3_HAD), h).reshape(m, n)
        y_rot = y_rot * svh.reshape(1, n).to(device=x.device, dtype=torch.float32)
        if bias is not None:
            y_rot = y_rot + bias.reshape(1, n).to(device=x.device, dtype=torch.float32)
        y2d.copy_(y_rot.to(target_dtype))
        return y2d.reshape(*orig_shape[:-1], n)

    # Exact PyTorch CPU/CUDA fallback matching kernels.exl3_ref.exl3_dequant_linear.
    stored = _as_stored_int16(trellis, layout).to(device=x.device)
    suh_dev = suh.reshape(k).to(device=x.device)
    svh_dev = svh.reshape(n).to(device=x.device)
    w_t = exl3_dequant_linear(stored, suh_dev, svh_dev, dtype=torch.float32, codebook=codebook)
    bias_f32 = bias.reshape(n).to(device=x.device, dtype=torch.float32) if bias is not None else None
    res = F.linear(x2d.float(), w_t, bias_f32).to(target_dtype)
    y2d.copy_(res)
    return y2d.reshape(*orig_shape[:-1], n)


def exl3_prefill_ws_grouped_linear(
    x: torch.Tensor,
    trellises: Union[torch.Tensor, Sequence[torch.Tensor]],
    suh: torch.Tensor,
    svh: torch.Tensor,
    *,
    counts: Optional[Sequence[int]] = None,
    items: Optional[torch.Tensor] = None,
    active_items: Optional[torch.Tensor] = None,
    members: Optional[torch.Tensor] = None,
    expert_ids: Optional[torch.Tensor] = None,
    slots: int = 1,
    tile_m: Optional[int] = None,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    codebook: str = "mul1",
    use_cuda_ext: Optional[bool] = None,
    build_directory: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Batched/grouped EXL3 prefill linear for MoE prompts (supports mixed 4-bit + 6-bit experts).

    Accepts two scheduling modes:
      1. Contiguous grouped tokens: pass ``counts`` (length ``E``) summing to ``P = x.shape[0]``.
         When ``tile_m is None``, automatically selects ``BM=16`` if ``max(counts) <= 16``, else ``BM=64``.
      2. Scattered MoE prompt plan: pass ``items [num_items, 3]`` (``(e, offset, count <= tile_m)``),
         ``members [total_members]``, ``expert_ids [P]``, and optional ``slots >= 1`` (where ``x`` is
         ``[R, K]`` and output is ``[R * slots, N]``). Pass ``tile_m=16`` for ``BM=16`` MoE plans.

    ``trellises`` may be a stacked uniform-width tensor ``[E, K/16, N/16, 16*bits]`` OR a sequence
    of ``E`` per-expert ``[K/16, N/16, 16*bits]`` tensors (allowing mixed ``K2=8`` & ``K2=12``).
    """
    if codebook != "mul1":
        raise ValueError(f"Only 'mul1' codebook is supported, got {codebook!r}")
    if tile_m is not None and int(tile_m) not in (16, 64):
        raise ValueError(f"tile_m must be None, 16, or 64, got {tile_m!r}")
    if x.ndim != 2:
        raise ValueError(f"x must be 2D [M, K], got shape {tuple(x.shape)}")

    if isinstance(trellises, torch.Tensor):
        if trellises.ndim != 4:
            raise ValueError(f"stacked trellises must be 4D [E, K/16, N/16, W], got {tuple(trellises.shape)}")
        trellis_list = [trellises[e].contiguous() for e in range(int(trellises.shape[0]))]
    else:
        trellis_list = [t.contiguous() for t in trellises]
    num_experts = len(trellis_list)
    if num_experts == 0:
        raise ValueError("trellises must contain at least one expert")

    k, n = trellis_kn_from_tensor(trellis_list[0], layout="stored")
    k2_list: List[int] = []
    for e_idx, tr in enumerate(trellis_list):
        ek, en = trellis_kn_from_tensor(tr, layout="stored")
        if ek != k or en != n:
            raise ValueError(f"expert {e_idx} shape ({ek}, {en}) != ({k}, {n})")
        k2_list.append(infer_k2_from_trellis(tr))

    if int(x.shape[1]) != k:
        raise ValueError(f"x width ({x.shape[1]}) != K ({k})")
    if suh.shape != (num_experts, k) or svh.shape != (num_experts, n):
        raise ValueError(f"suh {tuple(suh.shape)} / svh {tuple(svh.shape)} mismatch E={num_experts}, K={k}, N={n}")
    if bias is not None and bias.shape != (num_experts, n):
        raise ValueError(f"bias {tuple(bias.shape)} != ({num_experts}, {n})")

    if counts is not None:
        if len(counts) != num_experts:
            raise ValueError(f"counts length ({len(counts)}) != E ({num_experts})")
        total_p = sum(int(c) for c in counts)
        if total_p != int(x.shape[0]):
            raise ValueError(f"sum(counts) ({total_p}) != x.shape[0] ({x.shape[0]})")
        max_c = max((int(c) for c in counts), default=0)
        eff_tile_m = int(tile_m) if tile_m is not None else (16 if max_c <= 16 else 64)
        items_t = build_grouped_prefill_items(counts, tile_m=eff_tile_m, device=x.device)
        eids_list: List[int] = []
        for e_idx, c in enumerate(counts):
            eids_list.extend([e_idx] * int(c))
        expert_ids_t = torch.tensor(eids_list, dtype=torch.int32, device=x.device)
        members_t = None
        active_t = None
        eff_slots = 1
        out_rows = total_p
    else:
        if items is None:
            raise ValueError("must pass either counts or items")
        eff_tile_m = int(tile_m) if tile_m is not None else 64
        items_t = items.to(device=x.device, dtype=torch.int32).contiguous()
        members_t = (
            members.to(device=x.device, dtype=torch.int32).contiguous()
            if members is not None
            else None
        )
        active_t = (
            active_items.to(device=x.device, dtype=torch.int32).contiguous()
            if active_items is not None
            else None
        )
        eff_slots = max(1, int(slots))
        out_rows = int(x.shape[0]) * eff_slots
        if expert_ids is None:
            # Reconstruct per-pair expert IDs from items/members when not provided explicitly.
            eids = torch.full((out_rows,), -1, dtype=torch.int32, device="cpu")
            n_act = int(active_t[0].item()) if active_t is not None else int(items_t.shape[0])
            items_cpu = items_t[:n_act].detach().cpu().tolist()
            mems_cpu = members_t.detach().cpu().tolist() if members_t is not None else None
            for e_id, first, cnt in items_cpu:
                for r in range(cnt):
                    p_idx = mems_cpu[first + r] if mems_cpu is not None else (first + r)
                    if 0 <= p_idx < out_rows:
                        eids[p_idx] = e_id
            expert_ids_t = eids.to(device=x.device)
        else:
            expert_ids_t = expert_ids.reshape(-1).to(device=x.device, dtype=torch.int32).contiguous()
            out_rows = int(expert_ids_t.numel())

    target_dtype = out.dtype if out is not None else (out_dtype or x.dtype)
    y = (
        out
        if out is not None
        else torch.zeros((out_rows, n), dtype=target_dtype, device=x.device)
    )
    if out_rows == 0 or int(items_t.shape[0]) == 0:
        return y

    ext = _should_use_cuda_ext(x.device, use_cuda_ext, build_directory=build_directory)
    if (
        ext is not None
        and all(k2 in SUPPORTED_K2 for k2 in k2_list)
        and target_dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        suh_f16 = suh.to(device=x.device, dtype=torch.float16).contiguous()
        svh_f16 = svh.to(device=x.device, dtype=torch.float16).contiguous()
        bias_f16 = (
            bias.to(device=x.device, dtype=torch.float16).contiguous()
            if bias is not None
            else None
        )
        xh = torch.empty((out_rows, k), dtype=torch.bfloat16, device=x.device)
        ext.exl3_prefill_ws_rot_in_grouped(x.contiguous(), suh_f16, expert_ids_t, xh, eff_slots)

        cuda_trellises = [t.to(device=x.device).contiguous() for t in trellis_list]
        ptrs = torch.tensor([t.data_ptr() for t in cuda_trellises], dtype=torch.int64, device=x.device)
        k2_t = torch.tensor(k2_list, dtype=torch.int32, device=x.device)
        ext.exl3_prefill_ws_grouped_gemm(
            xh, ptrs, k2_t, svh_f16, bias_f16, items_t, active_t, members_t, y, num_experts, eff_tile_m
        )
        # Keep cuda_trellises alive across async kernel launch.
        _ = cuda_trellises
        return y

    # Exact PyTorch CPU/CUDA fallback matching per-expert exl3_dequant_linear.
    n_act = int(active_t[0].item()) if active_t is not None else int(items_t.shape[0])
    items_cpu = items_t[:n_act].detach().cpu().tolist()
    mems_cpu = members_t.detach().cpu().tolist() if members_t is not None else None

    # Cache dequantized weights per active expert for clean CPU performance.
    w_cache: Dict[int, torch.Tensor] = {}
    for e_id, first, cnt in items_cpu:
        if e_id < 0 or e_id >= num_experts or cnt <= 0:
            continue
        if e_id not in w_cache:
            stored = _as_stored_int16(trellis_list[e_id], "stored").to(device=x.device)
            w_cache[e_id] = exl3_dequant_linear(
                stored,
                suh[e_id].to(device=x.device),
                svh[e_id].to(device=x.device),
                dtype=torch.float32,
                codebook=codebook,
            )
        w_t = w_cache[e_id]
        b_f32 = bias[e_id].to(device=x.device, dtype=torch.float32) if bias is not None else None
        if mems_cpu is None:
            p_indices = list(range(first, first + cnt))
        else:
            p_indices = [mems_cpu[first + r] for r in range(cnt) if mems_cpu[first + r] >= 0]
        if not p_indices:
            continue
        src_rows = [p // eff_slots if eff_slots > 1 else p for p in p_indices]
        x_slice = x[src_rows].float()
        y_slice = F.linear(x_slice, w_t, b_f32).to(target_dtype)
        y[p_indices] = y_slice
    return y


__all__ = [
    "DEFAULT_TORCH_EXTENSIONS_DIR",
    "EXL3_HAD",
    "EXTENSION_NAME",
    "HAD_SCALE",
    "PREFILL_WS_BM16_TILE_CONFIG",
    "PREFILL_WS_MXFP8_TILE_CONFIG",
    "PREFILL_WS_TILE_CONFIG",
    "SUPPORTED_K2",
    "build_grouped_prefill_items",
    "build_grouped_prefill_plan_from_picks",
    "build_prefill_ws_extension",
    "exl3_prefill_ws_grouped_linear",
    "exl3_prefill_ws_has_mxfp8",
    "exl3_prefill_ws_linear",
    "exl3_prefill_ws_ref_kernel_math",
    "exl3_prefill_ws_rot_in",
    "exl3_prefill_ws_rot_in_mxfp8",
    "exl3_prefill_ws_unpack",
    "infer_k2_from_trellis",
    "is_prefill_ws_available",
    "prefill_ws_build_spec",
    "prefill_ws_sources",
    "trellis_from_strips",
    "trellis_kn_from_tensor",
    "trellis_strides_u32",
    "trellis_to_strips",
    "try_load_prebuilt_prefill_ws",
]
