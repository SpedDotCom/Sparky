"""Canonical unfused ``.safetensors`` adapter checkpoint I/O (engine-agnostic).

Supports native ``flash_loop`` schema v4 checkpoints and external schema v3 checkpoints
while preserving optional sidecar prefixes (e.g. ``dflash_bridges.*``) verbatim across
load/save round-trips.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .adapter import FlashLoopAdapter
from .config import ArchProfile, LoopConfig


SCHEMA_VERSION: int = 4
DEFAULT_ARCH_NAME: str = "generic"
DEFAULT_EXTRA_SIDECAR_PREFIXES: Tuple[str, ...] = ("dflash_bridges.",)


def _resolve_paths(path: Union[str, Path]) -> Tuple[Path, Path]:
    p = Path(path)
    if p.suffix != ".safetensors":
        p = p.with_suffix(".safetensors")
    return p, p.with_suffix(".json")


def _normalize_prefixes(prefixes: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not prefixes:
        return ()
    return tuple(str(p) for p in prefixes if p)


def _matches_any_prefix(key: str, prefixes: Tuple[str, ...]) -> bool:
    return bool(prefixes) and any(key.startswith(p) for p in prefixes)


def _infer_schema_version(hdr: Mapping[str, Any], sidecar: Mapping[str, Any]) -> int:
    for src in (hdr, sidecar):
        for field_name in ("schema_version", "version"):
            val = src.get(field_name)
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    fmt = str(hdr.get("format") or sidecar.get("format") or "").strip().lower()
    if fmt in ("alesha-v3", "alesha_v3"):
        return 3
    return 0


def _validate_finite(tensors: Mapping[str, torch.Tensor]) -> None:
    for key, val in tensors.items():
        if val.is_floating_point() and not bool(torch.isfinite(val).all().item()):
            raise ValueError(f"Non-finite values detected in adapter tensor {key!r}")


def save_adapter(
    adapter_or_state: Union[FlashLoopAdapter, Mapping[str, torch.Tensor]],
    path: Union[str, Path],
    *,
    config: Optional[LoopConfig] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
    dtype: Optional[torch.dtype] = None,
    check_finite: bool = True,
    extra_sidecar_tensors: Optional[Mapping[str, torch.Tensor]] = None,
) -> Path:
    """Save canonical unfused adapter weights to ``<path>.safetensors`` + ``<path>.json``.

    Embeds full ``LoopConfig`` JSON (including dynamic ``cfg.arch_name``) inside both
    the safetensors header metadata and a human-readable sidecar ``.json`` file.
    """
    preserved: Dict[str, torch.Tensor] = {}
    if isinstance(adapter_or_state, FlashLoopAdapter):
        cfg = adapter_or_state.cfg if config is None else config
        raw_state = adapter_or_state.state_dict()
        attached = getattr(adapter_or_state, "_extra_sidecar_tensors", None)
        if isinstance(attached, Mapping):
            preserved.update(attached)
    else:
        if config is None:
            raise ValueError("config must be provided when saving a raw state dict")
        cfg = config
        raw_state = dict(adapter_or_state)

    if extra_sidecar_tensors is not None:
        preserved.update(extra_sidecar_tensors)

    tensors: Dict[str, torch.Tensor] = {}
    for k, v in raw_state.items():
        t = v.detach().cpu()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        tensors[k] = t.contiguous()

    for k, v in preserved.items():
        if k in tensors:
            raise ValueError(f"Extra sidecar tensor key {k!r} collides with adapter state_dict key")
        tensors[k] = v.detach().cpu().contiguous()

    if check_finite:
        _validate_finite(tensors)

    sf_path, json_path = _resolve_paths(path)
    sf_path.parent.mkdir(parents=True, exist_ok=True)
    arch_name = str(cfg.arch_name or DEFAULT_ARCH_NAME)

    meta: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "version": SCHEMA_VERSION,
        "arch": arch_name,
        "geometry_id": cfg.geometry_id,
        "num_tensors": len(tensors),
        "num_params": sum(int(t.numel()) for t in tensors.values()),
        "loop_config": cfg.to_dict(),
    }
    if preserved:
        meta["num_adapter_tensors"] = len(raw_state)
        meta["extra_sidecar_keys"] = sorted(preserved.keys())
    if extra_meta:
        meta["extra"] = dict(extra_meta)

    header_meta = {
        "schema_version": str(SCHEMA_VERSION),
        "arch": arch_name,
        "geometry_id": str(cfg.geometry_id or "custom"),
        "loop_config_json": json.dumps(cfg.to_dict(), separators=(",", ":")),
    }
    if preserved:
        header_meta["extra_sidecar_count"] = str(len(preserved))
    if extra_meta:
        header_meta["extra_json"] = json.dumps(extra_meta, separators=(",", ":"))

    save_file(tensors, str(sf_path), metadata=header_meta)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return sf_path


def inspect_checkpoint(
    path: Union[str, Path],
    *,
    arch_profile: Optional[ArchProfile] = None,
    preserve_extra_prefixes: Optional[Sequence[str]] = DEFAULT_EXTRA_SIDECAR_PREFIXES,
) -> Dict[str, Any]:
    """Read checkpoint header metadata & tensor shapes without loading weights into RAM."""
    sf_path, json_path = _resolve_paths(path)
    if not sf_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {sf_path}")

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        hdr = dict(f.metadata() or {})
        keys = sorted(f.keys())
        shapes: Dict[str, Tuple[int, ...]] = {}
        dtypes: Dict[str, str] = {}
        total_params = 0
        for k in keys:
            sl = f.get_slice(k)
            sh = tuple(sl.get_shape())
            shapes[k] = sh
            dtypes[k] = str(sl.get_dtype())
            p = 1
            for dim in sh:
                p *= int(dim)
            total_params += p

    sidecar: Dict[str, Any] = {}
    if json_path.exists():
        with open(json_path, "r", encoding="utf-8") as f:
            sidecar = json.load(f)

    arch = str(hdr.get("arch") or sidecar.get("arch") or (arch_profile.arch_name if arch_profile else DEFAULT_ARCH_NAME))

    cfg: Optional[LoopConfig] = None
    if "loop_config_json" in hdr:
        raw_lc = json.loads(hdr["loop_config_json"])
        if "arch_name" not in raw_lc and arch:
            raw_lc["arch_name"] = arch
        cfg = LoopConfig.from_dict(raw_lc)
    elif "loop_config" in sidecar:
        cfg = LoopConfig.from_metadata(sidecar, arch_profile=arch_profile)
    elif "core_start" in sidecar and "core_end" in sidecar:
        cfg = LoopConfig.from_metadata(sidecar, arch_profile=arch_profile)

    if cfg is not None and not hdr.get("arch") and not sidecar.get("arch"):
        arch = cfg.arch_name

    schema_version = _infer_schema_version(hdr, sidecar)
    fmt = str(
        hdr.get("format")
        or sidecar.get("format")
        or ("alesha-v3" if schema_version == 3 else f"flash_loop-v{schema_version}")
    )
    prefixes = _normalize_prefixes(preserve_extra_prefixes)
    extra_keys = [k for k in keys if _matches_any_prefix(k, prefixes)]

    return {
        "path": str(sf_path),
        "byte_size": sf_path.stat().st_size,
        "schema_version": schema_version,
        "format": fmt,
        "arch": arch,
        "geometry_id": hdr.get("geometry_id", sidecar.get("geometry_id", cfg.geometry_id if cfg else None)),
        "num_tensors": len(keys),
        "num_adapter_tensors": len(keys) - len(extra_keys),
        "extra_sidecar_keys": extra_keys,
        "num_params": total_params,
        "config": cfg,
        "shapes": shapes,
        "dtypes": dtypes,
        "header_metadata": hdr,
        "sidecar_metadata": sidecar,
    }


def load_adapter(
    path: Union[str, Path],
    *,
    adapter: Optional[FlashLoopAdapter] = None,
    expected_arch: Optional[str] = None,
    arch_profile: Optional[ArchProfile] = None,
    strict: bool = True,
    device: Union[str, torch.device] = "cpu",
    check_finite: bool = True,
    config_overrides: Optional[Dict[str, Any]] = None,
    preserve_extra_prefixes: Optional[Sequence[str]] = DEFAULT_EXTRA_SIDECAR_PREFIXES,
) -> Tuple[LoopConfig, Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load canonical ``.safetensors`` adapter checkpoint, validating schema, arch, shapes, and finiteness.

    Accepts any model architecture dynamically (via ``cfg.arch_name``). Validates arch compatibility
    when ``expected_arch`` is provided or when both checkpoint and target ``adapter.cfg.arch_name``
    specify explicit non-generic architectures.
    """
    sf_path, json_path = _resolve_paths(path)
    if not sf_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {sf_path}")

    prefixes = _normalize_prefixes(preserve_extra_prefixes)
    info = inspect_checkpoint(sf_path, arch_profile=arch_profile, preserve_extra_prefixes=prefixes)
    arch = str(info["arch"] or "").strip()
    if not arch:
        raise ValueError(f"Checkpoint {sf_path} has empty arch metadata")
    if expected_arch is not None and arch != expected_arch:
        raise ValueError(f"Unsupported adapter arch {arch!r}; expected {expected_arch!r}")
    if (
        adapter is not None
        and expected_arch is None
        and arch not in (DEFAULT_ARCH_NAME, "runtime")
        and adapter.cfg.arch_name not in (DEFAULT_ARCH_NAME, "runtime")
        and arch != adapter.cfg.arch_name
    ):
        raise ValueError(
            f"Adapter arch mismatch: checkpoint has {arch!r}, target adapter has {adapter.cfg.arch_name!r}"
        )

    cfg: Optional[LoopConfig] = info["config"]
    if cfg is None:
        if adapter is not None:
            cfg = adapter.cfg
        else:
            raise ValueError(f"No LoopConfig metadata found in {sf_path} or {json_path}")
    if config_overrides:
        cfg = cfg.with_overrides(**config_overrides)

    tensors = load_file(str(sf_path), device=str(device))
    if check_finite:
        _validate_finite(tensors)

    if adapter is not None:
        expected = adapter.state_dict()
        preserved_extra: Dict[str, torch.Tensor] = {}
        adapter_tensors: Dict[str, torch.Tensor] = {}
        for k, v in tensors.items():
            if k not in expected and _matches_any_prefix(k, prefixes):
                preserved_extra[k] = v.detach().clone()
            else:
                adapter_tensors[k] = v

        missing = sorted(set(expected.keys()) - set(adapter_tensors.keys()))
        unexpected = sorted(set(adapter_tensors.keys()) - set(expected.keys()))
        if strict and (missing or unexpected):
            raise ValueError(
                f"Adapter key mismatch: missing={missing[:5]} (n={len(missing)}), "
                f"unexpected={unexpected[:5]} (n={len(unexpected)})"
            )
        casted: Dict[str, torch.Tensor] = {}
        for k, cur_t in expected.items():
            if k not in adapter_tensors:
                continue
            v = adapter_tensors[k]
            if tuple(v.shape) != tuple(cur_t.shape):
                raise ValueError(
                    f"Adapter shape mismatch for {k!r}: ckpt={tuple(v.shape)} vs model={tuple(cur_t.shape)}"
                )
            casted[k] = v.to(device=cur_t.device, dtype=cur_t.dtype)
        adapter.load_state_dict(casted, strict=strict)
        adapter._extra_sidecar_tensors = preserved_extra
        info["preserved_extra_keys"] = sorted(preserved_extra.keys())
        info["num_loaded_adapter_tensors"] = len(casted)
    else:
        info["preserved_extra_keys"] = sorted(
            k for k in tensors.keys() if _matches_any_prefix(k, prefixes)
        )

    return cfg, tensors, info
