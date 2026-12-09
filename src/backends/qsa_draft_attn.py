"""Dynamic terminal/penultimate full-attention QSA-guided long-context MTP draft attention.

Model-agnostic QSA-guided draft attention adapted to SparkFold's ``AttnScratch`` / Triton
chunked-attention contract:

- During target verification at ``guide_layer`` (dynamically resolved via
  ``resolve_guide_layer(model_cfg)`` to the penultimate full-attention layer, or overridden
  via ``TF_QSA_GUIDE_LAYER``), ``attn_mod.qsa_select`` populates ``scratch.ids``, ``scratch.nk``,
  and ``scratch.sparse``. We stash the accepted verify row's selected distant key indices into
  per-sequence ``QSAGuideState`` (either directly via ``stash_verify_selection`` or in two
  CUDA-graph-safe stages via ``capture_verify_window`` + ``finalize_verify_window``).
- On subsequent MTP draft steps (``mtp=True``, ``not prefill``, no vision rows,
  ``host_pos > min_context``), ``apply_guided_draft_attention`` populates
  ``scratch.ids[:rows]``, ``scratch.nk[:rows]``, and ``scratch.sparse[:rows]``
  directly from the stashed distant keys plus the full recent local window, letting
  ``forward.attn_block`` (and ``attn_multi.layer``) skip the O(context) QSA block scoring
  & selection over up to 64K pooled blocks.
- Supports both:
  1. Drop-in ``AttnScratch``-compatible mode (default: ``distant_width=1536``,
     ``local_window=512``, ``strict_scratch_cap=True``), guaranteeing
     ``nk <= (budget // ratio + 1) * ratio - 1`` (2051 for stock
     ``budget=2048, ratio=4``) so zero scratch reallocation is required and
     captured CUDA graph shapes remain unchanged.
  2. Wide mode (``distant_width=2048, local_window=14336``) when paired with an expanded
     ``AttnScratch`` budget (e.g. ``budget=16384``) or ``strict_scratch_cap=False``.
- Strictly opt-in (``TF_MTP_QSA_GUIDE=1``) so stock ``T=1`` behavior is
  untouched, and exact-verification safe: guiding only the draft head's KV
  selection never alters the target model's output distribution.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Mapping, Optional, Sequence

import torch

CHUNK = 512
MAX_TARGET_QSA_WIDTH = 2048
DEFAULT_DISTANT_WIDTH = 1536
DEFAULT_LOCAL_WINDOW = 512
DEFAULT_MIN_CONTEXT = 65536
WIDE_DISTANT_WIDTH = 2048
WIDE_LOCAL_WINDOW = 14336

_INT32_SENTINEL = (1 << 31) - 1
_FULL_ATTN_TYPES = frozenset({"full_attention", "attention", "global_attention"})

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"", "0", "false", "no", "off"})


def _parse_bool(raw: str | None, default: bool, name: str) -> bool:
    if raw is None:
        return default
    norm = raw.strip().lower()
    if norm in _TRUE_STRINGS:
        return True
    if norm in _FALSE_STRINGS:
        return False
    raise ValueError(f"{name} must be a boolean flag (0/1/true/false/on/off); got {raw!r}")


def _parse_int(raw: str | None, default: int, name: str) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer; got {raw!r}") from exc


def _parse_optional_int(raw: str | None, default: Optional[int], name: str) -> Optional[int]:
    if raw is None or not raw.strip() or raw.strip().lower() in ("auto", "none"):
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer or 'auto'; got {raw!r}") from exc


def resolve_guide_layer(
    model_cfg_or_layer_types: Any,
    *,
    penultimate: bool = True,
) -> int:
    """Dynamically resolve the guide full-attention layer index for any model architecture.

    Selects the penultimate full-attention layer (or terminal full-attention layer when
    ``penultimate=False`` or only one full-attention layer exists) from ``layer_types``,
    a HuggingFace ``config.json`` dict, ``ArchProfile`` / ``LoopConfig``, or live engine config.
    """
    if model_cfg_or_layer_types is None:
        raise ValueError("resolve_guide_layer requires layer_types or a model config object")

    lt: Optional[Sequence[str]] = None
    n_layers: Optional[int] = None

    if isinstance(model_cfg_or_layer_types, Mapping):
        t = model_cfg_or_layer_types.get("text_config") or model_cfg_or_layer_types
        lt = t.get("layer_types")
        if "num_hidden_layers" in t:
            n_layers = int(t["num_hidden_layers"])
        elif "layers" in t:
            n_layers = int(t["layers"])
    elif isinstance(model_cfg_or_layer_types, (list, tuple)):
        lt = model_cfg_or_layer_types
        n_layers = len(lt)
    else:
        lt = getattr(model_cfg_or_layer_types, "layer_types", None)
        for attr in ("num_hidden_layers", "layers"):
            val = getattr(model_cfg_or_layer_types, attr, None)
            if val is not None:
                n_layers = int(val)
                break

    if lt is not None:
        full_indices = [i for i, kind in enumerate(lt) if str(kind).strip().lower() in _FULL_ATTN_TYPES]
        if full_indices:
            if penultimate and len(full_indices) >= 2:
                return int(full_indices[-2])
            return int(full_indices[-1])
        if n_layers is None:
            n_layers = len(lt)

    if n_layers is None or n_layers <= 0:
        raise ValueError(f"Could not determine layer count or full-attention layers from {type(model_cfg_or_layer_types).__name__}")
    return max(0, n_layers - 2) if (penultimate and n_layers >= 2) else (n_layers - 1)


@dataclass(frozen=True)
class QSAGuideConfig:
    """Configuration for dynamically resolved QSA-guided MTP draft attention.

    Environment variables:
      - ``TF_MTP_QSA_GUIDE``: enable guided draft attention (default ``0`` / off)
      - ``TF_QSA_GUIDE_LAYER``: explicit target full-attention layer index, or ``auto``/unset
        to dynamically resolve via ``resolve_guide_layer(model_cfg)``
      - ``TF_MTP_QSA_GUIDE_WIDTH``: distant key budget (default ``1536``, range ``1..2048``)
      - ``TF_MTP_QSA_GUIDE_LOCAL``: recent local window size (default ``512``, ``>= 0``)
      - ``TF_MTP_QSA_GUIDE_MIN_CONTEXT``: minimum context before activating (default ``65536``)
      - ``TF_MTP_QSA_GUIDE_STRICT_CAP``: enforce ``AttnScratch`` max-key cap (default ``1``)
    """

    enabled: bool = False
    guide_layer: Optional[int] = None
    distant_width: int = DEFAULT_DISTANT_WIDTH
    local_window: int = DEFAULT_LOCAL_WINDOW
    min_context: int = DEFAULT_MIN_CONTEXT
    strict_scratch_cap: bool = True

    def __post_init__(self) -> None:
        if self.guide_layer is not None and (isinstance(self.guide_layer, bool) or self.guide_layer < 0):
            raise ValueError(f"TF_QSA_GUIDE_LAYER must be a non-negative integer or None; got {self.guide_layer!r}")
        if isinstance(self.distant_width, bool) or not (1 <= self.distant_width <= MAX_TARGET_QSA_WIDTH):
            raise ValueError(
                f"TF_MTP_QSA_GUIDE_WIDTH must be in [1, {MAX_TARGET_QSA_WIDTH}] "
                f"(the target sparse-attention selection width); got {self.distant_width!r}"
            )
        if isinstance(self.local_window, bool) or self.local_window < 0:
            raise ValueError(f"TF_MTP_QSA_GUIDE_LOCAL must be >= 0; got {self.local_window!r}")
        if isinstance(self.min_context, bool) or self.min_context < 0:
            raise ValueError(f"TF_MTP_QSA_GUIDE_MIN_CONTEXT must be >= 0; got {self.min_context!r}")

    def resolved_guide_layer(
        self,
        model_cfg: Any = None,
        *,
        layer_types: Optional[Sequence[str]] = None,
    ) -> Optional[int]:
        """Return explicit ``guide_layer`` or dynamically resolve from ``layer_types`` / ``model_cfg``."""
        if self.guide_layer is not None:
            return int(self.guide_layer)
        src = layer_types if layer_types is not None else model_cfg
        if src is None:
            return None
        return resolve_guide_layer(src)

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        model_cfg: Any = None,
        layer_types: Optional[Sequence[str]] = None,
    ) -> "QSAGuideConfig":
        """Build configuration from environment variables (defaults disabled)."""
        source = os.environ if env is None else env
        explicit_layer = _parse_optional_int(source.get("TF_QSA_GUIDE_LAYER"), None, "TF_QSA_GUIDE_LAYER")
        if explicit_layer is None and (layer_types is not None or model_cfg is not None):
            explicit_layer = resolve_guide_layer(layer_types if layer_types is not None else model_cfg)
        return cls(
            enabled=_parse_bool(source.get("TF_MTP_QSA_GUIDE"), False, "TF_MTP_QSA_GUIDE"),
            guide_layer=explicit_layer,
            distant_width=_parse_int(
                source.get("TF_MTP_QSA_GUIDE_WIDTH"), DEFAULT_DISTANT_WIDTH, "TF_MTP_QSA_GUIDE_WIDTH"
            ),
            local_window=_parse_int(
                source.get("TF_MTP_QSA_GUIDE_LOCAL"), DEFAULT_LOCAL_WINDOW, "TF_MTP_QSA_GUIDE_LOCAL"
            ),
            min_context=_parse_int(
                source.get("TF_MTP_QSA_GUIDE_MIN_CONTEXT"), DEFAULT_MIN_CONTEXT, "TF_MTP_QSA_GUIDE_MIN_CONTEXT"
            ),
            strict_scratch_cap=_parse_bool(
                source.get("TF_MTP_QSA_GUIDE_STRICT_CAP"), True, "TF_MTP_QSA_GUIDE_STRICT_CAP"
            ),
        )

    @classmethod
    def wide_mode(
        cls,
        *,
        enabled: bool = True,
        guide_layer: Optional[int] = None,
        model_cfg: Any = None,
        distant_width: int = WIDE_DISTANT_WIDTH,
        local_window: int = WIDE_LOCAL_WINDOW,
        min_context: int = DEFAULT_MIN_CONTEXT,
        strict_scratch_cap: bool = True,
    ) -> "QSAGuideConfig":
        """Wide draft window preset (2048 distant + 14336 local)."""
        gl = guide_layer if guide_layer is not None else (resolve_guide_layer(model_cfg) if model_cfg is not None else None)
        return cls(
            enabled=enabled,
            guide_layer=gl,
            distant_width=distant_width,
            local_window=local_window,
            min_context=min_context,
            strict_scratch_cap=strict_scratch_cap,
        )

    def effective_widths(self, max_keys: int) -> tuple[int, int]:
        """Compute ``(eff_distant, eff_local)`` fitting ``max_keys`` while preserving ``local_window``."""
        if max_keys <= 0:
            return 0, 0
        eff_local = min(self.local_window, max_keys)
        eff_distant = min(self.distant_width, max_keys - eff_local)
        return eff_distant, eff_local


@dataclass
class QSAGuideState:
    """Per-sequence stashed QSA key selection state attached to ``State``."""

    guide_ids: Optional[torch.Tensor] = None
    guide_len: int = 0
    captured_pos: int = 0
    layer_id: int = -1
    hits: int = 0
    misses: int = 0

    # Optional static staging buffers for zero-sync / CUDA-graph-capturable verify capture.
    _window_ids: Optional[torch.Tensor] = field(default=None, repr=False)
    _window_nk: Optional[torch.Tensor] = field(default=None, repr=False)
    _window_sparse: Optional[torch.Tensor] = field(default=None, repr=False)
    _window_rows: int = field(default=0, repr=False)
    _window_layer_id: int = field(default=-1, repr=False)

    def reset(self, *, keep_storage: bool = False) -> None:
        """Clear stashed selection and counters (``keep_storage=True`` preserves tensor addresses for graphs)."""
        if keep_storage and self.guide_ids is not None:
            self.guide_ids.zero_()
        else:
            self.guide_ids = None
        if keep_storage and self._window_ids is not None:
            self._window_ids.zero_()
            if self._window_nk is not None:
                self._window_nk.zero_()
            if self._window_sparse is not None:
                self._window_sparse.zero_()
        else:
            self._window_ids = None
            self._window_nk = None
            self._window_sparse = None
        self._window_rows = 0
        self._window_layer_id = -1
        self.guide_len = 0
        self.captured_pos = 0
        self.layer_id = -1
        self.hits = 0
        self.misses = 0

    def clone(self) -> "QSAGuideState":
        """Return an independent deep copy of this guide state."""
        return QSAGuideState(
            guide_ids=None if self.guide_ids is None else self.guide_ids.clone(),
            guide_len=int(self.guide_len),
            captured_pos=int(self.captured_pos),
            layer_id=int(self.layer_id),
            hits=int(self.hits),
            misses=int(self.misses),
            _window_ids=None if self._window_ids is None else self._window_ids.clone(),
            _window_nk=None if self._window_nk is None else self._window_nk.clone(),
            _window_sparse=None if self._window_sparse is None else self._window_sparse.clone(),
            _window_rows=int(self._window_rows),
            _window_layer_id=int(self._window_layer_id),
        )

    def copy_from(self, other: "QSAGuideState") -> None:
        """Copy another state into this one, reusing matching-shape storage in place."""
        def _copy_opt(dst: Optional[torch.Tensor], src: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if src is None:
                if dst is not None:
                    dst.zero_()
                return dst
            if dst is not None and dst.shape == src.shape and dst.dtype == src.dtype and dst.device == src.device:
                dst.copy_(src)
                return dst
            return src.clone()

        self.guide_ids = _copy_opt(self.guide_ids, other.guide_ids)
        self._window_ids = _copy_opt(self._window_ids, other._window_ids)
        self._window_nk = _copy_opt(self._window_nk, other._window_nk)
        self._window_sparse = _copy_opt(self._window_sparse, other._window_sparse)
        self.guide_len = int(other.guide_len)
        self.captured_pos = int(other.captured_pos)
        self.layer_id = int(other.layer_id)
        self.hits = int(other.hits)
        self.misses = int(other.misses)
        self._window_rows = int(other._window_rows)
        self._window_layer_id = int(other._window_layer_id)

    def is_valid(self, host_pos: int, min_context: int) -> bool:
        """Return whether a valid stashed guide exists and ``host_pos`` is past ``min_context``."""
        return (
            self.guide_ids is not None
            and self.guide_ids.numel() > 0
            and self.guide_len > 0
            and self.captured_pos > min_context
            and host_pos > min_context
        )


def scratch_max_keys(scratch: Any, *, strict: bool = True) -> int:
    """Maximum keys per row that SparkFold's ``_chunks`` / ``_merge`` kernels safely read from ``scratch``."""
    idw = int(scratch.ids.shape[1])
    if not strict:
        return idw
    cap = idw
    budget = getattr(scratch, "budget", None)
    ratio = getattr(scratch, "ratio", None)
    if budget is not None and ratio is not None and int(ratio) > 0:
        cap = min(cap, (int(budget) // int(ratio) + 1) * int(ratio) - 1)
    nch = getattr(scratch, "nch", None)
    if nch is not None:
        cap = min(cap, int(nch) * CHUNK)
    return max(0, cap)


def slice_scratch(scratch: Any, a0: int, a1: int | None = None) -> SimpleNamespace:
    """Row-slice view of an ``AttnScratch`` (mirrors ``attn_multi._rows_from``)."""
    sl = slice(a0, a1)
    return SimpleNamespace(
        ids=scratch.ids[sl],
        nk=scratch.nk[sl],
        sparse=scratch.sparse[sl],
        idw=int(getattr(scratch, "idw", scratch.ids.shape[1])),
        budget=getattr(scratch, "budget", None),
        ratio=getattr(scratch, "ratio", None),
        nch=getattr(scratch, "nch", None),
        qsa=getattr(scratch, "qsa", True),
    )


def should_stash(
    cfg: QSAGuideConfig,
    layer_idx: int,
    *,
    prefill: bool,
    mtp: bool,
    has_images: bool,
    context_len: int,
    model_cfg: Any = None,
    layer_types: Optional[Sequence[str]] = None,
) -> bool:
    """Return True iff target verify at ``layer_idx`` should stash its QSA key selection."""
    target_layer = cfg.resolved_guide_layer(model_cfg, layer_types=layer_types)
    if target_layer is None:
        return False
    return (
        cfg.enabled
        and not prefill
        and not mtp
        and not has_images
        and layer_idx == target_layer
        and context_len > cfg.min_context
    )


def should_guide(
    cfg: QSAGuideConfig,
    guide_state: QSAGuideState,
    *,
    prefill: bool,
    mtp: bool,
    has_images: bool,
    host_pos: int,
) -> bool:
    """Return True iff an MTP draft attention step should use the stashed QSA guide."""
    return (
        cfg.enabled
        and not prefill
        and mtp
        and not has_images
        and guide_state.is_valid(host_pos, cfg.min_context)
    )


def _resolve_verify_row(
    scratch_rows: int,
    *,
    row_idx: int | None,
    accepted_count: int | None,
    rows: int | None,
) -> int | None:
    active_rows = scratch_rows if rows is None else min(int(rows), scratch_rows)
    if active_rows <= 0:
        return None
    if row_idx is None:
        if accepted_count is not None:
            if accepted_count <= 0:
                return None
            return min(int(accepted_count) - 1, active_rows - 1)
        return active_rows - 1
    r = int(row_idx)
    if r < 0:
        r += active_rows
    if not (0 <= r < active_rows):
        raise IndexError(f"verify row_idx={row_idx} out of range for active_rows={active_rows}")
    return r


def stash_verify_selection(
    guide_state: QSAGuideState,
    scratch: Any,
    *,
    row_idx: int | None = None,
    context_len: int,
    layer_idx: int,
    cfg: QSAGuideConfig,
    rows: int | None = None,
    accepted_count: int | None = None,
    prefill: bool = False,
    mtp: bool = False,
    has_images: bool = False,
    model_cfg: Any = None,
    layer_types: Optional[Sequence[str]] = None,
) -> bool:
    """Copy the selected verify row's QSA key indices from ``scratch`` into ``guide_state``.

    Does not mutate ``scratch``. Handles both 1-row and multi-row verify windows:
    pass either ``row_idx`` directly, ``accepted_count`` (selecting
    ``min(accepted_count - 1, active_rows - 1)``), or leave both ``None`` to
    select the latest verify row (``active_rows - 1``).

    Returns ``True`` when a valid sparse selection was stashed, ``False`` if
    skipped by a guard or if the selected verify row was dense / empty.
    """
    if not should_stash(
        cfg,
        layer_idx,
        prefill=prefill,
        mtp=mtp,
        has_images=has_images,
        context_len=context_len,
        model_cfg=model_cfg,
        layer_types=layer_types,
    ):
        return False

    scratch_rows = int(scratch.ids.shape[0])
    r = _resolve_verify_row(scratch_rows, row_idx=row_idx, accepted_count=accepted_count, rows=rows)
    if r is None:
        guide_state.guide_len = 0
        return False

    is_sparse = int(scratch.sparse[r].item())
    nk_r = int(scratch.nk[r].item())
    idw = int(scratch.ids.shape[1])
    copy_len = min(nk_r, idw)
    if is_sparse == 0 or copy_len <= 0:
        # Selected verify row ran dense (ids were not populated) or empty: invalidate guide.
        guide_state.guide_len = 0
        return False

    src_row = scratch.ids[r, :copy_len]
    dev = src_row.device
    if (
        guide_state.guide_ids is None
        or guide_state.guide_ids.device != dev
        or guide_state.guide_ids.dtype != torch.int32
        or guide_state.guide_ids.shape[0] < idw
    ):
        guide_state.guide_ids = torch.zeros((idw,), dtype=torch.int32, device=dev)

    guide_state.guide_ids[:copy_len].copy_(src_row.to(torch.int32))
    if copy_len < guide_state.guide_ids.shape[0]:
        guide_state.guide_ids[copy_len:].zero_()
    guide_state.guide_len = copy_len
    guide_state.captured_pos = int(context_len)
    guide_state.layer_id = int(layer_idx)
    return True


def capture_verify_window(
    guide_state: QSAGuideState,
    scratch: Any,
    *,
    rows: int,
    layer_idx: int,
    cfg: QSAGuideConfig,
    context_len: int | None = None,
    prefill: bool = False,
    mtp: bool = False,
    has_images: bool = False,
    model_cfg: Any = None,
    layer_types: Optional[Sequence[str]] = None,
) -> bool:
    """Zero-sync, CUDA-graph-capturable stage-1 stash of all verify rows at ``guide_layer``.

    Copies ``scratch.ids[:rows]``, ``scratch.nk[:rows]``, and ``scratch.sparse[:rows]``
    into static buffers on ``guide_state`` without any host-device sync. Follow
    up with ``finalize_verify_window(guide_state, accepted_count=keep, ...)`` in
    ``forward.commit`` once sampling determines the exact accepted verify row.
    """
    target_layer = cfg.resolved_guide_layer(model_cfg, layer_types=layer_types)
    if not cfg.enabled or prefill or mtp or has_images or target_layer is None or layer_idx != target_layer:
        return False
    if context_len is not None and context_len <= cfg.min_context:
        return False
    rows = int(rows)
    max_rows, idw = int(scratch.ids.shape[0]), int(scratch.ids.shape[1])
    if rows <= 0 or rows > max_rows:
        return False

    dev = scratch.ids.device
    if (
        guide_state._window_ids is None
        or guide_state._window_ids.shape[0] < max_rows
        or guide_state._window_ids.shape[1] != idw
        or guide_state._window_ids.device != dev
        or guide_state._window_ids.dtype != torch.int32
    ):
        guide_state._window_ids = torch.zeros((max_rows, idw), dtype=torch.int32, device=dev)
        guide_state._window_nk = torch.zeros((max_rows,), dtype=torch.int32, device=dev)
        guide_state._window_sparse = torch.zeros((max_rows,), dtype=torch.int32, device=dev)

    guide_state._window_ids[:rows].copy_(scratch.ids[:rows])
    guide_state._window_nk[:rows].copy_(scratch.nk[:rows])
    guide_state._window_sparse[:rows].copy_(scratch.sparse[:rows])
    guide_state._window_rows = rows
    guide_state._window_layer_id = int(layer_idx)
    return True


def finalize_verify_window(
    guide_state: QSAGuideState,
    *,
    accepted_count: int,
    context_len: int,
    cfg: QSAGuideConfig,
    has_images: bool = False,
) -> bool:
    """Stage-2 commit after verification: promote the accepted row from the captured window."""
    if (
        guide_state._window_ids is None
        or guide_state._window_nk is None
        or guide_state._window_sparse is None
        or guide_state._window_rows <= 0
    ):
        return False
    view = SimpleNamespace(
        ids=guide_state._window_ids,
        nk=guide_state._window_nk,
        sparse=guide_state._window_sparse,
    )
    return stash_verify_selection(
        guide_state,
        view,
        accepted_count=accepted_count,
        rows=guide_state._window_rows,
        context_len=context_len,
        layer_idx=guide_state._window_layer_id,
        cfg=cfg,
        prefill=False,
        mtp=False,
        has_images=has_images,
    )


def build_guided_key_indices(
    guide_ids: torch.Tensor,
    guide_len: int,
    *,
    pos0: int,
    rows: int,
    max_keys: int,
    distant_width: int,
    local_window: int,
    idw: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build strictly causal, deduplicated, strictly ascending guided KV key lists.

    Pure-tensor, zero-host-sync implementation suitable for both CPU tests and
    CUDA runtime staging.

    For each row ``r in [0, rows)`` with causal upper bound ``end_r = pos0 + r + 1``:
    - Preserves the full recent local window ``[recent_start_r, end_r)`` where
      ``recent_len_r = min(local_window, max_keys, end_r)`` and
      ``recent_start_r = end_r - recent_len_r``.
    - Filters ``guide_ids[:guide_len]`` to unique, valid distant keys satisfying
      ``0 <= k < recent_start_r``, caps the count at
      ``min(distant_width, max_keys - recent_len_r)``, sorts ascending, and
      concatenates the recent local window.

    Returns ``(ids [rows, out_width], nk [rows], sparse [rows])`` as int32 tensors,
    where ``out_width = max_keys if idw is None else idw``.
    """
    pos0 = int(pos0)
    rows = int(rows)
    max_keys = int(max_keys)
    distant_width = int(distant_width)
    local_window = int(local_window)
    out_width = max_keys if idw is None else int(idw)

    if pos0 < 0:
        raise ValueError(f"pos0 must be >= 0; got {pos0}")
    if rows < 0:
        raise ValueError(f"rows must be >= 0; got {rows}")
    if max_keys <= 0:
        raise ValueError(f"max_keys must be > 0; got {max_keys}")
    if distant_width < 0:
        raise ValueError(f"distant_width must be >= 0; got {distant_width}")
    if local_window < 0:
        raise ValueError(f"local_window must be >= 0; got {local_window}")
    if out_width < max_keys:
        raise ValueError(f"idw ({out_width}) must be >= max_keys ({max_keys})")
    if pos0 + rows >= _INT32_SENTINEL:
        raise ValueError(f"context position {pos0 + rows} exceeds int32 sentinel capacity")

    dev = guide_ids.device
    if rows == 0:
        return (
            torch.zeros((0, out_width), dtype=torch.int32, device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
            torch.zeros((0,), dtype=torch.int32, device=dev),
        )

    eff_local_cap = min(local_window, max_keys)
    r_idx = torch.arange(rows, dtype=torch.int32, device=dev)
    ends_t = pos0 + 1 + r_idx
    recent_lens_t = torch.clamp(ends_t, max=eff_local_cap)
    recent_starts_t = ends_t - recent_lens_t
    eff_distants_t = torch.clamp(max_keys - recent_lens_t, max=distant_width)

    max_recent = min(eff_local_cap, pos0 + rows)
    min_recent = min(eff_local_cap, pos0 + 1)
    max_eff_distant = min(distant_width, max_keys - min_recent)
    need_trash = max_recent > 0 and min_recent < max_recent

    buf = torch.zeros((rows, out_width + (1 if need_trash else 0)), dtype=torch.int32, device=dev)

    flat_guide = guide_ids.reshape(-1)
    eff_guide_len = min(max(0, int(guide_len)), int(flat_guide.numel()))

    if eff_guide_len > 0 and max_eff_distant > 0:
        raw = flat_guide[:eff_guide_len].to(torch.int32)
        # Fixed-shape deduplication preserving first-occurrence priority (zero sync).
        sorted_val, orig_idx = torch.sort(raw, stable=True)
        first_in_sorted = torch.ones((eff_guide_len,), dtype=torch.bool, device=dev)
        if eff_guide_len > 1:
            first_in_sorted[1:] = sorted_val[1:] != sorted_val[:-1]
        is_first = torch.zeros((eff_guide_len,), dtype=torch.bool, device=dev)
        is_first.scatter_(0, orig_idx, first_in_sorted)

        raw_2d = raw.unsqueeze(0)
        row_valid = is_first.unsqueeze(0) & (raw_2d >= 0) & (raw_2d < recent_starts_t.unsqueeze(1))
        rank = torch.cumsum(row_valid.to(torch.int32), dim=1)
        keep_mask = row_valid & (rank <= eff_distants_t.unsqueeze(1))
        n_dist = keep_mask.sum(dim=1, dtype=torch.int32)

        sentinel = torch.full((1, 1), _INT32_SENTINEL, dtype=torch.int32, device=dev)
        masked = torch.where(keep_mask, raw_2d.expand(rows, eff_guide_len), sentinel)
        dist_sorted, _ = torch.sort(masked, dim=1)

        dist_cols = min(eff_guide_len, max_eff_distant)
        c_idx = torch.arange(dist_cols, dtype=torch.int32, device=dev).unsqueeze(0)
        d_mask = c_idx < n_dist.unsqueeze(1)
        buf[:, :dist_cols] = torch.where(d_mask, dist_sorted[:, :dist_cols], 0)
    else:
        n_dist = torch.zeros((rows,), dtype=torch.int32, device=dev)

    if max_recent > 0:
        j = torch.arange(max_recent, dtype=torch.int32, device=dev).unsqueeze(0)
        rec_vals = recent_starts_t.unsqueeze(1) + j
        if need_trash:
            rec_valid = j < recent_lens_t.unsqueeze(1)
            dst = torch.where(rec_valid, (n_dist.unsqueeze(1) + j).to(torch.long), out_width)
        else:
            dst = (n_dist.unsqueeze(1) + j).to(torch.long)
        buf.scatter_(1, dst, rec_vals)

    ids = buf[:, :out_width].contiguous() if need_trash else buf
    nk = n_dist + recent_lens_t
    sparse = (nk > 0).to(torch.int32)
    return ids, nk, sparse


def apply_guided_draft_attention(
    guide_state: QSAGuideState,
    scratch: Any,
    *,
    pos0: int,
    rows: int,
    has_images: bool,
    cfg: QSAGuideConfig,
    prefill: bool = False,
    mtp: bool = True,
) -> bool:
    """Populate ``scratch.ids/nk/sparse[:rows]`` in place from stashed Layer-43 keys.

    Returns ``True`` when guidance succeeded (caller skips ``attn_mod.qsa_rows`` /
    ``attn_mod.qsa_select``), or ``False`` to fall back seamlessly to normal QSA.
    """
    if not cfg.enabled or prefill or not mtp:
        return False
    if rows <= 0 or has_images or not getattr(scratch, "qsa", True):
        guide_state.misses += 1
        return False
    if not guide_state.is_valid(pos0, cfg.min_context):
        guide_state.misses += 1
        return False

    scratch_rows, idw = int(scratch.ids.shape[0]), int(scratch.ids.shape[1])
    if rows > scratch_rows:
        raise ValueError(f"rows ({rows}) exceeds scratch capacity ({scratch_rows})")

    max_keys = scratch_max_keys(scratch, strict=cfg.strict_scratch_cap)
    eff_distant, eff_local = cfg.effective_widths(max_keys)
    if max_keys <= 0 or (eff_distant == 0 and eff_local == 0):
        guide_state.misses += 1
        return False

    assert guide_state.guide_ids is not None
    guide_ids = guide_state.guide_ids
    if guide_ids.device != scratch.ids.device:
        guide_ids = guide_ids.to(scratch.ids.device, non_blocking=True)

    ids, nk, sparse = build_guided_key_indices(
        guide_ids,
        guide_state.guide_len,
        pos0=pos0,
        rows=rows,
        max_keys=max_keys,
        distant_width=eff_distant,
        local_window=eff_local,
        idw=idw,
    )

    # Guard the degenerate local_window==0 case where all stashed keys were filtered out.
    if eff_local == 0 and bool((nk == 0).any().item()):
        guide_state.misses += 1
        return False

    scratch.ids[:rows].copy_(ids)
    scratch.nk[:rows].copy_(nk)
    scratch.sparse[:rows].copy_(sparse)
    guide_state.hits += 1
    return True


def _state_guide(st: Any) -> Optional[QSAGuideState]:
    return getattr(st, "qsa_guide", None)


def stash_verify_selection_multi(
    segs: Sequence[tuple[Any, int, int]],
    scratch: Any,
    *,
    layer_idx: int,
    cfg: QSAGuideConfig,
    accepted_counts: Sequence[int] | None = None,
    row_indices: Sequence[int] | None = None,
    prefill: bool = False,
    mtp: bool = False,
    model_cfg: Any = None,
    layer_types: Optional[Sequence[str]] = None,
) -> list[bool]:
    """Batch helper for ``attn_multi.layer``: stash verify selections per stream.

    Each element of ``segs`` is ``(st, a0, a1)`` as constructed by ``attn_multi.Step``,
    where ``st`` carries ``pos``, ``image_positions``, and ``qsa_guide``.
    """
    if accepted_counts is not None and len(accepted_counts) != len(segs):
        raise ValueError("accepted_counts length must match segs length")
    if row_indices is not None and len(row_indices) != len(segs):
        raise ValueError("row_indices length must match segs length")

    results: list[bool] = []
    for i, (st, a0, a1) in enumerate(segs):
        guide = _state_guide(st)
        if guide is None:
            results.append(False)
            continue
        seg_rows = a1 - a0
        context_len = int(st.pos) + seg_rows
        has_images = getattr(st, "image_positions", None) is not None
        seg_scratch = slice_scratch(scratch, a0, a1)
        ok = stash_verify_selection(
            guide,
            seg_scratch,
            row_idx=None if row_indices is None else row_indices[i],
            accepted_count=None if accepted_counts is None else accepted_counts[i],
            rows=seg_rows,
            context_len=context_len,
            layer_idx=layer_idx,
            cfg=cfg,
            prefill=prefill,
            mtp=mtp,
            has_images=has_images,
            model_cfg=model_cfg,
            layer_types=layer_types,
        )
        results.append(ok)
    return results


def capture_verify_window_multi(
    segs: Sequence[tuple[Any, int, int]],
    scratch: Any,
    *,
    layer_idx: int,
    cfg: QSAGuideConfig,
    prefill: bool = False,
    mtp: bool = False,
    model_cfg: Any = None,
    layer_types: Optional[Sequence[str]] = None,
) -> list[bool]:
    """Zero-sync stage-1 verify window capture across all streams in ``attn_multi.Step``."""
    results: list[bool] = []
    for st, a0, a1 in segs:
        guide = _state_guide(st)
        if guide is None:
            results.append(False)
            continue
        seg_rows = a1 - a0
        context_len = int(st.pos) + seg_rows
        has_images = getattr(st, "image_positions", None) is not None
        ok = capture_verify_window(
            guide,
            slice_scratch(scratch, a0, a1),
            rows=seg_rows,
            layer_idx=layer_idx,
            cfg=cfg,
            context_len=context_len,
            prefill=prefill,
            mtp=mtp,
            has_images=has_images,
            model_cfg=model_cfg,
            layer_types=layer_types,
        )
        results.append(ok)
    return results


def apply_guided_draft_attention_multi(
    segs: Sequence[tuple[Any, int, int]],
    scratch: Any,
    *,
    cfg: QSAGuideConfig,
    prefill: bool = False,
    mtp: bool = True,
) -> list[bool]:
    """Batch helper for ``attn_multi.layer``: populate guided draft indices per stream.

    Returns one boolean per segment; any stream returning ``False`` falls back to
    ``attn_mod.qsa_rows`` while eligible streams skip O(context) QSA scoring.
    """
    results: list[bool] = []
    for st, a0, a1 in segs:
        guide = _state_guide(st)
        if guide is None:
            results.append(False)
            continue
        seg_rows = a1 - a0
        host_pos = int(st.mtp_len)
        has_images = getattr(st, "image_positions", None) is not None
        ok = apply_guided_draft_attention(
            guide,
            slice_scratch(scratch, a0, a1),
            pos0=host_pos,
            rows=seg_rows,
            has_images=has_images,
            cfg=cfg,
            prefill=prefill,
            mtp=mtp,
        )
        results.append(ok)
    return results


__all__ = [
    "CHUNK",
    "DEFAULT_DISTANT_WIDTH",
    "DEFAULT_LOCAL_WINDOW",
    "DEFAULT_MIN_CONTEXT",
    "MAX_TARGET_QSA_WIDTH",
    "QSAGuideConfig",
    "QSAGuideState",
    "WIDE_DISTANT_WIDTH",
    "WIDE_LOCAL_WINDOW",
    "apply_guided_draft_attention",
    "apply_guided_draft_attention_multi",
    "build_guided_key_indices",
    "capture_verify_window",
    "capture_verify_window_multi",
    "finalize_verify_window",
    "resolve_guide_layer",
    "scratch_max_keys",
    "should_guide",
    "should_stash",
    "slice_scratch",
    "stash_verify_selection",
    "stash_verify_selection_multi",
]
