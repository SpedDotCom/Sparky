"""Model-agnostic runtime guards for recurrent-depth looping (pure PyTorch / Python).

Contains:
  1. ``ReasoningTagProfile`` & ``SpecialTokenProfile``: tokenizer/vocab-driven discovery of
     reasoning tags, special token IDs, EOS IDs, code fences, and boundary tokens (zero
     hardcoded model-specific token IDs).
  2. ``rms_match`` & ``rms_match_per_stream``: FP32 ratio-preserving RMS norm alignment.
  3. ``outlier_guarded_loopcd_hidden`` & ``compute_thinking_token_mask``:
     Outlier-channel-protected ``LoopCD-Hidden`` extrapolation with per-stream ``[hc_count, d]``
     outlier masking and strict thinking-span gating.
  4. ``check_early_exit`` & ``riccati_damp_step``:
     Adaptive convergence early-exit gate (``R3``) with outlier-cleaned step ratio, exit cosine,
     and EchoLock burst hysteresis, plus optional contractive Riccati orbit damping for deep ``T``.
  5. Token-ID context-aware ``</think>`` masking:
     ``ThinkCloseTables``, ``ThinkCloseState``, ``mask_think_close_sample``,
     ``mask_think_close_verify``, and ``TokenAwareReasoningParser``.
  6. Soft-landing ``</think>`` logit ramp & code/tool-aware loop guard:
     ``ThinkGuardConfig``, ``ThinkGuardState``, ``ThinkGuard``.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
import math
import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


PHI_INV: float = (math.sqrt(5.0) - 1.0) / 2.0
RICCATI_RHO_MAX: float = 0.618034

_COMMON_EOS_STRINGS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|endoftext|>",
    "<end_of_turn>",
    "<|return|>",
    "<|eot_id|>",
    "<eos>",
    "</s>",
)


@dataclass(frozen=True)
class ReasoningTagProfile:
    """Configurable reasoning & tool-call delimiter tags for streaming parsing and token discovery."""

    think_start: str = "<think>"
    think_end: str = "</think>"
    tool_start: str = "<tool_call>"
    tool_end: str = "</tool_call>"

    @classmethod
    def xml_default(cls) -> "ReasoningTagProfile":
        return cls()

    @classmethod
    def gemma(cls) -> "ReasoningTagProfile":
        return cls(
            think_start="<|thought|>",
            think_end="<|/thought|>",
            tool_start="<|call|>",
            tool_end="<|/call|>",
        )

    @classmethod
    def gemma4(cls) -> "ReasoningTagProfile":
        return cls(
            think_start="<|channel>",
            think_end="<channel|>",
            tool_start="<|tool_call>",
            tool_end="<tool_call|>",
        )

    @classmethod
    def inkling(cls) -> "ReasoningTagProfile":
        return cls(
            think_start="<|content_thinking|>",
            think_end="<|content_text|>",
            tool_start="<|content_invoke_tool_json|>",
            tool_end="<|content_model_end_sampling|>",
        )

    @classmethod
    def harmony(cls) -> "ReasoningTagProfile":
        return cls(
            think_start="<|channel|>analysis<|message|>",
            think_end="<|end|>",
            tool_start="<|call|>",
            tool_end="<|/call|>",
        )


def _normalize_bpe_surface(surface: str) -> str:
    """Convert byte-level BPE / SentencePiece markers (``Ċ`` -> ``\\n``, ``Ġ``/``▁`` -> `` ``)."""
    return surface.replace("Ċ", "\n").replace("Ġ", " ").replace("▁", " ")


def _lookup_vocab_id(vocab: Mapping[str, int], candidates: Sequence[str]) -> int:
    for cand in candidates:
        if cand in vocab:
            return int(vocab[cand])
    return -1


@dataclass(frozen=True)
class SpecialTokenProfile:
    """Tokenizer-derived special token IDs for model-agnostic think/EOS/boundary/fence guards."""

    open_id: int = -1
    close_id: int = -1
    eos_ids: Tuple[int, ...] = ()
    eos_id: int = -1
    endoftext_id: int = -1
    im_start_id: int = -1
    im_end_id: int = -1
    tool_open_id: int = -1
    tool_close_id: int = -1
    newline_id: int = -1
    double_newline_id: int = -1
    period_id: int = -1
    boundary_ids: frozenset[int] = frozenset()
    fence_ids: frozenset[int] = frozenset()
    tags: ReasoningTagProfile = field(default_factory=ReasoningTagProfile)

    @classmethod
    def from_ids(
        cls,
        *,
        open_id: int = -1,
        close_id: int = -1,
        eos_ids: Sequence[int] = (),
        eos_id: Optional[int] = None,
        endoftext_id: int = -1,
        im_start_id: int = -1,
        im_end_id: int = -1,
        tool_open_id: int = -1,
        tool_close_id: int = -1,
        newline_id: int = -1,
        double_newline_id: int = -1,
        period_id: int = -1,
        boundary_ids: Optional[Iterable[int]] = None,
        fence_ids: Iterable[int] = (),
        tags: Optional[ReasoningTagProfile] = None,
    ) -> "SpecialTokenProfile":
        eos_tuple = tuple(dict.fromkeys(int(x) for x in eos_ids if int(x) >= 0))
        if eos_id is None:
            resolved_eos = im_end_id if im_end_id >= 0 else (eos_tuple[0] if eos_tuple else endoftext_id)
        else:
            resolved_eos = int(eos_id)
        if not eos_tuple and resolved_eos >= 0:
            eos_tuple = (resolved_eos,)
        if boundary_ids is None:
            b_ids = frozenset(x for x in (newline_id, double_newline_id, period_id) if x >= 0)
        else:
            b_ids = frozenset(int(x) for x in boundary_ids if int(x) >= 0)
        return cls(
            open_id=int(open_id),
            close_id=int(close_id),
            eos_ids=eos_tuple,
            eos_id=resolved_eos,
            endoftext_id=int(endoftext_id),
            im_start_id=int(im_start_id),
            im_end_id=int(im_end_id),
            tool_open_id=int(tool_open_id),
            tool_close_id=int(tool_close_id),
            newline_id=int(newline_id),
            double_newline_id=int(double_newline_id),
            period_id=int(period_id),
            boundary_ids=b_ids,
            fence_ids=frozenset(int(x) for x in fence_ids if int(x) >= 0),
            tags=tags or ReasoningTagProfile(),
        )

    @classmethod
    def from_vocab(
        cls,
        vocab: Mapping[str, int],
        *,
        tags: Optional[ReasoningTagProfile] = None,
        eos_ids: Optional[Sequence[int]] = None,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
    ) -> "SpecialTokenProfile":
        """Discover special, reasoning, boundary, and code-fence token IDs from a ``{surface: id}`` vocab."""
        tag_prof = tags or ReasoningTagProfile()
        resolved_open = (
            int(open_id)
            if open_id is not None
            else _lookup_vocab_id(
                vocab,
                (tag_prof.think_start, "<think>", "<|channel>", "<|content_thinking|>", "<|thought|>"),
            )
        )
        resolved_close = (
            int(close_id)
            if close_id is not None
            else _lookup_vocab_id(
                vocab,
                (tag_prof.think_end, "</think>", "<channel|>", "<|content_text|>", "<|/thought|>"),
            )
        )
        tool_open = _lookup_vocab_id(vocab, (tag_prof.tool_start, "<tool_call>", "<|call|>"))
        tool_close = _lookup_vocab_id(vocab, (tag_prof.tool_end, "</tool_call>", "<|/call|>"))
        im_start = _lookup_vocab_id(vocab, ("<|im_start|>", "<start_of_turn>"))
        im_end = _lookup_vocab_id(vocab, ("<|im_end|>", "<end_of_turn>", "<|return|>"))
        eot = _lookup_vocab_id(vocab, ("<|endoftext|>", "<eos>", "</s>"))

        if eos_ids is not None:
            resolved_eos_ids = tuple(dict.fromkeys(int(x) for x in eos_ids if int(x) >= 0))
        else:
            found_eos: List[int] = []
            for s in _COMMON_EOS_STRINGS:
                if s in vocab:
                    found_eos.append(int(vocab[s]))
            resolved_eos_ids = tuple(dict.fromkeys(found_eos))

        nl_id = _lookup_vocab_id(vocab, ("\n", "Ċ", "<0x0A>"))
        nl2_id = _lookup_vocab_id(vocab, ("\n\n", "ĊĊ"))
        period_id = _lookup_vocab_id(vocab, (".",))
        fence_ids: List[int] = []
        for surf, tid in vocab.items():
            idx = int(tid)
            if idx < 0:
                continue
            norm = _normalize_bpe_surface(surf)
            if "```" in norm:
                fence_ids.append(idx)
            if nl_id < 0 and norm == "\n":
                nl_id = idx
            if nl2_id < 0 and norm == "\n\n":
                nl2_id = idx
            if period_id < 0 and norm == ".":
                period_id = idx

        return cls.from_ids(
            open_id=resolved_open,
            close_id=resolved_close,
            eos_ids=resolved_eos_ids,
            endoftext_id=eot,
            im_start_id=im_start,
            im_end_id=im_end,
            tool_open_id=tool_open,
            tool_close_id=tool_close,
            newline_id=nl_id,
            double_newline_id=nl2_id,
            period_id=period_id,
            fence_ids=fence_ids,
            tags=tag_prof,
        )

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        tags: Optional[ReasoningTagProfile] = None,
        eos_ids: Optional[Sequence[int]] = None,
    ) -> "SpecialTokenProfile":
        """Discover special token IDs from any HuggingFace / SentencePiece / duck-typed tokenizer."""
        if isinstance(tokenizer, Mapping):
            return cls.from_vocab(tokenizer, tags=tags, eos_ids=eos_ids)

        tag_prof = tags or ReasoningTagProfile()
        vocab: Dict[str, int] = {}
        get_vocab = getattr(tokenizer, "get_vocab", None)
        if callable(get_vocab):
            raw_v = get_vocab()
            if isinstance(raw_v, Mapping):
                vocab = {str(k): int(v) for k, v in raw_v.items()}

        # Supplement vocab with tokenizer's convert_tokens_to_ids / encode for tokenizers without full get_vocab
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        probe_tokens = (
            tag_prof.think_start,
            tag_prof.think_end,
            tag_prof.tool_start,
            tag_prof.tool_end,
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<end_of_turn>",
            "<eos>",
            "</s>",
            "\n",
            "\n\n",
            ".",
            "```",
        )
        if callable(conv):
            for tok_str in probe_tokens:
                if tok_str not in vocab:
                    try:
                        tid = conv(tok_str)
                        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
                            vocab[tok_str] = tid
                    except Exception:
                        pass

        encode_fn = getattr(tokenizer, "encode", None)
        if callable(encode_fn):
            for tok_str in ("\n", "\n\n", ".", "```", tag_prof.think_start, tag_prof.think_end):
                if tok_str not in vocab:
                    try:
                        enc = encode_fn(tok_str, add_special_tokens=False)
                        if isinstance(enc, (list, tuple)) and len(enc) == 1 and int(enc[0]) >= 0:
                            vocab[tok_str] = int(enc[0])
                    except TypeError:
                        try:
                            enc = encode_fn(tok_str)
                            if isinstance(enc, (list, tuple)) and len(enc) == 1 and int(enc[0]) >= 0:
                                vocab[tok_str] = int(enc[0])
                        except Exception:
                            pass
                    except Exception:
                        pass

        found_eos: List[int] = list(eos_ids) if eos_ids is not None else []
        raw_eos = getattr(tokenizer, "eos_token_id", None)
        if raw_eos is not None:
            if isinstance(raw_eos, (list, tuple, set)):
                found_eos.extend(int(x) for x in raw_eos if int(x) >= 0)
            elif int(raw_eos) >= 0:
                found_eos.append(int(raw_eos))

        base = cls.from_vocab(vocab, tags=tag_prof, eos_ids=found_eos if found_eos else None)
        if found_eos:
            merged_eos = tuple(dict.fromkeys([*found_eos, *base.eos_ids]))
            return cls.from_ids(
                open_id=base.open_id,
                close_id=base.close_id,
                eos_ids=merged_eos,
                eos_id=merged_eos[0] if merged_eos else base.eos_id,
                endoftext_id=base.endoftext_id,
                im_start_id=base.im_start_id,
                im_end_id=base.im_end_id,
                tool_open_id=base.tool_open_id,
                tool_close_id=base.tool_close_id,
                newline_id=base.newline_id,
                double_newline_id=base.double_newline_id,
                period_id=base.period_id,
                boundary_ids=base.boundary_ids,
                fence_ids=base.fence_ids,
                tags=tag_prof,
            )
        return base

    @classmethod
    def from_tokenizer_json(
        cls,
        path: Union[str, "os.PathLike[str]"],
        *,
        tags: Optional[ReasoningTagProfile] = None,
        eos_ids: Optional[Sequence[int]] = None,
    ) -> Tuple["SpecialTokenProfile", Dict[str, int]]:
        """Parse a HuggingFace ``tokenizer.json`` (or directory containing it) with stdlib ``json`` only.

        Returns ``(SpecialTokenProfile, vocab_dict)`` without requiring external tokenizer libraries.
        """
        import json
        from pathlib import Path

        p = Path(path)
        if p.is_dir():
            p = p / "tokenizer.json"
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)

        vocab: Dict[str, int] = {}
        model_sec = raw.get("model")
        if isinstance(model_sec, Mapping):
            raw_vocab = model_sec.get("vocab")
            if isinstance(raw_vocab, Mapping):
                for tok_s, tid in raw_vocab.items():
                    if isinstance(tid, int) and tid >= 0:
                        vocab[str(tok_s)] = tid
            elif isinstance(raw_vocab, list):
                for tid, item in enumerate(raw_vocab):
                    if isinstance(item, (list, tuple)) and item:
                        vocab[str(item[0])] = tid
        added = raw.get("added_tokens")
        if isinstance(added, list):
            for entry in added:
                if isinstance(entry, Mapping):
                    content = entry.get("content")
                    tid = entry.get("id")
                    if isinstance(content, str) and isinstance(tid, int) and tid >= 0:
                        vocab[content] = tid
        return cls.from_vocab(vocab, tags=tags, eos_ids=eos_ids), vocab


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _is_compiling() -> bool:
    compiler = getattr(torch, "compiler", None)
    fn = getattr(compiler, "is_compiling", None) if compiler is not None else None
    return bool(fn()) if fn is not None else False


# =============================================================================
# 1. RMS Matching & Outlier-Guarded LoopCD-Hidden
# =============================================================================


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Match global per-token RMS norm of ``src`` to ``ref`` in FP32 (ratio-preserving)."""
    sf = src.float()
    rf = ref.float()
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return sf * (ref_rms / src_rms)


def rms_match_per_stream(
    src: torch.Tensor, ref: torch.Tensor, hc_count: int, eps: float = 1e-6
) -> torch.Tensor:
    """Match per-(token, stream) RMS norm of ``src`` to ``ref`` across ``hc_count`` streams in FP32."""
    _require(hc_count > 0 and src.shape[-1] % hc_count == 0, "src last dim must be divisible by hc_count")
    d = src.shape[-1] // hc_count
    sf = src.float().reshape(*src.shape[:-1], hc_count, d)
    rf = ref.float().reshape(*ref.shape[:-1], hc_count, d)
    src_rms = torch.sqrt(torch.mean(sf * sf, dim=-1, keepdim=True) + float(eps))
    ref_rms = torch.sqrt(torch.mean(rf * rf, dim=-1, keepdim=True) + float(eps))
    return (sf * (ref_rms / src_rms)).reshape(src.shape)


def detect_outlier_mask_fp32(
    h: torch.Tensor,
    outlier_rms_thresh: float = 8.0,
    eps: float = 1e-6,
    *,
    hc_count: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(keep_mask, rms)`` in FP32 where ``keep_mask`` is True on normal channels.

    When ``hc_count > 1`` and ``h.shape[-1] % hc_count == 0``, computes RMS per stream
    ``[..., hc_count, d]`` so massive outlier channels in one Hyper-Connection stream do
    not distort outlier detection in the other streams.
    """
    thresh = float(outlier_rms_thresh)
    _require(math.isfinite(thresh) and thresh >= 0.0, f"outlier_rms_thresh must be finite >= 0, got {thresh!r}")
    hf = h.float()
    if hc_count > 1 and hf.shape[-1] % hc_count == 0:
        d = hf.shape[-1] // hc_count
        grouped = hf.reshape(*hf.shape[:-1], hc_count, d)
        rms_g = torch.sqrt(torch.mean(grouped * grouped, dim=-1, keepdim=True) + float(eps))
        if thresh == 0.0:
            keep = torch.ones_like(hf, dtype=torch.bool)
        else:
            keep = (torch.abs(grouped) <= (thresh * rms_g)).reshape(hf.shape)
        rms = rms_g.expand_as(grouped).reshape(hf.shape)
        return keep, rms

    rms = torch.sqrt(torch.mean(hf * hf, dim=-1, keepdim=True) + float(eps))
    if thresh == 0.0:
        return torch.ones_like(hf, dtype=torch.bool), rms
    keep = torch.abs(hf) <= (thresh * rms)
    return keep, rms


def _boundary_mask_from_offsets(
    offsets: torch.Tensor,
    seqlen: int,
    dev: torch.device,
    *,
    name: str,
) -> torch.Tensor:
    _require(offsets.ndim == 1 and offsets.numel() >= 1, f"{name} must be a non-empty 1D tensor")
    _require(
        (not offsets.is_floating_point()) and offsets.dtype != torch.bool,
        f"{name} must be an integer tensor, got {offsets.dtype}",
    )
    cu = offsets.to(device=dev, dtype=torch.int64)
    if not _is_compiling():
        if bool(((cu < 0) | (cu > seqlen)).any().item()):
            raise ValueError(f"{name} entries must lie in [0, {seqlen}]")
        if cu.numel() > 1 and bool((cu[1:] < cu[:-1]).any().item()):
            raise ValueError(f"{name} must be monotonically non-decreasing")
    if seqlen == 0 or cu.numel() <= 1:
        return torch.zeros(seqlen, dtype=torch.bool, device=dev)
    starts_idx = cu[:-1]
    valid = (starts_idx >= 0) & (starts_idx < seqlen)
    safe_idx = starts_idx.clamp(0, seqlen - 1)
    return (
        torch.zeros(seqlen, dtype=torch.int64, device=dev).scatter_add_(
            0, safe_idx, valid.to(torch.int64)
        )
        > 0
    )


def compute_thinking_token_mask(
    input_ids: torch.Tensor,
    think_start_id: Optional[int] = None,
    think_end_id: Optional[int] = None,
    *,
    token_profile: Optional[SpecialTokenProfile] = None,
    positions: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    seq_start_mask: Optional[torch.Tensor] = None,
    default_thinking: bool = True,
    continuation_thinking: Optional[bool] = None,
    include_end_token: bool = True,
) -> torch.Tensor:
    """Pure-tensor per-token boolean mask for active reasoning-tag spans.

    Supports 1D packed ``[S]`` or 2D ``[B, S]`` token IDs with sequence boundary resets
    via ``positions``, ``cu_seqlens``, ``query_start_loc``, or ``seq_start_mask``.
    """
    _require(input_ids.ndim in (1, 2), f"input_ids must be 1D or 2D, got shape {tuple(input_ids.shape)}")
    if think_start_id is None and token_profile is not None:
        think_start_id = token_profile.open_id
    if think_end_id is None and token_profile is not None:
        think_end_id = token_profile.close_id
    _require(
        think_start_id is not None and think_end_id is not None,
        "think_start_id and think_end_id (or a SpecialTokenProfile) must be provided",
    )
    start_id = int(think_start_id)
    end_id = int(think_end_id)
    _require(start_id >= 0 and end_id >= 0 and start_id != end_id, "think_start_id and think_end_id must be non-negative and distinct")

    was_1d = input_ids.ndim == 1
    ids_2d = input_ids.unsqueeze(0) if was_1d else input_ids
    bsz, seqlen = ids_2d.shape
    dev = ids_2d.device

    if seqlen == 0:
        for off_name, off_tensor in (("cu_seqlens", cu_seqlens), ("query_start_loc", query_start_loc)):
            if off_tensor is not None:
                _require(was_1d or bsz == 1, f"{off_name} requires 1D packed input_ids or batch size 1")
                _boundary_mask_from_offsets(off_tensor, 0, dev, name=off_name)
        return torch.empty_like(input_ids, dtype=torch.bool)

    seq_starts = torch.zeros((bsz, seqlen), dtype=torch.bool, device=dev)
    seq_starts[:, 0] = True

    if seq_start_mask is not None:
        sm = seq_start_mask.unsqueeze(0) if was_1d else seq_start_mask
        _require(
            sm.shape == ids_2d.shape,
            f"seq_start_mask shape {tuple(seq_start_mask.shape)} incompatible with input_ids {tuple(input_ids.shape)}",
        )
        seq_starts = seq_starts | sm.to(device=dev, dtype=torch.bool)

    pos_2d: Optional[torch.Tensor] = None
    if positions is not None:
        if positions.shape == input_ids.shape:
            pos_2d = positions.unsqueeze(0) if was_1d else positions
        elif was_1d and positions.ndim == 2 and positions.shape[-1] == seqlen:
            pos_2d = positions[:1]
        elif (not was_1d) and positions.ndim == 3 and positions.shape[1:] == ids_2d.shape:
            pos_2d = positions[0]
        else:
            raise ValueError(
                f"positions shape {tuple(positions.shape)} incompatible with input_ids {tuple(input_ids.shape)}"
            )
        pos_2d = pos_2d.to(device=dev)
        seq_starts = seq_starts | (pos_2d == 0)
        if seqlen > 1:
            pos_jump = torch.cat(
                [torch.zeros((bsz, 1), dtype=torch.bool, device=dev), pos_2d[:, 1:] != (pos_2d[:, :-1] + 1)],
                dim=-1,
            )
            seq_starts = seq_starts | pos_jump

    for off_name, off_tensor in (("cu_seqlens", cu_seqlens), ("query_start_loc", query_start_loc)):
        if off_tensor is not None:
            _require(was_1d or bsz == 1, f"{off_name} requires 1D packed input_ids or batch size 1")
            seq_starts = seq_starts | _boundary_mask_from_offsets(
                off_tensor, seqlen, dev, name=off_name
            ).unsqueeze(0)

    is_start = ids_2d == start_id
    is_end = ids_2d == end_id
    pos_idx = torch.arange(1, seqlen + 1, device=dev, dtype=torch.int64).unsqueeze(0)
    zero_pos = torch.zeros(1, 1, device=dev, dtype=torch.int64)

    seg_start_pos = torch.cummax(torch.where(seq_starts, pos_idx, zero_pos), dim=-1).values
    raw_last_start = torch.cummax(torch.where(is_start, pos_idx, zero_pos), dim=-1).values
    raw_last_end_inc = torch.cummax(torch.where(is_end, pos_idx, zero_pos), dim=-1).values

    last_start = torch.where(raw_last_start >= seg_start_pos, raw_last_start, zero_pos)
    last_end_inc = torch.where(raw_last_end_inc >= seg_start_pos, raw_last_end_inc, zero_pos)
    prev_end_inc = torch.cat(
        [torch.zeros((bsz, 1), dtype=torch.int64, device=dev), raw_last_end_inc[:, :-1]],
        dim=-1,
    )
    last_end_strict = torch.where(prev_end_inc >= seg_start_pos, prev_end_inc, zero_pos)

    if include_end_token:
        tag_mask = (last_start > last_end_strict) | is_end
    else:
        tag_mask = (last_start > last_end_inc) | is_start

    has_tag = is_start | is_end
    raw_last_tag = torch.cummax(torch.where(has_tag, pos_idx, zero_pos), dim=-1).values
    tag_le = raw_last_tag >= seg_start_pos
    if seqlen > 1:
        seq_ends = torch.cat(
            [seq_starts[:, 1:], torch.ones((bsz, 1), dtype=torch.bool, device=dev)],
            dim=-1,
        )
        rev_ends = torch.flip(seq_ends, dims=(-1,))
        rev_has_tag = torch.flip(has_tag, dims=(-1,))
        rev_seg_start = torch.cummax(torch.where(rev_ends, pos_idx, zero_pos), dim=-1).values
        rev_last_tag = torch.cummax(torch.where(rev_has_tag, pos_idx, zero_pos), dim=-1).values
        tag_ge = torch.flip(rev_last_tag >= rev_seg_start, dims=(-1,))
        has_any_tag = tag_le | tag_ge
    else:
        has_any_tag = tag_le

    if pos_2d is not None:
        cont_starts = seq_starts & (pos_2d > 0)
        last_cont_start = torch.cummax(torch.where(cont_starts, pos_idx, zero_pos), dim=-1).values
        is_cont_seg = last_cont_start == seg_start_pos
        cont_val = False if continuation_thinking is None else bool(continuation_thinking)
        fallback_mask = torch.where(
            is_cont_seg,
            torch.full_like(is_start, cont_val),
            torch.full_like(is_start, bool(default_thinking)),
        )
    else:
        fallback_mask = torch.full_like(is_start, bool(default_thinking))

    mask = torch.where(has_any_tag, tag_mask, fallback_mask)
    return mask.squeeze(0) if was_1d else mask


def outlier_guarded_loopcd_hidden(
    m_prev: torch.Tensor,
    m_ref: torch.Tensor,
    *,
    beta: Optional[Union[float, torch.Tensor]] = None,
    omega: Optional[Union[float, torch.Tensor]] = None,
    rms_match_enabled: bool = True,
    outlier_rms_thresh: float = 8.0,
    hc_count: int = 4,
    per_stream_outlier: bool = True,
    thinking: Union[bool, torch.Tensor] = True,
    eps: float = 1e-6,
    return_stats: bool = True,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Outlier-guarded, ratio-preserving ``LoopCD-Hidden`` extrapolation on 4-stream HC states.

    Computes ``h_cd = m_prev + beta * (m_prev - m_ref)`` on normal channels inside ``<think>``,
    preserving massive outlier channels (detected per HC stream when ``per_stream_outlier=True``)
    and non-thinking tokens bit-for-bit identical to ``m_prev``.
    """
    _require(m_prev.shape == m_ref.shape, f"Shape mismatch: m_prev={tuple(m_prev.shape)}, m_ref={tuple(m_ref.shape)}")
    if beta is not None and omega is not None:
        raise ValueError("Pass either beta or omega, not both")
    coeff: Union[float, torch.Tensor] = 0.0 if (beta is None and omega is None) else (beta if beta is not None else omega)  # type: ignore[assignment]

    if isinstance(coeff, torch.Tensor):
        coeff_f = coeff.to(device=m_prev.device, dtype=torch.float32)
        if return_stats and not _is_compiling():
            _require(bool(torch.isfinite(coeff_f).all().item()), "beta/omega tensor must be finite")
        coeff_nonzero = coeff_f != 0.0
    else:
        coeff_val = float(coeff)
        _require(math.isfinite(coeff_val), f"beta/omega must be finite, got {coeff!r}")
        if coeff_val == 0.0:
            return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": False}
        coeff_f = coeff_val
        coeff_nonzero = None

    if isinstance(thinking, bool) and not thinking:
        return m_prev, {"applied": False, "outlier_count": 0, "thinking_gated": True}

    mf = m_prev.float()
    rf = m_ref.float()
    eff_hc = hc_count if (per_stream_outlier and hc_count > 1 and mf.shape[-1] % hc_count == 0) else 1
    keep_mask, _ = detect_outlier_mask_fp32(
        mf, outlier_rms_thresh=outlier_rms_thresh, eps=eps, hc_count=eff_hc
    )

    if isinstance(thinking, torch.Tensor):
        t_mask = thinking.to(device=mf.device, dtype=torch.bool)
        while t_mask.ndim < mf.ndim:
            t_mask = t_mask.unsqueeze(-1)
        active_mask = keep_mask & t_mask
    else:
        t_mask = None
        active_mask = keep_mask

    delta = torch.where(active_mask, mf - rf, torch.zeros_like(mf))
    h_cd = mf + coeff_f * delta

    if rms_match_enabled:
        if float(outlier_rms_thresh) == 0.0 and t_mask is None:
            h_cd = rms_match(h_cd, mf, eps=eps)
        else:
            # Global ratio-preserving RMS alignment over normal (non-outlier) coordinates
            km = keep_mask.to(dtype=mf.dtype)
            cnt = km.sum(dim=-1, keepdim=True)
            cnt_safe = cnt.clamp_min(1.0)
            src_ms = torch.sum((h_cd * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            ref_ms = torch.sum((mf * km) ** 2, dim=-1, keepdim=True) / cnt_safe
            scale = torch.sqrt(ref_ms + float(eps)) / torch.sqrt(src_ms + float(eps))
            h_scaled = torch.where(cnt > 0.0, h_cd * scale, h_cd)
            h_cd = torch.where(active_mask, h_scaled, mf)

    h_out = h_cd.to(m_prev.dtype)
    if coeff_nonzero is not None:
        h_out = torch.where(coeff_nonzero, h_out, m_prev)

    if return_stats and not _is_compiling():
        outlier_count = int((~keep_mask).sum().item()) if float(outlier_rms_thresh) > 0.0 else 0
        thinking_gated = bool((~t_mask).any().item()) if t_mask is not None else False
        info: Dict[str, Any] = {
            "applied": True,
            "outlier_count": outlier_count,
            "thinking_gated": thinking_gated,
        }
    else:
        info = {"applied": True, "outlier_count": None, "thinking_gated": None}
    return h_out, info


# =============================================================================
# 2. Adaptive Convergence Early-Exit Gate (R3) & Riccati Contraction Guard
# =============================================================================


@dataclass(frozen=True)
class EarlyExitConfig:
    """Configuration for adaptive convergence early-exit (Radical flag ``R3``)."""

    tau: float = 0.25
    min_passes: int = 2
    max_passes: int = 8
    cos_min: float = 0.85
    outlier_rms_thresh: float = 8.0
    hc_count: int = 4
    burst_thresh: float = 0.35
    burst_hold_passes: int = 2
    ema_decay: float = 0.45
    use_clean_ratio: bool = True

    def __post_init__(self) -> None:
        _require(1 <= self.min_passes <= self.max_passes, f"Invalid [min_passes, max_passes]=[{self.min_passes}, {self.max_passes}]")
        _require(math.isfinite(self.tau) and self.tau > 0.0, f"tau must be finite > 0, got {self.tau!r}")
        _require(-1.0 <= self.cos_min <= 1.0, f"cos_min must lie in [-1, 1], got {self.cos_min!r}")
        _require(0.0 <= self.ema_decay < 1.0, f"ema_decay must lie in [0, 1), got {self.ema_decay!r}")


@dataclass
class EarlyExitState:
    """Mutable EchoLock burst-hysteresis state across loop passes / tokens."""

    innov_ema: float = 0.0
    burst_lock: int = 0


@dataclass(frozen=True)
class EarlyExitDecision:
    passes_run: int
    should_halt: bool
    rel_step: float
    sr_clean: float
    exit_cos: float
    rho_hat: float
    innov_ema: float
    burst_lock: int
    outlier_count: int


def check_early_exit(
    prev_h: torch.Tensor,
    cur_h: torch.Tensor,
    *,
    passes_run: int,
    prev_delta: Optional[torch.Tensor] = None,
    config: Optional[EarlyExitConfig] = None,
    state: Optional[EarlyExitState] = None,
    eps: float = 1e-6,
) -> EarlyExitDecision:
    """Decide whether to skip subsequent loop passes based on relative state convergence.

    Checks ``||cur_h - prev_h|| / ||prev_h|| < tau`` (outlier-cleaned when ``use_clean_ratio=True``),
    cosine alignment ``>= cos_min``, EchoLock burst hysteresis, and ``passes_run >= min_passes``.
    """
    cfg = config or EarlyExitConfig()
    _require(prev_h.shape == cur_h.shape and prev_h.numel() > 0, "prev_h and cur_h must share non-empty shape")
    _require(1 <= int(passes_run) <= cfg.max_passes, f"passes_run={passes_run} outside [1, {cfg.max_passes}]")
    if prev_delta is not None:
        _require(prev_delta.shape == prev_h.shape, "prev_delta shape mismatch")

    pf = prev_h.float()
    cf = cur_h.float()
    _require(bool(torch.isfinite(pf).all().item() and torch.isfinite(cf).all().item()), "Non-finite state in check_early_exit")

    df = cf - pf
    eff_hc = cfg.hc_count if (cfg.hc_count > 1 and cf.shape[-1] % cfg.hc_count == 0) else 1
    keep_mask, _ = detect_outlier_mask_fp32(cf, outlier_rms_thresh=cfg.outlier_rms_thresh, eps=eps, hc_count=eff_hc)
    outlier_count = int((~keep_mask).sum().item()) if cfg.outlier_rms_thresh > 0.0 else 0

    n_prev = float(torch.linalg.vector_norm(pf).item())
    n_cur = float(torch.linalg.vector_norm(cf).item())
    n_diff = float(torch.linalg.vector_norm(df).item())
    rel_step = n_diff / (n_prev + eps)

    pf_clean = torch.where(keep_mask, pf, torch.zeros_like(pf))
    df_clean = torch.where(keep_mask, df, torch.zeros_like(df))
    sr_clean = float(torch.linalg.vector_norm(df_clean).item()) / (
        float(torch.linalg.vector_norm(pf_clean).item()) + eps
    )

    if n_prev > 0.0 and n_cur > 0.0:
        raw_cos = float((pf * cf).sum().item()) / (n_prev * n_cur)
        exit_cos = max(-1.0, min(1.0, raw_cos))
    elif n_prev == 0.0 and n_cur == 0.0:
        exit_cos = 1.0
    else:
        exit_cos = 0.0

    rho_hat = 0.0
    if prev_delta is not None:
        n_pd = float(torch.linalg.vector_norm(prev_delta.float()).item())
        if n_pd > 1e-12:
            rho_hat = n_diff / n_pd

    metric = sr_clean if cfg.use_clean_ratio else rel_step
    st = state if state is not None else EarlyExitState()
    st.innov_ema = (1.0 - cfg.ema_decay) * metric + cfg.ema_decay * st.innov_ema
    if metric > cfg.burst_thresh or st.innov_ema > cfg.burst_thresh:
        st.burst_lock = max(st.burst_lock, cfg.burst_hold_passes)
    elif st.burst_lock > 0:
        st.burst_lock -= 1

    if int(passes_run) >= cfg.max_passes:
        should_halt = True
    elif int(passes_run) < cfg.min_passes:
        should_halt = False
    else:
        should_halt = (st.burst_lock == 0) and (metric < cfg.tau) and (exit_cos >= cfg.cos_min)

    return EarlyExitDecision(
        passes_run=int(passes_run),
        should_halt=should_halt,
        rel_step=rel_step,
        sr_clean=sr_clean,
        exit_cos=exit_cos,
        rho_hat=rho_hat,
        innov_ema=st.innov_ema,
        burst_lock=st.burst_lock,
        outlier_count=outlier_count,
    )


@dataclass(frozen=True)
class RiccatiStepStats:
    pass_idx: int
    damped: bool
    rho_hat: float
    g3_bound: float


def riccati_damp_step(
    h_prev: torch.Tensor,
    h_cand: torch.Tensor,
    prev_delta: Optional[torch.Tensor] = None,
    *,
    pass_idx: int = 3,
    min_pass_idx: int = 3,
    rho_guard: float = 0.58,
) -> Tuple[torch.Tensor, RiccatiStepStats]:
    """Optional contractive Riccati step damper (``rho < 0.618034``) for deep passes ``p >= 3``."""
    _require(h_prev.shape == h_cand.shape and h_prev.numel() > 0, "h_prev and h_cand must share non-empty shape")
    _require(math.isfinite(rho_guard) and 0.0 < rho_guard < RICCATI_RHO_MAX, f"rho_guard must lie in (0, {RICCATI_RHO_MAX})")
    if int(pass_idx) < int(min_pass_idx) or prev_delta is None:
        return h_cand, RiccatiStepStats(pass_idx=int(pass_idx), damped=False, rho_hat=0.0, g3_bound=1.0)

    _require(prev_delta.shape == h_prev.shape, "prev_delta shape mismatch")
    delta = h_cand.to(torch.float64) - h_prev.to(torch.float64)
    n_prev = torch.linalg.vector_norm(prev_delta.to(torch.float64), dim=-1, keepdim=True)
    n_step = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    max_step = float(rho_guard) * n_prev
    need_damp = n_step > max_step
    damp_scale = torch.where(n_prev > 1e-12, max_step / n_step.clamp_min(1e-12), torch.zeros_like(n_step))
    scale = torch.where(need_damp, damp_scale, torch.ones_like(n_step))
    final_step = delta * scale
    h_next = (h_prev.to(torch.float64) + final_step).to(h_cand.dtype)

    n_final = torch.linalg.vector_norm(final_step, dim=-1, keepdim=True)
    rho_tokens = torch.where(n_prev > 1e-12, n_final / n_prev.clamp_min(1e-12), torch.zeros_like(n_final))
    rho_hat = float(rho_tokens.max().item())
    return h_next, RiccatiStepStats(
        pass_idx=int(pass_idx),
        damped=bool(need_damp.any().item()),
        rho_hat=rho_hat,
        g3_bound=1.0 + rho_hat + rho_hat * rho_hat,
    )


# =============================================================================
# 3. Token-ID Context-Aware </think> Masking
# =============================================================================


@dataclass
class ThinkCloseTables:
    """Precomputed vocabulary lookup tables for token-ID context-aware reasoning-close masking."""

    vocab_size: int
    open_id: int = -1
    close_id: int = -1
    eos_ids: Tuple[int, ...] = ()
    ends_in_nl: List[bool] = field(default_factory=list)
    starts_with_nl: List[bool] = field(default_factory=list)
    fence_count: List[int] = field(default_factory=list)
    has_blank_nl: List[bool] = field(default_factory=list)
    bt_full: List[int] = field(default_factory=list)
    bt_after_blank: List[int] = field(default_factory=list)
    dq_full: List[int] = field(default_factory=list)
    dq_after_blank: List[int] = field(default_factory=list)
    fence_token_ids: frozenset[int] = field(default_factory=frozenset)

    @classmethod
    def from_vocab(
        cls,
        vocab: Mapping[str, int],
        *,
        profile: Optional[SpecialTokenProfile] = None,
        tags: Optional[ReasoningTagProfile] = None,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        eos_ids: Optional[Sequence[int]] = None,
    ) -> "ThinkCloseTables":
        prof = profile if profile is not None else SpecialTokenProfile.from_vocab(
            vocab, tags=tags, eos_ids=eos_ids, open_id=open_id, close_id=close_id
        )
        eff_open = int(open_id) if open_id is not None else prof.open_id
        eff_close = int(close_id) if close_id is not None else prof.close_id
        eff_eos = tuple(int(e) for e in eos_ids if int(e) >= 0) if eos_ids is not None else prof.eos_ids

        size = (max(vocab.values()) + 1) if vocab else 0
        size = max(size, eff_open + 1, eff_close + 1, *(int(e) + 1 for e in eff_eos))
        ends_in_nl = [False] * size
        starts_with_nl = [False] * size
        fence_count = [0] * size
        has_blank_nl = [False] * size
        bt_full = [0] * size
        bt_after_blank = [0] * size
        dq_full = [0] * size
        dq_after_blank = [0] * size
        fence_ids: List[int] = []

        for raw_surface, tid in vocab.items():
            i = int(tid)
            if i < 0 or i >= size:
                continue
            s = _normalize_bpe_surface(raw_surface)
            if s.endswith("\n"):
                ends_in_nl[i] = True
            if s.startswith("\n"):
                starts_with_nl[i] = True

            n_fence = s.count("```")
            if n_fence:
                fence_count[i] = n_fence
                fence_ids.append(i)

            # Strip triple-backtick fences before counting inline backticks so closing ```
            # never poisons inline-backtick parity!
            s_nofence = s.replace("```", "")
            blank_idx = s_nofence.rfind("\n\n")
            if blank_idx >= 0:
                has_blank_nl[i] = True
                tail_blank = s_nofence[blank_idx + 2 :]
            else:
                tail_blank = ""

            if "`" in s_nofence:
                bt_full[i] = s_nofence.count("`")
                bt_after_blank[i] = tail_blank.count("`") if blank_idx >= 0 else 0
            if '"' in s_nofence:
                dq_full[i] = s_nofence.count('"')
                dq_after_blank[i] = tail_blank.count('"') if blank_idx >= 0 else 0

        return cls(
            vocab_size=size,
            open_id=eff_open,
            close_id=eff_close,
            eos_ids=eff_eos,
            ends_in_nl=ends_in_nl,
            starts_with_nl=starts_with_nl,
            fence_count=fence_count,
            has_blank_nl=has_blank_nl,
            bt_full=bt_full,
            bt_after_blank=bt_after_blank,
            dq_full=dq_full,
            dq_after_blank=dq_after_blank,
            fence_token_ids=frozenset(fence_ids),
        )

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        tags: Optional[ReasoningTagProfile] = None,
        profile: Optional[SpecialTokenProfile] = None,
    ) -> "ThinkCloseTables":
        prof = profile if profile is not None else SpecialTokenProfile.from_tokenizer(tokenizer, tags=tags)
        get_vocab = getattr(tokenizer, "get_vocab", None)
        vocab = get_vocab() if callable(get_vocab) else (tokenizer if isinstance(tokenizer, Mapping) else {})
        return cls.from_vocab(vocab, profile=prof, tags=tags)


@dataclass
class ThinkCloseState:
    """Per-request structural state for token-ID context-aware ``</think>`` masking."""

    in_think: bool = False
    fence_parity: int = 0
    bt_parity: int = 0
    dq_parity: int = 0
    prev_ended_nl: bool = False
    emitted_count: int = 0

    @classmethod
    def from_prompt_ids(
        cls,
        prompt_ids: Sequence[int],
        tables: ThinkCloseTables,
        *,
        tail_window: int = 32,
    ) -> "ThinkCloseState":
        """Detect whether generation starts inside ``<think>`` from the prompt suffix."""
        tail = prompt_ids[-tail_window:] if prompt_ids else ()
        last_open = -1
        last_close = -1
        for idx, tid in enumerate(tail):
            if tables.open_id >= 0 and tid == tables.open_id:
                last_open = idx
            elif tables.close_id >= 0 and tid == tables.close_id:
                last_close = idx
        in_think = last_open > last_close
        prev_nl = False
        if prompt_ids:
            last_tid = int(prompt_ids[-1])
            if 0 <= last_tid < tables.vocab_size:
                prev_nl = tables.ends_in_nl[last_tid]
        return cls(in_think=in_think, prev_ended_nl=prev_nl)

    def clone(self) -> "ThinkCloseState":
        return ThinkCloseState(
            in_think=self.in_think,
            fence_parity=self.fence_parity,
            bt_parity=self.bt_parity,
            dq_parity=self.dq_parity,
            prev_ended_nl=self.prev_ended_nl,
            emitted_count=self.emitted_count,
        )

    def note(self, token_id: int, tables: ThinkCloseTables) -> None:
        """Advance structural state on one emitted token ID."""
        tid = int(token_id)
        if tables.close_id >= 0 and tid == tables.close_id:
            self.in_think = False
        elif tables.open_id >= 0 and tid == tables.open_id and self.emitted_count == 0:
            self.in_think = True

        if 0 <= tid < tables.vocab_size:
            fc = tables.fence_count[tid]
            if fc:
                self.fence_parity = (self.fence_parity + fc) & 1

            is_blank = tables.has_blank_nl[tid] or (self.prev_ended_nl and tables.starts_with_nl[tid])
            if is_blank:
                self.bt_parity = tables.bt_after_blank[tid] & 1
                self.dq_parity = tables.dq_after_blank[tid] & 1
            else:
                if tables.bt_full[tid]:
                    self.bt_parity = (self.bt_parity + tables.bt_full[tid]) & 1
                if tables.dq_full[tid]:
                    self.dq_parity = (self.dq_parity + tables.dq_full[tid]) & 1

            self.prev_ended_nl = tables.ends_in_nl[tid]
        else:
            self.prev_ended_nl = False

        self.emitted_count += 1

    def can_close(self, prev_token_id: int, tables: ThinkCloseTables) -> bool:
        """Return True iff emitting ``</think>`` immediately after ``prev_token_id`` is structurally legal."""
        if not self.in_think:
            return True
        tid = int(prev_token_id)
        ends_nl = tables.ends_in_nl[tid] if (0 <= tid < tables.vocab_size) else False
        return bool(ends_nl and self.fence_parity == 0 and self.bt_parity == 0 and self.dq_parity == 0)


def mask_think_close_sample(
    logits: torch.Tensor,
    states: Sequence[ThinkCloseState],
    prev_ids: Sequence[int],
    tables: ThinkCloseTables,
) -> bool:
    """In-place mask ``</think>`` and ``EOS_IDS`` in single-step decode logits ``[B, V]``.

    Returns True if any request in the batch was inside ``<think>`` and masking ran.
    """
    _require(logits.ndim == 2, f"Expected 2D logits [B, V], got {tuple(logits.shape)}")
    bsz, vocab = logits.shape
    _require(len(states) == bsz and len(prev_ids) == bsz, "Batch size mismatch between logits, states, prev_ids")
    if tables.close_id < 0 or tables.close_id >= vocab:
        return False
    if not any(st.in_think for st in states):
        return False

    close_mask = [st.in_think and not st.can_close(pid, tables) for st, pid in zip(states, prev_ids)]
    eos_mask = [st.in_think for st in states]
    dev = logits.device
    if any(close_mask):
        cm = torch.tensor(close_mask, dtype=torch.bool, device=dev)
        logits[:, tables.close_id].masked_fill_(cm, float("-inf"))
    em = torch.tensor(eos_mask, dtype=torch.bool, device=dev)
    for eos in tables.eos_ids:
        if 0 <= eos < vocab:
            logits[:, eos].masked_fill_(em, float("-inf"))
    return True


def mask_think_close_verify(
    logits: torch.Tensor,
    states: Sequence[ThinkCloseState],
    drafts: torch.Tensor,
    prev_ids: Sequence[int],
    tables: ThinkCloseTables,
) -> bool:
    """In-place mask reasoning-close and EOS IDs in speculative verify logits ``[B * (K + 1), V]``.

    Uses the exact same per-token state machine as ``mask_think_close_sample`` across the
    ``K`` proposed draft tokens for each request, guaranteeing 100% sample/verify parity.
    ``prev_ids`` holds each request's committed input token (for column 0); columns ``1..K``
    follow ``drafts[:, j - 1]``.
    """
    _require(logits.ndim == 2, f"Expected 2D logits [B * S, V], got {tuple(logits.shape)}")
    _require(drafts.ndim == 2, f"Expected 2D drafts [B, K], got {tuple(drafts.shape)}")
    bsz, k = drafts.shape
    s = k + 1
    vocab = logits.shape[-1]
    _require(logits.shape[0] == bsz * s, f"Expected {bsz * s} rows in logits, got {logits.shape[0]}")
    _require(len(states) == bsz and len(prev_ids) == bsz, "Batch size mismatch in mask_think_close_verify")
    if tables.close_id < 0 or tables.close_id >= vocab:
        return False
    draft_lists = drafts.detach().cpu().tolist()
    any_possible_think = any(
        st.in_think or (st.emitted_count == 0 and k > 0 and tables.open_id >= 0 and int(draft_lists[b][0]) == tables.open_id)
        for b, st in enumerate(states)
    )
    if not any_possible_think:
        return False

    close_mask: List[bool] = [False] * (bsz * s)
    eos_mask: List[bool] = [False] * (bsz * s)

    for b in range(bsz):
        st = states[b].clone()
        cur_prev = int(prev_ids[b])
        for j in range(s):
            row = b * s + j
            if st.in_think:
                eos_mask[row] = True
                if not st.can_close(cur_prev, tables):
                    close_mask[row] = True
            if j < k:
                tok = int(draft_lists[b][j])
                st.note(tok, tables)
                cur_prev = tok

    dev = logits.device
    if any(close_mask):
        cm = torch.tensor(close_mask, dtype=torch.bool, device=dev)
        logits[:, tables.close_id].masked_fill_(cm, float("-inf"))
    if any(eos_mask):
        em = torch.tensor(eos_mask, dtype=torch.bool, device=dev)
        for eos in tables.eos_ids:
            if 0 <= eos < vocab:
                logits[:, eos].masked_fill_(em, float("-inf"))
    return True


def find_think_close_marks(
    token_ids: Sequence[int],
    decode_fn: Callable[[Sequence[int]], str],
    *,
    close_id: Optional[int] = None,
    token_profile: Optional[SpecialTokenProfile] = None,
) -> Tuple[int, ...]:
    """Compute character offsets into ``decode_fn(token_ids)`` where real ``close_id`` tokens start."""
    eff_close = int(close_id) if close_id is not None else (token_profile.close_id if token_profile is not None else -1)
    if eff_close < 0:
        return ()
    marks: List[int] = []
    for i, tid in enumerate(token_ids):
        if int(tid) == eff_close:
            marks.append(len(decode_fn(token_ids[:i])))
    return tuple(marks)


def _partial_suffix(text: str, tag: str) -> int:
    max_n = min(len(text), len(tag) - 1)
    for n in range(max_n, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


class TokenAwareReasoningParser:
    """Streaming reasoning/content splitter driven strictly by real close-tag token offsets.

    A literal close tag spelled with ordinary tokens (not the real close token ID) has no
    mark and therefore remains inside reasoning instead of truncating the thought block.
    Also rescues an unclosed tool call written inside thinking if generation terminates.
    """

    def __init__(
        self,
        in_reasoning: bool = True,
        *,
        tools: bool = False,
        tags: Optional[ReasoningTagProfile] = None,
    ) -> None:
        self.tags: ReasoningTagProfile = tags or ReasoningTagProfile()
        self.THINK_START: str = self.tags.think_start
        self.THINK_END: str = self.tags.think_end
        self.TOOL_START: str = self.tags.tool_start
        self.TOOL_END: str = self.tags.tool_end
        self.in_reasoning = bool(in_reasoning)
        self.tools = bool(tools)
        self.reasoning = ""
        self.content = ""
        self._pending = ""
        self._seen_any = False

    def feed(self, delta: str, marks: Sequence[int] = ()) -> Tuple[str, str]:
        base = len(self._pending)
        text = self._pending + delta
        self._pending = ""
        adj_marks = [base + int(m) for m in marks]
        r_out, c_out = "", ""

        if not self._seen_any and text:
            self._seen_any = True
            if text.startswith(self.THINK_START):
                self.in_reasoning = True
                text = text[len(self.THINK_START) :]
                adj_marks = [m - len(self.THINK_START) for m in adj_marks]
            elif self.THINK_START.startswith(text):
                self._pending = text
                return "", ""

        while text:
            if self.in_reasoning:
                idx = -1
                for m in adj_marks:
                    if m >= 0 and text.startswith(self.THINK_END, m):
                        idx = m
                        break
                if idx >= 0:
                    r_out += text[:idx]
                    shift = idx + len(self.THINK_END)
                    text = text[shift:]
                    adj_marks = [m - shift for m in adj_marks if m > idx]
                    self.in_reasoning = False
                    continue
                hold = text.find(self.TOOL_START) if self.tools else -1
                if hold < 0:
                    hold = len(text) - (_partial_suffix(text, self.TOOL_START) if self.tools else 0)
                r_out += text[:hold]
                self._pending = text[hold:]
                text = ""
            else:
                c_out += text
                text = ""

        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out

    def finish(self) -> Tuple[str, str]:
        r_out, c_out = "", ""
        if self._pending:
            if self.in_reasoning and self.tools and self.TOOL_START in self._pending and self.TOOL_END in self._pending:
                c_out = self._pending
            elif self.in_reasoning:
                r_out = self._pending
            else:
                c_out = self._pending
            self._pending = ""
        self.reasoning += r_out
        self.content += c_out
        return r_out, c_out


# =============================================================================
# 4. Soft-Landing Reasoning-Close Ramp + Code/Tool-Aware Loop Guard
# =============================================================================


@dataclass
class ThinkGuardConfig:
    """Configuration for progressive soft-landing reasoning-close ramp & code/tool loop guard."""

    enabled: bool = True
    open_id: int = -1
    close_id: int = -1
    eos_id: int = -1
    eos_ids: Tuple[int, ...] = ()
    tool_open_id: int = -1
    tool_close_id: int = -1
    fence_ids: frozenset[int] = frozenset()
    boundary_ids: frozenset[int] = frozenset()
    nl2_id: int = -1
    token_profile: Optional[SpecialTokenProfile] = None

    # Hard budget cap + boundary grace
    budget_frac: float = 0.75
    abs_max_think: int = 24576
    budget_grace: int = 48

    # Two-stage progressive soft-landing </think> logit ramp (0.0 = off)
    soft_bias_max: float = 0.0
    soft_firm_bias: float = 16.0
    soft_start_abs: int = 3584
    soft_end_abs: int = 8192
    soft_firm_abs: int = 12288
    soft_start_frac: float = 0.25
    soft_end_frac: float = 0.50
    soft_firm_frac: float = 0.68

    # Prose & thinking n-gram repetition thresholds
    long_n: int = 24
    long_win: int = 4096
    long_think_k: int = 4
    long_think_hard_k: int = 6
    long_think_nov_max: float = 0.58
    long_vis_k: int = 3
    long_vis_hard_k: int = 4
    long_vis_nov_max: float = 0.58

    short_n: int = 10
    short_win: int = 512
    short_think_k: int = 8
    short_vis_k: int = 6
    short_novelty_max: float = 0.45
    short_hard_k: int = 12
    short_hard_nov_max: float = 0.65

    # Strict code / tool-call degenerate-loop thresholds (no false positives on normal code)
    code_long_n: int = 64
    code_long_win: int = 2048
    code_long_k: int = 6
    code_novelty_max: float = 0.25
    code_periodic_reps: int = 12
    code_periodic_p1_reps: int = 64

    def __post_init__(self) -> None:
        prof = self.token_profile
        if prof is not None:
            if self.open_id < 0:
                self.open_id = prof.open_id
            if self.close_id < 0:
                self.close_id = prof.close_id
            if self.eos_id < 0:
                self.eos_id = prof.eos_id
            if not self.eos_ids:
                self.eos_ids = prof.eos_ids
            if self.tool_open_id < 0:
                self.tool_open_id = prof.tool_open_id
            if self.tool_close_id < 0:
                self.tool_close_id = prof.tool_close_id
            if not self.fence_ids:
                self.fence_ids = prof.fence_ids
            if not self.boundary_ids:
                self.boundary_ids = prof.boundary_ids
            if self.nl2_id < 0:
                self.nl2_id = prof.double_newline_id if prof.double_newline_id >= 0 else prof.newline_id
        if not self.eos_ids and self.eos_id >= 0:
            self.eos_ids = (self.eos_id,)

    @classmethod
    def from_profile(cls, profile: SpecialTokenProfile, **overrides: Any) -> "ThinkGuardConfig":
        return cls(token_profile=profile, **overrides)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer: Any,
        *,
        tags: Optional[ReasoningTagProfile] = None,
        **overrides: Any,
    ) -> "ThinkGuardConfig":
        return cls(token_profile=SpecialTokenProfile.from_tokenizer(tokenizer, tags=tags), **overrides)

    @classmethod
    def from_vocab(
        cls,
        vocab: Mapping[str, int],
        *,
        tags: Optional[ReasoningTagProfile] = None,
        **overrides: Any,
    ) -> "ThinkGuardConfig":
        return cls(token_profile=SpecialTokenProfile.from_vocab(vocab, tags=tags), **overrides)

    @classmethod
    def from_env(
        cls,
        prefix: str = "TF_THINK_",
        *,
        token_profile: Optional[SpecialTokenProfile] = None,
    ) -> "ThinkGuardConfig":
        """Build from environment variables (supports opt-in ``TF_THINK_GUARD=1``)."""
        return cls(
            enabled=os.environ.get(f"{prefix}GUARD", "0") == "1",
            token_profile=token_profile,
            soft_bias_max=float(os.environ.get(f"{prefix}SOFT_BIAS", "0.0") or "0.0"),
            soft_firm_bias=float(os.environ.get(f"{prefix}SOFT_FIRM_BIAS", "16.0") or "16.0"),
            budget_frac=float(os.environ.get(f"{prefix}BUDGET_FRAC", "0.75") or "0.75"),
            abs_max_think=int(os.environ.get(f"{prefix}MAX_TOKENS", "24576") or "24576"),
        )


class _PhaseWindow:
    __slots__ = ("buf", "pos", "long_occ", "short_occ", "code_occ")

    def __init__(self) -> None:
        self.buf: List[int] = []
        self.pos: int = 0
        self.long_occ: Dict[Tuple[int, ...], collections.deque[int]] = {}
        self.short_occ: Dict[Tuple[int, ...], collections.deque[int]] = {}
        self.code_occ: Dict[Tuple[int, ...], collections.deque[int]] = {}

    def _novelty_ratio(self, tail_len: int = 256) -> float:
        tail = self.buf[-tail_len:]
        n = len(tail)
        if n < 64:
            return 1.0
        total = n - 7
        uniq = len({tuple(tail[i : i + 8]) for i in range(total)})
        return uniq / total

    def _tail_periodic(self, min_reps: int = 6, min_p1_reps: int = 32, min_span_tokens: int = 0) -> int:
        max_need = max(min_p1_reps, min_span_tokens, 64 * min_reps)
        tail = self.buf[-max_need:]
        n = len(tail)
        if n < max(min_reps * 2, min_span_tokens):
            return 0
        req_p1 = max(min_p1_reps, min_span_tokens)
        if n >= req_p1:
            last = tail[-1]
            if all(t == last for t in tail[-req_p1:]):
                return 1
        max_p = min(64, n // min_reps)
        for p in range(2, max_p + 1):
            reps = max(min_reps, (min_span_tokens + p - 1) // p) if min_span_tokens else min_reps
            if n < p * reps:
                continue
            unit = tail[n - p :]
            ok = True
            for k in range(2, reps + 1):
                if tail[n - k * p : n - (k - 1) * p] != unit:
                    ok = False
                    break
            if ok:
                return p
        return 0

    def push_and_check(self, tokens: Sequence[int], mode: str, cfg: ThinkGuardConfig) -> Optional[str]:
        if not tokens:
            return None
        if mode == "code":
            return self._push_and_check_code(tokens, cfg)

        is_think = mode == "think"
        long_k = cfg.long_think_k if is_think else cfg.long_vis_k
        long_hard_k = cfg.long_think_hard_k if is_think else cfg.long_vis_hard_k
        long_nov_max = cfg.long_think_nov_max if is_think else cfg.long_vis_nov_max
        short_k = cfg.short_think_k if is_think else cfg.short_vis_k
        short_hard_k = (cfg.short_hard_k + 4) if is_think else cfg.short_hard_k
        triggered: Optional[str] = None

        for tok in tokens:
            self.buf.append(int(tok))
            t = self.pos
            self.pos += 1
            blen = len(self.buf)

            if blen >= cfg.long_n:
                gram = tuple(self.buf[-cfg.long_n :])
                dq = self.long_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.long_occ[gram] = dq
                cutoff = t - cfg.long_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= cfg.long_n:
                    dq.append(t)
                    cnt = len(dq)
                    if triggered is None:
                        if cnt >= long_hard_k:
                            triggered = f"long_n{cfg.long_n}_k{cnt}"
                        elif cnt >= long_k and self._novelty_ratio() < long_nov_max:
                            triggered = f"long_lownov_n{cfg.long_n}_k{cnt}"

            if blen >= cfg.short_n:
                gram = tuple(self.buf[-cfg.short_n :])
                dq = self.short_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.short_occ[gram] = dq
                cutoff = t - cfg.short_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= cfg.short_n:
                    dq.append(t)
                    cnt = len(dq)
                    if triggered is None:
                        if cnt >= short_hard_k and self._novelty_ratio() < cfg.short_hard_nov_max:
                            triggered = f"short_hard_n{cfg.short_n}_k{cnt}"
                        elif cnt >= short_k and self._novelty_ratio() < cfg.short_novelty_max:
                            triggered = f"short_lownov_n{cfg.short_n}_k{cnt}"

        if len(self.buf) > cfg.long_win + 512:
            self.buf = self.buf[-cfg.long_win :]
            lcut = self.pos - cfg.long_win
            scut = self.pos - cfg.short_win
            self.long_occ = {k: v for k, v in self.long_occ.items() if v and v[-1] >= lcut}
            self.short_occ = {k: v for k, v in self.short_occ.items() if v and v[-1] >= scut}

        if triggered is None and self.pos >= 64:
            p = self._tail_periodic(min_reps=(8 if is_think else 6), min_p1_reps=32, min_span_tokens=64)
            if p:
                triggered = f"periodic_p{p}"
        return triggered

    def _push_and_check_code(self, tokens: Sequence[int], cfg: ThinkGuardConfig) -> Optional[str]:
        triggered: Optional[str] = None
        for tok in tokens:
            self.buf.append(int(tok))
            t = self.pos
            self.pos += 1
            if len(self.buf) >= cfg.code_long_n:
                gram = tuple(self.buf[-cfg.code_long_n :])
                dq = self.code_occ.get(gram)
                if dq is None:
                    dq = collections.deque()
                    self.code_occ[gram] = dq
                cutoff = t - cfg.code_long_win
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if not dq or t - dq[-1] >= cfg.code_long_n:
                    dq.append(t)
                    cnt = len(dq)
                    if cnt >= cfg.code_long_k and triggered is None and self._novelty_ratio(256) < cfg.code_novelty_max:
                        triggered = f"code_long_n{cfg.code_long_n}_k{cnt}"

        if len(self.buf) > cfg.code_long_win + 512:
            self.buf = self.buf[-cfg.code_long_win :]
            ccut = self.pos - cfg.code_long_win
            self.code_occ = {k: v for k, v in self.code_occ.items() if v and v[-1] >= ccut}

        if triggered is None and self.pos >= 128:
            p = self._tail_periodic(
                min_reps=cfg.code_periodic_reps,
                min_p1_reps=cfg.code_periodic_p1_reps,
                min_span_tokens=128,
            )
            if p:
                triggered = f"code_periodic_p{p}"
        return triggered


@dataclass
class ThinkGuardState:
    """Mutable per-request state for ``ThinkGuard``."""

    phase: str = "think"  # "think" | "visible"
    forced_close: bool = False
    think_tokens: int = 0
    vis_tokens: int = 0
    total_output_tokens: int = 0
    stopped: bool = False
    in_tool_call: bool = False
    in_code_fence: bool = False
    rescued_post_close: bool = False
    win: _PhaseWindow = field(default_factory=_PhaseWindow)

    @classmethod
    def from_prompt_ids(
        cls,
        prompt_ids: Sequence[int],
        *,
        open_id: Optional[int] = None,
        close_id: Optional[int] = None,
        token_profile: Optional[SpecialTokenProfile] = None,
    ) -> "ThinkGuardState":
        eff_open = int(open_id) if open_id is not None else (token_profile.open_id if token_profile is not None else -1)
        eff_close = int(close_id) if close_id is not None else (token_profile.close_id if token_profile is not None else -1)
        if eff_open < 0 and eff_close < 0:
            return cls(phase="visible")
        tail = prompt_ids[-32:] if prompt_ids else ()
        last_open = -1
        last_close = -1
        for i, tid in enumerate(tail):
            if eff_open >= 0 and tid == eff_open:
                last_open = i
            elif eff_close >= 0 and tid == eff_close:
                last_close = i
        return cls(phase="think" if last_open > last_close else "visible")


@dataclass(frozen=True)
class ThinkGuardAction:
    tokens: List[int]
    event: Optional[str] = None  # "premature_eos" | "budget" | "think_rep" | "post_close_eos" | "visible_rep"
    reason: Optional[str] = None
    context: Optional[str] = None
    latch_exact: bool = False


class ThinkGuard:
    """Soft-landing ``</think>`` logit ramp + hard budget + code/tool-aware loop guard."""

    def __init__(self, config: Optional[ThinkGuardConfig] = None) -> None:
        self.cfg = config or ThinkGuardConfig()

    def close_bias(
        self,
        state: ThinkGuardState,
        *,
        max_new_tokens: int = 0,
        ignore_eos: bool = False,
    ) -> float:
        """Compute two-stage smooth progressive ``</think>`` logit bias (0.0 below ``t_start``)."""
        cfg = self.cfg
        if cfg.soft_bias_max <= 0.0 or ignore_eos or state.phase != "think":
            return 0.0

        think_toks = state.think_tokens
        if max_new_tokens >= 256:
            t_start = min(cfg.soft_start_abs, int(cfg.soft_start_frac * max_new_tokens))
            t_mid = min(cfg.soft_end_abs, int(cfg.soft_end_frac * max_new_tokens))
            t_firm = min(cfg.soft_firm_abs, int(cfg.soft_firm_frac * max_new_tokens))
        else:
            t_start = cfg.soft_start_abs
            t_mid = cfg.soft_end_abs
            t_firm = cfg.soft_firm_abs

        if t_mid <= t_start:
            t_mid = t_start + 512
        if t_firm <= t_mid:
            t_firm = t_mid + 512

        if think_toks < t_start:
            return 0.0
        if think_toks <= t_mid:
            frac = (think_toks - t_start) / float(t_mid - t_start)
            return frac * cfg.soft_bias_max
        firm = max(cfg.soft_bias_max, cfg.soft_firm_bias)
        frac2 = min(1.0, (think_toks - t_mid) / float(t_firm - t_mid))
        return cfg.soft_bias_max + frac2 * (firm - cfg.soft_bias_max)

    def apply_close_bias_(
        self,
        logits: torch.Tensor,
        states: Sequence[ThinkGuardState],
        max_new_tokens: Sequence[int],
        ignore_eos: Optional[Sequence[bool]] = None,
    ) -> bool:
        """Add per-request soft-landing bias onto ``logits[:, close_id]`` in-place."""
        cfg = self.cfg
        if cfg.soft_bias_max <= 0.0 or cfg.close_id < 0 or cfg.close_id >= logits.shape[-1]:
            return False
        ign = ignore_eos if ignore_eos is not None else [False] * len(states)
        biases = [
            self.close_bias(st, max_new_tokens=int(mt), ignore_eos=bool(ie))
            for st, mt, ie in zip(states, max_new_tokens, ign)
        ]
        if not any(b != 0.0 for b in biases):
            return False
        b_t = torch.tensor(biases, dtype=logits.dtype, device=logits.device)
        logits[:, cfg.close_id].add_(b_t)
        return True

    def _push_visible(self, st: ThinkGuardState, tokens: Sequence[int]) -> Tuple[Optional[str], str]:
        cfg = self.cfg
        seg: List[int] = []

        def _cur_ctx() -> Tuple[str, str]:
            if st.in_tool_call:
                return "code", "tool_call"
            if st.in_code_fence:
                return "code", "code_fence"
            return "prose", "prose"

        for tok in tokens:
            t = int(tok)
            if cfg.tool_open_id >= 0 and t == cfg.tool_open_id and not st.in_tool_call:
                if seg:
                    mode, ctx = _cur_ctx()
                    rep = st.win.push_and_check(seg, mode, cfg)
                    seg.clear()
                    if rep is not None:
                        return rep, ctx
                st.in_tool_call = True
                st.in_code_fence = False
                st.win = _PhaseWindow()
                continue

            if cfg.tool_close_id >= 0 and t == cfg.tool_close_id and st.in_tool_call:
                if seg:
                    rep = st.win.push_and_check(seg, "code", cfg)
                    seg.clear()
                    if rep is not None:
                        return rep, "tool_call"
                st.in_tool_call = False
                st.in_code_fence = False
                st.win = _PhaseWindow()
                continue

            if not st.in_tool_call and t in cfg.fence_ids:
                if seg:
                    mode, ctx = _cur_ctx()
                    rep = st.win.push_and_check(seg, mode, cfg)
                    seg.clear()
                    if rep is not None:
                        return rep, ctx
                st.in_code_fence = not st.in_code_fence
                st.win = _PhaseWindow()
                continue

            seg.append(t)

        if seg:
            mode, ctx = _cur_ctx()
            rep = st.win.push_and_check(seg, mode, cfg)
            if rep is not None:
                return rep, ctx
        _, ctx = _cur_ctx()
        return None, ctx

    def step(
        self,
        state: ThinkGuardState,
        emitted: Sequence[int],
        *,
        max_new_tokens: int = 0,
        stop_token_ids: Optional[Sequence[int]] = None,
        ignore_eos: bool = False,
    ) -> ThinkGuardAction:
        """Inspect newly emitted tokens for one request and rewrite if budget / loop / premature-EOS triggers."""
        cfg = self.cfg
        toks = [int(t) for t in emitted]
        if not cfg.enabled or not toks or state.stopped:
            return ThinkGuardAction(tokens=toks)

        eff_stops_seq = cfg.eos_ids if stop_token_ids is None else stop_token_ids
        stops = frozenset(int(s) for s in eff_stops_seq if int(s) >= 0)
        if state.total_output_tokens == 0 and cfg.open_id >= 0 and cfg.open_id in toks:
            state.phase = "think"

        out_len = state.total_output_tokens + len(toks)
        state.total_output_tokens = out_len

        # Natural reasoning-close inside emitted chunk
        if state.phase == "think" and cfg.close_id >= 0 and cfg.close_id in toks:
            idx = toks.index(cfg.close_id)
            state.think_tokens += idx + 1
            state.phase = "visible"
            state.in_tool_call = False
            state.in_code_fence = False
            state.win = _PhaseWindow()
            tail_vis = toks[idx + 1 :]
            if tail_vis:
                state.vis_tokens += len(tail_vis)
                self._push_visible(state, tail_vis)
            return ThinkGuardAction(tokens=toks)

        if state.phase == "think":
            state.think_tokens += len(toks)
            # 1. Rescue premature EOS inside reasoning
            if (
                not ignore_eos
                and not state.forced_close
                and cfg.close_id >= 0
                and toks[-1] in stops
                and state.think_tokens >= 64
                and (max_new_tokens == 0 or (max_new_tokens - out_len) >= 64)
            ):
                toks[-1] = cfg.close_id
                state.phase = "visible"
                state.forced_close = True
                state.in_tool_call = False
                state.in_code_fence = False
                state.win = _PhaseWindow()
                return ThinkGuardAction(
                    tokens=toks,
                    event="premature_eos",
                    reason=f"premature_eos_at_{out_len}",
                    context="think",
                    latch_exact=True,
                )

            # 2. Hard thinking budget cap with newline/sentence boundary grace
            budget_hit = False
            if max_new_tokens >= 64:
                budget = min(max(32, int(cfg.budget_frac * max_new_tokens)), cfg.abs_max_think)
                if out_len >= budget:
                    if (
                        (toks[-1] in cfg.boundary_ids)
                        or (out_len >= budget + cfg.budget_grace)
                        or (max_new_tokens - out_len <= 64)
                    ):
                        budget_hit = True
            elif state.think_tokens >= cfg.abs_max_think:
                if (toks[-1] in cfg.boundary_ids) or (state.think_tokens >= cfg.abs_max_think + cfg.budget_grace):
                    budget_hit = True

            # 3. Multi-scale repetition check inside reasoning
            rep_reason = state.win.push_and_check(toks, "think", cfg)

            if budget_hit or rep_reason is not None:
                if cfg.close_id >= 0 and (toks[-1] not in stops or not state.forced_close):
                    toks[-1] = cfg.close_id
                    state.phase = "visible"
                    state.forced_close = True
                    state.in_tool_call = False
                    state.in_code_fence = False
                    state.win = _PhaseWindow()
                    if rep_reason is not None:
                        return ThinkGuardAction(
                            tokens=toks,
                            event="think_rep",
                            reason=rep_reason,
                            context="think",
                            latch_exact=True,
                        )
                    return ThinkGuardAction(
                        tokens=toks,
                        event="budget",
                        reason=f"budget(out={out_len},max={max_new_tokens})",
                        context="think",
                        latch_exact=False,
                    )
            return ThinkGuardAction(tokens=toks)

        # Visible phase: rescue immediate empty EOS right after a forced close
        if not ignore_eos and toks[-1] in stops:
            if (
                state.forced_close
                and not state.rescued_post_close
                and cfg.nl2_id >= 0
                and state.vis_tokens + len(toks) <= 8
                and (max_new_tokens == 0 or (max_new_tokens - out_len) >= 64)
            ):
                toks[-1] = cfg.nl2_id
                state.rescued_post_close = True
                state.vis_tokens += len(toks)
                return ThinkGuardAction(
                    tokens=toks,
                    event="post_close_eos",
                    reason=f"post_close_eos_at_{out_len}",
                    context="visible",
                    latch_exact=False,
                )
            state.stopped = True
            return ThinkGuardAction(tokens=toks)

        state.vis_tokens += len(toks)
        rep_reason, ctx = self._push_visible(state, toks)
        if rep_reason is not None:
            if not ignore_eos:
                eos_id = int(eff_stops_seq[0]) if eff_stops_seq else cfg.eos_id
                if eos_id >= 0:
                    toks[-1] = eos_id
                state.stopped = True
                return ThinkGuardAction(
                    tokens=toks,
                    event="visible_rep",
                    reason=rep_reason,
                    context=ctx,
                    latch_exact=False,
                )
            return ThinkGuardAction(
                tokens=toks,
                event="visible_rep",
                reason=rep_reason,
                context=ctx,
                latch_exact=True,
            )

        return ThinkGuardAction(tokens=toks)
