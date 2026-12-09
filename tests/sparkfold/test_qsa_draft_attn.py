"""CPU-only unit & exact-verification tests for Layer-43 QSA-guided MTP draft attention."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Sequence

import pytest
import torch

from backends.qsa_draft_attn import (
    CHUNK,
    DEFAULT_DISTANT_WIDTH,
    DEFAULT_LOCAL_WINDOW,
    DEFAULT_MIN_CONTEXT,
    MAX_TARGET_QSA_WIDTH,
    QSAGuideConfig,
    QSAGuideState,
    WIDE_DISTANT_WIDTH,
    WIDE_LOCAL_WINDOW,
    apply_guided_draft_attention,
    apply_guided_draft_attention_multi,
    build_guided_key_indices,
    capture_verify_window,
    capture_verify_window_multi,
    finalize_verify_window,
    resolve_guide_layer,
    scratch_max_keys,
    should_guide,
    should_stash,
    stash_verify_selection,
    stash_verify_selection_multi,
)
from flash_loop.config import ArchProfile


class MockAttnScratch:
    """CPU-only mirror of SparkFold's ``attention.AttnScratch`` layout."""

    def __init__(
        self,
        rows: int,
        capacity: int = 262_144,
        *,
        budget: int = 2048,
        ratio: int = 4,
        idw: int | None = None,
    ) -> None:
        self.budget = budget
        self.ratio = ratio
        self.idw = budget + ratio if idw is None else idw
        self.qsa = capacity > budget
        self.nch = -(-min(capacity, budget + ratio - 1) // CHUNK)
        self.nb = -(-capacity // ratio)
        self.ids = torch.zeros((rows, self.idw), dtype=torch.int32)
        self.nk = torch.zeros((rows,), dtype=torch.int32)
        self.sparse = torch.zeros((rows,), dtype=torch.int32)


def _populate_mock_qsa_row(
    scratch: MockAttnScratch,
    row: int,
    end: int,
    *,
    seed: int = 0,
    overlap_recent: int = 128,
) -> None:
    """Fill ``scratch`` row ``row`` like SparkFold's ``_select`` (top blocks + tail, sorted ascending)."""
    ratio = scratch.ratio
    top = scratch.budget // ratio
    complete = end // ratio
    if complete <= top:
        scratch.nk[row] = end
        scratch.sparse[row] = 0
        return

    rng = torch.Generator().manual_seed(seed + row * 997 + end)
    # Force attention-sink blocks + optional overlap near the tail + random distant blocks.
    sink_blocks = [0, 1]
    recent_block_count = min(overlap_recent // ratio, max(0, complete - len(sink_blocks)))
    recent_blocks = list(range(complete - recent_block_count, complete))
    chosen_set = set(sink_blocks) | set(recent_blocks)

    need = top - len(chosen_set)
    if need > 0:
        pool_hi = max(len(sink_blocks), complete - recent_block_count)
        candidates = torch.randperm(pool_hi, generator=rng).tolist()
        for b in candidates:
            if b not in chosen_set:
                chosen_set.add(b)
                if len(chosen_set) == top:
                    break

    blocks = sorted(chosen_set)[:top]
    keys = [b * ratio + k for b in blocks for k in range(ratio)]
    tail = list(range(ratio * complete, end))
    keys.extend(tail)
    nk = len(keys)
    assert nk <= scratch.idw
    scratch.ids[row].zero_()
    scratch.ids[row, :nk] = torch.tensor(keys, dtype=torch.int32)
    scratch.nk[row] = nk
    scratch.sparse[row] = 1


def _assert_guided_row_invariants(
    ids_row: torch.Tensor,
    nk: int,
    sparse: int,
    *,
    end: int,
    max_keys: int,
    idw: int,
    local_window: int,
) -> None:
    assert sparse == 1
    assert 1 <= nk <= max_keys <= idw
    keys = ids_row[:nk]
    # Strict causality: 0 <= k < end
    assert int(keys.min().item()) >= 0
    assert int(keys.max().item()) < end
    # Strictly ascending (simultaneously enforces strict uniqueness and sorted order)
    if nk > 1:
        assert bool((keys[1:] > keys[:-1]).all().item())
    # Exact preservation of the recent local window [recent_start, end)
    eff_local = min(local_window, max_keys, end)
    if eff_local > 0:
        expected_recent = torch.arange(end - eff_local, end, dtype=torch.int32)
        assert torch.equal(keys[nk - eff_local : nk], expected_recent)
    # Trailing slots cleanly zeroed
    if nk < idw:
        assert bool((ids_row[nk:] == 0).all().item())


# ---------------------------------------------------------------------------
# 1. Config & env parsing / validation
# ---------------------------------------------------------------------------


def test_config_from_env_defaults_disabled_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "TF_MTP_QSA_GUIDE",
        "TF_QSA_GUIDE_LAYER",
        "TF_MTP_QSA_GUIDE_WIDTH",
        "TF_MTP_QSA_GUIDE_LOCAL",
        "TF_MTP_QSA_GUIDE_MIN_CONTEXT",
        "TF_MTP_QSA_GUIDE_STRICT_CAP",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = QSAGuideConfig.from_env()
    assert cfg.enabled is False
    assert cfg.guide_layer is None
    assert cfg.distant_width == DEFAULT_DISTANT_WIDTH == 1536
    assert cfg.local_window == DEFAULT_LOCAL_WINDOW == 512
    assert cfg.min_context == DEFAULT_MIN_CONTEXT == 65536
    assert cfg.strict_scratch_cap is True

    # Dynamic resolution of penultimate full-attention layer across architectures
    hybrid48_lt = ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(48)]
    assert resolve_guide_layer(hybrid48_lt) == 43
    assert cfg.resolved_guide_layer(layer_types=hybrid48_lt) == 43
    gemma4_prof = ArchProfile.from_preset("gemma4")
    assert resolve_guide_layer(gemma4_prof) == 29
    gpt_oss_prof = ArchProfile.from_preset("gpt_oss")
    assert resolve_guide_layer(gpt_oss_prof) == 33
    assert resolve_guide_layer({"num_hidden_layers": 24}) == 22

    monkeypatch.setenv("TF_MTP_QSA_GUIDE", "1")
    monkeypatch.setenv("TF_QSA_GUIDE_LAYER", "39")
    monkeypatch.setenv("TF_MTP_QSA_GUIDE_WIDTH", "2048")
    monkeypatch.setenv("TF_MTP_QSA_GUIDE_LOCAL", "14336")
    monkeypatch.setenv("TF_MTP_QSA_GUIDE_MIN_CONTEXT", "98304")
    monkeypatch.setenv("TF_MTP_QSA_GUIDE_STRICT_CAP", "0")

    cfg2 = QSAGuideConfig.from_env()
    assert cfg2.enabled is True
    assert cfg2.guide_layer == 39
    assert cfg2.distant_width == 2048
    assert cfg2.local_window == 14336
    assert cfg2.min_context == 98304
    assert cfg2.strict_scratch_cap is False


@pytest.mark.parametrize(
    "env",
    [
        {"TF_MTP_QSA_GUIDE_WIDTH": "2049"},
        {"TF_MTP_QSA_GUIDE_WIDTH": "4096"},
        {"TF_MTP_QSA_GUIDE_WIDTH": "0"},
        {"TF_MTP_QSA_GUIDE_WIDTH": "-1"},
        {"TF_MTP_QSA_GUIDE_LOCAL": "-1"},
        {"TF_QSA_GUIDE_LAYER": "-1"},
        {"TF_MTP_QSA_GUIDE_MIN_CONTEXT": "-10"},
        {"TF_MTP_QSA_GUIDE": "maybe"},
        {"TF_MTP_QSA_GUIDE_WIDTH": "not_an_int"},
    ],
)
def test_config_validation_rejects_invalid_values(env: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        QSAGuideConfig.from_env(env)


def test_config_wide_mode_preset_and_effective_widths() -> None:
    wide = QSAGuideConfig.wide_mode()
    assert wide.enabled is True
    assert wide.distant_width == WIDE_DISTANT_WIDTH == 2048
    assert wide.local_window == WIDE_LOCAL_WINDOW == 14336
    # On expanded budget=16384, ratio=4 -> max_keys = 16387: fits full wide mode
    assert wide.effective_widths(16387) == (2048, 14336)
    # On stock scratch max_keys = 2051:
    cfg = QSAGuideConfig(enabled=True, distant_width=2048, local_window=512, strict_scratch_cap=True)
    assert cfg.effective_widths(2051) == (1539, 512)
    assert sum(cfg.effective_widths(2051)) == 2051


# ---------------------------------------------------------------------------
# 2. Guard checks (stash & guide)
# ---------------------------------------------------------------------------


def test_guards_skip_stashing_and_guiding() -> None:
    enabled_cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    disabled_cfg = QSAGuideConfig(enabled=False, guide_layer=43)

    # Positive baseline
    assert should_stash(enabled_cfg, 43, prefill=False, mtp=False, has_images=False, context_len=65537) is True

    # Each negative guard individually
    assert should_stash(disabled_cfg, 43, prefill=False, mtp=False, has_images=False, context_len=100_000) is False
    assert should_stash(enabled_cfg, 43, prefill=False, mtp=False, has_images=False, context_len=65536) is False
    assert should_stash(enabled_cfg, 43, prefill=False, mtp=False, has_images=False, context_len=4096) is False
    assert should_stash(enabled_cfg, 43, prefill=True, mtp=False, has_images=False, context_len=100_000) is False
    assert should_stash(enabled_cfg, 43, prefill=False, mtp=True, has_images=False, context_len=100_000) is False
    assert should_stash(enabled_cfg, 47, prefill=False, mtp=False, has_images=False, context_len=100_000) is False
    assert should_stash(enabled_cfg, 39, prefill=False, mtp=False, has_images=False, context_len=100_000) is False
    assert should_stash(enabled_cfg, 43, prefill=False, mtp=False, has_images=True, context_len=100_000) is False

    # End-to-end guard behavior on stash_verify_selection + apply_guided_draft_attention
    scratch = MockAttnScratch(rows=4)
    _populate_mock_qsa_row(scratch, 0, end=80_000, seed=7)
    st = QSAGuideState()

    # Disabled: neither stashes nor touches state
    assert stash_verify_selection(st, scratch, row_idx=0, context_len=80_000, layer_idx=43, cfg=disabled_cfg) is False
    assert st.guide_ids is None and st.guide_len == 0

    # Valid stash at layer 43
    assert stash_verify_selection(st, scratch, row_idx=0, context_len=80_000, layer_idx=43, cfg=enabled_cfg) is True
    assert st.is_valid(80_000, 65536) is True
    saved_ids = st.guide_ids.clone()
    saved_len = st.guide_len

    # Later layer 47 (or prefill/mtp/vision/short-ctx) must NOT overwrite or invalidate layer 43's stash
    scratch_47 = MockAttnScratch(rows=4)
    _populate_mock_qsa_row(scratch_47, 0, end=80_000, seed=999)
    assert stash_verify_selection(st, scratch_47, row_idx=0, context_len=80_000, layer_idx=47, cfg=enabled_cfg) is False
    assert stash_verify_selection(st, scratch_47, row_idx=0, context_len=80_000, layer_idx=43, cfg=enabled_cfg, prefill=True) is False
    assert stash_verify_selection(st, scratch_47, row_idx=0, context_len=80_000, layer_idx=43, cfg=enabled_cfg, mtp=True) is False
    assert stash_verify_selection(st, scratch_47, row_idx=0, context_len=80_000, layer_idx=43, cfg=enabled_cfg, has_images=True) is False
    assert stash_verify_selection(st, scratch_47, row_idx=0, context_len=65536, layer_idx=43, cfg=enabled_cfg) is False
    assert st.guide_len == saved_len
    assert torch.equal(st.guide_ids, saved_ids)

    # Guide guards
    mtp_scratch = MockAttnScratch(rows=4)
    assert should_guide(disabled_cfg, st, prefill=False, mtp=True, has_images=False, host_pos=80_000) is False
    assert should_guide(enabled_cfg, st, prefill=True, mtp=True, has_images=False, host_pos=80_000) is False
    assert should_guide(enabled_cfg, st, prefill=False, mtp=False, has_images=False, host_pos=80_000) is False
    assert should_guide(enabled_cfg, st, prefill=False, mtp=True, has_images=True, host_pos=80_000) is False
    assert should_guide(enabled_cfg, st, prefill=False, mtp=True, has_images=False, host_pos=65536) is False
    assert should_guide(enabled_cfg, st, prefill=False, mtp=True, has_images=False, host_pos=65537) is True

    assert apply_guided_draft_attention(st, mtp_scratch, pos0=80_000, rows=1, has_images=False, cfg=disabled_cfg) is False
    assert apply_guided_draft_attention(st, mtp_scratch, pos0=80_000, rows=1, has_images=True, cfg=enabled_cfg) is False
    assert apply_guided_draft_attention(st, mtp_scratch, pos0=65536, rows=1, has_images=False, cfg=enabled_cfg) is False
    assert apply_guided_draft_attention(st, mtp_scratch, pos0=80_000, rows=1, has_images=False, cfg=enabled_cfg, prefill=True) is False
    assert apply_guided_draft_attention(st, mtp_scratch, pos0=80_000, rows=1, has_images=False, cfg=enabled_cfg, mtp=False) is False
    assert st.hits == 0
    assert st.misses == 2  # has_images=True and pos0=65536


# ---------------------------------------------------------------------------
# 3. QSAGuideState lifecycle & verify row selection
# ---------------------------------------------------------------------------


def test_guide_state_clone_copy_from_and_reset() -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    scratch = MockAttnScratch(rows=4)
    _populate_mock_qsa_row(scratch, 2, end=90_000, seed=11)

    st = QSAGuideState()
    assert not st.is_valid(90_000, cfg.min_context)
    assert stash_verify_selection(st, scratch, row_idx=2, context_len=90_000, layer_idx=43, cfg=cfg) is True
    orig_ptr = st.guide_ids.data_ptr()

    cloned = st.clone()
    assert cloned.guide_ids is not None
    assert cloned.guide_ids.data_ptr() != orig_ptr
    assert torch.equal(cloned.guide_ids, st.guide_ids)
    assert cloned.guide_len == st.guide_len
    assert cloned.captured_pos == 90_000
    assert cloned.layer_id == 43

    # Mutating clone does not affect original
    cloned.guide_ids[0] = 123456
    cloned.hits = 7
    assert int(st.guide_ids[0].item()) != 123456
    assert st.hits == 0

    # copy_from reuses matching storage address in place
    dst = QSAGuideState(guide_ids=torch.zeros_like(st.guide_ids))
    dst_ptr = dst.guide_ids.data_ptr()
    dst.copy_from(st)
    assert dst.guide_ids.data_ptr() == dst_ptr
    assert torch.equal(dst.guide_ids, st.guide_ids)
    assert dst.guide_len == st.guide_len

    # reset(keep_storage=True) preserves pointer for CUDA graphs while invalidating
    st.reset(keep_storage=True)
    assert st.guide_ids is not None
    assert st.guide_ids.data_ptr() == orig_ptr
    assert st.guide_len == 0
    assert not st.is_valid(90_000, cfg.min_context)

    # Full reset clears storage too
    st.reset()
    assert st.guide_ids is None
    assert st.guide_len == 0
    assert st.hits == 0 and st.misses == 0


def test_stash_does_not_mutate_scratch_and_handles_multi_row_windows() -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    scratch = MockAttnScratch(rows=5)
    for r in range(5):
        _populate_mock_qsa_row(scratch, r, end=70_000 + r, seed=100 + r)

    ids_before = scratch.ids.clone()
    nk_before = scratch.nk.clone()
    sparse_before = scratch.sparse.clone()

    # Accepted count = 3 -> selects row min(3 - 1, 5 - 1) = 2
    st = QSAGuideState()
    assert stash_verify_selection(st, scratch, accepted_count=3, rows=5, context_len=70_002, layer_idx=43, cfg=cfg) is True
    assert st.guide_len == int(scratch.nk[2].item())
    assert torch.equal(st.guide_ids[: st.guide_len], scratch.ids[2, : st.guide_len])

    # Accepted count > rows clamps to rows - 1
    assert stash_verify_selection(st, scratch, accepted_count=9, rows=4, context_len=70_003, layer_idx=43, cfg=cfg) is True
    assert torch.equal(st.guide_ids[: st.guide_len], scratch.ids[3, : st.guide_len])

    # Default row_idx=None, accepted_count=None picks latest row (rows - 1)
    assert stash_verify_selection(st, scratch, rows=5, context_len=70_004, layer_idx=43, cfg=cfg) is True
    assert torch.equal(st.guide_ids[: st.guide_len], scratch.ids[4, : st.guide_len])

    # Scratch completely untouched
    assert torch.equal(scratch.ids, ids_before)
    assert torch.equal(scratch.nk, nk_before)
    assert torch.equal(scratch.sparse, sparse_before)

    # Out-of-bounds explicit row_idx raises IndexError
    with pytest.raises(IndexError):
        stash_verify_selection(st, scratch, row_idx=5, rows=5, context_len=70_004, layer_idx=43, cfg=cfg)


def test_two_stage_graph_safe_capture_and_finalize() -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    scratch = MockAttnScratch(rows=8)
    for r in range(4):
        _populate_mock_qsa_row(scratch, r, end=80_000 + r, seed=200 + r)

    st = QSAGuideState()
    # Stage 1 at Layer 43 (zero-sync copy of all 4 verify rows)
    assert capture_verify_window(st, scratch, rows=4, layer_idx=43, cfg=cfg, context_len=80_004) is True
    assert st._window_ids is not None
    win_ptr = st._window_ids.data_ptr()
    expected_row1 = scratch.ids[1, : int(scratch.nk[1].item())].clone()

    # Simulate Layer 47 overwriting scratch.ids/nk/sparse before commit()
    scratch.ids.fill_(777)
    scratch.nk.fill_(10)
    scratch.sparse.zero_()

    # Stage 2 in commit() once sampling determines keep=2 -> row_idx=1
    assert finalize_verify_window(st, accepted_count=2, context_len=80_002, cfg=cfg) is True
    assert st.guide_len == expected_row1.numel()
    assert torch.equal(st.guide_ids[: st.guide_len], expected_row1)

    # Re-capturing a different window size (rows=2 <= max_rows=8) preserves buffer address
    for r in range(2):
        _populate_mock_qsa_row(scratch, r, end=80_010 + r, seed=300 + r)
    assert capture_verify_window(st, scratch, rows=2, layer_idx=43, cfg=cfg, context_len=80_012) is True
    assert st._window_ids.data_ptr() == win_ptr


# ---------------------------------------------------------------------------
# 4. Causality, uniqueness, ascending order, and nk <= idw across contexts & rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ctx", [65537, 100_000, 250_000, 262_144])
@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_invariants_across_long_contexts_and_multi_row_draft_windows(ctx: int, rows: int) -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43, distant_width=1536, local_window=512, min_context=65536)
    verify_scratch = MockAttnScratch(rows=4, capacity=max(262_144 + 16, ctx + 16))
    # Simulate verify window whose accepted row is at pos = ctx + rows - 1 (has keys >= ctx + 1,
    # non-causal for absorb row 0!)
    _populate_mock_qsa_row(verify_scratch, rows - 1, end=ctx + rows, seed=42 + ctx, overlap_recent=256)

    st = QSAGuideState()
    assert stash_verify_selection(
        st, verify_scratch, row_idx=rows - 1, context_len=ctx + rows, layer_idx=43, cfg=cfg
    ) is True

    mtp_scratch = MockAttnScratch(rows=4, capacity=max(262_144 + 16, ctx + 16))
    # Fill mtp_scratch with sentinel garbage to ensure full in-place overwrite
    mtp_scratch.ids.fill_(999_999)
    mtp_scratch.nk.fill_(999)
    mtp_scratch.sparse.zero_()

    ok = apply_guided_draft_attention(st, mtp_scratch, pos0=ctx, rows=rows, has_images=False, cfg=cfg)
    assert ok is True
    assert st.hits == 1

    max_k = scratch_max_keys(mtp_scratch, strict=True)
    assert max_k == 2051

    for r in range(rows):
        _assert_guided_row_invariants(
            mtp_scratch.ids[r],
            int(mtp_scratch.nk[r].item()),
            int(mtp_scratch.sparse[r].item()),
            end=ctx + r + 1,
            max_keys=max_k,
            idw=mtp_scratch.idw,
            local_window=cfg.local_window,
        )


# ---------------------------------------------------------------------------
# 5. Deduplication, recent-window overlap, strict cap trimming, and wide mode
# ---------------------------------------------------------------------------


def test_deduplication_with_partial_recent_overlap_and_dirty_inputs() -> None:
    pos0 = 70_000
    rows = 2
    local_window = 512
    distant_width = 1536
    max_keys = 2051
    # Row 0: end = 70001, recent = [69489, 70001)
    # Row 1: end = 70002, recent = [69490, 70002)
    # Build guide with:
    # - 1000 unique distant keys < 69489
    # - key 69489 (in row 0's recent window, but DISTANT for row 1!)
    # - 100 keys overlapping [69500, 69600)
    # - duplicates of earlier distant keys
    # - negative invalid sentinel and non-causal key >= 70002
    distant_1000 = list(range(0, 60_000, 60))[:1000]
    boundary_key = [69489]
    overlap_100 = list(range(69500, 69600))
    dirty = distant_1000 + boundary_key + overlap_100 + [0, 60, 120, -5, 70_005, 70_010]
    guide_ids = torch.tensor(dirty, dtype=torch.int32)

    ids, nk, sparse = build_guided_key_indices(
        guide_ids,
        guide_ids.numel(),
        pos0=pos0,
        rows=rows,
        max_keys=max_keys,
        distant_width=distant_width,
        local_window=local_window,
        idw=2052,
    )

    # Row 0: exactly 1000 distant + 512 recent = 1512 (boundary_key 69489 is inside recent -> deduplicated!)
    assert int(nk[0].item()) == 1000 + 512
    _assert_guided_row_invariants(
        ids[0], int(nk[0].item()), int(sparse[0].item()), end=70_001, max_keys=max_keys, idw=2052, local_window=512
    )
    assert torch.equal(ids[0, :1000], torch.tensor(distant_1000, dtype=torch.int32))

    # Row 1: exactly 1001 distant (including 69489!) + 512 recent = 1513
    assert int(nk[1].item()) == 1001 + 512
    _assert_guided_row_invariants(
        ids[1], int(nk[1].item()), int(sparse[1].item()), end=70_002, max_keys=max_keys, idw=2052, local_window=512
    )
    assert int(ids[1, 1000].item()) == 69489


def test_unsorted_priority_preserved_when_trimming_to_distant_width() -> None:
    # Simulate score-ordered (highest importance first) guide keys exceeding distant_width=4
    guide_ids = torch.tensor([5000, 100, 5000, 99990, 3000, 200, 1000, 50], dtype=torch.int32)
    ids, nk, sparse = build_guided_key_indices(
        guide_ids,
        guide_ids.numel(),
        pos0=100_000,
        rows=1,
        max_keys=20,
        distant_width=4,
        local_window=10,
    )
    # Recent window: [99991, 100001). Key 99990 < 99991 is valid distant.
    # First 4 unique valid distant keys in input priority order: {5000, 100, 99990, 3000}.
    # Output must be strictly sorted ascending: [100, 3000, 5000, 99990] + [99991..100000]
    assert int(nk[0].item()) == 14
    assert int(sparse[0].item()) == 1
    expected = [100, 3000, 5000, 99990] + list(range(99991, 100_001))
    assert ids[0, :14].tolist() == expected


def test_strict_scratch_cap_trimming_and_wide_mode() -> None:
    # (a) Stock AttnScratch (max_keys=2051) with distant_width=2048 + local_window=512 > 2051:
    #     strict_scratch_cap=True trims distant to 1539 and preserves full 512 local window.
    cfg_trim = QSAGuideConfig(enabled=True, distant_width=2048, local_window=512, strict_scratch_cap=True)
    stock = MockAttnScratch(rows=2, capacity=131_072, budget=2048, ratio=4)
    st = QSAGuideState(
        guide_ids=torch.arange(0, 4096, 2, dtype=torch.int32),  # 2048 distant keys all < 4096
        guide_len=2048,
        captured_pos=80_000,
        layer_id=43,
    )
    assert apply_guided_draft_attention(st, stock, pos0=80_000, rows=2, has_images=False, cfg=cfg_trim) is True
    for r in range(2):
        assert int(stock.nk[r].item()) == 2051  # 1539 distant + 512 local
        _assert_guided_row_invariants(
            stock.ids[r], 2051, int(stock.sparse[r].item()), end=80_001 + r, max_keys=2051, idw=2052, local_window=512
        )

    # (b) Patch-0005 wide mode (distant=2048, local=14336) on expanded AttnScratch (budget=16384, ratio=4)
    cfg_wide = QSAGuideConfig.wide_mode(enabled=True)
    expanded = MockAttnScratch(rows=2, capacity=262_144, budget=16384, ratio=4)
    assert scratch_max_keys(expanded, strict=True) == 16387
    assert apply_guided_draft_attention(st, expanded, pos0=100_000, rows=2, has_images=False, cfg=cfg_wide) is True
    for r in range(2):
        assert int(expanded.nk[r].item()) == 2048 + 14336 == 16384
        _assert_guided_row_invariants(
            expanded.ids[r],
            16384,
            int(expanded.sparse[r].item()),
            end=100_001 + r,
            max_keys=16387,
            idw=16388,
            local_window=14336,
        )

    # (c) strict_scratch_cap=False allows oversized ids buffer even when budget=2048
    cfg_wide_unstrict = QSAGuideConfig.wide_mode(enabled=True, strict_scratch_cap=False)
    custom = MockAttnScratch(rows=1, capacity=262_144, budget=2048, ratio=4, idw=16388)
    assert apply_guided_draft_attention(st, custom, pos0=100_000, rows=1, has_images=False, cfg=cfg_wide_unstrict) is True
    assert int(custom.nk[0].item()) == 16384


def test_varying_recent_window_small_pos0_and_zero_local_window() -> None:
    # Small pos0 < local_window exercises varying recent lengths across rows (trash-column path)
    guide_ids = torch.tensor([0, 1], dtype=torch.int32)
    ids, nk, sparse = build_guided_key_indices(
        guide_ids, 2, pos0=2, rows=4, max_keys=6, distant_width=2, local_window=5
    )
    assert nk.tolist() == [3, 4, 5, 6]
    assert sparse.tolist() == [1, 1, 1, 1]
    assert ids[0, :3].tolist() == [0, 1, 2]
    assert ids[1, :4].tolist() == [0, 1, 2, 3]
    assert ids[2, :5].tolist() == [0, 1, 2, 3, 4]
    assert ids[3, :6].tolist() == [0, 1, 2, 3, 4, 5]

    # local_window == 0 uses purely distant causal keys
    cfg_zero_local = QSAGuideConfig(enabled=True, distant_width=4, local_window=0)
    st = QSAGuideState(
        guide_ids=torch.tensor([10, 20, 30, 80_005], dtype=torch.int32),
        guide_len=4,
        captured_pos=80_000,
        layer_id=43,
    )
    scratch = MockAttnScratch(rows=1)
    assert apply_guided_draft_attention(st, scratch, pos0=80_000, rows=1, has_images=False, cfg=cfg_zero_local) is True
    assert int(scratch.nk[0].item()) == 3
    assert scratch.ids[0, :3].tolist() == [10, 20, 30]

    # int64 guide_ids input is safely cast to int32 without mutating input
    guide_i64 = torch.tensor([5, 100, 100, 500], dtype=torch.int64)
    ids, nk, sparse = build_guided_key_indices(
        guide_i64, 4, pos0=70_000, rows=1, max_keys=2051, distant_width=1536, local_window=16
    )
    assert guide_i64.dtype == torch.int64
    assert ids.dtype == torch.int32 and nk.dtype == torch.int32 and sparse.dtype == torch.int32
    assert int(nk[0].item()) == 3 + 16
    assert ids[0, :3].tolist() == [5, 100, 500]

    # rows == 0 returns empty int32 tensors with requested idw
    e_ids, e_nk, e_sp = build_guided_key_indices(
        guide_ids, 2, pos0=70_000, rows=0, max_keys=2051, distant_width=1536, local_window=512, idw=2052
    )
    assert e_ids.shape == (0, 2052) and e_nk.shape == (0,) and e_sp.shape == (0,)

    # wide local_window > stock max_keys under strict_scratch_cap=True cleanly caps to stock max_keys
    cfg_wide_on_stock = QSAGuideConfig.wide_mode(enabled=True, strict_scratch_cap=True)
    stock = MockAttnScratch(rows=1, capacity=131_072, budget=2048, ratio=4)
    assert apply_guided_draft_attention(st, stock, pos0=80_000, rows=1, has_images=False, cfg=cfg_wide_on_stock) is True
    assert int(stock.nk[0].item()) == 2051
    _assert_guided_row_invariants(
        stock.ids[0], 2051, int(stock.sparse[0].item()), end=80_001, max_keys=2051, idw=2052, local_window=14336
    )


# ---------------------------------------------------------------------------
# 6. Boundary fallbacks (guide_len == 0, sparse == 0, qsa == False, empty causal)
# ---------------------------------------------------------------------------


def test_boundary_fallbacks_return_false_cleanly() -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    mtp_scratch = MockAttnScratch(rows=2)
    mtp_scratch.ids.fill_(42)

    # 1. guide_len == 0 falls back cleanly without mutating scratch
    st_empty = QSAGuideState(guide_ids=torch.zeros((2052,), dtype=torch.int32), guide_len=0, captured_pos=80_000, layer_id=43)
    assert apply_guided_draft_attention(st_empty, mtp_scratch, pos0=80_000, rows=1, has_images=False, cfg=cfg) is False
    assert st_empty.misses == 1
    assert bool((mtp_scratch.ids == 42).all().item())

    # 2. Stashed sparse == 0 returns False and invalidates prior guide so apply falls back
    verify_scratch = MockAttnScratch(rows=2)
    _populate_mock_qsa_row(verify_scratch, 0, end=80_000, seed=5)
    st = QSAGuideState()
    assert stash_verify_selection(st, verify_scratch, row_idx=0, context_len=80_000, layer_idx=43, cfg=cfg) is True
    assert st.is_valid(80_000, cfg.min_context) is True

    # Now verify row is dense (sparse == 0)
    verify_scratch.sparse[0] = 0
    assert stash_verify_selection(st, verify_scratch, row_idx=0, context_len=80_001, layer_idx=43, cfg=cfg) is False
    assert st.guide_len == 0
    assert apply_guided_draft_attention(st, mtp_scratch, pos0=80_001, rows=1, has_images=False, cfg=cfg) is False

    # 3. nk == 0 returns False
    verify_scratch.sparse[0] = 1
    verify_scratch.nk[0] = 0
    assert stash_verify_selection(st, verify_scratch, row_idx=0, context_len=80_001, layer_idx=43, cfg=cfg) is False

    # 4. scratch.qsa == False (short capacity <= budget) falls back
    dense_scratch = MockAttnScratch(rows=2, capacity=1024, budget=2048)
    _populate_mock_qsa_row(verify_scratch, 0, end=80_000, seed=5)
    assert stash_verify_selection(st, verify_scratch, row_idx=0, context_len=80_000, layer_idx=43, cfg=cfg) is True
    assert apply_guided_draft_attention(st, dense_scratch, pos0=80_000, rows=1, has_images=False, cfg=cfg) is False

    # 5. local_window == 0 when every stashed key is non-causal (>= end) safely falls back
    cfg_no_local = QSAGuideConfig(enabled=True, distant_width=4, local_window=0)
    st_future = QSAGuideState(
        guide_ids=torch.tensor([90_000, 90_001], dtype=torch.int32),
        guide_len=2,
        captured_pos=90_002,
        layer_id=43,
    )
    assert apply_guided_draft_attention(st_future, mtp_scratch, pos0=80_000, rows=1, has_images=False, cfg=cfg_no_local) is False


# ---------------------------------------------------------------------------
# 7. Multi-stream batch helpers (attn_multi integration)
# ---------------------------------------------------------------------------


def test_multi_stream_batch_stash_capture_and_apply() -> None:
    cfg = QSAGuideConfig(enabled=True, guide_layer=43)
    # 3 concurrent streams:
    # - Stream 0: long text (pos=100_000, 3 rows) -> eligible
    # - Stream 1: short text (pos=4_096, 2 rows)  -> ineligible (<= 65536)
    # - Stream 2: long vision (pos=120_000, 2 rows, image_positions set) -> ineligible
    st0 = SimpleNamespace(pos=100_000, mtp_len=100_000, image_positions=None, qsa_guide=QSAGuideState())
    st1 = SimpleNamespace(pos=4_096, mtp_len=4_096, image_positions=None, qsa_guide=QSAGuideState())
    st2 = SimpleNamespace(pos=120_000, mtp_len=120_000, image_positions=torch.zeros((16, 3), dtype=torch.int32), qsa_guide=QSAGuideState())
    segs = [(st0, 0, 3), (st1, 3, 5), (st2, 5, 7)]

    verify_sc = MockAttnScratch(rows=7, capacity=262_144)
    for r in range(3):
        _populate_mock_qsa_row(verify_sc, r, end=100_001 + r, seed=10 + r)
    for r in range(2):
        _populate_mock_qsa_row(verify_sc, 3 + r, end=4_097 + r, seed=20 + r)
    for r in range(2):
        _populate_mock_qsa_row(verify_sc, 5 + r, end=120_001 + r, seed=30 + r)

    # Direct multi-stream stash with per-stream accepted counts
    stashed = stash_verify_selection_multi(segs, verify_sc, layer_idx=43, cfg=cfg, accepted_counts=[2, 2, 1])
    assert stashed == [True, False, False]
    assert st0.qsa_guide.guide_len == int(verify_sc.nk[1].item())
    assert torch.equal(st0.qsa_guide.guide_ids[: st0.qsa_guide.guide_len], verify_sc.ids[1, : st0.qsa_guide.guide_len])
    assert st1.qsa_guide.guide_len == 0
    assert st2.qsa_guide.guide_len == 0

    # Multi-stream apply: only Stream 0's slice [0:3] is populated; [3:7] stay sentinel
    mtp_sc = MockAttnScratch(rows=7, capacity=262_144)
    mtp_sc.ids.fill_(555)
    applied = apply_guided_draft_attention_multi(segs, mtp_sc, cfg=cfg)
    assert applied == [True, False, False]
    for r in range(3):
        _assert_guided_row_invariants(
            mtp_sc.ids[r],
            int(mtp_sc.nk[r].item()),
            int(mtp_sc.sparse[r].item()),
            end=100_001 + r,
            max_keys=2051,
            idw=2052,
            local_window=512,
        )
    assert bool((mtp_sc.ids[3:] == 555).all().item())

    # Two-stage capture_verify_window_multi + per-stream finalize_verify_window
    st0.qsa_guide.reset()
    captured = capture_verify_window_multi(segs, verify_sc, layer_idx=43, cfg=cfg)
    assert captured == [True, False, False]
    assert finalize_verify_window(st0.qsa_guide, accepted_count=3, context_len=100_003, cfg=cfg) is True
    assert torch.equal(st0.qsa_guide.guide_ids[: st0.qsa_guide.guide_len], verify_sc.ids[2, : st0.qsa_guide.guide_len])


# ---------------------------------------------------------------------------
# 8. Mock exact-verification end-to-end test: guided == unguided == serial
# ---------------------------------------------------------------------------


@dataclass
class _MockEngineStats:
    tokens: list[int]
    mtp_qsa_select_calls: int
    mtp_guided_calls: int
    drafts_proposed: list[list[int]]
    keeps: list[int]


def _keyed_sample_token(logits: torch.Tensor, position: int, *, seed: int, temperature: float) -> int:
    """Position-keyed sampler mirroring SparkFold's exact_sampling invariant (same position + logits => same token)."""
    if temperature <= 0.0:
        return int(logits.argmax(dim=-1).item())
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    # Deterministic uniform draw keyed solely by (seed, position)
    digest = hashlib.blake2b(f"{seed}:{position}".encode(), digest_size=8).digest()
    u = int.from_bytes(digest, "little") / float(1 << 64)
    cdf = torch.cumsum(probs, dim=-1)
    idx = int(torch.searchsorted(cdf, torch.tensor(u, dtype=torch.float32)).item())
    return min(idx, logits.numel() - 1)


def _exact_target_logits(history: Sequence[int], vocab: int) -> torch.Tensor:
    """Deterministic target-model logits depending ONLY on the exact causal token history."""
    h = 0x9E3779B97F4A7C15
    # Hash length + suffix window + early sink token so every position has rich deterministic logits
    for tok in (len(history), history[0], *history[-16:]):
        h = ((h ^ (int(tok) + 0x517CC1B727220A95)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
    gen = torch.Generator().manual_seed(h & ((1 << 63) - 1))
    return torch.randn((vocab,), generator=gen)


def _mock_mtp_draft_logits(
    history: Sequence[int],
    selected_keys: torch.Tensor,
    nk: int,
    vocab: int,
    *,
    guided: bool,
) -> torch.Tensor:
    """Mock MTP draft head whose logits depend on its attended key set (so guided & unguided can diverge)."""
    base = _exact_target_logits(history, vocab).clone()
    # Perturb draft logits based on a deterministic summary of the attended keys:
    # guided and unguided pick different distant keys -> sometimes propose different drafts!
    key_sum = int(selected_keys[:nk].to(torch.int64).sum().item())
    gen = torch.Generator().manual_seed((key_sum ^ (0xA5A5 if guided else 0x5A5A)) & ((1 << 63) - 1))
    noise = torch.randn((vocab,), generator=gen) * 1.1
    return base + noise


def _run_mock_spec_decode(
    prompt_len: int,
    gen_count: int,
    *,
    cfg: QSAGuideConfig,
    depth: int = 4,
    vocab: int = 64,
    temperature: float = 0.0,
    seed: int = 1234,
) -> _MockEngineStats:
    """Simulate SparkFold's ``decode.mtp_decode`` with Layer-43 capture, Layer-47 overwrite, commit, and MTP draft."""
    # Lightweight committed token history (only indices near start and end change; initialize deterministically)
    history = [(i * 13 + 7) % vocab for i in range(prompt_len)]
    pos = prompt_len
    mtp_len = prompt_len - 1
    mtp_drafted = 0

    buf_attn = MockAttnScratch(rows=depth + 1, capacity=prompt_len + gen_count + 32, budget=2048, ratio=4)
    mbuf_attn = MockAttnScratch(rows=depth + 1, capacity=prompt_len + gen_count + 32, budget=2048, ratio=4)
    guide_state = QSAGuideState()

    mtp_qsa_calls = 0
    mtp_guided_calls = 0
    drafts_proposed: list[list[int]] = []
    keeps: list[int] = []

    def run_mtp_step(mtp_rows: int, prefix_hist: Sequence[int]) -> torch.Tensor:
        nonlocal mtp_qsa_calls, mtp_guided_calls
        used_guide = apply_guided_draft_attention(
            guide_state, mbuf_attn, pos0=mtp_len, rows=mtp_rows, has_images=False, cfg=cfg
        )
        if used_guide:
            mtp_guided_calls += 1
        else:
            mtp_qsa_calls += 1
            for r in range(mtp_rows):
                _populate_mock_qsa_row(mbuf_attn, r, end=mtp_len + r + 1, seed=5000 + mtp_len)
        last_r = mtp_rows - 1
        nk_last = int(mbuf_attn.nk[last_r].item())
        _assert_guided_row_invariants(
            mbuf_attn.ids[last_r],
            nk_last,
            int(mbuf_attn.sparse[last_r].item()),
            end=mtp_len + mtp_rows,
            max_keys=scratch_max_keys(mbuf_attn, strict=True),
            idw=mbuf_attn.idw,
            local_window=cfg.local_window if used_guide else 0,
        )
        return _mock_mtp_draft_logits(prefix_hist, mbuf_attn.ids[last_r], nk_last, vocab, guided=used_guide)

    # First token from prefill
    first_logits = _exact_target_logits(history, vocab)
    pending = _keyed_sample_token(first_logits, pos, seed=seed, temperature=temperature)
    out = [pending]

    def make_drafts(absorb_tokens: list[int], n_draft: int) -> list[int]:
        nonlocal mtp_len, mtp_drafted
        if mtp_drafted:
            mtp_len -= mtp_drafted
            mtp_drafted = 0
        # Absorb step
        chain_hist = list(history) + [out[-1]]
        logits = run_mtp_step(len(absorb_tokens), chain_hist)
        mtp_len += len(absorb_tokens)

        drafts: list[int] = []
        for j in range(n_draft):
            d = _keyed_sample_token(logits, pos + 1 + j, seed=seed, temperature=temperature)
            drafts.append(d)
            if j + 1 < n_draft:
                chain_hist.append(d)
                logits = run_mtp_step(1, chain_hist)
                mtp_len += 1
                mtp_drafted += 1
        drafts_proposed.append(list(drafts))
        return drafts

    drafts = make_drafts([pending], min(depth, gen_count - len(out)))

    while len(out) < gen_count:
        verify_tokens = [out[-1]] + drafts
        R = len(verify_tokens)

        # Target verify forward across layers 0..47 (simulate QSA at layer 43 then layer 47 overwrite)
        for layer_idx in (43, 47):
            for r in range(R):
                _populate_mock_qsa_row(buf_attn, r, end=pos + r + 1, seed=10_000 + layer_idx * 100 + pos)
            capture_verify_window(guide_state, buf_attn, rows=R, layer_idx=layer_idx, cfg=cfg, context_len=pos + R)

        # Exact target verification logits for every row in the window
        sampled: list[int] = []
        running_hist = list(history)
        for r, tok in enumerate(verify_tokens):
            running_hist.append(tok)
            row_logits = _exact_target_logits(running_hist, vocab)
            sampled.append(_keyed_sample_token(row_logits, pos + 1 + r, seed=seed, temperature=temperature))

        keep = 1
        for i, d in enumerate(drafts):
            if sampled[i] != d:
                break
            keep += 1

        # Commit: advance committed history/pos and finalize stashed Layer-43 row min(keep - 1, R - 1)
        history.extend(verify_tokens[:keep])
        pos += keep
        finalize_verify_window(guide_state, accepted_count=keep, context_len=pos, cfg=cfg)

        keeps.append(keep)
        out.extend(sampled[:keep])
        if len(out) >= gen_count:
            break
        n = min(depth, gen_count - len(out))
        drafts = make_drafts(sampled[:keep], n)

    return _MockEngineStats(
        tokens=out[:gen_count],
        mtp_qsa_select_calls=mtp_qsa_calls,
        mtp_guided_calls=mtp_guided_calls,
        drafts_proposed=drafts_proposed,
        keeps=keeps,
    )


def _run_mock_serial_reference(
    prompt_len: int,
    gen_count: int,
    *,
    vocab: int = 64,
    temperature: float = 0.0,
    seed: int = 1234,
) -> list[int]:
    history = [(i * 13 + 7) % vocab for i in range(prompt_len)]
    pos = prompt_len
    first = _keyed_sample_token(_exact_target_logits(history, vocab), pos, seed=seed, temperature=temperature)
    out = [first]
    while len(out) < gen_count:
        history.append(out[-1])
        pos += 1
        tok = _keyed_sample_token(_exact_target_logits(history, vocab), pos, seed=seed, temperature=temperature)
        out.append(tok)
    return out


@pytest.mark.parametrize("temperature", [0.0, 0.8])
def test_exact_verification_guided_vs_unguided_identical_tokens(temperature: float) -> None:
    prompt_len = 66_000  # > min_context (65536)
    gen_count = 36

    serial = _run_mock_serial_reference(prompt_len, gen_count, temperature=temperature)
    unguided = _run_mock_spec_decode(prompt_len, gen_count, cfg=QSAGuideConfig(enabled=False, guide_layer=43), temperature=temperature)
    guided = _run_mock_spec_decode(prompt_len, gen_count, cfg=QSAGuideConfig(enabled=True, guide_layer=43), temperature=temperature)

    # 100% bit-for-bit identical target tokens across serial, unguided, and guided!
    assert guided.tokens == unguided.tokens
    assert guided.tokens == serial

    # Guided mode genuinely activated and skipped MTP qsa_select on all post-verify draft steps
    assert unguided.mtp_guided_calls == 0
    assert guided.mtp_guided_calls > 0
    assert guided.mtp_qsa_select_calls < unguided.mtp_qsa_select_calls
    # Initial pre-verify draft round runs unguided (depth=4 steps), every subsequent MTP step is guided!
    assert guided.mtp_qsa_select_calls == 4

    # Confirm guided & unguided actually diverged in at least one draft proposal (non-vacuous exact verification!)
    assert guided.drafts_proposed != unguided.drafts_proposed
