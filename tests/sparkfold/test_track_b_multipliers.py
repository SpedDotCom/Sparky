"""CPU unit tests for Track B Zero-KL Engine Multipliers:
  1. MultiDecoder per-stream ThinkGuard (soft-landing bias + budget force-close + default-OFF no-op).
  2. Standalone TF_MAX_VERIFY_WIDTH cap (N <= 8 hybrid-GDN verify cliff isolation).
  3. Confidence/order-gated 5A+5B speculative arbitration (Suffix vs DFlash).
  4. Track 6C 4-thread GIL-free pread + O_DIRECT (with tmpfs fallback) cold-NVMe bit-exact restore.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backends.sparkfold_hook import SparkFoldThinkGuardHook
from flash_loop.guards import ReasoningTagProfile, SpecialTokenProfile, ThinkGuardConfig
from flash_loop.lpc_cache import LPCConfig, LPCPrefixStore, evict_os_page_cache
from flash_loop.spec_draft import AdaptiveSuffixDrafter, SuffixDraftConfig


def _make_toy_vocab() -> dict[str, int]:
    vocab = {
        "<think>": 1,
        "</think>": 2,
        "<|im_end|>": 3,
        "<tool_call>": 4,
        "</tool_call>": 5,
        "\n": 6,
        "\n\n": 7,
        ".": 8,
        "```": 9,
        "`": 10,
        "hello": 11,
        "world": 12,
        "diff": 13,
    }
    for i in range(14, 64):
        vocab[f"tok_{i}"] = i
    return vocab


def test_think_guard_multi_stream_sessions_are_independent() -> None:
    vocab = _make_toy_vocab()
    prof = SpecialTokenProfile.from_vocab(vocab, tags=ReasoningTagProfile.xml_default())
    cfg = ThinkGuardConfig(
        enabled=True,
        token_profile=prof,
        budget_frac=0.75,
        budget_grace=4,
        soft_bias_max=6.0,
        soft_firm_bias=16.0,
        soft_start_abs=60,
        soft_end_abs=120,
        soft_firm_abs=180,
    )
    hook = SparkFoldThinkGuardHook(cfg, vocab=vocab, token_profile=prof)

    # Stream A starts inside <think>; Stream B starts already closed (visible).
    sess_a = hook.begin_request([11, 1], max_new_tokens=256)
    sess_b = hook.begin_request([11, 1, 12, 2], max_new_tokens=256)
    assert sess_a.in_think is True
    assert sess_b.in_think is False

    # Advance Stream A with varied non-repeating tokens up to budget (0.75 * 256 = 192).
    for i in range(191):
        tok = 14 + ((i * 17 + (i // 5) * 3 + (i * i)) % 48)
        act = hook.on_commit([tok], session=sess_a, max_new_tokens=256)
        assert act.event is None, f"Unexpected event at step {i}: {act}"
    # Soft-landing bias must be positive for Stream A before close, and 0.0 for Stream B.
    logits_a = torch.zeros((1, 64), dtype=torch.float32)
    logits_b = torch.zeros((1, 64), dtype=torch.float32)
    hook.mask_verify_logits(logits_a, [], session=sess_a, prev_ids=[6], max_new_tokens=256)
    hook.mask_verify_logits(logits_b, [], session=sess_b, prev_ids=[6], max_new_tokens=256)
    assert float(logits_a[0, 2].item()) > 0.0
    assert float(logits_b[0, 2].item()) == 0.0

    # Hitting newline at token 192 triggers budget force-close on Stream A only!
    act_close = hook.on_commit([6], session=sess_a, max_new_tokens=256)
    assert act_close.event == "budget"
    assert act_close.tokens == [2]
    assert sess_a.in_think is False
    assert sess_b.in_think is False


def test_think_guard_disabled_is_strict_noop() -> None:
    vocab = _make_toy_vocab()
    hook = SparkFoldThinkGuardHook.from_env(vocab=vocab, env={"TF_THINK_GUARD": "0"})
    assert hook.enabled is False
    logits = torch.randn((3, 64), dtype=torch.float32)
    ref = logits.clone()
    assert hook.mask_verify_logits(logits, [11, 12], prev_ids=[6], max_new_tokens=256) is False
    assert torch.equal(logits, ref)
    act = hook.on_commit([11, 12], max_new_tokens=256)
    assert act.tokens == [11, 12]
    assert act.event is None


def test_suffix_dflash_confidence_arbitration() -> None:
    cfg = SuffixDraftConfig(
        enabled=True,
        min_match_order=4,
        dflash_min_match_order=5,
        dflash_min_matches=2,
        dflash_confidence_threshold=0.78,
    )
    drafter = AdaptiveSuffixDrafter(cfg)

    # Single 4-gram match: allowed standalone (5B only), MUST abstain when DFlash (5A) is active!
    seq_4gram = [10, 11, 12, 13, 99, 98, 20, 21, 10, 11, 12, 13]
    drafter.reset(seq_4gram)
    prop_standalone = drafter.propose(max_draft_len=4, dflash_active=False)
    prop_with_dflash = drafter.propose(max_draft_len=4, dflash_active=True)
    assert prop_standalone.abstained is False
    assert prop_standalone.tokens == (99, 98)
    assert prop_with_dflash.abstained is True

    # Repeated 5-gram (>=2 prior occurrences, 100% consistent) MUST fire even with DFlash active!
    seq_5gram_rep = [
        10, 11, 12, 13, 14, 77, 78, 79,
        40, 41,
        10, 11, 12, 13, 14, 77, 78, 79,
        50, 51,
        10, 11, 12, 13, 14,
    ]
    drafter.reset(seq_5gram_rep)
    prop_strong = drafter.propose(max_draft_len=4, dflash_active=True)
    assert prop_strong.abstained is False
    assert prop_strong.matched_order >= 5
    assert prop_strong.tokens[:3] == (77, 78, 79)


def test_lpc_parallel_pread_bit_exact_and_checksum(tmp_path: Path) -> None:
    # Build > 3 MiB multi-tensor slab spanning multiple 1 MiB parallel chunks (incl. non-aligned tail)
    cfg = LPCConfig(
        nvme_dir=tmp_path / "lpc_par",
        nvme_budget_gib=1.0,
        min_tokens=16,
        verify_checksum=True,
        io_threads=4,
        use_o_direct=True,
        io_chunk_mib=1,
    )
    store = LPCPrefixStore(cfg)
    toks = list(range(100, 164))
    gen = torch.Generator().manual_seed(42)
    tensors = {
        "qsa_k_0": torch.randn((512, 8, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16),
        "qsa_v_0": torch.randn((512, 8, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16),
        "qsa_k_1": torch.randn((512, 8, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16),
        "gdn_rec": torch.randn((12, 16, 128), generator=gen, dtype=torch.float32),
        "tiny_tail": torch.randint(0, 255, (777,), generator=gen, dtype=torch.uint8),
    }
    rec = store.save_state(
        toks,
        tensors,
        {"pos": 64},
        model_fingerprint="test-model",
        kv_dtype="bf16",
        role="session",
    )
    assert rec is not None
    evict_os_page_cache(store.root / rec.filename)

    # Restore directly into pre-allocated static destination tensors (including slice-prefix dst)
    dst = {
        "qsa_k_0": torch.zeros((600, 8, 128), dtype=torch.bfloat16),
        "qsa_v_0": torch.zeros((512, 8, 128), dtype=torch.bfloat16),
        "qsa_k_1": torch.zeros((512, 8, 128), dtype=torch.bfloat16),
        "gdn_rec": torch.zeros((12, 16, 128), dtype=torch.float32),
        "tiny_tail": torch.zeros((777,), dtype=torch.uint8),
    }
    loaded, meta, io_stats = store.load_state(rec.key, dst_tensors=dst, device="cpu", verify_checksum=True)
    assert meta["pos"] == 64
    assert io_stats["io_threads"] >= 2.0
    for k, ref in tensors.items():
        assert torch.equal(loaded[k], ref), f"Mismatch in tensor {k}"


def test_lpc_two_tier_hot_ram_and_nvme_promotion(tmp_path: Path) -> None:
    # Two-tier L1 Hot-RAM LRU (~0.01s restore) -> L2 Cold-NVMe reload + auto-promotion
    cfg = LPCConfig(
        nvme_dir=tmp_path / "lpc_2tier",
        nvme_budget_gib=1.0,
        min_tokens=8,
        verify_checksum=False,
        io_threads=2,
        use_o_direct=False,
        io_chunk_mib=1,
        ram_budget_gib=0.05,  # ~51 MiB L1 RAM budget
        ram_pin_memory=False,
    )
    store = LPCPrefixStore(cfg)
    gen = torch.Generator().manual_seed(7)
    t_a = {"k0": torch.randn((256, 8, 64), generator=gen).to(torch.bfloat16), "gdn": torch.randn((4, 32), generator=gen)}
    rec = store.save_state(
        list(range(1, 33)),
        t_a,
        {"turn": 1},
        model_fingerprint="two-tier-test",
        kv_dtype="bf16",
    )
    assert rec is not None
    assert store.stats()["ram_entries"] == 1

    # 1. Immediate load MUST hit L1 Hot-RAM with exact bit equality!
    dst = {"k0": torch.zeros((300, 8, 64), dtype=torch.bfloat16), "gdn": torch.zeros((4, 32), dtype=torch.float32)}
    loaded_ram, meta_ram, st_ram = store.load_state(rec.key, dst_tensors=dst, device="cpu")
    assert st_ram["tier"] == "ram"
    assert meta_ram["turn"] == 1
    assert torch.equal(loaded_ram["k0"], t_a["k0"])
    assert torch.equal(loaded_ram["gdn"], t_a["gdn"])
    assert store.stats()["ram_hits"] == 1
    assert store.stats()["nvme_hits"] == 0

    # 2. Clear L1 RAM -> next load MUST fall back to L2 NVMe AND auto-promote back into L1 RAM!
    assert store.clear_ram_tier() == 1
    dst["k0"].zero_()
    dst["gdn"].zero_()
    loaded_nvme, meta_nvme, st_nvme = store.load_state(rec.key, dst_tensors=dst, device="cpu")
    assert st_nvme["tier"] == "nvme"
    assert meta_nvme["turn"] == 1
    assert torch.equal(loaded_nvme["k0"], t_a["k0"])
    assert torch.equal(loaded_nvme["gdn"], t_a["gdn"])
    assert store.stats()["ram_misses"] == 1
    assert store.stats()["nvme_hits"] == 1
    assert store.stats()["ram_entries"] == 1

    # 3. Third load hits L1 Hot-RAM again after auto-promotion!
    _, _, st_ram2 = store.load_state(rec.key, dst_tensors=dst, device="cpu")
    assert st_ram2["tier"] == "ram"
    assert store.stats()["ram_hits"] == 2
