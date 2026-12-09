"""Unit & live SM121 GPU parity tests for P2 zero-KL engine multipliers (Tracks 6A, 6C, 5A, 5B)."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch

from backends.sparkfold_hook import KV_BITS, SimpleKVCache, kv_row_bytes
from flash_loop import (
    DFLASH_MAX_HYBRID_VERIFY_NODES,
    FP8_KV_TRITON_BITS_CODE,
    AdaptiveSuffixDrafter,
    DFlashBridgeConfig,
    DFlashMultiLayerBridgeFusion,
    DFlashRuntime,
    FP8KVConfig,
    LPCConfig,
    LPCPrefixStore,
    SuffixDraftConfig,
    bf16_kv_row_bytes,
    dequantize_fp8_e4m3_tensor,
    estimate_qsa_fp8_savings,
    fp8_kv_row_bytes,
    measure_attention_kl_bf16_vs_fp8,
    quantize_fp8_e4m3_kv,
    resolve_dflash_tap_layers,
)


# =============================================================================
# Track 6A: QSA-Only FP8-E4M3FN KV Cache
# =============================================================================


def test_6a_fp8_kv_config_memory_math_and_quant_kl() -> None:
    cfg_off = FP8KVConfig.from_env({})
    assert cfg_off.enabled is False and cfg_off.kv_dtype_name == "bf16"

    cfg_on = FP8KVConfig.from_env({"TF_QSA_KV_FP8": "1"})
    assert cfg_on.enabled is True and cfg_on.kv_dtype_name == "fp8"
    assert cfg_on.effective_bits_per_elem == pytest.approx(8.5)
    assert FP8_KV_TRITON_BITS_CODE == 9

    cfg_kv = FP8KVConfig.from_env({"TF_KV_DTYPE": "fp8"})
    assert cfg_kv.enabled is True

    with pytest.raises(ValueError, match="qsa_only"):
        FP8KVConfig(enabled=True, qsa_only=False)

    # Exact row byte footprint: 2 * 2 * (256 + 16) = 1088 B vs 2048 B BF16 (46.875% cut incl. scales, 50% K/V payload)
    assert bf16_kv_row_bytes(2, 256) == 2048
    assert fp8_kv_row_bytes(2, 256) == 1088
    assert KV_BITS["fp8"] == 8
    assert kv_row_bytes(2, 256, "fp8") == 1088

    sav = estimate_qsa_fp8_savings(
        num_qsa_layers=12, kv_heads=2, head_dim=256, context_len=131072, index_dim=128, index_ratio=4
    )
    assert sav["kv_payload_reduction_pct"] > 45.0
    assert sav["saved_gib"] > 1.4

    # SimpleKVCache fp8 storage, resize, clone
    kc = SimpleKVCache(64, kv_heads=2, head_dim=256, device="cpu", dtype="fp8")
    assert kc.quantized is True and kc.k.dtype == torch.float8_e4m3fn and kc.ks.shape == (64, 2, 8)
    kc_r = kc.resized(128, 32)
    assert kc_r.k.shape == (128, 2, 256) and kc_r.ks.shape == (128, 2, 8)

    # Numerical roundtrip & low KL on realistic heavy-tailed Q, K, V + zero rows
    gen = torch.Generator(device="cpu").manual_seed(601)
    q = torch.randn((1, 8, 64, 128), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((1, 2, 64, 128), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((1, 2, 64, 128), generator=gen, dtype=torch.bfloat16)
    # Inject channel outliers and an all-zero row
    k[:, :, :, 0] *= 12.0
    v[:, :, 5, :] = 0.0

    kc_t, ks_t, vc_t, vs_t = quantize_fp8_e4m3_kv(k, v)
    assert kc_t.dtype == torch.float8_e4m3fn and ks_t.dtype == torch.float16
    k_deq = dequantize_fp8_e4m3_tensor(kc_t, ks_t)
    v_deq = dequantize_fp8_e4m3_tensor(vc_t, vs_t)
    assert torch.isfinite(k_deq.float()).all() and torch.isfinite(v_deq.float()).all()
    assert float(v_deq[:, :, 5, :].abs().max()) == 0.0

    metrics = measure_attention_kl_bf16_vs_fp8(q, k, v)
    assert metrics["mean_attn_kl"] < 0.001, f"FP8 attention KL too high: {metrics}"
    assert metrics["output_cos_sim"] >= 0.999


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_6a_sparkfold_triton_fp8_kv_attention_parity() -> None:
    """Verify real SparkFold Triton glue.attn_prep + attention.attention with BITS=9 (FP8-E4M3)."""
    from tensorfold.families.qwen4_exp.cuda import attention as attn_mod, glue, kvcache

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(602)
    rows, nq, nkv, hd, ni, ihd = 32, 8, 2, 128, 2, 64
    half = hd // 4
    pw = nq * 2 * hd + 2 * nkv * hd + (ni + 1) * ihd

    p = (torch.randn((rows, pw), generator=gen) * 0.8).to(device=device, dtype=torch.bfloat16)
    q_scale = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    k_scale = torch.ones((hd,), dtype=torch.bfloat16, device=device)
    i_scale = torch.ones((ihd,), dtype=torch.bfloat16, device=device)
    inv_freq = (10000.0 ** (-torch.arange(0, half, dtype=torch.float32) / half)).to(device)
    pos0 = torch.zeros((1,), dtype=torch.int32, device=device)

    # BF16 reference path (triton_bits=0)
    kc_bf = kvcache.KVCache(64, nkv, hd, device, "bf16")
    q_bf = torch.empty((rows, nq, hd), dtype=torch.bfloat16, device=device)
    iq_bf = torch.empty((rows, ni, ihd), dtype=torch.bfloat16, device=device)
    ikc_bf = torch.zeros((64, ihd), dtype=torch.bfloat16, device=device)
    sc_bf = attn_mod.AttnScratch(rows, nq, hd, 64, device, budget=2048, ratio=4)
    glue.attn_prep(
        p, pos0, q_scale, k_scale, i_scale, inv_freq, q_bf, kc_bf.k, kc_bf.v, iq_bf, ikc_bf,
        1e-6, q_heads=nq, kv_heads=nkv, head_dim=hd, index_heads=ni, index_dim=ihd,
        ks=kc_bf.ks, vs=kc_bf.vs, bits=kc_bf.triton_bits,
    )
    out_bf = attn_mod.attention(
        q_bf, kc_bf.k, kc_bf.v, pos0, sc_bf, rows, hd ** -0.5, ks=kc_bf.ks, vs=kc_bf.vs, bits=kc_bf.triton_bits
    ).clone()

    # FP8-E4M3 path (triton_bits=9)
    kc_fp8 = kvcache.KVCache(64, nkv, hd, device, "fp8")
    assert kc_fp8.triton_bits == 9 and kc_fp8.k.dtype == torch.float8_e4m3fn
    q_fp8 = torch.empty((rows, nq, hd), dtype=torch.bfloat16, device=device)
    iq_fp8 = torch.empty((rows, ni, ihd), dtype=torch.bfloat16, device=device)
    ikc_fp8 = torch.zeros((64, ihd), dtype=torch.bfloat16, device=device)
    sc_fp8 = attn_mod.AttnScratch(rows, nq, hd, 64, device, budget=2048, ratio=4)
    glue.attn_prep(
        p, pos0, q_scale, k_scale, i_scale, inv_freq, q_fp8, kc_fp8.k, kc_fp8.v, iq_fp8, ikc_fp8,
        1e-6, q_heads=nq, kv_heads=nkv, head_dim=hd, index_heads=ni, index_dim=ihd,
        ks=kc_fp8.ks, vs=kc_fp8.vs, bits=kc_fp8.triton_bits,
    )
    out_fp8 = attn_mod.attention(
        q_fp8, kc_fp8.k, kc_fp8.v, pos0, sc_fp8, rows, hd ** -0.5, ks=kc_fp8.ks, vs=kc_fp8.vs, bits=kc_fp8.triton_bits
    ).clone()

    # Q must stay unrotated (identical to BF16) and index keys stay bit-exact BF16!
    assert torch.equal(q_fp8, q_bf)
    assert torch.equal(ikc_fp8, ikc_bf)
    cos = float(torch.nn.functional.cosine_similarity(out_fp8.float().reshape(-1), out_bf.float().reshape(-1), dim=0))
    assert cos >= 0.999, f"Live Triton FP8 attention cos_sim={cos} < 0.999"


# =============================================================================
# Track 6C: LPC Persistent NVMe Prefix Cache (0.0000 KL)
# =============================================================================


def test_6c_lpc_nvme_bit_exact_roundtrip_longest_prefix_and_learned_eviction(tmp_path: Path) -> None:
    cfg = LPCConfig(nvme_dir=tmp_path / "lpc_store", nvme_budget_gib=0.05, min_tokens=4, verify_checksum=True)
    store = LPCPrefixStore(cfg)

    gen = torch.Generator(device="cpu").manual_seed(603)
    tensors = {
        "rec": torch.randn((4, 8, 16, 16), generator=gen, dtype=torch.float32),
        "conv": torch.randn((4, 3, 64), generator=gen, dtype=torch.bfloat16),
        "kc.0.k": torch.randn((16, 2, 64), generator=gen, dtype=torch.float32).clamp(-400, 400).to(torch.float8_e4m3fn),
        "kc.0.ks": torch.rand((16, 2, 2), generator=gen, dtype=torch.float16) + 0.01,
        "ple_history": torch.tensor([11, 22, 33], dtype=torch.int64),
    }
    sys_prefix = [10, 20, 30, 40, 50, 60]
    longer_prefix = sys_prefix + [70, 80, 90, 100]

    rec_short = store.save_state(
        sys_prefix, tensors, {"pos": len(sys_prefix)},
        model_fingerprint="archA|L=48", kv_dtype="fp8", loop_fingerprint="t1", role="system",
    )
    rec_long = store.save_state(
        longer_prefix, tensors, {"pos": len(longer_prefix)},
        model_fingerprint="archA|L=48", kv_dtype="fp8", loop_fingerprint="t1", role="session",
    )
    assert rec_short is not None and rec_long is not None

    # Longest proper prefix match picks longer_prefix for prompt extending it
    hit = store.find_longest_prefix(
        longer_prefix + [111, 222],
        model_fingerprint="archA|L=48", kv_dtype="fp8", loop_fingerprint="t1",
    )
    assert hit is not None and hit.key == rec_long.key and hit.num_tokens == len(longer_prefix)

    # Forking after sys_prefix falls back cleanly to sys_prefix
    hit_fork = store.find_longest_prefix(
        sys_prefix + [999, 888],
        model_fingerprint="archA|L=48", kv_dtype="fp8", loop_fingerprint="t1",
    )
    assert hit_fork is not None and hit_fork.key == rec_short.key

    # Mismatched kv_dtype or model_fingerprint never matches
    assert store.find_longest_prefix(
        longer_prefix + [111], model_fingerprint="archA|L=48", kv_dtype="bf16", loop_fingerprint="t1"
    ) is None
    assert store.find_longest_prefix(
        longer_prefix + [111], model_fingerprint="archB|L=32", kv_dtype="fp8", loop_fingerprint="t1"
    ) is None

    # Zero-reallocation restore directly into static dst_tensors preserves data_ptr() & exact bits
    dst = {
        "rec": torch.zeros_like(tensors["rec"]),
        "conv": torch.zeros_like(tensors["conv"]),
        "kc.0.k": torch.zeros((32, 2, 64), dtype=torch.float8_e4m3fn),
        "kc.0.ks": torch.zeros((32, 2, 2), dtype=torch.float16),
    }
    ptrs_before = {k: v.data_ptr() for k, v in dst.items()}
    loaded, meta, io_stats = store.load_state(rec_long.key, dst_tensors=dst, verify_checksum=True)
    assert meta["pos"] == len(longer_prefix)
    assert io_stats["bytes_read"] > 0 and io_stats["effective_gbps"] > 0
    for k, ptr in ptrs_before.items():
        assert dst[k].data_ptr() == ptr
    assert torch.equal(dst["rec"], tensors["rec"])
    assert torch.equal(dst["conv"], tensors["conv"])
    assert torch.equal(dst["kc.0.k"][:16].view(torch.uint8), tensors["kc.0.k"].view(torch.uint8))
    assert torch.equal(dst["kc.0.ks"][:16], tensors["kc.0.ks"])
    assert torch.equal(loaded["ple_history"], tensors["ple_history"])

    # Persistence across fresh store restart
    store2 = LPCPrefixStore(cfg)
    assert store2.find_longest_prefix(
        longer_prefix + [1], model_fingerprint="archA|L=48", kv_dtype="fp8", loop_fingerprint="t1"
    ) is not None

    # Tampered slab is caught when verify_checksum=True
    slab = store.root / rec_short.filename
    raw = bytearray(slab.read_bytes())
    raw[-1] ^= 0xFF
    slab.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.load_state(rec_short.key, verify_checksum=True)

    # Learned eviction prioritizes system/reused entries over ephemeral and triggers online weight update
    tiny_cfg = LPCConfig(nvme_dir=tmp_path / "lpc_evict", nvme_budget_gib=0.00004, min_tokens=4)  # ~42 KiB
    ev_store = LPCPrefixStore(tiny_cfg)
    payload_t = {"blob": torch.zeros((4096,), dtype=torch.float32)}  # 16 KiB + 4 KiB header ~ 20 KiB each
    r_sys = ev_store.save_state([1, 2, 3, 4], payload_t, {}, model_fingerprint="m", kv_dtype="bf16", role="system")
    r_eph = ev_store.save_state([5, 6, 7, 8], payload_t, {}, model_fingerprint="m", kv_dtype="bf16", role="ephemeral")
    assert r_sys is not None and r_eph is not None
    # Boost reuse count on system entry
    ev_store.load_state(r_sys.key)
    # Inserting a 3rd entry exceeds ~42 KiB budget -> must evict ephemeral, keeping system!
    r_new = ev_store.save_state([9, 10, 11, 12], payload_t, {}, model_fingerprint="m", kv_dtype="bf16", role="session")
    assert r_new is not None and ev_store.evictions >= 1
    assert r_sys.key in ev_store._entries and r_eph.key not in ev_store._entries
    # Re-saving the evicted ephemeral key triggers online false-eviction weight update
    ev_store.save_state([5, 6, 7, 8], payload_t, {}, model_fingerprint="m", kv_dtype="bf16", role="ephemeral")
    assert ev_store.online_weight_updates >= 1


# =============================================================================
# Track 5A: DFlash 3-Layer Rank-64 Bridges (N <= 8) + Track 5B: Suffix Copy-Draft
# =============================================================================


def test_5a_dflash_bridges_footprint_safetensors_cap_and_runtime(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    assert resolve_dflash_tap_layers(48) == (25, 35, 45)
    assert len(resolve_dflash_tap_layers(32)) == 3
    assert len(resolve_dflash_tap_layers(28)) == 3

    # Hybrid N <= 8 cap enforced strictly
    with pytest.raises(ValueError, match="max_verify_nodes"):
        DFlashBridgeConfig(enabled=True, max_verify_nodes=12)

    # Exact 1.89 MiB BF16 footprint for D=2560, r=64, 3 taps
    full_mod = DFlashMultiLayerBridgeFusion(hidden_size=2560, rank=64, tap_layers=(25, 35, 45))
    assert 1.85 <= full_mod.footprint_mib(2) <= 1.92

    # Tiny roundtrip via safetensors + DFlashRuntime static scratch parity
    gen = torch.Generator(device="cpu").manual_seed(501)
    d, r = 64, 16
    taps = (4, 8, 11)
    state_dict = {}
    for lid in taps:
        state_dict[f"dflash_bridges.layer_{lid}.norm.weight"] = 0.8 + 0.4 * torch.rand((d,), generator=gen)
        state_dict[f"dflash_bridges.layer_{lid}.proj_a"] = 0.05 * torch.randn((r, d), generator=gen)
        state_dict[f"dflash_bridges.layer_{lid}.proj_b"] = 0.05 * torch.randn((d, r), generator=gen)
    ckpt = tmp_path / "dflash_test.safetensors"
    save_file(state_dict, str(ckpt))

    rt = DFlashRuntime.from_env({"TF_DFLASH_BRIDGES": str(ckpt), "TF_DFLASH_SCALE": "0.5"})
    assert rt.is_active is True
    assert rt.tap_layers == taps
    assert rt.cap_draft_depth(10) == DFLASH_MAX_HYBRID_VERIFY_NODES - 1 == 7

    h_taps = [torch.randn((3, d), generator=gen, dtype=torch.float32) for _ in range(3)]
    for lid, h_t in zip(taps, h_taps):
        assert rt.record_tap(lid, h_t, rows=3, max_rows_hint=8, is_prefill=False) is True
    assert rt.record_tap(0, h_taps[0], rows=3) is False

    base = torch.randn((3, 2 * d), generator=gen, dtype=torch.float32)
    enriched = rt.enrich_mtp_streams(base, num_streams=2, is_prefill=False)
    assert rt.module is not None
    ref_delta = rt.module(torch.zeros((3, d)), h_taps, scale=0.5)
    expected = base.clone()
    expected.view(3, 2, d).add_(ref_delta.unsqueeze(1))
    torch.testing.assert_close(enriched, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_5a_dflash_sm121_cuda_graph_capture_and_replay() -> None:
    d, r = 2560, 64
    taps = (25, 35, 45)
    mod = DFlashMultiLayerBridgeFusion(hidden_size=d, rank=r, tap_layers=taps, zero_init=False)
    rt = DFlashRuntime(
        DFlashBridgeConfig(enabled=True, hidden_size=d, rank=r, tap_layers=taps, scale=0.75, use_sm121_kernel=True),
        module=mod,
    )
    device = torch.device("cuda")
    h_taps = [torch.randn((4, d), device=device, dtype=torch.bfloat16) for _ in range(3)]

    # Warm up static scratch & serving weights outside capture
    for lid, ht in zip(taps, h_taps):
        rt.record_tap(lid, ht, rows=4, max_rows_hint=8, is_prefill=False)
    ref = rt.compute_delta(4, device, torch.bfloat16, is_prefill=False)
    assert ref is not None
    ref_copy = ref.clone()

    # Capture record_tap + compute_delta inside CUDA graph (zero allocations!)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for lid, ht in zip(taps, h_taps):
            rt.record_tap(lid, ht, rows=4, max_rows_hint=8, is_prefill=False)
        out = rt.compute_delta(4, device, torch.bfloat16, is_prefill=False)
    assert out is not None
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, ref_copy)


def test_5b_adaptive_suffix_copy_drafter_k2_to_k4_and_mtp_fusion() -> None:
    cfg_off = SuffixDraftConfig.from_env({})
    assert cfg_off.enabled is False

    drafter = AdaptiveSuffixDrafter(SuffixDraftConfig(enabled=True, min_draft_len=2, max_draft_len=4))

    # 1. Novel non-repeating sequence -> strict abstention (zero wasted verify rows)
    drafter.reset(list(range(100, 140)))
    prop_novel = drafter.propose()
    assert prop_novel.abstained is True and prop_novel.tokens == ()

    # 2. Repeated code/JSON pattern -> adaptive k in [2, 4] exact copy proposal
    pattern = [501, 502, 503, 504, 505, 506, 507, 508, 509, 510]
    drafter.reset(pattern + [900, 901, 902] + pattern[:5])
    prop_hit = drafter.propose()
    assert prop_hit.abstained is False
    assert 2 <= len(prop_hit.tokens) <= 4
    assert list(prop_hit.tokens) == pattern[5 : 5 + len(prop_hit.tokens)]

    # 3. Fused MTP helper skips MTP fallback on hit and delegates on abstain
    mtp_calls = 0

    def _mtp_fallback() -> list[int]:
        nonlocal mtp_calls
        mtp_calls += 1
        return [777, 778]

    drafts_hit, p1 = drafter.fuse_with_mtp(remaining_budget=4, mtp_fallback_fn=_mtp_fallback)
    assert not p1.abstained and mtp_calls == 0 and drafts_hit == list(prop_hit.tokens)
    drafter.note_accepted(len(drafts_hit), used_suffix=True, draft_len=len(drafts_hit))

    drafter.feed_tokens([9991, 9992, 9993, 9994])
    drafts_miss, p2 = drafter.fuse_with_mtp(remaining_budget=4, mtp_fallback_fn=_mtp_fallback)
    assert p2.abstained and mtp_calls == 1 and drafts_miss == [777, 778]

    st = drafter.stats()
    assert st["suffix_hits"] >= 2 and st["mtp_steps_saved"] >= 2 and st["suffix_accept_rate"] == 1.0


# =============================================================================
# Phase 3A: Cold-NVMe POSIX_FADV_DONTNEED & Async Save
# =============================================================================


def test_3a_lpc_cold_page_cache_eviction_and_async_save_roundtrip(tmp_path: Path) -> None:
    """Verify POSIX_FADV_DONTNEED cold eviction and bounded background NVMe save queue."""
    from flash_loop import evict_os_page_cache

    cfg = LPCConfig(
        nvme_dir=tmp_path / "lpc_async",
        nvme_budget_gib=0.05,
        min_tokens=4,
        verify_checksum=True,
        async_save=True,
        async_queue_depth=2,
    )
    assert LPCConfig.from_env({"TF_LPC_NVME_DIR": str(tmp_path), "TF_LPC_ASYNC_SAVE": "1"}).async_save is True
    store = LPCPrefixStore(cfg)
    try:
        gen = torch.Generator(device="cpu").manual_seed(301)
        src_k = torch.randn((8, 2, 32), generator=gen, dtype=torch.bfloat16)
        src_rec = torch.randn((4, 4, 8, 8), generator=gen, dtype=torch.float32)
        orig_k = src_k.clone()
        orig_rec = src_rec.clone()

        toks = [11, 12, 13, 14, 15, 16]
        ok = store.save_state_async(
            toks,
            {"kc.0.k": src_k, "rec": src_rec},
            {"pos": len(toks)},
            model_fingerprint="m_async",
            kv_dtype="bf16",
            loop_fingerprint="t1",
            role="system",
        )
        assert ok is True
        # Mutating caller tensors right after enqueue must NOT corrupt the snapshotted async save!
        src_k.zero_()
        src_rec.zero_()

        assert store.flush_pending(timeout=10.0) is True
        assert store.async_save_errors == 0
        assert store.nvme_saves == 1

        hit = store.find_longest_prefix(
            toks + [99],
            model_fingerprint="m_async",
            kv_dtype="bf16",
            loop_fingerprint="t1",
        )
        assert hit is not None
        slab_path = store.root / hit.filename
        assert evict_os_page_cache(slab_path) is True
        assert store.evict_page_cache(hit.key) is True
        assert evict_os_page_cache(tmp_path / "missing.bin") is False

        loaded, meta, io_stats = store.load_state(hit.key, device="cpu", verify_checksum=True)
        assert meta["pos"] == len(toks)
        assert io_stats["bytes_read"] > 0
        assert torch.equal(loaded["kc.0.k"], orig_k)
        assert torch.equal(loaded["rec"], orig_rec)
    finally:
        store.close(timeout=10.0)


def test_3a_loop_pass_state_snapshot_preserves_gdn_synced_in_think() -> None:
    """Mid-<think> slot copy (_move_to_solo) must preserve _gdn_synced_in_think across snapshot/restore."""
    from backends.sparkfold_hook import LoopPassState
    from flash_loop import ArchProfile, LoopConfig

    ltypes = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 3
    arch = ArchProfile(
        arch_name="tiny_hybrid",
        adapter_spec="hybrid_gated_attn",
        hidden_size=32,
        hc_count=1,
        num_hidden_layers=12,
        full_attention_interval=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        shared_expert_intermediate_size=0,
        vocab_size=256,
        layer_types=ltypes,
    )
    cfg = LoopConfig.from_arch_profile(
        arch, core_start=4, core_end=8, num_passes=2, kv_mode="shared_prefix", loop_span="think_only"
    )
    src = LoopPassState(cfg, capacity=32, max_rows=4, device="cpu")
    dst = LoopPassState(cfg, capacity=32, max_rows=4, device="cpu")

    # Prefill snapshot -> gdn_synced_in_think=False
    snap_pre = src.snapshot()
    assert snap_pre["gdn_synced_in_think"] is False
    dst.restore(snap_pre)
    assert dst._gdn_synced_in_think is False

    # Mid-<think> snapshot -> gdn_synced_in_think=True preserved on restore!
    src._gdn_synced_in_think = True
    snap_mid = src.snapshot()
    assert snap_mid["gdn_synced_in_think"] is True
    dst.restore(snap_mid)
    assert dst._gdn_synced_in_think is True



