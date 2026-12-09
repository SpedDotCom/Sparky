"""Gate 0 tests: LoopConfig Geometry/Radical Dockets, parameter counts, and safetensors checkpoint I/O."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from flash_loop import (
    DEFAULT_ARCH_NAME,
    GEOMETRY_DOCKET,
    GEOMETRY_RATIOS,
    PREFOLD_FORMAT,
    PREFOLD_LEGACY_FORMAT,
    RADICAL_DOCKET,
    SCHEMA_VERSION,
    ArchProfile,
    FlashLoopAdapter,
    HybridGatedAttnAdapterSpec,
    LoopConfig,
    StandardTransformerAdapterSpec,
    export_prefolded_sidecar,
    geometry_docket_for_arch,
    get_adapter_spec,
    inspect_checkpoint,
    inspect_prefolded_sidecar,
    load_adapter,
    load_prefolded_sidecar,
    prefold_adapter,
    save_adapter,
)


def _make_hybrid_48l_hc4_profile() -> ArchProfile:
    """Explicit 48-layer 4-stream hybrid GDN/QSA MoE architecture profile."""
    return ArchProfile(
        arch_name="hybrid_48l_hc4_moe",
        hidden_size=2560,
        num_hidden_layers=48,
        hc_count=4,
        full_attention_interval=4,
        num_attention_heads=24,
        num_key_value_heads=2,
        head_dim=256,
        attn_q_gate_multiplier=2,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_experts=512,
        num_experts_per_tok=10,
        moe_intermediate_size=640,
        shared_expert_intermediate_size=640,
        ple_layer_ids=(2,),
        vocab_size=248320,
        adapter_spec="hybrid_gated_attn",
    )


def test_geometry_docket_presets_and_exact_param_counts():
    hybrid48 = _make_hybrid_48l_hc4_profile()
    docket48 = hybrid48.geometry_docket()
    expected_ranges = {
        "G0": (16, 28, 12, 20),
        "G1": (16, 32, 16, 16),
        "G2": (20, 32, 12, 16),
        "G3": (20, 28, 8, 20),
    }
    for gid, (cs, ce, clen, coda_len) in expected_ranges.items():
        cfg = LoopConfig.from_preset(gid, arch_profile=hybrid48)
        assert cfg.geometry_id == gid
        assert cfg.core_start == cs
        assert cfg.core_end == ce
        assert cfg.core_len == clen
        assert cfg.coda_len == coda_len
        assert cfg.prelude_len == cs

        est = cfg.estimate_adapter_params()
        assert est["total"] > 0
        if gid == "G1":
            # Exact analytical parameter budget for 48L HC-4 G1 geometry (69.23M total)
            assert est["entry"] == 4_259_840
            assert est["mixers"] == 47_022_080
            assert est["core_lora"] == 11_977_344
            assert est["coda_lora"] == 5_972_992
            assert est["total"] == 69_232_256

    # Verify analytical estimate matches actual instantiated PyTorch module count on tiny & custom sizes
    for gid in ("G0", "G1", "G2", "G3"):
        spec = docket48[gid]
        tiny = LoopConfig.make_tiny(
            num_hidden_layers=48,
            core_start=spec["core_start"],
            core_end=spec["core_end"],
            coda_lora_layers=spec["coda_lora_layers"],
            hidden_size=16,
            hc_count=4,
            full_attention_interval=4,
            entry_rank=4,
            mixer_rank=4,
            lora_rank=2,
            router_lora_rank=2,
            coda_lora_rank=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            num_experts=8,
            num_experts_per_tok=3,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
        )
        adapter = FlashLoopAdapter(tiny)
        assert adapter.num_trainable_parameters() == tiny.estimate_adapter_params()["total"]


def test_arch_profile_us_apache2_models_and_hf_config():
    # Built-in Apache-2.0 standard-residual (hc_count=1) model profiles
    for preset_name, expected_layers, expected_experts in (
        ("gemma4", 34, 0),
        ("gpt_oss", 36, 128),
        ("inkling2_mini", 28, 0),
    ):
        prof = ArchProfile.from_preset(preset_name)
        assert prof.hc_count == 1
        assert prof.num_hidden_layers == expected_layers
        assert prof.num_experts == expected_experts
        cfg = LoopConfig.from_preset("G1", arch_profile=prof, num_passes=2)
        assert cfg.hc_count == 1
        assert cfg.hc_hidden == cfg.hidden_size
        assert cfg.arch_name == preset_name
        assert isinstance(get_adapter_spec(cfg.adapter_spec), StandardTransformerAdapterSpec)

        # Verify tiny instantiation of standard-residual (hc_count=1) adapter matches param estimate
        tiny = LoopConfig.from_arch_profile(
            ArchProfile(
                arch_name=preset_name,
                hidden_size=32,
                num_hidden_layers=12,
                hc_count=1,
                full_attention_interval=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                num_experts=expected_experts if expected_experts <= 8 else 8,
                num_experts_per_tok=2 if expected_experts > 0 else 1,
                adapter_spec="standard",
            ),
            geometry="G1",
            entry_rank=4,
            mixer_rank=4,
            lora_rank=2,
            router_lora_rank=2 if expected_experts > 0 else 0,
            lora_moe_router=(expected_experts > 0),
        )
        adapter = FlashLoopAdapter(tiny)
        assert adapter.num_trainable_parameters() == tiny.estimate_adapter_params()["total"]

    # HuggingFace config.json dict construction (Gemma 4 sliding/full hybrid)
    hf_gemma4 = {
        "model_type": "gemma4",
        "hidden_size": 3072,
        "num_hidden_layers": 34,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 256,
        "sliding_window_pattern": 6,
        "vocab_size": 262144,
    }
    cfg_hf = LoopConfig.from_hf_config(hf_gemma4, geometry="G0", num_passes=2)
    assert cfg_hf.arch_name == "gemma4"
    assert cfg_hf.hc_count == 1
    assert cfg_hf.num_hidden_layers == 34
    assert cfg_hf.num_experts == 0
    assert cfg_hf.core_start < cfg_hf.core_end < 34

    # Generic default LoopConfig is model-agnostic (hc_count=1, 24L)
    default_cfg = LoopConfig()
    assert default_cfg.hc_count == 1
    assert default_cfg.arch_name == DEFAULT_ARCH_NAME
    assert default_cfg.num_hidden_layers == 24
    assert isinstance(get_adapter_spec("hybrid_gated_attn"), HybridGatedAttnAdapterSpec)


def test_radical_docket_composition_and_invariants():
    hybrid48 = _make_hybrid_48l_hc4_profile()
    cfg = LoopConfig.from_preset("G0", "R1", "R2", "R3", arch_profile=hybrid48, k_loop=4)
    assert cfg.geometry_id == "G0"
    assert cfg.kv_mode == "shared_prefix"
    assert cfg.loop_span == "think_only"
    assert cfg.k_loop == 4
    assert cfg.exit_tau == RADICAL_DOCKET["R3"]["exit_tau"]
    assert cfg.loopcd_beta == RADICAL_DOCKET["R3"]["loopcd_beta"]

    # R2 invariant: T=1 and pass 0 ALWAYS use full num_experts_per_tok (10)
    assert cfg.effective_top_k(0, num_passes=1) == 10
    assert cfg.effective_top_k(0, num_passes=3) == 10
    assert cfg.effective_top_k(1, num_passes=3) == 4
    assert cfg.effective_top_k(2, num_passes=3) == 4
    assert cfg.effective_top_k(1, num_passes=1) == 10

    # Cache layout check: full_pass vs shared_prefix
    cfg_full = LoopConfig.from_preset("G1", arch_profile=hybrid48, num_passes=3, kv_mode="full_pass")
    lay_t1 = cfg_full.cache_layout(num_passes=1)
    assert lay_t1["total_gdn_slots"] == 36
    assert lay_t1["total_qsa_slots"] == 12

    lay_t3 = cfg_full.cache_layout(num_passes=3)
    assert lay_t3["total_gdn_slots"] == 36 + 2 * 12  # +24 GDN
    assert lay_t3["total_qsa_slots"] == 12 + 2 * 4   # +8 QSA

    lay_r1 = cfg.cache_layout(num_passes=3)
    assert lay_r1["total_qsa_slots"] == 12  # Pass-0 shared prefix KV (0 extra full-prefix QSA slots)
    assert lay_r1["shared_prefix_think_qsa_slots"] == 2 * 3  # G0 has 3 QSA in core


def test_config_validation_rejects_invalid_geometries_and_ple():
    # PLE inside core (1-indexed layer 17 -> phys 16 == core_start) must fail
    with pytest.raises(ValueError, match="PLE layer"):
        LoopConfig(num_hidden_layers=48, full_attention_interval=4, core_start=16, core_end=28, ple_layer_ids=(17,))

    # Unaligned to full_attention_interval=4 must fail
    with pytest.raises(ValueError, match="multiples of full_attention_interval"):
        LoopConfig(num_hidden_layers=48, full_attention_interval=4, core_start=15, core_end=28)

    with pytest.raises(ValueError, match="multiples of full_attention_interval"):
        LoopConfig(num_hidden_layers=48, full_attention_interval=4, core_start=16, core_end=30)

    # Out of range k_loop or exit_tau must fail
    with pytest.raises(ValueError, match="k_loop"):
        LoopConfig(num_experts=8, num_experts_per_tok=4, k_loop=0)
    with pytest.raises(ValueError, match="exit_tau"):
        LoopConfig(exit_tau=-0.1)
    with pytest.raises(ValueError, match="num_passes"):
        LoopConfig(num_passes=10, max_passes=8)


def test_config_legacy_metadata_compat():
    meta = {
        "version": 3,
        "T_max": 4,
        "loop_config": {
            "num_hidden_layers": 48,
            "full_attention_interval": 4,
            "core_start": 16,
            "core_end": 32,
            "loop_cd_omega": 0.15,
            "loop_cd_ref": "first",
            "loop_cd_thinking": False,
        },
    }
    cfg = LoopConfig.from_metadata(meta)
    assert cfg.geometry_id == "G1"
    assert cfg.t_max == 4
    assert cfg.max_trained_slot == 2
    assert cfg.loopcd_beta == pytest.approx(0.15)
    assert cfg.loop_cd_omega == pytest.approx(0.15)
    assert cfg.loopcd_ref == "first"
    assert cfg.loopcd_thinking_only is False


def test_checkpoint_safetensors_roundtrip_and_validation(tmp_path: Path):
    torch.manual_seed(42)
    cfg = LoopConfig.make_tiny(
        core_start=4,
        core_end=8,
        coda_lora_layers=2,
        kv_mode="shared_prefix",
        k_loop=2,
        arch_name="gemma4",
    )
    adapter = FlashLoopAdapter(cfg)

    # Perturb all parameters so we test non-zero weights
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.05)

    ckpt_path = tmp_path / "test_adapter.safetensors"
    saved = save_adapter(adapter, ckpt_path, extra_meta={"step": 100, "tag": "gate0"})
    assert saved == ckpt_path
    assert ckpt_path.exists()
    assert ckpt_path.with_suffix(".json").exists()

    # Inspect without loading full weights
    info = inspect_checkpoint(ckpt_path)
    assert info["schema_version"] == SCHEMA_VERSION
    assert info["arch"] == "gemma4"
    assert info["num_params"] == adapter.num_trainable_parameters()
    assert info["config"] is not None
    assert info["config"].kv_mode == "shared_prefix"
    assert info["config"].k_loop == 2

    # Round-trip load into fresh adapter
    adapter2 = FlashLoopAdapter(cfg)
    loaded_cfg, tensors, _ = load_adapter(ckpt_path, adapter=adapter2, strict=True)
    assert loaded_cfg.to_dict() == cfg.to_dict()
    for k, v in adapter.state_dict().items():
        assert torch.equal(v, adapter2.state_dict()[k]), f"Mismatch on key {k}"
        assert k in tensors

    # Explicit arch mismatch rejection
    with pytest.raises(ValueError, match="arch"):
        load_adapter(ckpt_path, expected_arch="gpt_oss")

    # Verify NaN rejection on save and load
    bad_state = {k: v.clone() for k, v in adapter.state_dict().items()}
    first_key = next(iter(bad_state))
    bad_state[first_key].fill_(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        save_adapter(bad_state, tmp_path / "bad.safetensors", config=cfg)

    # Save with check_finite=False then confirm load rejects it
    bad_path = save_adapter(bad_state, tmp_path / "bad_saved.safetensors", config=cfg, check_finite=False)
    with pytest.raises(ValueError, match="Non-finite"):
        load_adapter(bad_path, adapter=adapter2)

    # Verify strict mismatch rejection when loading into incompatible geometry
    other_cfg = LoopConfig.make_tiny(core_start=4, core_end=8, coda_lora_layers=1, arch_name="gemma4")
    other_adapter = FlashLoopAdapter(other_cfg)
    with pytest.raises(ValueError, match="key mismatch"):
        load_adapter(ckpt_path, adapter=other_adapter, strict=True)


def test_prefold_sidecar_kernel_and_legacy_layouts_roundtrip(tmp_path: Path):
    torch.manual_seed(31)
    cfg = LoopConfig.make_tiny(core_start=4, core_end=8, coda_lora_layers=2, arch_name="generic")
    adapter = FlashLoopAdapter(cfg)
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.08)
    adapter.mark_dirty()
    adapter.eval()

    # In-memory kernel-layout prefold
    mem_sc = prefold_adapter(adapter, num_passes=3, dtype=torch.float32, gate_dtype=torch.float32)
    assert mem_sc.weight_layout == "kernel"
    ent1 = mem_sc.get_entry(1)
    assert ent1 is not None
    assert ent1.entry_a.shape == (cfg.entry_rank, 2 * cfg.hc_hidden)
    assert ent1.entry_b.shape == (cfg.hc_hidden, cfg.entry_rank)
    assert ent1.entry_a.is_contiguous() and ent1.entry_b.is_contiguous()

    # Disk v2 (kernel layout) round-trip
    p_v2 = tmp_path / "sidecar_v2.safetensors"
    export_prefolded_sidecar(adapter, p_v2, num_passes=3, dtype=torch.float32, layout="kernel")
    info_v2 = inspect_prefolded_sidecar(p_v2)
    assert info_v2["format"] == PREFOLD_FORMAT
    assert info_v2["weight_layout"] == "kernel"
    sc_v2 = load_prefolded_sidecar(p_v2)
    assert sc_v2.weight_layout == "kernel"
    assert torch.equal(sc_v2.get_entry(1).entry_a, mem_sc.get_entry(1).entry_a)
    assert torch.equal(sc_v2.get_mixer(0, 2).mix_b, mem_sc.get_mixer(0, 2).mix_b)

    # Disk v1 (legacy transposed layout) normalized transparently to contiguous kernel layout on load
    p_v1 = tmp_path / "sidecar_v1.safetensors"
    export_prefolded_sidecar(adapter, p_v1, num_passes=3, dtype=torch.float32, layout="transposed")
    info_v1 = inspect_prefolded_sidecar(p_v1)
    assert info_v1["format"] == PREFOLD_LEGACY_FORMAT
    assert info_v1["weight_layout"] == "transposed"
    sc_v1 = load_prefolded_sidecar(p_v1)
    assert sc_v1.weight_layout == "kernel"
    assert sc_v1.get_entry(1).entry_a.is_contiguous()
    assert torch.equal(sc_v1.get_entry(1).entry_a, mem_sc.get_entry(1).entry_a)
    assert torch.equal(sc_v1.get_entry(1).entry_b, mem_sc.get_entry(1).entry_b)
    assert torch.equal(sc_v1.get_mixer(0, 1).mix_a, mem_sc.get_mixer(0, 1).mix_a)
    assert torch.equal(sc_v1.get_mixer(0, 1).mix_b, mem_sc.get_mixer(0, 1).mix_b)


def test_fold_for_num_passes_matches_unfolded_forward():
    torch.manual_seed(17)
    cfg = LoopConfig.make_tiny(core_start=4, core_end=8, coda_lora_layers=2, fp32_lora_eval=True)
    adapter = FlashLoopAdapter(cfg)
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    adapter.mark_dirty()
    adapter.eval()

    T = 3
    folded = adapter.fold_for_num_passes(T, dtype=torch.float32)
    assert len(folded["passes"]) == T - 1

    anchor = torch.randn(2, 5, cfg.hc_hidden)
    m_prev = torch.randn(2, 5, cfg.hc_hidden)

    for idx, p in enumerate(range(1, T)):
        p_info = folded["passes"][idx]
        # WorkspaceEntry parity
        out_unfolded = adapter.apply_entry(anchor, m_prev, pass_idx=p, num_passes=T)
        we = p_info["workspace_entry"]
        af, sf = anchor.float(), m_prev.float()
        assert adapter.workspace_entry is not None
        ns = adapter.workspace_entry.norm_s(sf)
        na = adapter.workspace_entry.norm_a(af)
        d = cfg.hidden_size
        af_g = af.reshape(*af.shape[:-1], cfg.hc_count, d)
        rms = torch.sqrt(torch.mean(af_g * af_g, dim=-1, keepdim=True) + cfg.rms_norm_eps).expand_as(af_g).reshape(af.shape)
        s_hat = ns * rms
        delta = (torch.cat([ns, na], dim=-1) @ we["entry_a_t"]) @ we["entry_b_t"]
        out_folded = af + we["gs_eff"] * (s_hat - af) + we["gm_eff"] * delta
        assert torch.allclose(out_unfolded, out_folded, atol=1e-6)

        # CrossPassMixer parity
        out_mx_unfolded = adapter.apply_mixer(0, anchor, m_prev, pass_idx=p, num_passes=T)
        mx = p_info["mixers"][0]
        u = adapter.core_steps[0].mixer.norm(m_prev.float())
        d_mx = (u @ mx["mix_a_t"]) @ mx["mix_b_t"]
        out_mx_folded = af + mx["dk_eff"] * af + mx["g_eff"] * d_mx
        assert torch.allclose(out_mx_unfolded, out_mx_folded, atol=1e-6)

        # Core LoRA parity
        x_tok = torch.randn(2, 5, cfg.hidden_size)
        lora = adapter.get_core_lora(0, "linear_attn.in_proj_qkv")
        assert lora is not None
        lora.set_active(True)
        d_lora_unfolded = lora.delta(x_tok, p_idx=p - 1, rem_idx=T - 1 - p, max_slot=cfg.max_trained_slot)
        a_t, b_eff_t = p_info["core_loras"][0]["linear_attn.in_proj_qkv"]
        d_lora_folded = (x_tok @ a_t) @ b_eff_t
        assert d_lora_unfolded is not None
        assert torch.allclose(d_lora_unfolded, d_lora_folded, atol=1e-6)
