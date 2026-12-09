"""Tests for native alesha_v3 / sliderforthewin drop-in support and zero-dispatch pre-folded BF16 sidecar export."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
from safetensors.torch import load_file, save_file
import torch

from flash_loop import (
    PREFOLD_FORMAT,
    PREFOLD_SCHEMA_VERSION,
    FlashLoopAdapter,
    LoopConfig,
    apply_prefolded_entry,
    apply_prefolded_lora,
    apply_prefolded_mixer,
    apply_prefolded_residual_gate,
    export_prefolded_sidecar,
    inspect_checkpoint,
    load_adapter,
    load_prefolded_sidecar,
    save_adapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SLIDER_CKPT = REPO_ROOT / "build" / "external_mit" / "sliderforthewin" / "ckpt_final.safetensors"


def _make_perturbed_tiny_adapter(
    *,
    seed: int = 123,
    mode: str = "gated_workspace",
    max_passes: int = 6,
    t_max: int = 4,
    fp32_lora_eval: bool = True,
) -> FlashLoopAdapter:
    torch.manual_seed(seed)
    cfg = LoopConfig.make_tiny(
        core_start=4,
        core_end=8,
        coda_lora_layers=2,
        mode=mode,
        max_passes=max_passes,
        t_max=t_max,
        fp32_lora_eval=fp32_lora_eval,
    )
    adapter = FlashLoopAdapter(cfg)
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    adapter.mark_dirty()
    adapter.eval()
    return adapter


# -----------------------------------------------------------------------------
# 1. LoopConfig & Checkpoint alesha_v3 / dflash_bridges support
# -----------------------------------------------------------------------------


def test_config_max_trained_passes_and_version3_metadata():
    # max_trained_passes inside loop_config without t_max / T_max
    meta_mtp_inner = {
        "version": 3,
        "loop_config": {
            "core_start": 16,
            "core_end": 32,
            "max_passes": 8,
            "max_trained_passes": 9,
        },
    }
    cfg = LoopConfig.from_metadata(meta_mtp_inner)
    assert cfg.geometry_id == "G1"
    assert cfg.core_start == 16
    assert cfg.core_end == 32
    assert cfg.t_max == 9
    assert cfg.max_trained_slot == 7

    # max_trained_passes at top level of metadata
    meta_mtp_top = {
        "version": 3,
        "max_trained_passes": 6,
        "loop_config": {"core_start": 16, "core_end": 28},
    }
    cfg_top = LoopConfig.from_metadata(meta_mtp_top)
    assert cfg_top.geometry_id == "G0"
    assert cfg_top.t_max == 6
    assert cfg_top.max_trained_slot == 4

    # Direct from_dict with max_trained_passes
    cfg_direct = LoopConfig.from_dict({"core_start": 16, "core_end": 32, "max_trained_passes": 5})
    assert cfg_direct.t_max == 5
    assert cfg_direct.max_trained_slot == 3

    # Explicit t_max must take precedence over max_trained_passes
    cfg_explicit = LoopConfig.from_dict(
        {"core_start": 16, "core_end": 32, "t_max": 3, "max_trained_passes": 9}
    )
    assert cfg_explicit.t_max == 3
    assert cfg_explicit.max_trained_slot == 1


def test_synthetic_alesha_v3_preserve_extra_prefixes_and_verbatim_roundtrip(tmp_path: Path):
    adapter = _make_perturbed_tiny_adapter(seed=7, max_passes=6, t_max=5)
    cfg = adapter.cfg

    # Build a synthetic alesha-v3 checkpoint with 9 dflash_bridges.* tensors (mixed FP32/BF16)
    torch.manual_seed(99)
    bridge_tensors = {}
    for layer_id in (25, 35, 45):
        bridge_tensors[f"dflash_bridges.layer_{layer_id}.norm.weight"] = torch.randn(32, dtype=torch.float32)
        bridge_tensors[f"dflash_bridges.layer_{layer_id}.proj_a"] = torch.randn(8, 32, dtype=torch.float32)
        bridge_tensors[f"dflash_bridges.layer_{layer_id}.proj_b"] = torch.randn(32, 8, dtype=torch.bfloat16)

    raw_state = {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()}
    combined = {**raw_state, **bridge_tensors}

    ckpt_sf = tmp_path / "alesha_synth.safetensors"
    ckpt_json = ckpt_sf.with_suffix(".json")
    save_file(combined, str(ckpt_sf), metadata={"format": "alesha-v3"})
    with open(ckpt_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "version": 3,
                "T_max": 5,
                "num_tensors": len(combined),
                "loop_config": {
                    **cfg.to_dict(),
                    "t_max": None,
                    "max_trained_passes": 5,
                },
            },
            f,
            indent=2,
        )

    # inspect_checkpoint handles version: 3 + max_trained_passes + dflash_bridges detection
    info = inspect_checkpoint(ckpt_sf)
    assert info["schema_version"] == 3
    assert info["format"] == "alesha-v3"
    assert info["config"] is not None
    assert info["config"].t_max == 5
    assert info["num_tensors"] == len(raw_state) + 9
    assert info["num_adapter_tensors"] == len(raw_state)
    assert info["extra_sidecar_keys"] == sorted(bridge_tensors.keys())

    # Disabling preserve_extra_prefixes under strict=True must fail on unexpected dflash_bridges.* keys
    target_strict = FlashLoopAdapter(cfg)
    with pytest.raises(ValueError, match="Adapter key mismatch"):
        load_adapter(ckpt_sf, adapter=target_strict, strict=True, preserve_extra_prefixes=())

    # Default preserve_extra_prefixes=("dflash_bridges.",) loads adapter strictly & captures 9/9 bridges
    target = FlashLoopAdapter(cfg)
    loaded_cfg, _, load_info = load_adapter(ckpt_sf, adapter=target, strict=True, device="cpu")
    assert loaded_cfg.t_max == 5
    assert load_info["num_loaded_adapter_tensors"] == len(raw_state)
    assert load_info["preserved_extra_keys"] == sorted(bridge_tensors.keys())
    assert set(target._extra_sidecar_tensors.keys()) == set(bridge_tensors.keys())
    for k, orig in bridge_tensors.items():
        got = target._extra_sidecar_tensors[k]
        assert got.dtype == orig.dtype
        assert torch.equal(got, orig)

    # Truly unexpected keys (not matching preserve_extra_prefixes) must STILL fail under strict=True
    bogus_sf = tmp_path / "alesha_bogus.safetensors"
    save_file({**combined, "unexpected_foo.weight": torch.ones(4)}, str(bogus_sf), metadata={"format": "alesha-v3"})
    with open(bogus_sf.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump({"version": 3, "loop_config": cfg.to_dict()}, f)
    with pytest.raises(ValueError, match="Adapter key mismatch"):
        load_adapter(bogus_sf, adapter=FlashLoopAdapter(cfg), strict=True)

    # save_adapter re-emits preserved dflash_bridges.* verbatim (max_abs == 0.0, even when adapter dtype=bf16)
    rt_sf = tmp_path / "roundtrip.safetensors"
    save_adapter(target, rt_sf, dtype=torch.bfloat16)
    rt_raw = load_file(str(rt_sf), device="cpu")
    assert len(rt_raw) == len(raw_state) + 9
    for k, orig in bridge_tensors.items():
        assert k in rt_raw
        assert rt_raw[k].dtype == orig.dtype
        max_abs = (rt_raw[k].float() - orig.float()).abs().max().item()
        assert max_abs == 0.0
        assert torch.equal(rt_raw[k], orig)

    # Reload round-tripped checkpoint cleanly
    target2 = FlashLoopAdapter(cfg)
    _, _, rt_info = load_adapter(rt_sf, adapter=target2, strict=True, device="cpu")
    assert rt_info["preserved_extra_keys"] == sorted(bridge_tensors.keys())
    for k, orig in bridge_tensors.items():
        assert torch.equal(target2._extra_sidecar_tensors[k], orig)


@pytest.mark.skipif(not SLIDER_CKPT.exists(), reason="MIT sliderforthewin ckpt_final.safetensors not present")
def test_sliderforthewin_real_ckpt_inspect_load_and_roundtrip(tmp_path: Path):
    info = inspect_checkpoint(SLIDER_CKPT)
    assert info["schema_version"] == 3
    assert info["format"] == "alesha-v3"
    assert info["geometry_id"] == "G1"
    assert info["num_tensors"] == 863
    assert info["num_adapter_tensors"] == 854
    assert len(info["extra_sidecar_keys"]) == 9

    cfg = info["config"]
    assert cfg is not None
    assert cfg.geometry_id == "G1"
    assert cfg.core_start == 16
    assert cfg.core_end == 32
    assert cfg.coda_lora_layers == 8
    assert cfg.t_max == 9
    assert cfg.max_trained_slot == 7

    expected_bridges = sorted(
        f"dflash_bridges.layer_{lid}.{suffix}"
        for lid in (25, 35, 45)
        for suffix in ("norm.weight", "proj_a", "proj_b")
    )
    assert info["extra_sidecar_keys"] == expected_bridges

    adapter = FlashLoopAdapter(cfg)
    assert len(adapter.state_dict()) == 854

    loaded_cfg, raw_tensors, load_info = load_adapter(SLIDER_CKPT, adapter=adapter, strict=True, device="cpu")
    assert loaded_cfg.geometry_id == "G1"
    assert load_info["num_loaded_adapter_tensors"] == 854
    assert load_info["preserved_extra_keys"] == expected_bridges
    assert len(adapter._extra_sidecar_tensors) == 9

    for k in expected_bridges:
        diff = (adapter._extra_sidecar_tensors[k] - raw_tensors[k]).abs().max().item()
        assert diff == 0.0

    # Round-trip save_adapter must preserve all 9 dflash_bridges.* verbatim (max_abs == 0.0)
    rt_path = tmp_path / "slider_roundtrip.safetensors"
    save_adapter(adapter, rt_path)
    rt_info = inspect_checkpoint(rt_path)
    assert rt_info["num_tensors"] == 863
    assert rt_info["num_adapter_tensors"] == 854
    assert rt_info["extra_sidecar_keys"] == expected_bridges

    rt_tensors = load_file(str(rt_path), device="cpu")
    for k in expected_bridges:
        max_abs = (rt_tensors[k] - raw_tensors[k]).abs().max().item()
        assert max_abs == 0.0, f"Bridge tensor {k} drifted: max_abs={max_abs}"
        assert torch.equal(rt_tensors[k], raw_tensors[k])

    for k, v in adapter.state_dict().items():
        assert torch.equal(rt_tensors[k], v)


# -----------------------------------------------------------------------------
# 2. Zero-dispatch pre-folded serving sidecar export/load & parity
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("num_passes", [2, 3, 5])
@pytest.mark.parametrize("export_dtype", [torch.float32, torch.bfloat16])
def test_prefold_export_synthetic_parity_and_sharing(
    tmp_path: Path,
    num_passes: int,
    export_dtype: torch.dtype,
):
    adapter = _make_perturbed_tiny_adapter(seed=314 + num_passes, max_passes=6, t_max=4, fp32_lora_eval=True)
    cfg = adapter.cfg

    out_path = tmp_path / f"prefold_t{num_passes}_{export_dtype}.safetensors"
    saved_sf = export_prefolded_sidecar(adapter, out_path, num_passes=num_passes, dtype=export_dtype)
    assert saved_sf == out_path
    assert saved_sf.exists()
    assert saved_sf.with_suffix(".json").exists()

    sidecar = load_prefolded_sidecar(saved_sf, device="cpu", check_finite=True)
    assert sidecar.num_passes == num_passes
    assert sidecar.dtype == export_dtype
    assert sidecar.gate_dtype == torch.float32
    assert sidecar.manifest["format"] == PREFOLD_FORMAT
    assert sidecar.manifest["schema_version"] == PREFOLD_SCHEMA_VERSION
    assert sorted(sidecar.passes.keys()) == list(range(1, num_passes))

    # Shared matrices must not be duplicated across passes when T >= 3
    if num_passes >= 3:
        e1, e2 = sidecar.get_entry(1), sidecar.get_entry(2)
        assert e1 is not None and e2 is not None
        assert e1.entry_a_t.data_ptr() == e2.entry_a_t.data_ptr()
        assert e1.entry_b_t.data_ptr() == e2.entry_b_t.data_ptr()
        assert sidecar.get_mixer(0, 1).mix_a_t.data_ptr() == sidecar.get_mixer(0, 2).mix_a_t.data_ptr()
        l1 = sidecar.get_core_lora(0, "linear_attn.in_proj_qkv", 1)
        l2 = sidecar.get_core_lora(0, "linear_attn.in_proj_qkv", 2)
        assert l1 is not None and l2 is not None
        assert l1.a_t.data_ptr() == l2.a_t.data_ptr()
        assert l1.b_eff_t.data_ptr() != l2.b_eff_t.data_ptr()

    # Self-contained header fallback: remove .json manifest and confirm load still works identically
    saved_sf.with_suffix(".json").unlink()
    sidecar_no_json = load_prefolded_sidecar(saved_sf, device="cpu")
    assert sidecar_no_json.num_passes == num_passes
    assert sidecar_no_json.num_tensors == sidecar.num_tensors

    torch.manual_seed(2026)
    anchor_f32 = torch.randn(2, 5, cfg.hc_hidden, dtype=torch.float32)
    m_prev_f32 = torch.randn(2, 5, cfg.hc_hidden, dtype=torch.float32)
    x_hc_f32 = torch.randn(2, 5, cfg.hc_hidden, dtype=torch.float32)

    in_dtype = torch.float32 if export_dtype == torch.float32 else torch.bfloat16
    anchor = anchor_f32.to(in_dtype)
    m_prev = m_prev_f32.to(in_dtype)
    x_hc = x_hc_f32.to(in_dtype)

    tol_f32_io = 1e-4 if export_dtype == torch.float32 else 5e-3

    for p in range(1, num_passes):
        p_idx = p - 1
        rem_idx = num_passes - 1 - p

        # WorkspaceEntry parity (pure weight quantization in FP32 I/O + native-dtype I/O)
        ref_entry_f32 = adapter.apply_entry(anchor_f32, m_prev_f32, pass_idx=p, num_passes=num_passes)
        got_entry_f32 = apply_prefolded_entry(sidecar, anchor_f32, m_prev_f32, pass_idx=p)
        max_entry_err = (ref_entry_f32 - got_entry_f32).abs().max().item()
        assert max_entry_err < tol_f32_io, (
            f"Entry mismatch T={num_passes} p={p} dtype={export_dtype}: max_abs={max_entry_err}"
        )

        ref_entry = adapter.apply_entry(anchor, m_prev, pass_idx=p, num_passes=num_passes)
        got_entry = apply_prefolded_entry(sidecar, anchor, m_prev, pass_idx=p)
        assert got_entry.dtype == anchor.dtype
        assert torch.allclose(
            ref_entry.float(),
            got_entry.float(),
            rtol=1e-4 if export_dtype == torch.float32 else 2e-2,
            atol=1e-4 if export_dtype == torch.float32 else 1e-2,
        )

        # Every core step: Mixer + every LoRA projection parity
        for step_idx, lid in enumerate(range(cfg.core_start, cfg.core_end)):
            ref_mix_f32 = adapter.apply_mixer(step_idx, x_hc_f32, m_prev_f32, pass_idx=p, num_passes=num_passes)
            got_mix_f32 = apply_prefolded_mixer(sidecar, x_hc_f32, m_prev_f32, step_idx=step_idx, pass_idx=p)
            max_mix_err = (ref_mix_f32 - got_mix_f32).abs().max().item()
            assert max_mix_err < tol_f32_io, (
                f"Mixer mismatch step={step_idx} T={num_passes} p={p}: max_abs={max_mix_err}"
            )

            ref_mix = adapter.apply_mixer(step_idx, x_hc, m_prev, pass_idx=p, num_passes=num_passes)
            got_mix = apply_prefolded_mixer(sidecar, x_hc, m_prev, step_idx=step_idx, pass_idx=p)
            assert got_mix.dtype == x_hc.dtype
            assert torch.allclose(
                ref_mix.float(),
                got_mix.float(),
                rtol=1e-4 if export_dtype == torch.float32 else 2e-2,
                atol=1e-4 if export_dtype == torch.float32 else 1e-2,
            )

            for proj_path, (in_dim, out_dim) in cfg.projection_dims_for_layer(lid).items():
                x_tok_f32 = torch.randn(2, 4, in_dim, dtype=torch.float32)
                x_tok = x_tok_f32.to(in_dtype)
                lora = adapter.get_core_lora(step_idx, proj_path)
                assert lora is not None
                lora.set_active(True)
                ref_delta_f32 = lora.delta(
                    x_tok_f32,
                    p_idx=p_idx,
                    rem_idx=rem_idx,
                    max_slot=cfg.max_trained_slot,
                )
                assert ref_delta_f32 is not None
                got_delta_f32 = apply_prefolded_lora(
                    sidecar,
                    x_tok_f32,
                    step_idx=step_idx,
                    proj_path=proj_path,
                    pass_idx=p,
                )
                max_lora_err = (ref_delta_f32 - got_delta_f32).abs().max().item()
                assert max_lora_err < (1e-4 if export_dtype == torch.float32 else 2e-2), (
                    f"Core LoRA mismatch step={step_idx} proj={proj_path} p={p}: max_abs={max_lora_err}"
                )

                got_delta = apply_prefolded_lora(
                    sidecar,
                    x_tok,
                    step_idx=step_idx,
                    proj_path=proj_path,
                    pass_idx=p,
                )
                assert got_delta.dtype == x_tok.dtype

                # Also verify base_out addition path & physical layer lookup
                base_out = torch.randn(2, 4, out_dim, dtype=in_dtype)
                added = apply_prefolded_lora(
                    sidecar.get_layer_lora(lid, proj_path, p),  # type: ignore[arg-type]
                    x_tok,
                    base_out=base_out,
                )
                assert torch.equal(added, base_out + got_delta)

    # Coda LoRA parity
    for coda_idx in range(cfg.coda_lora_layers):
        lid = cfg.core_end + coda_idx
        for proj_path, (in_dim, _) in cfg.projection_dims_for_layer(lid).items():
            x_tok_f32 = torch.randn(2, 4, in_dim, dtype=torch.float32)
            lora = adapter.get_coda_lora(coda_idx, proj_path)
            assert lora is not None
            lora.set_active(True)
            ref_delta = lora.delta(x_tok_f32)
            assert ref_delta is not None
            got_delta = apply_prefolded_lora(sidecar, x_tok_f32, coda_idx=coda_idx, proj_path=proj_path)
            max_coda_err = (ref_delta - got_delta).abs().max().item()
            assert max_coda_err < (1e-4 if export_dtype == torch.float32 else 2e-2), (
                f"Coda LoRA mismatch coda={coda_idx} proj={proj_path}: max_abs={max_coda_err}"
            )
            assert sidecar.get_layer_lora(lid, proj_path, 0) is not None

    # Pass-0 / prelude lookup invariants
    assert sidecar.get_layer_lora(0, "linear_attn.out_proj", 1) is None
    assert sidecar.get_layer_lora(cfg.core_start, "linear_attn.out_proj", 0) is None
    assert torch.equal(apply_prefolded_entry(sidecar, anchor, m_prev, pass_idx=0), anchor)
    assert torch.equal(apply_prefolded_mixer(sidecar, x_hc, m_prev, step_idx=0, pass_idx=0), x_hc)


def test_prefold_export_residual_refine_mode(tmp_path: Path):
    adapter = _make_perturbed_tiny_adapter(seed=55, mode="residual_refine", max_passes=4, t_max=3)
    out_sf = export_prefolded_sidecar(adapter, tmp_path / "res_refine.safetensors", num_passes=3, dtype=torch.float32)
    sidecar = load_prefolded_sidecar(out_sf, device="cpu")
    assert sidecar.get_entry(1) is None

    anchor = torch.randn(2, 3, adapter.cfg.hc_hidden)
    m_prev = torch.randn(2, 3, adapter.cfg.hc_hidden)
    x_out = torch.randn(2, 3, adapter.cfg.hc_hidden)
    for p in (1, 2):
        assert torch.equal(apply_prefolded_entry(sidecar, anchor, m_prev, pass_idx=p), m_prev)
        ref_rg = adapter.apply_residual_gate(x_out, m_prev, pass_idx=p)
        got_rg = apply_prefolded_residual_gate(sidecar, x_out, m_prev, pass_idx=p)
        assert (ref_rg - got_rg).abs().max().item() < 1e-6


@pytest.mark.skipif(not SLIDER_CKPT.exists(), reason="MIT sliderforthewin ckpt_final.safetensors not present")
def test_prefold_export_real_sliderforthewin_t2_and_t3(tmp_path: Path):
    info = inspect_checkpoint(SLIDER_CKPT)
    cfg = info["config"]
    assert cfg is not None
    cfg_eval = cfg.with_overrides(fp32_lora_eval=True)

    adapter = FlashLoopAdapter(cfg_eval)
    load_adapter(SLIDER_CKPT, adapter=adapter, strict=True, device="cpu")
    adapter.eval()

    orig_mb = SLIDER_CKPT.stat().st_size / 1e6
    assert 260.0 < orig_mb < 295.0  # ~281 MB decimal (~268 MiB)

    torch.manual_seed(42)
    anchor_f32 = torch.randn(1, 3, cfg.hc_hidden, dtype=torch.float32)
    m_prev_f32 = torch.randn(1, 3, cfg.hc_hidden, dtype=torch.float32)
    x_hc_f32 = torch.randn(1, 3, cfg.hc_hidden, dtype=torch.float32)

    # Verify BF16 serving sidecar for both T=2 and T=3: size (~130-160 MB) + numerical parity
    for T in (2, 3):
        bf16_path = tmp_path / f"slider_prefold_t{T}_bf16.safetensors"
        export_prefolded_sidecar(adapter, bf16_path, num_passes=T, dtype=torch.bfloat16)
        sidecar = load_prefolded_sidecar(bf16_path, device="cpu")

        sidecar_mb = bf16_path.stat().st_size / 1e6
        assert 120.0 <= sidecar_mb <= 165.0, (
            f"Expected BF16 prefolded sidecar in ~130-160 MB range for T={T}, got {sidecar_mb:.2f} MB"
        )
        assert sidecar_mb < orig_mb * 0.60

        anchor_bf16 = anchor_f32.bfloat16()
        m_prev_bf16 = m_prev_f32.bfloat16()
        x_hc_bf16 = x_hc_f32.bfloat16()

        for p in range(1, T):
            p_idx = p - 1
            rem_idx = T - 1 - p

            # WorkspaceEntry parity (BF16 sidecar vs live FlashLoopAdapter)
            ref_e = adapter.apply_entry(anchor_bf16, m_prev_bf16, pass_idx=p, num_passes=T)
            got_e = apply_prefolded_entry(sidecar, anchor_bf16, m_prev_bf16, pass_idx=p)
            err_e = (ref_e.float() - got_e.float()).abs().max().item()
            assert err_e < 2e-2, f"Real ckpt BF16 entry err T={T} p={p}: {err_e}"

            # Sample both linear_attention (step 0 -> L16) and full_attention (step 3 -> L19) + last step (15 -> L31)
            for step_idx in (0, 3, 15):
                lid = cfg.core_start + step_idx
                ref_m = adapter.apply_mixer(step_idx, x_hc_bf16, m_prev_bf16, pass_idx=p, num_passes=T)
                got_m = apply_prefolded_mixer(sidecar, x_hc_bf16, m_prev_bf16, step_idx=step_idx, pass_idx=p)
                err_m = (ref_m.float() - got_m.float()).abs().max().item()
                assert err_m < 2e-2, f"Real ckpt BF16 mixer err T={T} p={p} step={step_idx}: {err_m}"

                for proj_path, (in_dim, _) in cfg.projection_dims_for_layer(lid).items():
                    x_tok = torch.randn(1, 3, in_dim, dtype=torch.bfloat16)
                    lora = adapter.get_core_lora(step_idx, proj_path)
                    assert lora is not None
                    lora.set_active(True)
                    ref_d = lora.delta(x_tok, p_idx=p_idx, rem_idx=rem_idx, max_slot=cfg.max_trained_slot)
                    assert ref_d is not None
                    got_d = apply_prefolded_lora(sidecar, x_tok, step_idx=step_idx, proj_path=proj_path, pass_idx=p)
                    err_d = (ref_d.float() - got_d.float()).abs().max().item()
                    assert err_d < 2e-2, f"Real ckpt BF16 LoRA err T={T} p={p} {proj_path}: {err_d}"

        # Sample coda layer 0 (GDN) and 3 (QSA)
        for coda_idx in (0, 3):
            lid = cfg.core_end + coda_idx
            for proj_path, (in_dim, _) in cfg.projection_dims_for_layer(lid).items():
                x_tok = torch.randn(1, 3, in_dim, dtype=torch.bfloat16)
                lora = adapter.get_coda_lora(coda_idx, proj_path)
                assert lora is not None
                lora.set_active(True)
                ref_d = lora.delta(x_tok)
                assert ref_d is not None
                got_d = apply_prefolded_lora(sidecar, x_tok, coda_idx=coda_idx, proj_path=proj_path)
                err_d = (ref_d.float() - got_d.float()).abs().max().item()
                assert err_d < 2e-2, f"Real ckpt BF16 coda LoRA err coda={coda_idx} {proj_path}: {err_d}"

    # Verify exact FP32 numerical parity (max_abs < 1e-4) on real ckpt_final for T=3
    fp32_path = tmp_path / "slider_prefold_t3_fp32.safetensors"
    export_prefolded_sidecar(adapter, fp32_path, num_passes=3, dtype=torch.float32)
    sidecar_f32 = load_prefolded_sidecar(fp32_path, device="cpu")
    for p in (1, 2):
        p_idx, rem_idx = p - 1, 3 - 1 - p
        ref_e = adapter.apply_entry(anchor_f32, m_prev_f32, pass_idx=p, num_passes=3)
        got_e = apply_prefolded_entry(sidecar_f32, anchor_f32, m_prev_f32, pass_idx=p)
        assert (ref_e - got_e).abs().max().item() < 1e-4

        for step_idx in (0, 3, 15):
            lid = cfg.core_start + step_idx
            ref_m = adapter.apply_mixer(step_idx, x_hc_f32, m_prev_f32, pass_idx=p, num_passes=3)
            got_m = apply_prefolded_mixer(sidecar_f32, x_hc_f32, m_prev_f32, step_idx=step_idx, pass_idx=p)
            assert (ref_m - got_m).abs().max().item() < 1e-4

            for proj_path, (in_dim, _) in cfg.projection_dims_for_layer(lid).items():
                x_tok = torch.randn(1, 3, in_dim, dtype=torch.float32)
                lora = adapter.get_core_lora(step_idx, proj_path)
                assert lora is not None
                lora.set_active(True)
                ref_d = lora.delta(x_tok, p_idx=p_idx, rem_idx=rem_idx, max_slot=cfg.max_trained_slot)
                assert ref_d is not None
                got_d = apply_prefolded_lora(sidecar_f32, x_tok, step_idx=step_idx, proj_path=proj_path, pass_idx=p)
                assert (ref_d - got_d).abs().max().item() < 1e-4


def test_prefold_export_cli_entrypoint(tmp_path: Path):
    adapter = _make_perturbed_tiny_adapter(seed=88, max_passes=6, t_max=4)
    in_ckpt = tmp_path / "in_adapter.safetensors"
    out_sidecar = tmp_path / "cli_out_t2.safetensors"
    save_adapter(adapter, in_ckpt)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "src" / "flash_loop" / "prefold_export.py"),
            "--in-ckpt",
            str(in_ckpt),
            "--out",
            str(out_sidecar),
            "--passes",
            "2",
            "--dtype",
            "bf16",
            "--json-summary",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["num_passes"] == 2
    assert summary["dtype"] == "bfloat16"
    assert summary["gate_dtype"] == "float32"
    assert summary["out_bytes"] < summary["in_bytes"]
    assert out_sidecar.exists()
    assert out_sidecar.with_suffix(".json").exists()

    loaded = load_prefolded_sidecar(out_sidecar, device="cpu")
    assert loaded.num_passes == 2
    assert loaded.dtype == torch.bfloat16
    assert loaded.gate_dtype == torch.float32
