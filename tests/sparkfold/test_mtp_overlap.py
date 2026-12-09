"""Phase 3 CPU unit tests: 4-step speculative overlap loss, looped stream capture, and MTP export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from flash_loop import FlashLoopAdapter, LoopConfig, save_adapter
from training.capture_loop_streams import (
    CAPTURE_FORMAT,
    REQUIRED_SHARD_TENSORS,
    compute_file_sha256,
    generate_synthetic_shard_dir,
    load_capture_dataset,
    load_manifest,
    load_stream_shard,
    main as capture_main,
)
from training.train_mtp_overlap_5090 import (
    MTPHeadConfig,
    PREFLIGHT_ABORT_EXIT_CODE,
    SPARKFOLD_MTP_EXL3_KEYS,
    SPARKFOLD_MTP_MODELOPT_KEYS,
    StandaloneMTPHead,
    chained_mtp_overlap_loss,
    check_rtx5090_preflight,
    expected_sparkfold_mtp_shapes,
    export_sparkfold_mtp_safetensors,
    main as train_main,
    run_synthetic_smoke,
    speculative_overlap_loss,
)


# =============================================================================
# 1. Speculative Overlap Loss Mathematical Invariants
# =============================================================================


def test_speculative_overlap_loss_exact_match():
    """Exact q == p yields total_loss == 0, kl == 0, overlap == 0, expected_accept == 1."""
    gen = torch.Generator().manual_seed(101)
    V = 32
    logits = torch.randn((8, V), generator=gen, dtype=torch.float32) * 1.7
    top_v, top_i = torch.topk(logits, V, dim=-1)
    lse = torch.logsumexp(logits, dim=-1)

    for temp in (1.0, 0.7, 1.5):
        total, kl, ov, acc = speculative_overlap_loss(
            logits, top_i, top_v, lse, temperature=temp, alpha_overlap=1.0
        )
        assert abs(float(total.item())) < 1e-5
        assert abs(float(kl.item())) < 1e-5
        assert abs(float(ov.item())) < 1e-5
        assert abs(float(acc.item()) - 1.0) < 1e-5

    # Sparse top-K exact match (student_logits == full target logits, non-zero tail mass)
    V_big, K = 128, 16
    big_logits = torch.randn((6, V_big), generator=gen, dtype=torch.float32) * 0.8
    s_top_v, s_top_i = torch.topk(big_logits, K, dim=-1)
    s_lse = torch.logsumexp(big_logits, dim=-1)
    total_s, kl_s, ov_s, acc_s = speculative_overlap_loss(
        big_logits, s_top_i, s_top_v, s_lse, temperature=1.0, alpha_overlap=1.0
    )
    assert abs(float(total_s.item())) < 1e-5
    assert abs(float(kl_s.item())) < 1e-5
    assert abs(float(ov_s.item())) < 1e-5
    assert abs(float(acc_s.item()) - 1.0) < 1e-5


def test_speculative_overlap_loss_disjoint_distributions():
    """Disjoint distributions yield overlap_loss ~ 1.0 and expected_accept ~ 0.0."""
    V = 16
    target_logits = torch.full((4, V), -50.0, dtype=torch.float32)
    target_logits[:, 0] = 50.0
    student_logits = torch.full((4, V), -50.0, dtype=torch.float32)
    student_logits[:, 1] = 50.0

    top_v, top_i = torch.topk(target_logits, V, dim=-1)
    lse = torch.logsumexp(target_logits, dim=-1)

    total, kl, ov, acc = speculative_overlap_loss(
        student_logits, top_i, top_v, lse, temperature=1.0, alpha_overlap=1.0
    )
    assert torch.isfinite(total) and torch.isfinite(kl) and torch.isfinite(ov) and torch.isfinite(acc)
    assert float(ov.item()) > 0.9999
    assert float(acc.item()) < 1e-4
    assert float(kl.item()) > 10.0


def test_speculative_overlap_loss_matches_analytical_tv_and_kl():
    """Overlap loss equals exact Total Variation distance 0.5 * ||p - q||_1 on full and lumped-tail supports."""
    gen = torch.Generator().manual_seed(202)
    V = 48
    student_logits = torch.randn((3, 4, V), generator=gen, dtype=torch.float32)
    target_logits = torch.randn((3, 4, V), generator=gen, dtype=torch.float32) * 1.3
    top_v, top_i = torch.topk(target_logits, V, dim=-1)
    lse = torch.logsumexp(target_logits, dim=-1)

    alpha = 2.5
    total, kl, ov, acc = speculative_overlap_loss(
        student_logits, top_i, top_v, lse, temperature=1.0, alpha_overlap=alpha
    )

    p = torch.softmax(target_logits, dim=-1)
    q = torch.softmax(student_logits, dim=-1)
    log_p = torch.log_softmax(target_logits, dim=-1)
    log_q = torch.log_softmax(student_logits, dim=-1)

    expected_tv = (0.5 * torch.abs(p - q).sum(dim=-1)).mean()
    expected_accept = torch.minimum(p, q).sum(dim=-1).mean()
    expected_kl = (p * (log_p - log_q)).sum(dim=-1).mean()
    expected_total = expected_kl + alpha * expected_tv

    assert torch.allclose(ov, expected_tv, atol=1e-5)
    assert torch.allclose(acc, expected_accept, atol=1e-5)
    assert torch.allclose(kl, expected_kl, atol=1e-5)
    assert torch.allclose(total, expected_total, atol=1e-5)

    # Verify sparse top-K lumped-tail Total Variation identity
    V_sp, K_sp = 128, 20
    s_lg = torch.randn((10, V_sp), generator=gen, dtype=torch.float32)
    t_lg = torch.randn((10, V_sp), generator=gen, dtype=torch.float32)
    sp_v, sp_i = torch.topk(t_lg, K_sp, dim=-1)
    sp_lse = torch.logsumexp(t_lg, dim=-1)

    _, _, ov_sp, acc_sp = speculative_overlap_loss(s_lg, sp_i, sp_v, sp_lse, alpha_overlap=1.0)
    p_sp = torch.exp(sp_v - sp_lse.unsqueeze(-1))
    p_tail = (1.0 - p_sp.sum(dim=-1)).clamp(min=0.0)
    q_full = torch.softmax(s_lg, dim=-1)
    q_sp = torch.gather(q_full, -1, sp_i)
    q_tail = (1.0 - q_sp.sum(dim=-1)).clamp(min=0.0)
    lumped_tv = (0.5 * (torch.abs(p_sp - q_sp).sum(dim=-1) + torch.abs(p_tail - q_tail))).mean()

    assert torch.allclose(ov_sp, lumped_tv, atol=1e-5)
    assert torch.allclose(acc_sp, 1.0 - lumped_tv, atol=1e-5)


def test_speculative_overlap_loss_sparse_top64_tail_stability_and_gradients():
    """Sparse top-64 + lse tail mass stays finite and yields non-zero gradients w.r.t. student_logits."""
    gen = torch.Generator().manual_seed(303)
    N, V, K = 16, 2048, 64

    # Mix peaked, medium, and flat target rows so tail mass spans [~0, ~0.5+]
    scales = torch.linspace(0.2, 3.0, N).unsqueeze(-1)
    target_full = torch.randn((N, V), generator=gen, dtype=torch.float32) * scales
    top_v, top_i = torch.topk(target_full, K, dim=-1)
    lse = torch.logsumexp(target_full, dim=-1)

    # Confirm genuine non-trivial tail mass is present
    tail_mass = 1.0 - torch.exp(top_v - lse.unsqueeze(-1)).sum(dim=-1)
    assert float(tail_mass.max().item()) > 0.2

    student_logits = (torch.randn((N, V), generator=gen, dtype=torch.float32) * 0.7).requires_grad_(True)
    total, kl, ov, acc = speculative_overlap_loss(
        student_logits, top_i, top_v, lse, temperature=1.0, alpha_overlap=1.0
    )
    for scalar in (total, kl, ov, acc):
        assert bool(torch.isfinite(scalar).item())
    assert float(kl.item()) >= 0.0
    assert 0.0 <= float(ov.item()) <= 1.0
    assert 0.0 <= float(acc.item()) <= 1.0

    total.backward()
    assert student_logits.grad is not None
    assert bool(torch.isfinite(student_logits.grad).all().item())
    assert float(student_logits.grad.abs().sum().item()) > 0.0

    # Pure overlap_loss gradient check
    student_logits_ov = (torch.randn((N, V), generator=gen, dtype=torch.float32) * 0.7).requires_grad_(True)
    _, _, ov_only, _ = speculative_overlap_loss(student_logits_ov, top_i, top_v, lse, alpha_overlap=1.0)
    ov_only.backward()
    assert student_logits_ov.grad is not None
    assert bool(torch.isfinite(student_logits_ov.grad).all().item())
    assert float(student_logits_ov.grad.abs().sum().item()) > 0.0

    # Padded -inf entry + draft vocab_col_map stability check
    padded_v = top_v.clone()
    padded_i = top_i.clone()
    padded_v[:, -1] = float("-inf")
    padded_i[:, -1] = -1
    col_map = torch.full((V,), -1, dtype=torch.long)
    draft_V = 1024
    col_map[:draft_V] = torch.arange(draft_V, dtype=torch.long)
    draft_logits = torch.randn((N, draft_V), generator=gen, dtype=torch.float32, requires_grad=True)
    t_d, kl_d, ov_d, acc_d = speculative_overlap_loss(
        draft_logits, padded_i, padded_v, lse, vocab_col_map=col_map
    )
    for scalar in (t_d, kl_d, ov_d, acc_d):
        assert bool(torch.isfinite(scalar).item())
    t_d.backward()
    assert draft_logits.grad is not None and bool(torch.isfinite(draft_logits.grad).all().item())


def test_chained_mtp_overlap_loss_4_steps_and_custom_weights():
    """4-step chained rollout matches exact weighted aggregation and survival acceptance."""
    gen = torch.Generator().manual_seed(404)
    N, V, K = 10, 64, 16

    s_list, i_list, v_list, lse_list, m_list = [], [], [], [], []
    manual_totals, manual_accepts = [], []

    for d in range(4):
        s_lg = (torch.randn((N, V), generator=gen, dtype=torch.float32) * (0.6 + 0.2 * d)).requires_grad_(True)
        t_lg = torch.randn((N, V), generator=gen, dtype=torch.float32) * 1.2
        tv, ti = torch.topk(t_lg, K, dim=-1)
        tlse = torch.logsumexp(t_lg, dim=-1)
        row_mask = (torch.arange(N) < (N - d)).float()

        s_list.append(s_lg)
        i_list.append(ti)
        v_list.append(tv)
        lse_list.append(tlse)
        m_list.append(row_mask)

        t_d, _, _, acc_d = speculative_overlap_loss(
            s_lg.detach(), ti, tv, tlse, alpha_overlap=1.25, mask=row_mask
        )
        manual_totals.append(float(t_d.item()))
        manual_accepts.append(float(acc_d.item()))

    custom_weights = (0.5, 0.3, 0.15, 0.05)
    loss, metrics = chained_mtp_overlap_loss(
        s_list,
        i_list,
        v_list,
        lse_list,
        step_weights=custom_weights,
        alpha_overlap=1.25,
        step_masks=m_list,
    )
    expected_loss = sum(w * t for w, t in zip(custom_weights, manual_totals)) / sum(custom_weights)
    assert abs(float(loss.item()) - expected_loss) < 1e-5
    assert len(metrics["per_step_accept"]) == 4

    # Analytical multi-step expected accepted draft tokens: sum_{d=1}^4 prod_{j=1}^d alpha_j
    surv = 1.0
    exp_toks = 0.0
    for a in manual_accepts:
        surv *= a
        exp_toks += surv
    assert abs(metrics["expected_accepted_tokens"] - exp_toks) < 1e-5

    loss.backward()
    for s_lg in s_list:
        assert s_lg.grad is not None
        assert bool(torch.isfinite(s_lg.grad).all().item())
        assert float(s_lg.grad.abs().sum().item()) > 0.0

    # Extreme one-hot step weights isolate single rollout step cleanly
    s_det = [t.detach().clone().requires_grad_(True) for t in s_list]
    loss_step0, _ = chained_mtp_overlap_loss(
        s_det, i_list, v_list, lse_list, step_weights=(1.0, 0.0, 0.0, 0.0), alpha_overlap=1.25, step_masks=m_list
    )
    assert abs(float(loss_step0.item()) - manual_totals[0]) < 1e-5
    loss_step0.backward()
    assert s_det[0].grad is not None and float(s_det[0].grad.abs().sum().item()) > 0.0
    for inactive in s_det[1:]:
        assert inactive.grad is None or float(inactive.grad.abs().sum().item()) == 0.0


# =============================================================================
# 2. Looped 4-Stream Synthetic Capture Roundtrip + Adapter Provenance
# =============================================================================


def test_capture_loop_streams_synthetic_roundtrip_and_adapter_metadata(tmp_path: Path):
    """Synthetic shard capture writes valid BF16 4-stream shards + manifest with adapter SHA256."""
    cfg = LoopConfig.make_tiny(
        geometry_id="G0",
        num_passes=3,
        kv_mode="shared_prefix",
        loop_span="think_only",
        k_loop=4,
        hidden_size=32,
        hc_count=4,
        vocab_size=128,
    )
    adapter = FlashLoopAdapter(cfg)
    adapter_sf = save_adapter(adapter, tmp_path / "loop_g0_adapter.safetensors")
    expected_sha = compute_file_sha256(adapter_sf)

    shard_dir = tmp_path / "captured_shards"
    manifest_path = generate_synthetic_shard_dir(
        shard_dir,
        cfg,
        num_shards=2,
        seqs_per_shard=2,
        seq_len=32,
        topk=32,
        seed=17,
        adapter_path=adapter_sf,
    )
    assert manifest_path.is_file()

    manifest = load_manifest(shard_dir)
    assert manifest["format"] == CAPTURE_FORMAT
    assert manifest["synthetic"] is True
    assert manifest["num_shards"] == 2
    assert manifest["total_tokens"] == 2 * 2 * 32
    prov = manifest["loop_provenance"]
    assert prov["geometry_id"] == "G0"
    assert prov["num_passes"] == 3
    assert prov["kv_mode"] == "shared_prefix"
    assert prov["loop_span"] == "think_only"
    assert prov["k_loop"] == 4
    assert prov["adapter_sha256"] == expected_sha

    _, loaded = load_capture_dataset(shard_dir, verify_sha256=True)
    assert len(loaded) == 2

    for item in loaded:
        tensors, hdr = load_stream_shard(item["path"])
        assert set(REQUIRED_SHARD_TENSORS).issubset(set(tensors.keys()))
        S = 2 * 32
        assert tensors["streams"].shape == (S, 4 * 32)
        assert tensors["streams"].dtype == torch.bfloat16
        assert tensors["tokens"].shape == (S,) and tensors["tokens"].dtype == torch.int32
        assert tensors["top_i"].shape == (S, 32) and tensors["top_i"].dtype == torch.int32
        assert tensors["top_v"].shape == (S, 32) and tensors["top_v"].dtype == torch.float32
        assert tensors["lse"].shape == (S,) and tensors["lse"].dtype == torch.float32
        assert tensors["think_mask"].shape == (S,) and tensors["think_mask"].dtype == torch.bool
        assert tensors["gen_mask"].shape == (S,) and tensors["gen_mask"].dtype == torch.bool
        # Both <think> and visible tokens present
        assert bool(tensors["think_mask"].any().item())
        assert bool((~tensors["think_mask"]).any().item())
        # Probability simplex invariant
        p_sum = torch.exp(tensors["top_v"] - tensors["lse"].unsqueeze(-1)).sum(dim=-1)
        assert bool((p_sum <= 1.0 + 1e-4).all().item())
        assert bool((tensors["lse"] + 1e-4 >= tensors["top_v"][:, 0]).all().item())
        # Safetensors header provenance stamp
        assert hdr["geometry_id"] == "G0"
        assert hdr["num_passes"] == "3"
        assert hdr["kv_mode"] == "shared_prefix"
        assert hdr["k_loop"] == "4"
        assert hdr["adapter_sha256"] == expected_sha

    # CLI smoke test in --synthetic --tiny mode
    cli_dir = tmp_path / "cli_shards"
    rc = capture_main(
        [
            "--out",
            str(cli_dir),
            "--synthetic",
            "--tiny",
            "--geometry",
            "G1",
            "--passes",
            "2",
            "--kv-mode",
            "shared_prefix",
            "--k-loop",
            "6",
            "--adapter",
            str(adapter_sf),
            "--num-shards",
            "1",
            "--seqs-per-shard",
            "1",
            "--seq-len",
            "24",
            "--topk",
            "16",
        ]
    )
    assert rc == 0
    cli_manifest = load_manifest(cli_dir)
    assert cli_manifest["loop_provenance"]["geometry_id"] == "G1"
    assert cli_manifest["loop_provenance"]["num_passes"] == 2
    assert cli_manifest["loop_provenance"]["k_loop"] == 6
    assert cli_manifest["loop_provenance"]["adapter_sha256"] == expected_sha


# =============================================================================
# 3. RTX 5090 Read-Only Preflight Guard
# =============================================================================


def test_rtx5090_preflight_readonly_and_exit_code_4(tmp_path: Path):
    """Preflight aborts cleanly with exit code 4 on game mode or low VRAM and never mutates flags."""
    clean_procs = lambda: ["systemd", "python3", "sshd"]  # noqa: E731
    plenty_vram = lambda: (24 * (1 << 30), 32 * (1 << 30))  # noqa: E731
    low_vram = lambda: (4 * (1 << 30), 32 * (1 << 30))  # noqa: E731

    # 1. Healthy GPU
    ok_res = check_rtx5090_preflight(
        min_free_vram_gb=8.0,
        env={},
        gpu_mem_fn=plenty_vram,
        process_list_fn=clean_procs,
    )
    assert ok_res.ok is True and ok_res.exit_code == 0

    # 2. GAME_MODE_FLAG env toggle
    gm_env = check_rtx5090_preflight(
        env={"GAME_MODE_FLAG": "1"},
        gpu_mem_fn=plenty_vram,
        process_list_fn=clean_procs,
    )
    assert gm_env.ok is False and gm_env.exit_code == PREFLIGHT_ABORT_EXIT_CODE == 4

    # 3. GAME_MODE_FLAG pointing to existing flag file (must NOT delete or alter it!)
    flag_file = tmp_path / "game_mode.flag"
    flag_file.write_text("active\n", encoding="utf-8")
    gm_file = check_rtx5090_preflight(
        env={"GAME_MODE_FLAG": str(flag_file)},
        gpu_mem_fn=plenty_vram,
        process_list_fn=clean_procs,
    )
    assert gm_file.ok is False and gm_file.exit_code == 4
    assert flag_file.is_file() and flag_file.read_text(encoding="utf-8") == "active\n"

    # 4. Active gaming process
    gm_proc = check_rtx5090_preflight(
        env={},
        gpu_mem_fn=plenty_vram,
        process_list_fn=lambda: ["systemd", "gamescope", "steam_app_1091500"],
    )
    assert gm_proc.ok is False and gm_proc.exit_code == 4

    # 5. Insufficient free VRAM
    vram_res = check_rtx5090_preflight(
        min_free_vram_gb=8.0,
        env={},
        gpu_mem_fn=low_vram,
        process_list_fn=clean_procs,
    )
    assert vram_res.ok is False and vram_res.exit_code == 4


# =============================================================================
# 4. 3-Step --synthetic-smoke Training & SparkFold MTP Safetensors Export
# =============================================================================


def test_train_mtp_overlap_5090_synthetic_smoke_and_export(tmp_path: Path):
    """3-step --synthetic-smoke reduces loss, raises expected accept, and exports exact SparkFold keys."""
    out_sf = tmp_path / "mtp_loop_smoke.safetensors"
    res = run_synthetic_smoke(
        out_sf,
        steps=3,
        lr=5e-3,
        chain_steps=4,
        alpha_overlap=1.0,
        seed=0,
    )

    assert len(res["history"]) == 3
    assert res["final_loss"] < res["initial_loss"], (
        f"Expected loss reduction: initial={res['initial_loss']:.6f}, final={res['final_loss']:.6f}"
    )
    assert res["final_expected_accept"] > res["initial_expected_accept"], (
        f"Expected accept increase: initial={res['initial_expected_accept']:.6f}, "
        f"final={res['final_expected_accept']:.6f}"
    )
    assert out_sf.is_file()

    # Verify exact SparkFold EXL3 TF_MTP_HEAD keys (23 keys, BF16, finite, no forbidden keys)
    sd = load_file(str(out_sf), device="cpu")
    assert set(sd.keys()) == set(SPARKFOLD_MTP_EXL3_KEYS)
    assert len(sd) == 23
    for k, t in sd.items():
        assert k.startswith("mtp.")
        assert ".experts." not in k and ".shared_expert." not in k and ".indexer." not in k
        assert t.dtype == torch.bfloat16
        assert bool(torch.isfinite(t).all().item())

    # Verify safetensors header provenance metadata
    with safe_open(str(out_sf), framework="pt", device="cpu") as f:
        hdr = dict(f.metadata() or {})
    assert hdr["format"] == "tensorfold-mtp-head"
    assert hdr["source"] == "exl3"
    assert hdr["loss"] == "kl+speculative_overlap"
    assert hdr["geometry_id"] == "G0"
    assert hdr["num_passes"] == "3"
    assert hdr["kv_mode"] == "shared_prefix"
    assert hdr["k_loop"] == "4"
    assert hdr["adapter_sha256"] == "0" * 64

    # Verify CLI --synthetic-smoke path end-to-end
    cli_out = tmp_path / "mtp_cli_smoke.safetensors"
    rc = train_main(
        [
            "--synthetic-smoke",
            "--steps",
            "3",
            "--chain-steps",
            "4",
            "--alpha-overlap",
            "1.0",
            "--out",
            str(cli_out),
            "--skip-preflight",
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    cli_sd = load_file(str(cli_out), device="cpu")
    assert set(cli_sd.keys()) == set(SPARKFOLD_MTP_EXL3_KEYS)

    # Verify base-head overwrite protection & strict reload roundtrip
    tiny_cfg = MTPHeadConfig.make_tiny(train_shared_expert=False, bf16_ste=False)
    mod = StandaloneMTPHead(tiny_cfg, seed=9)
    base_path = export_sparkfold_mtp_safetensors(mod, tmp_path / "base_v4.safetensors")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        export_sparkfold_mtp_safetensors(mod, base_path, base_mtp_path=base_path)

    mod_reloaded = StandaloneMTPHead(tiny_cfg, seed=99)
    mod_reloaded.load_sparkfold_mtp_safetensors(base_path, strict=True)
    for name in ("fc_embedding", "fc_hidden", "layers.0.self_attn.q_proj", "layers.0.mlp.gate"):
        pk = name.replace(".", "__")
        assert torch.allclose(
            mod_reloaded.lin[pk], mod.lin[pk].to(torch.bfloat16).float(), atol=1e-6
        )

    # Verify ModelOpt target format exports all 26 keys (including shared_expert linears)
    mo_out = export_sparkfold_mtp_safetensors(
        mod, tmp_path / "mtp_modelopt.safetensors", target_format="modelopt"
    )
    mo_sd = load_file(str(mo_out), device="cpu")
    assert set(mo_sd.keys()) == set(SPARKFOLD_MTP_MODELOPT_KEYS)
    assert len(mo_sd) == 26


def test_production_sparkfold_mtp_shapes_match_qwen38_v4():
    """Default MTPHeadConfig produces exact shapes of SparkFold EXL3 v4 MTP head."""
    shapes = expected_sparkfold_mtp_shapes(MTPHeadConfig(), target_format="exl3")
    assert set(shapes.keys()) == set(SPARKFOLD_MTP_EXL3_KEYS)
    assert shapes["mtp.fc_embedding.weight"] == (2560, 2560)
    assert shapes["mtp.fc_hidden.weight"] == (2560, 2560)
    assert shapes["mtp.pre_fc_norm_embedding.weight"] == (2560,)
    assert shapes["mtp.pre_fc_norm_hidden.weight"] == (10240,)
    assert shapes["mtp.hyper_connection_mixer.hc_norm.weight"] == (10240,)
    assert shapes["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] == (320, 10240)
    assert shapes["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] == (10240, 320)
    assert shapes["mtp.layers.0.attn_hyper_connection.block_inject_weight.weight"] == (4, 10240)
    assert shapes["mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight"] == (4, 10240)
    assert shapes["mtp.layers.0.self_attn.q_proj.weight"] == (12288, 2560)
    assert shapes["mtp.layers.0.self_attn.k_proj.weight"] == (512, 2560)
    assert shapes["mtp.layers.0.self_attn.v_proj.weight"] == (512, 2560)
    assert shapes["mtp.layers.0.self_attn.o_proj.weight"] == (2560, 6144)
    assert shapes["mtp.layers.0.self_attn.q_norm.weight"] == (256,)
    assert shapes["mtp.layers.0.self_attn.k_norm.weight"] == (256,)
    assert shapes["mtp.layers.0.mlp.gate.weight"] == (512, 2560)
    assert shapes["mtp.layers.0.mlp.shared_expert_gate.weight"] == (1, 2560)
