"""CPU-only unit & integration tests for Frozen-Scaffold Continual Merge / R1-UNLOOP and GSPO RLVR."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from safetensors.torch import load_file, save_file
import torch

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    PreludeCacheShard,
    TinySyntheticFrozenTrunk,
)
from flash_loop.adapter import FlashLoopAdapter
from flash_loop.checkpoint import inspect_checkpoint
from flash_loop.config import LoopConfig
from training.continual_merge_gb10 import (
    ContinualMergeConfig,
    assert_frozen_scaffold_unchanged,
    compute_doc_norm_ce_loss,
    freeze_recurrence_scaffold,
    get_readout_start_layer,
    init_synthetic_warmstart_adapter,
    is_frozen_scaffold_key,
    is_trainable_merge_lora_key,
    main as merge_cli_main,
    run_continual_merge,
    save_adapter_with_bridges_atomic,
)
from training.train_rlvr_gspo_gb10 import (
    GSPORLVRConfig,
    compute_group_advantages,
    compute_gspo_loss,
    main as gspo_cli_main,
    run_gspo_rlvr,
    shape_group_rewards,
    verify_code_reward,
    verify_code_reward_detailed,
    verify_math_reward,
)


def _make_warmstart_source_ckpt(
    path: Path,
    *,
    geometry: str = "G0",
    include_bridges: bool = True,
    seed: int = 42,
) -> TupleDict:
    cfg = ContinualMergeConfig(
        merge_mode="domain-merge",
        geometry=geometry,
        passes=(2,),
        kv_mode="full_pass",
        loop_span="all",
        synthetic_smoke=True,
    ).build_loop_config(tiny=True)
    ad = FlashLoopAdapter(cfg)
    init_synthetic_warmstart_adapter(ad, seed=seed)

    bridges: Dict[str, torch.Tensor] = {}
    if include_bridges:
        gen = torch.Generator(device="cpu").manual_seed(seed + 99)
        for lid in (25, 35, 45):
            bridges[f"dflash_bridges.layer_{lid}.norm.weight"] = torch.randn(
                cfg.hidden_size, generator=gen
            )
            bridges[f"dflash_bridges.layer_{lid}.proj_a"] = torch.randn(
                4, cfg.hidden_size, generator=gen
            )
            bridges[f"dflash_bridges.layer_{lid}.proj_b"] = torch.randn(
                cfg.hidden_size, 4, generator=gen
            )

    saved = save_adapter_with_bridges_atomic(ad, path, preserved_bridges=bridges)
    before = {k: v.detach().cpu().clone() for k, v in load_file(str(saved), device="cpu").items()}
    return cfg, saved, before


TupleDict = tuple  # lightweight local alias


def _assert_scaffold_frozen_and_lorab_updated(
    before: Dict[str, torch.Tensor],
    after: Dict[str, torch.Tensor],
) -> None:
    assert set(before.keys()) == set(after.keys())

    we_keys = [k for k in before if k.startswith("workspace_entry.")]
    mixer_keys = [k for k in before if ".mixer." in k]
    delta_keys = [k for k in before if (".pass_delta" in k or ".rem_delta" in k)]
    bridge_keys = [k for k in before if k.startswith("dflash_bridges.")]
    core_lorab_keys = [
        k for k in before if k.startswith("core_steps.") and ".layer." in k and k.endswith(".lora_b")
    ]
    coda_lorab_keys = [k for k in before if k.startswith("coda.") and k.endswith(".lora_b")]

    assert len(we_keys) > 0
    assert len(mixer_keys) > 0
    assert len(delta_keys) > 0
    assert len(core_lorab_keys) > 0
    assert len(coda_lorab_keys) > 0

    for group_name, keys in (
        ("workspace_entry", we_keys),
        ("mixers", mixer_keys),
        ("pass_delta/rem_delta", delta_keys),
        ("dflash_bridges", bridge_keys),
    ):
        for k in keys:
            max_diff = float((after[k].float() - before[k].float()).abs().max().item())
            assert max_diff == 0.0, f"{group_name} param {k} mutated: max_abs_diff={max_diff}"

    core_max_update = max(
        float((after[k].float() - before[k].float()).abs().max().item()) for k in core_lorab_keys
    )
    coda_max_update = max(
        float((after[k].float() - before[k].float()).abs().max().item()) for k in coda_lorab_keys
    )
    assert core_max_update > 0.0, "Expected non-zero update on Core lora_b"
    assert coda_max_update > 0.0, "Expected non-zero update on Coda lora_b"


# =============================================================================
# 1. Frozen-Scaffold Continual Merge & R1-UNLOOP Tests
# =============================================================================


def test_continual_merge_r1_unloop_synthetic_smoke_and_frozen_scaffold(tmp_path: Path):
    _, src_path, before = _make_warmstart_source_ckpt(
        tmp_path / "src_full_pass.safetensors", geometry="G0", include_bridges=True, seed=11
    )
    out_dir = tmp_path / "r1_unloop_run"

    rc = merge_cli_main(
        [
            "--merge-mode",
            "r1-unloop",
            "--synthetic-smoke",
            "--source-ckpt",
            str(src_path),
            "--passes",
            "2",
            "--steps",
            "2",
            "--lora-lr",
            "5e-3",
            "--ce-weight",
            "0.25",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    ckpt_path = out_dir / "flash_loop_adapter.safetensors"
    assert ckpt_path.exists()
    info = inspect_checkpoint(ckpt_path)
    loaded_cfg = info["config"]
    assert loaded_cfg is not None
    assert loaded_cfg.kv_mode == "shared_prefix"
    assert loaded_cfg.loop_span == "think_only"

    after = load_file(str(ckpt_path), device="cpu")
    _assert_scaffold_frozen_and_lorab_updated(before, after)

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics) == 2
    assert all(math.isfinite(m["loss_total"]) for m in metrics)
    assert all(m["pass0_kv_reused_layers"] > 0 for m in metrics)


def test_continual_merge_domain_merge_synthetic_smoke_and_frozen_scaffold(tmp_path: Path):
    _, src_path, before = _make_warmstart_source_ckpt(
        tmp_path / "src_domain.safetensors", geometry="G1", include_bridges=True, seed=23
    )
    out_dir = tmp_path / "domain_merge_run"

    rc = merge_cli_main(
        [
            "--merge-mode",
            "domain-merge",
            "--synthetic-smoke",
            "--source-ckpt",
            str(src_path),
            "--passes",
            "2,3",
            "--steps",
            "2",
            "--grad-accum",
            "2",
            "--lora-lr",
            "5e-3",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    ckpt_path = out_dir / "flash_loop_adapter.safetensors"
    assert ckpt_path.exists()
    after = load_file(str(ckpt_path), device="cpu")
    _assert_scaffold_frozen_and_lorab_updated(before, after)

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics) == 2
    assert [m["T"] for m in metrics] == [2, 3]
    for m in metrics:
        assert math.isfinite(m["loss_total"])
        assert m["ce_loss"] > 0.0
        assert m["sup_kl_stock"] >= 0.0
        assert m["ret_kl_teacher"] >= 0.0


def test_continual_merge_readout_protection_g0_and_g1():
    for gid, core_end, expected_readout in (("G0", 28, 36), ("G1", 32, 40)):
        cfg = LoopConfig.make_tiny(
            geometry_id=gid,
            num_hidden_layers=48,
            core_start=16,
            core_end=core_end,
            coda_lora_layers=12,  # intentionally extends 4 layers into protected readout!
            hidden_size=16,
            hc_count=4,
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
            linear_key_head_dim=4,
            linear_value_head_dim=4,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            vocab_size=64,
        )
        assert get_readout_start_layer(cfg) == expected_readout
        adapter = FlashLoopAdapter(cfg)
        trainable, frozen = freeze_recurrence_scaffold(adapter, freeze_scaffold=True)

        assert len(trainable) > 0
        assert len(frozen) > 0
        for name, param in adapter.named_parameters():
            if name.startswith("coda."):
                coda_idx = int(name.split(".")[1])
                lid = core_end + coda_idx
                if lid >= expected_readout:
                    assert not param.requires_grad, f"Readout layer L{lid} ({name}) must be frozen!"
                    assert is_frozen_scaffold_key(name, cfg)
                else:
                    assert param.requires_grad, f"Pre-readout coda L{lid} ({name}) should be trainable!"
            elif name.startswith("workspace_entry.") or ".mixer." in name or ".pass_delta" in name or ".rem_delta" in name:
                assert not param.requires_grad
                assert not is_trainable_merge_lora_key(name, cfg)


def test_continual_merge_sqrt_doc_norm_balances_short_and_long_docs():
    # Construct logits with exact known per-token CE:
    # Row 0 (4 valid tokens): target prob -> CE = log(V) for uniform logits? Use exact 2-class log-softmax!
    # For V=2: logits=[a, 0] with target=1 gives CE = log(1 + exp(a)).
    # Choose a_0 so CE_0 = 2.0, a_1 so CE_1 = 1.0!
    a0 = math.log(math.expm1(2.0))
    a1 = math.log(math.expm1(1.0))

    # [B=2, S=17, V=2] with shift_logits=True -> S_eff = 16 positions
    logits = torch.zeros(2, 17, 2, dtype=torch.float32)
    logits[0, :, 0] = a0
    logits[1, :, 0] = a1

    labels = torch.full((2, 17), -100, dtype=torch.long)
    labels[0, 1:5] = 1   # 4 valid tokens (sqrt = 2)
    labels[1, 1:17] = 1  # 16 valid tokens (sqrt = 4)

    ce_none, n_none, w_none = compute_doc_norm_ce_loss(logits, labels, ce_doc_norm="none")
    ce_sqrt, n_sqrt, w_sqrt = compute_doc_norm_ce_loss(logits, labels, ce_doc_norm="sqrt")
    ce_doc, n_doc, w_doc = compute_doc_norm_ce_loss(logits, labels, ce_doc_norm="doc")

    assert n_none == n_sqrt == n_doc == 20
    assert w_none == pytest.approx(20.0)
    assert w_sqrt == pytest.approx(6.0)
    assert w_doc == pytest.approx(2.0)

    # Analytical values:
    # none: (4*2.0 + 16*1.0) / 20 = 1.2
    # sqrt: (2*2.0 + 4*1.0) / 6 = 8/6 = 1.333333...
    # doc:  (1*2.0 + 1*1.0) / 2 = 1.5
    assert ce_none.item() == pytest.approx(1.2, abs=1e-5)
    assert ce_sqrt.item() == pytest.approx(4.0 / 3.0, abs=1e-5)
    assert ce_doc.item() == pytest.approx(1.5, abs=1e-5)

    # Also verify packed single-row doc_ids gives the EXACT same sqrt value!
    p_logits = torch.zeros(1, 21, 2, dtype=torch.float32)
    p_logits[0, :4, 0] = a0
    p_logits[0, 4:20, 0] = a1
    p_labels = torch.ones(1, 21, dtype=torch.long)
    p_labels[0, 0] = -100
    p_docs = torch.tensor([[0] + [0] * 4 + [1] * 16], dtype=torch.long)
    ce_packed, n_packed, _ = compute_doc_norm_ce_loss(
        p_logits, p_labels, doc_ids=p_docs, ce_doc_norm="sqrt"
    )
    assert n_packed == 20
    assert ce_packed.item() == pytest.approx(4.0 / 3.0, abs=1e-5)


def test_continual_merge_window_resume_mem_floor_and_multi_prelude_shard(tmp_path: Path):
    # 1. Window timeout after 1 step -> exact resume to step 2
    out_dir = tmp_path / "resume_run"
    ticks = iter([0.0, 0.0, 10.0, float(100), float(100)])  # triggers window_timeout after step 0 (100s >= 60s)
    cfg1 = ContinualMergeConfig(
        merge_mode="r1-unloop",
        passes=(2,),
        total_steps=2,
        lora_lr=3e-3,
        max_window_minutes=1.0,
        mem_floor_gib=0.0,
        synthetic_smoke=True,
        out_dir=str(out_dir),
    )
    res1 = run_continual_merge(cfg1, time_fn=lambda: next(ticks, 200.0), mem_available_fn=lambda: 64.0)
    assert res1.stop_reason == "window_timeout"
    assert res1.last_step == 1
    assert res1.completed is False
    assert res1.frozen_scaffold_max_abs_diff == 0.0

    cfg2 = ContinualMergeConfig(
        merge_mode="r1-unloop",
        passes=(2,),
        total_steps=2,
        lora_lr=3e-3,
        mem_floor_gib=0.0,
        synthetic_smoke=True,
        resume_from=str(out_dir),
        out_dir=str(out_dir),
    )
    res2 = run_continual_merge(cfg2, mem_available_fn=lambda: 64.0)
    assert res2.completed is True
    assert res2.start_step == 1
    assert res2.last_step == 2
    assert res2.steps_run == 1
    assert res2.frozen_scaffold_max_abs_diff == 0.0

    # 2. Memory floor guard stops cleanly with exit_code=0
    cfg_mem = ContinualMergeConfig(
        merge_mode="domain-merge",
        passes=(2,),
        total_steps=3,
        mem_floor_gib=8.0,
        synthetic_smoke=True,
        out_dir=str(tmp_path / "mem_guard_run"),
    )
    res_mem = run_continual_merge(cfg_mem, mem_available_fn=lambda: 4.5)
    assert res_mem.stop_reason == "mem_floor"
    assert res_mem.exit_code == 0
    assert res_mem.steps_run == 0

    # 3. Multi-shard prelude directory works end-to-end
    shard_dir = tmp_path / "prelude_shards"
    shard_dir.mkdir()
    tiny_cfg = cfg1.build_loop_config(tiny=True)
    trunk = TinySyntheticFrozenTrunk(tiny_cfg, quantize_bits=None, seed=5)
    for idx in range(2):
        ids = torch.tensor([[1, 2, 62, 10, 11, 12, 13, 63, 20, 21]], dtype=torch.long)
        lbl = torch.tensor([[-100, -100, -100, 10, 11, 12, 13, 63, 20, 21]], dtype=torch.long)
        tm = torch.tensor([[False, False, True, True, True, True, True, False, False, False]])
        h_pre = trunk.embed(ids)
        # Expand to [1, S, hc_hidden] matching runner anchor shape
        runner_tmp = FlashLoopTrainingRunner(tiny_cfg, trunk=trunk, device="cpu", checkpoint_mode="none")
        h_anchor = runner_tmp.run_prelude(ids)
        PreludeCacheShard.write(
            shard_dir / f"shard_{idx:02d}.safetensors",
            h_prelude=h_anchor,
            input_ids=ids,
            labels=lbl,
            think_mask=tm,
            core_start=tiny_cfg.core_start,
            hc_count=tiny_cfg.hc_count,
        )

    cfg_sh = ContinualMergeConfig(
        merge_mode="r1-unloop",
        passes=(2,),
        total_steps=2,
        lora_lr=3e-3,
        prelude_shard=str(shard_dir),
        mem_floor_gib=0.0,
        synthetic_smoke=True,
        out_dir=str(tmp_path / "prelude_run"),
    )
    res_sh = run_continual_merge(cfg_sh, trunk=trunk, mem_available_fn=lambda: 64.0)
    assert res_sh.completed is True
    assert res_sh.steps_run == 2
    assert res_sh.frozen_scaffold_max_abs_diff == 0.0


# =============================================================================
# 2. Deterministic Verifiable Reward Scorers (Math, Sandboxed Code, Conciseness)
# =============================================================================


def test_verify_math_reward_boxed_fractions_and_think_stripping():
    # Exact \boxed integers & commas
    assert verify_math_reward("Therefore the answer is \\boxed{42}.", "42") == 1.0
    assert verify_math_reward("Result: \\boxed{1,234}", 1234) == 1.0
    assert verify_math_reward("Wrong: \\boxed{41}", "42") == 0.0

    # Fractions & decimals & LaTeX \frac / \dfrac / negative signs
    assert verify_math_reward("We obtain \\boxed{\\frac{3}{4}}.", "0.75") == 1.0
    assert verify_math_reward("We obtain \\boxed{\\dfrac{-6}{8}}.", "-3/4") == 1.0
    assert verify_math_reward("We obtain \\boxed{-\\frac{1}{2}}.", "-0.5") == 1.0
    assert verify_math_reward("Answer: \\boxed{2/4}", "\\frac{1}{2}") == 1.0
    assert verify_math_reward("Answer: \\boxed{0.3333333}", "1/3") == 1.0
    assert verify_math_reward("Answer: \\boxed{0.34}", "1/3") == 0.0

    # Strips <think> so wrong draft inside <think> never overrides visible answer
    assert (
        verify_math_reward(
            "<think>Maybe \\boxed{99}? Wait no, 6*7 = 42.</think>\nSo \\boxed{42}.",
            "42",
        )
        == 1.0
    )

    # Non-boxed fallback (GSM8K ####, Final Answer:, trailing number)
    assert verify_math_reward("Compute 21 * 2 = 42.\n#### 42", "42") == 1.0
    assert verify_math_reward("The final answer is 3.14.", "3.14") == 1.0
    assert verify_math_reward("After simplifying we get 5/8.", "0.625") == 1.0

    # Edge cases: empty / malformed / divide by zero
    assert verify_math_reward("", "42") == 0.0
    assert verify_math_reward("\\boxed{\\frac{1}{0}}", "0") == 0.0


def test_verify_code_reward_tempfile_passing_failing_timeout_and_large_payload():
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"

    # Passing fenced code with broken draft inside <think>
    good_pred = (
        "<think>def add(a, b): return a - b  # oops wrong</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n"
    )
    assert verify_code_reward(good_pred, tests, timeout_s=5.0) == 1.0

    # Failing assertion
    bad_pred = "```python\ndef add(a, b):\n    return a - b\n```"
    assert verify_code_reward(bad_pred, tests, timeout_s=5.0) == 0.0

    # Syntax error
    syn_err = "```python\ndef add(a, b)\n    return a + b\n```"
    assert verify_code_reward(syn_err, tests, timeout_s=5.0) == 0.0

    # Strict timeout on infinite loop
    inf_loop = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    det = verify_code_reward_detailed(inf_loop, tests, timeout_s=0.4)
    assert det["reward"] == 0.0
    assert det["timed_out"] is True

    # > 150 KB test suite exceeding Linux's 128 KB MAX_ARG_STRLEN proves tempfile never hits [Errno 7]
    huge_comment = "# " + ("A" * 100) + "\n"
    huge_tests = (huge_comment * 1600) + tests
    assert len(huge_tests.encode("utf-8")) > 150_000
    assert verify_code_reward(good_pred, huge_tests, timeout_s=5.0) == 1.0


def test_shape_group_rewards_conciseness_and_zero_on_wrong():
    # Group: [correct short (50), correct long (150), wrong ultra-short (1), wrong long (199)]
    # mean_len = (50 + 150 + 1 + 199) / 4 = 100
    shaped = shape_group_rewards(
        correctness=[1.0, 1.0, 0.0, 0.0],
        think_lengths=[50, 150, 1, 199],
        alpha_len=0.20,
    )
    # Correct short: 1.0 + 0.20 * clip((100 - 50)/100, -0.5, 0.5) = 1.0 + 0.20 * 0.5 = 1.10
    # Correct long:  1.0 + 0.20 * clip((100 - 150)/100, -0.5, 0.5) = 1.0 - 0.20 * 0.5 = 0.90
    # Wrong rollouts MUST stay strictly 0.0 regardless of length!
    assert shaped[0] == pytest.approx(1.10, abs=1e-6)
    assert shaped[1] == pytest.approx(0.90, abs=1e-6)
    assert shaped[2] == 0.0
    assert shaped[3] == 0.0
    assert shaped[0] > shaped[1] > shaped[2] == shaped[3] == 0.0

    # Clipping bounds at [-0.5, +0.5] and mean_len == 0 safety
    clipped = shape_group_rewards([1.0, 1.0], [0, 1000], alpha_len=0.4)
    assert clipped[0] == pytest.approx(1.2, abs=1e-6)
    assert clipped[1] == pytest.approx(0.8, abs=1e-6)
    assert shape_group_rewards([1.0, 0.0], [0, 0], alpha_len=0.2) == [1.0, 0.0]


# =============================================================================
# 3. Exact GSPO Objective Math Invariants & End-to-End RLVR Trainer Tests
# =============================================================================


def test_compute_gspo_loss_math_invariants_and_adapter_only_grads():
    # 1. Zero advantage -> strictly 0.0 policy loss & zero policy gradient
    old_lp = torch.tensor([[-1.0, -0.5, -0.8], [-0.4, -0.6, -0.2]], dtype=torch.float32)
    pol_lp = (old_lp + 0.15).detach().requires_grad_(True)
    mask = torch.tensor([[False, True, True], [False, True, True]], dtype=torch.bool)
    equal_rewards = torch.tensor([1.0, 1.0], dtype=torch.float32)

    out_zero = compute_gspo_loss(
        policy_logprobs=pol_lp,
        old_logprobs=old_lp,
        completion_mask=mask,
        rewards=equal_rewards,
        beta_kl=0.0,
        shift_logits=False,
    )
    assert out_zero.advantages.abs().max().item() == 0.0
    assert out_zero.policy_loss.item() == 0.0
    assert out_zero.total.item() == 0.0
    out_zero.total.backward()
    assert pol_lp.grad is not None
    assert pol_lp.grad.abs().max().item() == 0.0

    # 2. Exact sequence-level geometric-mean log-ratio s_i
    # Seq 0 has diffs [+0.2, +0.4] on 2 valid tokens -> mean = +0.3 -> s_0 = exp(0.3)
    # Seq 1 has diffs [-0.1, -0.3] on 2 valid tokens -> mean = -0.2 -> s_1 = exp(-0.2)
    pol_lp2 = torch.tensor(
        [[-1.0, -0.3, -0.4], [-0.4, -0.7, -0.5]], dtype=torch.float32, requires_grad=True
    )
    rewards = torch.tensor([1.0, 0.0], dtype=torch.float32)
    out_exact = compute_gspo_loss(
        policy_logprobs=pol_lp2,
        old_logprobs=old_lp,
        completion_mask=mask,
        rewards=rewards,
        clip_eps=0.5,  # wide enough that neither sequence clips
        beta_kl=0.0,
        shift_logits=False,
    )
    assert out_exact.seq_ratios[0].item() == pytest.approx(math.exp(0.3), abs=1e-5)
    assert out_exact.seq_ratios[1].item() == pytest.approx(math.exp(-0.2), abs=1e-5)
    assert out_exact.clip_fraction == 0.0
    out_exact.total.backward()
    assert pol_lp2.grad is not None
    # Prompt position (col 0) masked out -> 0 grad!
    assert pol_lp2.grad[:, 0].abs().max().item() == 0.0
    # Positive advantage (row 0): grad < 0 (GD increases logprob)
    assert (pol_lp2.grad[0, 1:] < 0.0).all().item()
    # Negative advantage (row 1): grad > 0 (GD decreases logprob)
    assert (pol_lp2.grad[1, 1:] > 0.0).all().item()

    # 3. Clipping behavior: both s_0 > 1 + eps (A_0 > 0) AND s_1 < 1 - eps (A_1 < 0) clip -> ZERO grad!
    pol_clipped = torch.tensor(
        [[-1.0, -0.5 + 0.5, -0.8 + 0.5], [-0.4, -0.6 - 0.5, -0.2 - 0.5]],
        dtype=torch.float32,
        requires_grad=True,
    )
    out_clip = compute_gspo_loss(
        policy_logprobs=pol_clipped,
        old_logprobs=old_lp,
        completion_mask=mask,
        rewards=rewards,
        clip_eps=0.2,
        beta_kl=0.0,
        shift_logits=False,
    )
    assert out_clip.clip_fraction == pytest.approx(1.0)
    adv_expected = compute_group_advantages(rewards)
    expected_obj = 0.5 * (1.2 * adv_expected[0].item() + 0.8 * adv_expected[1].item())
    assert out_clip.policy_loss.item() == pytest.approx(-expected_obj, abs=1e-5)
    out_clip.total.backward()
    assert pol_clipped.grad is not None
    assert pol_clipped.grad.abs().max().item() == 0.0

    # 4. KL penalty (both ref_logits exact forward KL & ref_logprobs k3 KL) + finite grads ONLY into adapter
    cfg = GSPORLVRConfig(geometry="G0", passes=(2,), synthetic_smoke=True).build_loop_config(tiny=True)
    trunk = TinySyntheticFrozenTrunk(cfg, quantize_bits=None, seed=7)
    adapter = FlashLoopAdapter(cfg)
    init_synthetic_warmstart_adapter(adapter, seed=7)
    adapter.train()
    runner = FlashLoopTrainingRunner(cfg, adapter=adapter, trunk=trunk, device="cpu", checkpoint_mode="none")

    ids = torch.tensor(
        [
            [1, 2, 62, 10, 11, 12, 63, 20, 21],
            [1, 2, 62, 14, 15, 16, 63, 22, 23],
        ],
        dtype=torch.long,
    )
    tm = torch.tensor(
        [
            [False, False, True, True, True, True, False, False, False],
            [False, False, True, True, True, True, False, False, False],
        ],
        dtype=torch.bool,
    )
    cmask = torch.zeros_like(tm)
    cmask[:, 2:] = True

    out_fwd = runner.forward(ids, think_mask=tm, num_passes=2, return_logits=True, track_router_overlap=False)
    assert out_fwd.logits is not None
    with torch.no_grad():
        ref_logits_same = out_fwd.logits.detach().clone()
        ref_logits_diff = (out_fwd.logits.detach() + 0.3 * torch.randn_like(out_fwd.logits))
        old_lp_batch = torch.log_softmax(ref_logits_same[:, :-1].float(), dim=-1).gather(
            -1, ids[:, 1:].unsqueeze(-1)
        ).squeeze(-1)

    gspo_same = compute_gspo_loss(
        policy_logits=out_fwd.logits,
        target_ids=ids,
        completion_mask=cmask,
        old_logprobs=old_lp_batch,
        rewards=torch.tensor([1.0, 0.0]),
        ref_logits=ref_logits_same,
        beta_kl=0.1,
        shift_logits=True,
    )
    assert gspo_same.kl_loss.item() == pytest.approx(0.0, abs=1e-6)

    gspo_diff = compute_gspo_loss(
        policy_logits=out_fwd.logits,
        target_ids=ids,
        completion_mask=cmask,
        old_logprobs=old_lp_batch,
        rewards=torch.tensor([1.0, 0.0]),
        ref_logits=ref_logits_diff,
        beta_kl=0.1,
        shift_logits=True,
    )
    assert gspo_diff.kl_loss.item() > 0.0
    gspo_diff.total.backward()

    # Every trunk param must have grad=None; adapter params must have finite non-zero grads!
    for p in trunk.parameters():
        assert p.grad is None
    adapter_grads = [p.grad for p in adapter.parameters() if p.grad is not None]
    assert len(adapter_grads) > 0
    assert all(bool(torch.isfinite(g).all().item()) for g in adapter_grads)
    assert max(float(g.abs().max().item()) for g in adapter_grads) > 0.0


def test_train_rlvr_gspo_synthetic_smoke_and_optional_scaffold_freeze(tmp_path: Path):
    # 1. End-to-end CLI --synthetic-smoke (default readout protection)
    out_dir = tmp_path / "gspo_smoke"
    rc = gspo_cli_main(
        [
            "--synthetic-smoke",
            "--steps",
            "2",
            "--ppo-epochs",
            "2",
            "--passes",
            "2",
            "--lr",
            "3e-3",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "flash_loop_adapter.safetensors").exists()
    assert (out_dir / "trainer_state.pt").exists()

    metrics = [
        json.loads(line)
        for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics) == 2
    for m in metrics:
        assert math.isfinite(m["loss_total"])
        assert m["pass_rate"] == pytest.approx(0.5)
        assert m["mean_reward"] > 0.0

    # 2. With --freeze-scaffold + warm-start checkpoint preserving bridges
    _, src_path, before = _make_warmstart_source_ckpt(
        tmp_path / "gspo_src.safetensors", geometry="G0", include_bridges=True, seed=31
    )
    out_frozen = tmp_path / "gspo_frozen"
    rc_f = gspo_cli_main(
        [
            "--synthetic-smoke",
            "--freeze-scaffold",
            "--source-ckpt",
            str(src_path),
            "--steps",
            "2",
            "--ppo-epochs",
            "2",
            "--passes",
            "2",
            "--lr",
            "5e-3",
            "--out-dir",
            str(out_frozen),
        ]
    )
    assert rc_f == 0
    after = load_file(str(out_frozen / "flash_loop_adapter.safetensors"), device="cpu")
    _assert_scaffold_frozen_and_lorab_updated(before, after)


def test_train_rlvr_gspo_offline_jsonl_math_and_code_and_online_mode(tmp_path: Path):
    # 1. Offline pre-generated grouped rollouts JSONL mixing verifiable math & sandboxed Python code
    rollouts_path = tmp_path / "grouped_rollouts.jsonl"
    groups = [
        {
            "prompt_id": "math_1",
            "task_type": "math",
            "gold": "3/4",
            "prompt_ids": [1, 2, 3],
            "rollouts": [
                {
                    "completion_ids": [62, 10, 11, 63, 20, 21],
                    "text": "<think>6/8 = 3/4</think> \\boxed{\\frac{3}{4}}",
                },
                {
                    "completion_ids": [62, 10, 11, 12, 13, 14, 15, 63, 20, 21],
                    "text": "<think>long derivation ... 0.75</think> \\boxed{0.75}",
                },
                {
                    "completion_ids": [62, 10, 63, 20],
                    "text": "<think>guess</think> \\boxed{2/3}",
                },
            ],
        },
        {
            "prompt_id": "code_1",
            "task_type": "code",
            "test_code": "assert square(4) == 16\nassert square(-3) == 9\n",
            "prompt_ids": [1, 2, 4],
            "rollouts": [
                {
                    "completion_ids": [62, 12, 13, 63, 22, 23],
                    "text": "<think>x*x</think>\n```python\ndef square(x):\n    return x * x\n```",
                },
                {
                    "completion_ids": [62, 12, 63, 22, 23],
                    "text": "<think>oops</think>\n```python\ndef square(x):\n    return x + x\n```",
                },
            ],
        },
    ]
    rollouts_path.write_text("\n".join(json.dumps(g) for g in groups) + "\n", encoding="utf-8")

    cfg_off = GSPORLVRConfig(
        geometry="G0",
        passes=(2,),
        total_steps=2,
        ppo_epochs=2,
        lr=3e-3,
        rollouts_jsonl=str(rollouts_path),
        mem_floor_gib=0.0,
        synthetic_smoke=True,
        out_dir=str(tmp_path / "gspo_offline"),
    )
    res_off = run_gspo_rlvr(cfg_off, mem_available_fn=lambda: 64.0)
    assert res_off.completed is True
    assert res_off.steps_run == 2
    assert res_off.metrics_history[0]["pass_rate"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert res_off.metrics_history[1]["pass_rate"] == pytest.approx(0.5, abs=1e-5)

    # 2. Online live rollout generation mode on CPU synthetic trunk
    cfg_on = GSPORLVRConfig(
        geometry="G0",
        passes=(2,),
        total_steps=1,
        ppo_epochs=1,
        group_size=2,
        max_new_tokens=4,
        online_rollouts=True,
        mem_floor_gib=0.0,
        synthetic_smoke=True,
        out_dir=str(tmp_path / "gspo_online"),
    )
    res_on = run_gspo_rlvr(cfg_on, mem_available_fn=lambda: 64.0)
    assert res_on.completed is True
    assert res_on.steps_run == 1
    assert math.isfinite(res_on.loss_history[0])


def test_alesha_v3_checkpoint_loading_and_scaffold_mutation_guard(tmp_path: Path):
    """Verify alesha-v3 format (with dflash_bridges.*) loads cleanly and mutation guard triggers."""
    from training.continual_merge_gb10 import (
        load_adapter_preserving_bridges,
        snapshot_frozen_tensors,
    )

    tiny_cfg = ContinualMergeConfig(
        merge_mode="r1-unloop",
        geometry="G1",
        passes=(2,),
        synthetic_smoke=True,
    ).build_loop_config(tiny=True)
    ad = FlashLoopAdapter(tiny_cfg)
    init_synthetic_warmstart_adapter(ad, seed=55)

    state = {k: v.detach().cpu().contiguous() for k, v in ad.state_dict().items()}
    state["dflash_bridges.layer_25.norm.weight"] = torch.ones(tiny_cfg.hidden_size)
    state["dflash_bridges.layer_25.proj_a"] = torch.randn(4, tiny_cfg.hidden_size)
    state["dflash_bridges.layer_25.proj_b"] = torch.randn(tiny_cfg.hidden_size, 4)

    sf_path = tmp_path / "alesha_v3_ckpt.safetensors"
    save_file(state, str(sf_path), metadata={"format": "alesha-v3"})
    sidecar = {
        "version": 3,
        "T_max": 9,
        "loop_config": tiny_cfg.to_dict(),
    }
    sf_path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")

    loaded_ad, bridges, _ = load_adapter_preserving_bridges(sf_path, device="cpu")
    assert sorted(bridges.keys()) == [
        "dflash_bridges.layer_25.norm.weight",
        "dflash_bridges.layer_25.proj_a",
        "dflash_bridges.layer_25.proj_b",
    ]
    freeze_recurrence_scaffold(loaded_ad, freeze_scaffold=True)
    snap = snapshot_frozen_tensors(loaded_ad, bridges)
    assert assert_frozen_scaffold_unchanged(loaded_ad, snap, bridges) == 0.0

    # Deliberate mutation on a frozen scaffold tensor MUST raise AssertionError!
    with torch.no_grad():
        assert loaded_ad.workspace_entry is not None
        loaded_ad.workspace_entry.g_state_base.add_(1e-4)
    with pytest.raises(AssertionError, match="Frozen recurrence scaffold"):
        assert_frozen_scaffold_unchanged(loaded_ad, snap, bridges)
