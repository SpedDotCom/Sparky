"""Phase 2 CPU unit tests for SFT loss suite and local GB10 trainer (no GPU required)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from flash_loop import FlashLoopAdapter, inspect_checkpoint, load_adapter
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID
import training
from training.losses import (
    EffortBucket,
    EffortThresholds,
    SFTLossOutput,
    bucket_reasoning_effort,
    build_loss_masks,
    compute_anchor_kl_loss,
    compute_expert_jaccard,
    compute_route_margin_hinge,
    compute_sft_step_loss,
    compute_think_stop_kl_loss,
)
from training.train_sft_gb10 import (
    ForwardStepResult,
    JSONLTraceDataset,
    SFTTrainConfig,
    SyntheticLoopedTrunk,
    SyntheticTraceDataset,
    compute_lr_scale,
    main as cli_main,
    read_mem_available_gib,
    run_sft_training,
)


# =============================================================================
# 1. Effort Bucketing & Loss Masks
# =============================================================================


def test_bucket_reasoning_effort_strict_bpe_counts_and_thresholds():
    assert bucket_reasoning_effort(0) == "direct"
    assert bucket_reasoning_effort(0) == EffortBucket.DIRECT
    assert bucket_reasoning_effort(1) == "low"
    assert bucket_reasoning_effort(511) == "low"
    assert bucket_reasoning_effort(512) == "medium"
    assert bucket_reasoning_effort(2047) == "medium"
    assert bucket_reasoning_effort(2048) == "high"
    assert bucket_reasoning_effort(8191) == "high"
    assert bucket_reasoning_effort(8192) == "xhigh"
    assert bucket_reasoning_effort(32768) == "xhigh"

    # Configurable thresholds object & direct kwargs
    custom = EffortThresholds(low_max=100, medium_max=500, high_max=2000)
    assert bucket_reasoning_effort(99, thresholds=custom) == "low"
    assert bucket_reasoning_effort(100, thresholds=custom) == "medium"
    assert bucket_reasoning_effort(500, thresholds=custom) == "high"
    assert bucket_reasoning_effort(2000, thresholds=custom) == "xhigh"
    assert bucket_reasoning_effort(250, low_max=200, medium_max=300, high_max=400) == "medium"

    with pytest.raises(ValueError, match="think_token_count"):
        bucket_reasoning_effort(-1)
    with pytest.raises(ValueError, match="low_max"):
        EffortThresholds(low_max=500, medium_max=500, high_max=1000)


def test_build_loss_masks_masks_close_ce_only_on_short_xhigh():
    open_id, close_id = 62, 63
    # Sequence: [prompt0, prompt1, <think>, t0, t1, t2, t3, </think>, a0, a1]
    # Strict interior <think> token count = 4 (indices 3, 4, 5, 6)
    ids = torch.tensor([1, 2, open_id, 10, 11, 12, 13, close_id, 20, 21], dtype=torch.long)
    labels = torch.tensor([-100, -100, -100, 10, 11, 12, 13, close_id, 20, 21], dtype=torch.long)
    close_pos = 7

    # 1. Short trace tagged "xhigh" (4 < 16) -> </think> CE MUST be masked out!
    masks_short_xh = build_loss_masks(
        ids, labels, effort_bucket="xhigh", open_id=open_id, close_id=close_id, xhigh_min_think=16
    )
    assert masks_short_xh.think_mask.tolist() == [
        False, False, True, True, True, True, True, False, False, False
    ]
    assert masks_short_xh.ce_mask[close_pos].item() is False
    # All other supervised tokens stay active; prompt tokens stay masked
    assert masks_short_xh.ce_mask[:3].tolist() == [False, False, False]
    assert masks_short_xh.ce_mask[3:7].tolist() == [True, True, True, True]
    assert masks_short_xh.ce_mask[8:].tolist() == [True, True]

    # 2. Long trace tagged "xhigh" (4 >= 4) -> </think> CE MUST stay active!
    masks_long_xh = build_loss_masks(
        ids, labels, effort_bucket=EffortBucket.XHIGH, open_id=open_id, close_id=close_id, xhigh_min_think=4
    )
    assert masks_long_xh.ce_mask[close_pos].item() is True

    # 3. Short trace tagged "low" / "medium" / "high" -> </think> CE MUST stay active!
    for eff in ("low", "medium", "high"):
        m_eff = build_loss_masks(
            ids, labels, effort_bucket=eff, open_id=open_id, close_id=close_id, xhigh_min_think=2048
        )
        assert m_eff.ce_mask[close_pos].item() is True

    # 4. Batched 2D with per-row effort tags ["xhigh", "low"]
    ids_2d = torch.stack([ids, ids], dim=0)
    lbl_2d = torch.stack([labels, labels], dim=0)
    b_masks = build_loss_masks(
        ids_2d, lbl_2d, effort_bucket=["xhigh", "low"], open_id=open_id, close_id=close_id, xhigh_min_think=16
    )
    assert b_masks.ce_mask[0, close_pos].item() is False
    assert b_masks.ce_mask[1, close_pos].item() is True

    # 5. Direct trace (no <think> tokens) -> think_mask is all False
    direct_ids = torch.tensor([1, 2, 20, 21, 22], dtype=torch.long)
    direct_lbl = torch.tensor([-100, -100, 20, 21, 22], dtype=torch.long)
    d_masks = build_loss_masks(
        direct_ids, direct_lbl, effort_bucket="direct", open_id=open_id, close_id=close_id
    )
    assert d_masks.think_mask.any().item() is False
    assert d_masks.ce_mask.tolist() == [False, False, True, True, True]

    # 6. Default Qwen3.8-Flash-Next token IDs (248068 / 248069)
    qwen_ids = torch.tensor([10, THINK_OPEN_ID, 42, 43, THINK_CLOSE_ID, 99], dtype=torch.long)
    qwen_lbl = torch.tensor([-100, -100, 42, 43, THINK_CLOSE_ID, 99], dtype=torch.long)
    q_masks = build_loss_masks(qwen_ids, qwen_lbl, effort_bucket="xhigh", xhigh_min_think=2048)
    assert q_masks.think_mask.tolist() == [False, True, True, True, False, False]
    assert q_masks.ce_mask.tolist() == [False, False, True, True, False, True]


# =============================================================================
# 2. One-Sided </think> Stop-KL Guard (Fixes Titus's Dead --lam-stop Branch)
# =============================================================================


@pytest.mark.parametrize("mode", ["one_sided", "one_sided_l1", "bernoulli_kl"])
def test_compute_think_stop_kl_loss_zero_init_one_sided_and_mask_isolation(mode: str):
    torch.manual_seed(7)
    vocab = 32
    close_id = 31
    ref_logits = torch.randn(2, 6, vocab, dtype=torch.float32)
    think_mask = torch.tensor(
        [
            [False, True, True, True, False, False],
            [False, False, True, False, False, False],
        ],
        dtype=torch.bool,
    )

    # 1. Zero-init (loop == ref): strictly 0.0 and zero grad
    loop_zero = ref_logits.clone().detach().requires_grad_(True)
    loss_zero = compute_think_stop_kl_loss(loop_zero, ref_logits, think_mask, close_id=close_id, mode=mode)
    assert loss_zero.item() == 0.0
    loss_zero.backward()
    assert loop_zero.grad is not None
    assert loop_zero.grad.abs().max().item() == 0.0

    # 2. Loop INCREASES </think> logit inside <think>: strictly > 0 with positive grad on close_id
    loop_hi = ref_logits.clone().detach()
    loop_hi[0, 1, close_id] += 2.5
    loop_hi[1, 2, close_id] += 1.5
    loop_hi.requires_grad_(True)
    ref_req = ref_logits.clone().detach().requires_grad_(True)

    loss_hi = compute_think_stop_kl_loss(loop_hi, ref_req, think_mask, close_id=close_id, mode=mode)
    assert loss_hi.item() > 0.0
    loss_hi.backward()
    assert loop_hi.grad is not None
    assert torch.isfinite(loop_hi.grad).all().item()
    # Gradient w.r.t. boosted close_id inside <think> is strictly > 0 (GD reduces close logit!)
    assert loop_hi.grad[0, 1, close_id].item() > 0.0
    assert loop_hi.grad[1, 2, close_id].item() > 0.0
    # Unperturbed think positions have 0 grad
    assert loop_hi.grad[0, 2].abs().max().item() == 0.0
    # Non-think positions have strictly 0 grad
    assert loop_hi.grad[0, 0].abs().max().item() == 0.0
    assert loop_hi.grad[0, 4:].abs().max().item() == 0.0
    assert loop_hi.grad[1, 3:].abs().max().item() == 0.0
    # Frozen reference never receives gradients
    assert ref_req.grad is None

    # 3. Loop DECREASES </think> logit inside <think> (one-sided!): strictly 0.0 & zero grad
    loop_lo = ref_logits.clone().detach()
    loop_lo[0, 1:4, close_id] -= 3.0
    loop_lo[1, 2, close_id] -= 4.0
    loop_lo.requires_grad_(True)
    loss_lo = compute_think_stop_kl_loss(loop_lo, ref_logits, think_mask, close_id=close_id, mode=mode)
    assert loss_lo.item() == 0.0
    loss_lo.backward()
    assert loop_lo.grad is not None
    assert loop_lo.grad.abs().max().item() == 0.0

    # 4. Huge </think> boost ONLY on non-think positions -> strictly ignored (0.0 loss & 0.0 grad)
    loop_nonthink = ref_logits.clone().detach()
    loop_nonthink[0, 0, close_id] += 10.0
    loop_nonthink[0, 4:, close_id] += 10.0
    loop_nonthink[1, 0:2, close_id] += 10.0
    loop_nonthink[1, 3:, close_id] += 10.0
    loop_nonthink.requires_grad_(True)
    loss_nt = compute_think_stop_kl_loss(loop_nonthink, ref_logits, think_mask, close_id=close_id, mode=mode)
    assert loss_nt.item() == 0.0
    loss_nt.backward()
    assert loop_nonthink.grad is not None
    assert loop_nonthink.grad.abs().max().item() == 0.0

    # 5. Empty think_mask (all False) -> exact 0.0, finite backward
    empty_mask = torch.zeros_like(think_mask)
    loop_empty = (ref_logits + 1.0).detach().requires_grad_(True)
    loss_empty = compute_think_stop_kl_loss(loop_empty, ref_logits, empty_mask, close_id=close_id, mode=mode)
    assert loss_empty.item() == 0.0
    loss_empty.backward()
    assert loop_empty.grad is not None
    assert loop_empty.grad.abs().max().item() == 0.0


def test_stop_guard_fires_independently_when_lam_kl_is_zero():
    """Regression check for Titus's dead --lam-stop branch: must fire even with lam_kl=0.0."""
    torch.manual_seed(11)
    open_id, close_id, vocab = 30, 31, 32
    ids = torch.tensor([[1, open_id, 5, 6, 7, close_id, 10, 11]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, 5, 6, 7, close_id, 10, 11]], dtype=torch.long)
    ref_logits = torch.randn(1, 8, vocab)
    loop_logits = ref_logits.clone()
    # Boost </think> probability across interior <think> positions
    loop_logits[0, 1:5, close_id] += 3.0
    loop_logits.requires_grad_(True)

    out = compute_sft_step_loss(
        loop_logits,
        labels,
        ref_logits=ref_logits,
        input_ids=ids,
        effort_bucket="xhigh",
        lam_kl=0.0,
        lam_stop=0.5,
        lam_route=0.0,
        lam_mtp=0.0,
        open_id=open_id,
        close_id=close_id,
        xhigh_min_think=2048,
    )
    assert isinstance(out, SFTLossOutput)
    assert out.kl_anchor.item() == 0.0
    assert out.stop_guard.item() > 0.0
    assert out.metrics_dict["think_stop_loss"] == pytest.approx(out.stop_guard.item())
    assert out.total.item() == pytest.approx((out.ce + 0.5 * out.stop_guard).item(), rel=1e-5)
    out.total.backward()
    assert loop_logits.grad is not None
    assert torch.isfinite(loop_logits.grad).all().item()


# =============================================================================
# 3. Anchor KL, Routing Margin Hinge & Step Loss Combiner
# =============================================================================


def test_compute_anchor_kl_loss_exactness_and_gradient_flow():
    torch.manual_seed(23)
    B, S, V = 2, 5, 16
    ref_logits = torch.randn(B, S, V, requires_grad=True)
    loop_logits = (ref_logits.detach() + 0.5 * torch.randn(B, S, V)).requires_grad_(True)

    # 1. Zero at loop == ref
    kl_eq = compute_anchor_kl_loss(ref_logits.detach(), ref_logits.detach())
    assert kl_eq.item() == pytest.approx(0.0, abs=1e-7)

    # 2. Exact match to manual KL(p_ref || p_loop) & closed-form gradient (p_loop - p_ref) / N
    kl = compute_anchor_kl_loss(loop_logits, ref_logits, mask=None, temperature=1.0)
    p_ref = F.softmax(ref_logits.detach().float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.detach().float(), dim=-1)
    log_p_loop = F.log_softmax(loop_logits.detach().float(), dim=-1)
    expected = (p_ref * (log_p_ref - log_p_loop)).sum(dim=-1).mean()
    assert kl.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)

    kl.backward()
    assert ref_logits.grad is None
    assert loop_logits.grad is not None
    p_loop = F.softmax(loop_logits.detach().float(), dim=-1)
    expected_grad = (p_loop - p_ref) / float(B * S)
    assert torch.allclose(loop_logits.grad, expected_grad, atol=1e-5, rtol=1e-4)

    # 3. Masked + temperature=2.0 exactness and zero grad on masked-out tokens
    mask = torch.tensor(
        [[True, False, True, False, False], [False, True, False, False, True]],
        dtype=torch.bool,
    )
    loop_t = loop_logits.detach().clone().requires_grad_(True)
    kl_m = compute_anchor_kl_loss(loop_t, ref_logits.detach(), mask=mask, temperature=2.0)
    p_r2 = F.softmax(ref_logits.detach().float() / 2.0, dim=-1)
    lp_r2 = F.log_softmax(ref_logits.detach().float() / 2.0, dim=-1)
    lp_l2 = F.log_softmax(loop_t.detach().float() / 2.0, dim=-1)
    per_tok = (p_r2 * (lp_r2 - lp_l2)).sum(dim=-1)
    exp_m = per_tok[mask].mean()
    assert kl_m.item() == pytest.approx(exp_m.item(), rel=1e-5, abs=1e-6)

    kl_m.backward()
    assert loop_t.grad is not None
    assert loop_t.grad[~mask].abs().max().item() == 0.0
    assert loop_t.grad[mask].abs().max().item() > 0.0


def test_route_margin_hinge_and_expert_jaccard():
    torch.manual_seed(31)
    ref_r = torch.randn(1, 4, 12)
    # Zero-init (loop == ref) -> hinge == 0.0 and Jaccard == 1.0
    loop_same = ref_r.clone().detach().requires_grad_(True)
    h0 = compute_route_margin_hinge([loop_same], [ref_r], top_k=4, margin=0.02)
    assert h0.item() == 0.0
    assert compute_expert_jaccard([loop_same], [ref_r], top_k=4) == pytest.approx(1.0)

    # Flip routing strongly -> hinge > 0 with non-zero finite grad and Jaccard < 1.0
    loop_flip = (-ref_r).detach().requires_grad_(True)
    h1 = compute_route_margin_hinge([loop_flip], [ref_r], top_k=4, margin=0.02)
    assert h1.item() > 0.0
    assert compute_expert_jaccard([loop_flip], [ref_r], top_k=4) < 1.0
    h1.backward()
    assert loop_flip.grad is not None
    assert torch.isfinite(loop_flip.grad).all().item()
    assert loop_flip.grad.abs().max().item() > 0.0


# =============================================================================
# 4. Datasets & Memory Helper
# =============================================================================


def test_jsonl_trace_dataset_streaming_and_auto_bucketing(tmp_path: Path):
    open_id, close_id = 62, 63
    jsonl_path = tmp_path / "traces.jsonl"
    rows = [
        {
            "input_ids": [1, 2, open_id, 10, 11, 12, close_id, 20, 21],
            "labels": [-100, -100, -100, 10, 11, 12, close_id, 20, 21],
            "effort": "xhigh",
        },
        {
            "input_ids": [1, open_id, 10, 11, 12, 13, 14, close_id, 20],
            "prompt_len": 2,
        },
        {
            "input_ids": [1, 2, 20, 21, 22, 23],
            "prompt_len": 2,
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    ds = JSONLTraceDataset(
        jsonl_path,
        open_id=open_id,
        close_id=close_id,
        effort_thresholds=EffortThresholds(low_max=4, medium_max=8, high_max=16),
    )
    assert len(ds) == 3

    s0 = ds[0]
    assert s0["effort"] == "xhigh"
    assert s0["auto_effort"] == "low"
    assert s0["think_token_count"] == 3
    assert s0["has_think"] is True

    s1 = ds[1]
    assert s1["think_token_count"] == 5
    assert s1["effort"] == "medium"
    assert s1["labels"][:2].tolist() == [-100, -100]

    s2 = ds[2]
    assert s2["think_token_count"] == 0
    assert s2["effort"] == "direct"
    assert s2["has_think"] is False

    streamed = list(ds)
    assert len(streamed) == 3
    assert torch.equal(streamed[0]["input_ids"], s0["input_ids"])

    # Verify /proc/meminfo parser on a synthetic fixture
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text("MemTotal:       131072000 kB\nMemAvailable:   16777216 kB\n", encoding="utf-8")
    assert read_mem_available_gib(fake_meminfo) == pytest.approx(16.0)

    # Verify SyntheticTraceDataset schema & <think> span generation
    syn = SyntheticTraceDataset(num_samples=4, seq_len=16, vocab_size=64, efforts=("low", "direct"))
    assert len(syn) == 4
    assert syn[0]["has_think"] is True and syn[0]["think_token_count"] > 0
    assert syn[1]["has_think"] is False and syn[1]["think_token_count"] == 0


def test_cosine_lr_schedule_with_linear_warmup():
    assert compute_lr_scale(0, total_steps=100, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(0.1)
    assert compute_lr_scale(9, total_steps=100, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(1.0)
    assert compute_lr_scale(10, total_steps=100, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(1.0)
    assert compute_lr_scale(100, total_steps=100, warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(0.1)


# =============================================================================
# 5. End-to-End Synthetic Smoke Training, Checkpointing & Window Pause/Resume
# =============================================================================


def test_run_sft_training_synthetic_smoke_3_steps_reduces_loss_and_saves_artifacts(tmp_path: Path):
    out_dir = tmp_path / "smoke_3step"
    cfg = SFTTrainConfig(
        geometry="G0",
        passes=(2, 3),
        kv_mode="shared_prefix",
        k_loop=3,
        lr=2e-3,
        warmup_steps=1,
        total_steps=3,
        grad_accum=1,
        lam_kl=0.1,
        lam_stop=0.25,
        lam_route=0.05,
        mem_floor_gib=0.0,
        seq_len=24,
        seed=42,
        synthetic_smoke=True,
        out_dir=str(out_dir),
    )

    loop_cfg = cfg.build_loop_config(tiny=True)
    trunk = SyntheticLoopedTrunk(loop_cfg, seed=cfg.seed)
    trunk_before = {k: v.clone() for k, v in trunk.state_dict().items()}

    res = run_sft_training(cfg, runner=trunk, mem_available_fn=lambda: 64.0)

    assert res.exit_code == 0
    assert res.completed is True
    assert res.stop_reason == "completed"
    assert res.steps_run == 3
    assert res.last_step == 3
    assert len(res.loss_history) == 3
    assert res.loss_history[-1] < res.loss_history[0]

    # Base trunk MUST stay 100% frozen (bit-identical before & after training)
    for k, v_before in trunk_before.items():
        assert torch.equal(v_before, trunk.state_dict()[k]), f"Frozen trunk tensor {k} mutated!"
    for p in trunk.parameters():
        assert p.requires_grad is False
        assert p.grad is None

    # Valid flash_loop_adapter.safetensors + sidecar JSON
    assert res.adapter_path == out_dir / "flash_loop_adapter.safetensors"
    assert res.adapter_path.exists()
    assert res.adapter_path.with_suffix(".json").exists()

    info = inspect_checkpoint(res.adapter_path)
    assert info["arch"] == loop_cfg.arch_name
    assert info["geometry_id"] == "G0"
    assert info["config"] is not None
    assert info["config"].kv_mode == "shared_prefix"
    assert info["config"].k_loop == 3

    reloaded = FlashLoopAdapter(info["config"])
    _, _, _ = load_adapter(res.adapter_path, adapter=reloaded, strict=True)

    # Valid metrics.jsonl with required telemetry keys
    assert res.metrics_path == out_dir / "metrics.jsonl"
    lines = [json.loads(ln) for ln in res.metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 3
    assert [ln["step"] for ln in lines] == [0, 1, 2]
    required_keys = {
        "think_stop_loss",
        "kl_anchor",
        "expert_jaccard",
        "mem_available_gib",
        "step_s",
        "ce_loss",
        "loss_total",
        "grad_norm",
        "lr",
    }
    for ln in lines:
        assert required_keys.issubset(ln.keys())
        assert ln["mem_available_gib"] == pytest.approx(64.0)
        assert ln["expert_jaccard"] is not None and 0.0 <= ln["expert_jaccard"] <= 1.0


def test_run_sft_training_window_timeout_graceful_checkpoint_and_exact_resume(tmp_path: Path):
    # 1. Run interrupted after 2 steps via max_window_minutes=1.0 (60s)
    paused_dir = tmp_path / "window_resume"
    base_kwargs = dict(
        geometry="G3",
        passes=(2,),
        lr=2e-3,
        warmup_steps=1,
        total_steps=4,
        grad_accum=1,
        lam_kl=0.1,
        lam_stop=0.25,
        lam_route=0.05,
        mem_floor_gib=0.0,
        seq_len=20,
        seed=123,
        synthetic_smoke=True,
    )

    cfg_part1 = SFTTrainConfig(
        **base_kwargs,
        max_window_minutes=1.0,
        out_dir=str(paused_dir),
    )
    loop_cfg = cfg_part1.build_loop_config(tiny=True)
    trunk1 = SyntheticLoopedTrunk(loop_cfg, seed=cfg_part1.seed)
    now = [0.0]

    def _timed_step(adapter: FlashLoopAdapter, input_ids: torch.Tensor, **kw) -> ForwardStepResult:
        out = trunk1.forward_step(adapter, input_ids, **kw)
        now[0] += 35.0  # Step 0 -> 35s (< 60s), Step 1 -> 70s (>= 60s -> graceful checkpoint!)
        return out

    res1 = run_sft_training(
        cfg_part1,
        model_step_fn=_timed_step,
        time_fn=lambda: now[0],
        mem_available_fn=lambda: 64.0,
    )
    assert res1.exit_code == 0
    assert res1.completed is False
    assert res1.stop_reason == "window_timeout"
    assert res1.start_step == 0
    assert res1.steps_run == 2
    assert res1.last_step == 2
    assert res1.adapter_path.exists()
    assert res1.trainer_state_path.exists()

    # 2. Resume cleanly to completion (steps 2..3)
    cfg_part2 = SFTTrainConfig(
        **base_kwargs,
        max_window_minutes=None,
        resume_from=str(paused_dir),
        out_dir=str(paused_dir),
    )
    res2 = run_sft_training(cfg_part2, mem_available_fn=lambda: 64.0)
    assert res2.exit_code == 0
    assert res2.completed is True
    assert res2.stop_reason == "completed"
    assert res2.start_step == 2
    assert res2.steps_run == 2
    assert res2.last_step == 4

    metrics_lines = [
        json.loads(ln)
        for ln in res2.metrics_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [ln["step"] for ln in metrics_lines] == [0, 1, 2, 3]

    # 3. Compare resumed final adapter against an uninterrupted 4-step run (exact parity!)
    full_dir = tmp_path / "uninterrupted"
    cfg_full = SFTTrainConfig(**base_kwargs, max_window_minutes=None, out_dir=str(full_dir))
    res_full = run_sft_training(cfg_full, mem_available_fn=lambda: 64.0)
    assert res_full.completed is True
    assert res_full.loss_history[-1] < res_full.loss_history[0]

    _, resumed_tensors, _ = load_adapter(res2.adapter_path, strict=True)
    _, full_tensors, _ = load_adapter(res_full.adapter_path, strict=True)
    assert set(resumed_tensors.keys()) == set(full_tensors.keys())
    for k in full_tensors:
        assert torch.allclose(resumed_tensors[k], full_tensors[k], atol=1e-6), f"Resume drift on {k}"


def test_run_sft_training_mem_floor_pause_and_cli_smoke(tmp_path: Path):
    # 1. Memory floor pause
    mem_dir = tmp_path / "mem_pause"
    cfg_mem = SFTTrainConfig(
        geometry="G0",
        passes=(2,),
        total_steps=3,
        grad_accum=1,
        mem_floor_gib=12.0,
        seq_len=16,
        synthetic_smoke=True,
        out_dir=str(mem_dir),
    )
    res_mem = run_sft_training(cfg_mem, mem_available_fn=lambda: 6.5)
    assert res_mem.exit_code == 0
    assert res_mem.completed is False
    assert res_mem.stop_reason == "mem_floor"
    assert res_mem.steps_run == 0
    assert res_mem.adapter_path.exists()

    # 2. CLI --synthetic-smoke end-to-end invocation & lazy package exports check
    cli_dir = tmp_path / "cli_smoke"
    rc = cli_main(
        [
            "--synthetic-smoke",
            "--geometry",
            "G0",
            "--passes",
            "2,3",
            "--kv-mode",
            "shared_prefix",
            "--k-loop",
            "4",
            "--steps",
            "3",
            "--lam-kl",
            "0.1",
            "--lam-stop",
            "0.25",
            "--lam-route",
            "0.05",
            "--out-dir",
            str(cli_dir),
        ]
    )
    assert rc == 0
    assert (cli_dir / "flash_loop_adapter.safetensors").exists()
    assert (cli_dir / "metrics.jsonl").exists()
    assert hasattr(training, "losses")
    assert hasattr(training, "train_sft_gb10")


def test_rt04_no_shared_expert_lora_omits_keys_and_matches_param_estimate() -> None:
    from flash_loop.config import LoopConfig
    from training.qwen38_tokens import QWEN38_ARCH_PROFILE

    cfg_with = LoopConfig.from_preset("G0", arch_profile=QWEN38_ARCH_PROFILE, lora_shared_expert=True)
    cfg_without = LoopConfig.from_preset("G0", arch_profile=QWEN38_ARCH_PROFILE, lora_shared_expert=False)
    for lid in range(cfg_without.core_start, cfg_without.core_end):
        dims = cfg_without.projection_dims_for_layer(lid)
        assert not any(k.startswith("mlp.shared_expert.") for k in dims)
        assert "mlp.gate" in dims
    assert cfg_without.estimate_adapter_params()["total"] < cfg_with.estimate_adapter_params()["total"]

    tiny_cfg = SFTTrainConfig(
        geometry="G0", lora_shared_expert=False, synthetic_smoke=True
    ).build_loop_config(tiny=True)
    adapter = FlashLoopAdapter(tiny_cfg)
    actual_params = sum(p.numel() for p in adapter.parameters())
    assert actual_params == tiny_cfg.estimate_adapter_params()["total"]


def test_rt06_t1_lora_control_smoke_trains_and_bypasses_outside_think(tmp_path: Path) -> None:
    out_dir = tmp_path / "t1_ctrl"
    rc = cli_main(
        [
            "--synthetic-smoke",
            "--t1-lora-control",
            "--no-shared-expert-lora",
            "--loop-span",
            "think_only",
            "--steps",
            "3",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    ckpt = out_dir / "flash_loop_adapter.safetensors"
    assert ckpt.exists()

    # Verify runtime T=1 control is active inside <think> and strictly bypassed outside <think>.
    from backends.sparkfold_hook import SparkFoldLoopRuntime

    cfg_ctrl = SFTTrainConfig(
        geometry="G0", t1_lora_control=True, loop_span="think_only", lora_shared_expert=False
    ).build_loop_config(tiny=True)
    rt = SparkFoldLoopRuntime(cfg_ctrl, enabled=True)
    assert rt.is_active is True
    assert rt.effective_passes(in_think=True) == 1
    assert rt.effective_passes(in_think=False) == 1


def test_rt05b_verify_concise_row_entity_retention() -> None:
    from training.losses import THINK_CLOSE_ID, THINK_OPEN_ID
    from training.verify_concise_dataset import verify_row_cpu

    orig = {
        "id": "r1",
        "domain": "math_logic",
        "is_direct": False,
        "effort": "medium",
        "prompt_len": 3,
        "input_ids": [1, 2, 3, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, 18, THINK_CLOSE_ID, 20, 21],
        "labels": [-100, -100, -100, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, 18, THINK_CLOSE_ID, 20, 21],
    }
    good = {
        **orig,
        "input_ids": [1, 2, 3, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, THINK_CLOSE_ID, 20, 21],
        "labels": [-100, -100, -100, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, THINK_CLOSE_ID, 20, 21],
    }
    bad_vis = {
        **good,
        "input_ids": [1, 2, 3, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, THINK_CLOSE_ID, 20, 99],
        "labels": [-100, -100, -100, THINK_OPEN_ID, 10, 11, 12, 13, 14, 15, 16, 17, THINK_CLOSE_ID, 20, 99],
    }
    r_good = verify_row_cpu(good, orig, tok=None)
    assert r_good["passed"] is True
    assert r_good["visible_exact"] is True

    r_bad = verify_row_cpu(bad_vis, orig, tok=None)
    assert r_bad["passed"] is False
    assert "visible_tokens_modified" in r_bad["reasons"]
