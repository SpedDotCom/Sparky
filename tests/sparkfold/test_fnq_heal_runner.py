"""CPU unit tests for Phase 2 frozen-EXL3 layer-streamed training runner (``backends/fnq_heal_runner.py``)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import pytest
import torch
import torch.nn.functional as F

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    FnqcalibFrozenLayer,
    FnqcalibFrozenTrunk,
    FrozenEXL3Linear,
    FrozenLinearFn,
    PreludeCacheShard,
    RouterOverlapMetrics,
    TinySyntheticFrozenTrunk,
    WindowBudget,
    coarse_topk_kl,
    compute_expert_jaccard,
    load_training_state,
    route_margin_hinge,
    save_training_state,
)
from flash_loop import FlashLoopAdapter, LoopConfig


def _make_tiny_runner(
    *,
    seed: int = 123,
    activation_checkpointing: bool = True,
    quantize_bits: int | None = 4,
    **cfg_overrides,
):
    cfg = TinySyntheticFrozenTrunk.default_config(**cfg_overrides)
    torch.manual_seed(seed)
    trunk = TinySyntheticFrozenTrunk(cfg, quantize_bits=quantize_bits, seed=seed)
    torch.manual_seed(seed + 1)
    adapter = FlashLoopAdapter(cfg)
    runner = FlashLoopTrainingRunner(
        cfg,
        adapter,
        trunk,
        activation_checkpointing=activation_checkpointing,
        gdn_chunk_size=4,
    )
    return cfg, trunk, adapter, runner


def _perturb_adapter(adapter: FlashLoopAdapter, scale: float = 0.05, seed: int = 999) -> None:
    """Apply small deterministic non-zero perturbations to all adapter parameters."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in adapter.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)
    adapter.mark_dirty()


# =============================================================================
# 1. FrozenLinearFn & FrozenEXL3Linear
# =============================================================================


def test_frozen_linear_fn_matches_f_linear_and_gradcheck() -> None:
    torch.manual_seed(7)
    w_f64 = torch.randn(10, 8, dtype=torch.float64)
    b_f64 = torch.randn(10, dtype=torch.float64)

    calls = {"n": 0}

    def dequant_fn() -> torch.Tensor:
        calls["n"] += 1
        return w_f64

    # 3D input parity vs F.linear (forward + backward)
    x_ref = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    x_tst = x_ref.detach().clone().requires_grad_(True)

    y_ref = F.linear(x_ref, w_f64, b_f64)
    y_tst = FrozenLinearFn.apply(x_tst, dequant_fn, b_f64)
    assert torch.allclose(y_tst, y_ref, atol=1e-12, rtol=1e-12)
    assert calls["n"] == 1

    grad_y = torch.randn_like(y_ref)
    y_ref.backward(grad_y)
    y_tst.backward(grad_y)
    assert calls["n"] == 2  # dequantized transiently in forward and backward
    assert x_tst.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_tst.grad, x_ref.grad, atol=1e-12, rtol=1e-12)

    # PyTorch finite-difference gradcheck (both 2-arg and 3-arg calls)
    x_gc = torch.randn(3, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: FrozenLinearFn.apply(t, dequant_fn),
        (x_gc,),
        eps=1e-6,
        atol=1e-6,
    )
    assert torch.autograd.gradcheck(
        lambda t: FrozenLinearFn.apply(t, dequant_fn, b_f64),
        (x_gc,),
        eps=1e-6,
        atol=1e-6,
    )


def test_frozen_linear_never_computes_grad_w_and_wraps_fnq_sources() -> None:
    torch.manual_seed(11)
    # Even if a raw tensor happens to have requires_grad=True, FrozenLinearFn returns None for grad_W
    w_raw = torch.randn(6, 4, requires_grad=True)
    x = torch.randn(2, 4, requires_grad=True)
    y = FrozenLinearFn.apply(x, w_raw)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert w_raw.grad is None

    # Mock quantized FrozenEXL3Linear: no trainable params, dequant_calls increments in fwd + bwd
    lin_q = FrozenEXL3Linear.from_dense(torch.randn(6, 4), quantize_bits=4)
    assert all(not p.requires_grad for p in lin_q.parameters())
    x2 = torch.randn(2, 3, 4, requires_grad=True)
    out_q = lin_q(x2)
    assert lin_q.dequant_calls == 1
    out_q.sum().backward()
    assert lin_q.dequant_calls == 2
    assert x2.grad is not None
    # Verify exact match against F.linear using materialized dequantized weight
    w_deq = lin_q.dequantize()
    x2_ref = x2.detach().clone().requires_grad_(True)
    F.linear(x2_ref, w_deq).sum().backward()
    assert torch.allclose(x2.grad, x2_ref.grad, atol=1e-6, rtol=1e-6)

    # Mock fnqcalib Layer (.t dict) & Pack (.linear)
    w_mock = torch.randn(6, 4)
    mock_layer = SimpleNamespace(t={"q_proj": w_mock})
    lin_layer = FrozenEXL3Linear.from_fnqcalib_layer(mock_layer, "q_proj")
    assert torch.allclose(lin_layer(x2.detach()), F.linear(x2.detach(), w_mock), atol=1e-6)

    pack_calls = []

    class _MockPack:
        def linear(self, name: str, dtype=torch.float32) -> torch.Tensor:
            pack_calls.append((name, dtype))
            return w_mock.to(dtype)

    lin_pack = FrozenEXL3Linear.from_fnqcalib_pack(
        _MockPack(), "model.language_model.layers.0.self_attn.q_proj", compute_dtype=torch.float32
    )
    assert torch.allclose(lin_pack(x2.detach()), F.linear(x2.detach(), w_mock), atol=1e-6)
    assert pack_calls == [("model.language_model.layers.0.self_attn.q_proj", torch.float32)]


# =============================================================================
# 2. T=1 Identity & Zero-Init T=2/3 Parity
# =============================================================================


def test_t1_identity_even_with_perturbed_adapter_and_k_loop() -> None:
    cfg, trunk, adapter, runner = _make_tiny_runner(k_loop=2, num_passes=3)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))

    adapter.eval()
    with torch.no_grad():
        ref_t1 = runner.forward(ids, num_passes=1, ablate_adapters=True)

    # Perturb every adapter weight strongly — T=1 must remain bit-for-bit identical
    _perturb_adapter(adapter, scale=0.25)
    adapter.eval()
    with torch.no_grad():
        out_t1 = runner.forward(ids, num_passes=1)

    assert out_t1.passes_run == 1
    assert out_t1.top_k_per_pass == [cfg.num_experts_per_tok]
    assert out_t1.logits is not None and ref_t1.logits is not None
    assert float((out_t1.logits - ref_t1.logits).abs().max().item()) == 0.0
    assert torch.equal(out_t1.hidden, ref_t1.hidden)


@pytest.mark.parametrize("kv_mode", ["full_pass", "shared_prefix"])
def test_zero_init_t2_and_t3_parity(kv_mode: str) -> None:
    cfg, _trunk, adapter, runner = _make_tiny_runner(
        kv_mode=kv_mode, k_loop=None, num_passes=3
    )
    ids = torch.randint(0, cfg.vocab_size, (2, 8))

    # Eval mode pristine zero-init: exact bit-for-bit identity (max_abs == 0.0)
    adapter.eval()
    with torch.no_grad():
        out_t1 = runner.forward(ids, num_passes=1)
        out_t2 = runner.forward(ids, num_passes=2)
        out_t3 = runner.forward(ids, num_passes=3)

    assert out_t1.logits is not None and out_t2.logits is not None and out_t3.logits is not None
    assert out_t2.passes_run == 2
    assert out_t3.passes_run == 3
    assert float((out_t2.logits - out_t1.logits).abs().max().item()) == 0.0
    assert float((out_t3.logits - out_t1.logits).abs().max().item()) == 0.0
    # Pass-to-pass expert Jaccard overlap is identically 1.0 at zero-init
    assert math.isclose(out_t3.router_overlap.overall_mean(), 1.0, rel_tol=0.0, abs_tol=1e-6)

    # Train mode zero-init (gates=0, lora_b=0, pristine shortcut off): max_abs < 1e-5 in FP32
    adapter.train()
    with torch.no_grad():
        out_t3_tr = runner.forward(ids, num_passes=3)
    assert out_t3_tr.logits is not None
    assert float((out_t3_tr.logits - out_t1.logits).abs().max().item()) < 1e-5


def test_checkpointed_vs_uncheckpointed_t3_gradient_parity() -> None:
    cfg, trunk, adapter_a, runner_ckpt = _make_tiny_runner(
        seed=41, activation_checkpointing=True, num_passes=3
    )
    _perturb_adapter(adapter_a, scale=0.04, seed=77)

    adapter_b = FlashLoopAdapter(cfg)
    adapter_b.load_state_dict(adapter_a.state_dict())
    runner_plain = FlashLoopTrainingRunner(
        cfg, adapter_b, trunk, activation_checkpointing=False, gdn_chunk_size=4
    )

    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    adapter_a.train()
    adapter_b.train()

    out_a = runner_ckpt.forward(ids, num_passes=3, compute_route_hinge=True)
    loss_a, _ = runner_ckpt.compute_training_loss(out_a, input_ids=ids, lam_route=0.1)
    loss_a.backward()

    out_b = runner_plain.forward(ids, num_passes=3, compute_route_hinge=True)
    loss_b, _ = runner_plain.compute_training_loss(out_b, input_ids=ids, lam_route=0.1)
    loss_b.backward()

    assert out_a.logits is not None and out_b.logits is not None
    assert torch.allclose(out_a.logits, out_b.logits, atol=1e-5, rtol=1e-5)
    assert math.isclose(float(loss_a.item()), float(loss_b.item()), rel_tol=1e-5, abs_tol=1e-6)

    for (na, pa), (nb, pb) in zip(adapter_a.named_parameters(), adapter_b.named_parameters()):
        assert na == nb
        if pa.grad is None:
            assert pb.grad is None, f"grad mismatch on {na}"
        else:
            assert pb.grad is not None, f"missing grad on {na}"
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5), f"grad mismatch on {na}"


# =============================================================================
# 3. Gradient Flow to All Adapter Components & Frozen Trunk Invariance
# =============================================================================


def test_gradients_reach_entry_mixer_core_coda_loras_while_trunk_frozen() -> None:
    cfg, trunk, adapter, runner = _make_tiny_runner(
        seed=21, activation_checkpointing=True, kv_mode="full_pass", num_passes=3
    )
    ids = torch.randint(0, cfg.vocab_size, (2, 8))

    # Frozen trunk invariant before backward
    trunk_params = list(trunk.parameters())
    assert len(trunk_params) > 0
    assert all(not p.requires_grad for p in trunk_params)

    adapter.train()
    out = runner.forward(ids, num_passes=3, compute_route_hinge=True)
    loss, metrics = runner.compute_training_loss(out, input_ids=ids, lam_route=0.2)
    assert math.isfinite(metrics["total_loss"])
    loss.backward()

    # Frozen trunk parameters must remain strictly untouched (requires_grad=False, grad=None)
    for name, p in trunk.named_parameters():
        assert not p.requires_grad, f"Trunk param {name} became trainable"
        assert p.grad is None, f"Trunk param {name} received a gradient"

    # 1. HCWorkspaceEntry step-0 gradients
    assert adapter.workspace_entry is not None
    for attr in ("g_state_base", "g_mix_base", "g_state_pass", "g_mix_pass", "g_state_rem", "g_mix_rem"):
        g = getattr(adapter.workspace_entry, attr).grad
        assert g is not None and torch.isfinite(g).all()
        assert float(g.abs().max().item()) > 0.0, f"Zero grad on workspace_entry.{attr}"

    # 2. HCCrossPassMixer gradients on EVERY core step
    for step_idx, step in enumerate(adapter.core_steps):
        for attr in ("gamma", "delta_kappa", "gamma_pass", "dkappa_pass"):
            g = getattr(step.mixer, attr).grad
            assert g is not None and torch.isfinite(g).all()
            assert float(g.abs().max().item()) > 0.0, f"Zero grad on core_steps.{step_idx}.mixer.{attr}"

    # 3. Core LoRAs (GDN via wy_scan backward, QSA, shared_expert, and mlp.gate router LoRA)
    for step_idx, step in enumerate(adapter.core_steps):
        for path in step.layer.proj_paths:
            lora = step.layer.get(path)
            assert lora is not None
            gb = lora.lora_b.grad
            assert gb is not None and torch.isfinite(gb).all()
            assert float(gb.abs().max().item()) > 0.0, f"Zero grad on core step {step_idx} {path}.lora_b"

    # 4. Coda LoRAs
    assert len(adapter.coda) == cfg.coda_lora_layers
    for coda_idx, bank in enumerate(adapter.coda):
        for path in bank.proj_paths:
            lora = bank.get(path)
            assert lora is not None
            gb = lora.lora_b.grad
            assert gb is not None and torch.isfinite(gb).all()
            assert float(gb.abs().max().item()) > 0.0, f"Zero grad on coda {coda_idx} {path}.lora_b"

    # After 1 optimizer step, entry_a/entry_b, mix_a/mix_b, and lora_a must also receive non-zero grads
    opt = torch.optim.AdamW(adapter.optimizer_param_groups(weight_decay=0.01), lr=1e-2)
    opt.step()
    opt.zero_grad()

    out2 = runner.forward(ids, num_passes=3)
    loss2, _ = runner.compute_training_loss(out2, input_ids=ids)
    loss2.backward()
    assert adapter.workspace_entry.entry_a.grad is not None
    assert float(adapter.workspace_entry.entry_a.grad.abs().max().item()) > 0.0
    assert adapter.workspace_entry.entry_b.grad is not None
    assert float(adapter.workspace_entry.entry_b.grad.abs().max().item()) > 0.0
    assert adapter.core_steps[0].mixer.mix_a.grad is not None
    assert float(adapter.core_steps[0].mixer.mix_a.grad.abs().max().item()) > 0.0
    gdn_qkv_lora = adapter.get_core_lora(0, "linear_attn.in_proj_qkv")
    assert gdn_qkv_lora is not None and gdn_qkv_lora.lora_a.grad is not None
    assert float(gdn_qkv_lora.lora_a.grad.abs().max().item()) > 0.0


# =============================================================================
# 4. R1 (shared_prefix + think_only) & R2 (k_loop)
# =============================================================================


def test_r1_shared_prefix_vs_full_pass_and_think_only_span() -> None:
    cfg_full, trunk_full, adapter_full, runner_full = _make_tiny_runner(
        seed=55, kv_mode="full_pass", num_passes=3, activation_checkpointing=False
    )
    _perturb_adapter(adapter_full, scale=0.08, seed=88)

    cfg_r1 = cfg_full.with_overrides(kv_mode="shared_prefix")
    adapter_r1 = FlashLoopAdapter(cfg_r1)
    adapter_r1.load_state_dict(adapter_full.state_dict())
    trunk_r1 = TinySyntheticFrozenTrunk(cfg_r1, quantize_bits=4, seed=55)
    runner_r1 = FlashLoopTrainingRunner(
        cfg_r1, adapter_r1, trunk_r1, activation_checkpointing=False, gdn_chunk_size=4
    )

    ids = torch.randint(0, cfg_full.vocab_size, (2, 8))
    core_qsa_idx = [i for i in range(cfg_full.core_start, cfg_full.core_end) if not cfg_full.layer_is_linear(i)]
    assert len(core_qsa_idx) == 1
    qsa_lid = core_qsa_idx[0]

    adapter_full.eval()
    adapter_r1.eval()
    with torch.no_grad():
        out_full = runner_full.forward(ids, num_passes=3)
        out_r1 = runner_r1.forward(ids, num_passes=3)

    assert out_full.pass0_kv_reused_layers == 0
    assert out_r1.pass0_kv_reused_layers == 2 * len(core_qsa_idx)

    # Under shared_prefix, core QSA k_proj & v_proj execute ONLY on Pass 0 (dequant_calls == 1)
    assert trunk_r1.get_layer(qsa_lid).k_proj.dequant_calls == 1
    assert trunk_r1.get_layer(qsa_lid).v_proj.dequant_calls == 1
    assert trunk_full.get_layer(qsa_lid).k_proj.dequant_calls == 3
    assert trunk_full.get_layer(qsa_lid).v_proj.dequant_calls == 3

    # Non-zero adapter makes shared_prefix and full_pass diverge measurably
    assert out_full.logits is not None and out_r1.logits is not None
    assert float((out_full.logits - out_r1.logits).abs().max().item()) > 1e-4

    # Under shared_prefix backward, q_proj/o_proj receive grads while k_proj/v_proj are skipped on p >= 1
    adapter_r1.train()
    out_r1_tr = runner_r1.forward(ids, num_passes=3)
    loss_r1, _ = runner_r1.compute_training_loss(out_r1_tr, input_ids=ids)
    loss_r1.backward()
    qsa_step = qsa_lid - cfg_r1.core_start
    assert float(adapter_r1.get_core_lora(qsa_step, "self_attn.q_proj").lora_b.grad.abs().max().item()) > 0.0
    assert float(adapter_r1.get_core_lora(qsa_step, "self_attn.o_proj").lora_b.grad.abs().max().item()) > 0.0
    assert adapter_r1.get_core_lora(qsa_step, "self_attn.k_proj").lora_b.grad is None
    assert adapter_r1.get_core_lora(qsa_step, "self_attn.v_proj").lora_b.grad is None

    # R1 think_only: scalar False bypasses extra passes; mixed 2D mask keeps non-think core exact
    cfg_span = cfg_full.with_overrides(kv_mode="shared_prefix", loop_span="think_only")
    adapter_span = FlashLoopAdapter(cfg_span)
    adapter_span.load_state_dict(adapter_full.state_dict())
    adapter_span.eval()
    runner_span = FlashLoopTrainingRunner(
        cfg_span, adapter_span, trunk_full, activation_checkpointing=False, gdn_chunk_size=4
    )
    with torch.no_grad():
        out_no_think = runner_span.forward(ids, think_mask=False, num_passes=3)
        out_all_false = runner_span.forward(
            ids, think_mask=torch.zeros_like(ids, dtype=torch.bool), num_passes=3
        )
        out_t1_ref = runner_span.forward(ids, num_passes=1)
    assert out_no_think.passes_run == 1
    assert out_all_false.passes_run == 1
    assert torch.equal(out_no_think.logits, out_t1_ref.logits)
    assert torch.equal(out_all_false.logits, out_t1_ref.logits)

    mixed_mask = torch.tensor(
        [[True, True, True, False, False, False, False, False],
         [False, False, True, True, True, True, False, False]],
        dtype=torch.bool,
    )
    with torch.no_grad():
        out_mixed = runner_span.forward(ids, think_mask=mixed_mask, num_passes=3)
    assert out_mixed.passes_run == 3
    # Non-think tokens were perturbed in raw core pass p=2, so clamping h_core to h_p0 changes logits
    assert not torch.equal(out_mixed.core_outs[-1][~mixed_mask], out_mixed.core_outs[0][~mixed_mask])
    assert not torch.equal(out_mixed.logits, out_r1.logits)


def test_r2_k_loop_schedule_and_backward() -> None:
    cfg, _trunk, adapter, runner = _make_tiny_runner(
        seed=63, k_loop=2, num_experts=16, num_experts_per_tok=4, num_passes=3
    )
    ids = torch.randint(0, cfg.vocab_size, (2, 8))

    adapter.eval()
    with torch.no_grad():
        out_t1 = runner.forward(ids, num_passes=1)
        out_t3 = runner.forward(ids, num_passes=3)

    # Invariant: T=1 and Pass 0 ALWAYS use full num_experts_per_tok=4; Pass 1..2 use k_loop=2
    assert out_t1.top_k_per_pass == [4]
    assert out_t3.top_k_per_pass == [4, 2, 2]
    for lid in range(cfg.core_start, cfg.core_end):
        assert out_t3.router_topk_by_pass[(lid, 0)].shape == (2, 8, 4)
        assert out_t3.router_topk_by_pass[(lid, 1)].shape == (2, 8, 2)
        assert out_t3.router_topk_by_pass[(lid, 2)].shape == (2, 8, 2)

    # With k_loop=2 on p>=1 vs full top_k=4 on p=0, Jaccard overlap is bounded by 2/4 = 0.5
    j_p1 = out_t3.router_overlap.mean_for_pass(1)
    assert 0.0 <= j_p1 <= 0.5 + 1e-6

    # Differentiable training backward works cleanly under R2 k_loop
    adapter.train()
    out_tr = runner.forward(ids, num_passes=3)
    loss, _ = runner.compute_training_loss(out_tr, input_ids=ids)
    loss.backward()
    assert adapter.workspace_entry is not None
    assert float(adapter.workspace_entry.g_state_base.grad.abs().max().item()) > 0.0


# =============================================================================
# 5. compute_expert_jaccard, RouterOverlapMetrics, route_margin_hinge
# =============================================================================


def test_compute_expert_jaccard_and_router_overlap_metrics() -> None:
    # Identical (permuted order) -> 1.0
    p0 = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    p1_same = torch.tensor([[7, 0, 5, 2], [6, 4, 3, 1]])
    assert math.isclose(compute_expert_jaccard(p0, p1_same), 1.0, abs_tol=1e-6)

    # Disjoint -> 0.0
    p1_disjoint = torch.tensor([[8, 9, 10, 11], [8, 9, 10, 11]])
    assert math.isclose(compute_expert_jaccard(p0, p1_disjoint), 0.0, abs_tol=1e-6)

    # R2 differing cardinalities: {0,2,5,7} vs {0,5} -> 2/4 = 0.5; {1,3,4,6} vs {1,9} -> 1/5 = 0.2
    p1_r2 = torch.tensor([[0, 5], [1, 9]])
    per_tok = compute_expert_jaccard(p0, p1_r2, return_per_token=True)
    assert isinstance(per_tok, torch.Tensor)
    assert torch.allclose(per_tok, torch.tensor([0.5, 0.2]), atol=1e-6)
    assert math.isclose(compute_expert_jaccard(p0, p1_r2), 0.35, abs_tol=1e-6)

    # Masking selects only token 0 -> 0.5
    mask = torch.tensor([True, False])
    assert math.isclose(compute_expert_jaccard(p0, p1_r2, mask=mask), 0.5, abs_tol=1e-6)

    # Duplicate handling: {1, 2} vs {1, 2, 3} -> 2/3
    dup_a = torch.tensor([[1, 1, 2]])
    dup_b = torch.tensor([[1, 2, 3]])
    assert math.isclose(compute_expert_jaccard(dup_a, dup_b), 2.0 / 3.0, abs_tol=1e-6)

    # RouterOverlapMetrics aggregation & merge
    m1 = RouterOverlapMetrics()
    m1.update(layer_idx=16, pass_idx=1, topk_prev=p0, topk_cur=p1_same)  # 2 tokens @ 1.0
    m1.update(layer_idx=17, pass_idx=1, topk_prev=p0, topk_cur=p1_disjoint)  # 2 tokens @ 0.0
    assert math.isclose(m1.mean_for_layer(16), 1.0, abs_tol=1e-6)
    assert math.isclose(m1.mean_for_layer(17), 0.0, abs_tol=1e-6)
    assert math.isclose(m1.mean_for_pass(1), 0.5, abs_tol=1e-6)
    assert math.isclose(m1.overall_mean(), 0.5, abs_tol=1e-6)

    m2 = RouterOverlapMetrics()
    m2.update(layer_idx=16, pass_idx=2, topk_prev=p0, topk_cur=p1_r2)  # 2 tokens @ 0.35
    m1.merge(m2)
    assert m1.total_tokens == 6
    assert math.isclose(m1.overall_mean(), (2.0 + 0.0 + 0.7) / 6.0, abs_tol=1e-6)
    summary = m1.summary()
    assert summary["total_tokens"] == 6
    assert "L16_p1" in summary["by_layer_pass"] and "L16_p2" in summary["by_layer_pass"]


def test_route_margin_hinge_values_and_gradients() -> None:
    # Token 0: ref=0 has logit 2.0, best other=1.0 -> gap=1.0 >= 0.25 -> hinge=0.0
    # Token 1: ref=2 has logit 1.0, best other=1.0 -> gap=0.0 < 0.25 -> hinge=0.25
    logits = torch.tensor(
        [[2.0, 1.0, -3.0, -4.0],
         [1.0, -2.0, 1.0, -5.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    ref_top1 = torch.tensor([0, 2], dtype=torch.int64)
    loss = route_margin_hinge(logits, ref_top1, margin=0.25)
    assert math.isclose(float(loss.item()), 0.125, abs_tol=1e-6)  # mean(0.0, 0.25)

    loss.backward()
    assert logits.grad is not None
    # Token 0 satisfied margin -> zero grad
    assert torch.allclose(logits.grad[0], torch.zeros(4), atol=1e-7)
    # Token 1 violated margin: pushes ref expert 2 UP (negative grad) and rival 0 DOWN (positive grad)
    assert float(logits.grad[1, 2].item()) < 0.0
    assert float(logits.grad[1, 0].item()) > 0.0
    assert float(logits.grad[1, 1].item()) == 0.0
    assert float(logits.grad[1, 3].item()) == 0.0

    # Top-K reference set + normalize_by_margin=True + mask
    logits2 = torch.tensor([[1.0, 0.9, 1.0, -2.0]], dtype=torch.float32, requires_grad=True)
    ref_topk = torch.tensor([[0, 1]], dtype=torch.int64)  # ref_min=0.9, other_max=1.0 -> gap=-0.1
    loss_norm = route_margin_hinge(logits2, ref_topk, margin=0.25, normalize_by_margin=True)
    assert math.isclose(float(loss_norm.item()), (0.25 - (-0.1)) / 0.25, abs_tol=1e-6)

    # All-False mask returns 0.0 without NaN
    zero_masked = route_margin_hinge(
        logits2, ref_topk, margin=0.25, mask=torch.tensor([False])
    )
    assert float(zero_masked.item()) == 0.0


# =============================================================================
# 6. PreludeCacheShard Roundtrip & PLE-Off-GPU Core/Coda Execution
# =============================================================================


def test_prelude_cache_shard_roundtrip_and_cached_training(tmp_path: Path) -> None:
    cfg, trunk, adapter, runner = _make_tiny_runner(seed=31, num_passes=2)
    ids = torch.randint(0, cfg.vocab_size, (4, 8))
    think_mask = torch.tensor(
        [
            [True, True, True, True, False, False, False, False],
            [False, True, True, True, True, True, False, False],
            [True, True, False, False, False, False, False, False],
            [True, True, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    loss_mask = torch.ones((4, 8), dtype=torch.bool)
    loss_mask[:, 0] = False

    # Capture BF16 shard with T=1 top-K teacher logprobs
    shard_bf16_path = tmp_path / "prelude_bf16.safetensors"
    written_path = runner.capture_prelude_shard(
        shard_bf16_path,
        ids,
        think_mask=think_mask,
        teacher_topk=8,
        loss_mask=loss_mask,
        h_dtype=torch.bfloat16,
        extra_meta={"split": "pilot", "geometry": cfg.geometry_id},
    )
    assert written_path.exists()
    assert written_path.with_suffix(".json").exists()

    with PreludeCacheShard.open(written_path) as shard:
        assert len(shard) == 4
        assert shard.shape == (4, 8, cfg.hc_hidden)
        assert shard.core_start == cfg.core_start
        assert shard.has_teacher_topk and shard.teacher_topk == 8
        assert shard.has_loss_mask
        assert shard.metadata["extra"]["split"] == "pilot"

        # Contiguous slice read
        b_all = shard[0:4]
        assert b_all.h_prelude.dtype == torch.bfloat16
        assert b_all.h_prelude.shape == (4, 8, cfg.hc_hidden)
        assert torch.equal(b_all.input_ids, ids)
        assert torch.equal(b_all.think_mask, think_mask)
        assert b_all.loss_mask is not None and torch.equal(b_all.loss_mask, loss_mask)
        assert b_all.teacher_topk_ids is not None and b_all.teacher_topk_ids.shape == (4, 8, 8)
        assert b_all.teacher_topk_logprobs is not None and b_all.teacher_topk_logprobs.shape == (4, 8, 8)

        # Non-contiguous index read & single-row index read & empty slice
        b_perm = shard.read_batch([3, 0, 2])
        assert b_perm.row_indices == [3, 0, 2]
        assert torch.equal(b_perm.h_prelude[0], b_all.h_prelude[3])
        assert torch.equal(b_perm.h_prelude[1], b_all.h_prelude[0])
        assert torch.equal(b_perm.input_ids[2], ids[2])

        b_single = shard[1]
        assert b_single.h_prelude.shape == (1, 8, cfg.hc_hidden)
        assert torch.equal(b_single.h_prelude[0], b_all.h_prelude[1])

        b_empty = shard[2:2]
        assert b_empty.h_prelude.shape == (0, 8, cfg.hc_hidden)

        # Shuffled batch iteration visits every row once
        seen_rows = []
        for mb in shard.iter_batches(batch_size=2, shuffle=True, seed=123):
            assert mb.row_indices is not None
            seen_rows.extend(mb.row_indices)
        assert sorted(seen_rows) == [0, 1, 2, 3]

    # Exact FP32 prelude cache parity & verification that prelude + PLE are NEVER touched during training
    shard_fp32_path = tmp_path / "prelude_fp32.safetensors"
    runner.capture_prelude_shard(
        shard_fp32_path, ids[:2], think_mask=think_mask[:2], teacher_topk=8, h_dtype=torch.float32
    )
    adapter.eval()
    trunk.reset_call_counters()
    with torch.no_grad():
        uncached_out = runner.forward(ids[:2], num_passes=2)
    assert trunk.prelude_calls == 1
    assert trunk.total_ple_calls() == 1

    trunk.reset_call_counters()
    with PreludeCacheShard.open(shard_fp32_path) as shard_fp32:
        batch = shard_fp32[0:2]
    with torch.no_grad():
        cached_out = runner.forward(
            h_prelude=batch.h_prelude, think_mask=batch.think_mask, num_passes=2
        )
    assert cached_out.prelude_skipped is True
    assert trunk.prelude_calls == 0
    assert trunk.total_ple_calls() == 0
    assert torch.equal(cached_out.logits, uncached_out.logits)

    # Coarse top-K KL training step directly from PreludeBatch teacher logprobs
    adapter.train()
    tr_out = runner.forward(h_prelude=batch.h_prelude, num_passes=2)
    kl_loss, metrics = runner.compute_training_loss(
        tr_out,
        teacher_topk_ids=batch.teacher_topk_ids,
        teacher_topk_logprobs=batch.teacher_topk_logprobs,
    )
    assert "kl_loss" in metrics
    assert float(kl_loss.item()) < 1e-4  # zero-init T=2 matches T=1 teacher distribution
    kl_loss.backward()
    assert trunk.prelude_calls == 0 and trunk.total_ple_calls() == 0
    assert adapter.workspace_entry is not None
    assert adapter.workspace_entry.g_state_base.grad is not None


# =============================================================================
# 7. Pause/Resume Training State Roundtrip & WindowBudget
# =============================================================================


def test_pause_resume_training_state_roundtrip(tmp_path: Path) -> None:
    cfg, trunk, adapter_a, runner_a = _make_tiny_runner(
        seed=73, activation_checkpointing=True, num_passes=2
    )
    opt_a = torch.optim.AdamW(adapter_a.optimizer_param_groups(weight_decay=0.01), lr=5e-3)
    ids1 = torch.randint(0, cfg.vocab_size, (2, 8))
    ids2 = torch.randint(0, cfg.vocab_size, (2, 8))

    # Step 1
    adapter_a.train()
    out1 = runner_a.forward(ids1, num_passes=2, compute_route_hinge=True)
    loss1, _ = runner_a.compute_training_loss(out1, input_ids=ids1, lam_route=0.1)
    loss1.backward()
    opt_a.step()
    opt_a.zero_grad()

    # Atomic window pause checkpoint at step 1
    ckpt_dir = tmp_path / "window_pause_step1"
    saved_dir = save_training_state(
        ckpt_dir,
        adapter_a,
        opt_a,
        step=1,
        metadata={"window_id": 1, "geometry_id": cfg.geometry_id, "loss1": float(loss1.item())},
    )
    assert (saved_dir / "adapter.safetensors").exists()
    assert (saved_dir / "adapter.json").exists()
    assert (saved_dir / "trainer_state.pt").exists()
    assert (saved_dir / "state.json").exists()

    # Path A: uninterrupted Step 2
    out2_a = runner_a.forward(ids2, num_passes=2, compute_route_hinge=True)
    loss2_a, _ = runner_a.compute_training_loss(out2_a, input_ids=ids2, lam_route=0.1)
    loss2_a.backward()
    opt_a.step()
    opt_a.zero_grad()

    # Path B: cold restore into fresh adapter + optimizer and execute Step 2
    adapter_b = FlashLoopAdapter(cfg)
    opt_b = torch.optim.AdamW(adapter_b.optimizer_param_groups(weight_decay=0.01), lr=5e-3)
    restored = load_training_state(ckpt_dir, adapter_b, opt_b, device="cpu")
    assert restored["step"] == 1
    assert restored["metadata"]["window_id"] == 1
    assert restored["config"].core_start == cfg.core_start
    assert restored["config"].core_end == cfg.core_end

    runner_b = FlashLoopTrainingRunner(
        cfg, adapter_b, trunk, activation_checkpointing=True, gdn_chunk_size=4
    )
    adapter_b.train()
    out2_b = runner_b.forward(ids2, num_passes=2, compute_route_hinge=True)
    loss2_b, _ = runner_b.compute_training_loss(out2_b, input_ids=ids2, lam_route=0.1)
    loss2_b.backward()
    opt_b.step()
    opt_b.zero_grad()

    # Bit-clean resume parity across loss and every single adapter parameter
    assert math.isclose(float(loss2_a.item()), float(loss2_b.item()), rel_tol=1e-7, abs_tol=1e-7)
    sd_a: Dict[str, torch.Tensor] = adapter_a.state_dict()
    sd_b: Dict[str, torch.Tensor] = adapter_b.state_dict()
    assert set(sd_a.keys()) == set(sd_b.keys())
    for k in sd_a:
        assert torch.equal(sd_a[k], sd_b[k]), f"Resume drift detected in {k}"

    # WindowBudget pause trigger sanity check
    budget = WindowBudget(max_minutes=1.0, safety_margin_seconds=10.0)
    budget.note_step(5.0)
    assert budget.should_pause(est_next_step_seconds=55.0) is True
    assert budget.should_pause(est_next_step_seconds=1.0) is False


# =============================================================================
# 8. Mock fnqcalib Layer/Trunk Integration Smoke Test
# =============================================================================


def test_fnqcalib_frozen_trunk_mock_integration() -> None:
    cfg = TinySyntheticFrozenTrunk.default_config(
        num_hidden_layers=12, core_start=4, core_end=8, hidden_size=32, num_experts=8, num_experts_per_tok=2
    )
    d = cfg.hidden_size
    hc = cfg.hc_count
    hc_h = cfg.hc_hidden
    hc_mid = 16
    torch.manual_seed(101)

    def _mk_fnq_layer(lid: int):
        is_lin = cfg.layer_is_linear(lid)
        t: Dict[str, torch.Tensor] = {
            "attn_hc_norm": torch.zeros(hc_h),
            "attn_hc_down": torch.randn(hc_mid, hc_h) * 0.05,
            "attn_hc_up": torch.randn(hc_h, hc_mid) * 0.05,
            "attn_hc_inject": torch.randn(hc, hc_h) * 0.05,
            "mlp_hc_norm": torch.zeros(hc_h),
            "mlp_hc_down": torch.randn(hc_mid, hc_h) * 0.05,
            "mlp_hc_up": torch.randn(hc_h, hc_mid) * 0.05,
            "mlp_hc_inject": torch.randn(hc, hc_h) * 0.05,
            "router": torch.randn(cfg.num_experts, d) * 0.05,
            "shared_gate_proj": torch.randn(cfg.shared_expert_intermediate_size, d) * 0.05,
            "shared_up_proj": torch.randn(cfg.shared_expert_intermediate_size, d) * 0.05,
            "shared_down_proj": torch.randn(d, cfg.shared_expert_intermediate_size) * 0.05,
            "shared_gate": torch.randn(1, d) * 0.05,
        }
        if is_lin:
            hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
            dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
            qkv = 2 * hk * dk + hv * dv
            val = hv * dv
            t.update(
                {
                    "in_proj_qkv": torch.randn(qkv, d) * 0.05,
                    "in_proj_z": torch.randn(val, d) * 0.05,
                    "in_proj_b": torch.randn(hv, d) * 0.05,
                    "in_proj_a": torch.randn(hv, d) * 0.05,
                    "out_proj": torch.randn(d, val) * 0.05,
                    "conv": torch.randn(qkv, 4) * 0.1,
                    "A_log": torch.full((hv,), -1.5),
                    "dt_bias": torch.zeros(hv),
                    "gdn_norm": torch.ones(dv),
                }
            )
        else:
            hq, hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
            t.update(
                {
                    "q_proj": torch.randn(2 * hq * hd, d) * 0.05,
                    "k_proj": torch.randn(hkv * hd, d) * 0.05,
                    "v_proj": torch.randn(hkv * hd, d) * 0.05,
                    "o_proj": torch.randn(d, hq * hd) * 0.05,
                    "q_norm": torch.zeros(hd),
                    "k_norm": torch.zeros(hd),
                }
            )
        eg = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, d) * 0.05
        eu = torch.randn(cfg.num_experts, cfg.moe_intermediate_size, d) * 0.05
        ed = torch.randn(cfg.num_experts, d, cfg.moe_intermediate_size) * 0.05
        return SimpleNamespace(
            index=lid,
            t=t,
            expert=lambda e, _g=eg, _u=eu, _d=ed: (_g[e], _u[e], _d[e]),
        )

    raw_layers = [_mk_fnq_layer(i) for i in range(cfg.num_hidden_layers)]
    embed_w = torch.randn(cfg.vocab_size, d) * 0.1
    head = SimpleNamespace(
        t={
            "mix_norm": torch.zeros(hc_h),
            "mix_down": torch.randn(hc_mid, hc_h) * 0.05,
            "mix_up": torch.randn(hc_h, hc_mid) * 0.05,
        },
        lm_head=torch.randn(cfg.vocab_size, d) * 0.05,
        embed=lambda ids, dtype=torch.float32: F.embedding(ids, embed_w).to(dtype),
    )

    fnq_trunk = FnqcalibFrozenTrunk(
        cfg, layers=raw_layers, head=head, compute_dtype=torch.float32
    )
    adapter = FlashLoopAdapter(cfg)
    runner = FlashLoopTrainingRunner(
        cfg, adapter, fnq_trunk, activation_checkpointing=True, gdn_chunk_size=4
    )
    assert isinstance(fnq_trunk.get_layer(0), FnqcalibFrozenLayer)

    ids = torch.randint(0, cfg.vocab_size, (1, 6))
    adapter.train()
    out = runner.forward(ids, num_passes=2)
    loss, _ = runner.compute_training_loss(out, input_ids=ids)
    loss.backward()
    assert adapter.workspace_entry is not None
    assert adapter.workspace_entry.g_state_base.grad is not None
    assert float(adapter.workspace_entry.g_state_base.grad.abs().max().item()) > 0.0

    # Direct coarse_topk_kl sanity check (identical distributions -> 0.0)
    lg = torch.randn(2, 4, 32)
    lp = F.log_softmax(lg, dim=-1)
    vals, idx = torch.topk(lp, 8, dim=-1)
    assert float(coarse_topk_kl(lg, idx, vals).item()) < 1e-6
