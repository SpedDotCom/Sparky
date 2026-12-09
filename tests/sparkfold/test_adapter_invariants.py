"""Gate 0 tests: T=1 bit-identity, zero-init T=2/3/4 identity, bf16(-0.0), R1/R2/R3, and autograd."""

from __future__ import annotations

from typing import Optional

import pytest
import torch
from torch import nn

from flash_loop import (
    GEOMETRY_DOCKET,
    ArchProfile,
    FlashLoopAdapter,
    GroupedRMSNorm,
    HCCrossPassMixer,
    HCWorkspaceEntry,
    LayerLoRABank,
    LoRALinear,
    LoopConfig,
    PassConditionedLoRA,
    SlicedLoRALinear,
    geometry_docket_for_arch,
    run_looped_trunk,
)


class _TinySyntheticFlashLayer(nn.Module):
    """Minimal 4-stream Flash-Next-shaped layer exercising HC read/write, attn/GDN projs, shared_expert, and MoE router."""

    def __init__(self, cfg: LoopConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_linear = cfg.layer_is_linear(layer_idx)
        d = cfg.hidden_size
        hc_h = cfg.hc_hidden

        # Simple deterministic 4-stream Hyper-Connection contract/inject
        self.hc_read = nn.Linear(hc_h, d, bias=False)
        self.hc_write = nn.Linear(d, hc_h, bias=False)

        # Canonical projection dims matching FlashLoopAdapter
        self.proj_dims = cfg.projection_dims_for_layer(layer_idx)
        self.attn_in_proj = nn.Linear(d, d, bias=False)
        self.attn_out_proj = nn.Linear(d, d, bias=False)

        # Shared expert + top-k MoE experts
        se_inter = cfg.shared_expert_intermediate_size
        self.se_gate = nn.Linear(d, se_inter, bias=False)
        self.se_up = nn.Linear(d, se_inter, bias=False)
        self.se_down = nn.Linear(se_inter, d, bias=False)

        self.router = nn.Linear(d, cfg.num_experts, bias=False)
        self.expert_w = nn.Parameter(torch.randn(cfg.num_experts, d, d) * 0.05)

        # Keep weights small so 48-layer synthetic stack stays well-conditioned in bf16/fp32
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name != "expert_w":
                    p.mul_(0.08)

    def forward(
        self,
        h_streams: torch.Tensor,
        *,
        top_k: int,
        lora_bank: Optional[LayerLoRABank],
    ) -> torch.Tensor:
        x = self.hc_read(h_streams)

        # Attention / GDN branch with optional canonical LoRA deltas
        attn_h = torch.tanh(self.attn_in_proj(x))
        if lora_bank is not None:
            proj_names = (
                ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a")
                if self.is_linear
                else ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
            )
            delta_acc = torch.zeros_like(attn_h)
            for p_name in proj_names:
                d_p = lora_bank.delta(p_name, x, out_dtype=x.dtype)
                if d_p is not None:
                    w = min(d_p.shape[-1], attn_h.shape[-1])
                    delta_acc = delta_acc.clone()
                    delta_acc[..., :w] = delta_acc[..., :w] + d_p[..., :w] * 0.01
            attn_h = attn_h + delta_acc

        attn_out = self.attn_out_proj(attn_h)
        if lora_bank is not None:
            out_key = "linear_attn.out_proj" if self.is_linear else "self_attn.o_proj"
            out_lora = lora_bank.get(out_key)
            if out_lora is not None:
                # Feed matching input dim (pad/repeat tiny synthetic feature to out_lora.in_features)
                in_rep = attn_h.repeat(1, 1, (out_lora.in_features + attn_h.shape[-1] - 1) // attn_h.shape[-1])[
                    ..., : out_lora.in_features
                ]
                d_out = out_lora.delta(in_rep, out_dtype=attn_out.dtype)
                if d_out is not None:
                    attn_out = attn_out + d_out

        h_streams = h_streams + self.hc_write(attn_out)

        # MLP / MoE branch
        xm = self.hc_read(h_streams)
        g = self.se_gate(xm)
        u = self.se_up(xm)
        if lora_bank is not None:
            dg = lora_bank.delta("mlp.shared_expert.gate_proj", xm, out_dtype=g.dtype)
            if dg is not None:
                g = g + dg
            du = lora_bank.delta("mlp.shared_expert.up_proj", xm, out_dtype=u.dtype)
            if du is not None:
                u = u + du
        se_mid = torch.nn.functional.silu(g) * u
        se_out = self.se_down(se_mid)
        if lora_bank is not None:
            dd = lora_bank.delta("mlp.shared_expert.down_proj", se_mid, out_dtype=se_out.dtype)
            if dd is not None:
                se_out = se_out + dd

        router_logits = self.router(xm)
        if lora_bank is not None:
            dr = lora_bank.delta("mlp.gate", xm, out_dtype=router_logits.dtype)
            if dr is not None:
                router_logits = router_logits + dr

        probs = torch.softmax(router_logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)).to(xm.dtype)

        # Gather selected expert outputs: [B, S, K, D]
        w_sel = self.expert_w[topk_idx]  # [B, S, K, D, D]
        exp_out = torch.einsum("bsd,bskdo->bsko", xm, w_sel)
        routed = torch.einsum("bsk,bsko->bso", topk_w, exp_out)

        return h_streams + self.hc_write(se_out + routed)


class _TinySyntheticTrunk(nn.Module):
    """48-layer (or N-layer) frozen synthetic Flash-Next trunk for exact Gate 0 invariants."""

    def __init__(self, cfg: LoopConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([_TinySyntheticFlashLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        for p in self.parameters():
            p.requires_grad_(False)

    def stock_forward(self, h_embed: torch.Tensor) -> torch.Tensor:
        h = h_embed
        for layer in self.layers:
            h = layer(h, top_k=self.cfg.num_experts_per_tok, lora_bank=None)
        return h

    def make_callback(self):
        def _cb(layer_idx: int, x: torch.Tensor, pass_idx: int, top_k: int, lora_bank: Optional[LayerLoRABank]) -> torch.Tensor:
            return self.layers[layer_idx](x, top_k=top_k, lora_bank=lora_bank)

        return _cb


_DOCKET_48L = geometry_docket_for_arch(48, full_attention_interval=4, ple_layer_ids=(1, 47))


def _make_docket_tiny_cfg(gid: str, **overrides) -> LoopConfig:
    spec = _DOCKET_48L[gid]
    return LoopConfig.make_tiny(
        num_hidden_layers=48,
        full_attention_interval=4,
        hc_count=4,
        core_start=spec["core_start"],
        core_end=spec["core_end"],
        coda_lora_layers=spec["coda_lora_layers"],
        hidden_size=12,
        entry_rank=4,
        mixer_rank=4,
        lora_rank=2,
        router_lora_rank=2,
        coda_lora_rank=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=6,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=6,
        linear_value_head_dim=6,
        num_experts=8,
        num_experts_per_tok=4,
        moe_intermediate_size=12,
        shared_expert_intermediate_size=12,
        **overrides,
    )


@pytest.mark.parametrize("gid", ["G0", "G1", "G2", "G3"])
def test_gate0_t1_bit_identical_all_docket_geometries_even_when_perturbed(gid: str):
    """Gate 0 #1: T=1 MUST be bit-for-bit identical (max_abs == 0.0) across G0..G3,
    even after adapter weights (including coda LoRAs & R2/R3 flags) are heavily perturbed."""
    torch.manual_seed(100 + hash(gid) % 97)
    cfg = _make_docket_tiny_cfg(gid, k_loop=2, exit_tau=0.25, loopcd_beta=0.15)
    trunk = _TinySyntheticTrunk(cfg).to(torch.bfloat16).eval()
    adapter = FlashLoopAdapter(cfg).eval()

    x = torch.randn(2, 4, cfg.hc_hidden, dtype=torch.bfloat16)
    stock_out = trunk.stock_forward(x)

    # 1. Fresh zero-init T=1
    res_zero = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=1)
    assert res_zero.passes_run == 1
    assert res_zero.top_k_per_pass == [cfg.num_experts_per_tok]
    assert (res_zero.hidden - stock_out).abs().max().item() == 0.0
    assert torch.equal(res_zero.hidden.view(torch.uint16), stock_out.view(torch.uint16))

    # 2. Perturbed (trained-scale) adapter T=1 MUST still be bit-for-bit identical!
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    adapter.mark_dirty()
    adapter.eval()

    res_trained_t1 = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=1)
    assert res_trained_t1.passes_run == 1
    assert res_trained_t1.top_k_per_pass == [cfg.num_experts_per_tok]
    assert (res_trained_t1.hidden - stock_out).abs().max().item() == 0.0
    assert torch.equal(res_trained_t1.hidden.view(torch.uint16), stock_out.view(torch.uint16))

    # 3. Verify T=2 with perturbed weights is finite and ACTUALLY differs from T=1 (proves adapters are wired!)
    res_trained_t2 = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=2)
    assert res_trained_t2.passes_run == 2
    assert res_trained_t2.top_k_per_pass == [cfg.num_experts_per_tok, 2]
    assert torch.isfinite(res_trained_t2.hidden).all().item()
    assert (res_trained_t2.hidden - stock_out).abs().max().item() > 1e-3


@pytest.mark.parametrize("gid", ["G0", "G1", "G2", "G3"])
@pytest.mark.parametrize("num_passes", [2, 3, 4])
def test_gate0_zero_init_t234_bit_identical_to_t1(gid: str, num_passes: int):
    """Gate 0 #2: Zero-init T=2, 3, 4 MUST be bit-identical to T=1 (max_abs == 0.0) across G0..G3."""
    torch.manual_seed(200 + num_passes)
    cfg = _make_docket_tiny_cfg(gid, mode="gated_workspace", num_passes=num_passes)
    trunk = _TinySyntheticTrunk(cfg).to(torch.bfloat16).eval()
    adapter = FlashLoopAdapter(cfg).eval()

    x = torch.randn(2, 4, cfg.hc_hidden, dtype=torch.bfloat16)
    stock_out = trunk.stock_forward(x)
    res = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=num_passes)

    assert res.passes_run == num_passes
    assert (res.hidden - stock_out).abs().max().item() == 0.0
    assert torch.equal(res.hidden.view(torch.uint16), stock_out.view(torch.uint16))


@pytest.mark.parametrize("mode", ["gated_workspace", "anchor_reset", "residual_refine"])
def test_zero_init_identity_all_loop_modes(mode: str):
    torch.manual_seed(303)
    cfg = LoopConfig.make_tiny(mode=mode, num_passes=3)
    trunk = _TinySyntheticTrunk(cfg).to(torch.bfloat16).eval()
    adapter = FlashLoopAdapter(cfg).eval()
    x = torch.randn(1, 4, cfg.hc_hidden, dtype=torch.bfloat16)
    stock = trunk.stock_forward(x)
    res = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=3)
    assert (res.hidden - stock).abs().max().item() == 0.0
    assert torch.equal(res.hidden.view(torch.uint16), stock.view(torch.uint16))


def test_bf16_negative_zero_and_grouped_rmsnorm_dtype_preservation():
    """Preserve exact bf16(-0.0) (0x8000) bits on zero-init modules and preserve bf16 in GroupedRMSNorm."""
    gn = GroupedRMSNorm(dims=128, group_size=32, eps=1e-6)
    assert gn.weight.dtype == torch.float32
    x_bf16 = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    y_bf16 = gn(x_bf16)
    assert y_bf16.dtype == torch.bfloat16

    neg_zero = torch.full((1, 3, 128), -0.0, dtype=torch.bfloat16)
    other = torch.randn(1, 3, 128, dtype=torch.bfloat16)
    assert int(neg_zero.view(torch.uint16)[0, 0, 0].item()) == 0x8000

    entry = HCWorkspaceEntry(hidden_size=32, hc_count=4, rank=8, max_extra_passes=4).eval()
    mixer = HCCrossPassMixer(hidden_size=32, hc_count=4, rank=8, max_extra_passes=4).eval()

    out_e = entry(neg_zero, other, p_idx=0, rem_idx=1)
    out_m = mixer(neg_zero, other, p_idx=0, rem_idx=1)
    assert torch.equal(out_e.view(torch.uint16), neg_zero.view(torch.uint16))
    assert torch.equal(out_m.view(torch.uint16), neg_zero.view(torch.uint16))

    # Even after mark_dirty() with exact zero gates, max_abs == 0.0
    entry.mark_dirty()
    mixer.mark_dirty()
    out_e2 = entry(x_bf16, torch.randn_like(x_bf16), p_idx=0, rem_idx=1)
    out_m2 = mixer(x_bf16, torch.randn_like(x_bf16), p_idx=0, rem_idx=1)
    assert (out_e2 - x_bf16).abs().max().item() == 0.0
    assert (out_m2 - x_bf16).abs().max().item() == 0.0


def test_r1_think_only_visible_tokens_stay_bit_identical():
    """R1 invariant: when loop_span='think_only' and in_think=False, output is bit-identical to stock T=1."""
    torch.manual_seed(404)
    cfg = LoopConfig.make_tiny(kv_mode="shared_prefix", loop_span="think_only", k_loop=2, loopcd_beta=0.15)
    trunk = _TinySyntheticTrunk(cfg).to(torch.bfloat16).eval()
    adapter = FlashLoopAdapter(cfg).eval()
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(torch.randn_like(p) * 0.25)
    adapter.mark_dirty()

    x = torch.randn(1, 3, cfg.hc_hidden, dtype=torch.bfloat16)
    stock = trunk.stock_forward(x)

    # Visible / tool-call token (in_think=False) -> exact T=1 bit-identical
    res_vis = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=3, in_think=False)
    assert res_vis.passes_run == 1
    assert res_vis.top_k_per_pass == [cfg.num_experts_per_tok]
    assert torch.equal(res_vis.hidden.view(torch.uint16), stock.view(torch.uint16))

    # Thinking token (in_think=True) -> runs full T=3 with k_loop=2 on passes p>=1 & LoopCD applied
    res_think = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=3, in_think=True)
    assert res_think.passes_run == 3
    assert res_think.top_k_per_pass == [cfg.num_experts_per_tok, 2, 2]
    assert res_think.loopcd_info["applied"] is True
    assert (res_think.hidden - stock).abs().max().item() > 1e-3


def test_r3_early_exit_skips_redundant_pass():
    """R3 invariant: when pass 1 converges to pass 0 (rel_step < exit_tau), pass 2 is skipped."""
    torch.manual_seed(505)
    cfg = LoopConfig.make_tiny(num_passes=3, exit_tau=0.20, exit_min_passes=2, loopcd_beta=0.10)
    trunk = _TinySyntheticTrunk(cfg).eval()
    adapter = FlashLoopAdapter(cfg).eval()  # Zero-init => h_1 == h_0 exactly -> rel_step == 0 < 0.20!

    x = torch.randn(1, 3, cfg.hc_hidden, dtype=torch.float32)
    res = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=3, in_think=True)
    assert res.passes_run == 2  # Skipped pass 2!
    assert len(res.early_exit_decisions) == 1
    assert res.early_exit_decisions[0].should_halt is True
    assert res.early_exit_decisions[0].rel_step == pytest.approx(0.0, abs=1e-6)


def test_lora_linear_and_sliced_lora_linear_t1_off_switch():
    torch.manual_seed(606)
    base_single = nn.Linear(16, 24, bias=False)
    lora = PassConditionedLoRA(16, 24, rank=4, alpha=8.0, max_extra_passes=3)
    with torch.no_grad():
        lora.lora_b.copy_(torch.randn_like(lora.lora_b) * 0.3)

    wrap = LoRALinear(base_single, lora)
    x = torch.randn(2, 3, 16)
    ref = base_single(x)

    wrap.set_active(False)
    assert torch.equal(wrap(x), ref)
    wrap.set_active(True)
    assert not torch.allclose(wrap(x), ref)

    # Fused QKV-style SlicedLoRALinear
    base_fused = nn.Linear(16, 40, bias=False)
    l0 = PassConditionedLoRA(16, 16, rank=4, alpha=8.0)
    l1 = PassConditionedLoRA(16, 8, rank=4, alpha=8.0)
    with torch.no_grad():
        l0.lora_b.copy_(torch.randn_like(l0.lora_b) * 0.3)
        l1.lora_b.copy_(torch.randn_like(l1.lora_b) * 0.3)
    sliced = SlicedLoRALinear(base_fused, [(0, 16, l0), (16, 24, l1)])
    ref_f = base_fused(x)

    sliced.set_active(False)
    assert torch.equal(sliced(x), ref_f)

    sliced.set_active(True)
    out_on = sliced(x)
    # Trailing slice [24:40] (e.g. QSA indexer) must remain 100% untouched!
    assert torch.equal(out_on[..., 24:], ref_f[..., 24:])
    assert not torch.allclose(out_on[..., :16], ref_f[..., :16])
    assert not torch.allclose(out_on[..., 16:24], ref_f[..., 16:24])


def test_autograd_finite_nonzero_gradients_across_all_adapter_params():
    """Verify full PyTorch backward reaches every trainable parameter with 0 NaNs and 0 dead tensors."""
    torch.manual_seed(707)
    cfg = LoopConfig.make_tiny(core_start=4, core_end=8, coda_lora_layers=2, num_passes=3, max_passes=4)
    trunk = _TinySyntheticTrunk(cfg).eval()
    adapter = FlashLoopAdapter(cfg).train()

    # Give tiny non-zero gate perturbation (simulating step >= 1) so entry_a/b, mix_a/b, lora_a/b all get grads
    with torch.no_grad():
        for name, p in adapter.named_parameters():
            if any(k in name for k in ("g_state_base", "g_mix_base", "gamma", "delta_kappa", "lora_b")):
                p.add_(torch.randn_like(p) * 0.02)

    x = torch.randn(2, 4, cfg.hc_hidden, dtype=torch.float32)
    target = torch.randn_like(x)

    # Run T=2 and T=3 so pass slots 0 and 1 (and rem slots 0 and 1) all participate
    loss = torch.tensor(0.0)
    for T in (2, 3):
        res = run_looped_trunk(x, adapter, trunk.make_callback(), num_passes=T)
        loss = loss + torch.nn.functional.mse_loss(res.hidden, target)
    loss.backward()

    # Check every trainable parameter for finiteness; check active slots for non-zero gradients
    zero_grad_keys = []
    for name, p in adapter.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all().item(), f"Non-finite grad for {name}"
        # Pass/rem slot 2 is unused when max T=3 (max_passes=4 has 3 slots: 0,1,2)
        if any(s in name for s in ("_pass", "_rem", "pass_delta", "rem_delta")):
            if p.grad[:2].abs().max().item() == 0.0:
                zero_grad_keys.append(name)
        else:
            if p.grad.abs().max().item() == 0.0:
                zero_grad_keys.append(name)

    assert zero_grad_keys == [], f"Unexpected zero-grad parameters: {zero_grad_keys}"

    # Verify optimizer_param_groups covers 100% of parameters without duplicates
    groups = adapter.optimizer_param_groups(weight_decay=0.01)
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    assert len(grouped_ids) == len(set(grouped_ids))
    assert len(grouped_ids) == len(list(adapter.parameters()))
