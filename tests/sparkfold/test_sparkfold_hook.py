"""CPU-only unit & invariant suite for ``backends.sparkfold_hook`` (Phase 1B)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
import torch.nn.functional as F

from backends.sparkfold_hook import (
    LoopKernelScratch,
    LoopPassState,
    PrefoldedLoRABank,
    RegisteredEngineHooks,
    SimpleKVCache,
    SparkFoldLoopRuntime,
    SparkFoldThinkGuardHook,
    ThinkSpanTracker,
    apply_lora_to_attn_proj,
    apply_lora_to_gdn_proj,
    apply_lora_to_moe_router,
    apply_lora_to_out,
    clear_engine_hooks,
    compute_shared_expert_lora_delta,
    get_engine_hooks,
    looped_compute,
    read_only_kv_guard,
    register_engine_hooks,
    select_reduced_topk_rows,
    shift_windows_torch,
)
from flash_loop import (
    ArchProfile,
    EarlyExitState,
    FlashLoopAdapter,
    LayerLoRABank,
    LoopConfig,
    SpecialTokenProfile,
    ThinkCloseTables,
    ThinkGuardConfig,
    export_prefolded_sidecar,
    geometry_docket_for_arch,
    save_adapter,
)

# Synthetic model-agnostic special token IDs for hook unit tests
TEST_NEWLINE_ID = 10
TEST_IM_END_ID = 900
TEST_EOT_ID = 901
TEST_OPEN_ID = 902
TEST_CLOSE_ID = 903
TEST_PROFILE = SpecialTokenProfile.from_ids(
    open_id=TEST_OPEN_ID,
    close_id=TEST_CLOSE_ID,
    eos_ids=(TEST_IM_END_ID, TEST_EOT_ID),
    eos_id=TEST_IM_END_ID,
    endoftext_id=TEST_EOT_ID,
    im_end_id=TEST_IM_END_ID,
    newline_id=TEST_NEWLINE_ID,
)

_HYBRID48_PROFILE = ArchProfile(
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
_HYBRID48_DOCKET = _HYBRID48_PROFILE.geometry_docket()


# =============================================================================
# Lightweight SparkFold v8.15 Mock Trunk (CPU-only, delayed-HC faithful)
# =============================================================================


@dataclass
class _MockSFConfig:
    hidden: int
    streams: int
    layers: int
    eps: float
    heads: int
    kv_heads: int
    head_dim: int
    nk: int
    nv: int
    dk: int
    dv: int
    conv_kernel: int
    experts: int
    top_k: int
    moe_width: int
    shared_width: int
    index_heads: int = 2
    index_dim: int = 8
    index_ratio: int = 4
    vocab: int = 64

    @property
    def conv_dim(self) -> int:
        return 2 * self.nk * self.dk + self.nv * self.dv

    @property
    def proj_width(self) -> int:
        return self.conv_dim + self.nv * self.dv + 2 * self.nv

    @property
    def attn_width(self) -> int:
        return (
            2 * self.heads * self.head_dim
            + 2 * self.kv_heads * self.head_dim
            + (self.index_heads + 1) * self.index_dim
        )


def _sf_cfg_from_loop(cfg: LoopConfig) -> _MockSFConfig:
    return _MockSFConfig(
        hidden=cfg.hidden_size,
        streams=cfg.hc_count,
        layers=cfg.num_hidden_layers,
        eps=cfg.rms_norm_eps,
        heads=cfg.num_attention_heads,
        kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        nk=cfg.linear_num_key_heads,
        nv=cfg.linear_num_value_heads,
        dk=cfg.linear_key_head_dim,
        dv=cfg.linear_value_head_dim,
        conv_kernel=4,
        experts=cfg.num_experts,
        top_k=cfg.num_experts_per_tok,
        moe_width=cfg.moe_intermediate_size,
        shared_width=cfg.shared_expert_intermediate_size,
        index_heads=2,
        index_dim=8,
        index_ratio=4,
        vocab=cfg.vocab_size,
    )


class _MockLayerW:
    def __init__(self, index: int, linear: bool, c: _MockSFConfig, gen: torch.Generator) -> None:
        self.index = index
        self.linear = linear
        d = c.hidden
        wide = c.streams * d

        def _w(out_d: int, in_d: int, scale: float = 0.05) -> torch.Tensor:
            return (torch.randn((out_d, in_d), generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)

        self.attn_read = _w(d, wide, 0.04)
        self.attn_inj = _w(c.streams, wide, 0.04)
        self.mlp_read = _w(d, wide, 0.04)
        self.mlp_inj = _w(c.streams, wide, 0.04)

        if linear:
            self.gdn_proj = _w(c.proj_width, d, 0.04)
            self.gdn_out = _w(d, c.nv * c.dv, 0.04)
        else:
            self.attn_proj = _w(c.attn_width, d, 0.04)
            self.attn_o = _w(d, c.heads * c.head_dim, 0.04)

        # Router [E + 1, D] (last row is shared_expert_gate)
        self.router = _w(c.experts + 1, d, 0.05)
        self.expert_w = _w(c.experts + 1, d, 0.04)


class _MockWeights:
    def __init__(self, cfg: LoopConfig, seed: int = 1234) -> None:
        self.cfg = _sf_cfg_from_loop(cfg)
        gen = torch.Generator().manual_seed(seed)
        c = self.cfg
        self.embed_table = (torch.randn((c.vocab, c.hidden), generator=gen) * 0.2).to(torch.bfloat16)
        self.layers = [
            _MockLayerW(i, cfg.layer_is_linear(i), c, gen) for i in range(cfg.num_hidden_layers)
        ]
        self.mixer = (torch.randn((c.hidden, c.streams * c.hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.head = (torch.randn((c.vocab, c.hidden), generator=gen) * 0.05).to(torch.bfloat16)
        self.device = torch.device("cpu")


class _MockMoEBuf:
    def __init__(self, rows: int, c: _MockSFConfig) -> None:
        self.slots = c.top_k + 1
        self.logits = torch.zeros((rows, c.experts + 1), dtype=torch.float32)
        self.pick = torch.zeros((rows, self.slots), dtype=torch.int32)
        self.wts = torch.zeros((rows, self.slots), dtype=torch.float32)
        self.y = torch.zeros((rows, self.slots, c.hidden), dtype=torch.float32)


class _MockBuffers:
    def __init__(self, w: _MockWeights, rows: int, *, prefill: bool = False) -> None:
        c = w.cfg
        wide = c.streams * c.hidden
        self.rows = rows
        self.prefill = prefill
        self.ids = torch.zeros((rows,), dtype=torch.int32)
        self.h = torch.zeros((rows, wide), dtype=torch.bfloat16)
        self.streams = torch.zeros((rows, wide), dtype=torch.bfloat16)
        self.mixed = torch.zeros((rows, c.hidden), dtype=torch.bfloat16)
        self.inj_a = torch.zeros((rows, c.streams), dtype=torch.bfloat16)
        self.inj_m = torch.zeros((rows, c.streams), dtype=torch.bfloat16)
        self.branch = torch.zeros((rows, c.hidden), dtype=torch.bfloat16)
        self.pa = torch.zeros((rows, c.attn_width), dtype=torch.bfloat16)
        self.gated = torch.zeros((rows, c.heads * c.head_dim), dtype=torch.bfloat16)
        self.gout = torch.zeros((rows, c.nv * c.dv), dtype=torch.bfloat16)
        n_lin = sum(1 for l in w.layers if l.linear)
        self.proj = torch.zeros((max(1, n_lin), rows, c.proj_width), dtype=torch.bfloat16)
        self.moe = _MockMoEBuf(rows, c)
        self.logits = torch.zeros((rows, c.vocab), dtype=torch.bfloat16)


class _MockState:
    def __init__(
        self,
        w: _MockWeights,
        capacity: int,
        max_rows: int,
        loop_state: Optional[LoopPassState] = None,
    ) -> None:
        c = w.cfg
        self.capacity = capacity
        self.limit = capacity
        self.kv_dtype = "bf16"
        self.pos = 0
        self.pos_dev = torch.zeros((1,), dtype=torch.int32)
        self.ratio = c.index_ratio
        self.index_dim = c.index_dim
        lin = [l for l in w.layers if l.linear]
        att = [l for l in w.layers if not l.linear]
        self.lin_index = {l.index: i for i, l in enumerate(lin)}
        self.att_index = {l.index: i for i, l in enumerate(att)}
        self.conv = torch.zeros((len(lin), c.conv_kernel - 1, c.conv_dim), dtype=torch.bfloat16)
        self.rec = torch.zeros((2, len(lin), c.nv, c.dv, c.dk), dtype=torch.float32)
        self.cur = [0] * len(lin)
        self.kc = [SimpleKVCache(capacity, c.kv_heads, c.head_dim, "cpu", "bf16") for _ in att]
        self.ikc = [torch.zeros((capacity, c.index_dim), dtype=torch.bfloat16) for _ in att]
        self.pooled = [torch.zeros((-(-capacity // c.index_ratio), c.index_dim), dtype=torch.bfloat16) for _ in att]
        self.loop_state = loop_state


class _MockRunner:
    """SparkFold-faithful mock runner recording per-pass/layer calls, top_k, and caches."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.writeback_count: int = 0

    def embed(self, w: _MockWeights, ids: torch.Tensor, copies: int, out: torch.Tensor) -> torch.Tensor:
        e = w.embed_table[ids.long()]
        out.copy_(e.repeat(1, copies))
        return out

    def writeback(self, h: torch.Tensor, b: _MockBuffers, R: int, c: _MockSFConfig, pending: Any) -> None:
        self.writeback_count += 1
        mode, a, wts, inj = pending
        d = c.hidden
        if mode == 2:
            # Weighted sum across slots: [R, slots, D] * [R, slots, 1] -> [R, D]
            branch = (a[:R].float() * wts[:R].float().unsqueeze(-1)).sum(dim=1).to(torch.bfloat16).float()
        else:
            branch = a[:R].float()
        hv = h[:R].float().view(R, c.streams, d)
        inj_f = inj[:R].float().unsqueeze(-1)
        upd = (branch.unsqueeze(1) * inj_f).to(torch.bfloat16).float()
        h[:R].copy_((hv + upd).to(torch.bfloat16).reshape(R, c.streams * d))

    def _hc_readout(self, h_rows: torch.Tensor, read_w: torch.Tensor, inj_w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mixed = (h_rows.float() @ read_w.float().t()).to(torch.bfloat16)
        inj = (2.0 * torch.sigmoid((h_rows.float() @ inj_w.float().t()) / 4.0)).to(torch.bfloat16)
        return mixed, inj

    def layer_forward(
        self,
        layer: _MockLayerW,
        w: _MockWeights,
        segs: Sequence[Tuple[_MockState, int, int]],
        b: _MockBuffers,
        R: int,
        pending: Any,
        *,
        pass_idx: int = 0,
        top_k: Optional[int] = None,
        lora_bank: Optional[LayerLoRABank] = None,
        context: Optional[int] = None,
        cuts: Sequence[Any] = (),
    ) -> Any:
        c = w.cfg
        eff_k = c.top_k if top_k is None else int(top_k)
        self.calls.append(
            {
                "layer": layer.index,
                "linear": layer.linear,
                "pass_idx": pass_idx,
                "top_k": eff_k,
                "has_lora": lora_bank is not None,
            }
        )

        # Delayed writeback from previous layer's MoE
        if pending is not None:
            self.writeback(b.h, b, R, c, pending)

        mixed, inj_a = self._hc_readout(b.h[:R], layer.attn_read, layer.attn_inj)
        b.mixed[:R].copy_(mixed)
        b.inj_a[:R].copy_(inj_a)

        st = segs[0][0]
        if layer.linear:
            # Choose Pass-0 or isolated extra-pass GDN slot
            if pass_idx == 0:
                li = st.lin_index[layer.index]
                proj_dst = b.proj[li]
                rec_in = st.rec[st.cur[li], li]
                rec_out = st.rec[1 - st.cur[li], li]
            else:
                assert st.loop_state is not None
                slot = st.loop_state.gdn_slot(pass_idx, layer.index)
                proj_dst = slot.proj
                rec_in = slot.rec_in
                rec_out = slot.rec_out

            proj_dst[:R].copy_((b.mixed[:R].float() @ layer.gdn_proj.float().t()).to(torch.bfloat16))
            apply_lora_to_gdn_proj(b.mixed[:R], proj_dst, lora_bank, cfg=c)

            # Simple deterministic stateful GDN update
            qkv = proj_dst[:R, : c.conv_dim].float()
            z = proj_dst[:R, c.conv_dim : c.conv_dim + c.nv * c.dv].float()
            v_slice = qkv[:, 2 * c.nk * c.dk :]
            state_bias = rec_in.mean(dim=-1).reshape(1, c.nv * c.dv)
            gout = (torch.tanh(v_slice + state_bias) * torch.sigmoid(z)).to(torch.bfloat16)
            rec_out.copy_(rec_in * 0.9 + v_slice.mean(dim=0).view(c.nv, c.dv, 1) * 0.05)
            b.gout[:R].copy_(gout)
            b.branch[:R].copy_((b.gout[:R].float() @ layer.gdn_out.float().t()).to(torch.bfloat16))
            apply_lora_to_out(b.gout[:R], b.branch, lora_bank, is_linear=True)
        else:
            b.pa[:R].copy_((b.mixed[:R].float() @ layer.attn_proj.float().t()).to(torch.bfloat16))
            apply_lora_to_attn_proj(b.mixed[:R], b.pa, lora_bank, cfg=c)

            if pass_idx == 0:
                ai = st.att_index[layer.index]
                kc, ikc, pooled, read_only = st.kc[ai], st.ikc[ai], st.pooled[ai], False
            else:
                assert st.loop_state is not None
                kc, ikc, pooled, read_only = st.loop_state.qsa_slot(pass_idx, layer.index, base_state=st)

            q_dim = 2 * c.heads * c.head_dim
            k_dim = c.kv_heads * c.head_dim
            q_raw = b.pa[:R, :q_dim].float().view(R, c.heads, 2, c.head_dim)
            q_vec, q_gate = q_raw[:, :, 0, :], q_raw[:, :, 1, :]
            k_vec = b.pa[:R, q_dim : q_dim + k_dim].view(R, c.kv_heads, c.head_dim)
            v_vec = b.pa[:R, q_dim + k_dim : q_dim + 2 * k_dim].view(R, c.kv_heads, c.head_dim)

            with read_only_kv_guard(kc, ikc, pooled, st.pos, R, c.index_ratio) if read_only else _noop_ctx():
                kc.k[st.pos : st.pos + R].copy_(k_vec)
                kc.v[st.pos : st.pos + R].copy_(v_vec)
                k_all = kc.k[: st.pos + R].float()
                v_all = kc.v[: st.pos + R].float()
                # Simple causal average attention over stored KV
                kv_mean = v_all.mean(dim=0, keepdim=True)  # [1, kv_heads, hd]
                rep = c.heads // c.kv_heads
                kv_exp = kv_mean.repeat_interleave(rep, dim=1)  # [1, heads, hd]
                attn_o = (torch.tanh(q_vec * 0.2 + kv_exp * 0.2) * torch.sigmoid(q_gate)).reshape(
                    R, c.heads * c.head_dim
                )

            b.gated[:R].copy_(attn_o.to(torch.bfloat16))
            b.branch[:R].copy_((b.gated[:R].float() @ layer.attn_o.float().t()).to(torch.bfloat16))
            apply_lora_to_out(b.gated[:R], b.branch, lora_bank, is_linear=False)

        # Writeback attention/GDN branch and readout for MoE
        self.writeback(b.h, b, R, c, (1, b.branch[:R], None, b.inj_a))
        mixed_m, inj_m = self._hc_readout(b.h[:R], layer.mlp_read, layer.mlp_inj)
        b.mixed[:R].copy_(mixed_m)
        b.inj_m[:R].copy_(inj_m)

        # MoE router + LoRA + top-k + shared expert LoRA
        buf = b.moe
        buf.logits[:R].copy_(b.mixed[:R].float() @ layer.router.float().t())
        apply_lora_to_moe_router(b.mixed[:R], buf.logits, lora_bank, num_experts=c.experts)
        select_reduced_topk_rows(
            buf.logits[:R], buf.pick[:R], buf.wts[:R], top_k=eff_k, num_experts=c.experts
        )

        # Compute per-slot outputs
        buf.y[:R].zero_()
        x_f = b.mixed[:R].float()
        ew = layer.expert_w.float()
        for r in range(R):
            for s in range(eff_k + 1):
                eid = int(buf.pick[r, s].item())
                if 0 <= eid <= c.experts:
                    buf.y[r, s].copy_(torch.tanh(x_f[r] * ew[eid]))

        se_delta = compute_shared_expert_lora_delta(
            b.mixed[:R], lora_bank, out_dtype=buf.y.dtype
        )
        if se_delta is not None:
            buf.y[:R, eff_k].add_(se_delta)

        return (2, buf.y[:R], buf.wts[:R], b.inj_m)

    def finish(
        self,
        w: _MockWeights,
        mixer: torch.Tensor,
        b: _MockBuffers,
        R: int,
        pending: Any,
        *,
        logits: bool = True,
        ends: Sequence[int] = (),
    ) -> Optional[torch.Tensor]:
        b.streams[:R].copy_(b.h[:R])
        self.writeback(b.streams, b, R, w.cfg, pending)
        if not logits:
            return None
        mixed = (b.streams[:R].float() @ mixer.float().t()).to(torch.bfloat16)
        b.logits[:R].copy_((mixed.float() @ w.head.float().t()).to(torch.bfloat16))
        return b.logits[:R]


class _noop_ctx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _perturb_adapter(adapter: FlashLoopAdapter, scale: float = 0.08, seed: int = 77) -> None:
    """Set non-zero finite weights on every gate/mixer/LoRA so any accidental execution is detectable."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        adapter.mark_dirty()
        for name, p in adapter.named_parameters():
            if "weight" in name and "norm" in name:
                continue
            p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)
        adapter.eval()


def _make_tiny_geometry_cfg(gid: str, **overrides: Any) -> LoopConfig:
    spec = _HYBRID48_DOCKET[gid]
    return LoopConfig.make_tiny(
        num_hidden_layers=48,
        core_start=spec["core_start"],
        core_end=spec["core_end"],
        coda_lora_layers=spec["coda_lora_layers"],
        hidden_size=16,
        hc_count=4,
        full_attention_interval=4,
        entry_rank=8,
        mixer_rank=8,
        lora_rank=4,
        router_lora_rank=4,
        coda_lora_rank=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=8,
        num_experts_per_tok=3,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        vocab_size=64,
        **overrides,
    )


# =============================================================================
# Test 1: SparkFoldLoopRuntime.from_env() & T=1 Bit-Exact Bypass
# =============================================================================


def test_runtime_from_env_defaults_and_parsing(tmp_path: Path) -> None:
    # Default empty env -> disabled
    rt_default = SparkFoldLoopRuntime.from_env({})
    assert rt_default.enabled is False
    assert rt_default.num_passes == 1
    assert rt_default.is_active is False
    assert rt_default.effective_passes() == 1

    # Enabled=1 but default passes=1 -> still disabled (0-overhead bypass)
    rt_p1 = SparkFoldLoopRuntime.from_env({"TF_LOOP_ENABLED": "1"})
    assert rt_p1.enabled is True
    assert rt_p1.num_passes == 1
    assert rt_p1.is_active is False

    # Enabled=0 with passes=3 -> still disabled
    rt_off = SparkFoldLoopRuntime.from_env({"TF_LOOP_ENABLED": "0", "TF_LOOP_PASSES": "3"})
    assert rt_off.is_active is False

    # Full radical env parsing (with explicit 48L hybrid arch profile)
    rt_full = SparkFoldLoopRuntime.from_env(
        {
            "TF_LOOP_ENABLED": "1",
            "TF_LOOP_GEOMETRY": "G1",
            "TF_LOOP_PASSES": "3",
            "TF_LOOP_KV_MODE": "shared_prefix",
            "TF_LOOP_SPAN": "think_only",
            "TF_LOOP_K_LOOP": "6",
            "TF_LOOP_EXIT_TAU": "0.22",
            "TF_LOOP_CD_BETA": "0.15",
        },
        arch_profile=_HYBRID48_PROFILE,
    )
    assert rt_full.is_active is True
    assert rt_full.cfg.geometry_id == "G1"
    assert (rt_full.cfg.core_start, rt_full.cfg.core_end) == (16, 32)
    assert rt_full.cfg.num_passes == 3
    assert rt_full.cfg.kv_mode == "shared_prefix"
    assert rt_full.cfg.loop_span == "think_only"
    assert rt_full.cfg.k_loop == 6
    assert rt_full.cfg.exit_tau == pytest.approx(0.22)
    assert rt_full.cfg.loopcd_beta == pytest.approx(0.15)
    assert rt_full.effective_passes(in_think=True) == 3
    assert rt_full.effective_passes(in_think=False) == 1

    # Checkpoint loading via TF_LOOP_ADAPTER + lazy ensure_adapter("cpu")
    tiny_cfg = LoopConfig.make_tiny(num_passes=3)
    src_adapter = FlashLoopAdapter(tiny_cfg)
    _perturb_adapter(src_adapter, scale=0.1, seed=9)
    ckpt_path = save_adapter(src_adapter, tmp_path / "loop_ckpt.safetensors")

    rt_ckpt = SparkFoldLoopRuntime.from_env(
        {
            "TF_LOOP_ENABLED": "1",
            "TF_LOOP_PASSES": "3",
            "TF_LOOP_ADAPTER": str(ckpt_path),
        }
    )
    assert rt_ckpt.adapter is None  # strictly lazy
    loaded = rt_ckpt.ensure_adapter("cpu", dtype=torch.bfloat16)
    assert rt_ckpt.adapter is loaded
    assert torch.allclose(
        loaded.workspace_entry.g_state_base,  # type: ignore[union-attr]
        src_adapter.workspace_entry.g_state_base,  # type: ignore[union-attr]
    )


def test_t1_bypass_bit_identical_even_with_perturbed_adapter() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3, loopcd_beta=0.25)
    w = _MockWeights(cfg, seed=101)
    tokens = [3, 17, 29]
    R = len(tokens)

    # Stock single-pass reference (runtime=None)
    b_ref = _MockBuffers(w, rows=8)
    b_ref.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_ref = _MockState(w, capacity=32, max_rows=8)
    r_ref = _MockRunner()
    logits_ref = looped_compute(
        None,
        w,
        [(st_ref, 0, R)],
        b_ref,
        embed_fn=r_ref.embed,
        layer_fn=r_ref.layer_forward,
        writeback_fn=r_ref.writeback,
        finish_fn=r_ref.finish,
    )

    # Active runtime with heavily perturbed adapter forced to T=1
    perturbed = FlashLoopAdapter(cfg)
    _perturb_adapter(perturbed, scale=0.5, seed=202)
    rt = SparkFoldLoopRuntime(cfg, adapter=perturbed, enabled=True)

    b_t1 = _MockBuffers(w, rows=8)
    b_t1.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_t1 = _MockState(w, capacity=32, max_rows=8)
    r_t1 = _MockRunner()
    logits_t1, stats_t1 = looped_compute(
        rt,
        w,
        [(st_t1, 0, R)],
        b_t1,
        num_passes=1,
        embed_fn=r_t1.embed,
        layer_fn=r_t1.layer_forward,
        writeback_fn=r_t1.writeback,
        finish_fn=r_t1.finish,
        return_stats=True,
    )

    assert stats_t1.bypassed is True
    assert stats_t1.passes_run == 1
    assert all(not call["has_lora"] for call in r_t1.calls)
    assert len(r_t1.calls) == cfg.num_hidden_layers
    assert float((logits_t1.float() - logits_ref.float()).abs().max().item()) == 0.0
    assert torch.equal(logits_t1, logits_ref)

    # Disabled runtime with num_passes=3 also takes 0-overhead bypass and never constructs adapter
    rt_dis = SparkFoldLoopRuntime(cfg, enabled=False)
    b_dis = _MockBuffers(w, rows=8)
    b_dis.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_dis = _MockState(w, capacity=32, max_rows=8)
    r_dis = _MockRunner()
    logits_dis = looped_compute(
        rt_dis,
        w,
        [(st_dis, 0, R)],
        b_dis,
        embed_fn=r_dis.embed,
        layer_fn=r_dis.layer_forward,
        writeback_fn=r_dis.writeback,
        finish_fn=r_dis.finish,
    )
    assert rt_dis.adapter is None
    assert float((logits_dis.float() - logits_ref.float()).abs().max().item()) == 0.0


# =============================================================================
# Test 2: Zero-Init T=2, 3, 4 Bit-Identity Across G0..G3
# =============================================================================


_GEO_BASELINE_CACHE: Dict[int, Tuple[_MockWeights, torch.Tensor]] = {}


@pytest.mark.parametrize("geometry", ("G0", "G1", "G2", "G3"))
@pytest.mark.parametrize("num_passes", (2, 3, 4))
def test_zero_init_bit_identical_across_geometries(geometry: str, num_passes: int) -> None:
    cfg = _make_tiny_geometry_cfg(geometry, num_passes=num_passes, kv_mode="full_pass")
    assert cfg.geometry_id == geometry
    tokens = [5, 19]
    R = len(tokens)

    cached = _GEO_BASELINE_CACHE.get(num_passes)
    if cached is None:
        w = _MockWeights(cfg, seed=17 + num_passes)
        # T=1 baseline (independent of geometry_id since T=1 runs layers 0..47 verbatim)
        b1 = _MockBuffers(w, rows=4)
        b1.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
        st1 = _MockState(w, capacity=16, max_rows=4)
        r1 = _MockRunner()
        logits_t1 = looped_compute(
            None,
            w,
            [(st1, 0, R)],
            b1,
            embed_fn=r1.embed,
            layer_fn=r1.layer_forward,
            writeback_fn=r1.writeback,
            finish_fn=r1.finish,
        ).clone()
        _GEO_BASELINE_CACHE[num_passes] = (w, logits_t1)
    else:
        w, logits_t1 = cached

    # Zero-init T=2/3/4
    rt = SparkFoldLoopRuntime(cfg, enabled=True)
    lps = LoopPassState(cfg, capacity=16, max_rows=4, num_passes=num_passes, index_dim=w.cfg.index_dim)
    b_t = _MockBuffers(w, rows=4)
    b_t.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_t = _MockState(w, capacity=16, max_rows=4, loop_state=lps)
    r_t = _MockRunner()
    logits_t, stats_t = looped_compute(
        rt,
        w,
        [(st_t, 0, R)],
        b_t,
        loop_state=lps,
        embed_fn=r_t.embed,
        layer_fn=r_t.layer_forward,
        writeback_fn=r_t.writeback,
        finish_fn=r_t.finish,
        return_stats=True,
    )

    assert stats_t.bypassed is False
    assert stats_t.passes_run == num_passes
    expected_layer_calls = cfg.prelude_len + num_passes * cfg.core_len + cfg.coda_len
    assert len(r_t.calls) == expected_layer_calls
    max_abs = float((logits_t.float() - logits_t1.float()).abs().max().item())
    assert max_abs == 0.0
    assert torch.equal(logits_t, logits_t1)


def test_perturbed_adapter_changes_output_when_active() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3)
    w = _MockWeights(cfg, seed=55)
    tokens = [2, 9]
    R = len(tokens)

    rt_zero = SparkFoldLoopRuntime(cfg, enabled=True)
    lps0 = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b0 = _MockBuffers(w, rows=4)
    b0.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st0 = _MockState(w, capacity=16, max_rows=4, loop_state=lps0)
    r0 = _MockRunner()
    out_zero = looped_compute(
        rt_zero,
        w,
        [(st0, 0, R)],
        b0,
        loop_state=lps0,
        embed_fn=r0.embed,
        layer_fn=r0.layer_forward,
        writeback_fn=r0.writeback,
        finish_fn=r0.finish,
    )

    adapter = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter, scale=0.06, seed=66)
    rt_pert = SparkFoldLoopRuntime(cfg, adapter=adapter, enabled=True)
    lps1 = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b1 = _MockBuffers(w, rows=4)
    b1.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st1 = _MockState(w, capacity=16, max_rows=4, loop_state=lps1)
    r1 = _MockRunner()
    out_pert = looped_compute(
        rt_pert,
        w,
        [(st1, 0, R)],
        b1,
        loop_state=lps1,
        embed_fn=r1.embed,
        layer_fn=r1.layer_forward,
        writeback_fn=r1.writeback,
        finish_fn=r1.finish,
    )
    assert bool(torch.isfinite(out_pert).all().item())
    assert float((out_pert.float() - out_zero.float()).abs().max().item()) > 0.0


# =============================================================================
# Test 3: R1 (shared_prefix + think_only)
# =============================================================================


def test_r1_shared_prefix_zero_extra_qsa_and_tiny_footprint() -> None:
    # Full 48L hybrid HC-4 G0 config at 128K context (allocates metadata/tiny capacity on CPU)
    cfg_full = LoopConfig.from_preset("G0", arch_profile=_HYBRID48_PROFILE, num_passes=3, kv_mode="full_pass")
    cfg_r1 = LoopConfig.from_preset("G0", "R1", arch_profile=_HYBRID48_PROFILE, num_passes=3)

    # Use tiny initial capacity=16 so CPU memory stays tiny, then query extra_cache_bytes(131072)
    lps_full = LoopPassState(cfg_full, capacity=16, max_rows=4, kv_factory=SimpleKVCache)
    lps_r1 = LoopPassState(cfg_r1, capacity=16, max_rows=4, kv_factory=SimpleKVCache)

    assert len(lps_full.kc) == (3 - 1) * 3  # 6 extra QSA caches for G0 T=3
    assert len(lps_r1.kc) == 0
    assert len(lps_r1.ikc) == 0
    assert len(lps_r1.pooled) == 0

    bytes_full_128k = lps_full.extra_cache_bytes(131072)
    bytes_r1_128k = lps_r1.extra_cache_bytes(131072)
    think_meta_2k = lps_r1.think_span_kv_bytes(2048)

    # Full-pass G0 T=3 @ 128K is ~1.73 GiB; R1 is 0 bytes allocated & < 50 MiB think-span cap
    assert bytes_full_128k > 1_500_000_000
    assert bytes_r1_128k == 0
    assert think_meta_2k < 50 * 1024 * 1024
    assert lps_r1.resize(64) == 0  # resizing context adds 0 extra QSA bytes under shared_prefix!


def test_r1_read_only_pass0_kv_and_think_only_visible_bypass() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3, kv_mode="shared_prefix", loop_span="think_only")
    w = _MockWeights(cfg, seed=303)
    adapter = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter, scale=0.06, seed=404)
    rt = SparkFoldLoopRuntime(cfg, adapter=adapter, enabled=True)

    tokens = [4, 11]
    R = len(tokens)

    # Reference stock T=1
    b_ref = _MockBuffers(w, rows=4)
    b_ref.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_ref = _MockState(w, capacity=16, max_rows=4)
    r_ref = _MockRunner()
    out_ref = looped_compute(
        None,
        w,
        [(st_ref, 0, R)],
        b_ref,
        embed_fn=r_ref.embed,
        layer_fn=r_ref.layer_forward,
        writeback_fn=r_ref.writeback,
        finish_fn=r_ref.finish,
    )

    # Visible token (in_think=False) -> exact T=1 bypass even with perturbed adapter!
    lps_vis = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b_vis = _MockBuffers(w, rows=4)
    b_vis.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_vis = _MockState(w, capacity=16, max_rows=4, loop_state=lps_vis)
    r_vis = _MockRunner()
    out_vis, stats_vis = looped_compute(
        rt,
        w,
        [(st_vis, 0, R)],
        b_vis,
        in_think=False,
        loop_state=lps_vis,
        embed_fn=r_vis.embed,
        layer_fn=r_vis.layer_forward,
        writeback_fn=r_vis.writeback,
        finish_fn=r_vis.finish,
        return_stats=True,
    )
    assert stats_vis.bypassed is True
    assert stats_vis.passes_run == 1
    assert float((out_vis.float() - out_ref.float()).abs().max().item()) == 0.0

    # Thinking token (in_think=True) -> runs all 3 passes, AND Pass-0's QSA KV is preserved read-only!
    lps_thk = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b_thk = _MockBuffers(w, rows=4)
    b_thk.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_thk = _MockState(w, capacity=16, max_rows=4, loop_state=lps_thk)
    r_thk = _MockRunner()

    # Check qsa_slot returns Pass-0 cache with read_only=True
    qsa_lid = lps_thk.core_qsa_layers[0]
    kc_p1, ikc_p1, pooled_p1, ro_p1 = lps_thk.qsa_slot(1, qsa_lid, base_state=st_thk)
    assert ro_p1 is True
    assert kc_p1 is st_thk.kc[st_thk.att_index[qsa_lid]]
    assert ikc_p1 is st_thk.ikc[st_thk.att_index[qsa_lid]]
    assert pooled_p1 is st_thk.pooled[st_thk.att_index[qsa_lid]]

    out_thk, stats_thk = looped_compute(
        rt,
        w,
        [(st_thk, 0, R)],
        b_thk,
        in_think=True,
        loop_state=lps_thk,
        embed_fn=r_thk.embed,
        layer_fn=r_thk.layer_forward,
        writeback_fn=r_thk.writeback,
        finish_fn=r_thk.finish,
        return_stats=True,
    )
    assert stats_thk.bypassed is False
    assert stats_thk.passes_run == 3
    assert float((out_thk.float() - out_ref.float()).abs().max().item()) > 0.0

    # Pass-0's committed core QSA KV cache must match st_ref's Pass-0 KV bit-for-bit!
    ai = st_thk.att_index[qsa_lid]
    assert torch.equal(st_thk.kc[ai].k[:R], st_ref.kc[ai].k[:R])
    assert torch.equal(st_thk.kc[ai].v[:R], st_ref.kc[ai].v[:R])

    # ThinkSpanTracker sanity
    tracker = ThinkSpanTracker.from_prompt_ids(
        [1, 2, TEST_OPEN_ID, TEST_NEWLINE_ID], token_profile=TEST_PROFILE
    )
    assert tracker.in_think is True
    assert tracker.note_tokens([10, 11]) is True
    assert tracker.note_tokens([TEST_CLOSE_ID, 20]) is False


# =============================================================================
# Test 4: R2 (k_loop = 4, 6)
# =============================================================================


@pytest.mark.parametrize("k_loop", (4, 6))
def test_r2_reduced_expert_passes_and_pass0_full_topk(k_loop: int) -> None:
    cfg = LoopConfig.make_tiny(
        num_passes=3,
        num_experts=16,
        num_experts_per_tok=10,
        k_loop=k_loop,
    )
    w = _MockWeights(cfg, seed=505)
    rt = SparkFoldLoopRuntime(cfg, enabled=True)
    lps = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    tokens = [7, 13]
    R = len(tokens)
    b = _MockBuffers(w, rows=4)
    b.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st = _MockState(w, capacity=16, max_rows=4, loop_state=lps)
    runner = _MockRunner()

    _, stats = looped_compute(
        rt,
        w,
        [(st, 0, R)],
        b,
        loop_state=lps,
        embed_fn=runner.embed,
        layer_fn=runner.layer_forward,
        writeback_fn=runner.writeback,
        finish_fn=runner.finish,
        return_stats=True,
    )

    assert stats.top_k_per_pass == [10, k_loop, k_loop]
    for call in runner.calls:
        if call["pass_idx"] == 0:
            assert call["top_k"] == 10
        else:
            assert call["top_k"] == k_loop

    # Verify T=1 always receives top_k=10 even with k_loop configured
    runner_t1 = _MockRunner()
    _, stats_t1 = looped_compute(
        rt,
        w,
        [(st, 0, R)],
        b,
        num_passes=1,
        embed_fn=runner_t1.embed,
        layer_fn=runner_t1.layer_forward,
        writeback_fn=runner_t1.writeback,
        finish_fn=runner_t1.finish,
        return_stats=True,
    )
    assert stats_t1.top_k_per_pass == [10]
    assert all(call["top_k"] == 10 for call in runner_t1.calls)


def test_select_reduced_topk_rows_padding_and_shared_slot() -> None:
    R, E, full_k, k_loop = 3, 16, 10, 4
    slots = full_k + 1
    logits = torch.randn((R, E + 1), dtype=torch.float32)
    pick = torch.full((R, slots), -1, dtype=torch.int32)
    wts = torch.full((R, slots), -1.0, dtype=torch.float32)

    select_reduced_topk_rows(logits, pick, wts, top_k=k_loop, num_experts=E)

    # First k_loop slots: valid routed experts with softmax weights summing to ~1
    assert bool(((pick[:, :k_loop] >= 0) & (pick[:, :k_loop] < E)).all().item())
    assert torch.allclose(wts[:, :k_loop].sum(dim=-1), torch.ones(R), atol=1e-2)
    # Slot k_loop: shared expert E with sigmoid(shared_gate)
    assert bool((pick[:, k_loop] == E).all().item())
    expected_sgw = torch.sigmoid(logits[:, E].to(torch.bfloat16).float()).to(torch.bfloat16).float()
    assert torch.equal(wts[:, k_loop], expected_sgw)
    # Trailing slots k_loop+1..slots-1: skip_id = E + 1 and weight 0.0
    assert bool((pick[:, k_loop + 1 :] == E + 1).all().item())
    assert bool((wts[:, k_loop + 1 :] == 0.0).all().item())


# =============================================================================
# Test 5: R3 (Adaptive Convergence Early-Exit + LoopCD-Hidden)
# =============================================================================


def test_r3_early_exit_skips_pass2_on_convergence_and_runs_on_divergence() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3, exit_tau=0.25, exit_min_passes=2)
    w = _MockWeights(cfg, seed=707)
    tokens = [1, 8]
    R = len(tokens)

    # 1. Zero-init -> pass 1 converges identically to pass 0 (sr_clean == 0 < tau) -> halts at 2 passes!
    rt_conv = SparkFoldLoopRuntime(cfg, enabled=True)
    lps_conv = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b_conv = _MockBuffers(w, rows=4)
    b_conv.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_conv = _MockState(w, capacity=16, max_rows=4, loop_state=lps_conv)
    r_conv = _MockRunner()
    _, stats_conv = looped_compute(
        rt_conv,
        w,
        [(st_conv, 0, R)],
        b_conv,
        loop_state=lps_conv,
        early_exit_state=EarlyExitState(),
        embed_fn=r_conv.embed,
        layer_fn=r_conv.layer_forward,
        writeback_fn=r_conv.writeback,
        finish_fn=r_conv.finish,
        return_stats=True,
    )
    assert stats_conv.passes_run == 2
    assert len(stats_conv.early_exit_decisions) == 1
    assert stats_conv.early_exit_decisions[0].should_halt is True
    assert all(call["pass_idx"] != 2 for call in r_conv.calls)

    # 2. Perturbed adapter -> large step ratio > tau -> does NOT halt, runs pass 2!
    adapter_div = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter_div, scale=0.12, seed=808)
    rt_div = SparkFoldLoopRuntime(cfg, adapter=adapter_div, enabled=True)
    lps_div = LoopPassState(cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
    b_div = _MockBuffers(w, rows=4)
    b_div.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
    st_div = _MockState(w, capacity=16, max_rows=4, loop_state=lps_div)
    r_div = _MockRunner()
    _, stats_div = looped_compute(
        rt_div,
        w,
        [(st_div, 0, R)],
        b_div,
        loop_state=lps_div,
        early_exit_state=EarlyExitState(),
        embed_fn=r_div.embed,
        layer_fn=r_div.layer_forward,
        writeback_fn=r_div.writeback,
        finish_fn=r_div.finish,
        return_stats=True,
    )
    assert stats_div.passes_run == 3
    assert any(call["pass_idx"] == 2 for call in r_div.calls)


def test_r3_loopcd_runs_only_inside_think() -> None:
    cfg_no_cd = LoopConfig.make_tiny(num_passes=3, loopcd_beta=0.0, loop_span="all")
    cfg_cd = LoopConfig.make_tiny(num_passes=3, loopcd_beta=0.35, loop_span="all", loopcd_thinking_only=True)
    w = _MockWeights(cfg_cd, seed=909)
    tokens = [6, 15]
    R = len(tokens)

    base_adapter = FlashLoopAdapter(cfg_no_cd)
    _perturb_adapter(base_adapter, scale=0.06, seed=910)
    cd_adapter = FlashLoopAdapter(cfg_cd)
    cd_adapter.load_state_dict(base_adapter.state_dict())
    # Deliberately leave cd_adapter in train() mode to verify ensure_adapter() enforces eval()!
    cd_adapter.train()

    def _run(rt: SparkFoldLoopRuntime, in_think: bool) -> Tuple[torch.Tensor, Any]:
        lps = LoopPassState(rt.cfg, capacity=16, max_rows=4, index_dim=w.cfg.index_dim)
        b = _MockBuffers(w, rows=4)
        b.ids[:R] = torch.tensor(tokens, dtype=torch.int32)
        st = _MockState(w, capacity=16, max_rows=4, loop_state=lps)
        r = _MockRunner()
        return looped_compute(
            rt,
            w,
            [(st, 0, R)],
            b,
            in_think=in_think,
            loop_state=lps,
            embed_fn=r.embed,
            layer_fn=r.layer_forward,
            writeback_fn=r.writeback,
            finish_fn=r.finish,
            return_stats=True,
        )

    out_nocd, _ = _run(SparkFoldLoopRuntime(cfg_no_cd, adapter=base_adapter, enabled=True), True)
    out_cd_think, stats_think = _run(SparkFoldLoopRuntime(cfg_cd, adapter=cd_adapter, enabled=True), True)
    out_cd_vis, stats_vis = _run(SparkFoldLoopRuntime(cfg_cd, adapter=cd_adapter, enabled=True), False)

    # Inside <think>: LoopCD applied and changes logits
    assert stats_think.loopcd_info["applied"] is True
    assert float((out_cd_think.float() - out_nocd.float()).abs().max().item()) > 0.0

    # Outside <think>: LoopCD gated off -> bit-exact match to loopcd_beta=0.0!
    assert stats_vis.loopcd_info["applied"] is False
    assert stats_vis.loopcd_info["thinking_gated"] is True
    assert float((out_cd_vis.float() - out_nocd.float()).abs().max().item()) == 0.0


# =============================================================================
# Test 6: All Additive LoRA Slice Helpers
# =============================================================================


def test_lora_slice_helpers_exact_and_noops() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3)
    adapter = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter, scale=0.3, seed=111)
    adapter.set_core_lora_state(active=True, p_idx=0, rem_idx=1)

    R = 3
    x = torch.randn((R, cfg.hidden_size), dtype=torch.bfloat16)

    # 1. GDN b.proj slices
    gdn_step = next(i for i, lid in enumerate(range(cfg.core_start, cfg.core_end)) if cfg.layer_is_linear(lid))
    gdn_bank: LayerLoRABank = adapter.core_steps[gdn_step].layer  # type: ignore[assignment]
    qkv_d = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + (
        cfg.linear_num_value_heads * cfg.linear_value_head_dim
    )
    z_d = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    b_d = cfg.linear_num_value_heads
    a_d = cfg.linear_num_value_heads
    proj_orig = torch.randn((R + 2, qkv_d + z_d + b_d + a_d), dtype=torch.bfloat16)

    # No-op checks
    proj_noop = proj_orig.clone()
    assert apply_lora_to_gdn_proj(x, proj_noop, None, cfg=cfg) is False
    assert apply_lora_to_gdn_proj(x, proj_noop, gdn_bank, cfg=cfg, active=False) is False
    assert torch.equal(proj_noop, proj_orig)

    # Exact slice check
    proj_got = proj_orig.clone()
    assert apply_lora_to_gdn_proj(x, proj_got, gdn_bank, cfg=cfg) is True
    proj_exp = proj_orig.clone()
    proj_exp[:R, 0:qkv_d] += gdn_bank.delta("linear_attn.in_proj_qkv", x, out_dtype=torch.bfloat16)
    proj_exp[:R, qkv_d : qkv_d + z_d] += gdn_bank.delta("linear_attn.in_proj_z", x, out_dtype=torch.bfloat16)
    proj_exp[:R, qkv_d + z_d : qkv_d + z_d + b_d] += gdn_bank.delta(
        "linear_attn.in_proj_b", x, out_dtype=torch.bfloat16
    )
    proj_exp[:R, qkv_d + z_d + b_d :] += gdn_bank.delta("linear_attn.in_proj_a", x, out_dtype=torch.bfloat16)
    assert torch.equal(proj_got, proj_exp)
    assert torch.equal(proj_got[R:], proj_orig[R:])  # trailing rows untouched

    # 2. QSA b.pa slices — MUST leave trailing indexer columns bit-identical!
    qsa_step = next(i for i, lid in enumerate(range(cfg.core_start, cfg.core_end)) if not cfg.layer_is_linear(lid))
    qsa_bank: LayerLoRABank = adapter.core_steps[qsa_step].layer  # type: ignore[assignment]
    q_d = 2 * cfg.num_attention_heads * cfg.head_dim
    k_d = cfg.num_key_value_heads * cfg.head_dim
    v_d = cfg.num_key_value_heads * cfg.head_dim
    indexer_d = 3 * 16
    pa_orig = torch.randn((R + 1, q_d + k_d + v_d + indexer_d), dtype=torch.bfloat16)

    pa_noop = pa_orig.clone()
    assert apply_lora_to_attn_proj(x, pa_noop, None, cfg=cfg) is False
    assert apply_lora_to_attn_proj(x, pa_noop, qsa_bank, cfg=cfg, active=False) is False
    assert torch.equal(pa_noop, pa_orig)

    pa_got = pa_orig.clone()
    assert apply_lora_to_attn_proj(x, pa_got, qsa_bank, cfg=cfg) is True
    pa_exp = pa_orig.clone()
    pa_exp[:R, 0:q_d] += qsa_bank.delta("self_attn.q_proj", x, out_dtype=torch.bfloat16)
    pa_exp[:R, q_d : q_d + k_d] += qsa_bank.delta("self_attn.k_proj", x, out_dtype=torch.bfloat16)
    pa_exp[:R, q_d + k_d : q_d + k_d + v_d] += qsa_bank.delta("self_attn.v_proj", x, out_dtype=torch.bfloat16)
    assert torch.equal(pa_got, pa_exp)
    # Trailing indexer columns strictly untouched!
    assert torch.equal(pa_got[:, q_d + k_d + v_d :], pa_orig[:, q_d + k_d + v_d :])

    # 3. out_proj (GDN) & o_proj (QSA) — 2D and 3D split-K branches
    x_gout = torch.randn((R, z_d), dtype=torch.bfloat16)
    br_orig = torch.randn((R + 1, cfg.hidden_size), dtype=torch.bfloat16)
    br_got = br_orig.clone()
    assert apply_lora_to_out(x_gout, br_got, gdn_bank, is_linear=True, active=False) is False
    assert torch.equal(br_got, br_orig)
    assert apply_lora_to_out(x_gout, br_got, gdn_bank, is_linear=True) is True
    assert torch.equal(
        br_got[:R], br_orig[:R] + gdn_bank.delta("linear_attn.out_proj", x_gout, out_dtype=torch.bfloat16)
    )

    x_gated = torch.randn((R, cfg.num_attention_heads * cfg.head_dim), dtype=torch.bfloat16)
    br3_orig = torch.randn((2, R, cfg.hidden_size), dtype=torch.float32)
    br3_got = br3_orig.clone()
    assert apply_lora_to_out(x_gated, br3_got, qsa_bank, is_linear=False) is True
    assert torch.equal(
        br3_got[0], br3_orig[0] + qsa_bank.delta("self_attn.o_proj", x_gated, out_dtype=torch.float32)
    )
    assert torch.equal(br3_got[1], br3_orig[1])

    # 4. MoE router mlp.gate — MUST leave trailing shared_expert_gate column untouched!
    logits_orig = torch.randn((R + 1, cfg.num_experts + 1), dtype=torch.float32)
    logits_noop = logits_orig.clone()
    assert apply_lora_to_moe_router(x, logits_noop, None, num_experts=cfg.num_experts) is False
    assert apply_lora_to_moe_router(x, logits_noop, gdn_bank, num_experts=cfg.num_experts, active=False) is False
    assert torch.equal(logits_noop, logits_orig)

    logits_got = logits_orig.clone()
    assert apply_lora_to_moe_router(x, logits_got, gdn_bank, num_experts=cfg.num_experts) is True
    exp_d = gdn_bank.delta("mlp.gate", x, out_dtype=torch.float32)
    assert torch.equal(logits_got[:R, : cfg.num_experts], logits_orig[:R, : cfg.num_experts] + exp_d)
    assert torch.equal(logits_got[:, cfg.num_experts :], logits_orig[:, cfg.num_experts :])

    # 5. Shared expert standalone low-rank branch
    assert compute_shared_expert_lora_delta(x, None) is None
    assert compute_shared_expert_lora_delta(x, gdn_bank, active=False) is None

    se_delta = compute_shared_expert_lora_delta(x, gdn_bank, out_dtype=torch.float32)
    assert se_delta is not None
    dg = gdn_bank.delta("mlp.shared_expert.gate_proj", x, out_dtype=x.dtype)
    du = gdn_bank.delta("mlp.shared_expert.up_proj", x, out_dtype=x.dtype)
    h_mid = (F.silu(dg.float()) * du.float()).to(x.dtype)
    exp_se = gdn_bank.delta("mlp.shared_expert.down_proj", h_mid, out_dtype=torch.float32)
    assert torch.equal(se_delta, exp_se)

    # With shared_gate_weight scaling
    sgw = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float32)
    se_gated = compute_shared_expert_lora_delta(
        x, gdn_bank, shared_gate_weight=sgw, out_dtype=torch.float32
    )
    assert se_gated is not None
    assert torch.allclose(se_gated, exp_se * sgw.unsqueeze(-1), atol=1e-6)


# =============================================================================
# Test 7: LoopPassState commit (speculative rollback), resize, reset, snapshot/restore
# =============================================================================


def test_loop_pass_state_commit_rollback_resize_reset_snapshot() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3, kv_mode="full_pass")
    lps = LoopPassState(
        cfg,
        capacity=16,
        max_rows=6,
        limit=64,
        kv_factory=SimpleKVCache,
    )
    assert lps.n_extra_gdn == 2 * 3  # 2 extra passes * 3 core GDN layers
    assert lps.n_extra_qsa == 2 * 1  # 2 extra passes * 1 core QSA layer

    # Populate proj and scratch for a speculative window of R=4 rows
    R = 4
    lps.proj[:, :R, : lps.conv_dim] = (
        torch.arange(R, dtype=torch.bfloat16).view(1, R, 1).expand(lps.n_extra_gdn, R, lps.conv_dim) + 1.0
    )
    lps.rec[0].fill_(2.0)
    lps.rec[1].fill_(99.0)  # post-4-row speculative state that must be replaced on rollback!
    for si in range(lps.n_extra_gdn):
        lps.scratch[si].g.fill_(float(si + 1))

    # 1. Speculative rollback (keep=2 < R=4) MUST invoke replay_fn for every slot!
    replay_calls: List[Tuple[int, int]] = []

    def mock_replay(rec_in: torch.Tensor, scratch: Any, keep: int, rec_out: torch.Tensor) -> None:
        slot_tag = int(scratch.g[0, 0].item())
        replay_calls.append((slot_tag, keep))
        rec_out.copy_(rec_in + float(keep) * 0.5 + slot_tag)

    lps.commit(R, keep=2, replay_fn=mock_replay, shift_fn=shift_windows_torch, prefill=False)
    assert len(replay_calls) == lps.n_extra_gdn
    assert all(k == 2 for _, k in replay_calls)
    assert lps.pos == 2
    assert lps.cur == [1] * lps.n_extra_gdn
    for si in range(lps.n_extra_gdn):
        # Active buffer is now cur=1 containing replayed value (2.0 + 1.0 + (si + 1))
        expected_val = 3.0 + float(si + 1)
        assert torch.allclose(lps.rec[1, si], torch.full_like(lps.rec[1, si], expected_val))
    # Conv window (taps=3) had [0, 0, 0], shifted by keep=2 rows [1, 2] -> [0, 1, 2] (rows 3, 4 dropped!)
    assert torch.equal(lps.conv[0, 0], torch.zeros(lps.conv_dim, dtype=torch.bfloat16))
    assert torch.equal(lps.conv[0, 1], torch.ones(lps.conv_dim, dtype=torch.bfloat16))
    assert torch.equal(lps.conv[0, 2], torch.full((lps.conv_dim,), 2.0, dtype=torch.bfloat16))

    # 2. Full accept (keep == R) must NOT call replay_fn, and partial passes_run commits only ran passes!
    replay_calls.clear()
    lps.note_forward_passes(2, in_think=True)  # early-exit halted after pass 1 (pass 2 skipped)
    lps.commit(R=2, keep=2, replay_fn=mock_replay, shift_fn=shift_windows_torch, prefill=False)
    assert len(replay_calls) == 0
    assert lps.pos == 4
    assert lps.think_span_len == 2
    # Pass 1 slots (0..2) flipped to 0; Pass 2 slots (3..5) remained 1!
    assert lps.cur == [0, 0, 0, 1, 1, 1]

    # 3. Snapshot & restore (even with divergent cur across passes!)
    snap = lps.snapshot()
    saved_active_recs = torch.stack([lps.rec[lps.cur[i], i] for i in range(lps.n_extra_gdn)], dim=0).clone()
    saved_conv = lps.conv.clone()

    # Populate committed QSA cache rows 0..3 and test ensure/resize preservation
    for qi in range(lps.n_extra_qsa):
        lps.kc[qi].k[:4].fill_(7.0)
        lps.ikc[qi][:4].fill_(3.0)
    added = lps.ensure(24, step=16)
    assert lps.capacity == 32
    assert added > 0
    assert lps.version == 1
    for qi in range(lps.n_extra_qsa):
        assert torch.equal(lps.kc[qi].k[:4], torch.full_like(lps.kc[qi].k[:4], 7.0))
        assert torch.equal(lps.ikc[qi][:4], torch.full_like(lps.ikc[qi][:4], 3.0))

    with pytest.raises(ValueError):
        lps.resize(2)  # cannot shrink below pos=4
    with pytest.raises(ValueError):
        lps.ensure(128)  # exceeds limit=64

    # Prefill commit rejects keep < R, accepts keep == R
    with pytest.raises(ValueError):
        lps.commit(4, 2, prefill=True)
    lps.commit(4, 4, prefill=True)
    assert lps.pos == 8

    # Mutate & restore from snapshot
    lps.rec.zero_()
    lps.conv.zero_()
    lps.restore(snap)
    assert lps.pos == 4
    assert lps.think_span_len == 2
    assert lps.cur == [0] * lps.n_extra_gdn
    assert torch.equal(lps.rec[0], saved_active_recs)
    assert torch.equal(lps.conv, saved_conv)

    # 4. Reset zeroes tensors in-place without changing buffer addresses (CUDA-graph safe)
    conv_ptr = lps.conv.data_ptr()
    rec_ptr = lps.rec.data_ptr()
    proj_ptr = lps.proj.data_ptr()
    lps.reset()
    assert lps.conv.data_ptr() == conv_ptr
    assert lps.rec.data_ptr() == rec_ptr
    assert lps.proj.data_ptr() == proj_ptr
    assert lps.pos == 0
    assert lps.think_span_len == 0
    assert lps.cur == [0] * lps.n_extra_gdn
    assert float(lps.rec.abs().max().item()) == 0.0
    assert float(lps.conv.abs().max().item()) == 0.0


# =============================================================================
# Test 8: SparkFoldThinkGuardHook (disabled no-op + active sample/verify/soft-bias)
# =============================================================================


def _mini_vocab() -> Dict[str, int]:
    return {
        "hello": 20,
        "world": 21,
        "Ċ": TEST_NEWLINE_ID,
        "```": 300,
        "`": 301,
        '"': 302,
        "<think>": TEST_OPEN_ID,
        "</think>": TEST_CLOSE_ID,
        "<|im_end|>": TEST_IM_END_ID,
        "<|endoftext|>": TEST_EOT_ID,
    }


def test_think_guard_hook_disabled_is_strict_noop() -> None:
    vocab = _mini_vocab()
    hook = SparkFoldThinkGuardHook.from_env(vocab=vocab, env={})
    assert hook.enabled is False

    hook.begin_request([20, TEST_OPEN_ID], max_new_tokens=1024)
    logits = torch.zeros((1, TEST_CLOSE_ID + 10), dtype=torch.float32)
    orig = logits.clone()
    assert hook.mask_sample_logits(logits, prev_ids=[20]) is False
    assert torch.equal(logits, orig)

    v_logits = torch.zeros((3, TEST_CLOSE_ID + 10), dtype=torch.float32)
    v_orig = v_logits.clone()
    assert hook.mask_verify_logits(v_logits, [20, TEST_NEWLINE_ID], prev_ids=[20]) is False
    assert torch.equal(v_logits, v_orig)

    act = hook.on_commit([TEST_IM_END_ID])
    assert act.tokens == [TEST_IM_END_ID]
    assert act.event is None


def test_think_guard_hook_active_masking_verify_parity_and_soft_bias() -> None:
    vocab = _mini_vocab()
    hook = SparkFoldThinkGuardHook.from_env(
        vocab=vocab,
        env={"TF_THINK_GUARD": "1", "TF_THINK_SOFT_BIAS": "6.0"},
    )
    assert hook.enabled is True
    assert hook.cfg.soft_bias_max == pytest.approx(6.0)

    V = TEST_CLOSE_ID + 10
    # Start inside <think>, mid-line (after "hello"=20)
    sess = hook.begin_request([TEST_OPEN_ID, 20], max_new_tokens=512)
    # Advance think_tokens into the soft-bias ramp window (t_start = 0.25 * 512 = 128)
    sess.guard_state.think_tokens = 200
    assert hook.in_think(sess) is True

    # 1. Sample mid-line: </think> MUST be -inf even though soft bias > 0; EOS MUST be -inf
    logits_mid = torch.zeros((1, V), dtype=torch.float32)
    assert hook.mask_sample_logits(logits_mid, session=sess, prev_ids=[20]) is True
    assert torch.isneginf(logits_mid[0, TEST_CLOSE_ID])
    assert torch.isneginf(logits_mid[0, TEST_IM_END_ID])
    assert torch.isneginf(logits_mid[0, TEST_EOT_ID])

    # 2. Sample right after newline (legal close boundary): </think> gets positive soft bias, NOT -inf!
    logits_nl = torch.zeros((1, V), dtype=torch.float32)
    assert hook.mask_sample_logits(logits_nl, session=sess, prev_ids=[TEST_NEWLINE_ID]) is True
    expected_bias = hook.guard.close_bias(sess.guard_state, max_new_tokens=512)
    assert expected_bias > 0.0
    assert logits_nl[0, TEST_CLOSE_ID].item() == pytest.approx(expected_bias)
    assert torch.isneginf(logits_nl[0, TEST_IM_END_ID])

    # 3. Verify parity across a 3-draft chain: [300 (``` open), TEST_NEWLINE_ID, 300 (``` close), TEST_NEWLINE_ID]
    drafts = [300, TEST_NEWLINE_ID, 300, TEST_NEWLINE_ID]
    v_logits = torch.zeros((len(drafts) + 1, V), dtype=torch.float32)
    assert hook.mask_verify_logits(v_logits, drafts, session=sess, prev_ids=[20]) is True

    for row_idx in (0, 1, 2, 3):
        assert torch.isneginf(v_logits[row_idx, TEST_CLOSE_ID]), f"row {row_idx} must mask </think>"
        assert torch.isneginf(v_logits[row_idx, TEST_IM_END_ID])

    # Check row 4 matches step-by-step serial sample parity!
    serial_sess = hook.begin_request([TEST_OPEN_ID, 20], max_new_tokens=512)
    serial_sess.guard_state.think_tokens = 200
    for tok in drafts:
        hook.on_commit([tok], session=serial_sess)
    serial_row4 = torch.zeros((1, V), dtype=torch.float32)
    hook.mask_sample_logits(serial_row4, session=serial_sess)
    assert torch.equal(v_logits[4], serial_row4[0])
    assert v_logits[4, TEST_CLOSE_ID].item() > 0.0

    # 4. Premature EOS rescue on commit flips both guard_state and close_state to visible!
    act = hook.on_commit([TEST_IM_END_ID], session=serial_sess)
    assert act.event == "premature_eos"
    assert act.tokens == [TEST_CLOSE_ID]
    assert serial_sess.guard_state.phase == "visible"
    assert serial_sess.in_think is False

    # 5. Once visible, neither </think> nor EOS is masked
    vis_logits = torch.zeros((1, V), dtype=torch.float32)
    hook.mask_sample_logits(vis_logits, session=serial_sess)
    assert torch.equal(vis_logits, torch.zeros_like(vis_logits))


def test_multistep_decode_zero_init_bit_identical_both_kv_modes() -> None:
    """Zero-init T=3 must remain bit-identical to T=1 across multi-step decode + commit (both full_pass & shared_prefix)."""
    for kv_mode in ("full_pass", "shared_prefix"):
        cfg = LoopConfig.make_tiny(num_passes=3, kv_mode=kv_mode, loop_span="all")
        w = _MockWeights(cfg, seed=123)
        rt = SparkFoldLoopRuntime(cfg, enabled=True)

        st1 = _MockState(w, capacity=32, max_rows=4)
        b1 = _MockBuffers(w, rows=4)

        lps = LoopPassState.from_sparkfold_state(st1, cfg, max_rows=4, kv_factory=SimpleKVCache)
        st3 = _MockState(w, capacity=32, max_rows=4, loop_state=lps)
        b3 = _MockBuffers(w, rows=4)

        for step_tokens in ([3, 7], [12], [5, 9, 14]):
            R = len(step_tokens)
            b1.ids[:R] = torch.tensor(step_tokens, dtype=torch.int32)
            b3.ids[:R] = torch.tensor(step_tokens, dtype=torch.int32)
            r1, r3 = _MockRunner(), _MockRunner()

            out1 = looped_compute(
                None, w, [(st1, 0, R)], b1,
                embed_fn=r1.embed, layer_fn=r1.layer_forward, writeback_fn=r1.writeback, finish_fn=r1.finish,
            )
            out3 = looped_compute(
                rt, w, [(st3, 0, R)], b3, loop_state=lps,
                embed_fn=r3.embed, layer_fn=r3.layer_forward, writeback_fn=r3.writeback, finish_fn=r3.finish,
            )
            assert float((out3.float() - out1.float()).abs().max().item()) == 0.0

            # Commit full window (R rows) on both pass-0 and extra passes
            for li in range(len(st1.cur)):
                st1.cur[li] = 1 - st1.cur[li]
                st3.cur[li] = 1 - st3.cur[li]
            st1.pos += R
            st3.pos += R
            lps.commit(R, R, shift_fn=shift_windows_torch, prefill=False)


def test_quantized_kv_int8_int4_resize_and_read_only_guard() -> None:
    cfg = LoopConfig.make_tiny(num_passes=2, head_dim=32, kv_mode="full_pass")
    for kv_dt in ("int8", "int4"):
        lps = LoopPassState(cfg, capacity=16, max_rows=4, kv_dtype=kv_dt, kv_factory=SimpleKVCache)
        kc = lps.kc[0]
        assert kc.quantized is True
        kc.k[:4].fill_(5)
        kc.v[:4].fill_(6)
        kc.ks[:4].fill_(1.5)
        kc.vs[:4].fill_(2.5)
        lps.pos = 4

        # Verify read_only_kv_guard saves/restores quantized codes AND scales
        with read_only_kv_guard(kc, lps.ikc[0], lps.pooled[0], pos=2, rows=2, ratio=lps.ratio):
            kc.k[2:4].fill_(99)
            kc.ks[2:4].fill_(9.0)
            lps.ikc[0][2:4].fill_(7.0)
        assert bool((kc.k[:4] == 5).all().item())
        assert bool((kc.ks[:4] == 1.5).all().item())
        assert bool((lps.ikc[0][2:4] == 0.0).all().item())

        # Resize preserves quantized rows & scales
        added = lps.resize(32)
        assert added > 0
        assert bool((lps.kc[0].k[:4] == 5).all().item())
        assert bool((lps.kc[0].ks[:4] == 1.5).all().item())


def test_shared_expert_exact_swiglu_and_stock_compute_delegation() -> None:
    cfg = LoopConfig.make_tiny(num_passes=3)
    adapter = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter, scale=0.05, seed=42)
    adapter.set_core_lora_state(active=True, p_idx=0, rem_idx=1)

    bank: LayerLoRABank = adapter.core_steps[0].layer  # type: ignore[assignment]
    R = 2
    x = torch.randn((R, cfg.hidden_size), dtype=torch.bfloat16)
    base_gate = torch.randn((R, cfg.shared_expert_intermediate_size), dtype=torch.bfloat16)
    base_up = torch.randn((R, cfg.shared_expert_intermediate_size), dtype=torch.bfloat16)
    w_down = torch.randn((cfg.hidden_size, cfg.shared_expert_intermediate_size), dtype=torch.bfloat16) * 0.1
    base_down_fn = lambda h: (h.float() @ w_down.float().t()).to(torch.bfloat16)

    got = compute_shared_expert_lora_delta(
        x, bank, base_gate=base_gate, base_up=base_up, base_down_fn=base_down_fn, out_dtype=torch.float32
    )
    assert got is not None
    dg = bank.delta("mlp.shared_expert.gate_proj", x, out_dtype=x.dtype)
    du = bank.delta("mlp.shared_expert.up_proj", x, out_dtype=x.dtype)
    act_base = (F.silu(base_gate.float()) * base_up.float()).to(x.dtype)
    act_tot = (F.silu((base_gate.float() + dg.float())) * (base_up.float() + du.float())).to(x.dtype)
    expected = base_down_fn(act_tot - act_base).float() + bank.delta(
        "mlp.shared_expert.down_proj", act_tot, out_dtype=torch.float32
    )
    assert torch.allclose(got, expected, atol=1e-5)

    # Stock compute delegation on disabled runtime calls stock_compute_fn directly
    w = _MockWeights(cfg, seed=11)
    b = _MockBuffers(w, rows=4)
    st = _MockState(w, capacity=16, max_rows=4)
    called = {"count": 0}

    def fake_stock(w_arg, segs_arg, b_arg, **kw):
        called["count"] += 1
        return torch.ones((2, cfg.vocab_size), dtype=torch.bfloat16)

    rt_off = SparkFoldLoopRuntime(cfg, enabled=False)
    out, stats = looped_compute(
        rt_off, w, [(st, 0, 2)], b, stock_compute_fn=fake_stock, return_stats=True
    )
    assert called["count"] == 1
    assert stats.bypassed is True
    assert rt_off.adapter is None
    assert float(out.sum().item()) == float(2 * cfg.vocab_size)


def test_think_guard_hook_batched_and_budget_close() -> None:
    vocab = _mini_vocab()
    hook = SparkFoldThinkGuardHook(
        ThinkGuardConfig(enabled=True, budget_frac=0.5, soft_bias_max=4.0),
        vocab=vocab,
    )
    s0 = hook.begin_request([TEST_OPEN_ID, 20], max_new_tokens=128)
    s1 = hook.begin_request([20, 21], max_new_tokens=128)  # already visible
    assert s0.in_think is True and s1.in_think is False

    V = TEST_CLOSE_ID + 10
    logits = torch.zeros((2, V), dtype=torch.float32)
    assert hook.mask_sample_logits(logits, session=[s0, s1]) is True
    # Batch item 0 (in think, mid-line): masked
    assert torch.isneginf(logits[0, TEST_CLOSE_ID])
    assert torch.isneginf(logits[0, TEST_IM_END_ID])
    # Batch item 1 (visible): completely untouched
    assert torch.equal(logits[1], torch.zeros(V))

    # Budget close at newline boundary
    s0.guard_state.total_output_tokens = 63
    s0.guard_state.think_tokens = 63
    act = hook.on_commit([TEST_NEWLINE_ID], session=s0)
    assert act.event == "budget"
    assert act.tokens == [TEST_CLOSE_ID]
    assert s0.in_think is False
    assert s0.guard_state.phase == "visible"


def test_gdn_synced_in_think_persists_across_thinking_commits() -> None:
    """Verify _gdn_synced_in_think is NOT reset on consecutive thinking commits (only on exit/prefill)."""
    cfg = LoopConfig.make_tiny(num_passes=2, kv_mode="shared_prefix", loop_span="think_only")
    w = _MockWeights(cfg, seed=707)
    st = _MockState(w, capacity=32, max_rows=4)
    ls = LoopPassState.from_sparkfold_state(st, cfg, max_rows=4)

    # Seed once on first <think> token
    st.conv.fill_(1.5)
    st.rec.fill_(2.0)
    copied = ls.maybe_seed_gdn_before_step(st, prefill=False)
    assert copied == ls.n_extra_gdn
    assert ls._gdn_synced_in_think is True

    # Mutate extra-pass recurrent state to simulate independent evolution during step 1
    ls.rec.fill_(9.0)
    ls.note_forward_passes(2, in_think=True)
    ls.commit(1, 1, prefill=False)

    # Bugfix check: MUST stay synced after a thinking decode commit (so step 2 does NOT overwrite!)
    assert ls._gdn_synced_in_think is True
    assert ls.maybe_seed_gdn_before_step(st, prefill=False) == 0
    assert float(ls.rec[ls.cur[0], 0].mean().item()) == pytest.approx(9.0)

    # Leaving <think> (passes_run=1, in_think=False) MUST clear the flag so next <think> re-seeds
    ls.note_forward_passes(1, in_think=False)
    ls.commit(1, 1, prefill=False)
    assert ls._gdn_synced_in_think is False


def test_prefolded_sidecar_runtime_matches_unfused_looped_compute(tmp_path: Path) -> None:
    """Verify TF_LOOP_SIDECAR / auto-detected prefolded sidecar matches unfused adapter tightly."""
    cfg = LoopConfig.make_tiny(num_passes=3, kv_mode="shared_prefix", loopcd_beta=0.12)
    adapter = FlashLoopAdapter(cfg)
    _perturb_adapter(adapter, scale=0.06, seed=808)

    sidecar_path = tmp_path / "prefold_t3.safetensors"
    export_prefolded_sidecar(adapter, sidecar_path, num_passes=3, dtype=torch.float32, layout="kernel")

    # Auto-detect prefolded sidecar via TF_LOOP_ADAPTER AND explicit TF_LOOP_SIDECAR
    rt_sc = SparkFoldLoopRuntime.from_env(
        {"TF_LOOP_ENABLED": "1", "TF_LOOP_PASSES": "3", "TF_LOOP_ADAPTER": str(sidecar_path)}
    )
    assert rt_sc.sidecar_path == sidecar_path
    assert rt_sc.adapter_path is None

    rt_unfused = SparkFoldLoopRuntime(cfg, adapter=adapter, enabled=True, use_sm121_kernels=False)

    w = _MockWeights(cfg, seed=809)
    runner = _MockRunner()
    tokens = [1, 5, 9]
    b1, st1 = _MockBuffers(w, rows=4), _MockState(w, capacity=32, max_rows=4)
    st1.loop_state = LoopPassState.from_sparkfold_state(st1, cfg, max_rows=4)
    b1.ids[:3] = torch.tensor(tokens, dtype=torch.int32)

    b2, st2 = _MockBuffers(w, rows=4), _MockState(w, capacity=32, max_rows=4)
    st2.loop_state = LoopPassState.from_sparkfold_state(st2, cfg, max_rows=4)
    b2.ids[:3] = torch.tensor(tokens, dtype=torch.int32)

    out_unfused, stats_u = looped_compute(
        rt_unfused, w, [(st1, 0, 3)], b1, loop_state=st1.loop_state,
        embed_fn=runner.embed, layer_fn=runner.layer_forward, writeback_fn=runner.writeback,
        finish_fn=runner.finish, return_stats=True,
    )
    out_sc, stats_s = looped_compute(
        rt_sc, w, [(st2, 0, 3)], b2, loop_state=st2.loop_state,
        embed_fn=runner.embed, layer_fn=runner.layer_forward, writeback_fn=runner.writeback,
        finish_fn=runner.finish, return_stats=True,
    )
    assert stats_u.passes_run == stats_s.passes_run == 3
    torch.testing.assert_close(out_sc.float(), out_unfused.float(), atol=5e-2, rtol=1e-2)

    # EngineLayerHooks protocol registration & cleanup
    prev = get_engine_hooks()
    try:
        register_engine_hooks(
            RegisteredEngineHooks(
                embed=runner.embed,
                layer_forward=runner.layer_forward,
                writeback=runner.writeback,
                finish=runner.finish,
            )
        )
        assert get_engine_hooks() is not None
        # looped_compute resolves callbacks from EngineLayerHooks automatically
        b3, st3 = _MockBuffers(w, rows=4), _MockState(w, capacity=32, max_rows=4)
        st3.loop_state = LoopPassState.from_sparkfold_state(st3, cfg, max_rows=4)
        b3.ids[:3] = torch.tensor(tokens, dtype=torch.int32)
        out_hook = looped_compute(rt_sc, w, [(st3, 0, 3)], b3, loop_state=st3.loop_state)
        assert torch.equal(out_hook, out_sc)
    finally:
        if prev is None:
            clear_engine_hooks()
        else:
            register_engine_hooks(prev)

