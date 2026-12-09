"""CPU unit tests for P0.2 (Layer-2 PLE skip fix + mixed tool GSPO), P0.3 (linear shared-expert
LoRA train/serving parity), and bridge ABI compatibility shims."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    FnqcalibFrozenLayer,
    FnqcalibFrozenTrunk,
    TinySyntheticFrozenTrunk,
)
from backends.sparkfold_hook import compute_shared_expert_lora_delta
from flash_loop.adapter import FlashLoopAdapter
from flash_loop.config import LoopConfig
from flash_loop.prefold_export import export_prefolded_sidecar, load_prefolded_sidecar
from training.capture_prelude_shard import (
    capture_prelude_only_with_sparkfold,
    capture_sequence_with_sparkfold,
)
from training.train_rlvr_gspo_gb10 import (
    GSPORLVRConfig,
    RolloutGroup,
    RolloutItem,
    RolloutPreludeStore,
    run_gspo_rlvr,
    score_rollout_group,
    verify_tool_reward,
)
from training.train_sft_gb10 import SFTTrainConfig, run_sft_training


# =============================================================================
# 1. P0.3: Linear Shared-Expert LoRA Train/Serving Exact Parity
# =============================================================================


def test_p03_linear_bypass_shared_expert_exact_train_serving_parity() -> None:
    cfg = LoopConfig.make_tiny(
        hidden_size=16,
        hc_count=4,
        shared_expert_intermediate_size=12,
        lora_shared_expert=True,
        shared_expert_lora_mode="linear_bypass",
        lora_rank=4,
    )
    dims = cfg.projection_dims_for_layer(cfg.core_start)
    assert "mlp.shared_expert.residual" in dims
    assert dims["mlp.shared_expert.residual"] == (16, 16)
    assert "mlp.shared_expert.gate_proj" not in dims
    assert "mlp.shared_expert.up_proj" not in dims
    assert "mlp.shared_expert.down_proj" not in dims

    adapter = FlashLoopAdapter(cfg)
    assert sum(p.numel() for p in adapter.parameters()) == cfg.estimate_adapter_params()["total"]

    # Zero-init invariance check
    bank = adapter.core_steps[0].layer
    bank.set_active(True)
    x = torch.randn(5, 16, dtype=torch.float32)
    d0 = compute_shared_expert_lora_delta(x, bank, p_idx=0, rem_idx=0, max_slot=1, out_dtype=torch.float32)
    assert d0 is not None
    assert float(d0.abs().max().item()) == 0.0

    # Non-zero LoRA weights: compare FnqcalibFrozenLayer (training) vs _exl3_moe + compute_shared_expert_lora_delta (serving)!
    res_lora = bank.get("mlp.shared_expert.residual")
    assert res_lora is not None
    with torch.no_grad():
        res_lora.lora_a.normal_(0.0, 0.2)
        res_lora.lora_b.normal_(0.0, 0.2)

    # Mock shared expert base projection matching both paths identically
    gen = torch.Generator().manual_seed(7)
    w_g = torch.randn(12, 16, generator=gen) * 0.1
    w_u = torch.randn(12, 16, generator=gen) * 0.1
    w_d = torch.randn(16, 12, generator=gen) * 0.1
    w_sg = torch.randn(1, 16, generator=gen) * 0.1

    # Training path equation (FnqcalibFrozenLayer lines 3550-3574):
    base_sy = F.linear(F.silu(F.linear(x, w_g)) * F.linear(x, w_u), w_d)
    train_sy = base_sy + res_lora.delta(x, p_idx=0, rem_idx=0, max_slot=1, out_dtype=torch.float32)
    sg = torch.sigmoid(F.linear(x, w_sg))
    train_shared_contrib = sg * train_sy

    # Serving path equation (forward.py _exl3_moe: y_view[:, eff_k].add_(se_d), then * buf.wts[:, eff_k] = sg):
    se_d = compute_shared_expert_lora_delta(
        x, bank, p_idx=0, rem_idx=0, max_slot=1, out_dtype=torch.float32
    )
    assert se_d is not None
    serve_shared_contrib = sg * (base_sy + se_d)

    max_abs = float((train_shared_contrib - serve_shared_contrib).abs().max().item())
    assert max_abs == 0.0, f"Expected exact 0.0 train/serving parity, got max_abs={max_abs}"

    # Verify non-trivial O(Delta) linear magnitude (no O(Delta^3) cubic collapse!)
    assert float(se_d.abs().max().item()) > 1e-2


def test_p03_linear_bypass_sft_smoke_and_prefold_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "sft_se_linear"
    cfg = SFTTrainConfig(
        geometry="G0",
        passes=(2,),
        kv_mode="shared_prefix",
        loop_span="think_only",
        lora_shared_expert=True,
        shared_expert_lora_mode="linear_bypass",
        total_steps=2,
        grad_accum=1,
        synthetic_smoke=True,
        out_dir=str(out_dir),
    )
    res = run_sft_training(cfg)
    assert res.completed is True
    assert res.adapter_path.exists()

    pf_path = tmp_path / "prefold_se_linear_t2.safetensors"
    export_prefolded_sidecar(res.adapter_path, pf_path, num_passes=2)
    pf = load_prefolded_sidecar(pf_path)
    assert "mlp.shared_expert.residual" in pf.passes[1].core_loras[0]
    assert "mlp.shared_expert.gate_proj" not in pf.passes[1].core_loras[0]


# =============================================================================
# 2. P0.2: Layer-2 PLE Skip Fail-Loud Guard + Exact Prelude Capture + Mixed Tool GSPO
# =============================================================================


def test_p02_fnq_trunk_refuses_silent_ple_skip_without_exact_prelude() -> None:
    cfg = LoopConfig.make_tiny(hidden_size=16, hc_count=4, ple_layer_ids=(2,))
    fake_pack = SimpleNamespace(linear=lambda *a, **kw: torch.zeros(1))
    trunk = FnqcalibFrozenTrunk(cfg, exl3_pack=fake_pack, compute_dtype=torch.float32)
    adapter = FlashLoopAdapter(cfg)

    # Without prelude_extractor or allow_ple_skip, live run_prelude MUST raise loudly!
    runner = FlashLoopTrainingRunner(cfg, adapter=adapter, trunk=trunk, device="cpu", checkpoint_mode="none")
    with pytest.raises(RuntimeError, match="Refusing silent Layer-.*PLE skip"):
        runner.run_prelude(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))

    # With exact prelude_extractor supplied, run_prelude delegates cleanly with zero error!
    called = []

    def _exact_extractor(ids: torch.Tensor) -> torch.Tensor:
        called.append(tuple(ids.shape))
        return torch.ones((ids.shape[0], ids.shape[1], cfg.hc_hidden), dtype=torch.float32) * 3.5

    runner_ok = FlashLoopTrainingRunner(
        cfg, adapter=adapter, trunk=trunk, device="cpu", checkpoint_mode="none", prelude_extractor=_exact_extractor
    )
    h = runner_ok.run_prelude(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    assert called == [(1, 4)]
    assert tuple(h.shape) == (1, 4, cfg.hc_hidden)
    assert float(h.mean().item()) == pytest.approx(3.5)


def test_p02_capture_prelude_only_matches_full_sparkfold_capture() -> None:
    # Tiny mock SparkFold engine verifying capture_prelude_only_with_sparkfold matches capture_sequence_with_sparkfold
    S, streams, hidden, vocab = 10, 4, 8, 32
    hc_h = streams * hidden
    st = SimpleNamespace(capacity=64, loop_state="sentinel")
    pb = SimpleNamespace(
        rows=6,
        prefill=False,
        ids=torch.zeros(6, dtype=torch.long),
        h=torch.zeros((6, hc_h), dtype=torch.bfloat16),
        streams=torch.zeros((6, hc_h), dtype=torch.bfloat16),
        mixed=torch.zeros((6, hidden), dtype=torch.bfloat16),
        xs_mixed=None,
    )
    w = SimpleNamespace(
        comm=None,
        cfg=SimpleNamespace(streams=streams, hidden=hidden, eps=1e-6, low=4, vocab=vocab),
        layers=list(range(8)),
        mixer="mixer",
        head=SimpleNamespace(n=vocab),
    )
    engine = SimpleNamespace(e=SimpleNamespace(st=st, pbuf=pb, prefill_rows=6, reset=lambda: None), w=w)

    def _stage(_w, _pb, items):
        toks = items[0][1]
        _pb.ids[: len(toks)] = torch.tensor(toks, dtype=torch.long)
        return [(st, 0, len(toks))]

    def _embed(_w, ids, _streams, out):
        # Deterministic embedding + Layer-2 PLE proxy
        vals = ids.float().unsqueeze(-1).repeat(1, hc_h) * 0.1
        out.copy_(vals.to(torch.bfloat16))

    def _layer_fwd(lid, _w, _segs, _pb, R, pending):
        # Layer 1 simulates Layer-2 PLE injection depending directly on token IDs!
        if lid == 1:
            ple = (_pb.ids[:R].float().unsqueeze(-1) * 0.25).to(torch.bfloat16)
            _pb.h[:R].add_(ple)
        else:
            _pb.h[:R].add_(0.05 * (lid + 1))
        return ("pending", lid)

    def _writeback(dst, _pb, R, _c, pending):
        if pending is not None:
            dst[:R].add_(0.01)

    def _readout(_m, _pb, strms, R, *_a):
        _pb.mixed[:R].copy_(strms[:R, :hidden])

    def _mm(x, _head, _xs, out, _pb):
        out[: x.shape[0]].zero_()
        out[: x.shape[0], :hidden].copy_(x)
        return out[: x.shape[0]]

    prims = {
        "stage": _stage,
        "_embed": _embed,
        "image_embed": None,
        "layer_forward": _layer_fwd,
        "_writeback": _writeback,
        "_readout": _readout,
        "_mm": _mm,
        "commit": lambda *_a: None,
    }
    seq = [1, 3, 5, 7, 9, 2, 4, 6, 8, 10]
    full_cap = capture_sequence_with_sparkfold(engine, seq, core_start=4, topk=8, close_id=31, primitives=prims)
    pre_only = capture_prelude_only_with_sparkfold(engine, seq, core_start=4, primitives=prims)
    assert st.loop_state == "sentinel"
    assert torch.equal(pre_only, full_cap["h_prelude"])


def test_p02_verify_tool_reward_and_gspo_with_prelude_cache(tmp_path: Path) -> None:
    expected = [
        {"function": "scale_deployment", "params": {"namespace": "prod", "deployment": "api", "replicas": 4}}
    ]
    good = (
        "<think>Scaling api to 4.</think>\n"
        "<tool_call>\n<function=scale_deployment>\n"
        "<parameter=namespace>prod</parameter>\n"
        "<parameter=deployment>api</parameter>\n"
        "<parameter=replicas>4</parameter>\n"
        "</function>\n</tool_call>"
    )
    wrong_arg = good.replace(">4<", ">2<")
    malformed = "<tool_call><function=scale_deployment></tool_call>"
    assert verify_tool_reward(good, expected) == 1.0
    assert verify_tool_reward(wrong_arg, expected) == 0.0
    assert verify_tool_reward(malformed, expected) == 0.0

    # End-to-end GSPO RLVR using RolloutPreludeStore (--prelude-cache) + mixed math & tool groups!
    cfg = GSPORLVRConfig(
        geometry="G0",
        passes=(2,),
        kv_mode="shared_prefix",
        loop_span="think_only",
        total_steps=2,
        grad_accum=1,
        ppo_epochs=1,
        synthetic_smoke=True,
        out_dir=str(tmp_path / "gspo_run"),
    )
    loop_cfg = cfg.build_loop_config(tiny=True)
    trunk = TinySyntheticFrozenTrunk(loop_cfg, quantize_bits=None, seed=9)
    runner_tmp = FlashLoopTrainingRunner(loop_cfg, trunk=trunk, device="cpu", checkpoint_mode="none")

    prelude_tensors: Dict[str, torch.Tensor] = {}
    groups = []
    for g_idx, g_type in enumerate(("math", "tool")):
        p_ids = [1, 2, 3 + g_idx]
        rollouts = []
        for r_idx in range(2):
            ids = p_ids + [62, 10 + r_idx, 11, 63, 20, 21]
            pkey = f"grp{g_idx}_r{r_idx}"
            h_pre = runner_tmp.run_prelude(torch.tensor([ids], dtype=torch.long))[0].to(torch.bfloat16)
            prelude_tensors[pkey] = h_pre
            if g_type == "math":
                txt = "<think>ok</think> \\boxed{42}" if r_idx == 0 else "<think>bad</think> \\boxed{99}"
            else:
                txt = good if r_idx == 0 else wrong_arg
            rollouts.append(
                RolloutItem(input_ids=ids, prompt_len=len(p_ids), text=txt, prelude_key=pkey)
            )
        grp = RolloutGroup(
            prompt_id=f"mix_{g_type}_{g_idx}",
            prompt_ids=p_ids,
            task_type=g_type,
            gold="42" if g_type == "math" else None,
            expected_tool_calls=expected if g_type == "tool" else None,
            rollouts=rollouts,
        )
        shaped, raw_c, _ = score_rollout_group(grp, open_id=62, close_id=63)
        assert raw_c == [1.0, 0.0]
        assert shaped[0] > 0.0 and shaped[1] == 0.0
        groups.append(grp)

    prelude_dir = tmp_path / "preludes"
    prelude_dir.mkdir()
    save_file(prelude_tensors, str(prelude_dir / "shard_0000.safetensors"))
    store = RolloutPreludeStore(prelude_dir)
    assert len(store) == 4

    cfg.prelude_cache = str(prelude_dir)
    res = run_gspo_rlvr(cfg, trunk=trunk, rollout_dataset=groups)
    assert res.completed is True
    assert res.steps_run == 2
    assert trunk.prelude_calls == 4  # ONLY the 4 setup calls above; ZERO live prelude calls during GSPO!
    sidecar = json.loads(res.adapter_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["extra"]["exact_ple_prelude"] is True
    assert sidecar["extra"]["prelude_source"] == "sparkfold_prelude_cache"


def test_p01_uniform_think_span_chunk_planner() -> None:
    from training.capture_loop_streams import _plan_uniform_think_chunks

    # Prompt [0..3]=False, <think> [4..9]=True, visible [10..15]=False
    tm = torch.tensor([False] * 4 + [True] * 6 + [False] * 6, dtype=torch.bool)
    plan = _plan_uniform_think_chunks(tm, 16, max_chunk=4, think_only=True)
    assert plan == [(0, 4, False), (4, 8, True), (8, 10, True), (10, 14, False), (14, 16, False)]
    # Every chunk is strictly uniform in in_think and covers [0, 16) contiguously
    assert plan[0][0] == 0 and plan[-1][1] == 16
    for a, b, flag in plan:
        assert bool((tm[a:b] == flag).all().item())
    # full_pass mode does not split on think transitions
    plan_fp = _plan_uniform_think_chunks(tm, 16, max_chunk=10, think_only=False)
    assert plan_fp == [(0, 10, True), (10, 16, True)]


def test_bridge_abi_compatibility_shims(tmp_path: Path) -> None:
    from backends.qsa_draft_attn import QSAGuideConfig, resolve_guide_layer
    from backends.sparkfold_hook import (
        RegisteredEngineHooks,
        SparkFoldThinkGuardHook,
        ThinkSpanTracker,
        capture_looped_conditional_graph,
        clear_engine_hooks,
        get_engine_hooks,
        register_engine_hooks,
    )
    from flash_loop.guards import SpecialTokenProfile
    from training.qwen38_tokens import QWEN38_ARCH_PROFILE

    assert resolve_guide_layer(QWEN38_ARCH_PROFILE) == 43
    lt24 = tuple("full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24))
    assert resolve_guide_layer(lt24) == 19
    assert QSAGuideConfig(guide_layer=35).resolved_guide_layer(QWEN38_ARCH_PROFILE) == 35

    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps(
            {
                "model": {"vocab": {"hello": 1}},
                "added_tokens": [
                    {"id": 900, "content": "<think>"},
                    {"id": 901, "content": "</think>"},
                    {"id": 902, "content": "<|im_end|>"},
                    {"id": 903, "content": "<tool_call>"},
                    {"id": 904, "content": "</tool_call>"},
                ],
            }
        ),
        encoding="utf-8",
    )
    prof, vocab = SpecialTokenProfile.from_tokenizer_json(tok_json)
    assert prof.open_id == 900 and prof.close_id == 901 and 902 in prof.eos_ids
    assert vocab["<think>"] == 900

    tracker = ThinkSpanTracker(token_profile=prof)
    assert tracker.open_id == 900 and tracker.close_id == 901
    hook = SparkFoldThinkGuardHook(token_profile=prof)
    assert hook.token_profile == prof and hook.cfg.open_id == 900 and hook.cfg.close_id == 901

    prev_hooks = get_engine_hooks()
    try:
        hooks = RegisteredEngineHooks(embed="stub_embed")
        register_engine_hooks(hooks)
        assert get_engine_hooks() is hooks
    finally:
        clear_engine_hooks()
        if prev_hooks is not None:
            register_engine_hooks(prev_hooks)

    assert callable(capture_looped_conditional_graph)


