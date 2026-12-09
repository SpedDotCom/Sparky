"""Phase 2 CPU integration & bit-exact EXL3 parity tests (no GPU required)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from training.fnq_heal_runner import (
    FlashLoopTrainingRunner,
    FnqcalibFrozenLayer,
    FrozenBatchedExpertFn,
    PreludeCacheShard,
    ResidentEXL3Pack,
    TinySyntheticFrozenTrunk,
    coarse_topk_kl,
    exl3_dequant,
)
from flash_loop import FlashLoopAdapter, LoopConfig, inspect_checkpoint, load_adapter
from training.losses import (
    build_loss_masks,
    compute_coarse_topk_kl_loss,
    compute_sft_step_loss,
    compute_think_stop_kl_loss,
)
from training.train_sft_gb10 import (
    PreludeShardDataset,
    SFTTrainConfig,
    build_arg_parser,
    config_from_args,
    run_sft_training,
)

REAL_EXL3_PACK_DIR = Path(os.environ.get("SPARKFOLD_EXL3_PACK_DIR", ""))
FNQCALIB_ROOT = Path(os.environ.get("SPARKFOLD_FNQCALIB_ROOT", ""))


# =============================================================================
# 1. Real EXL3 4.05 CPU Bit-Exact Parity Test (< 50 MB RAM, 2 small tensors)
# =============================================================================


@pytest.mark.skipif(
    not str(REAL_EXL3_PACK_DIR).strip()
    or not str(FNQCALIB_ROOT).strip()
    or not REAL_EXL3_PACK_DIR.is_dir()
    or not (FNQCALIB_ROOT / "fnqcalib" / "exl3.py").is_file(),
    reason="Real EXL3 pack or fnqcalib reference not configured via env",
)
def test_real_exl3_cpu_bit_exact_parity_against_fnqcalib() -> None:
    """Spot-check 2 small tensors from the live EXL3 4.05 pack on CPU vs fnqcalib/exl3.py."""
    added_sys_path = False
    root_str = str(FNQCALIB_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
        added_sys_path = True
    try:
        from fnqcalib.exl3 import Pack as FnqPack  # type: ignore[import-not-found]

        fnq_pack = FnqPack(REAL_EXL3_PACK_DIR, device="cpu")
        try:
            tensor_names = (
                "model.language_model.layers.16.linear_attn.in_proj_qkv",
                "model.language_model.layers.16.mlp.experts.0.gate_proj",
            )
            for name in tensor_names:
                ref_w = fnq_pack.linear(name, dtype=torch.float32)
                tst_w = ResidentEXL3Pack.load_single_tensor_check(
                    REAL_EXL3_PACK_DIR, name, dtype=torch.float32, device="cpu"
                )
                assert tst_w.shape == ref_w.shape
                assert torch.isfinite(tst_w).all().item()
                max_abs = float((tst_w - ref_w).abs().max().item())
                assert max_abs == 0.0, f"EXL3 parity drift on {name}: max_abs={max_abs}"
        finally:
            for sh in fnq_pack.ck._h.values():
                try:
                    import os

                    os.close(sh.fd)
                except OSError:
                    pass
    finally:
        if added_sys_path and root_str in sys.path:
            sys.path.remove(root_str)


# =============================================================================
# 2. Synthetic ResidentEXL3Pack, Batched Expert Dequant & FrozenBatchedExpertFn
# =============================================================================


def _write_synthetic_exl3_pack(pack_dir: Path, *, num_layers: int = 2, num_experts: int = 8) -> None:
    """Write a tiny valid EXL3-format pack on disk (K=N=128 multiples, 4-bit mul1 trellis)."""
    pack_dir.mkdir(parents=True, exist_ok=True)
    d = 128
    hc = 4
    hc_h = hc * d
    hc_mid = 32
    inter = 128
    vocab = 128
    kt = d // 16  # 8
    nt = inter // 16  # 8
    w_4bit = 16 * 4  # 64

    gen = torch.Generator().manual_seed(2026)

    def _add_exl3(tensors: Dict[str, torch.Tensor], base: str, in_dim: int, out_dim: int) -> None:
        tr = torch.randint(
            -32768,
            32767,
            (in_dim // 16, out_dim // 16, w_4bit),
            dtype=torch.int16,
            generator=gen,
        )
        su = (torch.randn(in_dim, generator=gen) * 0.05).to(torch.float16)
        sv = (torch.randn(out_dim, generator=gen) * 0.05).to(torch.float16)
        tensors[f"{base}.trellis"] = tr
        tensors[f"{base}.suh"] = su
        tensors[f"{base}.svh"] = sv
        tensors[f"{base}.mul1"] = torch.tensor(1, dtype=torch.int32)

    tensors: Dict[str, torch.Tensor] = {}
    prefix = "model.language_model."
    for lid in range(num_layers):
        p = f"{prefix}layers.{lid}."
        for hc_blk in ("attn", "mlp"):
            q = f"{p}{hc_blk}_hyper_connection."
            tensors[q + "hc_norm.weight"] = torch.zeros(hc_h, dtype=torch.float16)
            tensors[q + "input_mix_weight_down.weight"] = (
                torch.randn(hc_mid, hc_h, generator=gen) * 0.04
            ).to(torch.float16)
            tensors[q + "input_mix_weight_up.weight"] = (
                torch.randn(hc_h, hc_mid, generator=gen) * 0.04
            ).to(torch.float16)
            tensors[q + "block_inject_weight.weight"] = (
                torch.randn(hc, hc_h, generator=gen) * 0.04
            ).to(torch.float16)

        # QSA attention layer (4 heads x 32 head_dim = 128, 2 kv heads x 32 = 64 -> use q_proj 256)
        _add_exl3(tensors, p + "self_attn.q_proj", d, 2 * d)
        _add_exl3(tensors, p + "self_attn.k_proj", d, d)
        _add_exl3(tensors, p + "self_attn.v_proj", d, d)
        _add_exl3(tensors, p + "self_attn.o_proj", d, d)
        tensors[p + "self_attn.q_norm.weight"] = torch.zeros(32, dtype=torch.float16)
        tensors[p + "self_attn.k_norm.weight"] = torch.zeros(32, dtype=torch.float16)

        # Router + shared expert + routed EXL3 experts
        tensors[p + "mlp.gate.weight"] = (
            torch.randn(num_experts, d, generator=gen) * 0.2
        ).to(torch.float16)
        _add_exl3(tensors, p + "mlp.shared_expert.gate_proj", d, inter)
        _add_exl3(tensors, p + "mlp.shared_expert.up_proj", d, inter)
        _add_exl3(tensors, p + "mlp.shared_expert.down_proj", inter, d)
        tensors[p + "mlp.shared_expert_gate.weight"] = (
            torch.randn(1, d, generator=gen) * 0.05
        ).to(torch.float16)

        for e in range(num_experts):
            ep = f"{p}mlp.experts.{e}."
            _add_exl3(tensors, ep + "gate_proj", d, inter)
            _add_exl3(tensors, ep + "up_proj", d, inter)
            _add_exl3(tensors, ep + "down_proj", inter, d)

    # Final mixer + lm_head
    qm = prefix + "hyper_connection_mixer."
    tensors[qm + "hc_norm.weight"] = torch.zeros(hc_h, dtype=torch.float16)
    tensors[qm + "input_mix_weight_down.weight"] = (
        torch.randn(hc_mid, hc_h, generator=gen) * 0.04
    ).to(torch.float16)
    tensors[qm + "input_mix_weight_up.weight"] = (
        torch.randn(hc_h, hc_mid, generator=gen) * 0.04
    ).to(torch.float16)
    _add_exl3(tensors, "lm_head", d, vocab)
    tensors[prefix + "embed_tokens.weight"] = (
        torch.randn(vocab, d, generator=gen) * 0.1
    ).to(torch.float16)

    sf_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(pack_dir / sf_name))
    (pack_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: sf_name for k in tensors}}, indent=2),
        encoding="utf-8",
    )
    (pack_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "bits": 4.0},
                "text_config": {"num_hidden_layers": num_layers},
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def test_resident_exl3_pack_batched_experts_and_frozen_batched_expert_gradcheck(
    tmp_path: Path,
) -> None:
    pack_dir = tmp_path / "tiny_exl3_pack"
    _write_synthetic_exl3_pack(pack_dir, num_layers=2, num_experts=8)

    # Load ONLY layer 1..2 (skip layer 0 completely!) + head
    pack = ResidentEXL3Pack(pack_dir, device="cpu", layer_start=1, layer_end=2, load_head=True)
    assert pack.nbytes() > 0
    mem = pack.memory_summary()
    assert mem["num_expert_stacks"] == 3  # gate_proj, up_proj, down_proj for layer 1
    assert pack.has("model.language_model.layers.1.mlp.experts.0.gate_proj.trellis")
    assert pack.has("lm_head.trellis")
    assert not pack.has("model.language_model.layers.0.mlp.experts.0.gate_proj.trellis")

    # Stacked expert tensor shape check
    tr_s, su_s, sv_s = pack._expert_stacks[(1, "gate_proj")]
    assert tr_s.shape == (8, 8, 8, 64)
    assert su_s.shape == (8, 128)
    assert sv_s.shape == (8, 128)

    # Bit-exact parity between dequant_experts_batched (with chunk=2) and per-expert linear()
    req_ids = [5, 1, 7, 0, 3]
    for part in ("gate_proj", "up_proj", "down_proj"):
        batched = pack.dequant_experts_batched(1, part, req_ids, dtype=torch.float32, chunk=2)
        singles = torch.stack(
            [
                pack.linear(f"model.language_model.layers.1.mlp.experts.{e}.{part}", torch.float32)
                for e in req_ids
            ],
            dim=0,
        )
        assert torch.equal(batched, singles)

    # Single-tensor loader matches ResidentEXL3Pack.linear bit-for-bit
    single_chk = ResidentEXL3Pack.load_single_tensor_check(
        pack_dir, "model.language_model.layers.1.self_attn.q_proj", dtype=torch.float32
    )
    assert torch.equal(
        single_chk, pack.linear("model.language_model.layers.1.self_attn.q_proj", torch.float32)
    )

    # Finite-difference gradcheck on FrozenBatchedExpertFn in float64
    torch.manual_seed(17)
    wg = torch.randn(3, 6, 8, dtype=torch.float64)
    wu = torch.randn(3, 6, 8, dtype=torch.float64)
    wd = torch.randn(3, 8, 6, dtype=torch.float64)
    w_map = {"gate_proj": wg, "up_proj": wu, "down_proj": wd}
    x_gc = torch.randn(7, 8, dtype=torch.float64, requires_grad=True)
    counts = (2, 3, 2)
    assert torch.autograd.gradcheck(
        lambda t: FrozenBatchedExpertFn.apply(t, counts, lambda p: w_map[p]),
        (x_gc,),
        eps=1e-6,
        atol=1e-6,
    )

    # FnqcalibFrozenLayer: batched resident expert path vs per-expert fallback exact parity + grad flow
    cfg = LoopConfig.make_tiny(
        num_hidden_layers=4,
        core_start=1,
        core_end=3,
        coda_lora_layers=1,
        ple_layer_ids=(),
        hidden_size=128,
        hc_count=4,
        full_attention_interval=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        vocab_size=128,
    )

    class _NoBatchPackProxy:
        """Exposes has/linear ONLY (no dequant_experts_batched) to exercise per-expert fallback."""

        def __init__(self, inner: ResidentEXL3Pack) -> None:
            self._inner = inner

        def has(self, name: str) -> bool:
            return self._inner.has(name)

        def linear(self, name: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return self._inner.linear(name, dtype=dtype)

    layer_batched = FnqcalibFrozenLayer(
        cfg, 1, exl3_pack=pack, compute_dtype=torch.float32, expert_chunk_size=2
    )
    layer_fallback = FnqcalibFrozenLayer(
        cfg, 1, exl3_pack=_NoBatchPackProxy(pack), compute_dtype=torch.float32
    )

    # Also verify router weights w -> mlp.gate LoRA gradient parity alongside h_flat!
    torch.manual_seed(99)
    adapter_a = FlashLoopAdapter(cfg)
    adapter_b = FlashLoopAdapter(cfg)
    adapter_b.load_state_dict(adapter_a.state_dict())
    bank_a = adapter_a.core_steps[0].layer
    bank_b = adapter_b.core_steps[0].layer
    bank_a.set_active(True)
    bank_b.set_active(True)

    x_in = torch.randn(1, 5, 512, dtype=torch.float32)
    x_a = x_in.clone().requires_grad_(True)
    x_b = x_in.clone().requires_grad_(True)

    y_a, r_a, tk_a, _ = layer_batched.forward_layer(
        x_a, pass_idx=1, top_k=2, lora_bank=bank_a, kv_mode="full_pass", pass0_kv=None, gdn_chunk_size=4
    )
    y_b, r_b, tk_b, _ = layer_fallback.forward_layer(
        x_b, pass_idx=1, top_k=2, lora_bank=bank_b, kv_mode="full_pass", pass0_kv=None, gdn_chunk_size=4
    )
    assert torch.allclose(y_a, y_b, atol=1e-5, rtol=1e-5)
    assert torch.equal(tk_a, tk_b)
    assert torch.allclose(r_a, r_b, atol=1e-6)

    grad_out = torch.randn_like(y_a)
    y_a.backward(grad_out)
    y_b.backward(grad_out)
    assert x_a.grad is not None and x_b.grad is not None
    assert torch.allclose(x_a.grad, x_b.grad, atol=1e-5, rtol=1e-5)
    gate_ga = bank_a.get("mlp.gate").lora_b.grad
    gate_gb = bank_b.get("mlp.gate").lora_b.grad
    assert gate_ga is not None and gate_gb is not None
    assert float(gate_ga.abs().max().item()) > 0.0
    assert torch.allclose(gate_ga, gate_gb, atol=1e-5, rtol=1e-5)


# =============================================================================
# 3. Exact Stop-Guard Parity: ref_close_logprob vs Full ref_logits
# =============================================================================


@pytest.mark.parametrize("mode", ["one_sided", "one_sided_l1", "bernoulli_kl"])
def test_compute_think_stop_kl_loss_ref_close_logprob_matches_full_ref_logits(mode: str) -> None:
    torch.manual_seed(123)
    bsz, seq_len, vocab = 2, 10, 64
    close_id = 63
    ref_logits = torch.randn(bsz, seq_len, vocab, dtype=torch.float32)
    ref_close_lp = F.log_softmax(ref_logits, dim=-1)[..., close_id]

    think_mask = torch.tensor(
        [
            [False, True, True, True, True, False, False, False, False, False],
            [False, False, True, True, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    # Perturb loop logits: boost close_id on some think positions, reduce on others
    loop_base = ref_logits.clone()
    loop_base[0, 1, close_id] += 2.2
    loop_base[0, 2, close_id] -= 1.8
    loop_base[0, 3, close_id] += 0.7
    loop_base[1, 2, close_id] += 1.4
    loop_base[0, 7, close_id] += 5.0  # outside think_mask

    loop_full = loop_base.clone().requires_grad_(True)
    loop_lp = loop_base.clone().requires_grad_(True)

    loss_full = compute_think_stop_kl_loss(
        loop_full, ref_logits, think_mask, close_id=close_id, mode=mode
    )
    loss_lp = compute_think_stop_kl_loss(
        loop_lp, None, think_mask, close_id=close_id, mode=mode, ref_close_logprob=ref_close_lp
    )

    assert loss_full.item() > 0.0
    assert abs(float(loss_full.item()) - float(loss_lp.item())) < 1e-6

    loss_full.backward()
    loss_lp.backward()
    assert loop_full.grad is not None and loop_lp.grad is not None
    assert float((loop_full.grad - loop_lp.grad).abs().max().item()) < 1e-6

    # Zero-init (loop == ref) with exact logsumexp ref_close_logprob yields exact 0.0,
    # and with F.log_softmax ref_close_logprob stays within < 1e-6 (1 ULP)
    ref_close_lp_exact = ref_logits[..., close_id] - torch.logsumexp(ref_logits, dim=-1)
    loss_zero_exact = compute_think_stop_kl_loss(
        ref_logits.clone().requires_grad_(True),
        None,
        think_mask,
        close_id=close_id,
        mode=mode,
        ref_close_logprob=ref_close_lp_exact,
    )
    assert loss_zero_exact.item() == 0.0

    loss_zero_lsm = compute_think_stop_kl_loss(
        ref_logits.clone().requires_grad_(True),
        None,
        think_mask,
        close_id=close_id,
        mode=mode,
        ref_close_logprob=ref_close_lp,
    )
    assert 0.0 <= loss_zero_lsm.item() < 1e-6


# =============================================================================
# 4. End-to-End CPU PreludeCacheShard + FlashLoopTrainingRunner + SFT Training
# =============================================================================


def test_end_to_end_prelude_shard_sft_training_cpu(tmp_path: Path) -> None:
    open_id, close_id = 254, 255
    cfg = TinySyntheticFrozenTrunk.default_config(
        num_hidden_layers=12,
        core_start=4,
        core_end=8,
        coda_lora_layers=2,
        hidden_size=64,
        hc_count=4,
        vocab_size=256,
        num_experts=16,
        num_experts_per_tok=4,
        num_passes=2,
        kv_mode="shared_prefix",
    )

    torch.manual_seed(77)
    trunk = TinySyntheticFrozenTrunk(cfg, quantize_bits=4, seed=77)
    trunk_before = {k: v.clone() for k, v in trunk.state_dict().items()}

    torch.manual_seed(78)
    adapter = FlashLoopAdapter(cfg)
    runner = FlashLoopTrainingRunner(
        cfg,
        adapter,
        trunk,
        activation_checkpointing=True,
        gdn_chunk_size=4,
    )

    # Build 4 realistic traces with <think>...</think> spans and explicit labels/ce_mask
    # Sequence length = 12: [prompt0, prompt1, <think>, t0, t1, t2, t3, </think>, a0, a1, a2, a3]
    rows_ids: List[List[int]] = [
        [1, 2, open_id, 10, 11, 12, 13, close_id, 20, 21, 22, 23],
        [1, 3, open_id, 14, 15, 16, 17, close_id, 24, 25, 26, 27],
        [1, 4, open_id, 10, 11, 12, 13, close_id, 20, 21, 22, 23],
        [1, 5, open_id, 14, 15, 16, 17, close_id, 24, 25, 26, 27],
    ]
    input_ids = torch.tensor(rows_ids, dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :3] = -100  # mask prompt + <think> from CE

    # Effort tags: row 0 & 2 are short "xhigh" (masking </think> from CE!), row 1 & 3 are "low"
    masks = build_loss_masks(
        input_ids,
        labels,
        effort_bucket=["xhigh", "low", "xhigh", "low"],
        open_id=open_id,
        close_id=close_id,
        xhigh_min_think=2048,
    )
    assert masks.ce_mask[0, 7].item() is False
    assert masks.ce_mask[1, 7].item() is True

    # Capture PreludeCacheShard with teacher_topk=16, teacher_close_logprob, labels, think_mask, ce_mask
    shard_path = tmp_path / "pilot_prelude.safetensors"
    written = runner.capture_prelude_shard(
        shard_path,
        input_ids,
        think_mask=masks.think_mask,
        teacher_topk=16,
        labels=labels,
        ce_mask=masks.ce_mask,
        close_id=close_id,
        h_dtype=torch.float32,
        extra_meta={"split": "phase2_int_test"},
    )
    assert written.exists()

    # Verify raw safetensors storage dtypes (labels=I32, ce_mask=U8, teacher_close_logprob=F32)
    with safe_open(str(written), framework="pt", device="cpu") as sf:
        assert sf.get_slice("labels").get_dtype() == "I32"
        assert sf.get_slice("ce_mask").get_dtype() == "U8"
        assert sf.get_slice("teacher_close_logprob").get_dtype() == "F32"

    # Verify PreludeCacheShard read() / PreludeShardDataset roundtrip
    with PreludeCacheShard.open(written) as shard:
        assert shard.has_teacher_topk and shard.teacher_topk == 16
        assert shard.has_teacher_close_logprob
        assert shard.has_labels
        assert shard.has_ce_mask
        full_batch = shard.read()
        assert full_batch.labels is not None and torch.equal(full_batch.labels, labels)
        assert full_batch.ce_mask is not None and torch.equal(full_batch.ce_mask, masks.ce_mask)
        assert full_batch.teacher_close_logprob is not None
        assert full_batch.teacher_close_logprob.shape == (4, 12)

    # Analytical verification on a slightly perturbed adapter:
    # Compare PreludeCacheShard-based compute_sft_step_loss vs exact analytical CE + coarse_topk_kl
    # + full-ref_logits stop_guard + route_hinge_override
    with torch.no_grad():
        adapter_probe = FlashLoopAdapter(cfg)
        gen = torch.Generator().manual_seed(555)
        for p in adapter_probe.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.05)
        adapter_probe.mark_dirty()

    adapter_probe.train()
    probe_runner = FlashLoopTrainingRunner(
        cfg, adapter_probe, trunk, activation_checkpointing=False, gdn_chunk_size=4
    )
    with PreludeShardDataset(written, open_id=open_id, close_id=close_id) as ds_probe:
        s0 = ds_probe[0]
        step_ref = probe_runner.forward_step(
            adapter_probe,
            s0["input_ids"].unsqueeze(0),
            num_passes=2,
            labels=s0["labels"].unsqueeze(0),
            think_mask=s0["think_mask"].unsqueeze(0),
            h_prelude=s0["h_prelude"].unsqueeze(0),
            compute_ref_logits=True,
            compute_route_hinge=True,
        )
        step_fast = probe_runner.forward_step(
            adapter_probe,
            s0["input_ids"].unsqueeze(0),
            num_passes=2,
            labels=s0["labels"].unsqueeze(0),
            think_mask=s0["think_mask"].unsqueeze(0),
            h_prelude=s0["h_prelude"].unsqueeze(0),
            compute_ref_logits=False,
            compute_route_hinge=True,
        )
        assert step_fast.ref_logits is None
        assert step_ref.ref_logits is not None
        assert torch.allclose(step_fast.loop_logits, step_ref.loop_logits, atol=1e-6)

        # Compute via PreludeCacheShard path (ref_logits=None)
        loss_fast = compute_sft_step_loss(
            step_fast.loop_logits,
            s0["labels"].unsqueeze(0),
            ref_logits=None,
            teacher_topk_ids=s0["teacher_topk_ids"].unsqueeze(0),
            teacher_topk_logprobs=s0["teacher_topk_logprobs"].unsqueeze(0),
            ref_close_logprob=s0["teacher_close_logprob"].unsqueeze(0),
            input_ids=s0["input_ids"].unsqueeze(0),
            think_mask=s0["think_mask"].unsqueeze(0),
            ce_mask=s0["ce_mask"].unsqueeze(0),
            lam_kl=0.1,
            lam_stop=0.25,
            lam_route=0.05,
            route_hinge_override=step_fast.route_hinge_loss,
            close_id=close_id,
            open_id=open_id,
            shift_logits=True,
        )

        # Exact analytical values
        pred_logits = step_fast.loop_logits[:, :-1, :].float()
        tgt_lbl = s0["labels"].unsqueeze(0)[:, 1:]
        tgt_ce_m = s0["ce_mask"].unsqueeze(0)[:, 1:]
        valid_ce = tgt_ce_m & (tgt_lbl != -100)
        masked_tgt = torch.where(valid_ce, tgt_lbl, torch.full_like(tgt_lbl, -100))
        exact_ce = F.cross_entropy(
            pred_logits.reshape(-1, pred_logits.shape[-1]),
            masked_tgt.reshape(-1),
            ignore_index=-100,
        )
        sup_mask = tgt_lbl != -100
        exact_kl = coarse_topk_kl(
            pred_logits,
            s0["teacher_topk_ids"].unsqueeze(0)[:, :-1, :],
            s0["teacher_topk_logprobs"].unsqueeze(0)[:, :-1, :],
            mask=sup_mask,
        )
        exact_stop = compute_think_stop_kl_loss(
            pred_logits,
            step_ref.ref_logits[:, :-1, :],
            s0["think_mask"].unsqueeze(0)[:, :-1],
            close_id=close_id,
            mode="one_sided",
        )
        assert step_fast.route_hinge_loss is not None
        exact_route = step_fast.route_hinge_loss.float()
        exact_total = exact_ce + 0.1 * exact_kl + 0.25 * exact_stop + 0.05 * exact_route

        for val in (
            loss_fast.ce,
            loss_fast.kl_anchor,
            loss_fast.stop_guard,
            loss_fast.route_hinge,
            loss_fast.total,
        ):
            assert torch.isfinite(val).all().item()

        assert abs(float(loss_fast.ce.item()) - float(exact_ce.item())) < 1e-6
        assert abs(float(loss_fast.kl_anchor.item()) - float(exact_kl.item())) < 1e-6
        assert abs(float(loss_fast.stop_guard.item()) - float(exact_stop.item())) < 1e-6
        assert abs(float(loss_fast.route_hinge.item()) - float(exact_route.item())) < 1e-6
        assert abs(float(loss_fast.total.item()) - float(exact_total.item())) < 1e-6

    # Now run full 3-step run_sft_training directly from PreludeCacheShard!
    trunk.reset_call_counters()
    out_dir = tmp_path / "phase2_prelude_run"
    train_cfg = SFTTrainConfig(
        geometry="G0",
        passes=(2,),
        kv_mode="shared_prefix",
        lr=3e-3,
        warmup_steps=1,
        total_steps=3,
        grad_accum=2,
        lam_kl=0.1,
        lam_stop=0.25,
        lam_route=0.05,
        mem_floor_gib=0.0,
        open_id=open_id,
        close_id=close_id,
        prelude_shard=str(written),
        out_dir=str(out_dir),
        seed=42,
        device="cpu",
    )

    # Track every adapter parameter that receives a non-zero finite gradient across steps
    seen_nonzero_grad: Dict[str, bool] = {n: False for n, _ in adapter.named_parameters()}
    hooks = []
    for name, param in adapter.named_parameters():

        def _make_hook(pname: str):
            def _hook(grad: torch.Tensor) -> torch.Tensor:
                assert torch.isfinite(grad).all().item(), f"Non-finite grad on {pname}"
                if float(grad.abs().max().item()) > 0.0:
                    seen_nonzero_grad[pname] = True
                return grad

            return _hook

        hooks.append(param.register_hook(_make_hook(name)))

    try:
        res = run_sft_training(
            train_cfg,
            adapter=adapter,
            runner=runner,
            mem_available_fn=lambda: 64.0,
        )
    finally:
        for h in hooks:
            h.remove()

    assert res.exit_code == 0
    assert res.completed is True
    assert res.steps_run == 3
    assert res.last_step == 3

    # CRITICAL INVARIANT: L0..prelude and PLE NEVER ran during all 3 training steps!
    assert trunk.prelude_calls == 0
    assert trunk.total_ple_calls() == 0
    # And stock T=1 reference coda NEVER ran (coda ran strictly once per micro-batch = 3 * 2 * 4 = 24)!
    num_coda_layers = cfg.num_hidden_layers - cfg.core_end
    assert trunk.coda_calls == 3 * train_cfg.grad_accum * num_coda_layers

    # Loss decreased across 3 steps
    assert len(res.loss_history) == 3
    assert res.loss_history[-1] < res.loss_history[0]

    # Verify metrics.jsonl telemetry
    records = [
        json.loads(ln)
        for ln in res.metrics_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(records) == 3
    for rec in records:
        assert rec["prelude_skipped"] is True
        assert rec["expert_jaccard"] is not None
        assert 0.0 <= rec["expert_jaccard"] <= 1.0
        for k in ("ce_loss", "kl_anchor", "think_stop_loss", "route_hinge", "loss_total"):
            assert math.isfinite(rec[k])

    # Every adapter parameter active under kv_mode="shared_prefix" got non-zero finite gradients
    # (note: under shared_prefix, core QSA k_proj & v_proj LoRAs are intentionally skipped on p>=1!)
    qsa_core_steps = {
        lid - cfg.core_start
        for lid in range(cfg.core_start, cfg.core_end)
        if not cfg.layer_is_linear(lid)
    }
    for name, got_grad in seen_nonzero_grad.items():
        is_skipped_kv = any(
            f"core_steps.{st}.layer." in name
            and ("self_attn.k_proj" in name or "self_attn.v_proj" in name)
            for st in qsa_core_steps
        )
        # Also rem_delta slots > 0 and pass_delta slots > 0 are unused when passes=(2,) (only p_idx=0, rem_idx=0)
        if is_skipped_kv:
            continue
        assert got_grad, f"Adapter parameter {name} never received a non-zero gradient!"

    # Zero trunk parameters received gradients or mutated
    for name, p in trunk.named_parameters():
        assert p.requires_grad is False
        assert p.grad is None, f"Frozen trunk param {name} received a gradient!"
    for k, v0 in trunk_before.items():
        assert torch.equal(v0, trunk.state_dict()[k]), f"Frozen trunk tensor {k} mutated!"

    # Checkpoint saves and reloads bit-identically
    assert res.adapter_path.exists()
    info = inspect_checkpoint(res.adapter_path)
    assert info["config"] is not None
    reloaded = FlashLoopAdapter(info["config"])
    _, _, _ = load_adapter(res.adapter_path, adapter=reloaded, strict=True)
    for k, v in adapter.state_dict().items():
        assert torch.equal(v, reloaded.state_dict()[k]), f"Reload mismatch on {k}"


def test_cli_prelude_shard_and_resident_exl3_flags() -> None:
    parser = build_arg_parser()
    cfg_default = config_from_args(
        parser.parse_args(["--prelude-shard", "/tmp/pilot.safetensors", "--model-dir", "/tmp/m"])
    )
    assert cfg_default.prelude_shard == "/tmp/pilot.safetensors"
    assert cfg_default.resident_exl3 is True

    cfg_stream = config_from_args(
        parser.parse_args(["--prelude-shard", "/tmp/pilot.safetensors", "--stream-exl3"])
    )
    assert cfg_stream.resident_exl3 is False

    cfg_res = config_from_args(parser.parse_args(["--resident-exl3"]))
    assert cfg_res.resident_exl3 is True
    assert cfg_res.checkpoint_mode == "auto"
    assert cfg_res.unpad_sequences is True

    cfg_custom = config_from_args(
        parser.parse_args(
            ["--checkpoint-mode", "gdn", "--expert-chunk-size", "256", "--no-unpad"]
        )
    )
    assert cfg_custom.checkpoint_mode == "gdn"
    assert cfg_custom.expert_chunk_size == 256
    assert cfg_custom.unpad_sequences is False


def test_resident_exl3_dense_cache_and_identity_expert_fastpath(tmp_path: Path) -> None:
    """Verify ResidentEXL3Pack dense BF16 cache + identity-sorted expert fast path."""
    from training.fnq_heal_runner import _build_grouped_tile_schedule

    pack_dir = tmp_path / "cached_exl3_pack"
    _write_synthetic_exl3_pack(pack_dir, num_layers=2, num_experts=8)

    raw_pack = ResidentEXL3Pack(pack_dir, device="cpu", layer_start=1, layer_end=2, load_head=True)
    cached_pack = ResidentEXL3Pack(
        pack_dir,
        device="cpu",
        layer_start=1,
        layer_end=2,
        load_head=True,
        cache_dense_dtype=torch.bfloat16,
    )
    assert len(cached_pack._exl3) == 0
    lm_plain = cached_pack.get_plain("lm_head", dtype=torch.bfloat16)
    assert lm_plain is not None and lm_plain.dtype == torch.bfloat16
    lm_ref = raw_pack.linear("lm_head", dtype=torch.bfloat16)
    assert torch.equal(lm_plain, lm_ref)

    q_plain = cached_pack.get_plain(
        "model.language_model.layers.1.self_attn.q_proj", dtype=torch.bfloat16
    )
    assert q_plain is not None
    assert torch.equal(
        q_plain, raw_pack.linear("model.language_model.layers.1.self_attn.q_proj", torch.bfloat16)
    )

    # Full sorted identity [0..7] fast path matches shuffled/per-expert dequant bit-for-bit
    all_ids = torch.arange(8, dtype=torch.int64)
    batched_all = cached_pack.dequant_experts_batched(1, "gate_proj", all_ids, dtype=torch.float32)
    ref_all = torch.stack(
        [
            raw_pack.linear(f"model.language_model.layers.1.mlp.experts.{e}.gate_proj", torch.float32)
            for e in range(8)
        ],
        dim=0,
    )
    assert torch.equal(batched_all, ref_all)

    # Grouped GEMM tile schedule handles zero, small, exact-BM, and multi-tile counts
    tg, tm0, tmlen = _build_grouped_tile_schedule((0, 1, 16, 17, 33), bm=16, device="cpu")
    assert tg.tolist() == [1, 2, 3, 3, 4, 4, 4]
    assert tm0.tolist() == [0, 1, 17, 33, 34, 50, 66]
    assert tmlen.tolist() == [1, 16, 16, 1, 16, 16, 1]


def test_r1_think_end_trailing_slice_and_unpadding_exact_grad_parity(tmp_path: Path) -> None:
    """Verify R1 t_end trailing slice and B=1 unpadding produce exact identical losses & gradients."""
    from training.train_sft_gb10 import _trim_trailing_padding

    cfg = TinySyntheticFrozenTrunk.default_config(
        num_hidden_layers=12,
        core_start=4,
        core_end=8,
        coda_lora_layers=2,
        ple_layer_ids=(),
        kv_mode="shared_prefix",
        loop_span="think_only",
        num_passes=3,
        max_passes=4,
        t_max=3,
        vocab_size=64,
    )
    trunk = TinySyntheticFrozenTrunk(cfg, quantize_bits=4, seed=123)
    torch.manual_seed(456)
    adapter_a = FlashLoopAdapter(cfg)
    # Give adapter non-zero weights so extra passes produce strong non-trivial deltas & grads
    with torch.no_grad():
        for p in adapter_a.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    adapter_b = FlashLoopAdapter(cfg)
    adapter_b.load_state_dict(adapter_a.state_dict())

    # Sequence of length 16: prompt [0..2], <think> at 3..7, </think> + answer at 8..11, pad at 12..15
    S = 16
    open_id, close_id = 62, 63
    ids = torch.tensor(
        [[5, 6, 7, open_id, 10, 11, 12, 13, close_id, 20, 21, 22, 0, 0, 0, 0]],
        dtype=torch.long,
    )
    labels = torch.tensor(
        [[-100, -100, -100, open_id, 10, 11, 12, 13, close_id, 20, 21, 22, -100, -100, -100, -100]],
        dtype=torch.long,
    )
    masks = build_loss_masks(ids, labels, effort_bucket="low", open_id=open_id, close_id=close_id)

    runner_a = FlashLoopTrainingRunner(
        cfg, adapter_a, trunk, activation_checkpointing=False, gdn_chunk_size=4
    )
    runner_b = FlashLoopTrainingRunner(
        cfg, adapter_b, trunk, activation_checkpointing=False, gdn_chunk_size=4
    )

    h_pre = runner_a.run_prelude(ids)
    # Generate teacher stats on full padded sequence
    with torch.no_grad():
        out_t1 = runner_a.forward(h_prelude=h_pre, think_mask=masks.think_mask, num_passes=1)
        assert out_t1.logits is not None
        lp = F.log_softmax(out_t1.logits.float(), dim=-1)
        tk_lp, tk_ids = torch.topk(lp, 8, dim=-1)
        close_lp = lp[..., close_id]

    # Run A: full padded length 16 (still exercises R1 t_end=8 slicing vs Coda length 16)
    res_a = runner_a.forward_step(
        adapter_a,
        ids,
        num_passes=3,
        labels=labels,
        think_mask=masks.think_mask,
        h_prelude=h_pre,
        compute_ref_logits=False,
        compute_route_hinge=True,
    )
    loss_a = compute_sft_step_loss(
        res_a.loop_logits,
        labels,
        teacher_topk_ids=tk_ids,
        teacher_topk_logprobs=tk_lp,
        ref_close_logprob=close_lp,
        input_ids=ids,
        think_mask=masks.think_mask,
        ce_mask=masks.ce_mask,
        lam_kl=0.1,
        lam_stop=0.25,
        lam_route=0.05,
        route_hinge_override=res_a.route_hinge_loss,
        close_id=close_id,
        open_id=open_id,
    )
    loss_a.total.backward()

    # Run B: unpadded via _trim_trailing_padding (length 12 instead of 16!)
    (
        ids_u,
        lbl_u,
        hp_u,
        tm_u,
        cm_u,
        tki_u,
        tkl_u,
        clp_u,
    ) = _trim_trailing_padding(
        ids, labels, h_pre, masks.think_mask, masks.ce_mask, tk_ids, tk_lp, close_lp
    )
    assert ids_u.shape[1] == 12
    res_b = runner_b.forward_step(
        adapter_b,
        ids_u,
        num_passes=3,
        labels=lbl_u,
        think_mask=tm_u,
        h_prelude=hp_u,
        compute_ref_logits=False,
        compute_route_hinge=True,
    )
    loss_b = compute_sft_step_loss(
        res_b.loop_logits,
        lbl_u,
        teacher_topk_ids=tki_u,
        teacher_topk_logprobs=tkl_u,
        ref_close_logprob=clp_u,
        input_ids=ids_u,
        think_mask=tm_u,
        ce_mask=cm_u,
        lam_kl=0.1,
        lam_stop=0.25,
        lam_route=0.05,
        route_hinge_override=res_b.route_hinge_loss,
        close_id=close_id,
        open_id=open_id,
    )
    loss_b.total.backward()

    assert torch.allclose(res_a.loop_logits[:, :12], res_b.loop_logits, atol=1e-5, rtol=1e-5)
    assert abs(loss_a.metrics_dict["loss_total"] - loss_b.metrics_dict["loss_total"]) < 1e-5
    assert abs(loss_a.metrics_dict["ce_loss"] - loss_b.metrics_dict["ce_loss"]) < 1e-5
    assert abs(loss_a.metrics_dict["kl_anchor"] - loss_b.metrics_dict["kl_anchor"]) < 1e-5
    assert abs(loss_a.metrics_dict["think_stop_loss"] - loss_b.metrics_dict["think_stop_loss"]) < 1e-5
    assert abs(loss_a.metrics_dict["route_hinge"] - loss_b.metrics_dict["route_hinge"]) < 1e-5
    assert abs(res_a.extra_metrics["expert_jaccard"] - res_b.extra_metrics["expert_jaccard"]) < 1e-6

    for (na, pa), (nb, pb) in zip(adapter_a.named_parameters(), adapter_b.named_parameters()):
        assert na == nb
        if pa.grad is None:
            assert pb.grad is None, f"Unexpected grad on {nb}"
        else:
            assert pb.grad is not None, f"Missing grad on {nb}"
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5, rtol=1e-5), (
                f"Grad mismatch on {na}: max_abs={(pa.grad - pb.grad).abs().max().item()}"
            )
