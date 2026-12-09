"""Clean-room Apache-2.0 HF loop hook unit tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from backends.hf_loop_hook import (
    HFLoopConfig,
    HFLoopRuntime,
    discover_decoder_layers,
)
from flash_loop.config import ArchProfile
from flash_loop.kv_fp8 import measure_attention_kl_bf16_vs_fp8


# =============================================================================
# Clean-Room Apache-2.0 HF Loop Hook Tests (CPU)
# =============================================================================


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d: int, idx: int) -> None:
        super().__init__()
        self.idx = idx
        self.lin = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.lin.weight.copy_(torch.eye(d) * 0.01 * (idx + 1))

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        return h + self.lin(h), None


class _TinyMultimodalModel(nn.Module):
    """Mirrors multimodal Gemma-4 nesting (model.language_model.model.layers)."""

    def __init__(self, num_layers: int, d: int) -> None:
        super().__init__()
        inner = nn.Module()
        inner.layers = nn.ModuleList([_TinyDecoderLayer(d, i) for i in range(num_layers)])
        lm = nn.Module()
        lm.model = inner
        self.language_model = lm


def test_3c_hf_discover_layers_t1_exact_bypass_and_t2_loop(tmp_path: Path) -> None:
    d = 64
    num_layers = 8
    model = _TinyMultimodalModel(num_layers=num_layers, d=d)
    layers = discover_decoder_layers(model)
    assert len(layers) == num_layers

    arch = ArchProfile(
        arch_name="generic_hc1",
        num_hidden_layers=num_layers,
        hidden_size=d,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=1024,
        hc_count=1,
    )
    cfg = HFLoopConfig(
        arch=arch,
        num_passes=1,
        use_sm121_kernels=False,
        kv_fp8_enabled=True,
        lpc_cfg=HFLoopConfig.from_hf_config(
            {
                "model_type": "generic_hc1",
                "num_hidden_layers": num_layers,
                "hidden_size": d,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 1024,
            },
            lpc_dir=tmp_path / "lpc",
            suffix_draft=True,
        ).lpc_cfg,
        suffix_cfg=HFLoopConfig.from_hf_config(
            {
                "model_type": "generic_hc1",
                "num_hidden_layers": num_layers,
                "hidden_size": d,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 1024,
            },
            suffix_draft=True,
        ).suffix_cfg,
    )
    rt = HFLoopRuntime(cfg, rank=16)

    gen = torch.Generator(device="cpu").manual_seed(303)
    h0 = torch.randn((1, 4, d), generator=gen, dtype=torch.float32)

    # 1. T=1 bit-exact bypass
    ref = h0
    for lyr in layers:
        ref = lyr(ref)[0]
    out_t1 = rt.run_layers(layers, h0, lambda lyr, h, _p: lyr(h), num_passes=1)
    assert torch.equal(out_t1, ref)

    # 2. T=2 looped core execution
    with torch.no_grad():
        rt.entry_mixer.proj_a.normal_(0.0, 0.05, generator=gen)
        rt.entry_mixer.proj_b.normal_(0.0, 0.05, generator=gen)
        rt.entry_mixer.gate.fill_(0.25)
    out_t2 = rt.run_layers(layers, h0, lambda lyr, h, _p: lyr(h), num_passes=2)
    assert out_t2.shape == h0.shape
    assert not torch.equal(out_t2, out_t1)

    # 3. Track 6A FP8-E4M3 KV roundtrip & low attention KL
    q = torch.randn((1, 4, 16, 64), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((1, 2, 16, 64), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((1, 2, 16, 64), generator=gen, dtype=torch.bfloat16)
    comp = rt.compress_kv_fp8([(k, v)])
    assert comp[0][0].dtype == torch.float8_e4m3fn and comp[0][1].dtype == torch.float16
    decomp = rt.decompress_kv_fp8(comp)
    assert decomp[0][0].shape == k.shape
    # Expand KV heads for attention KL check
    k_rep = k.repeat_interleave(2, dim=1)
    v_rep = v.repeat_interleave(2, dim=1)
    kl_stats = measure_attention_kl_bf16_vs_fp8(q, k_rep, v_rep)
    assert kl_stats["mean_attn_kl"] <= 0.005

    # 4. Track 6C Cold-NVMe LPC save + POSIX_FADV_DONTNEED restore (0.0000 KL)
    toks = [10, 20, 30, 40, 50, 60]
    rec = rt.save_kv_to_lpc(toks, [(k, v)], model_fingerprint="tiny_hc1", kv_dtype="bf16")
    assert rec is not None
    loaded = rt.load_kv_from_lpc(toks + [70], model_fingerprint="tiny_hc1", kv_dtype="bf16", evict_page_cache=True)
    assert loaded is not None
    kv_back, meta, io_stats = loaded
    assert meta["num_layers"] == 1 and io_stats["bytes_read"] > 0
    assert torch.equal(kv_back[0][0], k) and torch.equal(kv_back[0][1], v)

    # 5. Track 5B Zero-KL Adaptive Suffix Copy-Draft
    pattern = [101, 102, 103, 104, 105, 106, 107, 108]
    prompt = pattern + [900, 901] + pattern[:4]

    def _oracle(seq: list[int]) -> int:
        # Repeat pattern deterministically
        last = seq[-1]
        if last in pattern:
            return pattern[(pattern.index(last) + 1) % len(pattern)]
        return pattern[0]

    gen_toks, st = rt.verify_suffix_draft_greedy(prompt, _oracle, max_new_tokens=8)
    assert gen_toks == [105, 106, 107, 108, 101, 102, 103, 104]
    assert st["suffix_hits"] >= 1 and st["suffix_tokens_accepted"] >= 4


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_gpu_3c_hf_hc1_sm121_entry_parity() -> None:
    d = 2560
    arch = ArchProfile(
        arch_name="gemma4_text",
        num_hidden_layers=42,
        hidden_size=d,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=262144,
        hc_count=1,
    )
    rt = HFLoopRuntime(HFLoopConfig(arch=arch, num_passes=2, use_sm121_kernels=True), rank=32)
    gen = torch.Generator(device="cpu").manual_seed(77)
    with torch.no_grad():
        rt.entry_mixer.proj_a.copy_(torch.randn((32, d), generator=gen) * 0.02)
        rt.entry_mixer.proj_b.copy_(torch.randn((d, 32), generator=gen) * 0.02)
        rt.entry_mixer.gate.fill_(0.35)
    h = torch.randn((1, 4, d), generator=gen).to(device="cuda", dtype=torch.bfloat16)
    y_sm121 = rt.entry_mixer.apply_entry(h, use_sm121=True)
    y_eager = rt.entry_mixer.apply_entry(h, use_sm121=False)
    cos = float(torch.nn.functional.cosine_similarity(y_sm121.float().reshape(-1), y_eager.float().reshape(-1), dim=0))
    assert cos >= 0.99999, f"HF hc=1 SM121 entry cos={cos}"
