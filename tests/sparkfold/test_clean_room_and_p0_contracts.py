"""Clean-room Apache-2.0 decoupling & P0 contract regression tests (CPU-safe)."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from backends import (
    LoopPassState,
    RegisteredEngineHooks,
    clear_engine_hooks,
    get_engine_hooks,
    register_engine_hooks,
)
from backends.qsa_draft_attn import resolve_guide_layer
from flash_loop import (
    ArchProfile,
    FlashLoopAdapter,
    LoopConfig,
    ReasoningTagProfile,
    SpecialTokenProfile,
    export_prefolded_sidecar,
    inspect_prefolded_sidecar,
    is_prefolded_sidecar,
    load_prefolded_sidecar,
    prefold_adapter,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

_FORBIDDEN_CLEAN_ROOM_PATTERNS = re.compile(
    r"qwen|deepseek|fnqcalib|ProgrammaticStreamSerialization|"
    r"/Users/|C:\\\\Users\\\\|"
    r"\b(?:248068|248069|248044|248046|248058|248059|248320)\b",
    re.IGNORECASE,
)


def test_clean_room_static_scrub_and_zero_engine_coupling() -> None:
    """Enforce zero hardcoded model-family names, user paths, magic token IDs, or legacy runners."""
    assert not (REPO_ROOT / "src" / "backends" / "fnq_heal_runner.py").exists()

    # Clean-room Apache-2.0 SparkFold surface inside src/ + C++20 headers in include/.
    scan_paths: list[Path] = []
    for sub in ("src/sparkfold", "src/flash_loop", "src/backends", "src/kernels", "include"):
        root_sub = REPO_ROOT / sub
        if not root_sub.exists():
            continue
        for p in sorted(root_sub.rglob("*")):
            if (
                p.is_file()
                and "__pycache__" not in p.parts
                and (
                    p.suffix in {".py", ".cu", ".cpp", ".h", ".hpp", ".cuh", ".toml"}
                    or p.name == "CMakeLists.txt"
                )
            ):
                scan_paths.append(p)
    kernel_bench = REPO_ROOT / "eval" / "bench_phase4_kernels.py"
    if kernel_bench.is_file():
        scan_paths.append(kernel_bench)

    hits: list[str] = []
    for path in scan_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            m = _FORBIDDEN_CLEAN_ROOM_PATTERNS.search(line)
            if m:
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {m.group(0)!r}")
    assert not hits, "Clean-room scrub violation(s):\n" + "\n".join(hits)

    # src/backends/ must never directly import tensorfold internals (inverted via EngineLayerHooks).
    for path in sorted((REPO_ROOT / "src" / "backends").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "import tensorfold" not in text and "from tensorfold" not in text, (
            f"{path.name} must stay decoupled from engine internals"
        )


@pytest.mark.parametrize("preset_name", ["gemma4", "gpt_oss", "inkling2_mini", "generic"])
def test_apache2_presets_hf_config_and_prefold_v2_kernel_layout_roundtrip(
    preset_name: str, tmp_path: Path
) -> None:
    """Every Apache-2.0 hc_count=1 preset builds, folds to v2 kernel layout, and matches eager math."""
    prof = ArchProfile.from_preset(preset_name)
    assert prof.hc_count == 1
    assert prof.num_hidden_layers >= 4

    # Construct a scaled-down HF config dict preserving the preset's exact structural family
    hf_dict = {
        "model_type": f"{preset_name}_tiny",
        "hidden_size": 64,
        "num_hidden_layers": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": 1024,
        "layer_types": ["full_attention"] * 8,
    }
    tiny_prof = ArchProfile.from_hf_config(hf_dict)
    assert tiny_prof.arch_name == f"{preset_name}_tiny"
    assert tiny_prof.hc_count == 1
    assert resolve_guide_layer(tiny_prof) == 6  # penultimate full-attention layer (generalizes 43/48)

    cfg = LoopConfig.from_arch_profile(
        tiny_prof,
        core_start=2,
        core_end=6,
        num_passes=3,
        entry_rank=16,
        mixer_rank=16,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
    )
    adapter = FlashLoopAdapter(cfg)
    gen = torch.Generator(device="cpu").manual_seed(1337)
    with torch.no_grad():
        for p in adapter.parameters():
            p.copy_(0.08 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    if adapter.workspace_entry is not None:
        adapter.workspace_entry.mark_dirty()
    for step in adapter.core_steps:
        step.mixer.mark_dirty()
    adapter.eval()

    # In-memory prefold AND disk v2 export/reload roundtrip must match bit-for-bit in kernel layout
    mem_sidecar = prefold_adapter(adapter, num_passes=3, dtype=torch.float32)
    out_path = tmp_path / f"{preset_name}_v2_T3.safetensors"
    export_prefolded_sidecar(adapter, out_path, num_passes=3, dtype=torch.float32, layout="kernel")
    assert is_prefolded_sidecar(out_path)
    meta = inspect_prefolded_sidecar(out_path)
    assert meta["format"] == "flash_loop_prefold_v2"
    assert meta["weight_layout"] == "kernel"
    assert meta["arch"] == f"{preset_name}_tiny"

    disk_sidecar = load_prefolded_sidecar(out_path, device="cpu")
    assert disk_sidecar.num_passes == 3

    # Verify numerical equivalence against FlashLoopAdapter eager math for pass p=1 (T=3)
    x_anchor = torch.randn((3, cfg.hc_hidden), generator=gen, dtype=torch.float32)
    s_prev = torch.randn((3, cfg.hc_hidden), generator=gen, dtype=torch.float32)

    with torch.no_grad():
        y_entry_ref = adapter.apply_entry(x_anchor, s_prev, pass_idx=1, num_passes=3)
        ent = disk_sidecar.get_pass(1).workspace_entry
        assert ent is not None
        assert ent.entry_a.shape == (cfg.entry_rank, 2 * cfg.hc_hidden)
        assert ent.entry_b.shape == (cfg.hc_hidden, cfg.entry_rank)
        a_rms = torch.sqrt(torch.mean(x_anchor * x_anchor, dim=-1, keepdim=True) + cfg.rms_norm_eps)
        s_inv = torch.rsqrt(torch.mean(s_prev * s_prev, dim=-1, keepdim=True) + cfg.rms_norm_eps)
        ns = (s_prev * s_inv) * ent.norm_s_weight
        na = (x_anchor / a_rms) * ent.norm_a_weight
        s_hat = ns * a_rms
        delta = F.linear(F.linear(torch.cat([ns, na], dim=-1), ent.entry_a), ent.entry_b)
        y_entry_folded = x_anchor + ent.gs_eff * (s_hat - x_anchor) + ent.gm_eff * delta
        assert float((y_entry_ref - y_entry_folded).abs().max()) < 1e-5

        y_mix_ref = adapter.apply_mixer(0, y_entry_ref, s_prev, pass_idx=1, num_passes=3)
        mix = disk_sidecar.get_pass(1).mixers[0]
        assert mix.mix_a.shape == (cfg.mixer_rank, cfg.hc_hidden)
        assert mix.mix_b.shape == (cfg.hc_hidden, cfg.mixer_rank)
        u = (s_prev * torch.rsqrt(torch.mean(s_prev * s_prev, dim=-1, keepdim=True) + cfg.rms_norm_eps)) * mix.norm_weight
        mix_delta = F.linear(F.linear(u, mix.mix_a), mix.mix_b)
        y_mix_folded = y_entry_ref + mix.dk_eff * y_entry_ref + mix.g_eff * mix_delta
        assert float((y_mix_ref - y_mix_folded).abs().max()) < 1e-5

        # Memory vs disk prefold sidecars must match identically
        mem_ent = mem_sidecar.get_pass(1).workspace_entry
        assert mem_ent is not None
        assert torch.equal(mem_ent.entry_a, ent.entry_a)
        assert torch.equal(mem_ent.entry_b, ent.entry_b)
        assert torch.equal(mem_ent.gs_eff, ent.gs_eff)


@pytest.mark.parametrize(
    "tag_profile",
    [
        ReasoningTagProfile.xml_default(),
        ReasoningTagProfile.gemma(),
        ReasoningTagProfile.gemma4(),
        ReasoningTagProfile.inkling(),
        ReasoningTagProfile.harmony(),
    ],
)
def test_special_token_profile_from_tokenizer_json_multi_family(
    tmp_path: Path, tag_profile: ReasoningTagProfile
) -> None:
    """Tokenizer-agnostic JSON loader resolves XML, Gemma, and Harmony reasoning tags without deps."""
    open_tok = tag_profile.think_start
    close_tok = tag_profile.think_end
    tok_json = {
        "model": {
            "vocab": {
                "\n": 10,
                "\n\n": 11,
                ".": 12,
                "```": 13,
                "<|endoftext|>": 2,
                "<|im_end|>": 3,
                open_tok: 40,
                close_tok: 41,
            }
        },
        "added_tokens": [
            {"id": 50, "content": tag_profile.tool_start},
            {"id": 51, "content": tag_profile.tool_end},
        ],
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    prof, vocab = SpecialTokenProfile.from_tokenizer_json(tmp_path, tags=tag_profile)
    assert prof.open_id == 40
    assert prof.close_id == 41
    assert prof.newline_id == 10
    assert prof.double_newline_id == 11
    assert prof.tool_open_id == 50
    assert prof.tool_close_id == 51
    assert 13 in prof.fence_ids
    assert vocab[open_tok] == 40


def test_arch_profile_from_config_json_nullable_moe_and_local_layer_ids(tmp_path: Path) -> None:
    """Verify ArchProfile.from_config_json handles nested text_config, null MoE fields, and local_layer_ids."""
    # Gemma-4 dense style (nested text_config with explicit null MoE fields)
    dense_cfg = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2560,
            "num_hidden_layers": 12,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "intermediate_size": 10240,
            "num_experts": None,
            "top_k_experts": None,
            "expert_intermediate_size": None,
            "layer_types": ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(12)],
        },
    }
    d1 = tmp_path / "dense_g4"
    d1.mkdir()
    (d1 / "config.json").write_text(json.dumps(dense_cfg), encoding="utf-8")
    p1 = ArchProfile.from_config_json(d1)
    assert p1.num_experts == 0 and p1.num_experts_per_tok == 0 and p1.full_attention_interval == 6

    # Native looped MoE style (n_routed_experts + local_layer_ids)
    moe_cfg = {
        "model_type": "inkling2_loop",
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 1152,
            "n_routed_experts": 128,
            "num_experts_per_tok": 8,
            "local_layer_ids": [i for i in range(24) if (i + 1) % 6 != 0],
        },
    }
    d2 = tmp_path / "loop_moe"
    d2.mkdir()
    (d2 / "config.json").write_text(json.dumps(moe_cfg), encoding="utf-8")
    p2 = ArchProfile.from_config_json(d2)
    assert p2.num_experts == 128 and p2.num_experts_per_tok == 8 and p2.full_attention_interval == 6
    assert resolve_guide_layer(p2) == 17


def test_engine_layer_hooks_registry_and_conditional_commit_state_machine() -> None:
    """Verify EngineLayerHooks registration lifecycle and LoopPassState conditional EchoLock commit."""
    prev = get_engine_hooks()
    try:
        clear_engine_hooks()
        assert get_engine_hooks() is None
        hooks = RegisteredEngineHooks(
            kv_factory=lambda *a, **kw: None,
            gdn_replay=lambda *a, **kw: None,
            embed=lambda *a, **kw: None,
            layer_forward=lambda *a, **kw: None,
            writeback=lambda *a, **kw: None,
            finish=lambda *a, **kw: None,
        )
        register_engine_hooks(hooks)
        assert get_engine_hooks() is hooks
    finally:
        clear_engine_hooks()
        if prev is not None:
            register_engine_hooks(prev)

    # LoopPassState conditional EchoLock commit state-machine (T=3 with 3 core GDN layers in 12L hybrid)
    ltypes = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 3
    arch = ArchProfile(
        arch_name="tiny_hybrid",
        adapter_spec="hybrid_gated_attn",
        hidden_size=32,
        hc_count=1,
        num_hidden_layers=12,
        full_attention_interval=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        num_experts=0,
        num_experts_per_tok=0,
        moe_intermediate_size=0,
        shared_expert_intermediate_size=0,
        vocab_size=256,
        layer_types=ltypes,
    )
    cfg = LoopConfig.from_arch_profile(
        arch, core_start=4, core_end=8, num_passes=3, kv_mode="shared_prefix", loop_span="think_only"
    )
    ls = LoopPassState(cfg, capacity=64, max_rows=4, device="cpu")
    assert ls.n_core_gdn == 3
    assert ls.n_extra_gdn == 6  # (T=3 -> 2 extra passes) x 3 core GDN layers

    # Simulate GDN seeded upon entering <think>, then EchoLock halting at pass 2 (converged=1)
    ls._gdn_synced_in_think = True
    conv_flag = torch.tensor([1], dtype=torch.int32)
    ls.set_pending_conditional_passes(3, [(2, conv_flag)], in_think=True)
    cur_before = list(ls.cur)
    ls.commit(R=1, keep=1)
    # Only Pass 1 (slots 0..2) flipped; Pass 2 (slots 3..5) untouched because EchoLock halted at 2!
    assert ls.cur[:3] == [1 - c for c in cur_before[:3]]
    assert ls.cur[3:] == cur_before[3:]
    # Still in <think> with extra pass ran -> _gdn_synced_in_think MUST remain True!
    assert ls._gdn_synced_in_think is True

    # Simulate EchoLock NOT halting (converged=0) -> all 3 passes (slots 0..3) commit
    conv_flag.zero_()
    ls.set_pending_conditional_passes(3, [(2, conv_flag)], in_think=True)
    cur_before2 = list(ls.cur)
    ls.commit(R=1, keep=1)
    assert ls.cur == [1 - c for c in cur_before2]
    assert ls._gdn_synced_in_think is True

    # Exiting <think> (in_think=False, passes_run=1) clears _gdn_synced_in_think
    ls.note_forward_passes(1, in_think=False)
    ls.commit(R=1, keep=1)
    assert ls._gdn_synced_in_think is False
