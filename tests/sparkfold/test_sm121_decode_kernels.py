"""CPU parity, static SM121 contract checks, and ready-to-run GPU parity tests for Phase 4 decode kernels."""

from __future__ import annotations

from pathlib import Path
import re
from typing import List

import pytest
import torch

from flash_loop.adapter import (
    FlashLoopAdapter,
    GroupedRMSNorm,
    HCCrossPassMixer,
    HCWorkspaceEntry,
    PassConditionedLoRA,
    rms_per_stream,
)
from flash_loop.config import LoopConfig
from flash_loop.guards import EarlyExitConfig, check_early_exit, outlier_guarded_loopcd_hidden
import kernels
from kernels.loader import (
    DEFAULT_EXTENSIONS_DIR,
    collect_python_dev_include_paths,
    create_echolock_conditional_graph,
    ensure_build_env,
    fused_echolock_early_exit_check,
    fused_echolock_set_conditional,
    fused_grouped_rmsnorm,
    fused_grouped_rmsnorm_bf16,
    fused_hc_cross_pass_mixer,
    fused_hc_cross_pass_mixer_from_module,
    fused_hc_norm_gate_mix_epilogue,
    fused_hc_workspace_entry,
    fused_hc_workspace_entry_and_mix,
    fused_hc_workspace_entry_from_module,
    fused_loopcd_hidden_blend,
    fused_pass_lora_add,
    fused_pass_lora_add_from_module,
    get_decode_cuda_cflags,
    get_extensions_dir,
    load_batched_lora,
    load_hc_loop_mix,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = Path(kernels.__file__).resolve().parent

FORBIDDEN_PDL_TOKENS = (
    "griddepcontrol",
    "launch_dependents",
    "cudaLaunchAttributeProgrammaticStreamSerialization",
    "cudaTriggerProgrammaticLaunchCompletion",
)


def _atol_for(dtype: torch.dtype) -> float:
    return 1e-5 if dtype == torch.float32 else 2e-2


def _make_dirty_entry(hidden_size: int = 64, hc_count: int = 4, rank: int = 16, max_extra: int = 3) -> HCWorkspaceEntry:
    gen = torch.Generator().manual_seed(1234)
    mod = HCWorkspaceEntry(hidden_size=hidden_size, hc_count=hc_count, rank=rank, max_extra_passes=max_extra)
    with torch.no_grad():
        mod.norm_s.weight.copy_(0.5 + torch.rand(mod.hc_hidden, generator=gen))
        mod.norm_a.weight.copy_(0.5 + torch.rand(mod.hc_hidden, generator=gen))
        mod.entry_a.copy_(torch.randn(mod.entry_a.shape, generator=gen) * 0.05)
        mod.entry_b.copy_(torch.randn(mod.entry_b.shape, generator=gen) * 0.05)
        mod.g_state_base.copy_(torch.randn(mod.hc_hidden, generator=gen) * 0.25)
        mod.g_mix_base.copy_(torch.randn(mod.hc_hidden, generator=gen) * 0.25)
        if mod.has_pass_gates:
            mod.g_state_pass.copy_(torch.randn(mod.g_state_pass.shape, generator=gen) * 0.15)
            mod.g_state_rem.copy_(torch.randn(mod.g_state_rem.shape, generator=gen) * 0.15)
            mod.g_mix_pass.copy_(torch.randn(mod.g_mix_pass.shape, generator=gen) * 0.15)
            mod.g_mix_rem.copy_(torch.randn(mod.g_mix_rem.shape, generator=gen) * 0.15)
    mod.mark_dirty()
    mod.eval()
    return mod


def _make_dirty_mixer(hidden_size: int = 64, hc_count: int = 4, rank: int = 16, max_extra: int = 3) -> HCCrossPassMixer:
    gen = torch.Generator().manual_seed(5678)
    mod = HCCrossPassMixer(hidden_size=hidden_size, hc_count=hc_count, rank=rank, max_extra_passes=max_extra)
    with torch.no_grad():
        mod.norm.weight.copy_(0.5 + torch.rand(mod.hc_hidden, generator=gen))
        mod.mix_a.copy_(torch.randn(mod.mix_a.shape, generator=gen) * 0.05)
        mod.mix_b.copy_(torch.randn(mod.mix_b.shape, generator=gen) * 0.05)
        mod.gamma.copy_(torch.randn(mod.hc_hidden, generator=gen) * 0.25)
        mod.delta_kappa.copy_(torch.randn(mod.hc_hidden, generator=gen) * 0.10)
        if mod.has_pass_gates:
            mod.gamma_pass.copy_(torch.randn(mod.gamma_pass.shape, generator=gen) * 0.15)
            mod.gamma_rem.copy_(torch.randn(mod.gamma_rem.shape, generator=gen) * 0.15)
            mod.dkappa_pass.copy_(torch.randn(mod.dkappa_pass.shape, generator=gen) * 0.05)
            mod.dkappa_rem.copy_(torch.randn(mod.dkappa_rem.shape, generator=gen) * 0.05)
    mod.mark_dirty()
    mod.eval()
    return mod


def _make_dirty_lora(
    in_features: int = 64,
    out_features: int = 96,
    rank: int = 16,
    max_extra: int = 3,
    *,
    fp32_eval: bool = True,
) -> PassConditionedLoRA:
    gen = torch.Generator().manual_seed(9012)
    lora = PassConditionedLoRA(
        in_features=in_features,
        out_features=out_features,
        rank=rank,
        alpha=32.0,
        max_extra_passes=max_extra,
        fp32_eval=fp32_eval,
    )
    with torch.no_grad():
        lora.lora_a.copy_(torch.randn(lora.lora_a.shape, generator=gen) * 0.1)
        lora.lora_b.copy_(torch.randn(lora.lora_b.shape, generator=gen) * 0.1)
        if lora.has_pass_gates:
            lora.pass_delta.copy_(torch.randn(lora.pass_delta.shape, generator=gen) * 0.2)
            lora.rem_delta.copy_(torch.randn(lora.rem_delta.shape, generator=gen) * 0.2)
    lora.eval()
    return lora


# =============================================================================
# 1. Static Source & Build Contract Tests
# =============================================================================


def test_cuda_and_cpp_sources_exist_and_have_clean_sm121_contracts():
    expected_bindings = {
        "sm121_hc_loop_mix": [
            "fused_grouped_rmsnorm_bf16",
            "fused_hc_norm_gate_mix_epilogue",
            "fused_hc_workspace_entry_and_mix",
            "fused_hc_cross_pass_mixer",
        ],
        "sm121_batched_lora": [
            "fused_pass_lora_add",
            "fused_echolock_early_exit_check",
            "fused_loopcd_hidden_blend",
        ],
    }

    for stem, funcs in expected_bindings.items():
        cpp_path = KERNELS_DIR / f"{stem}.cpp"
        cu_path = KERNELS_DIR / f"{stem}.cu"
        assert cpp_path.is_file(), f"Missing {cpp_path}"
        assert cu_path.is_file(), f"Missing {cu_path}"

        cpp_src = cpp_path.read_text(encoding="utf-8")
        cu_src = cu_path.read_text(encoding="utf-8")

        assert "#include <torch/extension.h>" in cpp_src
        assert "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)" in cpp_src
        assert "#include <ATen/cuda/CUDAContext.h>" in cu_src
        assert "C10_CUDA_KERNEL_LAUNCH_CHECK();" in cu_src
        assert "c10::nullopt" not in cpp_src, "Use py::none() for pybind11 optional defaults, not c10::nullopt"

        for forbidden in FORBIDDEN_PDL_TOKENS:
            assert forbidden not in cpp_src, f"Forbidden PDL token {forbidden!r} in {cpp_path}"
            assert forbidden not in cu_src, f"Forbidden PDL token {forbidden!r} in {cu_path}"

        for fn in funcs:
            assert re.search(rf'm\.def\(\s*"{re.escape(fn)}"\s*,\s*&{re.escape(fn)}', cpp_src), (
                f"{cpp_path} missing pybind11 binding for {fn}"
            )
            assert f"{fn}_cuda(" in cpp_src, f"{cpp_path} missing forward declaration for {fn}_cuda"
            assert f"{fn}_cuda(" in cu_src, f"{cu_path} missing implementation for {fn}_cuda"


def test_loader_isolation_and_flags(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FLASH_LOOP_EXTENSIONS_DIR", raising=False)
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    assert DEFAULT_EXTENSIONS_DIR == REPO_ROOT / "build" / "torch-ext-loop"

    # Refuse inheriting an unrelated torch-ext-cand cache
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", "/tmp/external/build/torch-ext-cand0")
    assert get_extensions_dir() == DEFAULT_EXTENSIONS_DIR

    # Custom override via env works
    custom = REPO_ROOT / "build" / "torch-ext-loop-custom"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(custom))
    assert get_extensions_dir() == custom

    # Compiler flags: -O3 + exact IEEE div/sqrt + sm_121, ZERO --use_fast_math
    flags = get_decode_cuda_cflags(arch=(12, 1))
    assert "-O3" in flags
    assert "--prec-div=true" in flags
    assert "--prec-sqrt=true" in flags
    assert "-gencode=arch=compute_121,code=sm_121" in flags
    assert not any("use_fast_math" in f or "fast_math" in f for f in flags)

    # python-dev include path discovery via sysconfig (zero hardcoded user paths)
    inc = collect_python_dev_include_paths()
    assert isinstance(inc, list)
    assert all(Path(p).is_dir() for p in inc)

    # ensure_build_env sets TORCH_EXTENSIONS_DIR & CPATH without touching CUDA
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    info = ensure_build_env()
    assert info["extensions_dir"] == DEFAULT_EXTENSIONS_DIR

    # Package re-exports match loader
    assert kernels.fused_grouped_rmsnorm is fused_grouped_rmsnorm
    assert kernels.fused_grouped_rmsnorm_bf16 is fused_grouped_rmsnorm_bf16
    assert kernels.fused_hc_workspace_entry_and_mix is fused_hc_workspace_entry_and_mix
    assert kernels.fused_pass_lora_add is fused_pass_lora_add
    assert kernels.fused_echolock_early_exit_check is fused_echolock_early_exit_check
    assert kernels.fused_loopcd_hidden_blend is fused_loopcd_hidden_blend


def test_cpu_lazy_loaders_never_trigger_build():
    if not torch.cuda.is_available():
        assert load_hc_loop_mix(build_if_missing=False) is None
        assert load_batched_lora(build_if_missing=False) is None


# =============================================================================
# 2. CPU Reference Parity Tests vs flash_loop.adapter & flash_loop.guards
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 4, 16])
def test_grouped_rmsnorm_parity_cpu(dtype: torch.dtype, rows: int):
    gen = torch.Generator().manual_seed(101 + rows)
    hc_count, d = 4, 64
    h_dim = hc_count * d
    mod = GroupedRMSNorm(h_dim, d, eps=1e-6)
    with torch.no_grad():
        mod.weight.copy_(0.5 + torch.rand(h_dim, generator=gen))
    x = (torch.randn(rows, h_dim, generator=gen) * 1.5).to(dtype)

    ref = mod(x)
    got = fused_grouped_rmsnorm_bf16(x, mod.weight, eps=mod.eps, hc_count=hc_count, use_cuda_kernel=False)

    assert got.dtype == dtype
    assert got.shape == x.shape
    torch.testing.assert_close(got.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 8, 16])
@pytest.mark.parametrize("pass_ctx", [(None, None), (0, 1), (2, 0)])
def test_hc_workspace_entry_parity_cpu(dtype: torch.dtype, rows: int, pass_ctx):
    gen = torch.Generator().manual_seed(202 + rows)
    mod = _make_dirty_entry(hidden_size=64, hc_count=4, rank=16, max_extra=3)
    anchor = (torch.randn(rows, mod.hc_hidden, generator=gen) * 1.2).to(dtype)
    s_prev = (torch.randn(rows, mod.hc_hidden, generator=gen) * 1.2).to(dtype)
    p_idx, rem_idx = pass_ctx

    ref = mod(anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx)
    got = fused_hc_workspace_entry_from_module(
        mod, anchor, s_prev, p_idx=p_idx, rem_idx=rem_idx, use_cuda_kernel=False
    )

    assert got.dtype == dtype
    assert got.shape == anchor.shape
    torch.testing.assert_close(got.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)

    # Also test direct streaming epilogue parity
    af, sf = anchor.float(), s_prev.float()
    ns = mod.norm_s(sf)
    na = mod.norm_a(af)
    s_hat = ns * rms_per_stream(af, mod.hc_count, eps=mod.eps)
    delta = (torch.cat([ns, na], dim=-1) @ mod.entry_a.t()) @ mod.entry_b.t()
    got_epi = fused_hc_norm_gate_mix_epilogue(
        anchor,
        delta,
        mod.g_state_base,
        mod.g_mix_base,
        s_hat=s_hat,
        gate_a_pass=mod.g_state_pass if p_idx is not None else None,
        gate_a_rem=mod.g_state_rem if rem_idx is not None else None,
        gate_b_pass=mod.g_mix_pass if p_idx is not None else None,
        gate_b_rem=mod.g_mix_rem if rem_idx is not None else None,
        p_idx=p_idx,
        rem_idx=rem_idx,
        is_workspace_entry=True,
        use_cuda_kernel=False,
    )
    torch.testing.assert_close(got_epi.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 8, 16])
@pytest.mark.parametrize("pass_ctx", [(None, None), (0, 2), (1, 1)])
def test_hc_cross_pass_mixer_parity_cpu(dtype: torch.dtype, rows: int, pass_ctx):
    gen = torch.Generator().manual_seed(303 + rows)
    mod = _make_dirty_mixer(hidden_size=64, hc_count=4, rank=16, max_extra=3)
    x = (torch.randn(rows, mod.hc_hidden, generator=gen) * 1.1).to(dtype)
    m_prev = (torch.randn(rows, mod.hc_hidden, generator=gen) * 1.1).to(dtype)
    p_idx, rem_idx = pass_ctx

    ref = mod(x, m_prev, p_idx=p_idx, rem_idx=rem_idx)
    got = fused_hc_cross_pass_mixer_from_module(
        mod, x, m_prev, p_idx=p_idx, rem_idx=rem_idx, use_cuda_kernel=False
    )

    assert got.dtype == dtype
    assert got.shape == x.shape
    torch.testing.assert_close(got.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)

    # Also test direct streaming epilogue parity
    u = mod.norm(m_prev.float())
    delta = (u @ mod.mix_a.t()) @ mod.mix_b.t()
    got_epi = fused_hc_norm_gate_mix_epilogue(
        x,
        delta,
        mod.delta_kappa,
        mod.gamma,
        gate_a_pass=mod.dkappa_pass if p_idx is not None else None,
        gate_a_rem=mod.dkappa_rem if rem_idx is not None else None,
        gate_b_pass=mod.gamma_pass if p_idx is not None else None,
        gate_b_rem=mod.gamma_rem if rem_idx is not None else None,
        p_idx=p_idx,
        rem_idx=rem_idx,
        is_workspace_entry=False,
        use_cuda_kernel=False,
    )
    torch.testing.assert_close(got_epi.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("rank", [16, 32])
def test_pass_conditioned_lora_slice_add_parity_cpu(dtype: torch.dtype, rows: int, rank: int):
    gen = torch.Generator().manual_seed(404 + rows + rank)
    in_dim, out_dim, pad_left, pad_right = 64, 96, 32, 48
    lora = _make_dirty_lora(in_features=in_dim, out_features=out_dim, rank=rank, max_extra=3, fp32_eval=True)

    x = (torch.randn(rows, in_dim, generator=gen) * 0.8).to(dtype)
    # Static SparkFold-like buffer with extra rows and trailing untouched columns (e.g. b.pa / buf.logits)
    y_base = (torch.randn(rows + 3, pad_left + out_dim + pad_right, generator=gen) * 0.5).to(dtype)
    y_ref = y_base.clone()
    y_got = y_base.clone()

    d_ref = lora.delta(x, p_idx=1, rem_idx=0, out_dtype=dtype)
    assert d_ref is not None
    y_ref[:rows, pad_left : pad_left + out_dim] = y_ref[:rows, pad_left : pad_left + out_dim] + d_ref

    fused_pass_lora_add_from_module(
        y_got, x, lora, p_idx=1, rem_idx=0, out_offset=pad_left, use_cuda_kernel=False
    )

    torch.testing.assert_close(
        y_got[:rows, pad_left : pad_left + out_dim].float(),
        y_ref[:rows, pad_left : pad_left + out_dim].float(),
        atol=_atol_for(dtype),
        rtol=0.0,
    )
    # Leading cols, trailing cols (indexer / shared gate), and extra rows strictly untouched!
    assert torch.equal(y_got[:, :pad_left], y_base[:, :pad_left])
    assert torch.equal(y_got[:, pad_left + out_dim :], y_base[:, pad_left + out_dim :])
    assert torch.equal(y_got[rows:, :], y_base[rows:, :])

    # Also test scalar scale_vec and 3D split branch buffer y [SK, M_y, D]
    y3_base = (torch.randn(2, rows + 1, out_dim, generator=gen) * 0.5).to(dtype)
    y3_got = y3_base.clone()
    fused_pass_lora_add(
        y3_got, x, lora.lora_a, lora.lora_b, scale_vec=0.75, scale=2.0, out_offset=0, use_cuda_kernel=False
    )
    expected_d = ((x.float() @ lora.lora_a.t()) * 1.5) @ lora.lora_b.t()
    y3_ref = y3_base.clone()
    y3_ref[0, :rows] = (y3_ref[0, :rows].float() + expected_d).to(dtype)
    torch.testing.assert_close(y3_got.float(), y3_ref.float(), atol=_atol_for(dtype), rtol=0.0)
    assert torch.equal(y3_got[1], y3_base[1])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_echolock_early_exit_parity_cpu(dtype: torch.dtype):
    gen = torch.Generator().manual_seed(505)
    h_prev = (torch.randn(4, 256, generator=gen) * 2.0).to(dtype)

    # Case 1: Converged step (small perturbation)
    h_cur_small = (h_prev.float() + 0.05 * torch.randn(4, 256, generator=gen)).to(dtype)
    out_conv = torch.full((1,), -1, dtype=torch.int32)
    out_ratio = torch.full((1,), -1.0, dtype=torch.float32)

    fused_echolock_early_exit_check(
        h_cur_small, h_prev, tau=0.25, out_converged=out_conv, out_ratio=out_ratio, cos_min=0.85, use_cuda_kernel=False
    )
    cfg = EarlyExitConfig(tau=0.25, min_passes=2, max_passes=6, cos_min=0.85, burst_thresh=1e9, use_clean_ratio=False)
    dec = check_early_exit(h_prev, h_cur_small, passes_run=2, config=cfg)

    assert int(out_conv.item()) == (1 if dec.should_halt else 0)
    assert abs(float(out_ratio.item()) - dec.rel_step) <= 1e-5

    # Case 2: Diverged step (large perturbation)
    h_cur_big = (h_prev.float() + 2.5 * torch.randn(4, 256, generator=gen)).to(dtype)
    fused_echolock_early_exit_check(
        h_cur_big, h_prev, tau=0.25, out_converged=out_conv, out_ratio=out_ratio, cos_min=0.85, use_cuda_kernel=False
    )
    dec_big = check_early_exit(h_prev, h_cur_big, passes_run=2, config=cfg)
    assert int(out_conv.item()) == 0
    assert dec_big.should_halt is False
    assert abs(float(out_ratio.item()) - dec_big.rel_step) <= 1e-5

    # Case 3: Exact denominator guard max(||h_prev||_2, 1e-6) on all-zero prev
    z = torch.zeros(2, 64, dtype=dtype)
    c = torch.full((2, 64), 1e-3, dtype=dtype)
    conv_z, ratio_z = fused_echolock_early_exit_check(c, z, tau=0.25, use_cuda_kernel=False)
    expected_ratio = float(torch.linalg.vector_norm(c.float()).item() / 1e-6)
    assert int(conv_z.item()) == 0
    assert abs(float(ratio_z.item()) - expected_ratio) / max(expected_ratio, 1.0) <= 1e-5


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("rms_match", [True, False])
@pytest.mark.parametrize("outlier_thresh", [8.0, 0.0])
def test_loopcd_hidden_blend_parity_cpu(dtype: torch.dtype, rms_match: bool, outlier_thresh: float):
    gen = torch.Generator().manual_seed(606)
    # Note: stream dim d must satisfy sqrt(d) > outlier_thresh (sqrt(256) = 16 > 8.0) for single-channel outliers
    rows, hc_count, d = 6, 4, 256
    h_dim = hc_count * d
    h_prev = (torch.randn(rows, h_dim, generator=gen) * 1.0).to(dtype)
    h_curr = (h_prev.float() + 0.3 * torch.randn(rows, h_dim, generator=gen)).to(dtype)
    # Inject massive outlier channels in distinct streams
    h_curr[0, 3] = 40.0
    h_curr[1, d + 7] = -55.0
    h_curr[2, 3 * d + 11] = 60.0

    thinking = torch.tensor([True, True, True, False, True, False], dtype=torch.bool)
    beta = 0.15

    ref, ref_info = outlier_guarded_loopcd_hidden(
        h_curr,
        h_prev,
        beta=beta,
        rms_match_enabled=rms_match,
        outlier_rms_thresh=outlier_thresh,
        hc_count=hc_count,
        per_stream_outlier=True,
        thinking=thinking,
        eps=1e-6,
    )
    got = fused_loopcd_hidden_blend(
        h_curr,
        h_prev,
        beta=beta,
        rms_match=rms_match,
        outlier_thresh=outlier_thresh,
        hc_count=hc_count,
        eps=1e-6,
        per_stream_outlier=True,
        per_stream_rms_match=False,
        thinking_mask=thinking,
        use_cuda_kernel=False,
    )

    assert got.dtype == dtype
    assert got.shape == h_curr.shape
    torch.testing.assert_close(got.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)
    # Non-thinking rows strictly bit-identical to h_curr
    assert torch.equal(got[~thinking], h_curr[~thinking])
    # Outlier channels strictly bit-identical when outlier_thresh > 0
    if outlier_thresh > 0.0:
        assert ref_info["outlier_count"] >= 3
        assert got[0, 3].item() == h_curr[0, 3].item()
        assert got[1, d + 7].item() == h_curr[1, d + 7].item()
        assert got[2, 3 * d + 11].item() == h_curr[2, 3 * d + 11].item()

    # Verify parity with FlashLoopAdapter.apply_loop_cd as well
    cfg = LoopConfig.make_tiny(
        hidden_size=d,
        hc_count=hc_count,
        loopcd_beta=beta,
        loopcd_rms_match=rms_match,
        loopcd_outlier_rms_thresh=outlier_thresh,
        loopcd_per_stream_outlier=True,
    )
    adapter = FlashLoopAdapter(cfg)
    adapter.eval()
    ref_adapter = adapter.apply_loop_cd([h_prev, h_curr], thinking=thinking)
    torch.testing.assert_close(got.float(), ref_adapter.float(), atol=_atol_for(dtype), rtol=0.0)


def test_hc_pristine_zero_init_and_lora_bf16_eval_and_loopcd_edge_cases_cpu():
    gen = torch.Generator().manual_seed(707)

    # Pristine zero-init HCWorkspaceEntry & HCCrossPassMixer preserve input bit-for-bit
    entry = HCWorkspaceEntry(hidden_size=32, hc_count=4, rank=8, max_extra_passes=2).eval()
    mixer = HCCrossPassMixer(hidden_size=32, hc_count=4, rank=8, max_extra_passes=2).eval()
    a = torch.randn(2, 128, generator=gen).to(torch.bfloat16)
    s = torch.randn(2, 128, generator=gen).to(torch.bfloat16)
    assert torch.equal(
        fused_hc_workspace_entry_from_module(entry, a, s, p_idx=0, rem_idx=1, use_cuda_kernel=False),
        a,
    )
    assert torch.equal(
        fused_hc_cross_pass_mixer_from_module(mixer, a, s, p_idx=0, rem_idx=1, use_cuda_kernel=False),
        a,
    )

    # PassConditionedLoRA BF16 eval mode (fp32_eval=False) matches within BF16 tolerance
    lora_bf16 = _make_dirty_lora(in_features=64, out_features=96, rank=16, max_extra=2, fp32_eval=False)
    x = (torch.randn(4, 64, generator=gen) * 0.5).to(torch.bfloat16)
    y_base = (torch.randn(4, 128, generator=gen) * 0.5).to(torch.bfloat16)
    y_ref = y_base.clone()
    d_ref = lora_bf16.delta(x, p_idx=0, rem_idx=1, out_dtype=torch.bfloat16)
    assert d_ref is not None
    y_ref[:, 16:112] = y_ref[:, 16:112] + d_ref
    y_got = y_base.clone()
    fused_pass_lora_add_from_module(y_got, x, lora_bf16, p_idx=0, rem_idx=1, out_offset=16, use_cuda_kernel=False)
    torch.testing.assert_close(y_got.float(), y_ref.float(), atol=2e-2, rtol=0.0)

    # LoopCD-Hidden beta=0 and thinking_mask=False preserve h_curr bit-for-bit
    hc_curr = torch.randn(3, 128, generator=gen).to(torch.bfloat16)
    hc_prev = torch.randn(3, 128, generator=gen).to(torch.bfloat16)
    assert torch.equal(
        fused_loopcd_hidden_blend(hc_curr, hc_prev, beta=0.0, use_cuda_kernel=False), hc_curr
    )
    assert torch.equal(
        fused_loopcd_hidden_blend(hc_curr, hc_prev, beta=0.2, thinking_mask=False, use_cuda_kernel=False), hc_curr
    )
    # Per-stream RMS match mode produces finite aligned outputs preserving per-stream RMS
    out_ps = fused_loopcd_hidden_blend(
        hc_curr.float(),
        hc_prev.float(),
        beta=0.2,
        rms_match=True,
        outlier_thresh=0.0,
        hc_count=4,
        per_stream_rms_match=True,
        use_cuda_kernel=False,
    )
    rms_in = rms_per_stream(hc_curr.float(), 4, eps=1e-6)
    rms_out = rms_per_stream(out_ps, 4, eps=1e-6)
    torch.testing.assert_close(rms_out, rms_in, atol=1e-4, rtol=1e-4)


# =============================================================================
# 3. Ready-to-Run SM121 GPU Parity Tests (run by coordinator after compilation)
# =============================================================================

_GPU_SKIP = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device not visible (CPU-only run during live GB10 training window)",
)


def _require_built_extensions():
    hc = load_hc_loop_mix(build_if_missing=False)
    lora = load_batched_lora(build_if_missing=False)
    if hc is None or lora is None:
        pytest.skip("SM121 decode CUDA extensions not compiled yet; run build_all_decode_extensions() first")
    return hc, lora


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_sm121_grouped_rmsnorm_parity(rows: int, dtype: torch.dtype):
    _require_built_extensions()
    hc_count, d = 4, 2560
    h_dim = hc_count * d
    mod = GroupedRMSNorm(h_dim, d, eps=1e-6).cuda()
    with torch.no_grad():
        mod.weight.copy_(0.5 + torch.rand(h_dim, device="cuda"))
    x = (torch.randn(rows, h_dim, device="cuda") * 1.5).to(dtype)

    ref = mod(x)
    got = fused_grouped_rmsnorm_bf16(x, mod.weight, eps=mod.eps, hc_count=hc_count, use_cuda_kernel=True)
    torch.testing.assert_close(got.float(), ref.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_sm121_hc_entry_and_mixer_parity(rows: int, dtype: torch.dtype):
    _require_built_extensions()
    entry = _make_dirty_entry(hidden_size=2560, hc_count=4, rank=128, max_extra=3).cuda()
    mixer = _make_dirty_mixer(hidden_size=2560, hc_count=4, rank=128, max_extra=3).cuda()

    anchor = (torch.randn(rows, entry.hc_hidden, device="cuda") * 1.1).to(dtype)
    s_prev = (torch.randn(rows, entry.hc_hidden, device="cuda") * 1.1).to(dtype)

    ref_e = entry(anchor, s_prev, p_idx=1, rem_idx=0)
    got_e = fused_hc_workspace_entry_from_module(
        entry, anchor, s_prev, p_idx=1, rem_idx=0, use_cuda_kernel=True
    )
    torch.testing.assert_close(got_e.float(), ref_e.float(), atol=_atol_for(dtype), rtol=0.0)

    ref_m = mixer(anchor, s_prev, p_idx=1, rem_idx=0)
    got_m = fused_hc_cross_pass_mixer_from_module(
        mixer, anchor, s_prev, p_idx=1, rem_idx=0, use_cuda_kernel=True
    )
    torch.testing.assert_close(got_m.float(), ref_m.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("rows", [1, 8, 16])
@pytest.mark.parametrize("rank", [16, 32])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_sm121_pass_lora_slice_add_parity(rows: int, rank: int, dtype: torch.dtype):
    _require_built_extensions()
    in_dim, out_dim, offset, trail = 2560, 512, 128, 64
    lora = _make_dirty_lora(in_features=in_dim, out_features=out_dim, rank=rank, max_extra=3, fp32_eval=True).cuda()
    x = (torch.randn(rows, in_dim, device="cuda") * 0.7).to(dtype)
    y_base = (torch.randn(rows + 2, offset + out_dim + trail, device="cuda") * 0.5).to(dtype)
    y_ref = y_base.clone()
    y_got = y_base.clone()

    d_ref = lora.delta(x, p_idx=0, rem_idx=1, out_dtype=dtype)
    assert d_ref is not None
    y_ref[:rows, offset : offset + out_dim] = y_ref[:rows, offset : offset + out_dim] + d_ref

    fused_pass_lora_add_from_module(
        y_got, x, lora, p_idx=0, rem_idx=1, out_offset=offset, use_cuda_kernel=True
    )

    torch.testing.assert_close(
        y_got[:rows, offset : offset + out_dim].float(),
        y_ref[:rows, offset : offset + out_dim].float(),
        atol=_atol_for(dtype),
        rtol=1e-2 if dtype == torch.bfloat16 else 0.0,
    )
    assert torch.equal(y_got[:, :offset], y_base[:, :offset])
    assert torch.equal(y_got[:, offset + out_dim :], y_base[:, offset + out_dim :])
    assert torch.equal(y_got[rows:, :], y_base[rows:, :])


@pytest.mark.gpu
@_GPU_SKIP
@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_gpu_sm121_echolock_and_loopcd_parity(rows: int, dtype: torch.dtype):
    _require_built_extensions()
    hc_count, d = 4, 2560
    h_dim = hc_count * d
    h_prev = (torch.randn(rows, h_dim, device="cuda") * 1.0).to(dtype)
    h_curr = (h_prev.float() + 0.08 * torch.randn(rows, h_dim, device="cuda")).to(dtype)
    h_curr[0, 5] = 45.0
    h_curr[0, 2 * d + 13] = -50.0

    # EchoLock early-exit check (CUDA-graph safe, zero host sync)
    out_conv = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_ratio = torch.zeros((1,), dtype=torch.float32, device="cuda")
    fused_echolock_early_exit_check(
        h_curr, h_prev, tau=0.25, out_converged=out_conv, out_ratio=out_ratio, cos_min=0.85, use_cuda_kernel=True
    )
    ref_conv, ref_ratio = fused_echolock_early_exit_check(
        h_curr, h_prev, tau=0.25, cos_min=0.85, use_cuda_kernel=False
    )
    assert int(out_conv.item()) == int(ref_conv.item())
    assert abs(float(out_ratio.item()) - float(ref_ratio.item())) <= 1e-5

    # LoopCD-Hidden 1-pass blend parity vs flash_loop.guards.outlier_guarded_loopcd_hidden
    thinking = torch.ones((rows,), dtype=torch.bool, device="cuda")
    if rows > 1:
        thinking[-1] = False
    ref_cd, _ = outlier_guarded_loopcd_hidden(
        h_curr,
        h_prev,
        beta=0.12,
        rms_match_enabled=True,
        outlier_rms_thresh=8.0,
        hc_count=hc_count,
        per_stream_outlier=True,
        thinking=thinking,
        eps=1e-6,
    )
    got_cd = fused_loopcd_hidden_blend(
        h_curr,
        h_prev,
        beta=0.12,
        rms_match=True,
        outlier_thresh=8.0,
        hc_count=hc_count,
        eps=1e-6,
        per_stream_outlier=True,
        per_stream_rms_match=False,
        thinking_mask=thinking,
        use_cuda_kernel=True,
    )
    torch.testing.assert_close(got_cd.float(), ref_cd.float(), atol=_atol_for(dtype), rtol=0.0)
    assert got_cd[0, 5].item() == h_curr[0, 5].item()
    assert got_cd[0, 2 * d + 13].item() == h_curr[0, 2 * d + 13].item()
    if rows > 1:
        assert torch.equal(got_cd[-1], h_curr[-1])


# =============================================================================
# 4. P0.2A New Feature Tests: Pre-Tanh, Static Scratch, Split LoRA, CUDA Graphs
# =============================================================================


@pytest.mark.parametrize("rows", [1, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cpu_gs_pre_tanh_and_static_scratch_and_split_lora_parity(rows: int, dtype: torch.dtype):
    entry = _make_dirty_entry(hidden_size=64, hc_count=4, rank=16)
    mixer = _make_dirty_mixer(hidden_size=64, hc_count=4, rank=16)
    anchor = (torch.randn(rows, entry.hc_hidden) * 0.9).to(dtype)
    s_prev = (torch.randn(rows, entry.hc_hidden) * 0.9).to(dtype)

    # Pre-folded gs_eff = tanh(gs_base + gs_pass + gs_rem) with gs_pre_tanh=True matches module exactly
    ref_e = entry(anchor, s_prev, p_idx=1, rem_idx=0)
    gs_eff = torch.tanh(entry.g_state_base + entry.g_state_pass[1] + entry.g_state_rem[0])
    gm_eff = entry.g_mix_base + entry.g_mix_pass[1] + entry.g_mix_rem[0]
    out_e = torch.empty_like(anchor)
    got_e = fused_hc_workspace_entry(
        anchor,
        s_prev,
        entry.norm_s.weight,
        entry.norm_a.weight,
        entry.entry_a,
        entry.entry_b,
        gs_eff,
        gm_eff,
        hc_count=entry.hc_count,
        eps=entry.eps,
        gs_pre_tanh=True,
        out=out_e,
        use_cuda_kernel=False,
    )
    assert got_e.data_ptr() == out_e.data_ptr()
    torch.testing.assert_close(got_e.float(), ref_e.float(), atol=_atol_for(dtype), rtol=0.0)

    # Mixer in-place output buffer parity
    ref_m = mixer(anchor, s_prev, p_idx=0, rem_idx=1)
    g_eff = mixer.gamma + mixer.gamma_pass[0] + mixer.gamma_rem[1]
    dk_eff = mixer.delta_kappa + mixer.dkappa_pass[0] + mixer.dkappa_rem[1]
    out_m = anchor.clone()
    fused_hc_cross_pass_mixer(
        out_m,
        s_prev,
        mixer.norm.weight,
        mixer.mix_a,
        mixer.mix_b,
        g_eff,
        dk_eff,
        hc_count=mixer.hc_count,
        eps=mixer.eps,
        out=out_m,
        use_cuda_kernel=False,
    )
    torch.testing.assert_close(out_m.float(), ref_m.float(), atol=_atol_for(dtype), rtol=0.0)


@pytest.mark.gpu
@_GPU_SKIP
def test_gpu_sm121_static_scratch_cuda_graph_capture_and_split_lora():
    _require_built_extensions()
    rows, hc_count, d, r_hc, r_lora = 8, 4, 2560, 64, 32
    H = hc_count * d
    entry = _make_dirty_entry(hidden_size=d, hc_count=hc_count, rank=r_hc).cuda()
    mixer = _make_dirty_mixer(hidden_size=d, hc_count=hc_count, rank=r_hc).cuda()
    lora = _make_dirty_lora(in_features=d, out_features=512, rank=r_lora).cuda()

    anchor = (torch.randn(rows, H, device="cuda") * 0.8).to(torch.bfloat16)
    s_prev = (torch.randn(rows, H, device="cuda") * 0.8).to(torch.bfloat16)
    x_lora = (torch.randn(rows, d, device="cuda") * 0.7).to(torch.bfloat16)
    y_lora = torch.zeros((rows, 640), dtype=torch.bfloat16, device="cuda")

    gs_eff = torch.tanh(entry.g_state_base + entry.g_state_pass[0] + entry.g_state_rem[0]).contiguous()
    gm_eff = (entry.g_mix_base + entry.g_mix_pass[0] + entry.g_mix_rem[0]).contiguous()
    g_eff = (mixer.gamma + mixer.gamma_pass[0] + mixer.gamma_rem[0]).contiguous()
    dk_eff = (mixer.delta_kappa + mixer.dkappa_pass[0] + mixer.dkappa_rem[0]).contiguous()
    ent_a_bf = entry.entry_a.to(torch.bfloat16).contiguous()
    ent_b_bf = entry.entry_b.to(torch.bfloat16).contiguous()
    mix_a_bf = mixer.mix_a.to(torch.bfloat16).contiguous()
    mix_b_bf = mixer.mix_b.to(torch.bfloat16).contiguous()
    lora_a_bf = lora.lora_a.to(torch.bfloat16).contiguous()
    lora_b_bf = (lora.lora_b * lora.scale).to(torch.bfloat16).contiguous()

    # Caller-owned static scratch buffers (zero at::empty during capture)
    out_e = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
    out_m = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
    out_cd = torch.empty((rows, H), dtype=torch.bfloat16, device="cuda")
    sc_cat = torch.empty((rows, 2 * H), dtype=torch.float32, device="cuda")
    sc_u = torch.empty((rows, H), dtype=torch.float32, device="cuda")
    sc_rms_a = torch.empty((rows, hc_count), dtype=torch.float32, device="cuda")
    sc_inv_s = torch.empty((rows, hc_count), dtype=torch.float32, device="cuda")
    sc_z = torch.empty((rows, r_hc), dtype=torch.float32, device="cuda")
    sc_lora = torch.empty((rows, r_lora), dtype=torch.float32, device="cuda")

    def _step() -> None:
        fused_hc_workspace_entry(
            anchor, s_prev, entry.norm_s.weight, entry.norm_a.weight,
            ent_a_bf, ent_b_bf, gs_eff, gm_eff,
            hc_count=hc_count, eps=entry.eps, gs_pre_tanh=True,
            out=out_e, scratch_cat=sc_cat, scratch_rms_a=sc_rms_a,
            scratch_inv_rms_s=sc_inv_s, scratch_z=sc_z, use_cuda_kernel=True,
        )
        fused_hc_cross_pass_mixer(
            out_e, s_prev, mixer.norm.weight, mix_a_bf, mix_b_bf, g_eff, dk_eff,
            hc_count=hc_count, eps=mixer.eps,
            out=out_m, scratch_u=sc_u, scratch_z=sc_z, use_cuda_kernel=True,
        )
        y_lora.zero_()
        fused_pass_lora_add(
            y_lora, x_lora, lora_a_bf, lora_b_bf,
            out_offset=64, scratch_tmp=sc_lora, split_m_threshold=8, use_cuda_kernel=True,
        )
        fused_loopcd_hidden_blend(
            out_m, s_prev, beta=0.12, hc_count=hc_count, out=out_cd, use_cuda_kernel=True,
        )

    # Eager reference run
    _step()
    torch.cuda.synchronize()
    ref_e, ref_m, ref_y, ref_cd = out_e.clone(), out_m.clone(), y_lora.clone(), out_cd.clone()

    # Capture into torch.cuda.CUDAGraph & replay
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _step()
    out_e.zero_()
    out_m.zero_()
    y_lora.zero_()
    out_cd.zero_()
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(out_e, ref_e)
    assert torch.equal(out_m, ref_m)
    assert torch.equal(y_lora, ref_y)
    assert torch.equal(out_cd, ref_cd)

    # Verify split-LoRA (M=8, threshold=8) matches single-launch (threshold=64) tightly
    y_single = torch.zeros_like(y_lora)
    fused_pass_lora_add(
        y_single, x_lora, lora_a_bf, lora_b_bf, out_offset=64, split_m_threshold=64, use_cuda_kernel=True
    )
    torch.testing.assert_close(y_lora.float(), y_single.float(), atol=2e-2, rtol=0.0)


@pytest.mark.gpu
@_GPU_SKIP
def test_gpu_sm121_echolock_conditional_graph_halt_and_continue():
    _require_built_extensions()
    cg = create_echolock_conditional_graph()
    assert cg is not None

    h_prev = torch.ones((2, 1024), dtype=torch.bfloat16, device="cuda")
    h_cur = torch.ones((2, 1024), dtype=torch.bfloat16, device="cuda")
    out_conv = torch.zeros((1,), dtype=torch.int32, device="cuda")
    out_ratio = torch.zeros((1,), dtype=torch.float32, device="cuda")
    marker = torch.zeros((4,), dtype=torch.float32, device="cuda")

    handle = cg.create_conditional_handle(0, True)
    cap_stream = torch.cuda.Stream(device="cuda")
    torch.cuda.synchronize()
    with torch.cuda.stream(cap_stream):
        # Stage 0: reset marker and evaluate EchoLock convergence -> sets handle=1 iff NOT converged
        cg.begin_stage_capture()
        marker.fill_(1.0)
        fused_echolock_set_conditional(
            h_cur, h_prev, 0.15, out_conv, out_ratio, handle, invert_to_continue=True
        )
        cg.end_stage_capture()

        # Conditional IF body: runs ONLY when handle != 0 (did NOT converge -> continue pass 2)
        cg.begin_if_capture(handle)
        marker.add_(10.0)
        cg.end_if_capture()

    cg.instantiate()
    assert cg.num_handles() == 1
    assert cg.num_nodes() == 2

    # Case 1: Converged (h_cur == h_prev -> ratio=0 < 0.15 -> handle=0 -> IF body SKIPPED!)
    h_cur.copy_(h_prev)
    cg.replay()
    torch.cuda.synchronize()
    assert int(out_conv.item()) == 1
    assert float(out_ratio.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(marker[0].item()) == pytest.approx(1.0)

    # Case 2: Diverged (h_cur = 2 * h_prev -> ratio=1.0 >= 0.15 -> handle=1 -> IF body EXECUTES!)
    h_cur.fill_(2.0)
    cg.replay()
    torch.cuda.synchronize()
    assert int(out_conv.item()) == 0
    assert float(out_ratio.item()) == pytest.approx(1.0, abs=1e-3)
    assert float(marker[0].item()) == pytest.approx(11.0)
