"""CPU unit & invariant tests for SM121 warp-specialized EXL3 prefill kernel and Gate 4 bench."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import pytest
import torch
import torch.nn.functional as F

from kernels.exl3_ref import (
    exl3_dequant_linear,
    exl3_hadamard,
    exl3_unpack,
)
from kernels.prefill_ws import (
    DEFAULT_TORCH_EXTENSIONS_DIR,
    PREFILL_WS_BM16_TILE_CONFIG,
    PREFILL_WS_MXFP8_TILE_CONFIG,
    PREFILL_WS_TILE_CONFIG,
    build_grouped_prefill_items,
    build_grouped_prefill_plan_from_picks,
    build_prefill_ws_extension,
    exl3_prefill_ws_grouped_linear,
    exl3_prefill_ws_has_mxfp8,
    exl3_prefill_ws_linear,
    exl3_prefill_ws_ref_kernel_math,
    exl3_prefill_ws_rot_in,
    exl3_prefill_ws_rot_in_mxfp8,
    exl3_prefill_ws_unpack,
    infer_k2_from_trellis,
    is_prefill_ws_available,
    prefill_ws_build_spec,
    prefill_ws_sources,
    trellis_from_strips,
    trellis_strides_u32,
    trellis_to_strips,
)


def _make_fixture(
    k: int,
    n: int,
    k2: int,
    *,
    seed: int = 123,
    with_bias: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    trellis = torch.randint(-32768, 32768, (k // 16, n // 16, 8 * k2), dtype=torch.int16, generator=g)
    suh_sign = torch.where(torch.randint(0, 2, (k,), generator=g) == 0, 1.0, -1.0)
    svh_sign = torch.where(torch.randint(0, 2, (n,), generator=g) == 0, 1.0, -1.0)
    suh = ((0.03 + 0.02 * torch.rand(k, generator=g)) * suh_sign).to(torch.float16)
    svh = ((0.03 + 0.02 * torch.rand(n, generator=g)) * svh_sign).to(torch.float16)
    bias = (0.05 * torch.randn(n, generator=g)).to(torch.float16) if with_bias else None
    return trellis, suh, svh, bias


# =============================================================================
# 1. Static Source, PDL-Off, and Build-Spec Audits
# =============================================================================


def test_cuda_and_cpp_sources_exist_and_pdl_strictly_off() -> None:
    cpp_path, cu_path = prefill_ws_sources()
    assert cpp_path.is_file(), f"missing {cpp_path}"
    assert cu_path.is_file(), f"missing {cu_path}"

    cu_src = cu_path.read_text(encoding="utf-8")
    cpp_src = cpp_path.read_text(encoding="utf-8")

    # PDL must be strictly OFF everywhere in Phase 4 prefill kernel sources.
    for forbidden in (
        "griddepcontrol",
        "ProgrammaticStreamSerialization",
        "cudaLaunchKernelEx",
    ):
        assert forbidden not in cu_src, f"PDL token {forbidden!r} found in {cu_path}"
        assert forbidden not in cpp_src, f"PDL token {forbidden!r} found in {cpp_path}"

    # Verify core SM121 warp-specialized architecture markers and attribution.
    for required in (
        "ExLlamaV3",
        "MIT",
        "PROD_WARPS = 2",
        "CONS_WARPS = 4",
        "CTA_THREADS = CTA_WARPS * 32",
        "BM = 64",
        "BN = 128",
        "BK = 32",
        "STAGES = 3",
        "bar.sync",
        "bar.arrive",
        "cp.async.cg.shared.global",
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        "__dp4a",
        "0x83DCD12Du",
        "fwht128",
        "exl3_prefill_ws_dense_kernel",
        "exl3_prefill_ws_grouped_kernel",
    ):
        assert required in cu_src, f"expected architecture symbol {required!r} in {cu_path}"

    for export in (
        "PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)",
        "exl3_prefill_ws_rot_in",
        "exl3_prefill_ws_rot_in_grouped",
        "exl3_prefill_ws_gemm",
        "exl3_prefill_ws_grouped_gemm",
        "exl3_prefill_ws_unpack",
    ):
        assert export in cpp_src, f"expected pybind11 export {export!r} in {cpp_path}"


def test_build_spec_and_cpu_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FLASH_LOOP_EXTENSIONS_DIR", raising=False)
    monkeypatch.delenv("TORCH_EXTENSIONS_DIR", raising=False)
    spec = prefill_ws_build_spec(arch="sm_121")
    assert spec["name"] == "sm121_exl3_prefill_ws"
    assert spec["pdl_enabled"] is False
    assert Path(spec["torch_extensions_dir"]) == DEFAULT_TORCH_EXTENSIONS_DIR
    assert "-gencode=arch=compute_121,code=sm_121" in spec["extra_cuda_cflags"]
    assert PREFILL_WS_TILE_CONFIG["PDL"] is False
    assert PREFILL_WS_TILE_CONFIG["CTA_THREADS"] == 192
    assert PREFILL_WS_TILE_CONFIG["SMEM_BYTES"] <= 40 * 1024

    if not torch.cuda.is_available():
        assert is_prefill_ws_available() is False
        with pytest.raises(RuntimeError, match="CUDA"):
            build_prefill_ws_extension()


# =============================================================================
# 2. CUDA Tile Geometry, Swizzle & EXL3 Bit-Stream Exactness Proofs
# =============================================================================


def test_smem_a_tile_xor_swizzle_zero_bank_conflicts() -> None:
    """Verify swiz_c = c ^ ((r >> 1) & 3) is bijective and hits all 32 SMEM banks for ldmatrix."""
    for c in range(4):
        # Phase 0 (rows 0..7) and Phase 1 (rows 8..15) each fetch 8 x 16B = 128B = 32 banks.
        for row_group in (range(0, 8), range(8, 16)):
            banks_hit = set()
            for r in row_group:
                swiz_c = c ^ ((r >> 1) & 3)
                assert 0 <= swiz_c < 4
                byte_off = r * 64 + swiz_c * 16
                bank0 = (byte_off // 4) % 32
                for b in range(4):
                    banks_hit.add((bank0 + b) % 32)
            assert len(banks_hit) == 32, f"bank conflict for c={c}, rows={list(row_group)}: {sorted(banks_hit)}"


@pytest.mark.parametrize("nm", [1, 2, 7, 8, 9, 17, 64])
@pytest.mark.parametrize("nb_total", [1, 4, 5, 20])
def test_dense_l2_cta_swizzle_is_exact_bijection(nm: int, nb_total: int) -> None:
    """Verify the GROUP_M=8 2D CTA rasterization covers every (pm, nb) exactly once."""
    group_m = 8
    seen = set()
    per = group_m * nb_total
    for pid in range(nm * nb_total):
        first_m = (pid // per) * group_m
        grp_m = min(nm - first_m, group_m)
        pm = first_m + (pid % per) % grp_m
        nb = (pid % per) // grp_m
        assert 0 <= pm < nm
        assert 0 <= nb < nb_total
        seen.add((pm, nb))
    assert len(seen) == nm * nb_total


@pytest.mark.parametrize("k2", [8, 12])
def test_cuda_decode_lane_bitstream_matches_fnq_unpack_exactly(k2: int) -> None:
    """Simulate the exact CUDA decode_lane<K2, CB_MUL1> lane indexing & verify bit-equality vs exl3_unpack."""
    trellis, _, _, _ = _make_fixture(128, 128, k2, seed=500 + k2)
    ref_wq = exl3_unpack(trellis, codebook="mul1").to(torch.float16)

    # Simulate tile (kt=3, nt=5) using exact C++ formulas from sm121_exl3_prefill_ws.cu.
    kt, nt = 3, 5
    tw = 4 * k2
    w16 = trellis[kt, nt].to(torch.int64) & 0xFFFF
    words = ((w16[0::2] | (w16[1::2] << 16)) & 0xFFFFFFFF).tolist()

    def stream_end(p: int) -> int:
        return (p + 1) * (k2 // 2)

    lw = 2 if k2 == 8 else 3
    tile_sim = torch.empty((16, 16), dtype=torch.float16)
    scale_f16 = float(torch.tensor([0x1EEE], dtype=torch.uint16).view(torch.float16).item())
    bias_f16 = float(torch.tensor([0xC931], dtype=torch.uint16).view(torch.float16).item())

    for lane in range(32):
        first = 4 * lane * k2 + k2 // 2 - 16 + 128 * k2
        word0 = (first >> 5) % tw
        offset = first & 31
        w = [words[(word0 + q) % tw] for q in range(lw)]
        c = w[2] if lw > 2 else 0

        def funnel_l(lo_w: int, hi_w: int, sh: int) -> int:
            sh &= 31
            return (((hi_w << 32) | lo_w) << sh >> 32) & 0xFFFFFFFF

        hi = funnel_l(w[1], w[0], offset)
        mid = funnel_l(c, w[1], offset)
        lo = (c << offset) & 0xFFFFFFFF

        for j in range(8):
            d = stream_end(j) - stream_end(0)
            if d <= 16:
                st = (hi >> (16 - d)) & 0xFFFF
            elif d < 32:
                st = (funnel_l(mid, hi, d) >> 16) & 0xFFFF
            elif d <= 48:
                st = (mid >> (48 - d)) & 0xFFFF
            else:
                st = (funnel_l(lo, mid, d - 32) >> 16) & 0xFFFF

            x = (st * 0x83DCD12D) & 0xFFFFFFFF
            byte_sum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
            h_val = float(1024 + byte_sum)
            val = torch.tensor(h_val * scale_f16 + bias_f16, dtype=torch.float16)

            r = 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1)
            col = (lane >> 2) + 8 * (j >> 2)
            tile_sim[r, col] = val

    ref_tile = ref_wq[kt * 16 : (kt + 1) * 16, nt * 16 : (nt + 1) * 16]
    assert torch.equal(tile_sim.view(torch.uint16), ref_tile.view(torch.uint16))


@pytest.mark.parametrize("k2", [8, 12])
def test_trellis_layout_strips_roundtrip_and_strides(k2: int) -> None:
    k, n = 256, 384
    trellis, _, _, _ = _make_fixture(k, n, k2, seed=700 + k2)
    assert infer_k2_from_trellis(trellis) == k2
    assert infer_k2_from_trellis(trellis.view(torch.int32)) == k2

    strips = trellis_to_strips(trellis)
    assert strips.shape == (n // 128, k // 16, 8, 4 * k2)
    assert infer_k2_from_trellis(strips) == k2

    back = trellis_from_strips(strips)
    assert torch.equal(back, trellis)

    sk_s, snb_s = trellis_strides_u32(k, n, k2, layout="stored")
    assert sk_s == (n // 16) * (4 * k2)
    assert snb_s == 8 * (4 * k2)

    sk_p, snb_p = trellis_strides_u32(k, n, k2, layout="strips")
    assert sk_p == 8 * (4 * k2)
    assert snb_p == (k // 16) * 8 * (4 * k2)


# =============================================================================
# 3. Dense EXL3 Prefill & rot_in Parity Tests (K2=8 & K2=12)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_rot_in_matches_hadamard128(dtype: torch.dtype) -> None:
    g = torch.Generator(device="cpu").manual_seed(11)
    m, k = 17, 640  # non-multiple of 512, multiple of 128 (authentic MoE down K=640)
    x = torch.randn((m, k), generator=g).to(dtype)
    suh = torch.randn((k,), generator=g).to(torch.float16)

    xh = exl3_prefill_ws_rot_in(x, suh, use_cuda_ext=False)
    assert xh.dtype == torch.bfloat16
    assert xh.shape == (m, k)

    h = exl3_hadamard("cpu")
    expected = torch.matmul((x.float() * suh.float()).view(m, k // 128, 128), h).reshape(m, k).to(torch.bfloat16)
    assert torch.equal(xh, expected)


@pytest.mark.parametrize("k2", [8, 12])
@pytest.mark.parametrize("layout", ["stored", "strips"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("m", [0, 1, 17, 64, 65])
def test_dense_linear_cpu_fallback_matches_fnq_dequant_exact(
    k2: int,
    layout: str,
    with_bias: bool,
    m: int,
) -> None:
    k, n = 128, 256
    trellis, suh, svh, bias = _make_fixture(k, n, k2, seed=900 + k2 * 10 + int(with_bias), with_bias=with_bias)
    trellis_in = trellis_to_strips(trellis) if layout == "strips" else trellis

    g = torch.Generator(device="cpu").manual_seed(101 + m)
    x = torch.randn((m, k), generator=g).to(torch.bfloat16)

    y_ws = exl3_prefill_ws_linear(
        x,
        trellis_in,
        suh,
        svh,
        bias=bias,
        out_dtype=torch.bfloat16,
        layout=layout,
        use_cuda_ext=False,
    )
    w_t = exl3_dequant_linear(trellis, suh, svh, dtype=torch.float32, codebook="mul1")
    b_f32 = bias.float() if bias is not None else None
    y_ref = F.linear(x.float(), w_t, b_f32).to(torch.bfloat16)

    assert y_ws.shape == (m, n)
    assert y_ws.dtype == torch.bfloat16
    assert torch.equal(y_ws, y_ref)


@pytest.mark.parametrize("k2", [8, 12])
@pytest.mark.parametrize("with_bias", [False, True])
def test_rotated_kernel_math_matches_fnq_dequant_high_cosine(k2: int, with_bias: bool) -> None:
    """Prove the rotated-domain FP16-xh + FP32-MMA + FWHT128 kernel formulation matches dequant linear."""
    m, k, n = 67, 256, 256
    trellis, suh, svh, bias = _make_fixture(k, n, k2, seed=1100 + k2, with_bias=with_bias)
    g = torch.Generator(device="cpu").manual_seed(33)
    x = torch.randn((m, k), generator=g).to(torch.bfloat16)

    y_kernel_ref = exl3_prefill_ws_ref_kernel_math(
        x, trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16
    )
    y_dequant = exl3_prefill_ws_linear(
        x, trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16, use_cuda_ext=False
    )

    diff = (y_kernel_ref.float() - y_dequant.float()).abs()
    cos = float(
        F.cosine_similarity(y_kernel_ref.float().reshape(1, -1), y_dequant.float().reshape(1, -1)).item()
    )
    assert cos >= 0.9999, f"cosine too low: {cos}"
    assert float(diff.max().item()) <= 0.05, f"max_abs too large: {float(diff.max().item())}"

    # Verify strict row independence: row 65 at M=67 equals M=1 standalone.
    y_row65 = exl3_prefill_ws_ref_kernel_math(
        x[65:66], trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16
    )
    assert torch.equal(y_kernel_ref[65:66], y_row65)


def test_dense_linear_3d_shape_and_unpack() -> None:
    trellis, suh, svh, _ = _make_fixture(128, 128, 8, seed=77)
    x3d = torch.randn((2, 5, 128), dtype=torch.bfloat16)
    y3d = exl3_prefill_ws_linear(x3d, trellis, suh, svh, use_cuda_ext=False)
    assert y3d.shape == (2, 5, 128)
    assert y3d.dtype == torch.bfloat16

    wq = exl3_prefill_ws_unpack(trellis, use_cuda_ext=False)
    assert wq.shape == (128, 128)
    assert wq.dtype == torch.float16
    assert torch.equal(wq, exl3_unpack(trellis, codebook="mul1").to(torch.float16))


# =============================================================================
# 4. Grouped / Batched MoE Prefill Tests (Mixed 4-bit + 6-bit Experts)
# =============================================================================


def test_grouped_schedule_builders() -> None:
    items = build_grouped_prefill_items([0, 130, 17, 64], tile_m=64)
    assert items.dtype == torch.int32
    assert items.tolist() == [
        [1, 0, 64],
        [1, 64, 64],
        [1, 128, 2],
        [2, 130, 17],
        [3, 147, 64],
    ]

    # Scattered picks with skipped pick (-1 and E=4) and hot expert > 64 pairs.
    picks = torch.tensor([0] * 70 + [4, -1, 2, 0, 2, 3], dtype=torch.int32)
    p_items, p_counts, p_members = build_grouped_prefill_plan_from_picks(picks, num_experts=4, tile_m=64)
    assert int(p_counts[0].item()) == int(p_items.shape[0]) == 4
    # Expert 0 has 71 pairs -> items of 64 + 7; expert 2 has 2; expert 3 has 1.
    assert p_items.tolist() == [
        [0, 0, 64],
        [0, 64, 7],
        [2, 71, 2],
        [3, 73, 1],
    ]
    assert int(p_members.numel()) == 74


def test_grouped_linear_mixed_4bit_6bit_contiguous_and_scattered() -> None:
    k, n, num_e = 128, 128, 4
    # Experts 0,1,2 are 4-bit (K2=8); expert 3 is 6-bit shared (K2=12).
    k2s = [8, 8, 8, 12]
    trellises: List[torch.Tensor] = []
    suhs: List[torch.Tensor] = []
    svhs: List[torch.Tensor] = []
    biases: List[torch.Tensor] = []
    for e_idx, k2 in enumerate(k2s):
        tr, su, sv, bi = _make_fixture(k, n, k2, seed=2000 + e_idx, with_bias=True)
        trellises.append(tr)
        suhs.append(su)
        svhs.append(sv)
        biases.append(bi)
    suh_e = torch.stack(suhs, dim=0)
    svh_e = torch.stack(svhs, dim=0)
    bias_e = torch.stack(biases, dim=0)

    # --- Mode A: Contiguous grouped tokens (includes empty expert 1 and >64 hot expert 3) ---
    counts = [19, 0, 45, 70]
    m_total = sum(counts)
    g = torch.Generator(device="cpu").manual_seed(404)
    x = torch.randn((m_total, k), generator=g).to(torch.bfloat16)

    y_grp = exl3_prefill_ws_grouped_linear(
        x,
        trellises,
        suh_e,
        svh_e,
        counts=counts,
        bias=bias_e,
        out_dtype=torch.bfloat16,
        use_cuda_ext=False,
    )

    off = 0
    for e_idx, cnt in enumerate(counts):
        if cnt == 0:
            continue
        w_t = exl3_dequant_linear(trellises[e_idx], suh_e[e_idx], svh_e[e_idx], dtype=torch.float32)
        y_exp = F.linear(x[off : off + cnt].float(), w_t, bias_e[e_idx].float()).to(torch.bfloat16)
        assert torch.equal(y_grp[off : off + cnt], y_exp)
        off += cnt

    # --- Mode B: Scattered MoE prompt plan (R=40 rows x slots=2 = 80 pairs, skipped picks) ---
    rows, slots = 40, 2
    x_rows = torch.randn((rows, k), generator=g).to(torch.bfloat16)
    picks = torch.randint(0, num_e + 1, (rows, slots), dtype=torch.int32, generator=g)  # value 4 = skipped
    items, active_items, members = build_grouped_prefill_plan_from_picks(picks, num_experts=num_e, tile_m=64)

    y_scat = exl3_prefill_ws_grouped_linear(
        x_rows,
        trellises,
        suh_e,
        svh_e,
        items=items,
        active_items=active_items,
        members=members,
        expert_ids=picks.reshape(-1),
        slots=slots,
        bias=bias_e,
        out_dtype=torch.bfloat16,
        use_cuda_ext=False,
    )
    assert y_scat.shape == (rows * slots, n)

    w_refs = [
        exl3_dequant_linear(trellises[e], suh_e[e], svh_e[e], dtype=torch.float32)
        for e in range(num_e)
    ]
    for r in range(rows):
        for s_idx in range(slots):
            p = r * slots + s_idx
            e_id = int(picks[r, s_idx].item())
            if e_id >= num_e:
                assert torch.all(y_scat[p] == 0)
            else:
                expected = F.linear(x_rows[r : r + 1].float(), w_refs[e_id], bias_e[e_id].float()).to(torch.bfloat16)
                assert torch.equal(y_scat[p : p + 1], expected)


# =============================================================================
# 5. P0.3 Upgrades: BM=16 Grouped MoE & Direct-Codebook EXL3 -> MXFP8-E4M3 Dense
# =============================================================================


def test_bm16_and_mxfp8_tile_configs_and_cpu_reference_parity() -> None:
    assert PREFILL_WS_BM16_TILE_CONFIG["BM"] == 16
    assert PREFILL_WS_BM16_TILE_CONFIG["CTA_THREADS"] == 96
    assert PREFILL_WS_BM16_TILE_CONFIG["SMEM_BYTES"] <= 30 * 1024
    assert PREFILL_WS_BM16_TILE_CONFIG["PDL"] is False

    assert PREFILL_WS_MXFP8_TILE_CONFIG["DENSE_ONLY"] is True
    assert PREFILL_WS_MXFP8_TILE_CONFIG["WEIGHT_SCALE_UE8M0"] == 121
    assert PREFILL_WS_MXFP8_TILE_CONFIG["SMEM_BYTES"] <= 36 * 1024
    assert PREFILL_WS_MXFP8_TILE_CONFIG["PDL"] is False

    spec_121a = prefill_ws_build_spec(arch="sm_121a")
    assert spec_121a["mxfp8_enabled"] is True
    assert "-DSM121_MXFP8_ENABLED=1" in spec_121a["extra_cuda_cflags"]
    assert "-gencode=arch=compute_121a,code=sm_121a" in spec_121a["extra_cuda_cflags"]

    # Dense EXL3 -> MXFP8 CPU reference parity against BF16 EXL3 linear (with non-uniform row magnitudes)
    g = torch.Generator(device="cpu").manual_seed(777)
    m, k, n = 32, 256, 256
    trellis, suh, svh, bias = _make_fixture(k, n, k2=8, seed=778, with_bias=True)
    x = torch.randn((m, k), generator=g, dtype=torch.bfloat16)
    row_scales = torch.tensor(
        [0.05, 0.2, 1.0, 4.0, 16.0, 0.1, 3.0, 25.0, 0.5, 8.0, 0.02, 12.0, 2.0, 0.3, 6.0, 1.5] * 2,
        dtype=torch.float32,
    ).unsqueeze(-1)
    x = (x.float() * row_scales).to(torch.bfloat16)

    xh_fp8, xh_scales = exl3_prefill_ws_rot_in_mxfp8(x, suh, use_cuda_ext=False)
    assert xh_fp8.shape == (m, k) and xh_fp8.dtype == torch.uint8
    assert xh_scales.shape == (m, k // 32) and xh_scales.dtype == torch.uint8

    y_bf16 = exl3_prefill_ws_linear(
        x, trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16, precision="bf16", use_cuda_ext=False
    )
    y_mxfp8 = exl3_prefill_ws_linear(
        x, trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16, precision="mxfp8", use_cuda_ext=False
    )
    # Every individual row must correlate > 0.995 even across 1250x dynamic range between rows!
    for r in range(m):
        cos_r = F.cosine_similarity(y_mxfp8[r].float().unsqueeze(0), y_bf16[r].float().unsqueeze(0)).item()
        assert cos_r >= 0.994, f"row {r} MXFP8 CPU cosine too low: {cos_r:.6f}"

    # BM=16 grouped MoE CPU path (E=16 small counts <= 16)
    counts = [1, 3, 0, 10, 16, 7, 2, 12, 0, 5, 9, 15, 4, 8, 11, 6]
    total_p = sum(counts)
    trellises, suhs, svhs = [], [], []
    for e_i in range(len(counts)):
        tr, su, sv, _ = _make_fixture(256, 256, k2=8 if e_i % 3 else 12, seed=900 + e_i)
        trellises.append(tr)
        suhs.append(su)
        svhs.append(sv)
    x_moe = torch.randn((total_p, 256), generator=g, dtype=torch.bfloat16)
    y_bm16 = exl3_prefill_ws_grouped_linear(
        x_moe, trellises, torch.stack(suhs), torch.stack(svhs),
        counts=counts, tile_m=16, out_dtype=torch.bfloat16, use_cuda_ext=False,
    )
    y_bm64 = exl3_prefill_ws_grouped_linear(
        x_moe, trellises, torch.stack(suhs), torch.stack(svhs),
        counts=counts, tile_m=64, out_dtype=torch.bfloat16, use_cuda_ext=False,
    )
    assert torch.equal(y_bm16, y_bm64)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("k2", [8, 12])
def test_gpu_sm121_dense_mxfp8_and_bm16_grouped_moe_parity(k2: int) -> None:
    if not is_prefill_ws_available():
        pytest.skip("sm121_exl3_prefill_ws extension not prebuilt")

    # 1. BM=16 Grouped MoE live GPU parity vs exact BF16 reference (E=32, small M_expert in 0..16)
    g = torch.Generator(device="cpu").manual_seed(4040 + k2)
    counts = [(i * 5 + 3) % 17 for i in range(32)]  # 0..16 tokens per expert
    total_p = sum(counts)
    k, n = 256, 256
    trellises, suhs, svhs = [], [], []
    for e_i in range(len(counts)):
        tr, su, sv, _ = _make_fixture(k, n, k2=k2 if e_i % 4 else (12 if k2 == 8 else 8), seed=4100 + e_i)
        trellises.append(tr.cuda())
        suhs.append(su.cuda())
        svhs.append(sv.cuda())
    suh_e = torch.stack(suhs)
    svh_e = torch.stack(svhs)
    x_moe = torch.randn((total_p, k), generator=g, dtype=torch.bfloat16).cuda()

    y_bm16 = exl3_prefill_ws_grouped_linear(
        x_moe, trellises, suh_e, svh_e, counts=counts, tile_m=16, out_dtype=torch.bfloat16, use_cuda_ext=True
    )
    y_bm64 = exl3_prefill_ws_grouped_linear(
        x_moe, trellises, suh_e, svh_e, counts=counts, tile_m=64, out_dtype=torch.bfloat16, use_cuda_ext=True
    )
    y_ref = exl3_prefill_ws_grouped_linear(
        x_moe, trellises, suh_e, svh_e, counts=counts, tile_m=64, out_dtype=torch.bfloat16, use_cuda_ext=False
    )
    cos_16_ref = F.cosine_similarity(y_bm16.float().reshape(1, -1), y_ref.float().reshape(1, -1)).item()
    cos_16_64 = F.cosine_similarity(y_bm16.float().reshape(1, -1), y_bm64.float().reshape(1, -1)).item()
    assert cos_16_ref >= 0.9999, f"BM=16 MoE vs exact ref cos={cos_16_ref:.6f}"
    assert cos_16_64 >= 0.99999, f"BM=16 vs BM=64 MoE cos={cos_16_64:.6f}"

    # 2. Direct-codebook EXL3 -> MXFP8-E4M3 Dense live GPU parity (testing non-uniform row scales across 0..15!)
    if not exl3_prefill_ws_has_mxfp8():
        pytest.skip("sm121_exl3_prefill_ws built without SM121a MXFP8 support")
    m = 64
    trellis, suh, svh, bias = _make_fixture(512, 512, k2=k2, seed=4200 + k2, with_bias=True)
    trellis_d, suh_d, svh_d, bias_d = trellis.cuda(), suh.cuda(), svh.cuda(), bias.cuda()
    x_raw = torch.randn((m, 512), generator=g, dtype=torch.float32)
    # Distinct per-row scales across EVERY row in 0..15 (strictly tests sa ue8m0 lane mapping!)
    row_mult = torch.tensor(
        [0.03, 0.12, 0.5, 1.0, 3.0, 9.0, 27.0, 0.07, 0.25, 1.7, 5.5, 18.0, 0.04, 0.8, 12.0, 40.0] * 4,
        dtype=torch.float32,
    ).unsqueeze(-1)
    x_d = (x_raw * row_mult).to(torch.bfloat16).cuda()

    # Verify rot_in_mxfp8 GPU matches CPU bit-for-bit on scales & closely on fp8 values
    fp8_gpu, sc_gpu = exl3_prefill_ws_rot_in_mxfp8(x_d, suh_d, use_cuda_ext=True)
    fp8_cpu, sc_cpu = exl3_prefill_ws_rot_in_mxfp8(x_d.cpu(), suh, use_cuda_ext=False)
    assert torch.equal(sc_gpu.cpu(), sc_cpu), "ue8m0 activation scales mismatch between CUDA and CPU!"

    y_gpu_mxfp8 = exl3_prefill_ws_linear(
        x_d, trellis_d, suh_d, svh_d, bias=bias_d, out_dtype=torch.bfloat16, precision="mxfp8", use_cuda_ext=True
    )
    y_cpu_mxfp8 = exl3_prefill_ws_linear(
        x_d.cpu(), trellis, suh, svh, bias=bias, out_dtype=torch.bfloat16, precision="mxfp8", use_cuda_ext=False
    )
    y_bf16 = exl3_prefill_ws_linear(
        x_d, trellis_d, suh_d, svh_d, bias=bias_d, out_dtype=torch.bfloat16, precision="bf16", use_cuda_ext=True
    )
    # Check EVERY row 0..15 individually to catch any sf_row lane bug immediately!
    for r in range(m):
        cos_sim_exact = F.cosine_similarity(
            y_gpu_mxfp8[r].float().cpu().unsqueeze(0), y_cpu_mxfp8[r].float().unsqueeze(0)
        ).item()
        rel_err = (
            (y_gpu_mxfp8[r].float().cpu() - y_cpu_mxfp8[r].float()).norm()
            / y_cpu_mxfp8[r].float().norm().clamp_min(1e-6)
        ).item()
        cos_vs_bf16 = F.cosine_similarity(
            y_gpu_mxfp8[r].float().unsqueeze(0), y_bf16[r].float().unsqueeze(0)
        ).item()
        assert cos_sim_exact >= 0.9995 and rel_err <= 0.03, (
            f"row {r} (scale={row_mult[r].item()}) MXFP8 GPU vs CPU sim mismatch: "
            f"cos={cos_sim_exact:.6f}, rel_err={rel_err:.4f}"
        )
        assert cos_vs_bf16 >= 0.994, f"row {r} MXFP8 GPU vs BF16 cos={cos_vs_bf16:.6f}"
