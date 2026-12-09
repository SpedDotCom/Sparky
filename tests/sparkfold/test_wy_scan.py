"""Gate 0 tests: Chunked log-space WY GatedDeltaNet forward parity, gradcheck, and extreme-decay stability."""

from __future__ import annotations

import pytest
import torch

from flash_loop import (
    compute_log_g,
    recurrent_gdn_ref,
    solve_unit_tril_batched,
    wy_chunk_gdn,
    wy_gated_delta_update,
)


@pytest.mark.parametrize("C", [2, 4, 8, 16, 32])
def test_solve_unit_tril_batched_exact_inverse(C: int):
    torch.manual_seed(C)
    raw = torch.randn(2, 3, C, C, dtype=torch.float64) * 0.25
    L = torch.tril(raw, diagonal=-1)
    eye = torch.eye(C, dtype=torch.float64).expand_as(L)
    inv = solve_unit_tril_batched(L)
    prod = inv @ (eye + L)
    assert torch.allclose(prod, eye, atol=1e-12)


@pytest.mark.parametrize("T,chunk_size", [(1, 8), (7, 8), (16, 8), (17, 8), (64, 32), (73, 16)])
@pytest.mark.parametrize("use_solve_triangular", [False, True])
def test_wy_chunk_gdn_forward_parity_vs_recurrent(T: int, chunk_size: int, use_solve_triangular: bool):
    """Gate 0 #4a: Forward parity < 1e-5 across arbitrary lengths, GQA heads (Hk != Hv), initial state, & masks."""
    torch.manual_seed(1000 + T * 7 + chunk_size)
    B, Hk, Hv, Dk, Dv = 2, 2, 6, 8, 12
    q = torch.randn(B, T, Hk, Dk, dtype=torch.float32)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float32)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float32)
    a = torch.randn(B, T, Hv, dtype=torch.float32)
    b = torch.randn(B, T, Hv, dtype=torch.float32)
    a_log = torch.randn(Hv, dtype=torch.float32) * 0.3
    dt_bias = torch.randn(Hv, dtype=torch.float32) * 0.3
    log_g = compute_log_g(a, a_log, dt_bias)
    beta = torch.sigmoid(b)
    init_state = torch.randn(B, Hv, Dk, Dv, dtype=torch.float32) * 0.2

    mask = torch.ones(B, T, dtype=torch.bool)
    if T >= 4:
        mask[1, T // 2] = False
        mask[0, -1] = False

    out_ref, st_ref = recurrent_gdn_ref(q, k, v, log_g, beta, state=init_state, mask=mask)
    out_wy, st_wy = wy_chunk_gdn(
        q,
        k,
        v,
        log_g,
        beta,
        state=init_state,
        mask=mask,
        chunk_size=chunk_size,
        use_solve_triangular=use_solve_triangular,
    )

    max_out_diff = (out_wy - out_ref).abs().max().item()
    max_st_diff = (st_wy - st_ref).abs().max().item()
    assert max_out_diff < 1e-5, f"Output diff {max_out_diff} >= 1e-5 (T={T}, cs={chunk_size})"
    assert max_st_diff < 1e-5, f"State diff {max_st_diff} >= 1e-5 (T={T}, cs={chunk_size})"


@pytest.mark.parametrize("checkpoint_chunks", [False, True])
def test_wy_chunk_gdn_gradcheck_fp64(checkpoint_chunks: bool):
    """Gate 0 #4b: Exact PyTorch autograd gradcheck on chunked log-space WY GDN backward (FP64)."""
    torch.manual_seed(42)
    B, T, Hk, Hv, Dk, Dv = 1, 7, 2, 4, 4, 5  # T=7 straddles chunk_size=4 (4 + padded 3->4)!

    q = torch.randn(B, T, Hk, Dk, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float64, requires_grad=True)
    # Strictly negative log_g so finite-difference perturbation stays inside (-inf, 0)
    log_g = (-0.5 - torch.rand(B, T, Hv, dtype=torch.float64)).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, Hv, dtype=torch.float64)).detach().requires_grad_(True)
    state = (torch.randn(B, Hv, Dk, Dv, dtype=torch.float64) * 0.2).detach().requires_grad_(True)

    def _fn(q_, k_, v_, lg_, b_, s_):
        out, st = wy_chunk_gdn(
            q_,
            k_,
            v_,
            lg_,
            b_,
            state=s_,
            chunk_size=4,
            checkpoint_chunks=checkpoint_chunks,
        )
        return out, st

    assert torch.autograd.gradcheck(_fn, (q, k, v, log_g, beta, state), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_wy_gated_delta_update_gradcheck_raw_gates_fp64():
    """Verify gradcheck all the way through raw gate parameters (a, b, a_log, dt_bias)."""
    torch.manual_seed(77)
    B, T, Hk, Hv, Dk, Dv = 1, 6, 1, 2, 4, 4

    q = torch.randn(B, T, Hk, Dk, dtype=torch.float64, requires_grad=True)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float64, requires_grad=True)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float64, requires_grad=True)
    a = torch.randn(B, T, Hv, dtype=torch.float64, requires_grad=True)
    b = torch.randn(B, T, Hv, dtype=torch.float64, requires_grad=True)
    a_log = (torch.randn(Hv, dtype=torch.float64) * 0.2).detach().requires_grad_(True)
    dt_bias = (torch.randn(Hv, dtype=torch.float64) * 0.2).detach().requires_grad_(True)

    def _fn(q_, k_, v_, a_, b_, al_, dtb_):
        out, st = wy_gated_delta_update(q_, k_, v_, a_, b_, al_, dtb_, chunk_size=4)
        return out, st

    assert torch.autograd.gradcheck(_fn, (q, k, v, a, b, a_log, dt_bias), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_wy_chunk_gdn_extreme_decay_zero_nans_in_backward():
    """Verify log-space WY avoids exp->log / 1/g NaNs even under extreme decays (log_g = -80)."""
    torch.manual_seed(888)
    B, T, Hk, Hv, Dk, Dv = 2, 18, 2, 4, 8, 8

    q = torch.randn(B, T, Hk, Dk, dtype=torch.float32, requires_grad=True)
    k = torch.randn(B, T, Hk, Dk, dtype=torch.float32, requires_grad=True)
    v = torch.randn(B, T, Hv, Dv, dtype=torch.float32, requires_grad=True)
    # Mix normal and extreme decays (exp(-80) = 1.8e-35, exp(-120) underflows float32 to exact 0.0!)
    a = (torch.randn(B, T, Hv, dtype=torch.float32) * 10.0 + 40.0).detach().requires_grad_(True)
    b = torch.randn(B, T, Hv, dtype=torch.float32, requires_grad=True)
    a_log = torch.full((Hv,), 1.0, dtype=torch.float32, requires_grad=True)
    dt_bias = torch.zeros(Hv, dtype=torch.float32, requires_grad=True)

    out, st = wy_gated_delta_update(q, k, v, a, b, a_log, dt_bias, chunk_size=8, checkpoint_chunks=True)
    assert torch.isfinite(out).all().item()
    assert torch.isfinite(st).all().item()

    loss = out.pow(2).mean() + st.pow(2).mean()
    loss.backward()
    for name, t in (("q", q), ("k", k), ("v", v), ("a", a), ("b", b), ("a_log", a_log), ("dt_bias", dt_bias)):
        assert t.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(t.grad).all().item(), f"Non-finite grad for {name} under extreme decay!"
