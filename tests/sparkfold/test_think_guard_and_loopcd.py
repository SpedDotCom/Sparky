"""Gate 0 tests: ThinkGuard (patch 0004), outlier-guarded LoopCD-Hidden, early-exit, and Riccati damper."""

from __future__ import annotations

import pytest
import torch

from flash_loop import (
    RICCATI_RHO_MAX,
    EarlyExitConfig,
    EarlyExitState,
    SpecialTokenProfile,
    ThinkGuard,
    ThinkGuardConfig,
    ThinkGuardState,
    check_early_exit,
    compute_thinking_token_mask,
    outlier_guarded_loopcd_hidden,
    riccati_damp_step,
    rms_match,
    rms_match_per_stream,
)

# Synthetic model-agnostic special token profile for unit testing
TEST_NEWLINE_ID = 10
TEST_DOUBLE_NEWLINE_ID = 11
TEST_IM_END_ID = 900
TEST_EOT_ID = 901
TEST_TOOL_OPEN_ID = 902
TEST_TOOL_CLOSE_ID = 903
TEST_OPEN_ID = 904
TEST_CLOSE_ID = 905
TEST_PROFILE = SpecialTokenProfile.from_ids(
    open_id=TEST_OPEN_ID,
    close_id=TEST_CLOSE_ID,
    eos_ids=(TEST_IM_END_ID, TEST_EOT_ID),
    eos_id=TEST_IM_END_ID,
    endoftext_id=TEST_EOT_ID,
    im_end_id=TEST_IM_END_ID,
    tool_open_id=TEST_TOOL_OPEN_ID,
    tool_close_id=TEST_TOOL_CLOSE_ID,
    newline_id=TEST_NEWLINE_ID,
    double_newline_id=TEST_DOUBLE_NEWLINE_ID,
)


# =============================================================================
# 1. ThinkGuard (patch 0004): soft-landing ramp, budget grace, rescues, code/tool loop guard
# =============================================================================


def test_think_guard_soft_landing_two_stage_ramp():
    cfg = ThinkGuardConfig(
        token_profile=TEST_PROFILE,
        soft_bias_max=6.0,
        soft_firm_bias=16.0,
        soft_start_abs=3584,
        soft_end_abs=8192,
        soft_firm_abs=12288,
        soft_start_frac=0.25,
        soft_end_frac=0.50,
        soft_firm_frac=0.68,
    )
    guard = ThinkGuard(cfg)
    st = ThinkGuardState(phase="think")

    # For max_new_tokens=4000: t_start=1000, t_mid=2000, t_firm=2720
    st.think_tokens = 0
    assert guard.close_bias(st, max_new_tokens=4000) == 0.0
    st.think_tokens = 999
    assert guard.close_bias(st, max_new_tokens=4000) == 0.0  # Zero KL impact on normal tasks!
    st.think_tokens = 1500
    assert guard.close_bias(st, max_new_tokens=4000) == pytest.approx(3.0)
    st.think_tokens = 2000
    assert guard.close_bias(st, max_new_tokens=4000) == pytest.approx(6.0)
    st.think_tokens = 2360
    assert guard.close_bias(st, max_new_tokens=4000) == pytest.approx(11.0)
    st.think_tokens = 3500
    assert guard.close_bias(st, max_new_tokens=4000) == pytest.approx(16.0)

    # In-place logit bias application
    logits = torch.zeros((2, TEST_CLOSE_ID + 10))
    st_vis = ThinkGuardState(phase="visible", think_tokens=2500)
    applied = guard.apply_close_bias_(logits, [st, st_vis], [4000, 4000])
    assert applied is True
    assert logits[0, TEST_CLOSE_ID].item() == pytest.approx(16.0)
    assert logits[1, TEST_CLOSE_ID].item() == 0.0

    # ignore_eos suppresses bias completely
    assert guard.close_bias(st, max_new_tokens=4000, ignore_eos=True) == 0.0


def test_think_guard_budget_grace_and_post_close_eos_rescue():
    cfg = ThinkGuardConfig(enabled=True, token_profile=TEST_PROFILE, budget_frac=0.5, budget_grace=10)
    guard = ThinkGuard(cfg)
    st = ThinkGuardState.from_prompt_ids([TEST_OPEN_ID, TEST_NEWLINE_ID], token_profile=TEST_PROFILE)
    assert st.phase == "think"

    # max_new_tokens=200 -> budget = 100
    # Feed 99 non-boundary tokens (distinct ids so repetition never fires)
    for i in range(99):
        act = guard.step(st, [1000 + i], max_new_tokens=200)
        assert act.event is None

    # Token 100 hits budget, NOT a boundary token -> waits in grace window!
    act_budget = guard.step(st, [2000], max_new_tokens=200)
    assert act_budget.event is None
    assert st.phase == "think"

    # Token 101 is TEST_NEWLINE_ID -> clean boundary close!
    act101 = guard.step(st, [TEST_NEWLINE_ID], max_new_tokens=200)
    assert act101.event == "budget"
    assert act101.tokens == [TEST_CLOSE_ID]
    assert st.phase == "visible"
    assert st.forced_close is True

    # Immediate empty EOS right after forced close -> rescued once with \n\n!
    act_eos1 = guard.step(st, [TEST_IM_END_ID], max_new_tokens=200)
    assert act_eos1.event == "post_close_eos"
    assert act_eos1.tokens == [TEST_DOUBLE_NEWLINE_ID]
    assert st.rescued_post_close is True
    assert st.stopped is False

    # Subsequent EOS terminates cleanly
    act_eos2 = guard.step(st, [TEST_IM_END_ID], max_new_tokens=200)
    assert act_eos2.event is None
    assert act_eos2.tokens == [TEST_IM_END_ID]
    assert st.stopped is True


def test_think_guard_premature_eos_rescue_inside_think():
    guard = ThinkGuard(ThinkGuardConfig(enabled=True, token_profile=TEST_PROFILE))
    st = ThinkGuardState(phase="think")
    for i in range(70):
        guard.step(st, [5000 + i], max_new_tokens=512)
    act = guard.step(st, [TEST_IM_END_ID], max_new_tokens=512)
    assert act.event == "premature_eos"
    assert act.tokens == [TEST_CLOSE_ID]
    assert act.latch_exact is True
    assert st.phase == "visible"


def test_think_guard_code_and_tool_awareness_vs_true_loops():
    guard = ThinkGuard(ThinkGuardConfig(enabled=True, token_profile=TEST_PROFILE))

    # 1. Normal moderately repetitive JSON/code inside <tool_call> MUST NOT false-trigger!
    st_tool = ThinkGuardState(phase="visible")
    tool_stream = [TEST_TOOL_OPEN_ID]
    # 5 similar parameter blocks (each 12 tokens: would trip prose short_n=10 / long_n=24, but NOT code guard)
    for k in range(5):
        tool_stream.extend([101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 200 + k, 210 + k])
    tool_stream.append(TEST_TOOL_CLOSE_ID)
    act = guard.step(st_tool, tool_stream, max_new_tokens=2048)
    assert act.event is None
    assert st_tool.stopped is False

    # 2. Genuine stuck periodic loop INSIDE <tool_call> (20 repetitions of 10-token unit = 200 tokens) IS caught!
    st_stuck_code = ThinkGuardState(phase="visible")
    stuck_unit = [301, 302, 303, 304, 305, 306, 307, 308, 309, 310]
    stuck_stream = [TEST_TOOL_OPEN_ID] + stuck_unit * 20
    act_stuck = guard.step(st_stuck_code, stuck_stream, max_new_tokens=2048)
    assert act_stuck.event == "visible_rep"
    assert act_stuck.context == "tool_call"
    assert act_stuck.tokens[-1] == TEST_IM_END_ID
    assert st_stuck_code.stopped is True

    # 3. Genuine periodic loop inside <think> forces </think> and latches exact!
    st_think_loop = ThinkGuardState(phase="think")
    think_unit = [401, 402, 403, 404, 405, 406, 407, 408]
    act_tl = guard.step(st_think_loop, think_unit * 12, max_new_tokens=2048)
    assert act_tl.event == "think_rep"
    assert act_tl.tokens[-1] == TEST_CLOSE_ID
    assert act_tl.latch_exact is True
    assert st_think_loop.phase == "visible"


# =============================================================================
# 2. Outlier-Guarded LoopCD-Hidden, Thinking Mask, Early-Exit & Riccati Damper
# =============================================================================


def test_outlier_guarded_loopcd_hidden_per_stream_and_thinking_gate():
    torch.manual_seed(909)
    hc_count, d = 4, 128  # sqrt(128) = 11.31 > 8.0 so a single-channel outlier exceeds 8*rms cleanly
    m_ref = torch.randn(1, 3, hc_count * d, dtype=torch.bfloat16)
    m_prev = m_ref + 0.1 * torch.randn_like(m_ref)

    # Inject a massive outlier in stream 2 of token 0 (value 250.0) and a moderate outlier in stream 0 (value 40.0)
    outlier_idx = 2 * d + 5
    stream0_outlier_idx = 7
    m_prev[0, 0, outlier_idx] = 250.0
    m_ref[0, 0, outlier_idx] = float(100)
    m_prev[0, 0, stream0_outlier_idx] = 40.0
    m_ref[0, 0, stream0_outlier_idx] = 10.0

    # beta=0.0 -> bit-exact identity
    out0, info0 = outlier_guarded_loopcd_hidden(m_prev, m_ref, beta=0.0)
    assert info0["applied"] is False
    assert torch.equal(out0.view(torch.uint16), m_prev.view(torch.uint16))

    # thinking=False -> bit-exact identity
    out_nt, info_nt = outlier_guarded_loopcd_hidden(m_prev, m_ref, beta=0.15, thinking=False)
    assert info_nt["applied"] is False
    assert info_nt["thinking_gated"] is True
    assert torch.equal(out_nt.view(torch.uint16), m_prev.view(torch.uint16))

    # Per-token thinking mask: token 0 & 1 inside think, token 2 outside think
    t_mask = torch.tensor([[True, True, False]])
    out_cd, info_cd = outlier_guarded_loopcd_hidden(
        m_prev,
        m_ref,
        beta=0.15,
        rms_match_enabled=True,
        outlier_rms_thresh=8.0,
        hc_count=hc_count,
        per_stream_outlier=True,
        thinking=t_mask,
    )
    assert info_cd["applied"] is True
    assert info_cd["outlier_count"] >= 2
    assert info_cd["thinking_gated"] is True
    # BOTH stream-2 and stream-0 outlier coordinates MUST remain untouched!
    assert out_cd[0, 0, outlier_idx].item() == m_prev[0, 0, outlier_idx].item()
    assert out_cd[0, 0, stream0_outlier_idx].item() == m_prev[0, 0, stream0_outlier_idx].item()
    # Non-thinking token 2 MUST remain bit-for-bit identical!
    assert torch.equal(out_cd[0, 2].view(torch.uint16), m_prev[0, 2].view(torch.uint16))
    # Normal thinking token 1 changes smoothly and preserves RMS norm
    assert not torch.equal(out_cd[0, 1], m_prev[0, 1])
    rms_before = torch.sqrt(torch.mean(m_prev[0, 1].float() ** 2))
    rms_after = torch.sqrt(torch.mean(out_cd[0, 1].float() ** 2))
    assert torch.allclose(rms_after, rms_before, rtol=3e-2)

    # Check rms_match helpers directly
    matched = rms_match(m_prev * 3.0, m_ref)
    assert torch.allclose(
        torch.sqrt(torch.mean(matched ** 2, dim=-1)),
        torch.sqrt(torch.mean(m_ref.float() ** 2, dim=-1)),
        atol=1e-4,
    )
    matched_ps = rms_match_per_stream(m_prev * 3.0, m_ref, hc_count=hc_count)
    assert matched_ps.shape == m_prev.shape


def test_compute_thinking_token_mask_packed_sequences():
    # Two packed sequences: seq0 has <think> a b </think> c; seq1 has d e (no tags -> default_thinking=False)
    ids = torch.tensor([TEST_OPEN_ID, 10, 11, TEST_CLOSE_ID, 12, 20, 21])
    cu = torch.tensor([0, 5, 7])
    mask = compute_thinking_token_mask(ids, TEST_OPEN_ID, TEST_CLOSE_ID, cu_seqlens=cu, default_thinking=False)
    assert mask.tolist() == [True, True, True, True, False, False, False]


def test_early_exit_echolock_hysteresis_and_riccati_contraction():
    cfg = EarlyExitConfig(tau=0.20, min_passes=2, max_passes=4, cos_min=0.85, burst_thresh=0.35, burst_hold_passes=2)
    st = EarlyExitState()

    h0 = torch.ones(1, 2, 64)
    # Pass 2 has large innovation (0.5 > burst_thresh) -> triggers burst_lock=2, no halt
    h1 = h0 * 1.5
    d1 = check_early_exit(h0, h1, passes_run=2, config=cfg, state=st)
    assert d1.should_halt is False
    assert d1.burst_lock == 2

    # Pass 3 is tiny innovation (0.01 < tau) but burst_lock decrements 2 -> 1, still holds!
    h2 = h1 * 1.01
    d2 = check_early_exit(h1, h2, passes_run=3, config=cfg, state=st)
    assert d2.should_halt is False
    assert d2.burst_lock == 1

    # Pass 4 hits max_passes -> always halts!
    h3 = h2 * 1.005
    d3 = check_early_exit(h2, h3, passes_run=4, config=cfg, state=st)
    assert d3.should_halt is True

    # Riccati damper leaves pass < 3 untouched, damps pass >= 3 strictly below RICCATI_RHO_MAX
    prev_delta = torch.ones(2, 16) * 0.5
    h_prev = torch.zeros(2, 16)
    h_cand = torch.ones(2, 16) * 2.0  # ratio 4.0 >> 0.58
    u_pass2, st2 = riccati_damp_step(h_prev, h_cand, prev_delta, pass_idx=2)
    assert st2.damped is False
    assert torch.equal(u_pass2, h_cand)

    d_pass3, st3 = riccati_damp_step(h_prev, h_cand, prev_delta, pass_idx=3, rho_guard=0.58)
    assert st3.damped is True
    assert st3.rho_hat < RICCATI_RHO_MAX
    assert st3.rho_hat == pytest.approx(0.58, abs=1e-5)
