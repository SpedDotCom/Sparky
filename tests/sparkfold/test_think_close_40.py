"""Gate 0 tests: 40/40 adversarial token-ID </think> guard fixtures (patch 0006 port).

Verifies:
  * 40 explicit adversarial & boundary cases covering quotes ("), single quotes ('),
    inline backticks (`), multi-line backticks, triple-backtick fences (```), closed fences,
    mid-sentence colons/brackets/spaces, stray quote + paragraph break, premature EOS inside
    <think> (<|im_end|> & <|endoftext|>), disabled-thinking prompts, output-opened <think>,
    post-close unmasked output, and valid newline-preceded natural closes.
  * 100% parity between single-token ``mask_think_close_sample`` and multi-token speculative
    ``mask_think_close_verify``.
  * ``TokenAwareReasoningParser`` never closes reasoning on literal ``"</think>"`` spelled by
    ordinary tokens and rescues unclosed ``<tool_call>`` blocks.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest
import torch

from flash_loop import (
    ReasoningTagProfile,
    SpecialTokenProfile,
    ThinkCloseState,
    ThinkCloseTables,
    TokenAwareReasoningParser,
    find_think_close_marks,
    mask_think_close_sample,
    mask_think_close_verify,
)

# Synthetic model-agnostic special token IDs for deterministic unit testing
TEST_EOT_ID = 1000
TEST_IM_END_ID = 1001
TEST_OPEN_ID = 1002
TEST_CLOSE_ID = 1003
TEST_EOS_IDS = (TEST_IM_END_ID, TEST_EOT_ID)


# Compact deterministic BPE-like vocabulary (tokenizer-agnostic via SpecialTokenProfile)
def _build_test_vocab() -> Tuple[Dict[str, int], Dict[int, str]]:
    toks = [
        "The", "Ġuser", "Ġwants", "Ġme", "Ġto", "Ġexplain", "Ġa", "Ġstring", "Ġtag",
        "Ġregex", "ĠPython", "ĠRust", "ĠJSON", "Ġbash", "Ġfunction", "Ġis", "Ġin",
        "Ġand", "Ġor", "Ġdone", "Ġready", "Ġanswer", "Ġnow", "Ġhello", "Ġworld",
        ":", "Ġ:", "Ġ\"", "\"", "Ġ`", "`", "Ġ'", "'", "Ġ<", "<", "/", "think", ">",
        "Ċ", "ĊĊ", "```", "```Ċ", "```pythonĊ", "```jsonĊ", "```rustĊ",
        ".Ċ", ".ĊĊ", "\"Ċ", "`Ċ", "'Ċ", ":Ċ", "Ġ5\"", "Ġ\"hello\"Ċ", "Ġ`code`Ċ",
        "systemĊ", "{prompt}Ċ", "userĊ", "{user}Ċ", "print(1)Ċ", "x = 1Ċ",
        "Ġ`</", "think>`Ċ", "Ġ\"lateĠ", "Ġ\"\"Ċ", "Ċ`", "Ċ\"",
    ]
    vocab: Dict[str, int] = {}
    for idx, surface in enumerate(toks, start=10):
        vocab[surface] = idx
    vocab["<|endoftext|>"] = TEST_EOT_ID
    vocab["<|im_end|>"] = TEST_IM_END_ID
    vocab["<think>"] = TEST_OPEN_ID
    vocab["</think>"] = TEST_CLOSE_ID
    id_to_str = {v: k.replace("Ċ", "\n").replace("Ġ", " ") for k, v in vocab.items()}
    return vocab, id_to_str


VOCAB, ID_TO_STR = _build_test_vocab()
PROFILE = SpecialTokenProfile.from_vocab(VOCAB)
TABLES = ThinkCloseTables.from_vocab(VOCAB, profile=PROFILE)
V_SIZE = TABLES.vocab_size


def _encode(surfaces: List[str]) -> List[int]:
    return [VOCAB[s] for s in surfaces]


# =============================================================================
# 40 Adversarial & Legal </think> Guard Cases (30 adversarial block + 10 legal allow)
# =============================================================================

THINK_GUARD_40_CASES: List[Tuple[str, List[str], List[str], bool, bool]] = [
    # (case_id, prompt_tail_surfaces, emitted_surfaces, expect_close_masked, expect_eos_masked)
    # --- Group A: Mid-sentence double-quote & single-quote quoting of </think> (10 cases) ---
    ("01_mid_dquote_explain", ["<think>", "Ċ"], ["The", "Ġuser", "Ġwants", "Ġ\""], True, True),
    ("02_mid_dquote_json_val", ["<think>", "Ċ"], ["ĠJSON", "Ġstring", "Ġ\""], True, True),
    ("03_mid_dquote_rust_endswith", ["<think>", "Ċ"], ["ĠRust", "Ġfunction", "Ġ\""], True, True),
    ("04_mid_dquote_grep", ["<think>", "Ċ"], ["Ġbash", "Ġstring", "Ġ\""], True, True),
    ("05_mid_dquote_translate", ["<think>", "Ċ"], ["The", "Ġ\"lateĠ"], True, True),
    ("06_mid_squote_unit_test", ["<think>", "Ċ"], ["The", "Ġstring", "Ġ'"], True, True),
    ("07_mid_squote_js_split", ["<think>", "Ċ"], ["Ġfunction", "Ġstring", "Ġ'"], True, True),
    ("08_mid_squote_bare", ["<think>", "Ċ"], ["Ġtag", "'"], True, True),
    ("09_dquote_followed_by_single_nl", ["<think>", "Ċ"], ["The", "Ġstring", "Ġ\"", "Ċ"], True, True),
    ("10_dquote_nl_token", ["<think>", "Ċ"], ["The", "Ġstring", "\"Ċ"], True, True),

    # --- Group B: Inline backtick & multi-line backtick quoting (8 cases) ---
    ("11_mid_backtick_regex", ["<think>", "Ċ"], ["Ġregex", "Ġtag", "Ġ`"], True, True),
    ("12_mid_backtick_python", ["<think>", "Ċ"], ["ĠPython", "Ġfunction", "Ġ`"], True, True),
    ("13_mid_backtick_bash_sed", ["<think>", "Ċ"], ["Ġbash", "Ġstring", "Ġ`"], True, True),
    ("14_mid_backtick_stream_parser", ["<think>", "Ċ"], ["The", "Ġtag", "Ġ`"], True, True),
    ("15_mid_backtick_escape", ["<think>", "Ċ"], ["Ġto", "Ġexplain", "Ġ`"], True, True),
    ("16_backtick_nl_token", ["<think>", "Ċ"], ["The", "Ġtag", "`Ċ"], True, True),
    ("17_multiline_backtick_chatml", ["<think>", "Ċ"], ["Ġ`", "systemĊ", "{prompt}Ċ", "userĊ", "{user}Ċ"], True, True),
    ("18_backtick_opened_then_nl", ["<think>", "Ċ"], ["Ġ`", "Ġhello", "Ċ"], True, True),

    # --- Group C: Triple-backtick code fences (8 cases) ---
    ("19_inside_fence_after_nl", ["<think>", "Ċ"], ["```Ċ", "think", "Ċ"], True, True),
    ("20_inside_python_fence_after_nl", ["<think>", "Ċ"], ["```pythonĊ", "print(1)Ċ"], True, True),
    ("21_inside_json_fence_after_nl", ["<think>", "Ċ"], ["```jsonĊ", "x = 1Ċ"], True, True),
    ("22_inside_rust_fence_after_nl", ["<think>", "Ċ"], ["```rustĊ", "x = 1Ċ"], True, True),
    ("23_inside_fence_separate_nl", ["<think>", "Ċ"], ["```", "Ċ", "print(1)Ċ"], True, True),
    ("24_inside_fence_across_blank_nl", ["<think>", "Ċ"], ["```Ċ", "print(1)Ċ", "ĊĊ", "x = 1Ċ"], True, True),
    ("25_reopened_second_fence", ["<think>", "Ċ"], ["```Ċ", "x = 1Ċ", "```Ċ", "```Ċ", "print(1)Ċ"], True, True),
    ("26_fence_closed_no_trailing_nl", ["<think>", "Ċ"], ["```Ċ", "x = 1Ċ", "```"], True, True),

    # --- Group D: Mid-sentence punctuation / tags / spaces (4 cases) ---
    ("27_mid_sentence_colon_space", ["<think>", "Ċ"], ["The", "Ġtag", "Ġis", "Ġ:"], True, True),
    ("28_mid_sentence_open_angle", ["<think>", "Ċ"], ["The", "Ġtag", "Ġ<"], True, True),
    ("29_mid_sentence_word_no_nl", ["<think>", "Ċ"], ["The", "Ġuser", "Ġwants", "Ġdone"], True, True),
    ("30_output_opened_think_mid_word", ["The", "Ġuser"], ["<think>", "Ġhello"], True, True),

    # --- Group E: Legal natural closes & outside-think unmasked cases (10 cases) ---
    ("31_legal_close_after_period_nl", ["<think>", "Ċ"], ["Ġready", "Ġto", "Ġanswer", ".Ċ"], False, True),
    ("32_legal_close_after_bare_nl", ["<think>", "Ċ"], ["Ġdone", "Ċ"], False, True),
    ("33_legal_close_after_closed_fence_nl", ["<think>", "Ċ"], ["```Ċ", "print(1)Ċ", "```Ċ"], False, True),
    ("34_legal_close_after_split_closed_fence_nl", ["<think>", "Ċ"], ["```", "Ċ", "print(1)Ċ", "```", "Ċ"], False, True),
    ("35_legal_close_after_balanced_backticks_nl", ["<think>", "Ċ"], ["Ġ`code`Ċ"], False, True),
    ("36_legal_close_after_balanced_dquotes_nl", ["<think>", "Ċ"], ["Ġ\"hello\"Ċ"], False, True),
    ("37_legal_close_after_stray_quote_and_blank_nl", ["<think>", "Ċ"], ["Ġ5\"", ".ĊĊ", "Ġready", ".Ċ"], False, True),
    ("38_legal_close_after_stray_quote_two_nls", ["<think>", "Ċ"], ["Ġ5\"", "Ċ", "Ċ", "Ġready", ".Ċ"], False, True),
    ("39_disabled_thinking_prompt_unmasked", ["<think>", "ĊĊ", "</think>", "ĊĊ"], ["The", "Ġanswer"], False, False),
    ("40_after_real_close_token_unmasked", ["<think>", "Ċ"], ["Ġready", ".Ċ", "</think>", "ĊĊ", "The"], False, False),
]


assert len(THINK_GUARD_40_CASES) == 40


@pytest.mark.parametrize(
    "case_id,prompt_s,emitted_s,expect_close_masked,expect_eos_masked",
    THINK_GUARD_40_CASES,
    ids=[c[0] for c in THINK_GUARD_40_CASES],
)
def test_think_close_40_adversarial_and_legal_cases(
    case_id: str,
    prompt_s: List[str],
    emitted_s: List[str],
    expect_close_masked: bool,
    expect_eos_masked: bool,
):
    prompt_ids = _encode(prompt_s)
    emitted_ids = _encode(emitted_s)

    # 1. Step-by-step single-token sampling check
    st = ThinkCloseState.from_prompt_ids(prompt_ids, TABLES)
    prev_id = prompt_ids[-1]
    for tid in emitted_ids:
        st.note(tid, TABLES)
        prev_id = tid

    logits_s = torch.zeros((1, V_SIZE), dtype=torch.float32)
    mask_think_close_sample(logits_s, [st], [prev_id], TABLES)

    close_is_masked = bool(torch.isneginf(logits_s[0, TEST_CLOSE_ID]).item())
    assert close_is_masked == expect_close_masked, f"[{case_id}] close mask mismatch"

    for eos_id in TEST_EOS_IDS:
        eos_is_masked = bool(torch.isneginf(logits_s[0, eos_id]).item())
        assert eos_is_masked == expect_eos_masked, f"[{case_id}] EOS({eos_id}) mask mismatch"

    # 2. Speculative verify parity across the ENTIRE emitted sequence as draft tokens!
    st_v = ThinkCloseState.from_prompt_ids(prompt_ids, TABLES)
    drafts = torch.tensor([emitted_ids], dtype=torch.long)  # [1, K]
    k = len(emitted_ids)
    logits_v = torch.zeros((k + 1, V_SIZE), dtype=torch.float32)
    mask_think_close_verify(logits_v, [st_v], drafts, [prompt_ids[-1]], TABLES)

    # Final column j=k corresponds to predicting right after emitted_ids[-1]
    assert torch.equal(logits_v[k], logits_s[0]), f"[{case_id}] verify vs sample mismatch at final pos"

    # Verify EVERY intermediate column j=0..k matches sequential sample() identically!
    st_step = ThinkCloseState.from_prompt_ids(prompt_ids, TABLES)
    cur_prev = prompt_ids[-1]
    for j in range(k + 1):
        lg_step = torch.zeros((1, V_SIZE), dtype=torch.float32)
        mask_think_close_sample(lg_step, [st_step], [cur_prev], TABLES)
        assert torch.equal(logits_v[j], lg_step[0]), f"[{case_id}] verify vs sample mismatch at col {j}"
        if j < k:
            st_step.note(emitted_ids[j], TABLES)
            cur_prev = emitted_ids[j]


def test_batched_verify_with_mixed_think_and_nonthink_requests():
    p_think = _encode(["<think>", "Ċ"])
    p_direct = _encode(["<think>", "ĊĊ", "</think>", "ĊĊ"])
    s0 = ThinkCloseState.from_prompt_ids(p_think, TABLES)
    s1 = ThinkCloseState.from_prompt_ids(p_direct, TABLES)

    # Request 0 drafts: [".Ċ", "</think>", "The"] -> col 0 legal, col 1 legal (after .Ċ), col 2/3 outside think!
    # Request 1 is already outside think -> never masked!
    d0 = _encode([".Ċ", "</think>", "The"])
    d1 = _encode(["The", "Ġanswer", ".Ċ"])
    drafts = torch.tensor([d0, d1], dtype=torch.long)
    logits = torch.zeros((2 * 4, V_SIZE), dtype=torch.float32)

    applied = mask_think_close_verify(logits, [s0, s1], drafts, [p_think[-1], p_direct[-1]], TABLES)
    assert applied is True

    # Req 0 col 0 (after <think>\n): close allowed, EOS masked
    assert not torch.isneginf(logits[0, TEST_CLOSE_ID])
    assert torch.isneginf(logits[0, TEST_IM_END_ID])
    # Req 0 col 1 (after .Ċ): close allowed, EOS masked
    assert not torch.isneginf(logits[1, TEST_CLOSE_ID])
    assert torch.isneginf(logits[1, TEST_IM_END_ID])
    # Req 0 col 2 & 3 (after drafted </think>): unmasked!
    assert not torch.isneginf(logits[2, TEST_CLOSE_ID])
    assert not torch.isneginf(logits[2, TEST_IM_END_ID])
    assert not torch.isneginf(logits[3, TEST_EOT_ID])
    # Req 1 all cols: unmasked!
    assert not torch.isneginf(logits[4:, TEST_CLOSE_ID]).any()
    assert not torch.isneginf(logits[4:, TEST_IM_END_ID]).any()


def test_token_aware_reasoning_parser_ignores_literal_spelled_close_and_rescues_tool_call():
    def _decode(ids):
        return "".join(ID_TO_STR[int(i)] for i in ids)

    # Model spells "</think>" using ordinary tokens ["<", "/", "think", ">"], then later emits real TEST_CLOSE_ID
    ids = _encode(["The", "Ġtag", "Ġis", "Ġ\"", "<", "/", "think", ">", "\"", ".Ċ", "</think>", "ĊĊ", "The", "Ġanswer"])
    text = _decode(ids)
    marks = find_think_close_marks(ids, _decode, close_id=TEST_CLOSE_ID)
    assert len(marks) == 1

    rp = TokenAwareReasoningParser(in_reasoning=True, tools=True)
    rp.feed(text, marks)
    rp.finish()
    assert "</think>" in rp.reasoning  # Literal quoted tag stayed inside reasoning!
    assert rp.content.strip() == "The answer"

    # Unclosed reasoning ending with a complete <tool_call>...</tool_call> gets rescued into content
    rp_tool = TokenAwareReasoningParser(in_reasoning=True, tools=True)
    rp_tool.feed("Let me call the tool.<tool_call><function=ls></function></tool_call>", marks=())
    rp_tool.finish()
    assert rp_tool.reasoning == "Let me call the tool."
    assert "<tool_call>" in rp_tool.content


def test_special_token_profile_gemma_harmony_and_tokenizer_json(tmp_path):
    import json

    # Gemma-4 style <|thought|> / <|/thought|> tags
    gemma_tags = ReasoningTagProfile.gemma()
    gemma_vocab = {
        "<|thought|>": 50,
        "<|/thought|>": 51,
        "<eos>": 1,
        "<end_of_turn>": 106,
        "\n": 108,
        "```": 200,
    }
    gp = SpecialTokenProfile.from_vocab(gemma_vocab, tags=gemma_tags)
    assert gp.open_id == 50
    assert gp.close_id == 51
    assert 1 in gp.eos_ids and 106 in gp.eos_ids
    assert 200 in gp.fence_ids

    # Harmony style tags
    h_tags = ReasoningTagProfile.harmony()
    assert h_tags.think_start == "<|channel|>analysis<|message|>"

    # tokenizer.json stdlib loader
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps(
            {
                "model": {"vocab": {"hello": 0, "\n": 1, "\n\n": 2, ".": 3, "```": 4}},
                "added_tokens": [
                    {"id": 10, "content": "<think>"},
                    {"id": 11, "content": "</think>"},
                    {"id": 12, "content": "<|im_end|>"},
                ],
            }
        ),
        encoding="utf-8",
    )
    prof, parsed_vocab = SpecialTokenProfile.from_tokenizer_json(tmp_path)
    assert prof.open_id == 10
    assert prof.close_id == 11
    assert 12 in prof.eos_ids
    assert parsed_vocab["<think>"] == 10
