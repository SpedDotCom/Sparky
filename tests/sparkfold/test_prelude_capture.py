"""CPU-only unit tests for prelude capture and PreludeCacheShard round-trip.

Covers:
  1. Chunked ``lm_head`` top-K + ``teacher_close_logprob`` extraction exactness (< 1e-6 vs full
     ``F.log_softmax``) including when ``close_id`` is NOT in top-K and under extreme logit scales.
  2. ``capture_sequence_with_sparkfold`` multi-chunk prefill against a mock SparkFold engine
     verifying delayed-HC ``_writeback`` snapshot at ``core_start - 1``, full-sequence ``_readout``,
     chunked ``lm_head``, and ``T=1`` isolation.
  3. ``capture_dataset_to_shard(..., synthetic_smoke=True)`` + CLI: JSONL loading, prompt ``-100``
     preservation, padding (``pad_id=0``, ``labels=-100``, ``think_mask=False``, ``ce_mask=False``),
     short-``xhigh`` ``</think>`` CE masking, atomic safetensors/JSON write + SHA256, and
     ``PreludeCacheShard`` round-trip readback.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Sequence

import pytest
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from training.fnq_heal_runner import PreludeCacheShard
from training.qwen38_tokens import THINK_CLOSE_ID, THINK_OPEN_ID
from training.capture_prelude_shard import (
    capture_dataset_to_shard,
    capture_sequence_with_sparkfold,
    compute_file_sha256,
    extract_chunked_head_logprobs,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
CAPTURE_SCRIPT = REPO_ROOT / "training" / "capture_prelude_shard.py"


def _cpu_env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{REPO_ROOT}"
    env.update(extra)
    return env


# =============================================================================
# 1. Chunked lm_head Top-K + Exact teacher_close_logprob Tests
# =============================================================================


def test_extract_chunked_head_logprobs_exact_including_out_of_topk():
    torch.manual_seed(1234)
    S, D, V = 173, 32, 512
    topk = 16
    close_id = 407
    chunk_rows = 64

    mixed = torch.randn(S, D, dtype=torch.float32)
    head_w = torch.randn(V, D, dtype=torch.float32) * 0.4
    head_b = torch.zeros(V, dtype=torch.float32)
    # Force close_id far outside top-K on most rows, and inside top-K on specific rows.
    head_b[close_id] = -25.0

    seen_chunk_sizes: List[int] = []

    def head_fn(x_chunk: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
        n = int(x_chunk.shape[0])
        assert n == (r1 - r0)
        seen_chunk_sizes.append(n)
        logits = F.linear(x_chunk, head_w, head_b)
        # Put close_id inside top-K on rows divisible by 19 so both regimes are exercised.
        for i in range(n):
            if (r0 + i) % 19 == 0:
                logits[i, close_id] = logits[i].max() + 5.0
        return logits

    tk_ids, tk_lp, cl_lp = extract_chunked_head_logprobs(
        mixed,
        head_fn,
        topk=topk,
        close_id=close_id,
        chunk_rows=chunk_rows,
        out_device="cpu",
    )

    assert seen_chunk_sizes == [64, 64, 45]
    assert max(seen_chunk_sizes) <= chunk_rows
    assert tk_ids.shape == (S, topk) and tk_ids.dtype == torch.int32
    assert tk_lp.shape == (S, topk) and tk_lp.dtype == torch.float32
    assert cl_lp.shape == (S,) and cl_lp.dtype == torch.float32

    # Reference full-vocab F.log_softmax
    full_logits = F.linear(mixed, head_w, head_b)
    for row in range(0, S, 19):
        full_logits[row, close_id] = full_logits[row].max() + 5.0
    ref_log_probs = F.log_softmax(full_logits.float(), dim=-1)
    ref_top_lp, ref_top_ids = torch.topk(ref_log_probs, k=topk, dim=-1, largest=True, sorted=True)
    ref_close_lp = ref_log_probs[:, close_id]

    # Confirm close_id is genuinely outside top-K on the non-multiples-of-19 rows!
    in_topk = (tk_ids == close_id).any(dim=-1)
    assert int((~in_topk).sum().item()) > S // 2
    assert int(in_topk.sum().item()) >= len(range(0, S, 19))

    assert torch.equal(tk_ids.to(torch.int64), ref_top_ids)
    assert float((tk_lp - ref_top_lp).abs().max().item()) < 1e-6
    assert float((cl_lp - ref_close_lp).abs().max().item()) < 1e-6


def test_extract_chunked_head_logprobs_extreme_logit_shift_and_bf16():
    torch.manual_seed(77)
    S, D, V = 35, 16, 128
    close_id = 127
    mixed = torch.randn(S, D, dtype=torch.bfloat16)
    w = torch.randn(V, D, dtype=torch.bfloat16)

    def head_fn(x_chunk: torch.Tensor, r0: int, r1: int) -> torch.Tensor:
        # Large constant offset (+5000) + negative outlier on close_id
        lg = F.linear(x_chunk, w).float() + 5000.0
        lg[:, close_id] -= 40.0
        return lg.to(torch.bfloat16)

    tk_ids, tk_lp, cl_lp = extract_chunked_head_logprobs(
        mixed,
        head_fn,
        topk=8,
        close_id=close_id,
        chunk_rows=10,
        out_device="cpu",
    )

    ref_logits = head_fn(mixed, 0, S).float()
    ref_lp = F.log_softmax(ref_logits, dim=-1)
    ref_top_lp, _ = torch.topk(ref_lp, k=8, dim=-1, largest=True, sorted=True)
    ref_close_lp = ref_lp[:, close_id]

    assert torch.isfinite(tk_lp).all()
    assert torch.isfinite(cl_lp).all()
    assert float((tk_lp - ref_top_lp).abs().max().item()) < 1e-6
    assert float((cl_lp - ref_close_lp).abs().max().item()) < 1e-6
    assert bool((tk_lp <= 1e-6).all().item())
    assert bool((cl_lp <= 1e-6).all().item())
    assert not bool((tk_ids == close_id).any().item())


# =============================================================================
# 2. capture_sequence_with_sparkfold Multi-Chunk Mock Engine Test
# =============================================================================


@dataclass
class _MockCfg:
    streams: int = 4
    hidden: int = 8
    vocab: int = 64
    eps: float = 1e-6
    low: int = 4


class _MockHead:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight  # [V, D]
        self.n = int(weight.shape[0])


class _MockLayer:
    def __init__(self, index: int, scale: float) -> None:
        self.index = index
        self.scale = scale


class _MockWeights:
    def __init__(self, cfg: _MockCfg, num_layers: int = 6) -> None:
        self.cfg = cfg
        self.comm = None
        self.meta: dict[str, Any] = {}
        gen = torch.Generator().manual_seed(999)
        self.embed_table = torch.randn(cfg.vocab, cfg.hidden, generator=gen, dtype=torch.bfloat16)
        self.layers = [_MockLayer(i, 0.05 * (i + 1)) for i in range(num_layers)]
        self.mixer = object()
        head_w = torch.randn(cfg.vocab, cfg.hidden, generator=gen, dtype=torch.float32) * 0.5
        # Suppress close_id=61 so it sits cleanly outside top-K on almost every token.
        head_w[61] = -3.0
        self.head = _MockHead(head_w.to(torch.bfloat16))


class _MockBuffers:
    def __init__(self, cfg: _MockCfg, rows: int) -> None:
        wide = cfg.streams * cfg.hidden
        self.rows = rows
        self.prefill = True
        self.ids = torch.zeros(rows, dtype=torch.int32)
        self.h = torch.zeros(rows, wide, dtype=torch.bfloat16)
        self.streams = torch.zeros(rows, wide, dtype=torch.bfloat16)
        self.mixed = torch.zeros(rows, cfg.hidden, dtype=torch.bfloat16)
        self.xs_mixed = torch.zeros(rows, 1, dtype=torch.float32)


class _MockState:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.pos = 0
        self.loop_state = "SENTINEL_LOOP_STATE"


class _MockInnerEngine:
    def __init__(self, w: _MockWeights, capacity: int = 64, prefill_rows: int = 7) -> None:
        self.w = w
        self.prefill_rows = prefill_rows
        self.pbuf = _MockBuffers(w.cfg, prefill_rows)
        self.st = _MockState(capacity)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self.st.pos = 0


class _MockFlashNextEngine:
    def __init__(self, w: _MockWeights, capacity: int = 64, prefill_rows: int = 7) -> None:
        self.w = w
        self.e = _MockInnerEngine(w, capacity=capacity, prefill_rows=prefill_rows)


def test_capture_sequence_with_sparkfold_multichunk_exact():
    cfg = _MockCfg(streams=4, hidden=8, vocab=64)
    w = _MockWeights(cfg, num_layers=6)
    fe = _MockFlashNextEngine(w, capacity=32, prefill_rows=7)
    seq = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 60]  # S=17 -> chunks 7, 7, 3
    core_start = 2
    close_id = 61
    topk = 8
    head_chunk_rows = 4

    events: List[str] = []
    mm_chunk_sizes: List[int] = []
    readout_rows: List[int] = []

    def stage_fn(weights, b, windows):
        st, toks = windows[0]
        r = len(toks)
        b.ids[:r].copy_(torch.tensor(toks, dtype=torch.int32))
        events.append(f"stage:{r}")
        return [(st, 0, r)]

    def embed_fn(weights, ids, streams, out):
        base = weights.embed_table[ids.long()]  # [R, D]
        out.copy_(base.repeat(1, streams))
        events.append(f"embed:{ids.shape[0]}")

    def image_embed_fn(segs, b, streams):
        events.append("image_embed")

    def writeback_fn(h, b, R, c, pending):
        mode, delta = pending
        assert mode == 2
        h[:R].copy_((h[:R].float() + delta.float()).to(torch.bfloat16))
        events.append(f"writeback:{R}")

    def layer_fn(layer, weights, segs, b, R, pending):
        if pending is not None:
            writeback_fn(b.h, b, R, weights.cfg, pending)
        events.append(f"layer:{layer.index}:pending={pending is not None}")
        # Deterministic per-layer BF16 delta depending on current b.h
        delta = (b.h[:R].float() * layer.scale + float(layer.index + 1) * 0.1).to(torch.bfloat16)
        return (2, delta)

    def readout_fn(mixer, b, streams, R, eps, n_streams, low, inject):
        readout_rows.append(R)
        # Mean across streams -> [R, D] bf16
        b.mixed[:R].copy_(streams[:R].float().view(R, n_streams, -1).mean(dim=1).to(torch.bfloat16))
        events.append(f"readout:{R}")

    def mm_fn(x, head, xs, out, b):
        mm_chunk_sizes.append(int(x.shape[0]))
        out.copy_(F.linear(x.float(), head.weight.float()).to(out.dtype))
        return out

    def commit_fn(weights, st, b, R, keep):
        assert R == keep
        assert st.loop_state is None, "loop_state must be detached during pure T=1 capture"
        st.pos += keep
        events.append(f"commit:{keep}")

    primitives = {
        "stage": stage_fn,
        "_embed": embed_fn,
        "image_embed": image_embed_fn,
        "layer_forward": layer_fn,
        "_writeback": writeback_fn,
        "_readout": readout_fn,
        "_mm": mm_fn,
        "commit": commit_fn,
    }

    got = capture_sequence_with_sparkfold(
        fe,
        seq,
        core_start=core_start,
        topk=topk,
        close_id=close_id,
        head_chunk_rows=head_chunk_rows,
        primitives=primitives,
    )

    assert fe.e.reset_calls == 1
    assert fe.e.st.pos == len(seq)
    # loop_state sentinel must be restored cleanly in finally
    assert fe.e.st.loop_state == "SENTINEL_LOOP_STATE"
    # All rows read out per chunk (7, 7, 3), never truncated to ends=1
    assert readout_rows == [7, 7, 3]
    # lm_head never exceeded head_chunk_rows=4
    assert mm_chunk_sizes == [4, 3, 4, 3, 3]
    # Layer core_start started with pending=False because writeback materialized prelude before it!
    assert "layer:2:pending=False" in events
    assert "layer:1:pending=True" in events

    # Compute independent analytical reference over full sequence
    h_ref = w.embed_table[torch.tensor(seq, dtype=torch.long)].repeat(1, cfg.streams)
    h_prelude_ref = None
    for lid, layer in enumerate(w.layers):
        delta = (h_ref.float() * layer.scale + float(lid + 1) * 0.1).to(torch.bfloat16)
        h_ref = (h_ref.float() + delta.float()).to(torch.bfloat16)
        if lid == core_start - 1:
            h_prelude_ref = h_ref.clone()
    assert h_prelude_ref is not None
    mixed_ref = h_ref.float().view(len(seq), cfg.streams, cfg.hidden).mean(dim=1).to(torch.bfloat16)
    logits_ref = F.linear(mixed_ref.float(), w.head.weight.float()).to(torch.bfloat16).float()
    lp_ref = F.log_softmax(logits_ref, dim=-1)
    top_lp_ref, top_ids_ref = torch.topk(lp_ref, k=topk, dim=-1, largest=True, sorted=True)
    close_lp_ref = lp_ref[:, close_id]

    assert got["h_prelude"].shape == (len(seq), cfg.streams * cfg.hidden)
    assert got["h_prelude"].dtype == torch.bfloat16
    assert torch.equal(got["h_prelude"], h_prelude_ref)

    assert got["teacher_topk_ids"].shape == (len(seq), topk)
    assert got["teacher_topk_ids"].dtype == torch.int32
    assert torch.equal(got["teacher_topk_ids"].to(torch.int64), top_ids_ref)

    assert got["teacher_topk_logprobs"].shape == (len(seq), topk)
    assert got["teacher_topk_logprobs"].dtype == torch.float32
    assert float((got["teacher_topk_logprobs"] - top_lp_ref).abs().max().item()) < 1e-6

    assert got["teacher_close_logprob"].shape == (len(seq),)
    assert got["teacher_close_logprob"].dtype == torch.float32
    assert float((got["teacher_close_logprob"] - close_lp_ref).abs().max().item()) < 1e-6
    assert not bool((got["teacher_topk_ids"] == close_id).any().item())


# =============================================================================
# 3. capture_dataset_to_shard(..., synthetic_smoke=True) + CLI Tests
# =============================================================================


def _write_sample_jsonl(path: Path) -> Path:
    records = [
        # 0: Short xhigh trace -> </think> CE MUST be masked to False!
        {
            "input_ids": [10, 11, 12, THINK_OPEN_ID, 20, 21, 22, 23, 24, THINK_CLOSE_ID, 30, 31, 32],
            "labels": [-100, -100, -100, THINK_OPEN_ID, 20, 21, 22, 23, 24, THINK_CLOSE_ID, 30, 31, 32],
            "effort": "xhigh",
        },
        # 1: Short low trace -> </think> CE MUST stay True!
        {
            "input_ids": [10, 11, 12, THINK_OPEN_ID, 20, 21, 22, 23, 24, THINK_CLOSE_ID, 30, 31, 32],
            "labels": [-100, -100, -100, THINK_OPEN_ID, 20, 21, 22, 23, 24, THINK_CLOSE_ID, 30, 31, 32],
            "effort": "low",
        },
        # 2: Direct trace using prompt_len fallback (no explicit labels)
        {
            "input_ids": [40, 41, 42, 43, 50, 51, 52, 53, 54],
            "prompt_len": 4,
            "effort": "direct",
        },
        # 3: Truncated trace ending INSIDE <think> (unclosed) -> padded tail MUST have think_mask=0, ce_mask=0
        {
            "input_ids": [60, 61, THINK_OPEN_ID, 70, 71, 72, 73],
            "labels": [-100, -100, THINK_OPEN_ID, 70, 71, 72, 73],
            "effort": "medium",
        },
    ]
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return path


def test_capture_dataset_to_shard_synthetic_smoke_and_roundtrip(tmp_path: Path):
    jsonl = _write_sample_jsonl(tmp_path / "traces.jsonl")
    out_sf = tmp_path / "prelude_g0.safetensors"

    summary = capture_dataset_to_shard(
        jsonl,
        out_sf,
        geometry="G0",
        max_seq_len=24,
        topk=16,
        synthetic_smoke=True,
    )

    out_json = out_sf.with_suffix(".json")
    assert out_sf.is_file()
    assert out_json.is_file()
    assert summary["shard_path"] == str(out_sf)
    assert summary["manifest_path"] == str(out_json)
    assert summary["sha256"] == compute_file_sha256(out_sf)
    assert summary["geometry"] == "G0"
    assert summary["core_start"] == 16
    assert summary["num_samples"] == 4
    assert summary["seq_len"] == 24
    assert summary["teacher_topk"] == 16
    assert summary["xhigh_close_masked_count"] == 1
    assert summary["synthetic_smoke"] is True

    manifest = json.loads(out_json.read_text(encoding="utf-8"))
    assert manifest["sha256"] == summary["sha256"]
    assert manifest["core_start"] == 16
    assert manifest["has_teacher_topk"] is True
    assert manifest["has_teacher_close_logprob"] is True
    assert manifest["has_labels"] is True
    assert manifest["has_ce_mask"] is True

    # Verify raw safetensors schema, shapes, dtypes, and values
    raw = load_file(str(out_sf), device="cpu")
    expected_keys = {
        "h_prelude",
        "input_ids",
        "labels",
        "think_mask",
        "ce_mask",
        "teacher_topk_ids",
        "teacher_topk_logprobs",
        "teacher_close_logprob",
    }
    assert expected_keys.issubset(set(raw.keys()))

    assert raw["h_prelude"].shape == (4, 24, 4 * 64)
    assert raw["h_prelude"].dtype == torch.bfloat16
    assert raw["input_ids"].shape == (4, 24) and raw["input_ids"].dtype == torch.int64
    assert raw["labels"].shape == (4, 24) and raw["labels"].dtype in (torch.int32, torch.int64)
    assert raw["think_mask"].shape == (4, 24) and raw["think_mask"].dtype == torch.uint8
    assert raw["ce_mask"].shape == (4, 24) and raw["ce_mask"].dtype == torch.uint8
    assert raw["teacher_topk_ids"].shape == (4, 24, 16) and raw["teacher_topk_ids"].dtype == torch.int32
    assert raw["teacher_topk_logprobs"].shape == (4, 24, 16) and raw["teacher_topk_logprobs"].dtype == torch.float32
    assert raw["teacher_close_logprob"].shape == (4, 24) and raw["teacher_close_logprob"].dtype == torch.float32

    # Check finiteness & probability validity
    assert torch.isfinite(raw["h_prelude"]).all()
    assert torch.isfinite(raw["teacher_topk_logprobs"]).all()
    assert torch.isfinite(raw["teacher_close_logprob"]).all()
    assert bool((raw["teacher_topk_logprobs"] <= 1e-6).all().item())
    assert bool((raw["teacher_close_logprob"] <= 1e-6).all().item())
    prob_sum = torch.exp(raw["teacher_topk_logprobs"]).sum(dim=-1)
    assert bool((prob_sum <= 1.0 + 1e-4).all().item())

    # Trace 0 (short xhigh): prompt -100 masked, <think>..interior masked in think_mask, </think> CE masked!
    assert raw["labels"][0, :3].tolist() == [-100, -100, -100]
    assert raw["ce_mask"][0, :3].tolist() == [0, 0, 0]
    # Position 9 is THINK_CLOSE_ID: short-xhigh MUST mask CE on </think> to 0!
    assert int(raw["input_ids"][0, 9].item()) == THINK_CLOSE_ID
    assert int(raw["labels"][0, 9].item()) == THINK_CLOSE_ID
    assert int(raw["ce_mask"][0, 9].item()) == 0
    # Interior think positions [3..8] and visible answer [10..12] stay CE-supervised
    assert raw["ce_mask"][0, 3:9].tolist() == [1, 1, 1, 1, 1, 1]
    assert raw["ce_mask"][0, 10:13].tolist() == [1, 1, 1]
    # think_mask covers <think> and interior [3..8], excludes </think> (pos 9) and visible [10..12]
    assert raw["think_mask"][0, :3].tolist() == [0, 0, 0]
    assert raw["think_mask"][0, 3:9].tolist() == [1, 1, 1, 1, 1, 1]
    assert raw["think_mask"][0, 9:13].tolist() == [0, 0, 0, 0]
    # Padded tail [13..23] has pad_id=0, labels=-100, think_mask=0, ce_mask=0
    assert (raw["input_ids"][0, 13:] == 0).all()
    assert (raw["labels"][0, 13:] == -100).all()
    assert (raw["think_mask"][0, 13:] == 0).all()
    assert (raw["ce_mask"][0, 13:] == 0).all()

    # Trace 1 (low): </think> at position 9 MUST remain CE-supervised (1)!
    assert int(raw["ce_mask"][1, 9].item()) == 1
    assert raw["think_mask"][1, 3:9].tolist() == [1, 1, 1, 1, 1, 1]

    # Trace 2 (direct with prompt_len=4): no think tokens, first 4 masked to -100
    assert raw["labels"][2, :4].tolist() == [-100, -100, -100, -100]
    assert raw["ce_mask"][2, :4].tolist() == [0, 0, 0, 0]
    assert raw["ce_mask"][2, 4:9].tolist() == [1, 1, 1, 1, 1]
    assert (raw["think_mask"][2] == 0).all()

    # Trace 3 (unclosed <think> truncated at len=7): padded tail [7..23] MUST have think_mask=0!
    assert raw["think_mask"][3, 2:7].tolist() == [1, 1, 1, 1, 1]
    assert (raw["think_mask"][3, 7:] == 0).all()
    assert (raw["ce_mask"][3, 7:] == 0).all()
    assert (raw["input_ids"][3, 7:] == 0).all()
    assert (raw["labels"][3, 7:] == -100).all()

    # Verify PreludeCacheShard compatibility round-trip!
    with PreludeCacheShard.open(out_sf) as shard:
        assert len(shard) == 4
        assert shard.seq_len == 24
        assert shard.core_start == 16
        assert shard.hc_count == 4
        assert shard.hidden_size == 64
        assert shard.has_teacher_topk is True
        assert shard.teacher_topk == 16
        batch = shard.read_batch([0, 2])
        assert batch.h_prelude.shape == (2, 24, 256)
        assert batch.input_ids.shape == (2, 24)
        assert batch.think_mask.shape == (2, 24) and batch.think_mask.dtype == torch.bool
        assert batch.teacher_topk_ids is not None and batch.teacher_topk_ids.shape == (2, 24, 16)
        assert batch.teacher_topk_logprobs is not None and batch.teacher_topk_logprobs.shape == (2, 24, 16)
        if getattr(shard, "has_labels", False):
            assert batch.labels is not None and batch.labels.shape == (2, 24) and batch.labels.dtype == torch.int64
            assert batch.labels[0, :3].tolist() == [-100, -100, -100]
            assert batch.labels[1, :4].tolist() == [-100, -100, -100, -100]
        if getattr(shard, "has_ce_mask", False):
            assert batch.ce_mask is not None and batch.ce_mask.shape == (2, 24) and batch.ce_mask.dtype == torch.bool
            assert bool(batch.ce_mask[0, 9].item()) is False  # short-xhigh </think> masked!
        if getattr(shard, "has_teacher_close_logprob", False):
            assert (
                batch.teacher_close_logprob is not None
                and batch.teacher_close_logprob.shape == (2, 24)
                and batch.teacher_close_logprob.dtype == torch.float32
            )


def test_capture_prelude_shard_cli_g3_and_max_items(tmp_path: Path):
    jsonl = _write_sample_jsonl(tmp_path / "traces.jsonl")
    out_sf = tmp_path / "prelude_g3.safetensors"

    proc = subprocess.run(
        [
            sys.executable,
            str(CAPTURE_SCRIPT),
            "--dataset",
            str(jsonl),
            "--out",
            str(out_sf),
            "--geometry",
            "G3",
            "--max-seq-len",
            "20",
            "--max-items",
            "2",
            "--topk",
            "8",
            "--synthetic-smoke",
        ],
        cwd=str(REPO_ROOT),
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    payload = json.loads(proc.stdout.strip())
    assert payload["geometry"] == "G3"
    assert payload["core_start"] == 20
    assert payload["num_samples"] == 2
    assert payload["seq_len"] == 20
    assert payload["teacher_topk"] == 8
    assert out_sf.is_file()
    assert out_sf.with_suffix(".json").is_file()
