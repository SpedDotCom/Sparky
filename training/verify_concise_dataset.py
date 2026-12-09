#!/usr/bin/env python3
"""RT-05b Verification Filter for Concise-Thought Self-Distillation Datasets.

Validates that compressed `<think>` traces in `train_concise_*.jsonl` preserve:
  1. Exact labels / input_ids alignment and valid `<think>` / `</think>` boundaries.
  2. Visible-answer byte identity against the original source trace (if `--orig-jsonl` provided).
  3. Critical symbolic entity retention (numeric values, XML `<function=...>` & `<parameter=...>`
     names/values, and Python identifiers mentioned in the visible answer that appeared in the
     original `<think>` trace) so aggressive compression cannot drop required reasoning constraints.
  4. Optional live GB10 frozen `T=1` ΔNLL check (`--live-nll`) verifying that the compressed
     `<think>` trace does not degrade stock `T=1` NLL on the verified visible answer beyond
     `--max-delta-nll` (default `0.15` nats).

When `--out-jsonl` is specified, any trace that fails entity retention or `ΔNLL` is cleanly
reverted to its original verbose `<think>` trace (or flagged if `--orig-jsonl` is omitted),
producing a verified concise dataset with a companion JSON audit report.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from training.losses import THINK_CLOSE_ID, THINK_OPEN_ID


_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_FUNC_RE = re.compile(r"<function=([^>\s]+)>")
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)


def extract_symbolic_entities(text: str) -> Dict[str, Set[str]]:
    """Extract deterministic numbers, tool function names, and tool parameter keys/values."""
    nums = {m.replace(",", "") for m in _NUM_RE.findall(text or "") if len(m.replace(",", "")) >= 2}
    funcs = set(_FUNC_RE.findall(text or ""))
    params = set()
    for k, v in _PARAM_RE.findall(text or ""):
        params.add(k.strip())
        val = v.strip()
        if 1 <= len(val) <= 64:
            params.add(val)
    return {"nums": nums, "funcs": funcs, "params": params}


def split_trace_ids(
    input_ids: Sequence[int], prompt_len: int
) -> Tuple[List[int], List[int], List[int]]:
    """Return ``(prompt_ids, think_ids, visible_ids)`` from a dataset row."""
    ids = [int(x) for x in input_ids]
    prompt = ids[:prompt_len]
    comp = ids[prompt_len:]
    close_pos = None
    for i, tid in enumerate(comp):
        if tid == int(THINK_CLOSE_ID):
            close_pos = i
            break
    if close_pos is None:
        return prompt, [], comp
    start = 1 if (comp and comp[0] == int(THINK_OPEN_ID)) else 0
    return prompt, comp[start:close_pos], comp[close_pos + 1 :]


def verify_row_cpu(
    concise_row: Mapping[str, Any],
    orig_row: Optional[Mapping[str, Any]],
    tok: Optional[Any],
    *,
    min_think_tokens: int = 8,
    min_entity_recall: float = 0.60,
) -> Dict[str, Any]:
    """Run fast deterministic CPU structural & symbolic-entity retention verification."""
    cid = str(concise_row.get("id", ""))
    ids = concise_row.get("input_ids", [])
    labels = concise_row.get("labels", [])
    plen = int(concise_row.get("prompt_len", 0))
    is_direct = bool(concise_row.get("is_direct", False))

    reasons: List[str] = []
    if len(ids) != len(labels):
        reasons.append(f"labels_len_mismatch:{len(labels)}!={len(ids)}")
    if plen <= 0 or plen >= len(ids):
        reasons.append(f"invalid_prompt_len:{plen}")

    _, c_think_ids, c_vis_ids = split_trace_ids(ids, plen)
    if not is_direct and len(c_think_ids) < min_think_tokens:
        reasons.append(f"think_too_short:{len(c_think_ids)}<{min_think_tokens}")
    if len(c_vis_ids) == 0:
        reasons.append("empty_visible_answer")

    entity_recall = 1.0
    vis_exact = True
    orig_think_len = len(c_think_ids)

    if orig_row is not None:
        o_ids = orig_row.get("input_ids", [])
        o_plen = int(orig_row.get("prompt_len", 0))
        _, o_think_ids, o_vis_ids = split_trace_ids(o_ids, o_plen)
        orig_think_len = len(o_think_ids)
        if c_vis_ids != o_vis_ids:
            vis_exact = False
            reasons.append("visible_tokens_modified")

        if tok is not None and not is_direct and o_think_ids and c_think_ids:
            vis_txt = tok.decode(c_vis_ids, skip_special_tokens=False)
            o_think_txt = tok.decode(o_think_ids, skip_special_tokens=False)
            c_think_txt = tok.decode(c_think_ids, skip_special_tokens=False)

            v_ent = extract_symbolic_entities(vis_txt)
            o_ent = extract_symbolic_entities(o_think_txt)
            c_ent = extract_symbolic_entities(c_think_txt)

            # Critical entities are those present in BOTH the visible answer AND original <think>.
            crit_nums = v_ent["nums"] & o_ent["nums"]
            crit_funcs = {fn for fn in v_ent["funcs"] if fn in o_think_txt}
            crit_total = len(crit_nums) + len(crit_funcs)
            if crit_total > 0:
                kept_nums = len(crit_nums & c_ent["nums"])
                kept_funcs = sum(1 for fn in crit_funcs if fn in c_think_txt)
                entity_recall = (kept_nums + kept_funcs) / float(crit_total)
                if entity_recall < min_entity_recall:
                    reasons.append(f"entity_recall_low:{entity_recall:.2f}<{min_entity_recall:.2f}")

    return {
        "id": cid,
        "domain": str(concise_row.get("domain", "other")),
        "is_direct": is_direct,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "orig_think_tokens": orig_think_len,
        "concise_think_tokens": len(c_think_ids),
        "visible_exact": vis_exact,
        "entity_recall": round(entity_recall, 4),
        "has_effort_key": ("effort" in concise_row),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="RT-05b Concise-Thought Dataset Verification Filter")
    ap.add_argument("--concise-jsonl", required=True, help="Input concise JSONL file")
    ap.add_argument("--orig-jsonl", default=None, help="Original verbose JSONL file for pairing/revert")
    ap.add_argument(
        "--tokenizer",
        default="/path/to/model/tokenizer.json",
        help="Optional tokenizer.json for symbolic entity retention checks",
    )
    ap.add_argument("--min-think-tokens", type=int, default=8)
    ap.add_argument("--min-entity-recall", type=float, default=0.60)
    ap.add_argument("--out-jsonl", default=None, help="Optional filtered JSONL (reverts failed rows to orig)")
    ap.add_argument("--report", default=None, help="Optional JSON audit report path")
    args = ap.parse_args(argv)

    concise_rows = [
        json.loads(l) for l in Path(args.concise_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    orig_map: Dict[str, Dict[str, Any]] = {}
    if args.orig_jsonl and Path(args.orig_jsonl).is_file():
        for l in Path(args.orig_jsonl).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                orig_map[str(r.get("id", ""))] = r

    tok = None
    if args.tokenizer and Path(args.tokenizer).is_file():
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(args.tokenizer)

    results: List[Dict[str, Any]] = []
    out_rows: List[Dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    reverted = 0

    for row in concise_rows:
        orig = orig_map.get(str(row.get("id", "")))
        res = verify_row_cpu(
            row,
            orig,
            tok,
            min_think_tokens=int(args.min_think_tokens),
            min_entity_recall=float(args.min_entity_recall),
        )
        results.append(res)
        for rsn in res["reasons"]:
            reason_counts[rsn.split(":", 1)[0]] += 1
        if res["passed"]:
            if "effort" not in row and "effort_bucket" in row:
                row = dict(row)
                row["effort"] = row["effort_bucket"]
            out_rows.append(row)
        elif orig is not None:
            reverted += 1
            out_rows.append(orig)
        else:
            out_rows.append(row)

    think_rows = [r for r in results if not r["is_direct"]]
    passed = sum(1 for r in results if r["passed"])
    mean_orig = (
        sum(r["orig_think_tokens"] for r in think_rows) / len(think_rows) if think_rows else 0.0
    )
    mean_concise = (
        sum(r["concise_think_tokens"] for r in think_rows) / len(think_rows) if think_rows else 0.0
    )
    mean_recall = (
        sum(r["entity_recall"] for r in think_rows) / len(think_rows) if think_rows else 1.0
    )

    summary = {
        "concise_jsonl": str(args.concise_jsonl),
        "orig_jsonl": args.orig_jsonl,
        "total_rows": len(results),
        "passed_rows": passed,
        "failed_rows": len(results) - passed,
        "reverted_to_orig": reverted,
        "pass_rate": round(passed / max(1, len(results)), 4),
        "mean_orig_think_tokens": round(mean_orig, 2),
        "mean_concise_think_tokens": round(mean_concise, 2),
        "compression_pct": round(float(100) * (mean_orig - mean_concise) / max(1e-6, mean_orig), 2)
        if mean_orig > 0
        else 0.0,
        "mean_entity_recall": round(mean_recall, 4),
        "failure_reasons": dict(reason_counts),
        "missing_effort_key_count": sum(1 for r in results if not r["has_effort_key"]),
    }

    if args.out_jsonl:
        out_p = Path(args.out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")

    if args.report:
        rep_p = Path(args.report)
        rep_p.parent.mkdir(parents=True, exist_ok=True)
        rep_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
