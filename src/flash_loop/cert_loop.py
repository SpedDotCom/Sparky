"""Clean-room Apache-2.0 CERT-LOOP fail-closed span verification & escalation runtime.

Provides model-agnostic, deterministic verification primitives (< 1 ms) and an Anti-DoS
escalation circuit breaker shared by both Zone-1 sovereign runtimes and Zone-2 servers:
  - ``CertLoopConfig``: bounded retries/escalations per turn and per request.
  - ``CertVerdict``: structured fail-closed verification verdict + diagnostic reason.
  - ``CertCircuitBreaker``: prevents retry/escalation DoS loops while tracking telemetry.
  - ``verify_tool_call_args``: fail-closed allowlist, required-arg, and JSON type verifier.
  - ``verify_structural_span``: checks non-empty output, closed reasoning block, JSON/XML
    tool-call well-formedness, Python AST syntax/entry-point, or boxed answer syntax.
  - ``build_verifier_diagnostic``: produces a deterministic diagnostic prompt fragment for
    bounded rewind/escalation without leaking ground-truth oracles.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import re
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CertLoopConfig:
    """Configuration for deterministic fail-closed verification and bounded escalation."""

    enabled: bool = True
    max_escalations_per_turn: int = 1
    max_escalations_per_request: int = 3
    require_closed_reasoning: bool = True
    require_non_empty_visible: bool = True
    fail_closed_abstain_prefix: str = (
        "[CERT-LOOP FAIL-CLOSED ABSTENTION] Output rejected by deterministic verifier: "
    )


@dataclass(frozen=True)
class CertVerdict:
    """Result of one deterministic verification pass."""

    passed: bool
    reason: str
    elapsed_ms: float
    verifier_kind: str = "structural"
    abstain_message: Optional[str] = None


class CertCircuitBreaker:
    """Anti-DoS bounded escalation tracker for per-request CERT-LOOP execution."""

    def __init__(self, cfg: Optional[CertLoopConfig] = None) -> None:
        self.cfg = cfg or CertLoopConfig()
        self.request_escalations: int = 0
        self.turn_escalations: int = 0
        self.total_checks: int = 0
        self.total_rejections: int = 0
        self.total_abstentions: int = 0

    def reset_turn(self) -> None:
        self.turn_escalations = 0

    def can_escalate(self) -> bool:
        if not self.cfg.enabled:
            return False
        if self.turn_escalations >= max(0, int(self.cfg.max_escalations_per_turn)):
            return False
        if self.request_escalations >= max(0, int(self.cfg.max_escalations_per_request)):
            return False
        return True

    def record_check(self, passed: bool) -> None:
        self.total_checks += 1
        if not passed:
            self.total_rejections += 1

    def consume_escalation(self) -> bool:
        if not self.can_escalate():
            return False
        self.turn_escalations += 1
        self.request_escalations += 1
        return True

    def record_abstention(self) -> None:
        self.total_abstentions += 1

    def stats(self) -> Dict[str, int]:
        return {
            "total_checks": self.total_checks,
            "total_rejections": self.total_rejections,
            "request_escalations": self.request_escalations,
            "turn_escalations": self.turn_escalations,
            "total_abstentions": self.total_abstentions,
        }


def _json_type_matches(value: Any, expected: str) -> bool:
    exp = str(expected or "").strip().lower()
    if not exp or exp == "any":
        return True
    if exp == "string":
        return isinstance(value, str)
    if exp == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if exp == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if exp == "boolean":
        return isinstance(value, bool)
    if exp == "object":
        return isinstance(value, Mapping)
    if exp == "array":
        return isinstance(value, list)
    return True


def verify_tool_call_args(
    tool_name: str,
    arguments: Any,
    tool_schemas: Mapping[str, Mapping[str, Any]],
    *,
    allowed_tools: Optional[Iterable[str]] = None,
    strict_unknown_params: bool = True,
) -> Tuple[bool, str]:
    """Fail-closed schema, allowlist, required-key, and JSON-type validation for one tool call."""
    name = str(tool_name or "").strip()
    if not name:
        return False, "empty_tool_name"
    if allowed_tools is not None:
        allowed_set = set(allowed_tools)
        if name not in allowed_set:
            return False, f"tool_not_allowed:{name}"
    if tool_schemas and name not in tool_schemas:
        return False, f"unknown_tool:{name}"

    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except Exception as exc:
            return False, f"invalid_json_arguments:{name}:{exc}"
    else:
        parsed = arguments

    if not isinstance(parsed, Mapping):
        return False, f"arguments_not_object:{name}"

    spec = tool_schemas.get(name) if tool_schemas else None
    if spec is None:
        return True, "ok_tool_call"

    # Support both OpenAI JSON-Schema (`properties`/`required`) and flat (`params`/`required`)
    params_obj = spec.get("parameters") if isinstance(spec.get("parameters"), Mapping) else spec
    props = params_obj.get("properties")
    if not isinstance(props, Mapping):
        props = params_obj.get("params") if isinstance(params_obj.get("params"), Mapping) else {}
    required = params_obj.get("required") or ()

    for req_key in required:
        rk = str(req_key)
        if rk not in parsed or parsed[rk] is None:
            return False, f"missing_required_param:{name}.{rk}"
        if isinstance(parsed[rk], str) and not parsed[rk].strip() and rk not in ("content", "text", "body"):
            return False, f"empty_required_param:{name}.{rk}"

    for key, val in parsed.items():
        if props and key not in props:
            if strict_unknown_params:
                return False, f"unknown_param:{name}.{key}"
            continue
        if val is None or not props:
            continue
        pspec = props[key]
        expected_type = pspec.get("type") if isinstance(pspec, Mapping) else str(pspec)
        if not _json_type_matches(val, str(expected_type or "")):
            return False, f"type_mismatch:{name}.{key}:expected_{expected_type}"

    return True, "ok_tool_call"


_XML_TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function=([A-Za-z0-9_.\-]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.\-]+)>(.*?)</parameter>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def parse_inline_tool_calls(text: str) -> Tuple[List[Tuple[str, Dict[str, Any]]], bool]:
    """Parse ``<tool_call>`` blocks (either JSON or ``<function=...><parameter=...>`` XML)."""
    raw = text or ""
    open_count = raw.count("<tool_call>")
    close_count = raw.count("</tool_call>")
    if open_count == 0 and close_count == 0:
        return [], True
    if open_count != close_count:
        return [], False

    calls: List[Tuple[str, Dict[str, Any]]] = []
    for match in _XML_TOOL_BLOCK_RE.finditer(raw):
        body = match.group(1).strip()
        if not body:
            return [], False
        if body.startswith("{"):
            try:
                obj = json.loads(body)
            except Exception:
                return [], False
            if not isinstance(obj, Mapping) or "name" not in obj:
                return [], False
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return [], False
            if not isinstance(args, Mapping):
                return [], False
            calls.append((str(obj["name"]), dict(args)))
            continue

        fm = _XML_FUNC_RE.search(body)
        if fm is None:
            return [], False
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        params: Dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(fn_body):
            pk = pm.group(1).strip()
            pv_raw = pm.group(2).strip()
            try:
                params[pk] = json.loads(pv_raw)
            except Exception:
                params[pk] = pv_raw
        calls.append((fn_name, params))

    return calls, True


def verify_structural_span(
    visible_text: str,
    *,
    saw_reasoning_close: bool = True,
    expect_reasoning: bool = False,
    tool_calls: Optional[Sequence[Mapping[str, Any]]] = None,
    tool_schemas: Optional[Mapping[str, Mapping[str, Any]]] = None,
    allowed_tools: Optional[Iterable[str]] = None,
    require_python_ast: bool = False,
    required_entry_point: Optional[str] = None,
    require_boxed_math: bool = False,
    cfg: Optional[CertLoopConfig] = None,
) -> CertVerdict:
    """Zero-oracle-leak < 1 ms deterministic verifier for tool calls, AST, or boxed outputs."""
    t0 = time.perf_counter()
    c = cfg or CertLoopConfig()
    vis = (visible_text or "").strip()

    def _fail(reason: str) -> CertVerdict:
        ms = (time.perf_counter() - t0) * 1000.0
        return CertVerdict(
            passed=False,
            reason=reason,
            elapsed_ms=ms,
            verifier_kind="structural",
            abstain_message=f"{c.fail_closed_abstain_prefix}{reason}",
        )

    if c.require_closed_reasoning and expect_reasoning and not saw_reasoning_close:
        return _fail("unclosed_reasoning_block")

    # Normalize explicit structured tool calls OR inline <tool_call> blocks
    normalized_calls: List[Tuple[str, Any]] = []
    if tool_calls:
        for tc in tool_calls:
            fn_obj = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            normalized_calls.append((str(fn_obj.get("name", "")), fn_obj.get("arguments", {})))
    else:
        parsed_inline, well_formed = parse_inline_tool_calls(vis)
        if not well_formed:
            return _fail("malformed_tool_call_block")
        normalized_calls.extend(parsed_inline)

    if c.require_non_empty_visible and not vis and not normalized_calls:
        return _fail("empty_visible_output")

    schemas = tool_schemas or {}
    if normalized_calls and (schemas or allowed_tools is not None):
        for fn, fargs in normalized_calls:
            ok, reason = verify_tool_call_args(fn, fargs, schemas, allowed_tools=allowed_tools)
            if not ok:
                return _fail(reason)

    if require_python_ast:
        blocks = _CODE_BLOCK_RE.findall(vis)
        code = blocks[-1].strip() if blocks else vis
        if not code:
            return _fail("missing_code_block")
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return _fail(f"python_syntax_error:{exc.msg}")
        if required_entry_point:
            defined = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            if required_entry_point not in defined:
                return _fail(f"missing_entry_point:{required_entry_point}")

    if require_boxed_math and "\\boxed{" not in vis:
        return _fail("missing_boxed_answer")

    return CertVerdict(
        passed=True,
        reason="ok_verified",
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        verifier_kind="structural",
    )


def build_verifier_diagnostic(reason: str, previous_snippet: str = "") -> str:
    """Build deterministic diagnostic prompt text for bounded CERT-LOOP rewind/escalation."""
    snip = (previous_snippet or "").strip()[:320]
    if snip:
        return (
            f"[CERT-LOOP VERIFIER DIAGNOSTIC] Previous output failed deterministic verification "
            f"({reason}). Previous snippet:\n{snip}\n"
            "Emit a strictly schema-compliant corrected output, or abstain plainly without calling any invalid tool."
        )
    return (
        f"[CERT-LOOP VERIFIER DIAGNOSTIC] Previous output failed deterministic verification "
        f"({reason}). Emit a strictly schema-compliant corrected output, or abstain plainly."
    )


__all__ = [
    "CertCircuitBreaker",
    "CertLoopConfig",
    "CertVerdict",
    "build_verifier_diagnostic",
    "parse_inline_tool_calls",
    "verify_structural_span",
    "verify_tool_call_args",
]
