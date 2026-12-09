"""CPU unit tests for clean-room Python `flash_loop.cert_loop` and C++20 `include/flash_loop/*.hpp`."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from flash_loop import (
    CertCircuitBreaker,
    CertLoopConfig,
    LPCConfig,
    LPCPrefixStore,
    ThinkGuard,
    ThinkGuardConfig,
    ThinkGuardState,
    build_verifier_diagnostic,
    compute_prefix_key,
    verify_structural_span,
    verify_tool_call_args,
)

from sparkfold.presets import find_cpp_headers_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_include_dir() -> Path:
    hdr_dir = find_cpp_headers_dir()
    if hdr_dir is not None:
        return hdr_dir.parent
    return REPO_ROOT / "include"


def test_python_cert_loop_verifiers_and_circuit_breaker() -> None:
    schemas = {
        "scale_service": {
            "parameters": {
                "properties": {
                    "name": {"type": "string"},
                    "replicas": {"type": "integer"},
                    "dry_run": {"type": "boolean"},
                },
                "required": ["name", "replicas"],
            }
        }
    }
    ok, reason = verify_tool_call_args("scale_service", {"name": "api", "replicas": 3}, schemas)
    assert ok and reason == "ok_tool_call"

    ok, reason = verify_tool_call_args("delete_cluster", {}, schemas, allowed_tools=["scale_service"])
    assert not ok and "tool_not_allowed" in reason

    ok, reason = verify_tool_call_args("scale_service", {"name": "api", "replicas": "three"}, schemas)
    assert not ok and "type_mismatch" in reason

    ok, reason = verify_tool_call_args("scale_service", {"name": "api"}, schemas)
    assert not ok and "missing_required_param" in reason

    # Structural span verifier: XML tool call + unclosed reasoning + Python AST + boxed math
    v_ok = verify_structural_span(
        '<tool_call><function=scale_service><parameter=name>"api"</parameter><parameter=replicas>4</parameter></function></tool_call>',
        tool_schemas=schemas,
    )
    assert v_ok.passed

    v_unclosed = verify_structural_span("partial thought", saw_reasoning_close=False, expect_reasoning=True)
    assert not v_unclosed.passed and v_unclosed.reason == "unclosed_reasoning_block"
    assert v_unclosed.abstain_message is not None

    v_ast = verify_structural_span("```python\ndef solve(x):\n    return x + 1\n```", require_python_ast=True, required_entry_point="solve")
    assert v_ast.passed
    v_ast_bad = verify_structural_span("```python\ndef wrong(x):\n    return x\n```", require_python_ast=True, required_entry_point="solve")
    assert not v_ast_bad.passed and "missing_entry_point" in v_ast_bad.reason

    # Anti-DoS circuit breaker
    br = CertCircuitBreaker(CertLoopConfig(max_escalations_per_turn=1, max_escalations_per_request=2))
    assert br.can_escalate()
    assert br.consume_escalation() is True
    assert br.consume_escalation() is False  # per-turn cap
    br.reset_turn()
    assert br.consume_escalation() is True
    br.reset_turn()
    assert br.consume_escalation() is False  # per-request cap
    assert "CERT-LOOP VERIFIER DIAGNOSTIC" in build_verifier_diagnostic("missing_required_param", "bad draft")


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_cpp20_headers_compile_and_match_python_wire_format(tmp_path: Path) -> None:
    """Compile and run a C++20 harness testing think_guard.hpp, cert_loop.hpp, and Python<->C++ FLPC0001 parity."""
    py_dir = tmp_path / "lpc_interop"
    py_store = LPCPrefixStore(LPCConfig(nvme_dir=py_dir, min_tokens=4, use_o_direct=False))
    toks = [11, 22, 33, 44, 55, 66]
    t_a = torch.tensor([[1.25, -2.5], [3.75, 4.0]], dtype=torch.float32)
    t_b = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    py_key = compute_prefix_key(toks, model_fingerprint="m-unit", kv_dtype="k8v8", loop_fingerprint="T1")
    rec = py_store.save_state(
        toks,
        {"a": t_a, "b": t_b},
        {},
        model_fingerprint="m-unit",
        kv_dtype="k8v8",
        loop_fingerprint="T1",
        force=True,
    )
    assert rec is not None and rec.key == py_key

    # Python ThinkGuard reference bias at think_tokens = 3072, max_new = 8192
    tg_cfg = ThinkGuardConfig(enabled=True, open_id=100, close_id=101, eos_id=102, nl2_id=103, soft_bias_max=4.0)
    tg = ThinkGuard(tg_cfg)
    tg_st = ThinkGuardState(phase="think", think_tokens=3072)
    py_bias_mid = tg.close_bias(tg_st, max_new_tokens=8192)
    tg_st2 = ThinkGuardState(phase="think", think_tokens=5000)
    py_bias_firm = tg.close_bias(tg_st2, max_new_tokens=8192)

    cpp_src = tmp_path / "test_headers.cpp"
    cpp_bin = tmp_path / "test_headers"
    cpp_src.write_text(
        f"""
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

#include "flash_loop/think_guard.hpp"
#include "flash_loop/cert_loop.hpp"
#include "flash_loop/lpc_store.hpp"

int main() {{
    // 1. ThinkGuard parity with Python close_bias + premature EOS + budget cap
    flash_loop::ThinkGuardConfig tg_cfg;
    tg_cfg.enabled = true;
    tg_cfg.open_id = 100;
    tg_cfg.close_id = 101;
    tg_cfg.eos_id = 102;
    tg_cfg.nl2_id = 103;
    tg_cfg.soft_bias_max = 4.0f;
    flash_loop::ThinkGuard tg(tg_cfg);

    flash_loop::ThinkGuardState st;
    st.phase = flash_loop::ThinkPhase::Think;
    st.think_tokens = 3072;
    float b1 = tg.close_bias(st, 8192);
    assert(std::fabs(b1 - {py_bias_mid:.6f}f) < 1e-4f);

    st.think_tokens = 5000;
    float b2 = tg.close_bias(st, 8192);
    assert(std::fabs(b2 - {py_bias_firm:.6f}f) < 1e-4f);

    // Premature EOS rescue inside think
    flash_loop::ThinkGuardState st2;
    st2.phase = flash_loop::ThinkPhase::Think;
    st2.think_tokens = 80;
    st2.total_out_tokens = 80;
    auto act = tg.step(st2, {{102}}, 512);
    assert(act.rewritten && act.event == "premature_eos" && act.tokens[0] == 101);
    assert(st2.phase == flash_loop::ThinkPhase::Visible && st2.forced_close);

    // Post-close immediate EOS rescue
    auto act2 = tg.step(st2, {{102}}, 512);
    assert(act2.rewritten && act2.event == "post_close_eos" && act2.tokens[0] == 103);

    // 2. CERT-LOOP fail-closed schema verifier & circuit breaker
    flash_loop::CertLoopConfig cl_cfg;
    cl_cfg.enabled = true;
    cl_cfg.max_escalations_turn = 1;
    cl_cfg.max_escalations_req = 2;
    std::unordered_map<std::string, flash_loop::CertToolSchema> schemas;
    flash_loop::CertToolSchema s;
    s.name = "get_order";
    s.allowed_params = {{"order_id", "count"}};
    s.required_params = {{"order_id"}};
    s.param_types = {{{{"order_id", "string"}}, {{"count", "integer"}}}};
    schemas["get_order"] = s;
    auto v_ok = flash_loop::verify_tool_call({{"get_order", "{{\\"order_id\\":\\"A1\\",\\"count\\":2}}"}}, schemas, cl_cfg);
    assert(v_ok.passed);
    auto v_bad = flash_loop::verify_tool_call({{"get_order", "{{\\"order_id\\":\\"A1\\",\\"count\\":\\"bad\\"}}"}}, schemas, cl_cfg);
    assert(!v_bad.passed && v_bad.reason.find("type_mismatch") != std::string::npos);
    flash_loop::CertCircuitBreaker br(cl_cfg);
    assert(br.consume_escalation() && !br.consume_escalation());

    // 3. LPC wire-exact Python -> C++ FLPC0001 read + C++ -> C++ L1 RAM & L2 O_DIRECT roundtrip
    std::vector<std::int32_t> toks = {{11, 22, 33, 44, 55, 66}};
    std::string cpp_key = flash_loop::compute_lpc_prefix_key(toks.data(), toks.size(), "m-unit", "k8v8", "T1");
    assert(cpp_key == "{py_key}");

    flash_loop::LpcConfig lcfg;
    lcfg.nvme_dir = "{py_dir.as_posix()}";
    lcfg.min_tokens = 4;
    lcfg.use_o_direct = true;
    lcfg.io_threads = 2;
    flash_loop::LpcPrefixStore store(lcfg);
    assert(store.entry_count() == 1);

    std::vector<std::int32_t> query = {{11, 22, 33, 44, 55, 66, 77}};
    std::string hit = store.find_longest_prefix(query, "m-unit", "k8v8", "T1");
    assert(hit == cpp_key);

    float out_a[4] = {{}};
    std::int32_t out_b[4] = {{}};
    std::vector<flash_loop::LpcTensorView> dst = {{
        {{"a", "float32", {{2, 2}}, nullptr, out_a, sizeof(out_a)}},
        {{"b", "int32", {{4}}, nullptr, out_b, sizeof(out_b)}},
    }};
    std::string tier1 = store.load_state(hit, dst);
    assert(tier1 == "nvme_odirect" || tier1 == "nvme_buffered");
    assert(out_a[0] == 1.25f && out_a[1] == -2.5f && out_a[2] == 3.75f && out_a[3] == 4.0f);
    assert(out_b[0] == 10 && out_b[3] == 40);

    // Second load hits L1 Hot-RAM tier!
    std::memset(out_a, 0, sizeof(out_a));
    std::string tier2 = store.load_state(hit, dst);
    assert(tier2 == "ram");
    assert(out_a[0] == 1.25f && out_a[3] == 4.0f);

    // C++ save + clear L1 + evict page cache + cold L2 reload
    std::vector<std::int32_t> toks2 = {{1, 2, 3, 4, 5}};
    float src_c[4] = {{9.5f, -1.5f, 2.25f, 8.0f}};
    std::vector<flash_loop::LpcTensorView> save_views = {{
        {{"c", "float32", {{4}}, src_c, nullptr, sizeof(src_c)}},
    }};
    std::string k2 = store.save_state(toks2, save_views, "m-unit", "k8v8", "T1", "system", true);
    store.clear_ram_tier();
    (void)store.evict_page_cache(k2);
    float out_c[4] = {{}};
    std::vector<flash_loop::LpcTensorView> dst2 = {{
        {{"c", "float32", {{4}}, nullptr, out_c, sizeof(out_c)}},
    }};
    std::string tier3 = store.load_state(k2, dst2);
    assert(tier3 == "nvme_odirect" || tier3 == "nvme_buffered");
    for (int i = 0; i < 4; ++i) assert(out_c[i] == src_c[i]);

    std::cout << "CPP20_HEADERS_PASS\\n";
    return 0;
}}
""",
        encoding="utf-8",
    )

    comp = subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{_resolve_include_dir()}",
            str(cpp_src),
            "-pthread",
            "-o",
            str(cpp_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, f"C++20 header compile failed:\n{comp.stderr}"
    run = subprocess.run([str(cpp_bin)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"C++20 header test failed:\n{run.stderr}\n{run.stdout}"
    assert "CPP20_HEADERS_PASS" in run.stdout
