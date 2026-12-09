"""Turnkey CLI, GPU preset, prefold/inspect roundtrip, and TensorFold bridge tests for Sparky + SparkFold."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest
import torch

import backends
from backends.sparkfold_hook import clear_engine_hooks, get_engine_hooks, register_engine_hooks
import flash_loop
from flash_loop import ArchProfile, FlashLoopAdapter, LoopConfig, save_adapter
import kernels
import sparkfold
from sparkfold import cli as sf_cli
from sparkfold.presets import (
    PRESETS,
    HardwareReport,
    build_serve_plan,
    find_cpp_headers_dir,
    recommend_preset,
    resolve_preset,
)
import tensorfold
from tensorfold import sparkfold_bridge as bridge


def test_unified_imports_and_version_parity() -> None:
    assert tensorfold.__version__ == "0.7.0+sparky.1"
    assert sparkfold.__version__ == tensorfold.__version__
    assert sparkfold.FlashLoopAdapter is flash_loop.FlashLoopAdapter
    assert hasattr(backends, "SparkFoldLoopRuntime")
    assert hasattr(kernels, "fused_grouped_rmsnorm")
    hdr_dir = find_cpp_headers_dir()
    assert hdr_dir is not None
    assert (hdr_dir / "think_guard.hpp").is_file()
    assert (hdr_dir / "cert_loop.hpp").is_file()
    assert (hdr_dir / "lpc_store.hpp").is_file()


def test_doctor_human_and_json_outputs(capsys: pytest.CaptureFixture[str]) -> None:
    rc = sf_cli.main(["doctor"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Sparky + SparkFold doctor" in out
    assert "Recommended preset:" in out
    assert "tensorfold" in out
    assert "flash_loop" in out

    rc_json = sf_cli.main(["doctor", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["version"] == "0.7.0+sparky.1"
    assert data["recommended_preset"] in PRESETS
    assert data["packages"]["tensorfold"] == "0.7.0+sparky.1"
    assert data["packages"]["flash_loop"] is not None
    assert set(data["cpp_headers_found"]) == {"think_guard.hpp", "cert_loop.hpp", "lpc_store.hpp"}


def test_auto_preset_detection_gb10_rtx5090_and_fallback() -> None:
    assert recommend_preset("NVIDIA GB10", (12, 1)) == "gb10"
    assert recommend_preset("NVIDIA GeForce RTX 5090", (12, 0)) == "rtx5090"
    assert recommend_preset("NVIDIA H100", (9, 0)) == "stock"
    assert recommend_preset(None, None) == "stock"

    hw_gb10 = HardwareReport(python_version="3.12.3", platform_str="Linux aarch64", recommended_preset="gb10")
    hw_5090 = HardwareReport(python_version="3.12.3", platform_str="Linux x86_64", recommended_preset="rtx5090")
    hw_cpu = HardwareReport(python_version="3.12.3", platform_str="Linux aarch64", recommended_preset="stock")

    assert resolve_preset("auto", hw=hw_gb10).name == "gb10"
    assert resolve_preset("auto", hw=hw_5090).name == "rtx5090"
    assert resolve_preset("auto", hw=hw_cpu).name == "stock"
    assert resolve_preset("gb10-262k").env_defaults == PRESETS["gb10"].env_defaults


def test_serve_dry_run_presets_and_user_override_preservation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Clear preset env keys so tests are deterministic regardless of host env
    for key in PRESETS["gb10"].env_defaults:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("TF_LOOP_ENABLED", raising=False)

    # 1. GB10 preset injects all verified env vars and CLI defaults
    rc = sf_cli.main(["serve", "/models/demo", "--preset", "gb10", "--dry-run", "--vision"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "# Preset: gb10" in out
    assert "export TF_NGRAM_LOCK=27" in out
    assert "export TF_EXL3_HC_FP8=1" in out
    assert "export TENSORFOLD_PREFILL_ROWS=4096" in out
    assert "export TF_EXL3_MOE_WINDOW=4096" in out
    assert "tensorfold serve /models/demo --parallel 8 --decode-share 0.25 --context 262144 --vision" in out

    # 2. User env overrides AND user CLI flag overrides MUST NEVER be overwritten
    monkeypatch.setenv("TF_KEEP", "32")
    monkeypatch.setenv("TF_EXL3_HC_FP8", "0")
    plan = build_serve_plan(
        "/models/demo",
        ["--parallel", "2", "--context=65536", "--decode-share", "0.5", "--host", "0.0.0.0"],
        preset="gb10",
    )
    assert "TF_KEEP" not in plan.env_to_set
    assert plan.env_preserved["TF_KEEP"] == "32"
    assert "TF_EXL3_HC_FP8" not in plan.env_to_set
    assert plan.env_preserved["TF_EXL3_HC_FP8"] == "0"
    assert plan.env_to_set["TF_NGRAM_LOCK"] == "27"
    assert plan.serve_argv == [
        "serve",
        "/models/demo",
        "--parallel",
        "2",
        "--context=65536",
        "--decode-share",
        "0.5",
        "--host",
        "0.0.0.0",
    ]

    # 3. RTX 5090 preset applies clean discrete 32GB defaults
    monkeypatch.delenv("TF_KEEP", raising=False)
    rc_5090 = sf_cli.main(["serve", "/models/demo", "--preset", "rtx5090", "--dry-run"])
    assert rc_5090 == 0
    out_5090 = capsys.readouterr().out
    assert "# Preset: rtx5090" in out_5090
    assert "export TF_KEEP=16" in out_5090
    assert "TF_NGRAM_LOCK" not in out_5090
    assert "tensorfold serve /models/demo --parallel 1 --context 65536" in out_5090

    # 4. Stock preset sets nothing
    rc_stock = sf_cli.main(["serve", "/models/demo", "--preset", "stock", "--dry-run", "--port", "9000"])
    assert rc_stock == 0
    out_stock = capsys.readouterr().out
    assert "# Preset: stock" in out_stock
    assert "export TF_" not in out_stock
    assert "tensorfold serve /models/demo --port 9000" in out_stock


def test_serve_sparkfold_overlay_flags_and_bridge_activation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    prev_hooks = get_engine_hooks()
    clear_engine_hooks()

    recorded_argv: List[str] = []
    recorded_env: dict[str, str | None] = {}
    recorded_bridge: List[bool] = []

    def _fake_tf_main(argv: list[str] | None = None) -> int:
        recorded_argv.extend(argv or [])
        for key in (
            "TF_LOOP_ENABLED",
            "TF_LOOP_ADAPTER",
            "TF_LOOP_PASSES",
            "TF_THINK_GUARD",
            "TF_THINK_MAX_TOKENS",
            "TF_CERT_LOOP",
            "TF_LPC_DIR",
            "TF_LPC_NVME_DIR",
        ):
            recorded_env[key] = __import__("os").environ.get(key)
        recorded_bridge.append(bridge.is_tensorfold_hooks_registered())
        return 0

    import tensorfold.cli as tf_cli

    monkeypatch.setattr(tf_cli, "main", _fake_tf_main)
    for key in (
        "TF_LOOP_ENABLED",
        "TF_LOOP_ADAPTER",
        "TF_LOOP_PASSES",
        "TF_THINK_GUARD",
        "TF_THINK_MAX_TOKENS",
        "TF_CERT_LOOP",
        "TF_LPC_DIR",
        "TF_LPC_NVME_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    adapter_file = tmp_path / "loop_sidecar.safetensors"
    lpc_dir = tmp_path / "lpc_cache"

    try:
        rc = sf_cli.main(
            [
                "serve",
                "/models/demo",
                "--preset",
                "stock",
                "--loop-adapter",
                str(adapter_file),
                "--loop-passes",
                "3",
                "--think-guard",
                "--think-budget",
                "4096",
                "--cert-loop",
                "--lpc-dir",
                str(lpc_dir),
                "--port",
                "8088",
            ]
        )
        assert rc == 0
        assert recorded_argv == ["serve", "/models/demo", "--port", "8088"]
        assert recorded_env["TF_LOOP_ENABLED"] == "1"
        assert recorded_env["TF_LOOP_ADAPTER"] == str(adapter_file)
        assert recorded_env["TF_LOOP_PASSES"] == "3"
        assert recorded_env["TF_THINK_GUARD"] == "1"
        assert recorded_env["TF_THINK_MAX_TOKENS"] == "4096"
        assert recorded_env["TF_CERT_LOOP"] == "1"
        assert recorded_env["TF_LPC_DIR"] == str(lpc_dir)
        assert recorded_env["TF_LPC_NVME_DIR"] == str(lpc_dir)
        assert recorded_bridge == [True]
    finally:
        bridge.unregister_tensorfold_hooks()
        if prev_hooks is not None:
            register_engine_hooks(prev_hooks)


def test_prefold_and_inspect_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    arch = ArchProfile.from_hf_config(
        {
            "model_type": "cli_test_decoder",
            "hidden_size": 32,
            "num_hidden_layers": 6,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "vocab_size": 256,
            "layer_types": ["full_attention"] * 6,
        }
    )
    cfg = LoopConfig.from_arch_profile(
        arch,
        core_start=1,
        core_end=4,
        num_passes=2,
        entry_rank=8,
        mixer_rank=8,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=1,
    )
    adapter = FlashLoopAdapter(cfg).eval()
    ckpt_path = tmp_path / "adapter_in.safetensors"
    save_adapter(adapter, ckpt_path)

    # Inspect unfused checkpoint
    rc_in = sf_cli.main(["inspect", str(ckpt_path), "--json"])
    assert rc_in == 0
    in_info = json.loads(capsys.readouterr().out)
    assert in_info["kind"] == "adapter_checkpoint"
    assert in_info["arch"] == "cli_test_decoder"
    assert in_info["core_range"] == [1, 4]

    # Prefold via turnkey CLI (`sparky prefold <ckpt> -o <out> --passes 2 --dtype bf16`)
    out_path = tmp_path / "sidecar_out.safetensors"
    rc_pf = sf_cli.main(["prefold", str(ckpt_path), "-o", str(out_path), "--passes", "2", "--dtype", "bf16", "--json-summary"])
    assert rc_pf == 0
    pf_summary = json.loads(capsys.readouterr().out)
    assert pf_summary["num_passes"] == 2
    assert pf_summary["dtype"] == "bfloat16"
    assert out_path.is_file()

    # Inspect exported prefolded sidecar
    rc_sc = sf_cli.main(["inspect", str(out_path), "--json"])
    assert rc_sc == 0
    sc_info = json.loads(capsys.readouterr().out)
    assert sc_info["kind"] == "prefolded_sidecar"
    assert sc_info["format"] == "flash_loop_prefold_v2"
    assert sc_info["num_passes"] == 2
    assert sc_info["weight_layout"] == "kernel"


def test_quickstart_and_sparkfold_cli_parity(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_qs = sf_cli.main(["quickstart"])
    assert rc_qs == 0
    qs_out = capsys.readouterr().out
    assert "[1/4] FlashLoopAdapter OK" in qs_out
    assert "[2/4] PrefoldedSidecar OK" in qs_out
    assert "[3/4] EngineLayerHooks OK" in qs_out
    assert "[4/4] ThinkGuard + CERT-LOOP OK" in qs_out

    # Both `sparky` and `sparkfold` invocation names work identically
    monkeypatch.setattr("sys.argv", ["sparkfold", "--version"])
    assert sf_cli.main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"sparkfold {sparkfold.__version__}"

    monkeypatch.setattr("sys.argv", ["sparky", "--help"])
    assert sf_cli.main(["--help"]) == 0
    help_out = capsys.readouterr().out
    assert "doctor" in help_out and "serve" in help_out and "prefold" in help_out and "quickstart" in help_out

    # Transparent forwarding for `models` -> tensorfold.cli.main
    forwarded: List[str] = []
    import tensorfold.cli as tf_cli

    monkeypatch.setattr(tf_cli, "main", lambda argv=None: (forwarded.extend(argv or []), 0)[1])
    assert sf_cli.main(["models"]) == 0
    assert forwarded == ["models"]


def test_tensorfold_sparkfold_bridge_lifecycle_and_stock_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    prev_hooks = get_engine_hooks()
    clear_engine_hooks()
    try:
        assert not bridge.is_tensorfold_hooks_registered()
        hooks = bridge.register_tensorfold_hooks()
        assert bridge.is_tensorfold_hooks_registered()
        assert get_engine_hooks() is hooks
        # Idempotent registration
        assert bridge.register_tensorfold_hooks() is hooks
        assert all(
            callable(getattr(hooks, name))
            for name in ("kv_factory", "gdn_replay", "embed", "layer_forward", "writeback", "finish")
        )

        # kv_factory supports bf16/int8/int4 via KVCache and fp8 via SimpleKVCache on CPU
        kv_bf16 = bridge.tensorfold_kv_factory(8, 2, 64, "cpu", "bf16")
        assert kv_bf16.k.shape == (8, 2, 64) and kv_bf16.dtype == "bf16"
        kv_i8 = bridge.tensorfold_kv_factory(8, 2, 64, "cpu", "int8")
        assert kv_i8.k.dtype == torch.int8 and kv_i8.quantized
        kv_fp8 = bridge.tensorfold_kv_factory(8, 2, 64, "cpu", "fp8")
        assert kv_fp8.dtype == "fp8"

        # Zero-overhead stock bypass delegates directly to qwen4_exp.cuda.forward.layer_forward
        from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

        called: List[tuple[Any, ...]] = []

        def _spy_layer_forward(layer, w, segs, b, R, pending, *, mtp=False, context=None, cuts=()):
            called.append((layer, R, pending, mtp, context, cuts))
            return ("stock_sentinel", pending)

        monkeypatch.setattr(q4_fwd, "layer_forward", _spy_layer_forward)
        dummy_w = SimpleNamespace(cfg=SimpleNamespace(top_k=10))
        res = bridge.tensorfold_layer_forward(
            "layer0", dummy_w, [], None, 4, "prev_pending", pass_idx=0, top_k=10, lora_bank=None
        )
        assert res == ("stock_sentinel", "prev_pending")
        assert called == [("layer0", 4, "prev_pending", False, None, ())]
    finally:
        bridge.unregister_tensorfold_hooks()
        assert not bridge.is_tensorfold_hooks_registered()
        if prev_hooks is not None:
            register_engine_hooks(prev_hooks)
