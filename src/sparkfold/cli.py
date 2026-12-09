"""Turnkey CLI entrypoint registered as both ``sparky`` and ``sparkfold``.

Commands:
  * ``doctor``     Inspect Python, PyTorch/CUDA, GPU, packages, toolchain, and C++20 headers.
  * ``serve``      Apply verified GPU presets and optional SparkFold hooks, then launch ``tensorfold serve``.
  * ``prefold``    Export a zero-dispatch BF16/FP32 prefolded sidecar from an unfused adapter checkpoint.
  * ``inspect``    Inspect an unfused adapter checkpoint or prefolded sidecar without loading weights into RAM.
  * ``quickstart`` Run the zero-download PyTorch end-to-end SparkFold demo (adapter, prefold, hooks, guards).
  * ``pull|models|info|update`` Transparently forwarded to ``tensorfold``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

from sparkfold import __version__
from sparkfold.presets import (
    CPP_HEADER_NAMES,
    PRESETS,
    VALID_PRESET_CHOICES,
    HardwareReport,
    build_serve_plan,
    detect_hardware,
)

TENSORFOLD_PASSTHROUGH_COMMANDS = ("pull", "models", "info", "update")


def _prog_name(argv0: Optional[str] = None) -> str:
    raw = Path(argv0 if argv0 is not None else (sys.argv[0] if sys.argv else "sparky")).name
    if raw in ("sparkfold", "sparky"):
        return raw
    return "sparky"


def _badge(level: str, use_color: bool) -> str:
    codes = {"OK": "\033[32m", "WARN": "\033[33m", "FAIL": "\033[31m"}
    reset = "\033[0m"
    tag = f"[{level:4s}]"
    if use_color and level in codes:
        return f"{codes[level]}{tag}{reset}"
    return tag


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check runtime environment, GPU capabilities, dependencies, toolchain, and C++20 headers."""
    hw: HardwareReport = detect_hardware()

    if getattr(args, "json", False):
        payload: Dict[str, Any] = {
            "version": __version__,
            "python": hw.python_version,
            "platform": hw.platform_str,
            "torch": hw.torch_version,
            "cuda_available": hw.cuda_available,
            "cuda_version": hw.cuda_version,
            "gpu_name": hw.gpu_name,
            "compute_capability": list(hw.compute_capability) if hw.compute_capability else None,
            "sm_tag": hw.sm_tag,
            "gpu_vram_gib": round(hw.gpu_vram_gib, 2) if hw.gpu_vram_gib is not None else None,
            "host_ram_gib": round(hw.host_ram_gib, 2) if hw.host_ram_gib is not None else None,
            "unified_memory": hw.unified_memory,
            "packages": hw.packages,
            "tools": hw.tools,
            "cpp_headers_dir": str(hw.cpp_headers_dir) if hw.cpp_headers_dir else None,
            "cpp_headers_found": list(hw.cpp_headers_found),
            "recommended_preset": hw.recommended_preset,
        }
        print(json.dumps(payload, indent=2))
        return 0

    use_color = bool(sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    print(f"Sparky + SparkFold doctor ({__version__})")
    print("-" * 64)

    py_ok = sys.version_info >= (3, 11)
    print(f"  {_badge('OK' if py_ok else 'WARN', use_color)} Python       {hw.python_version} ({hw.platform_str})")

    if hw.torch_version:
        cuda_txt = f"CUDA {hw.cuda_version}" if hw.cuda_version else "CPU build"
        if hw.cuda_available and hw.gpu_name:
            mem_note = ""
            if hw.unified_memory and hw.host_ram_gib is not None:
                mem_note = f", {hw.host_ram_gib:.1f} GiB unified"
            elif hw.gpu_vram_gib is not None:
                mem_note = f", {hw.gpu_vram_gib:.1f} GiB VRAM"
            sm_note = f" ({hw.sm_tag})" if hw.sm_tag else ""
            print(f"  {_badge('OK', use_color)} PyTorch/CUDA torch {hw.torch_version} ({cuda_txt}) -> {hw.gpu_name}{sm_note}{mem_note}")
        else:
            host_note = f", host RAM {hw.host_ram_gib:.1f} GiB" if hw.host_ram_gib is not None else ""
            print(
                f"  {_badge('WARN', use_color)} PyTorch/CUDA torch {hw.torch_version} ({cuda_txt}; "
                f"no active CUDA device — CPU toolkit/tests OK{host_note})"
            )
    else:
        print(f"  {_badge('WARN', use_color)} PyTorch/CUDA not installed (install inside NVIDIA PyTorch container for CUDA serving)")

    # Core packages
    for pkg in ("tensorfold", "flash_loop", "backends", "kernels", "safetensors", "tokenizers", "numpy", "triton"):
        ver = hw.packages.get(pkg)
        if ver:
            print(f"  {_badge('OK', use_color)} {pkg:12s} {ver}")
        else:
            level = "WARN" if pkg in ("triton", "tokenizers") else "FAIL"
            note = "not installed (CUDA serving requires container triton)" if pkg == "triton" else "missing"
            print(f"  {_badge(level, use_color)} {pkg:12s} {note}")

    # Native toolchain
    for tool in ("ninja", "nvcc", "g++"):
        loc = hw.tools.get(tool)
        if loc:
            print(f"  {_badge('OK', use_color)} {tool:12s} {loc}")
        else:
            print(f"  {_badge('WARN', use_color)} {tool:12s} not found on PATH (optional for prebuilt/CPU workflows)")

    # C++20 headers
    if hw.cpp_headers_dir is not None and len(hw.cpp_headers_found) == len(CPP_HEADER_NAMES):
        print(f"  {_badge('OK', use_color)} C++20 hdrs   {hw.cpp_headers_dir} ({', '.join(hw.cpp_headers_found)})")
    else:
        print(f"  {_badge('WARN', use_color)} C++20 hdrs   include/flash_loop/*.hpp not located")

    print("-" * 64)
    rec = PRESETS[hw.recommended_preset]
    print(f"  Recommended preset: --preset {rec.name} ({rec.description})")
    if hw.cuda_available:
        print(f"  Quick serve:        sparky serve /path/to/model --preset {rec.name}")
    else:
        print("  CPU quickstart:     sparky quickstart")
    return 0


def _build_serve_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{prog} serve",
        description=(
            "Serve a local or Hugging Face model via TensorFold's CUDA engine with verified GPU presets "
            "and optional SparkFold runtime hooks. Any extra flags (e.g. --host, --port, --vision, "
            "--parallel, --context, --decode-share) are forwarded verbatim to `tensorfold serve`."
        ),
    )
    parser.add_argument("model", help="Local model directory or Hugging Face repo id (owner/name)")
    parser.add_argument(
        "--preset",
        choices=VALID_PRESET_CHOICES,
        default="auto",
        help="Hardware tuning preset (default: auto; never overwrites user-set env vars or CLI flags)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved environment variables and `tensorfold serve` command, then exit 0",
    )

    sf_group = parser.add_argument_group("SparkFold runtime overlays (opt-in; stock T=1 bypass when omitted)")
    sf_group.add_argument(
        "--loop-adapter",
        default=None,
        metavar="PATH",
        help="Path to a SparkFold unfused adapter or prefolded sidecar (.safetensors); sets TF_LOOP_ADAPTER",
    )
    sf_group.add_argument(
        "--loop-passes",
        type=int,
        default=None,
        metavar="N",
        help="Recurrent-depth loop pass count T (sets TF_LOOP_PASSES; T > 1 enables TF_LOOP_ENABLED=1)",
    )
    sf_group.add_argument(
        "--think-guard",
        action="store_true",
        help="Enable delimiter-agnostic ThinkGuard runtime protection (sets TF_THINK_GUARD=1)",
    )
    sf_group.add_argument(
        "--think-budget",
        type=int,
        default=None,
        metavar="N",
        help="Set ThinkGuard absolute thinking token budget (sets TF_THINK_GUARD=1 & TF_THINK_MAX_TOKENS=N)",
    )
    sf_group.add_argument(
        "--cert-loop",
        action="store_true",
        help="Enable CERT-LOOP fail-closed structural/tool-schema verifier (sets TF_CERT_LOOP=1)",
    )
    sf_group.add_argument(
        "--lpc-dir",
        default=None,
        metavar="DIR",
        help="Enable persistent NVMe prefix cache directory (sets TF_LPC_DIR & TF_LPC_NVME_DIR)",
    )
    return parser


def cmd_serve(argv: Sequence[str], prog: str) -> int:
    """Resolve preset + SparkFold env/hooks and launch ``tensorfold serve`` (or print dry-run plan)."""
    parser = _build_serve_parser(prog)
    args, passthrough = parser.parse_known_args(list(argv))

    plan = build_serve_plan(
        args.model,
        passthrough,
        preset=args.preset,
        env=os.environ,
        loop_adapter=args.loop_adapter,
        loop_passes=args.loop_passes,
        think_guard=bool(args.think_guard),
        think_budget=args.think_budget,
        cert_loop=bool(args.cert_loop),
        lpc_dir=args.lpc_dir,
    )

    if args.dry_run:
        print(f"# Preset: {plan.preset.name} ({plan.preset.description})")
        print(f"# SparkFold engine hooks: {'enabled' if plan.activate_bridge else 'stock bypass (disabled)'}")
        if plan.env_preserved:
            print("# Preserved user environment overrides:")
            for k in sorted(plan.env_preserved):
                print(f"#   {k}={shlex.quote(plan.env_preserved[k])}  (from user env)")
        if plan.env_to_set:
            print("# Resolved environment variables:")
            for k in sorted(plan.env_to_set):
                print(f"export {k}={shlex.quote(plan.env_to_set[k])}")
        cmd_str = " ".join(["tensorfold", *(shlex.quote(tok) for tok in plan.serve_argv)])
        print(f"# Command:\n{cmd_str}")
        return 0

    for k, v in plan.env_to_set.items():
        os.environ[k] = v

    if plan.activate_bridge:
        from tensorfold.sparkfold_bridge import register_tensorfold_hooks

        register_tensorfold_hooks()

    from tensorfold import cli as tensorfold_cli

    return int(tensorfold_cli.main(plan.serve_argv) or 0)


def _build_prefold_parser(prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{prog} prefold",
        description="Export a zero-dispatch prefolded BF16/FP32 serving sidecar from an unfused adapter checkpoint.",
    )
    parser.add_argument(
        "adapter_ckpt",
        nargs="?",
        default=None,
        help="Input unfused adapter checkpoint (.safetensors)",
    )
    parser.add_argument(
        "--in-ckpt",
        dest="in_ckpt_flag",
        default=None,
        help="Alternative flag form for input adapter checkpoint (.safetensors)",
    )
    parser.add_argument(
        "-o",
        "--out",
        required=True,
        help="Output path for prefolded sidecar (.safetensors + .json)",
    )
    parser.add_argument("--passes", "--num-passes", dest="passes", type=int, default=2, help="Target pass count T >= 2")
    parser.add_argument(
        "--dtype",
        default="bf16",
        choices=("bf16", "bfloat16", "fp16", "float16", "fp32", "float32"),
        help="2D projection storage dtype (default: bf16)",
    )
    parser.add_argument(
        "--gate-dtype",
        default="float32",
        choices=("fp32", "float32", "bf16", "bfloat16", "fp16", "float16"),
        help="1D norm/gate storage dtype (default: float32)",
    )
    parser.add_argument("--layout", default="kernel", choices=("kernel", "transposed"), help="2D weight layout")
    parser.add_argument("--geometry", default=None, help="Fallback geometry preset (G0..G3) if checkpoint lacks config")
    parser.add_argument("--max-passes", type=int, default=None, help="Optional override for cfg.max_passes")
    parser.add_argument("--no-check-finite", action="store_true", help="Skip finiteness checks")
    parser.add_argument("--json-summary", action="store_true", help="Emit JSON summary to stdout")
    return parser


def cmd_prefold(argv: Sequence[str], prog: str) -> int:
    """Delegate prefolding cleanly to ``flash_loop.prefold_export.main``."""
    parser = _build_prefold_parser(prog)
    args = parser.parse_args(list(argv))
    in_ckpt = args.in_ckpt_flag or args.adapter_ckpt
    if not in_ckpt:
        parser.error("an input adapter checkpoint path is required (positional or --in-ckpt)")

    from flash_loop import prefold_export

    fwd_argv: List[str] = [
        "--in-ckpt",
        str(in_ckpt),
        "--out",
        str(args.out),
        "--passes",
        str(int(args.passes)),
        "--dtype",
        str(args.dtype),
        "--gate-dtype",
        str(args.gate_dtype),
        "--layout",
        str(args.layout),
    ]
    if args.geometry:
        fwd_argv.extend(["--geometry", str(args.geometry)])
    if args.max_passes is not None:
        fwd_argv.extend(["--max-passes", str(int(args.max_passes))])
    if args.no_check_finite:
        fwd_argv.append("--no-check-finite")
    if args.json_summary:
        fwd_argv.append("--json-summary")
    return int(prefold_export.main(fwd_argv) or 0)


def cmd_inspect(argv: Sequence[str], prog: str) -> int:
    """Inspect an unfused adapter checkpoint or prefolded sidecar without loading weights into RAM."""
    parser = argparse.ArgumentParser(
        prog=f"{prog} inspect",
        description="Inspect a SparkFold adapter checkpoint or prefolded sidecar (.safetensors).",
    )
    parser.add_argument("ckpt", help="Path to adapter checkpoint or prefolded sidecar (.safetensors)")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(list(argv))

    from flash_loop.checkpoint import inspect_checkpoint
    from flash_loop.prefold_export import inspect_prefolded_sidecar, is_prefolded_sidecar

    path = Path(args.ckpt)
    if is_prefolded_sidecar(path):
        info = inspect_prefolded_sidecar(path)
        kind = "prefolded_sidecar"
    else:
        info = inspect_checkpoint(path)
        kind = "adapter_checkpoint"

    summary: Dict[str, Any] = {
        "kind": kind,
        "path": str(info.get("path", path)),
        "format": info.get("format"),
        "arch": info.get("arch"),
        "geometry_id": info.get("geometry_id"),
        "byte_size": int(info.get("byte_size", 0)),
        "num_tensors": int(info.get("num_tensors", 0)),
        "num_params": int(info.get("num_params", 0)),
    }
    if kind == "prefolded_sidecar":
        summary["num_passes"] = info.get("num_passes")
        summary["dtype"] = info.get("dtype")
        summary["gate_dtype"] = info.get("gate_dtype")
        summary["weight_layout"] = info.get("weight_layout")
    else:
        summary["schema_version"] = info.get("schema_version")
        cfg = info.get("config")
        if cfg is not None:
            summary["core_range"] = [cfg.core_start, cfg.core_end]
            summary["num_hidden_layers"] = cfg.num_hidden_layers
            summary["max_passes"] = cfg.max_passes

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    mb = summary["byte_size"] / 1e6
    print(f"kind         {summary['kind']}")
    print(f"path         {summary['path']}")
    print(f"format       {summary['format']}")
    print(f"arch         {summary['arch']}")
    print(f"geometry     {summary['geometry_id']}")
    print(f"size         {mb:.2f} MB ({summary['num_tensors']} tensors, {summary['num_params']:,} params)")
    if kind == "prefolded_sidecar":
        print(f"passes       T={summary['num_passes']} (layout={summary['weight_layout']}, dtype={summary['dtype']}, gate={summary['gate_dtype']})")
    elif "core_range" in summary:
        c0, c1 = summary["core_range"]
        print(f"layers       core=[{c0}, {c1}) of {summary['num_hidden_layers']} (max_passes={summary['max_passes']})")
    return 0


def cmd_quickstart(argv: Sequence[str], prog: str) -> int:
    """Run the zero-download end-to-end PyTorch SparkFold demo (works anywhere after ``pip install``)."""
    parser = argparse.ArgumentParser(
        prog=f"{prog} quickstart",
        description="Run the zero-download CPU PyTorch SparkFold demo (FlashLoopAdapter, PrefoldedSidecar, EngineLayerHooks, ThinkGuard, CERT-LOOP).",
    )
    parser.parse_args(list(argv))

    import torch
    import torch.nn as nn

    from backends.sparkfold_hook import (
        EngineLayerHooks,
        RegisteredEngineHooks,
        clear_engine_hooks,
        get_engine_hooks,
        register_engine_hooks,
    )
    from flash_loop import (
        ArchProfile,
        CertCircuitBreaker,
        CertLoopConfig,
        FlashLoopAdapter,
        LoopConfig,
        ReasoningTagProfile,
        SpecialTokenProfile,
        ThinkGuard,
        ThinkGuardConfig,
        ThinkGuardState,
        apply_prefolded_entry,
        apply_prefolded_mixer,
        export_prefolded_sidecar,
        load_prefolded_sidecar,
        prefold_adapter,
        run_looped_trunk,
        verify_structural_span,
    )

    torch.manual_seed(42)

    # 1. Tiny decoder-only ArchProfile + LoopConfig + FlashLoopAdapter
    arch = ArchProfile.from_hf_config(
        {
            "model_type": "quickstart_decoder",
            "hidden_size": 64,
            "num_hidden_layers": 8,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "intermediate_size": 128,
            "rms_norm_eps": 1e-6,
            "vocab_size": 1024,
            "layer_types": ["full_attention"] * 8,
        }
    )
    cfg = LoopConfig.from_arch_profile(
        arch,
        core_start=2,
        core_end=6,
        num_passes=3,
        entry_rank=16,
        mixer_rank=16,
        lora_rank=4,
        coda_lora_rank=4,
        coda_lora_layers=2,
    )
    adapter = FlashLoopAdapter(cfg).eval()

    layers = nn.ModuleList(
        [
            nn.Sequential(
                nn.LayerNorm(cfg.hc_hidden),
                nn.Linear(cfg.hc_hidden, cfg.hc_hidden, bias=False),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
    ).eval()

    def toy_layer_forward(layer_idx: int, h: torch.Tensor, _pass_idx: int, *_args: Any) -> torch.Tensor:
        return h + 0.05 * layers[layer_idx](h)

    x_embed = torch.randn(1, 6, cfg.hc_hidden, dtype=torch.float32)
    with torch.no_grad():
        h_ref = x_embed.clone()
        for lid in range(cfg.num_hidden_layers):
            h_ref = toy_layer_forward(lid, h_ref, 0)

        out_t1 = run_looped_trunk(x_embed, adapter, toy_layer_forward, num_passes=1)
        t1_max_abs = float((out_t1.hidden - h_ref).abs().max().item())
        assert t1_max_abs == 0.0, f"Expected exact T=1 identity, got max_abs={t1_max_abs}"

        for p in adapter.parameters():
            p.add_(0.05 * torch.randn_like(p))
        if adapter.workspace_entry is not None:
            adapter.workspace_entry.mark_dirty()
        for step in adapter.core_steps:
            step.mixer.mark_dirty()

        out_t3 = run_looped_trunk(x_embed, adapter, toy_layer_forward, num_passes=3, in_think=True)
        t3_delta = float((out_t3.hidden - h_ref).abs().max().item())
        assert t3_delta > 0.0, "Perturbed T=3 adapter should refine hidden state relative to T=1"

    print(f"[1/4] FlashLoopAdapter OK | T=1 max_abs={t1_max_abs:.1e} | T=3 refinement delta={t3_delta:.4f}")

    # 2. Zero-dispatch kernel-layout PrefoldedSidecar (memory + disk roundtrip)
    with torch.no_grad():
        sidecar_mem = prefold_adapter(adapter, num_passes=3, dtype=torch.float32)
        with tempfile.TemporaryDirectory() as tmpdir:
            sidecar_path = Path(tmpdir) / "quickstart_prefold_v2.safetensors"
            export_prefolded_sidecar(adapter, sidecar_path, num_passes=3, dtype=torch.float32, layout="kernel")
            sidecar_disk = load_prefolded_sidecar(sidecar_path, device="cpu")

        anchor = torch.randn(4, cfg.hc_hidden, dtype=torch.float32)
        s_prev = torch.randn(4, cfg.hc_hidden, dtype=torch.float32)
        y_entry_eager = adapter.apply_entry(anchor, s_prev, pass_idx=1, num_passes=3)
        y_entry_folded = apply_prefolded_entry(sidecar_disk, anchor, s_prev, pass_idx=1)
        entry_err = float((y_entry_eager - y_entry_folded).abs().max().item())
        assert entry_err < 1e-5, f"Prefolded entry mismatch: {entry_err}"

        y_mix_eager = adapter.apply_mixer(0, y_entry_eager, s_prev, pass_idx=1, num_passes=3)
        y_mix_folded = apply_prefolded_mixer(sidecar_mem, y_entry_eager, s_prev, step_idx=0, pass_idx=1)
        mix_err = float((y_mix_eager - y_mix_folded).abs().max().item())
        assert mix_err < 1e-5, f"Prefolded mixer mismatch: {mix_err}"

    print(f"[2/4] PrefoldedSidecar OK | entry_err={entry_err:.2e} | mixer_err={mix_err:.2e}")

    # 3. EngineLayerHooks registration roundtrip
    prev_hooks = get_engine_hooks()
    invoked_layers: List[int] = []

    def _hook_layer_forward(layer_idx: int, h: torch.Tensor) -> torch.Tensor:
        invoked_layers.append(layer_idx)
        return toy_layer_forward(layer_idx, h, 0)

    hooks: EngineLayerHooks = RegisteredEngineHooks(layer_forward=_hook_layer_forward)
    register_engine_hooks(hooks)
    try:
        active_hooks = get_engine_hooks()
        assert active_hooks is not None and active_hooks.layer_forward is not None
        with torch.no_grad():
            _ = active_hooks.layer_forward(cfg.core_start, x_embed)
        assert invoked_layers == [cfg.core_start]
    finally:
        clear_engine_hooks()
        if prev_hooks is not None:
            register_engine_hooks(prev_hooks)

    print(f"[3/4] EngineLayerHooks OK | dispatched layer indices={invoked_layers}")

    # 4. ThinkGuard + CERT-LOOP structural verification
    tok_profile = SpecialTokenProfile(
        open_id=40,
        close_id=41,
        eos_ids=(2,),
        newline_id=10,
        double_newline_id=11,
        period_id=12,
        fence_ids=frozenset({13}),
        tags=ReasoningTagProfile.xml_default(),
    )
    guard = ThinkGuard(
        ThinkGuardConfig(
            enabled=True,
            token_profile=tok_profile,
            budget_frac=0.5,
            budget_grace=8,
            abs_max_think=64,
        )
    )
    state = ThinkGuardState(phase="think")
    forced_close_step = None
    stream = [100 + i for i in range(64)] + [tok_profile.newline_id]
    for step_idx, tid in enumerate(stream, start=1):
        action = guard.step(state, [tid], max_new_tokens=128)
        if action.event is not None:
            forced_close_step = (step_idx, action.event, action.tokens)
            break

    assert forced_close_step is not None
    assert forced_close_step[1] == "budget"
    assert forced_close_step[2] == [tok_profile.close_id]
    assert state.phase == "visible"

    breaker = CertCircuitBreaker(
        CertLoopConfig(enabled=True, max_escalations_per_turn=1, max_escalations_per_request=3)
    )
    verdict = verify_structural_span(
        "```python\ndef add(a, b):\n    return a + b\n```",
        saw_reasoning_close=True,
        require_python_ast=True,
        required_entry_point="add",
    )
    assert verdict.passed is True
    assert breaker.can_escalate() is True

    print(
        f"[4/4] ThinkGuard + CERT-LOOP OK | closed at step={forced_close_step[0]} "
        f"(event={forced_close_step[1]}) | structural_verdict=PASS"
    )
    return 0


def _print_root_help(prog: str) -> None:
    print(
        f"""usage: {prog} [-h] [--version] <command> [args ...]

Sparky + SparkFold ({__version__}): turnkey Blackwell CUDA LLM server and recurrent-depth toolkit.

commands:
  doctor       Check Python, PyTorch/CUDA, GPU, packages, toolchain, and C++20 headers
  serve        Serve a model with verified GPU presets (--preset auto|gb10|rtx5090|stock) and optional SparkFold hooks
  prefold      Export a zero-dispatch BF16/FP32 prefolded sidecar from an unfused adapter checkpoint
  inspect      Inspect an adapter checkpoint or prefolded sidecar (.safetensors)
  quickstart   Run the zero-download CPU PyTorch SparkFold end-to-end demo
  pull         Download models (or draft models) from Hugging Face (via tensorfold)
  models       List supported model families and checkpoints (via tensorfold)
  info         Show which family serves a model from config.json (via tensorfold)
  update       Check or install the newest Sparky release from GitHub (via tensorfold)

examples:
  {prog} doctor
  {prog} serve /path/to/model --preset auto
  {prog} serve /path/to/model --preset gb10 --dry-run
  {prog} prefold adapter.safetensors -o sidecar_t2.safetensors --passes 2 --dtype bf16
  {prog} quickstart"""
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    prog = _prog_name()
    args_list = list(sys.argv[1:] if argv is None else argv)

    if not args_list or args_list[0] in ("-h", "--help"):
        _print_root_help(prog)
        return 0
    if args_list[0] in ("-V", "--version"):
        print(f"{prog} {__version__}")
        return 0

    cmd, rest = args_list[0], args_list[1:]
    try:
        if cmd == "doctor":
            dp = argparse.ArgumentParser(
                prog=f"{prog} doctor",
                description="Inspect environment, GPU, packages, toolchain, and C++20 headers.",
            )
            dp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
            return cmd_doctor(dp.parse_args(rest))
        if cmd == "serve":
            return cmd_serve(rest, prog)
        if cmd == "prefold":
            return cmd_prefold(rest, prog)
        if cmd == "inspect":
            return cmd_inspect(rest, prog)
        if cmd == "quickstart":
            return cmd_quickstart(rest, prog)
        if cmd in TENSORFOLD_PASSTHROUGH_COMMANDS:
            from tensorfold import cli as tensorfold_cli

            return int(tensorfold_cli.main([cmd, *rest]) or 0)
        # Shorthand: `sparky /path/to/model ...` -> `sparky serve /path/to/model ...`
        if not cmd.startswith("-"):
            if Path(cmd).expanduser().is_dir():
                return cmd_serve([cmd, *rest], prog)
            try:
                from tensorfold import hub

                if hub.is_repo_id(cmd):
                    return cmd_serve([cmd, *rest], prog)
            except Exception:
                pass
        print(f"{prog}: unknown command {cmd!r}. Run `{prog} --help` for available commands.", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"{prog}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
