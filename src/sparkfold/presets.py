"""Hardware detection, verified Blackwell serving presets, and C++20 header discovery for Sparky + SparkFold."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import importlib.metadata
import os
from pathlib import Path
import platform
import shutil
import sys
import sysconfig
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

CPP_HEADER_NAMES: Tuple[str, ...] = (
    "think_guard.hpp",
    "cert_loop.hpp",
    "lpc_store.hpp",
)


@dataclass(frozen=True)
class PresetSpec:
    """Turnkey serving preset defining non-overwriting environment defaults and CLI argument defaults."""

    name: str
    description: str
    env_defaults: Mapping[str, str]
    cli_defaults: Tuple[Tuple[str, str], ...] = ()


_GB10_ENV_DEFAULTS: Dict[str, str] = {
    "TF_NGRAM_LOCK": "27",
    "TF_NGRAM_FIRST": "1",
    "TF_PIN_BASE": "1",
    "TF_PIN_REWARM": "1",
    "TF_WARM_STALE_DAYS": "3",
    "TF_SOLO_ROWS": "65536",
    "TF_KEEP": "16",
    "TF_FIRST_PASS": "1024",
    "TF_PASS_MIN": "1024",
    "TF_WARM_REPLAY": "4",
    "TF_JOINT_PRICE": "1",
    "TENSORFOLD_PREFILL_ROWS": "4096",
    "TF_EXL3_MOE_WINDOW": "4096",
    "TF_EXL3_HC_FP8": "1",
}

_GB10_CLI_DEFAULTS: Tuple[Tuple[str, str], ...] = (
    ("--parallel", "8"),
    ("--decode-share", "0.25"),
    ("--context", "262144"),
)

PRESETS: Dict[str, PresetSpec] = {
    "gb10": PresetSpec(
        name="gb10",
        description="1x NVIDIA DGX Spark (GB10, sm_121, 128 GiB unified): 262K context x 8 concurrent streams",
        env_defaults=_GB10_ENV_DEFAULTS,
        cli_defaults=_GB10_CLI_DEFAULTS,
    ),
    "gb10-262k": PresetSpec(
        name="gb10-262k",
        description="Alias for gb10: verified v0.6.5-sparky.1 262K x 8 DGX Spark profile",
        env_defaults=_GB10_ENV_DEFAULTS,
        cli_defaults=_GB10_CLI_DEFAULTS,
    ),
    "rtx5090": PresetSpec(
        name="rtx5090",
        description="Discrete NVIDIA RTX 5090 (sm_120, 32 GiB VRAM): single-stream 64K context profile",
        env_defaults={"TF_KEEP": "16"},
        cli_defaults=(
            ("--parallel", "1"),
            ("--context", "65536"),
        ),
    ),
    "stock": PresetSpec(
        name="stock",
        description="Unmodified TensorFold defaults (sets no preset environment variables or CLI flags)",
        env_defaults={},
        cli_defaults=(),
    ),
}

VALID_PRESET_CHOICES: Tuple[str, ...] = ("auto", "gb10", "gb10-262k", "rtx5090", "stock")


@dataclass
class HardwareReport:
    """Structured environment and hardware probe used by ``sparky doctor`` and ``--preset auto``."""

    python_version: str
    platform_str: str
    torch_version: Optional[str] = None
    cuda_available: bool = False
    cuda_version: Optional[str] = None
    gpu_name: Optional[str] = None
    compute_capability: Optional[Tuple[int, int]] = None
    gpu_vram_gib: Optional[float] = None
    host_ram_gib: Optional[float] = None
    unified_memory: bool = False
    packages: Dict[str, Optional[str]] = field(default_factory=dict)
    tools: Dict[str, Optional[str]] = field(default_factory=dict)
    cpp_headers_dir: Optional[Path] = None
    cpp_headers_found: Tuple[str, ...] = ()
    recommended_preset: str = "stock"

    @property
    def sm_tag(self) -> Optional[str]:
        if self.compute_capability is None:
            return None
        major, minor = self.compute_capability
        return f"sm_{major}{minor}"


def _read_host_ram_gib() -> Optional[float]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = int(parts[1])
                        return kb / (1024.0 * 1024.0)
        except (OSError, ValueError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / float(1024**3)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def find_cpp_headers_dir() -> Optional[Path]:
    """Locate ``include/flash_loop`` containing the C++20 headers (in-repo OR after ``pip install``)."""
    here = Path(__file__).resolve()
    candidates: List[Path] = [
        # Editable / source checkout: src/sparkfold/presets.py -> <repo>/include/flash_loop
        here.parents[2] / "include" / "flash_loop",
        # Flat checkout fallback: sparkfold/presets.py -> <repo>/include/flash_loop
        here.parents[1] / "include" / "flash_loop",
        # Installed via pip data-files into active venv/prefix
        Path(sys.prefix) / "include" / "flash_loop",
        Path(sys.base_prefix) / "include" / "flash_loop",
    ]
    data_root = sysconfig.get_path("data")
    if data_root:
        candidates.append(Path(data_root) / "include" / "flash_loop")
    candidates.append(Path.cwd() / "include" / "flash_loop")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_dir() and all((cand / name).is_file() for name in CPP_HEADER_NAMES):
            return cand
    return None


def _probe_module(
    mod_name: str,
    dist_name: Optional[str] = None,
    *,
    bundled_version: Optional[str] = None,
) -> Optional[str]:
    try:
        mod = importlib.import_module(mod_name)
    except Exception:
        return None
    ver = getattr(mod, "__version__", None)
    if ver:
        return str(ver)
    if bundled_version is not None:
        return bundled_version
    try:
        return importlib.metadata.version(dist_name or mod_name)
    except Exception:
        return "installed"


def recommend_preset(
    gpu_name: Optional[str],
    compute_capability: Optional[Tuple[int, int]],
) -> str:
    """Choose the best turnkey serving preset for the detected GPU."""
    name_upper = (gpu_name or "").upper()
    if compute_capability == (12, 1) or "GB10" in name_upper or "DGX SPARK" in name_upper:
        return "gb10"
    if compute_capability == (12, 0) or "5090" in name_upper:
        return "rtx5090"
    return "stock"


def detect_hardware() -> HardwareReport:
    """Probe Python, PyTorch/CUDA, GPU capabilities, packages, build tools, and C++20 headers safely."""
    report = HardwareReport(
        python_version=platform.python_version(),
        platform_str=f"{platform.system()} {platform.machine()}",
        host_ram_gib=_read_host_ram_gib(),
    )

    try:
        import torch

        report.torch_version = str(getattr(torch, "__version__", "unknown"))
        report.cuda_version = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            report.cuda_available = True
            props = torch.cuda.get_device_properties(0)
            report.gpu_name = str(props.name)
            report.compute_capability = (int(props.major), int(props.minor))
            report.gpu_vram_gib = float(props.total_memory) / float(1024**3)
            name_upper = report.gpu_name.upper()
            report.unified_memory = bool(
                report.compute_capability == (12, 1)
                or "GB10" in name_upper
                or "DGX SPARK" in name_upper
                or getattr(props, "is_integrated", False)
            )
    except Exception:
        pass

    tf_ver = _probe_module("tensorfold")
    bundled_ver = tf_ver or "bundled"
    report.packages = {
        "triton": _probe_module("triton"),
        "safetensors": _probe_module("safetensors"),
        "tokenizers": _probe_module("tokenizers"),
        "numpy": _probe_module("numpy"),
        "huggingface_hub": _probe_module("huggingface_hub", "huggingface-hub"),
        "flash_loop": _probe_module("flash_loop", bundled_version=bundled_ver),
        "tensorfold": tf_ver,
        "backends": _probe_module("backends", bundled_version=bundled_ver),
        "kernels": _probe_module("kernels", bundled_version=bundled_ver),
    }

    report.tools = {
        "ninja": shutil.which("ninja"),
        "nvcc": shutil.which("nvcc"),
        "g++": shutil.which("g++"),
    }

    hdr_dir = find_cpp_headers_dir()
    report.cpp_headers_dir = hdr_dir
    if hdr_dir is not None:
        report.cpp_headers_found = tuple(name for name in CPP_HEADER_NAMES if (hdr_dir / name).is_file())

    report.recommended_preset = recommend_preset(report.gpu_name, report.compute_capability)
    return report


def resolve_preset(preset_name: str, hw: Optional[HardwareReport] = None) -> PresetSpec:
    """Resolve ``auto`` or an explicit preset name into a concrete ``PresetSpec``."""
    key = (preset_name or "auto").strip().lower()
    if key == "auto":
        profile = hw if hw is not None else detect_hardware()
        key = profile.recommended_preset
    if key not in PRESETS:
        raise ValueError(f"Unknown preset {preset_name!r}; expected one of {VALID_PRESET_CHOICES}")
    return PRESETS[key]


def _cli_flag_present(args: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(tok == flag or tok.startswith(prefix) for tok in args)


@dataclass(frozen=True)
class ServePlan:
    """Resolved turnkey serve launch plan (preset + non-overwriting env vars + ``tensorfold serve`` argv)."""

    preset: PresetSpec
    env_to_set: Dict[str, str]
    env_preserved: Dict[str, str]
    serve_argv: List[str]
    activate_bridge: bool


def build_serve_plan(
    model: str,
    passthrough_args: Sequence[str],
    *,
    preset: str = "auto",
    env: Optional[Mapping[str, str]] = None,
    hw: Optional[HardwareReport] = None,
    loop_adapter: Optional[str] = None,
    loop_passes: Optional[int] = None,
    think_guard: bool = False,
    think_budget: Optional[int] = None,
    cert_loop: bool = False,
    lpc_dir: Optional[str] = None,
) -> ServePlan:
    """Compute resolved env vars and ``tensorfold serve`` argv without overwriting user overrides."""
    current_env = os.environ if env is None else env
    spec = resolve_preset(preset, hw=hw)

    env_to_set: Dict[str, str] = {}
    env_preserved: Dict[str, str] = {}

    # 1. Preset defaults: NEVER overwrite env vars already explicitly set by the user
    for k, v in spec.env_defaults.items():
        if k in current_env:
            env_preserved[k] = current_env[k]
        else:
            env_to_set[k] = v

    # 2. Explicit SparkFold runtime CLI flags
    bridge_requested = False
    if loop_adapter:
        env_to_set["TF_LOOP_ENABLED"] = "1"
        env_to_set["TF_LOOP_ADAPTER"] = str(loop_adapter)
        bridge_requested = True
    if loop_passes is not None:
        passes_i = int(loop_passes)
        if passes_i < 1:
            raise ValueError(f"--loop-passes must be >= 1, got {passes_i}")
        env_to_set["TF_LOOP_PASSES"] = str(passes_i)
        if passes_i > 1:
            env_to_set["TF_LOOP_ENABLED"] = "1"
            bridge_requested = True
    if think_guard:
        env_to_set["TF_THINK_GUARD"] = "1"
        bridge_requested = True
    if think_budget is not None:
        budget_i = int(think_budget)
        if budget_i < 1:
            raise ValueError(f"--think-budget must be >= 1, got {budget_i}")
        env_to_set["TF_THINK_GUARD"] = "1"
        env_to_set["TF_THINK_MAX_TOKENS"] = str(budget_i)
        bridge_requested = True
    if cert_loop:
        env_to_set["TF_CERT_LOOP"] = "1"
        bridge_requested = True
    if lpc_dir:
        env_to_set["TF_LPC_DIR"] = str(lpc_dir)
        env_to_set["TF_LPC_NVME_DIR"] = str(lpc_dir)
        bridge_requested = True

    if current_env.get("TF_LOOP_ENABLED", "").strip().lower() in ("1", "true", "yes", "on"):
        bridge_requested = True

    # 3. Preset CLI defaults: NEVER overwrite flags explicitly passed by the user
    extra_cli = list(passthrough_args)
    injected: List[str] = []
    for flag, value in spec.cli_defaults:
        if not _cli_flag_present(extra_cli, flag):
            injected.extend([flag, value])

    serve_argv = ["serve", model, *injected, *extra_cli]
    return ServePlan(
        preset=spec,
        env_to_set=env_to_set,
        env_preserved=env_preserved,
        serve_argv=serve_argv,
        activate_bridge=bridge_requested,
    )


__all__ = [
    "CPP_HEADER_NAMES",
    "HardwareReport",
    "PRESETS",
    "PresetSpec",
    "ServePlan",
    "VALID_PRESET_CHOICES",
    "build_serve_plan",
    "detect_hardware",
    "find_cpp_headers_dir",
    "recommend_preset",
    "resolve_preset",
]
