"""Tests of the lane kernels need Metal 4 tensor units (M5-generation GPUs); elsewhere they are skipped."""

from __future__ import annotations

import importlib.util
import os

import pytest

# fp32 matmuls in fp32 on M5-generation GPUs, as GLM-5.3-Flash serves (its MLX_ENV); MLX reads this once a process
os.environ.setdefault("MLX_ENABLE_TF32", "0")
# no release checks or first-run notes from tests; tests/test_update.py turns them on where it tests them
os.environ.setdefault("TENSORFOLD_NO_UPDATE_CHECK", "1")

TENSOR_UNIT_TESTS = {
    "test_lane_qmm.py", "test_lane_attention.py", "test_lane_tree.py", "test_lane_fuse.py", "test_lane_glue_norm.py",
    "test_dflash_draft_vocab.py",
}


def _tensor_units() -> bool:
    try:
        from tensorfold.families.qwen3_5 import tensor_units

        return tensor_units()
    except Exception:  # noqa: BLE001 - no MLX or no Metal: no tensor units
        return False


def pytest_sessionstart(session: pytest.Session) -> None:
    """Prevent PyTorch OpenMP oversubscription (e.g. 40 threads on 20-core Grace CPU) during CPU tests."""
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available() and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(2, max(1, torch.get_num_threads())))


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "torch: needs PyTorch (the CUDA backend's code); skipped where it isn't installed")
    config.addinivalue_line("markers", "gpu: tests requiring a live CUDA GPU (skip on CPU with -m 'not gpu')")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if importlib.util.find_spec("torch") is None:
        no_torch = pytest.mark.skip(reason="needs PyTorch (the CUDA backend's code)")
        for item in items:
            if item.get_closest_marker("torch") is not None:
                item.add_marker(no_torch)
    if _tensor_units():
        return
    skip = pytest.mark.skip(reason="needs Metal 4 tensor units (an M5-generation GPU)")
    for item in items:
        if item.path.name in TENSOR_UNIT_TESTS:
            item.add_marker(skip)
