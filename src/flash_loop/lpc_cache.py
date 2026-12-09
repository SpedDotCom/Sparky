"""Track 6C — Learned Persistent NVMe Prefix Cache (LPC) for 0.0000-KL Cold/Compaction Resume.

Eliminates redundant cold-start and post-compaction GPU prefill by persisting exact
KV + recurrent + optional extra-pass states to local NVMe as 4 KiB-aligned, pickle-free
binary slabs managed by an online learned reuse-value eviction policy.

Key properties:
  * **0.0000 KL / bit-exact restoration:** Stores exact raw tensor bytes (including
    ``bfloat16``, ``float8_e4m3fn``, ``int8``, ``uint8``, ``float16``, ``float32``) keyed
    by ``(model_fingerprint, kv_dtype, loop_fingerprint, token_ids)``.
  * **CUDA-graph safe:** Supports zero-reallocation restore directly into pre-allocated
    static device buffers (``dst_tensors``), preserving captured CUDA Graph pointers.
  * **Hierarchical longest-prefix match:** Matches the longest cached prefix ``P < len(prompt)``
    with exact token-sequence verification (zero hash-collision risk).
  * **Learned eviction + online false-eviction feedback:** Prioritizes shared system/tool
    prefixes and high-reuse blocks over ephemeral one-off prompts.
  * **Safe disk I/O:** Atomic temp-file rename (``os.replace``), ``0600`` permissions,
    zero pickle deserialization, and strict manifest/size validation on load.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import queue
import struct
import threading
import time
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

LPC_MAGIC: bytes = b"FLPC0001"
LPC_PAGE_ALIGN: int = 4096
LPC_INDEX_FILENAME: str = "lpc_index_v1.json"

_ROLE_PRIOR: Dict[str, float] = {
    "system": 1.00,
    "checkpoint": 0.92,
    "tool_schema": 0.88,
    "session": 0.65,
    "ephemeral": 0.25,
}

_DTYPE_TO_STR: Dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_TO_STR[torch.float8_e4m3fn] = "float8_e4m3fn"
if hasattr(torch, "float8_e5m2"):
    _DTYPE_TO_STR[torch.float8_e5m2] = "float8_e5m2"

_STR_TO_DTYPE: Dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}


def _align_up(n: int, align: int = LPC_PAGE_ALIGN) -> int:
    return ((n + align - 1) // align) * align


def _write_all(fd: int, data: bytes | memoryview) -> None:
    """Write all bytes in ``data`` to ``fd``, looping on partial OS writes."""
    mv = memoryview(data).cast("B")
    total = len(mv)
    written = 0
    while written < total:
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError("Short/zero write while persisting LPC slab")
        written += n


_LIBC = None
try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
    _LIBC.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
    _LIBC.pread.restype = ctypes.c_ssize_t
except Exception:
    _LIBC = None


def _pread_into_ptr(fd: int, buf_ptr: int, nbytes: int, file_offset: int, *, o_direct: bool = False) -> int:
    """GIL-free libc ``pread(fd, buf_ptr, req, file_offset)`` with 4 KiB tail rounding for ``O_DIRECT``."""
    if _LIBC is None:
        raise OSError(errno.ENOSYS, "libc.pread unavailable")
    want = int(nbytes)
    req = _align_up(want, LPC_PAGE_ALIGN) if o_direct else want
    got = 0
    while got < want:
        rem = req - got if o_direct else (want - got)
        rc = int(_LIBC.pread(int(fd), ctypes.c_void_p(int(buf_ptr) + got), ctypes.c_size_t(rem), ctypes.c_longlong(int(file_offset) + got)))
        if rc < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, os.strerror(err))
        if rc == 0:
            break
        got += rc
    return min(got, want)


def evict_os_page_cache(path: Path | str) -> bool:
    """Advise the OS kernel to drop cached file pages (``POSIX_FADV_DONTNEED``) for truthful cold-NVMe reads."""
    p = Path(path)
    if not p.is_file():
        return False
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadvise is None or dontneed is None:
        return False
    fd = os.open(str(p), os.O_RDONLY)
    try:
        fadvise(fd, 0, 0, dontneed)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def _token_ids_bytes(token_ids: Sequence[int]) -> bytes:
    arr = np.asarray(token_ids, dtype=np.int32)
    return arr.tobytes()


def compute_prefix_key(
    token_ids: Sequence[int],
    *,
    model_fingerprint: str,
    kv_dtype: str,
    loop_fingerprint: str = "",
) -> str:
    """Deterministic content-addressed key for a prefix state."""
    h = hashlib.sha256()
    h.update(model_fingerprint.encode("utf-8"))
    h.update(b"\x00")
    h.update(kv_dtype.encode("utf-8"))
    h.update(b"\x00")
    h.update(loop_fingerprint.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<Q", len(token_ids)))
    h.update(_token_ids_bytes(token_ids))
    return h.hexdigest()[:32]


def _tensor_as_u8_cpu(t: torch.Tensor) -> Tuple[torch.Tensor, str, List[int]]:
    """Return a contiguous 1D ``uint8`` CPU byte view of ``t`` plus dtype name & original shape."""
    dt_name = _DTYPE_TO_STR.get(t.dtype)
    if dt_name is None:
        raise TypeError(f"Unsupported tensor dtype for LPC NVMe serialization: {t.dtype}")
    cpu_t = t.detach().contiguous().to(device="cpu")
    shape = list(cpu_t.shape)
    if cpu_t.numel() == 0:
        return torch.empty((0,), dtype=torch.uint8), dt_name, shape
    raw = cpu_t.view(torch.uint8).reshape(-1)
    return raw, dt_name, shape


def _mmap_slice_to_tensor(
    mm: mmap.mmap, offset: int, nbytes: int, dtype_name: str, shape: Sequence[int]
) -> torch.Tensor:
    """Zero-copy reinterpret a read-only ``mmap`` slice as a CPU tensor of ``(dtype_name, shape)``."""
    dt = _STR_TO_DTYPE.get(dtype_name)
    if dt is None:
        raise ValueError(f"Unknown LPC tensor dtype {dtype_name!r}")
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        return torch.empty(tuple(shape), dtype=dt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        u8 = torch.frombuffer(mm, dtype=torch.uint8, count=nbytes, offset=offset)
    return u8.view(dt).reshape(tuple(shape))


@dataclass(frozen=True)
class LPCConfig:
    """Configuration for the Learned Persistent NVMe Prefix Cache (Track 6C)."""

    nvme_dir: Optional[Path] = None
    nvme_budget_gib: float = 32.0
    min_tokens: int = 512
    verify_checksum: bool = False
    async_save: bool = False
    async_queue_depth: int = 2
    lr: float = 0.05
    io_threads: int = 4
    use_o_direct: bool = True
    io_chunk_mib: int = 16
    ram_budget_gib: float = 0.0
    ram_pin_memory: bool = True

    @property
    def enabled(self) -> bool:
        return self.nvme_dir is not None

    @property
    def nvme_budget_bytes(self) -> int:
        return max(1, int(self.nvme_budget_gib * (1024.0 ** 3)))

    @property
    def ram_budget_bytes(self) -> int:
        return max(0, int(self.ram_budget_gib * (1024.0 ** 3)))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "LPCConfig":
        src = os.environ if env is None else env
        raw_dir = (src.get("TF_LPC_NVME_DIR") or "").strip()
        nvme_dir = Path(raw_dir).expanduser() if raw_dir else None
        budget_raw = (src.get("TF_LPC_NVME_BUDGET_GIB") or "").strip()
        min_tok_raw = (src.get("TF_LPC_MIN_TOKENS") or "").strip()
        verify_raw = (src.get("TF_LPC_VERIFY_SHA") or "").strip().lower()
        async_raw = (src.get("TF_LPC_ASYNC_SAVE") or "").strip().lower()
        threads_raw = (src.get("TF_LPC_IO_THREADS") or "").strip()
        direct_raw = (src.get("TF_LPC_O_DIRECT") or "1").strip().lower()
        chunk_raw = (src.get("TF_LPC_CHUNK_MIB") or "").strip()
        ram_budget_raw = (src.get("TF_LPC_RAM_BUDGET_GIB") or "").strip()
        ram_pin_raw = (src.get("TF_LPC_RAM_PIN") or "1").strip().lower()
        return cls(
            nvme_dir=nvme_dir,
            nvme_budget_gib=float(budget_raw) if budget_raw else 32.0,
            min_tokens=int(min_tok_raw) if min_tok_raw else 512,
            verify_checksum=verify_raw in ("1", "true", "yes", "on"),
            async_save=async_raw in ("1", "true", "yes", "on"),
            io_threads=max(1, int(threads_raw)) if threads_raw else 4,
            use_o_direct=direct_raw not in ("0", "false", "no", "off"),
            io_chunk_mib=max(1, int(chunk_raw)) if chunk_raw else 16,
            ram_budget_gib=max(0.0, float(ram_budget_raw)) if ram_budget_raw else 0.0,
            ram_pin_memory=ram_pin_raw not in ("0", "false", "no", "off"),
        )


@dataclass
class LPCEntryRecord:
    """Index entry for one NVMe-persisted prefix slab."""

    key: str
    filename: str
    model_fingerprint: str
    kv_dtype: str
    loop_fingerprint: str
    num_tokens: int
    token_head: List[int]  # First 16 tokens for O(1) prefix pre-filtering
    token_ids_hash: str
    byte_size: int
    role: str
    reuse_count: int
    last_access_step: int
    created_ts: float
    payload_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "filename": self.filename,
            "model_fingerprint": self.model_fingerprint,
            "kv_dtype": self.kv_dtype,
            "loop_fingerprint": self.loop_fingerprint,
            "num_tokens": self.num_tokens,
            "token_head": self.token_head,
            "token_ids_hash": self.token_ids_hash,
            "byte_size": self.byte_size,
            "role": self.role,
            "reuse_count": self.reuse_count,
            "last_access_step": self.last_access_step,
            "created_ts": self.created_ts,
            "payload_sha256": self.payload_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LPCEntryRecord":
        return cls(
            key=str(d["key"]),
            filename=str(d["filename"]),
            model_fingerprint=str(d["model_fingerprint"]),
            kv_dtype=str(d["kv_dtype"]),
            loop_fingerprint=str(d.get("loop_fingerprint", "")),
            num_tokens=int(d["num_tokens"]),
            token_head=[int(x) for x in d.get("token_head", ())],
            token_ids_hash=str(d["token_ids_hash"]),
            byte_size=int(d["byte_size"]),
            role=str(d.get("role", "session")),
            reuse_count=int(d.get("reuse_count", 0)),
            last_access_step=int(d.get("last_access_step", 0)),
            created_ts=float(d.get("created_ts", 0.0)),
            payload_sha256=str(d.get("payload_sha256", "")),
        )


class LPCPrefixStore:
    """Real NVMe-backed prefix cache with learned reuse-value eviction and 0.0000-KL restore."""

    def __init__(self, cfg: LPCConfig) -> None:
        if cfg.nvme_dir is None:
            raise ValueError("LPCPrefixStore requires cfg.nvme_dir to be set")
        self.cfg = cfg
        self.root = Path(cfg.nvme_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass

        self._index_path = self.root / LPC_INDEX_FILENAME
        # Learned linear weights: [role_prior, log1p(reuse), length_utility, age_penalty]
        self.weights = np.array([1.25, 0.85, 0.90, 0.22], dtype=np.float64)
        self._step: int = 0
        self._entries: Dict[str, LPCEntryRecord] = {}
        self._evicted_features: Dict[str, np.ndarray] = {}
        # Optional L1 Pinned Hot-RAM LRU tier sitting directly in front of L2 Cold-NVMe
        self._ram_tier: "OrderedDict[str, Tuple[Dict[str, torch.Tensor], Dict[str, Any], int]]" = OrderedDict()
        self._ram_stored_bytes: int = 0

        # Telemetry counters
        self.ram_hits: int = 0
        self.ram_misses: int = 0
        self.ram_evictions: int = 0
        self.total_ram_bytes_read: int = 0
        self.total_ram_read_seconds: float = 0.0
        self.nvme_hits: int = 0
        self.nvme_misses: int = 0
        self.nvme_saves: int = 0
        self.evictions: int = 0
        self.online_weight_updates: int = 0
        self.total_bytes_read: int = 0
        self.total_read_seconds: float = 0.0
        self.total_bytes_written: int = 0
        self.total_write_seconds: float = 0.0
        self.async_saves_enqueued: int = 0
        self.async_saves_dropped: int = 0
        self.async_save_errors: int = 0

        self._lock = threading.RLock()
        self._async_q: Optional[queue.Queue[Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]]] = None
        self._async_thread: Optional[threading.Thread] = None

        self._load_index()
        if self.cfg.async_save:
            self._start_async_worker()

    def _start_async_worker(self) -> None:
        if self._async_thread is not None and self._async_thread.is_alive():
            return
        max_depth = max(1, int(self.cfg.async_queue_depth))
        self._async_q = queue.Queue(maxsize=max_depth)

        def _worker() -> None:
            assert self._async_q is not None
            while True:
                item = self._async_q.get()
                try:
                    if item is None:
                        return
                    args, kwargs = item
                    try:
                        self.save_state(*args, **kwargs)
                    except Exception:
                        with self._lock:
                            self.async_save_errors += 1
                finally:
                    self._async_q.task_done()

        t = threading.Thread(target=_worker, name="lpc-nvme-saver", daemon=True)
        t.start()
        self._async_thread = t

    def save_state_async(
        self,
        token_ids: Sequence[int],
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
        *,
        model_fingerprint: str,
        kv_dtype: str,
        loop_fingerprint: str = "",
        role: str = "session",
        force: bool = False,
    ) -> bool:
        """Snapshot tensors to CPU on caller thread and persist to NVMe on a bounded background worker.

        Never stalls live decode: if the bounded queue is full, drops the newest non-forced job
        and increments ``async_saves_dropped``. Returns ``True`` when enqueued (or saved synchronously
        when ``async_save=False``).
        """
        n_tok = len(token_ids)
        if not force and n_tok < self.cfg.min_tokens:
            return False
        if not self.cfg.async_save:
            self.save_state(
                token_ids,
                tensors,
                metadata,
                model_fingerprint=model_fingerprint,
                kv_dtype=kv_dtype,
                loop_fingerprint=loop_fingerprint,
                role=role,
                force=force,
            )
            return True
        if self._async_q is None or self._async_thread is None or not self._async_thread.is_alive():
            self._start_async_worker()
        assert self._async_q is not None
        if self._async_q.full():
            with self._lock:
                self.async_saves_dropped += 1
            return False
        # Snapshot GPU tensors onto CPU synchronously so caller can reuse/mutate GPU buffers immediately
        cpu_tensors: Dict[str, torch.Tensor] = {
            str(k): t.detach().contiguous().to(device="cpu").clone()
            for k, t in tensors.items()
        }
        job = (
            (list(token_ids), cpu_tensors, dict(metadata)),
            {
                "model_fingerprint": model_fingerprint,
                "kv_dtype": kv_dtype,
                "loop_fingerprint": loop_fingerprint,
                "role": role,
                "force": force,
            },
        )
        try:
            self._async_q.put_nowait(job)
        except queue.Full:
            with self._lock:
                self.async_saves_dropped += 1
            return False
        with self._lock:
            self.async_saves_enqueued += 1
        return True

    def flush_pending(self, timeout: float = 60.0) -> bool:
        """Wait for all queued background NVMe saves to complete (clean shutdown & deterministic tests)."""
        q = self._async_q
        if q is None:
            return True
        deadline = time.monotonic() + max(0.01, float(timeout))
        with q.all_tasks_done:
            while q.unfinished_tasks:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                q.all_tasks_done.wait(timeout=rem)
        return True

    def close(self, timeout: float = 60.0) -> None:
        """Flush queued saves and stop the background worker thread cleanly."""
        self.flush_pending(timeout=timeout)
        q = self._async_q
        t = self._async_thread
        if q is not None and t is not None and t.is_alive():
            try:
                q.put(None, timeout=min(5.0, float(timeout)))
            except queue.Full:
                pass
            t.join(timeout=min(5.0, float(timeout)))
        self._async_q = None
        self._async_thread = None

    def evict_page_cache(self, key: str) -> bool:
        """Drop OS page cache for a persisted slab (for truthful cold-NVMe benchmarks)."""
        with self._lock:
            rec = self._entries.get(key)
        if rec is None:
            return False
        return evict_os_page_cache(self.root / rec.filename)

    # ------------------------------------------------------------------
    # Index persistence & learned eviction scoring
    # ------------------------------------------------------------------

    def _features(self, rec: LPCEntryRecord, cur_step: int) -> np.ndarray:
        role_val = _ROLE_PRIOR.get(rec.role, 0.5)
        freq_val = math.log1p(float(rec.reuse_count))
        # Longer cached prefixes save proportionally more GPU prefill time
        len_val = math.log1p(float(rec.num_tokens) / 512.0)
        age_pen = -math.log1p(float(max(0, cur_step - rec.last_access_step)))
        return np.array([role_val, freq_val, len_val, age_pen], dtype=np.float64)

    def score_entry(self, rec: LPCEntryRecord, cur_step: Optional[int] = None) -> float:
        step = self._step if cur_step is None else int(cur_step)
        return float(np.dot(self.weights, self._features(rec, step)))

    def total_stored_bytes(self) -> int:
        return sum(r.byte_size for r in self._entries.values())

    def _load_index(self) -> None:
        if not self._index_path.is_file():
            return
        try:
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        except Exception:
            return
        w = raw.get("weights")
        if isinstance(w, list) and len(w) == 4:
            self.weights = np.asarray(w, dtype=np.float64)
        self._step = int(raw.get("step", 0))
        for item in raw.get("entries", ()):
            try:
                rec = LPCEntryRecord.from_dict(item)
            except Exception:
                continue
            slab = self.root / rec.filename
            if slab.is_file() and slab.stat().st_size == rec.byte_size:
                self._entries[rec.key] = rec

    def _save_index(self) -> None:
        payload = {
            "version": 1,
            "step": self._step,
            "weights": [float(x) for x in self.weights.tolist()],
            "entries": [rec.to_dict() for rec in self._entries.values()],
        }
        tmp = self.root / f".{LPC_INDEX_FILENAME}.{os.getpid()}.tmp"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        os.replace(tmp, self._index_path)

    def _evict_for_space(self, needed_bytes: int, *, protect_key: Optional[str] = None) -> None:
        budget = self.cfg.nvme_budget_bytes
        while self._entries and (self.total_stored_bytes() + needed_bytes > budget):
            cands = [r for k, r in self._entries.items() if k != protect_key]
            if not cands:
                break
            victim = min(cands, key=lambda r: (self.score_entry(r), r.last_access_step, r.key))
            self._evicted_features[victim.key] = self._features(victim, self._step)
            if len(self._evicted_features) > 512:
                self._evicted_features.pop(next(iter(self._evicted_features)))
            self._entries.pop(victim.key, None)
            ev_ram = self._ram_tier.pop(victim.key, None)
            if ev_ram is not None:
                self._ram_stored_bytes = max(0, self._ram_stored_bytes - ev_ram[2])
            try:
                (self.root / victim.filename).unlink(missing_ok=True)
            except OSError:
                pass
            self.evictions += 1

    def _put_ram_tier(
        self,
        key: str,
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
    ) -> bool:
        """Cache exact host (optionally CUDA-pinned) copies in L1 Hot-RAM tier bounded by ``ram_budget_bytes``."""
        budget = self.cfg.ram_budget_bytes
        if budget <= 0:
            return False
        total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in tensors.values())
        if total_bytes <= 0 or total_bytes > budget:
            return False
        pin = bool(self.cfg.ram_pin_memory and torch.cuda.is_available())
        host_map: Dict[str, torch.Tensor] = {}
        for name, t in tensors.items():
            cpu_t = t.detach().contiguous().to(device="cpu")
            if pin and cpu_t.numel() > 0:
                try:
                    pinned = torch.empty(cpu_t.shape, dtype=cpu_t.dtype, pin_memory=True)
                    pinned.copy_(cpu_t)
                    host_map[name] = pinned
                    continue
                except RuntimeError:
                    pass
            host_map[name] = cpu_t.clone() if t.device.type == "cpu" else cpu_t
        with self._lock:
            prev = self._ram_tier.pop(key, None)
            if prev is not None:
                self._ram_stored_bytes = max(0, self._ram_stored_bytes - prev[2])
            while self._ram_tier and (self._ram_stored_bytes + total_bytes > budget):
                _, (_, _, ev_bytes) = self._ram_tier.popitem(last=False)
                self._ram_stored_bytes = max(0, self._ram_stored_bytes - ev_bytes)
                self.ram_evictions += 1
            self._ram_tier[key] = (host_map, dict(metadata), total_bytes)
            self._ram_stored_bytes += total_bytes
        return True

    def clear_ram_tier(self) -> int:
        """Evict all entries from the L1 Hot-RAM tier (retaining L2 NVMe slabs cleanly)."""
        with self._lock:
            n = len(self._ram_tier)
            self._ram_tier.clear()
            self._ram_stored_bytes = 0
        return n

    # ------------------------------------------------------------------
    # Binary slab serialization (4 KiB-aligned, pickle-free, zero-KL)
    # ------------------------------------------------------------------

    def save_state(
        self,
        token_ids: Sequence[int],
        tensors: Mapping[str, torch.Tensor],
        metadata: Mapping[str, Any],
        *,
        model_fingerprint: str,
        kv_dtype: str,
        loop_fingerprint: str = "",
        role: str = "session",
        force: bool = False,
    ) -> Optional[LPCEntryRecord]:
        """Persist exact prefix ``tensors`` and ``metadata`` to NVMe atomically."""
        n_tok = len(token_ids)
        if not force and n_tok < self.cfg.min_tokens:
            return None

        self._step += 1
        key = compute_prefix_key(
            token_ids,
            model_fingerprint=model_fingerprint,
            kv_dtype=kv_dtype,
            loop_fingerprint=loop_fingerprint,
        )

        # Online false-eviction feedback: if this key was evicted earlier and re-computed, update weights
        with self._lock:
            prev_feat = self._evicted_features.pop(key, None)
            if prev_feat is not None:
                grad = np.array([prev_feat[0], prev_feat[1], prev_feat[2], 0.0], dtype=np.float64)
                self.weights = np.clip(self.weights + self.cfg.lr * grad, 0.05, 5.0)
                self.online_weight_updates += 1

        t0 = time.perf_counter()
        tok_bytes = _token_ids_bytes(token_ids)
        tok_hash = hashlib.sha256(tok_bytes).hexdigest()

        # Build manifest table from tensor metadata first so multi-GiB slabs stream to NVMe
        # one tensor at a time (keeping peak host RAM under ~150 MiB even at 128K context).
        ordered_names = sorted(tensors.keys())
        tensor_specs: List[Dict[str, Any]] = []
        rel_off = 0
        for name in ordered_names:
            t = tensors[name]
            dt_name = _DTYPE_TO_STR.get(t.dtype)
            if dt_name is None:
                raise TypeError(f"Unsupported tensor dtype for LPC NVMe serialization: {t.dtype}")
            shape = list(t.shape)
            nbytes = int(t.numel()) * int(t.element_size())
            rel_off = _align_up(rel_off, 64)
            tensor_specs.append(
                {
                    "name": name,
                    "dtype": dt_name,
                    "shape": shape,
                    "offset": rel_off,
                    "nbytes": nbytes,
                }
            )
            rel_off += nbytes

        header_obj = {
            "version": 1,
            "key": key,
            "model_fingerprint": model_fingerprint,
            "kv_dtype": kv_dtype,
            "loop_fingerprint": loop_fingerprint,
            "num_tokens": n_tok,
            "token_ids_hash": tok_hash,
            "token_bytes_len": len(tok_bytes),
            "metadata": dict(metadata),
            "tensors": tensor_specs,
        }
        header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
        # Layout: [8B MAGIC][8B header_len][header_bytes][tok_bytes][pad to 4096B][aligned tensor payload]
        prefix_len = len(LPC_MAGIC) + 8 + len(header_bytes) + len(tok_bytes)
        payload_start = _align_up(prefix_len, LPC_PAGE_ALIGN)
        total_bytes = payload_start + rel_off

        with self._lock:
            self._evict_for_space(total_bytes, protect_key=key)

        filename = f"{key}.lpc.bin"
        slab_path = self.root / filename
        tmp_path = self.root / f".{filename}.{os.getpid()}.{threading.get_ident()}.tmp"

        sha = hashlib.sha256() if self.cfg.verify_checksum else None
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            _write_all(fd, LPC_MAGIC)
            _write_all(fd, struct.pack("<Q", len(header_bytes)))
            _write_all(fd, header_bytes)
            _write_all(fd, tok_bytes)
            pad_len = payload_start - prefix_len
            if pad_len > 0:
                _write_all(fd, b"\x00" * pad_len)

            cur_off = 0
            for spec in tensor_specs:
                gap = int(spec["offset"]) - cur_off
                if gap > 0:
                    zeros = b"\x00" * gap
                    _write_all(fd, zeros)
                    if sha is not None:
                        sha.update(zeros)
                    cur_off += gap
                raw_u8, _, _ = _tensor_as_u8_cpu(tensors[str(spec["name"])])
                if raw_u8.numel() > 0:
                    mv = memoryview(raw_u8.numpy()).cast("B")
                    _write_all(fd, mv)
                    if sha is not None:
                        sha.update(mv)
                    cur_off += int(raw_u8.numel())
                del raw_u8
        except Exception:
            os.close(fd)
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        os.close(fd)
        os.replace(tmp_path, slab_path)
        elapsed = time.perf_counter() - t0

        with self._lock:
            prev_rec = self._entries.get(key)
            rec = LPCEntryRecord(
                key=key,
                filename=filename,
                model_fingerprint=model_fingerprint,
                kv_dtype=kv_dtype,
                loop_fingerprint=loop_fingerprint,
                num_tokens=n_tok,
                token_head=[int(x) for x in token_ids[:16]],
                token_ids_hash=tok_hash,
                byte_size=total_bytes,
                role=role,
                reuse_count=(prev_rec.reuse_count if prev_rec is not None else 0),
                last_access_step=self._step,
                created_ts=time.time(),
                payload_sha256=sha.hexdigest() if sha is not None else "",
            )
            self._entries[key] = rec
            self.nvme_saves += 1
            self.total_bytes_written += total_bytes
            self.total_write_seconds += elapsed
            self._save_index()
        if self.cfg.ram_budget_bytes > 0:
            self._put_ram_tier(key, tensors, metadata)
        return rec

    def _read_header_and_tokens(self, slab_path: Path) -> Tuple[Dict[str, Any], np.ndarray, int]:
        with slab_path.open("rb") as f:
            magic = f.read(len(LPC_MAGIC))
            if magic != LPC_MAGIC:
                raise ValueError(f"Invalid LPC magic in {slab_path}")
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen).decode("utf-8"))
            tlen = int(header["token_bytes_len"])
            tok_bytes = f.read(tlen)
            toks = np.frombuffer(tok_bytes, dtype=np.int32).copy()
            prefix_len = len(LPC_MAGIC) + 8 + hlen + tlen
            payload_start = _align_up(prefix_len, LPC_PAGE_ALIGN)
        return header, toks, payload_start

    def find_longest_prefix(
        self,
        prompt_ids: Sequence[int],
        *,
        model_fingerprint: str,
        kv_dtype: str,
        loop_fingerprint: str = "",
        strict_proper_prefix: bool = True,
    ) -> Optional[LPCEntryRecord]:
        """Return the longest cached entry whose exact token sequence matches ``prompt_ids[:P]``."""
        plen = len(prompt_ids)
        if plen == 0 or not self._entries:
            return None
        max_len = plen - 1 if strict_proper_prefix else plen
        if max_len <= 0:
            return None

        head16 = [int(x) for x in prompt_ids[:16]]
        # Sort candidates longest-first so the first exact match is guaranteed optimal
        with self._lock:
            entries_snap = list(self._entries.values())
        cands = [
            rec
            for rec in entries_snap
            if rec.num_tokens <= max_len
            and rec.model_fingerprint == model_fingerprint
            and rec.kv_dtype == kv_dtype
            and rec.loop_fingerprint == loop_fingerprint
            and rec.token_head == head16[: len(rec.token_head)]
        ]
        if not cands:
            return None
        cands.sort(key=lambda r: (r.num_tokens, r.last_access_step), reverse=True)

        prompt_arr = np.asarray(prompt_ids, dtype=np.int32)
        for rec in cands:
            slab = self.root / rec.filename
            if not slab.is_file():
                continue
            # Fast exact SHA-256 check on prompt[:rec.num_tokens] before reading disk!
            prefix_bytes = prompt_arr[: rec.num_tokens].tobytes()
            if hashlib.sha256(prefix_bytes).hexdigest() != rec.token_ids_hash:
                continue
            try:
                _, stored_toks, _ = self._read_header_and_tokens(slab)
            except Exception:
                continue
            if stored_toks.shape[0] == rec.num_tokens and bool(np.array_equal(stored_toks, prompt_arr[: rec.num_tokens])):
                return rec
        return None

    def load_state(
        self,
        key: str,
        *,
        dst_tensors: Optional[Mapping[str, torch.Tensor]] = None,
        device: str | torch.device = "cpu",
        verify_checksum: Optional[bool] = None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any], Dict[str, Any]]:
        """Load persisted prefix tensors from NVMe (directly into ``dst_tensors`` when supplied)."""
        with self._lock:
            rec = self._entries.get(key)
            if rec is None:
                self.nvme_misses += 1
                raise KeyError(f"Unknown LPC prefix key {key!r}")
            slab_path = self.root / rec.filename
            if not slab_path.is_file():
                self._entries.pop(key, None)
                self.nvme_misses += 1
                raise FileNotFoundError(f"Missing LPC slab {slab_path}")

        do_sha = self.cfg.verify_checksum if verify_checksum is None else bool(verify_checksum)
        target_dev = torch.device(device)

        # L1 Pinned Hot-RAM Tier fast path (zero disk syscalls, async H2D DMA, max_abs == 0.0)
        if self.cfg.ram_budget_bytes > 0 and not do_sha:
            ram_entry = None
            with self._lock:
                if key in self._ram_tier:
                    self._ram_tier.move_to_end(key)
                    ram_entry = self._ram_tier[key]
            if ram_entry is not None:
                t0 = time.perf_counter()
                ram_tensors, ram_meta, ram_nbytes = ram_entry
                out_ram: Dict[str, torch.Tensor] = {}
                any_cu_ram = False
                for name, src_t in ram_tensors.items():
                    if dst_tensors is not None and name in dst_tensors:
                        dst = dst_tensors[name]
                        if dst.dtype != src_t.dtype:
                            raise ValueError(
                                f"LPC dst tensor {name} dtype {dst.dtype} != stored {src_t.dtype}"
                            )
                        is_cu = dst.device.type == "cuda"
                        if tuple(dst.shape) == tuple(src_t.shape):
                            dst.copy_(src_t, non_blocking=is_cu)
                            out_ram[name] = dst
                        elif (
                            dst.ndim == src_t.ndim
                            and tuple(dst.shape[1:]) == tuple(src_t.shape[1:])
                            and dst.shape[0] >= src_t.shape[0]
                        ):
                            dst[: src_t.shape[0]].copy_(src_t, non_blocking=is_cu)
                            out_ram[name] = dst[: src_t.shape[0]]
                        else:
                            raise ValueError(
                                f"LPC dst tensor {name} shape {tuple(dst.shape)} cannot hold {tuple(src_t.shape)}"
                            )
                        any_cu_ram = any_cu_ram or is_cu
                    else:
                        if target_dev.type == "cuda":
                            out_ram[name] = src_t.to(device=target_dev, non_blocking=True)
                            any_cu_ram = True
                        else:
                            out_ram[name] = src_t.clone()
                if any_cu_ram and torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_ram = time.perf_counter() - t0
                with self._lock:
                    self._step += 1
                    rec.reuse_count += 1
                    rec.last_access_step = self._step
                    self.ram_hits += 1
                    self.total_ram_bytes_read += ram_nbytes
                    self.total_ram_read_seconds += elapsed_ram
                io_stats = {
                    "tier": "ram",
                    "bytes_read": float(ram_nbytes),
                    "read_seconds": elapsed_ram,
                    "effective_gbps": (ram_nbytes / max(elapsed_ram, 1e-9)) / 1e9,
                    "num_tokens": float(rec.num_tokens),
                    "o_direct_used": 0.0,
                    "io_threads": 0.0,
                }
                return out_ram, dict(ram_meta), io_stats
            with self._lock:
                self.ram_misses += 1

        t0 = time.perf_counter()
        header, _, payload_start = self._read_header_and_tokens(slab_path)

        out_tensors: Dict[str, torch.Tensor] = {}
        file_size = slab_path.stat().st_size
        payload_bytes = max(0, file_size - payload_start)
        any_cuda = (
            torch.cuda.is_available()
            and (
                target_dev.type == "cuda"
                or (dst_tensors is not None and any(t.device.type == "cuda" for t in dst_tensors.values()))
            )
        )
        use_parallel_pread = (
            _LIBC is not None
            and payload_bytes >= (1 << 20)
            and (any_cuda or self.cfg.io_threads > 1)
        )
        o_direct_used = False
        io_threads_used = 1

        if use_parallel_pread:
            # Multi-thread GIL-free libc pread (+ optional O_DIRECT bypassing OS page cache)
            # into 4 KiB-aligned pinned bounce buffers feeding async H2D DMA.
            chunk_bytes = _align_up(max(1, int(self.cfg.io_chunk_mib)) * 1024 * 1024, LPC_PAGE_ALIGN)
            n_chunks = (payload_bytes + chunk_bytes - 1) // chunk_bytes
            io_threads_used = min(n_chunks, max(1, int(self.cfg.io_threads)))

            # Pre-resolve destination tensors and byte intervals relative to payload_start
            # Tuple: (rel_lo, rel_hi, dst_u8_or_none, dst_target, dt, shape)
            intervals: List[Tuple[int, int, Optional[torch.Tensor], torch.Tensor, torch.dtype, List[int]]] = []
            noncontig_tmp: Dict[int, torch.Tensor] = {}
            for spec in header["tensors"]:
                name = str(spec["name"])
                dt_name = str(spec["dtype"])
                dt = _STR_TO_DTYPE.get(dt_name)
                if dt is None:
                    raise ValueError(f"Unknown LPC tensor dtype {dt_name!r}")
                shape = [int(x) for x in spec["shape"]]
                rel_lo = int(spec["offset"])
                nbytes = int(spec["nbytes"])
                if payload_start + rel_lo + nbytes > file_size:
                    raise ValueError(f"Truncated LPC slab {slab_path} for tensor {name}")
                if dst_tensors is not None and name in dst_tensors:
                    dst = dst_tensors[name]
                    if dst.dtype != dt:
                        raise ValueError(f"LPC dst tensor {name} dtype {dst.dtype} != stored {dt}")
                    if tuple(dst.shape) == tuple(shape):
                        dst_target = dst
                    elif (
                        dst.ndim == len(shape)
                        and tuple(dst.shape[1:]) == tuple(shape[1:])
                        and dst.shape[0] >= shape[0]
                    ):
                        dst_target = dst[: shape[0]]
                    else:
                        raise ValueError(
                            f"LPC dst tensor {name} shape {tuple(dst.shape)} cannot hold {tuple(shape)}"
                        )
                else:
                    dst_target = torch.empty(tuple(shape), dtype=dt, device=target_dev)
                out_tensors[name] = dst_target
                if nbytes > 0:
                    if dst_target.is_contiguous():
                        intervals.append((rel_lo, rel_lo + nbytes, dst_target.view(torch.uint8).reshape(-1), dst_target, dt, shape))
                    else:
                        idx_nc = len(intervals)
                        tmp_u8 = torch.empty((nbytes,), dtype=torch.uint8)
                        noncontig_tmp[idx_nc] = tmp_u8
                        intervals.append((rel_lo, rel_lo + nbytes, tmp_u8, dst_target, dt, shape))

            # Allocate 4 KiB-aligned bounce buffers (pinned CUDA host RAM on GPU, anonymous mmap on CPU)
            n_slots = min(n_chunks, max(2, io_threads_used * 2))
            mm_keepers: List[mmap.mmap] = []
            bufs: List[torch.Tensor] = []
            buf_ptrs: List[int] = []
            if any_cuda:
                for _ in range(n_slots):
                    b = torch.empty((chunk_bytes,), dtype=torch.uint8, pin_memory=True)
                    bufs.append(b)
                    buf_ptrs.append(int(b.data_ptr()))
            else:
                for _ in range(n_slots):
                    mm_b = mmap.mmap(-1, chunk_bytes, access=mmap.ACCESS_WRITE)
                    mm_keepers.append(mm_b)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        b = torch.frombuffer(mm_b, dtype=torch.uint8, count=chunk_bytes)
                    bufs.append(b)
                    buf_ptrs.append(int(b.data_ptr()))

            ptrs_aligned = all((p % LPC_PAGE_ALIGN) == 0 for p in buf_ptrs)
            o_direct_flag = getattr(os, "O_DIRECT", 0)
            want_direct = bool(self.cfg.use_o_direct and o_direct_flag and ptrs_aligned and (payload_start % LPC_PAGE_ALIGN) == 0)
            fd = -1
            if want_direct:
                try:
                    fd = os.open(str(slab_path), os.O_RDONLY | o_direct_flag)
                    o_direct_used = True
                except OSError:
                    fd = -1
                    o_direct_used = False
            if fd < 0:
                fd = os.open(str(slab_path), os.O_RDONLY)
                if hasattr(os, "posix_fadvise"):
                    try:
                        if hasattr(os, "POSIX_FADV_SEQUENTIAL"):
                            os.posix_fadvise(fd, payload_start, 0, os.POSIX_FADV_SEQUENTIAL)
                        if hasattr(os, "POSIX_FADV_WILLNEED"):
                            os.posix_fadvise(fd, payload_start, 0, os.POSIX_FADV_WILLNEED)
                    except OSError:
                        pass

            # Probe chunk 0 under O_DIRECT: some filesystems (e.g. tmpfs) allow open(O_DIRECT)
            # or fail on first pread with EINVAL -> transparently reopen buffered fd.
            if o_direct_used:
                probe_len = min(LPC_PAGE_ALIGN, payload_bytes)
                try:
                    _pread_into_ptr(fd, buf_ptrs[0], probe_len, payload_start, o_direct=True)
                except OSError:
                    os.close(fd)
                    fd = os.open(str(slab_path), os.O_RDONLY)
                    o_direct_used = False

            events = [torch.cuda.Event() for _ in range(n_slots)] if any_cuda else []
            sha = hashlib.sha256() if (do_sha and rec.payload_sha256) else None

            def _read_chunk(slot_idx: int, c_idx: int) -> Tuple[int, int, int, int]:
                c_rel = c_idx * chunk_bytes
                take = min(chunk_bytes, payload_bytes - c_rel)
                got = _pread_into_ptr(fd, buf_ptrs[slot_idx], take, payload_start + c_rel, o_direct=o_direct_used)
                if got != take:
                    raise ValueError(f"Unexpected EOF reading LPC slab {slab_path} at chunk {c_idx}: {got} != {take}")
                return slot_idx, c_idx, c_rel, take

            try:
                with ThreadPoolExecutor(max_workers=io_threads_used) as pool:
                    inflight: Dict[int, Any] = {}
                    next_submit = 0
                    # Prime pipeline
                    while next_submit < n_chunks and len(inflight) < n_slots:
                        s_idx = next_submit % n_slots
                        inflight[next_submit] = pool.submit(_read_chunk, s_idx, next_submit)
                        next_submit += 1

                    # Consume in strict chunk order so SHA-256 and slot recycling stay deterministic
                    iv_ptr = 0
                    n_iv = len(intervals)
                    for c_idx in range(n_chunks):
                        fut = inflight.pop(c_idx)
                        s_idx, _, c_rel, take = fut.result()
                        c_end = c_rel + take
                        buf_view = bufs[s_idx][:take]
                        if sha is not None:
                            sha.update(memoryview(buf_view.numpy()).cast("B"))
                        while iv_ptr < n_iv and intervals[iv_ptr][1] <= c_rel:
                            iv_ptr += 1
                        j = iv_ptr
                        used_cuda_copy = False
                        while j < n_iv and intervals[j][0] < c_end:
                            t_lo, t_hi, dst_u8, dst_target, _, _ = intervals[j]
                            ov_lo = max(t_lo, c_rel)
                            ov_hi = min(t_hi, c_end)
                            if ov_hi > ov_lo and dst_u8 is not None:
                                is_cu = dst_u8.device.type == "cuda"
                                dst_u8[ov_lo - t_lo : ov_hi - t_lo].copy_(
                                    buf_view[ov_lo - c_rel : ov_hi - c_rel],
                                    non_blocking=is_cu,
                                )
                                used_cuda_copy = used_cuda_copy or is_cu
                            j += 1
                        if any_cuda and used_cuda_copy:
                            events[s_idx].record()
                        # Refill slot once prior DMA on this slot finishes
                        if next_submit < n_chunks:
                            if any_cuda:
                                events[s_idx].synchronize()
                            inflight[next_submit] = pool.submit(_read_chunk, s_idx, next_submit)
                            next_submit += 1
                        buf_view = None

                for idx_nc, tmp_u8 in noncontig_tmp.items():
                    _, _, _, dst_target, dt, shape = intervals[idx_nc]
                    dst_target.copy_(tmp_u8.view(dt).reshape(tuple(shape)), non_blocking=(dst_target.device.type == "cuda"))

                if sha is not None and sha.hexdigest() != rec.payload_sha256:
                    raise ValueError(f"LPC payload checksum mismatch for {key}")
                if any_cuda:
                    torch.cuda.synchronize()
            finally:
                os.close(fd)
                buf_view = None
                bufs.clear()
                for mm_b in mm_keepers:
                    mm_b.close()
        else:
            with slab_path.open("rb") as f:
                with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    if hasattr(mmap, "MADV_SEQUENTIAL"):
                        try:
                            mm.madvise(mmap.MADV_SEQUENTIAL)
                        except OSError:
                            pass
                    if hasattr(mmap, "MADV_WILLNEED"):
                        try:
                            mm.madvise(mmap.MADV_WILLNEED)
                        except OSError:
                            pass
                    if do_sha and rec.payload_sha256:
                        got_sha = hashlib.sha256(memoryview(mm)[payload_start:]).hexdigest()
                        if got_sha != rec.payload_sha256:
                            raise ValueError(f"LPC payload checksum mismatch for {key}")
                    for spec in header["tensors"]:
                        name = str(spec["name"])
                        dt_name = str(spec["dtype"])
                        shape = [int(x) for x in spec["shape"]]
                        off = payload_start + int(spec["offset"])
                        nbytes = int(spec["nbytes"])
                        if off + nbytes > file_size:
                            raise ValueError(f"Truncated LPC slab {slab_path} for tensor {name}")
                        cpu_t = _mmap_slice_to_tensor(mm, off, nbytes, dt_name, shape)
                        if dst_tensors is not None and name in dst_tensors:
                            dst = dst_tensors[name]
                            if dst.dtype != cpu_t.dtype:
                                raise ValueError(
                                    f"LPC dst tensor {name} dtype {dst.dtype} != stored {cpu_t.dtype}"
                                )
                            if tuple(dst.shape) == tuple(cpu_t.shape):
                                dst.copy_(cpu_t, non_blocking=(dst.device.type == "cuda"))
                                out_tensors[name] = dst
                            elif (
                                dst.ndim == cpu_t.ndim
                                and tuple(dst.shape[1:]) == tuple(cpu_t.shape[1:])
                                and dst.shape[0] >= cpu_t.shape[0]
                            ):
                                dst[: cpu_t.shape[0]].copy_(cpu_t, non_blocking=(dst.device.type == "cuda"))
                                out_tensors[name] = dst[: cpu_t.shape[0]]
                            else:
                                raise ValueError(
                                    f"LPC dst tensor {name} shape {tuple(dst.shape)} cannot hold {tuple(cpu_t.shape)}"
                                )
                        else:
                            # Clone when returning CPU tensors so mmap can close safely
                            out_tensors[name] = (
                                cpu_t.to(device=device)
                                if target_dev.type != "cpu"
                                else cpu_t.clone()
                            )
                        del cpu_t
                    if any(t.device.type == "cuda" for t in out_tensors.values()):
                        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        with self._lock:
            self._step += 1
            rec.reuse_count += 1
            rec.last_access_step = self._step
            self.nvme_hits += 1
            self.total_bytes_read += file_size
            self.total_read_seconds += elapsed
            self._save_index()

        if self.cfg.ram_budget_bytes > 0:
            self._put_ram_tier(key, out_tensors, header.get("metadata", {}))

        io_stats = {
            "tier": "nvme",
            "bytes_read": float(file_size),
            "read_seconds": elapsed,
            "effective_gbps": (file_size / max(elapsed, 1e-9)) / 1e9,
            "num_tokens": float(rec.num_tokens),
            "o_direct_used": 1.0 if o_direct_used else 0.0,
            "io_threads": float(io_threads_used),
        }
        return out_tensors, dict(header.get("metadata", {})), io_stats

    def stats(self) -> Dict[str, Any]:
        return {
            "nvme_dir": str(self.root),
            "num_entries": len(self._entries),
            "stored_gib": round(self.total_stored_bytes() / (1024.0 ** 3), 4),
            "budget_gib": self.cfg.nvme_budget_gib,
            "ram_budget_gib": self.cfg.ram_budget_gib,
            "ram_stored_gib": round(self._ram_stored_bytes / (1024.0 ** 3), 4),
            "ram_entries": len(self._ram_tier),
            "ram_hits": self.ram_hits,
            "ram_misses": self.ram_misses,
            "ram_evictions": self.ram_evictions,
            "mean_ram_read_gbps": round(
                (self.total_ram_bytes_read / max(self.total_ram_read_seconds, 1e-9)) / 1e9, 3
            )
            if self.total_ram_read_seconds > 0
            else 0.0,
            "nvme_hits": self.nvme_hits,
            "nvme_misses": self.nvme_misses,
            "nvme_saves": self.nvme_saves,
            "evictions": self.evictions,
            "online_weight_updates": self.online_weight_updates,
            "mean_read_gbps": round(
                (self.total_bytes_read / max(self.total_read_seconds, 1e-9)) / 1e9, 3
            )
            if self.total_read_seconds > 0
            else 0.0,
            "mean_write_gbps": round(
                (self.total_bytes_written / max(self.total_write_seconds, 1e-9)) / 1e9, 3
            )
            if self.total_write_seconds > 0
            else 0.0,
            "weights": [round(float(x), 4) for x in self.weights.tolist()],
        }


__all__ = [
    "LPCConfig",
    "LPCEntryRecord",
    "LPCPrefixStore",
    "LPC_MAGIC",
    "LPC_PAGE_ALIGN",
    "compute_prefix_key",
    "evict_os_page_cache",
]
