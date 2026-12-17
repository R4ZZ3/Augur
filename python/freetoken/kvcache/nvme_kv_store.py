"""Opt-in Tiered Gen4 NVMe Radix KV + GDN Snapshot Store.

Spills evicted ``HybridRadixCache`` snapshots (Target QSA/MHA KV + scales + QSA
compressed index keys + GDN LinearStatePool conv/recurrent/slot states + optional
MTP draft KV) to local NVMe and restores them on demand into newly allocated GPU
pages and GDN slots via a reusable 4096-byte-aligned CUDA-pinned staging slab.

Strictly opt-in behind ``FREETOKEN_KV_NVME_DIR`` (default disabled -> zero
overhead, zero disk writes).
"""

from __future__ import annotations

import atexit
from concurrent.futures import Future, ThreadPoolExecutor, wait as _wait_futures
from contextlib import contextmanager
import ctypes
import hashlib
import json
import mmap
import os
import shutil
import sys
import threading
import time
import weakref
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from freetoken.utils import init_logger

logger = init_logger(__name__)

_MAGIC = b"AUGURNVKV1"
_ALIGN = 4096
_MIN_FREE_DISK_BYTES = 2 * (1 << 30)  # Never fill a drive below 2 GiB free
_CHECKSUM_CHUNK_BYTES = 16 * (1 << 20)  # Fixed 16 MiB chunks -> thread-count-independent digest
_DEFAULT_CHECKSUM_WORKERS = min(8, max(2, (os.cpu_count() or 4) // 2))

try:
    import xxhash as _XXHASH  # type: ignore[import-not-found]
    if not hasattr(_XXHASH, "xxh3_64"):
        _XXHASH = None
except Exception:  # noqa: BLE001 -- optional accelerator
    _XXHASH = None


def _default_checksum_alg() -> str:
    return "xxh3_64" if _XXHASH is not None else "crc32_chunked16m"


def _compute_payload_checksum(
    buf: mmap.mmap,
    offset: int,
    length: int,
    *,
    alg: str,
    executor: Optional[ThreadPoolExecutor] = None,
) -> str:
    """Compute a deterministic integrity digest over ``buf[offset : offset + length]``.

    Supports:
      - ``xxh3_64``: optional native xxHash3-64 when ``xxhash`` is installed.
      - ``crc32_chunked16m``: zero-dependency parallel ``zlib.crc32`` over fixed
        16 MiB chunks combined with a root CRC32 (identical across thread counts).
      - ``crc32_v1``: legacy single-stream ``zlib.crc32`` for backward compatibility.
    """
    mv = memoryview(buf)[offset : offset + length]
    try:
        if alg == "xxh3_64":
            if _XXHASH is None:
                raise RuntimeError("xxhash package is required to verify xxh3_64 snapshots")
            return str(_XXHASH.xxh3_64(mv).hexdigest())
        if alg == "crc32_chunked16m":
            if length == 0:
                return f"{zlib.crc32(b'') & 0xFFFFFFFF:08x}"
            chunks = [
                mv[i : min(i + _CHECKSUM_CHUNK_BYTES, length)]
                for i in range(0, length, _CHECKSUM_CHUNK_BYTES)
            ]
            futs: List[Future] = []
            try:
                if len(chunks) == 1 or executor is None:
                    vals = [zlib.crc32(c) & 0xFFFFFFFF for c in chunks]
                else:
                    for c in chunks:
                        futs.append(executor.submit(zlib.crc32, c))
                    vals = [f.result() & 0xFFFFFFFF for f in futs]
            finally:
                if futs:
                    _wait_futures(futs)
                for c in chunks:
                    c.release()
            root = zlib.crc32(b"".join(v.to_bytes(4, "little") for v in vals)) & 0xFFFFFFFF
            return f"{root:08x}"
        if alg == "crc32_v1":
            return f"{zlib.crc32(mv) & 0xFFFFFFFF:08x}"
        raise ValueError(f"Unsupported NVMe KV checksum algorithm: {alg!r}")
    finally:
        mv.release()

_DTYPE_MAP: dict[str, torch.dtype] = {
    "torch.uint8": torch.uint8,
    "torch.int8": torch.int8,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
}
if hasattr(torch, "float8_e4m3fn"):
    _DTYPE_MAP["torch.float8_e4m3fn"] = torch.float8_e4m3fn


def _align_up(n: int, align: int = _ALIGN) -> int:
    return (n + align - 1) & ~(align - 1)


def _path_exists_safe(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _tensor_spec_signature(ten: torch.Tensor | None, drop_dims: tuple[int, ...] = ()) -> Any:
    if ten is None:
        return None
    shape = [s for idx, s in enumerate(ten.shape) if idx not in drop_dims]
    return {"shape": shape, "dtype": str(ten.dtype)}


def _qsa_pool_signature(pool: Any) -> dict[str, Any] | None:
    if pool is None:
        return None
    return {
        "cls": type(pool).__name__,
        "kv_format": getattr(getattr(pool, "kv_format", None), "name", None),
        "kv": _tensor_spec_signature(getattr(pool, "_kv_buffer", None), drop_dims=(2,)),
        "scale": _tensor_spec_signature(getattr(pool, "_scale_buffer", None), drop_dims=(2,)),
        "cmp_k": _tensor_spec_signature(getattr(pool, "_cmp_k_buffer", None), drop_dims=(1,)),
        "index_ratio": getattr(pool, "_index_ratio", None),
        "index_fp8": getattr(pool, "_index_fp8", None),
        "rope": _tensor_spec_signature(getattr(pool, "_rope_positions", None), drop_dims=(0,)),
    }


def compute_nvme_schema_hash(
    *,
    model_id: str,
    page_size: int,
    radix_lookahead: bool,
    kv_cache: Any,
    linear_state_pool: Any,
    mtp_kv_cache: Any = None,
) -> str:
    """Compute a strict fingerprint of model + KV/GDN/MTP tensor layouts so stale or
    incompatible snapshots on disk can never be restored."""
    slot_sigs = {}
    if linear_state_pool is not None:
        for name, ten in sorted(getattr(linear_state_pool, "slot_states", {}).items()):
            slot_sigs[name] = _tensor_spec_signature(ten, drop_dims=(1,))
    desc = {
        "version": 1,
        "model_id": str(model_id),
        "page_size": int(page_size),
        "radix_lookahead": bool(radix_lookahead),
        "target_kv": _qsa_pool_signature(kv_cache),
        "gdn_conv": _tensor_spec_signature(getattr(linear_state_pool, "conv_states", None), drop_dims=(1,)),
        "gdn_rec": _tensor_spec_signature(getattr(linear_state_pool, "recurrent_states", None), drop_dims=(1,)),
        "gdn_slots": slot_sigs,
        "mtp_kv": _qsa_pool_signature(mtp_kv_cache),
    }
    raw = json.dumps(desc, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


class _PinnedStagingSlab:
    """Reusable 4096-byte-aligned host staging buffer registered once with CUDA.

    Combines direct unbuffered NVMe I/O (FILE_FLAG_NO_BUFFERING on Windows) with
    fast PCIe DMA H2D/D2H transfers without paying per-restore cudaHostAlloc /
    pin_memory() page-locking costs.
    """

    def __init__(self, initial_bytes: int = 0, *, pin_cuda: bool = True) -> None:
        self._buf: mmap.mmap | None = None
        self._addr: int = 0
        self._cap: int = 0
        self._pinned: bool = False
        self._pin_cuda: bool = pin_cuda
        self._tensor_u8: torch.Tensor | None = None
        if initial_bytes > 0:
            self.ensure(initial_bytes)

    @property
    def addr(self) -> int:
        return self._addr

    @property
    def capacity(self) -> int:
        return self._cap

    @property
    def is_pinned(self) -> bool:
        return self._pinned

    def u8_view(self, nbytes: int) -> torch.Tensor:
        self.ensure(nbytes)
        assert self._tensor_u8 is not None
        return self._tensor_u8[:nbytes]

    def ensure(self, required_bytes: int) -> None:
        need = _align_up(max(required_bytes, _ALIGN), _ALIGN)
        if need <= self._cap and self._buf is not None:
            return
        # Round growth to 32 MiB increments to avoid frequent re-registrations.
        grow_step = 32 * (1 << 20)
        new_cap = _align_up(max(need, grow_step), grow_step) if need > grow_step else need
        self.close()
        buf = mmap.mmap(-1, new_cap)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        # Materialize pages once before cudaHostRegister so page locking is clean.
        ctypes.memset(addr, 0, new_cap)
        pinned = False
        if self._pin_cuda and torch.cuda.is_available():
            try:
                from freetoken.kernel.pinned import host_register

                host_register(addr, new_cap)
                pinned = True
            except Exception as exc:  # noqa: BLE001 -- degrade gracefully to pageable aligned mmap
                logger.warning(f"NVMe KV staging slab cudaHostRegister failed ({exc}); using pageable mmap")
        self._buf = buf
        self._addr = addr
        self._cap = new_cap
        self._pinned = pinned
        # Construct outside inference_mode so the staging tensor is never tagged as an
        # inference tensor when first allocated inside Scheduler.run_forever().
        with torch.inference_mode(False):
            self._tensor_u8 = torch.frombuffer(buf, dtype=torch.uint8, count=new_cap)

    def close(self) -> None:
        self._tensor_u8 = None
        if self._pinned and self._addr:
            try:
                from freetoken.kernel.pinned import host_unregister

                host_unregister(self._addr)
            except Exception:  # noqa: BLE001
                pass
        self._pinned = False
        self._addr = 0
        self._cap = 0
        if self._buf is not None:
            try:
                self._buf.close()
            except Exception:  # noqa: BLE001
                pass
            self._buf = None

    def __del__(self) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Platform unbuffered aligned file I/O (Windows FILE_FLAG_NO_BUFFERING + POSIX fallback)
# --------------------------------------------------------------------------- #

def _write_aligned_file(path: Path, slab: _PinnedStagingSlab, nbytes_aligned: int) -> bool:
    """Write ``nbytes_aligned`` bytes from ``slab`` to ``path``. Returns True if unbuffered I/O was used."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    if sys.platform == "win32" and (slab.addr % _ALIGN == 0) and (nbytes_aligned % _ALIGN == 0):
        try:
            _win32_write_unbuffered(tmp_path, slab.addr, nbytes_aligned)
            os.replace(tmp_path, path)
            return True
        except OSError as exc:
            logger.debug(f"Win32 unbuffered write fallback for {path}: {exc}")
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    view = memoryview(slab._buf)[:nbytes_aligned]  # type: ignore[arg-type]
    try:
        with tmp_path.open("wb") as f:
            f.write(view)
            f.flush()
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    finally:
        view.release()
    return False


def _read_aligned_file(path: Path, slab: _PinnedStagingSlab, nbytes_aligned: int) -> bool:
    """Read ``nbytes_aligned`` bytes from ``path`` into ``slab``. Returns True if unbuffered I/O was used."""
    if sys.platform == "win32" and (slab.addr % _ALIGN == 0) and (nbytes_aligned % _ALIGN == 0):
        try:
            _win32_read_unbuffered(path, slab.addr, nbytes_aligned)
            return True
        except OSError as exc:
            logger.debug(f"Win32 unbuffered read fallback for {path}: {exc}")
    view = memoryview(slab._buf)[:nbytes_aligned]  # type: ignore[arg-type]
    try:
        with path.open("rb") as f:
            n = f.readinto(view)
            if n != nbytes_aligned:
                raise OSError(f"Short read from {path}: expected {nbytes_aligned}, got {n}")
    finally:
        view.release()
    return False


def _win32_write_unbuffered(path: Path, src_ptr: int, nbytes_aligned: int) -> None:
    import ctypes.wintypes as wt

    GENERIC_WRITE = 0x40000000
    CREATE_ALWAYS = 2
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_WRITE_THROUGH = 0x80000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wt.HANDLE
    h = k32.CreateFileW(
        str(path),
        GENERIC_WRITE,
        0,
        None,
        CREATE_ALWAYS,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH,
        None,
    )
    if h == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateFileW write failed: err={ctypes.GetLastError()}")
    try:
        written = wt.DWORD(0)
        chunk = 64 * 1024 * 1024
        off = 0
        while off < nbytes_aligned:
            sz = min(chunk, nbytes_aligned - off)
            ok = k32.WriteFile(h, ctypes.c_void_p(src_ptr + off), sz, ctypes.byref(written), None)
            if not ok or written.value != sz:
                raise OSError(f"WriteFile failed at off={off}: err={ctypes.GetLastError()}")
            off += sz
        k32.FlushFileBuffers(h)
    finally:
        k32.CloseHandle(h)


def _win32_read_unbuffered(path: Path, dst_ptr: int, nbytes_aligned: int) -> None:
    import ctypes.wintypes as wt

    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_SEQUENTIAL_SCAN = 0x08000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wt.HANDLE
    h = k32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_READ,
        None,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
        None,
    )
    if h == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateFileW read failed: err={ctypes.GetLastError()}")
    try:
        nread = wt.DWORD(0)
        chunk = 64 * 1024 * 1024
        off = 0
        while off < nbytes_aligned:
            sz = min(chunk, nbytes_aligned - off)
            ok = k32.ReadFile(h, ctypes.c_void_p(dst_ptr + off), sz, ctypes.byref(nread), None)
            if not ok or nread.value != sz:
                raise OSError(f"ReadFile failed at off={off}: err={ctypes.GetLastError()}")
            off += sz
    finally:
        k32.CloseHandle(h)


# --------------------------------------------------------------------------- #
# Snapshot Entry + NvmeKvStore
# --------------------------------------------------------------------------- #

@dataclass
class NvmeSnapshotEntry:
    key_digest: str
    prefix_len: int
    num_pages: int
    keys_cpu: torch.Tensor
    path: Path
    file_bytes: int
    payload_bytes: int
    payload_crc32: int
    manifest: List[Dict[str, Any]]
    schema_hash: str
    last_access: float
    checksum_alg: str = "crc32_chunked16m"
    payload_checksum: str = ""


def _hash_keys(keys_cpu: torch.Tensor) -> str:
    arr = keys_cpu.contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _collect_pool_slices(
    pool: Any,
    page_ids: torch.Tensor,
    kv_indices: torch.Tensor,
    prefix: str,
) -> List[Tuple[str, torch.Tensor]]:
    items: List[Tuple[str, torch.Tensor]] = []
    # _kv_buffer: [2, L, num_pages, page_size, kv_heads, elem_dim]
    items.append((f"{prefix}.kv_buffer", pool._kv_buffer[:, :, page_ids].contiguous()))
    if getattr(pool, "_scale_buffer", None) is not None:
        items.append((f"{prefix}.scale_buffer", pool._scale_buffer[:, :, kv_indices].contiguous()))
    if getattr(pool, "_cmp_k_buffer", None) is not None:
        ratio = int(pool._index_ratio)
        cmp_ids = (kv_indices[::ratio] // ratio).to(dtype=torch.long)
        items.append((f"{prefix}.cmp_k_buffer", pool._cmp_k_buffer[:, cmp_ids].contiguous()))
    if getattr(pool, "_rope_positions", None) is not None:
        items.append((f"{prefix}.rope_positions", pool._rope_positions[kv_indices].contiguous()))
    return items


def _restore_pool_slices(
    pool: Any,
    page_ids: torch.Tensor,
    kv_indices: torch.Tensor,
    prefix: str,
    restored: Dict[str, torch.Tensor],
) -> None:
    pool._kv_buffer[:, :, page_ids] = restored[f"{prefix}.kv_buffer"]
    if getattr(pool, "_scale_buffer", None) is not None:
        pool._scale_buffer[:, :, kv_indices] = restored[f"{prefix}.scale_buffer"]
    if getattr(pool, "_cmp_k_buffer", None) is not None:
        ratio = int(pool._index_ratio)
        cmp_ids = (kv_indices[::ratio] // ratio).to(dtype=torch.long)
        pool._cmp_k_buffer[:, cmp_ids] = restored[f"{prefix}.cmp_k_buffer"]
    if getattr(pool, "_rope_positions", None) is not None:
        pool._rope_positions[kv_indices] = restored[f"{prefix}.rope_positions"]


class NvmeKvStore:
    """Content-addressed Gen4 NVMe Tier-2 store for HybridRadixCache snapshots.

    Thread/stream safety:
      - Synchronizes CUDA before D2H save and after H2D restore so async engine
        kernels never race with spilled/restored pages or GDN slots.
      - Uses two reusable 4096-byte-aligned CUDA-pinned staging slabs:
        ``_write_slab`` for foreground D2H + background async checksum/NVMe write,
        and ``_read_slab`` for NVMe read + parallel checksum verify + H2D restore,
        so a ping-pong restore never stalls on an unrelated in-flight spill.
      - Strictly joins/cancels any in-flight spill on ``flush()``, matching
        ``lookup()`` / ``restore_snapshot()``, back-to-back ``save_snapshot()``,
        ``clear()``, ``release_pools()``, ``rebind_pools()``, and ``close()``.
      - Enforces strict ``max_bytes`` LRU eviction and a 2 GiB free-disk floor.
      - Validates exact ``schema_hash``, ``torch.equal(keys)``, header metadata,
        and full payload integrity checksum before touching any GPU pool; any
        I/O or corruption error degrades cleanly to a cache miss.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        kv_cache: Any,
        linear_state_pool: Any,
        page_size: int,
        device: torch.device,
        schema_hash: str,
        mtp_kv_cache: Any = None,
        max_bytes: int = 16 * (1 << 30),
        min_tokens: int = 1024,
        pin_cuda: bool = True,
        cleanup_on_exit: bool = True,
        async_spill: bool = True,
        checksum_alg: Optional[str] = None,
        checksum_workers: int = _DEFAULT_CHECKSUM_WORKERS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.kv_cache = kv_cache
        self.linear_state_pool = linear_state_pool
        self.mtp_kv_cache = mtp_kv_cache
        self.page_size = int(page_size)
        self.device = device
        self.schema_hash = schema_hash
        self.max_bytes = max(64 * (1 << 20), int(max_bytes))
        self.min_tokens = max(self.page_size, int(min_tokens))
        self._cleanup_on_exit = cleanup_on_exit
        self._async_spill = bool(async_spill)
        self._checksum_alg = checksum_alg or _default_checksum_alg()
        if self._checksum_alg == "xxh3_64" and _XXHASH is None:
            raise ValueError("checksum_alg='xxh3_64' requested but xxhash is not installed")
        if self._checksum_alg not in ("xxh3_64", "crc32_chunked16m", "crc32_v1"):
            raise ValueError(f"Unsupported checksum_alg: {self._checksum_alg!r}")
        self._checksum_workers = max(1, int(checksum_workers))

        self._fg_lock = threading.RLock()  # Serializes foreground save/restore/lifecycle; worker never acquires
        self._lock = threading.RLock()
        self._write_slab = _PinnedStagingSlab(pin_cuda=pin_cuda)
        self._read_slab = _PinnedStagingSlab(pin_cuda=pin_cuda)
        # prefix_len -> {key_digest -> NvmeSnapshotEntry}
        self._by_len: Dict[int, Dict[str, NvmeSnapshotEntry]] = {}
        self._by_digest: Dict[str, NvmeSnapshotEntry] = {}
        self._pinned_digests: set[str] = set()
        self._used_bytes: int = 0
        self._unreclaimed_paths: Dict[Path, int] = {}
        self._unreclaimed_bytes: int = 0
        self._clear_gen: int = 0
        self._closed: bool = False

        # Single-slot bounded in-flight async spill state (guarded by self._lock)
        self._pending_future: Optional[Future] = None
        self._pending_digest: Optional[str] = None
        self._pending_prefix_len: int = 0
        self._pending_bytes: int = 0
        self._pending_path: Optional[Path] = None
        self._pending_keys_cpu: Optional[torch.Tensor] = None

        self._io_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="nvme-kv-io")
            if self._async_spill
            else None
        )
        self._crc_executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=self._checksum_workers, thread_name_prefix="nvme-kv-crc")
            if self._checksum_alg == "crc32_chunked16m" and self._checksum_workers > 1
            else None
        )

        # Observability counters
        self.saves: int = 0
        self.saves_submitted: int = 0
        self.restores: int = 0
        self.evictions: int = 0
        self.errors: int = 0
        self.total_save_ms: float = 0.0
        self.total_save_foreground_ms: float = 0.0
        self.total_restore_ms: float = 0.0
        self.last_save_d2h_ms: float = 0.0
        self.last_save_foreground_ms: float = 0.0
        self.last_save_checksum_ms: float = 0.0
        self.last_save_write_ms: float = 0.0
        self.last_save_async_ms: float = 0.0
        self.last_restore_read_ms: float = 0.0
        self.last_restore_verify_ms: float = 0.0
        self.last_restore_h2d_ms: float = 0.0
        self.last_write_unbuffered: bool = False
        self.last_read_unbuffered: bool = False
        self._pid: int = os.getpid()
        self._atexit_cb: Optional[Callable[[], None]] = None

        if cleanup_on_exit:
            ref = weakref.ref(self)

            def _cleanup_ref() -> None:
                obj = ref()
                if obj is not None:
                    obj.close()

            self._atexit_cb = _cleanup_ref
            atexit.register(_cleanup_ref)

    @property
    def _slab(self) -> _PinnedStagingSlab:
        """Backward-compatible alias for the write staging slab."""
        return self._write_slab

    @property
    def checksum_alg(self) -> str:
        return self._checksum_alg

    @property
    def async_spill(self) -> bool:
        return self._async_spill

    @property
    def has_pending_spill(self) -> bool:
        with self._lock:
            return self._pending_future is not None

    def flush(self) -> None:
        """Wait for any in-flight background NVMe spill to finish writing and commit."""
        while True:
            with self._lock:
                fut = self._pending_future
            if fut is None:
                return
            try:
                fut.result()
            except Exception:  # noqa: BLE001 -- worker already logged & accounted for errors
                pass

    def release_pools(self) -> None:
        """Join/cancel pending spills, clear NVMe entries, and drop GPU pool refs before resize."""
        with self._fg_lock:
            self.clear()
            self.kv_cache = None
            self.linear_state_pool = None
            self.mtp_kv_cache = None

    def rebind_pools(
        self,
        *,
        kv_cache: Any,
        linear_state_pool: Any,
        mtp_kv_cache: Any = None,
    ) -> None:
        """Rebind pool references after a runtime cache rebuild (which recreates MTP draft KV)."""
        with self._fg_lock:
            self.clear()
            self.kv_cache = kv_cache
            self.linear_state_pool = linear_state_pool
            self.mtp_kv_cache = mtp_kv_cache

    @classmethod
    def from_env(
        cls,
        *,
        model_id: str,
        kv_cache: Any,
        linear_state_pool: Any,
        page_size: int,
        device: torch.device,
        radix_lookahead: bool,
        mtp_kv_cache: Any = None,
        tp_size: int = 1,
    ) -> Optional["NvmeKvStore"]:
        raw_dir = os.environ.get("FREETOKEN_KV_NVME_DIR", "").strip()
        if not raw_dir:
            return None
        if tp_size > 1:
            logger.warning("FREETOKEN_KV_NVME_DIR ignored for tp_size=%d > 1 (single-rank only)", tp_size)
            return None
        if kv_cache is None or linear_state_pool is None:
            logger.warning("FREETOKEN_KV_NVME_DIR ignored: requires hybrid KV + LinearStatePool")
            return None
        if not hasattr(kv_cache, "_kv_buffer"):
            logger.warning("FREETOKEN_KV_NVME_DIR ignored: unsupported KV cache pool %s", type(kv_cache).__name__)
            return None
        max_gb = float(os.environ.get("FREETOKEN_KV_NVME_MAX_GB", "16.0") or "16.0")
        min_tokens = int(os.environ.get("FREETOKEN_KV_NVME_MIN_TOKENS", "1024") or "1024")
        async_raw = os.environ.get("FREETOKEN_KV_NVME_ASYNC_SPILL", "1").strip().lower()
        async_spill = async_raw not in ("0", "false", "no", "off")
        schema = compute_nvme_schema_hash(
            model_id=model_id,
            page_size=page_size,
            radix_lookahead=radix_lookahead,
            kv_cache=kv_cache,
            linear_state_pool=linear_state_pool,
            mtp_kv_cache=mtp_kv_cache,
        )
        store = cls(
            raw_dir,
            kv_cache=kv_cache,
            linear_state_pool=linear_state_pool,
            page_size=page_size,
            device=device,
            schema_hash=schema,
            mtp_kv_cache=mtp_kv_cache,
            max_bytes=int(max_gb * (1 << 30)),
            min_tokens=min_tokens,
            async_spill=async_spill,
        )
        logger.info_rank0(
            f"Tiered NVMe Radix KV+GDN cache enabled: dir={store.cache_dir} "
            f"max={max_gb:.1f} GiB min_tokens={store.min_tokens} schema={schema[:12]} "
            f"mtp_kv={'yes' if mtp_kv_cache is not None else 'no'} "
            f"async_spill={store.async_spill} checksum={store.checksum_alg}"
        )
        return store

    @property
    def num_entries(self) -> int:
        with self._lock:
            return len(self._by_digest)

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes + self._unreclaimed_bytes

    def _free_space_ok(self, needed_bytes: int) -> bool:
        try:
            usage = shutil.disk_usage(self.cache_dir)
            return usage.free >= needed_bytes + _MIN_FREE_DISK_BYTES
        except OSError:
            return True

    @contextmanager
    def pin_entry(self, key_digest: str):
        """Protect an entry from LRU eviction while it is being restored."""
        with self._lock:
            self._pinned_digests.add(key_digest)
        try:
            yield
        finally:
            with self._lock:
                self._pinned_digests.discard(key_digest)

    def _evict_lru_to_fit(self, needed_bytes: int) -> bool:
        with self._lock:
            while self._used_bytes + self._unreclaimed_bytes + self._pending_bytes + needed_bytes > self.max_bytes:
                cands = [e for e in self._by_digest.values() if e.key_digest not in self._pinned_digests]
                if not cands:
                    return False
                oldest = min(cands, key=lambda e: e.last_access)
                self._remove_entry(oldest)
                self.evictions += 1
            return True

    def _unlink_or_track(self, path: Path, fallback_bytes: int) -> bool:
        """Unlink ``path`` and release any orphan charge; if unlink fails and the file is not
        confirmed absent, retain its byte count in ``_unreclaimed_paths`` so disk budget stays exact."""
        try:
            path.unlink(missing_ok=True)
            with self._lock:
                if path in self._unreclaimed_paths:
                    self._unreclaimed_paths.pop(path, None)
                    self._unreclaimed_bytes = sum(self._unreclaimed_paths.values())
            return True
        except OSError as exc:
            try:
                actual_sz = int(path.stat().st_size)
            except FileNotFoundError:
                with self._lock:
                    if path in self._unreclaimed_paths:
                        self._unreclaimed_paths.pop(path, None)
                        self._unreclaimed_bytes = sum(self._unreclaimed_paths.values())
                return True
            except OSError:
                actual_sz = 0
            logger.warning(f"Failed to unlink NVMe KV file {path}: {exc}")
            with self._lock:
                prev_sz = self._unreclaimed_paths.get(path, 0)
                if actual_sz > 0:
                    tracked_sz = actual_sz
                else:
                    tracked_sz = max(prev_sz, max(0, int(fallback_bytes)))
                self._unreclaimed_paths[path] = tracked_sz
                self._unreclaimed_bytes = sum(self._unreclaimed_paths.values())
            return False

    def _remove_entry(self, entry: NvmeSnapshotEntry) -> None:
        with self._lock:
            removed = self._by_digest.pop(entry.key_digest, None)
            bucket = self._by_len.get(entry.prefix_len)
            if bucket is not None:
                bucket.pop(entry.key_digest, None)
                if not bucket:
                    self._by_len.pop(entry.prefix_len, None)
            if removed is not None:
                self._used_bytes = max(0, self._used_bytes - removed.file_bytes)
        self._unlink_or_track(entry.path, entry.file_bytes)

    def _clear_pending_state_locked(self) -> None:
        self._pending_future = None
        self._pending_digest = None
        self._pending_prefix_len = 0
        self._pending_bytes = 0
        self._pending_path = None
        self._pending_keys_cpu = None

    def _finish_spill_job(
        self,
        *,
        save_gen: int,
        digest: str,
        prefix_len: int,
        num_pages: int,
        keys_cpu: torch.Tensor,
        snap_path: Path,
        manifest: List[Dict[str, Any]],
        payload_bytes: int,
        total_aligned: int,
        d2h_ms: float,
        fg_ms: float,
    ) -> bool:
        """Compute payload checksum, write 4K header, and flush aligned slab to NVMe."""
        t_bg0 = time.perf_counter()
        tmp_path = snap_path.with_suffix(snap_path.suffix + ".tmp")
        try:
            with self._lock:
                if self._closed or self._clear_gen != save_gen:
                    return False

            buf = self._write_slab._buf
            if buf is None:
                raise RuntimeError("NVMe KV write slab closed before background spill finished")

            t_c0 = time.perf_counter()
            payload_checksum = _compute_payload_checksum(
                buf,
                _ALIGN,
                payload_bytes,
                alg=self._checksum_alg,
                executor=self._crc_executor,
            )
            checksum_ms = (time.perf_counter() - t_c0) * 1000.0
            payload_crc32 = int(payload_checksum[-8:], 16) & 0xFFFFFFFF

            header = json.dumps(
                {
                    "schema_hash": self.schema_hash,
                    "key_digest": digest,
                    "prefix_len": prefix_len,
                    "num_pages": num_pages,
                    "payload_bytes": payload_bytes,
                    "checksum_alg": self._checksum_alg,
                    "payload_checksum": payload_checksum,
                    "payload_crc32": payload_crc32,
                    "manifest": manifest,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            hdr_blob = _MAGIC + len(header).to_bytes(4, "little") + header
            if len(hdr_blob) > _ALIGN:
                raise ValueError(f"NVMe KV header too large ({len(hdr_blob)} > {_ALIGN})")
            # Write directly to mmap bytes (never touches torch tensor / InferenceMode on worker thread).
            buf[: len(hdr_blob)] = hdr_blob

            with self._lock:
                if self._closed or self._clear_gen != save_gen:
                    return False

            t_w0 = time.perf_counter()
            unbuf = _write_aligned_file(snap_path, self._write_slab, total_aligned)
            write_ms = (time.perf_counter() - t_w0) * 1000.0
            bg_ms = (time.perf_counter() - t_bg0) * 1000.0

            with self._lock:
                if self._closed or self._clear_gen != save_gen:
                    cancelled = True
                else:
                    cancelled = False
                    # os.replace atomically moved tmp_path -> snap_path; retire any stale
                    # unreclaimed charge for either path before accounting for the new entry.
                    self._unreclaimed_paths.pop(snap_path, None)
                    self._unreclaimed_paths.pop(tmp_path, None)
                    self._unreclaimed_bytes = sum(self._unreclaimed_paths.values())
                    entry = NvmeSnapshotEntry(
                        key_digest=digest,
                        prefix_len=prefix_len,
                        num_pages=num_pages,
                        keys_cpu=keys_cpu,
                        path=snap_path,
                        file_bytes=total_aligned,
                        payload_bytes=payload_bytes,
                        payload_crc32=payload_crc32,
                        manifest=manifest,
                        schema_hash=self.schema_hash,
                        last_access=time.monotonic(),
                        checksum_alg=self._checksum_alg,
                        payload_checksum=payload_checksum,
                    )
                    prev = self._by_digest.get(digest)
                    if prev is not None:
                        self._used_bytes = max(0, self._used_bytes - prev.file_bytes)
                    self._by_digest[digest] = entry
                    self._by_len.setdefault(prefix_len, {})[digest] = entry
                    self._used_bytes += total_aligned
                    self.saves += 1
                    self.total_save_ms += fg_ms + bg_ms
                    self.last_save_checksum_ms = checksum_ms
                    self.last_save_write_ms = write_ms
                    self.last_save_async_ms = bg_ms
                    self.last_write_unbuffered = unbuf
            if cancelled:
                self._unlink_or_track(snap_path, total_aligned)
                self._unlink_or_track(tmp_path, total_aligned)
                return False

            logger.info_rank0(
                f"NVMe KV spill: {prefix_len} tok ({total_aligned / (1 << 20):.1f} MiB) "
                f"fg={fg_ms:.1f} ms (d2h {d2h_ms:.1f} ms) bg={bg_ms:.1f} ms "
                f"(chk {checksum_ms:.1f} ms [{self._checksum_alg}], write {write_ms:.1f} ms, "
                f"pinned={self._write_slab.is_pinned}, unbuffered={unbuf}, async={self._async_spill})"
            )
            return True
        except Exception as exc:  # noqa: BLE001 -- never crash eviction/worker on NVMe errors
            self._unlink_or_track(tmp_path, total_aligned)
            with self._lock:
                is_live_entry = any(e.path == snap_path for e in self._by_digest.values())
            if not is_live_entry:
                self._unlink_or_track(snap_path, total_aligned)
            with self._lock:
                self.errors += 1
            logger.warning(f"NVMe KV spill write failed for prefix_len={prefix_len}: {exc}")
            return False
        finally:
            with self._lock:
                if self._pending_digest == digest:
                    self._clear_pending_state_locked()

    def save_snapshot(self, keys: torch.Tensor, kv_indices: torch.Tensor, mamba_slot: int) -> bool:
        """Spill a live HybridRadixCache snapshot from GPU to NVMe before its GPU slots are freed.

        D2H into the pinned write slab is synchronous so GPU pages & GDN slots are
        safe to free immediately on return; checksum + NVMe write execute on a bounded
        single-worker background thread when ``async_spill=True``.
        """
        with self._fg_lock:
            return self._save_snapshot_locked(keys, kv_indices, mamba_slot)

    def _save_snapshot_locked(self, keys: torch.Tensor, kv_indices: torch.Tensor, mamba_slot: int) -> bool:
        t_start = time.perf_counter()
        if self._closed or self.kv_cache is None or self.linear_state_pool is None:
            return False
        prefix_len = int(keys.numel())
        if prefix_len < self.min_tokens or (prefix_len % self.page_size) != 0:
            return False
        if int(kv_indices.numel()) != prefix_len:
            return False
        keys_cpu = keys.detach().to("cpu").contiguous()
        digest = _hash_keys(keys_cpu)

        with self._lock:
            existing = self._by_digest.get(digest)
            if existing is not None and _path_exists_safe(existing.path):
                existing.last_access = time.monotonic()
                return True
            need_join = self._pending_future is not None

        # Serialize access to _write_slab: join any prior in-flight spill first!
        if need_join:
            self.flush()

        with self._lock:
            if self._closed or self.kv_cache is None or self.linear_state_pool is None:
                return False
            existing = self._by_digest.get(digest)
            if existing is not None and _path_exists_safe(existing.path):
                existing.last_access = time.monotonic()
                return True

        try:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

            kv_dev = kv_indices.to(self.device, dtype=torch.long)
            page_ids = kv_dev[:: self.page_size] // self.page_size
            num_pages = int(page_ids.numel())

            # Pre-compute tensor descriptors without holding all GPU copies simultaneously
            specs: List[Tuple[str, Callable[[], torch.Tensor]]] = []
            specs.append(("target.kv_buffer", lambda: self.kv_cache._kv_buffer[:, :, page_ids].contiguous()))
            if getattr(self.kv_cache, "_scale_buffer", None) is not None:
                specs.append(("target.scale_buffer", lambda: self.kv_cache._scale_buffer[:, :, kv_dev].contiguous()))
            if getattr(self.kv_cache, "_cmp_k_buffer", None) is not None:
                _tr = int(self.kv_cache._index_ratio)
                _t_cmp = (kv_dev[:: _tr] // _tr).to(dtype=torch.long)
                specs.append(("target.cmp_k_buffer", lambda c=_t_cmp: self.kv_cache._cmp_k_buffer[:, c].contiguous()))
            if getattr(self.kv_cache, "_rope_positions", None) is not None:
                specs.append(("target.rope_positions", lambda: self.kv_cache._rope_positions[kv_dev].contiguous()))

            lsp = self.linear_state_pool
            specs.append(("gdn.conv_states", lambda: lsp.conv_states[:, mamba_slot].contiguous()))
            specs.append(("gdn.recurrent_states", lambda: lsp.recurrent_states[:, mamba_slot].contiguous()))
            for sname, stensor in sorted(lsp.slot_states.items()):
                specs.append((f"gdn.slot.{sname}", lambda st=stensor: st[:, mamba_slot].contiguous()))

            if self.mtp_kv_cache is not None:
                specs.append(("mtp.kv_buffer", lambda: self.mtp_kv_cache._kv_buffer[:, :, page_ids].contiguous()))
                if getattr(self.mtp_kv_cache, "_scale_buffer", None) is not None:
                    specs.append(("mtp.scale_buffer", lambda: self.mtp_kv_cache._scale_buffer[:, :, kv_dev].contiguous()))
                if getattr(self.mtp_kv_cache, "_cmp_k_buffer", None) is not None:
                    _mr = int(self.mtp_kv_cache._index_ratio)
                    _m_cmp = (kv_dev[:: _mr] // _mr).to(dtype=torch.long)
                    specs.append(("mtp.cmp_k_buffer", lambda c=_m_cmp: self.mtp_kv_cache._cmp_k_buffer[:, c].contiguous()))
                if getattr(self.mtp_kv_cache, "_rope_positions", None) is not None:
                    specs.append(("mtp.rope_positions", lambda: self.mtp_kv_cache._rope_positions[kv_dev].contiguous()))

            # First pass: compute exact manifest layout & aligned file size with zero extra GPU alloc
            manifest: List[Dict[str, Any]] = []
            payload_bytes = 0
            shape_dtypes = self._expected_shapes_and_dtypes(num_pages, prefix_len)
            for name, _ in specs:
                shape, dt = shape_dtypes[name]
                payload_bytes = _align_up(payload_bytes, 16)
                el_sz = torch.empty((), dtype=dt).element_size()
                nb = 1
                for dim in shape:
                    nb *= dim
                nb *= el_sz
                manifest.append({
                    "name": name,
                    "shape": list(shape),
                    "dtype": str(dt),
                    "nbytes": nb,
                    "offset": _ALIGN + payload_bytes,
                })
                payload_bytes += nb

            total_aligned = _ALIGN + _align_up(payload_bytes, _ALIGN)
            if total_aligned > self.max_bytes:
                logger.warning(
                    "NVMe KV snapshot (%d MiB) exceeds FREETOKEN_KV_NVME_MAX_GB cap; skipping spill",
                    total_aligned // (1 << 20),
                )
                return False

            if not self._evict_lru_to_fit(total_aligned):
                with self._lock:
                    n_pinned = len(self._pinned_digests)
                    unrec_mib = self._unreclaimed_bytes / (1 << 20)
                logger.warning(
                    "NVMe KV spill skipped: cannot reclaim enough budget under FREETOKEN_KV_NVME_MAX_GB "
                    "(pinned=%d, unreclaimed=%.1f MiB)",
                    n_pinned,
                    unrec_mib,
                )
                return False
            if not self._free_space_ok(total_aligned):
                logger.warning("NVMe KV spill skipped: less than 2 GiB free disk space on %s", self.cache_dir)
                return False

            u8 = self._write_slab.u8_view(total_aligned)
            # Zero header, inter-tensor alignment gaps, and trailing tail padding so prior
            # session bytes in the reusable slab never leak onto disk.
            u8[:_ALIGN].zero_()

            # Stream D2H one tensor at a time directly into the reusable pinned write slab!
            t_d2h0 = time.perf_counter()
            prev_end = _ALIGN
            for meta, (_, getter) in zip(manifest, specs):
                off = meta["offset"]
                nb = meta["nbytes"]
                if off > prev_end:
                    u8[prev_end:off].zero_()
                ten = getter()
                assert list(ten.shape) == meta["shape"] and str(ten.dtype) == meta["dtype"]
                dst_view = u8[off : off + nb].view(ten.dtype).reshape(ten.shape)
                dst_view.copy_(ten, non_blocking=(self.device.type == "cuda"))
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                del ten
                prev_end = off + nb
            if total_aligned > prev_end:
                u8[prev_end:total_aligned].zero_()
            d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0
            fg_ms = (time.perf_counter() - t_start) * 1000.0

            snap_path = self.cache_dir / f"pid{self._pid}_{self.schema_hash[:8]}_{prefix_len}_{digest[:16]}.nvkv"
            with self._lock:
                if self._closed:
                    return False
                save_gen = self._clear_gen
                if self._async_spill and self._io_executor is not None:
                    fut = self._io_executor.submit(
                        self._finish_spill_job,
                        save_gen=save_gen,
                        digest=digest,
                        prefix_len=prefix_len,
                        num_pages=num_pages,
                        keys_cpu=keys_cpu,
                        snap_path=snap_path,
                        manifest=manifest,
                        payload_bytes=payload_bytes,
                        total_aligned=total_aligned,
                        d2h_ms=d2h_ms,
                        fg_ms=fg_ms,
                    )
                    self._pending_digest = digest
                    self._pending_prefix_len = prefix_len
                    self._pending_bytes = total_aligned
                    self._pending_path = snap_path
                    self._pending_keys_cpu = keys_cpu
                    self._pending_future = fut
                    self.saves_submitted += 1
                    self.last_save_d2h_ms = d2h_ms
                    self.last_save_foreground_ms = fg_ms
                    self.total_save_foreground_ms += fg_ms
                    return True
                self.saves_submitted += 1
                self.last_save_d2h_ms = d2h_ms
                self.last_save_foreground_ms = fg_ms
                self.total_save_foreground_ms += fg_ms

            return self._finish_spill_job(
                save_gen=save_gen,
                digest=digest,
                prefix_len=prefix_len,
                num_pages=num_pages,
                keys_cpu=keys_cpu,
                snap_path=snap_path,
                manifest=manifest,
                payload_bytes=payload_bytes,
                total_aligned=total_aligned,
                d2h_ms=d2h_ms,
                fg_ms=fg_ms,
            )
        except Exception as exc:  # noqa: BLE001 -- never crash eviction on NVMe errors
            if self.device.type == "cuda":
                try:
                    torch.cuda.synchronize(self.device)
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self.errors += 1
            logger.warning(f"NVMe KV spill failed for prefix_len={prefix_len}: {exc}")
            return False

    def _expected_shapes_and_dtypes(self, num_pages: int, prefix_len: int) -> Dict[str, Tuple[Tuple[int, ...], torch.dtype]]:
        out: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {}

        def _add_pool(pool: Any, prefix: str) -> None:
            kv = pool._kv_buffer
            out[f"{prefix}.kv_buffer"] = ((kv.shape[0], kv.shape[1], num_pages, kv.shape[3], kv.shape[4], kv.shape[5]), kv.dtype)
            if getattr(pool, "_scale_buffer", None) is not None:
                sc = pool._scale_buffer
                out[f"{prefix}.scale_buffer"] = ((sc.shape[0], sc.shape[1], prefix_len, sc.shape[3], sc.shape[4]), sc.dtype)
            if getattr(pool, "_cmp_k_buffer", None) is not None:
                ck = pool._cmp_k_buffer
                ratio = int(pool._index_ratio)
                out[f"{prefix}.cmp_k_buffer"] = ((ck.shape[0], prefix_len // ratio, ck.shape[2]), ck.dtype)
            if getattr(pool, "_rope_positions", None) is not None:
                rp = pool._rope_positions
                out[f"{prefix}.rope_positions"] = ((prefix_len, rp.shape[1]), rp.dtype)

        _add_pool(self.kv_cache, "target")
        lsp = self.linear_state_pool
        cs = lsp.conv_states
        out["gdn.conv_states"] = ((cs.shape[0], cs.shape[2], cs.shape[3]), cs.dtype)
        rs = lsp.recurrent_states
        out["gdn.recurrent_states"] = ((rs.shape[0], rs.shape[2], rs.shape[3], rs.shape[4]), rs.dtype)
        for sname, st in sorted(lsp.slot_states.items()):
            out[f"gdn.slot.{sname}"] = ((st.shape[0], *st.shape[2:]), st.dtype)
        if self.mtp_kv_cache is not None:
            _add_pool(self.mtp_kv_cache, "mtp")
        return out

    def lookup(self, query_keys: torch.Tensor, *, min_len: int = 0) -> Optional[NvmeSnapshotEntry]:
        """Find the longest exact-matching NVMe snapshot strictly longer than ``min_len``.

        If the currently in-flight background spill matches a prefix of ``query_keys``
        longer than ``min_len``, waits for that spill to commit before returning.
        Unrelated in-flight spills are NOT waited on (zero ping-pong stall).
        """
        with self._lock:
            pending_digest = self._pending_digest
            pending_len = self._pending_prefix_len
            has_committed = bool(self._by_len)
        if not has_committed and pending_digest is None:
            return None
        q_len = int(query_keys.numel())
        if q_len <= min_len:
            return None
        q_cpu = query_keys.detach().to("cpu")

        if pending_digest is not None and pending_len > min_len and pending_len <= q_len:
            if _hash_keys(q_cpu[:pending_len]) == pending_digest:
                self.flush()

        with self._lock:
            lengths = sorted(self._by_len.keys(), reverse=True)
            for length in lengths:
                if length <= min_len:
                    break
                if length > q_len:
                    continue
                bucket = self._by_len.get(length)
                if not bucket:
                    continue
                prefix = q_cpu[:length]
                digest = _hash_keys(prefix)
                entry = bucket.get(digest)
                if entry is None:
                    continue
                if entry.schema_hash != self.schema_hash or not _path_exists_safe(entry.path):
                    self._remove_entry(entry)
                    continue
                if torch.equal(entry.keys_cpu, prefix):
                    entry.last_access = time.monotonic()
                    return entry
        return None

    def restore_snapshot(
        self,
        entry: NvmeSnapshotEntry,
        dst_kv_indices: torch.Tensor,
        dst_mamba_slot: int,
    ) -> bool:
        """Read ``entry`` from NVMe into the pinned read slab, verify integrity, and H2D into GPU pools."""
        with self._fg_lock:
            return self._restore_snapshot_locked(entry, dst_kv_indices, dst_mamba_slot)

    def _restore_snapshot_locked(
        self,
        entry: NvmeSnapshotEntry,
        dst_kv_indices: torch.Tensor,
        dst_mamba_slot: int,
    ) -> bool:
        if self._closed or self.kv_cache is None or self.linear_state_pool is None:
            return False
        if int(dst_kv_indices.numel()) != entry.prefix_len:
            raise ValueError(f"Expected {entry.prefix_len} dst kv_indices, got {dst_kv_indices.numel()}")

        with self._lock:
            need_join = self._pending_digest == entry.key_digest
        if need_join:
            self.flush()

        try:
            t_start = time.perf_counter()
            actual_size = entry.path.stat().st_size
            if actual_size != entry.file_bytes:
                raise ValueError(f"NVMe KV file size mismatch: expected {entry.file_bytes}, got {actual_size}")

            u8 = self._read_slab.u8_view(entry.file_bytes)

            t_r0 = time.perf_counter()
            unbuf = _read_aligned_file(entry.path, self._read_slab, entry.file_bytes)
            read_ms = (time.perf_counter() - t_r0) * 1000.0

            # Validate header magic, bounded length, schema, manifest bounds, and payload checksum
            # against trusted in-memory entry BEFORE touching any GPU pool!
            t_v0 = time.perf_counter()
            magic_len = len(_MAGIC)
            hdr_prefix = bytes(u8[: magic_len + 4].tolist())
            if hdr_prefix[:magic_len] != _MAGIC:
                raise ValueError("NVMe KV snapshot magic mismatch")
            hdr_len = int.from_bytes(hdr_prefix[magic_len:], "little")
            max_hdr_len = _ALIGN - magic_len - 4
            if hdr_len <= 0 or hdr_len > max_hdr_len:
                raise ValueError(f"NVMe KV header length out of bounds: {hdr_len}")
            hdr_json = bytes(u8[magic_len + 4 : magic_len + 4 + hdr_len].tolist())
            hdr = json.loads(hdr_json.decode("utf-8"))
            expected_alg = entry.checksum_alg or "crc32_v1"
            expected_chk = entry.payload_checksum or f"{entry.payload_crc32:08x}"
            hdr_alg = hdr.get("checksum_alg", "crc32_v1")
            hdr_chk = hdr.get("payload_checksum")
            if hdr_chk is None and "payload_crc32" in hdr:
                hdr_chk = f"{int(hdr['payload_crc32']) & 0xFFFFFFFF:08x}"
            if (
                hdr.get("schema_hash") != self.schema_hash
                or hdr.get("key_digest") != entry.key_digest
                or hdr.get("prefix_len") != entry.prefix_len
                or hdr.get("payload_bytes") != entry.payload_bytes
                or hdr.get("manifest") != entry.manifest
                or hdr_alg != expected_alg
                or hdr_chk != expected_chk
            ):
                raise ValueError("NVMe KV snapshot header metadata mismatch")
            for meta in entry.manifest:
                off = int(meta["offset"])
                nb = int(meta["nbytes"])
                if off < _ALIGN or nb < 0 or off + nb > entry.file_bytes or meta["dtype"] not in _DTYPE_MAP:
                    raise ValueError(f"NVMe KV manifest bounds invalid for {meta.get('name')}")
            actual_chk = _compute_payload_checksum(
                self._read_slab._buf,  # type: ignore[arg-type]
                _ALIGN,
                entry.payload_bytes,
                alg=expected_alg,
                executor=self._crc_executor,
            )
            if actual_chk != expected_chk:
                raise ValueError(
                    f"NVMe KV payload checksum ({expected_alg}) mismatch: expected {expected_chk}, got {actual_chk}"
                )
            verify_ms = (time.perf_counter() - t_v0) * 1000.0

            kv_dev = dst_kv_indices.to(self.device, dtype=torch.long)
            page_ids = kv_dev[:: self.page_size] // self.page_size

            # Stream H2D one tensor at a time directly into GPU pools to bound transient VRAM!
            t_h2d0 = time.perf_counter()
            non_blocking = self.device.type == "cuda"
            lsp = self.linear_state_pool
            for meta in entry.manifest:
                name = meta["name"]
                dt = _DTYPE_MAP[meta["dtype"]]
                raw = u8[meta["offset"] : meta["offset"] + meta["nbytes"]]
                cpu_view = raw.view(dt).reshape(meta["shape"])
                gpu_ten = cpu_view.to(self.device, non_blocking=non_blocking)
                if name == "target.kv_buffer":
                    self.kv_cache._kv_buffer[:, :, page_ids] = gpu_ten
                elif name == "target.scale_buffer":
                    self.kv_cache._scale_buffer[:, :, kv_dev] = gpu_ten
                elif name == "target.cmp_k_buffer":
                    ratio = int(self.kv_cache._index_ratio)
                    cmp_ids = (kv_dev[::ratio] // ratio).to(dtype=torch.long)
                    self.kv_cache._cmp_k_buffer[:, cmp_ids] = gpu_ten
                elif name == "target.rope_positions":
                    self.kv_cache._rope_positions[kv_dev] = gpu_ten
                elif name == "gdn.conv_states":
                    lsp.conv_states[:, dst_mamba_slot] = gpu_ten
                elif name == "gdn.recurrent_states":
                    lsp.recurrent_states[:, dst_mamba_slot] = gpu_ten
                elif name.startswith("gdn.slot."):
                    sname = name[len("gdn.slot.") :]
                    lsp.slot_states[sname][:, dst_mamba_slot] = gpu_ten
                elif name == "mtp.kv_buffer":
                    self.mtp_kv_cache._kv_buffer[:, :, page_ids] = gpu_ten
                elif name == "mtp.scale_buffer":
                    self.mtp_kv_cache._scale_buffer[:, :, kv_dev] = gpu_ten
                elif name == "mtp.cmp_k_buffer":
                    ratio = int(self.mtp_kv_cache._index_ratio)
                    cmp_ids = (kv_dev[::ratio] // ratio).to(dtype=torch.long)
                    self.mtp_kv_cache._cmp_k_buffer[:, cmp_ids] = gpu_ten
                elif name == "mtp.rope_positions":
                    self.mtp_kv_cache._rope_positions[kv_dev] = gpu_ten
                del gpu_ten
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

            total_ms = (time.perf_counter() - t_start) * 1000.0
            with self._lock:
                self.restores += 1
                self.total_restore_ms += total_ms
                self.last_restore_read_ms = read_ms
                self.last_restore_verify_ms = verify_ms
                self.last_restore_h2d_ms = h2d_ms
                self.last_read_unbuffered = unbuf
            logger.info_rank0(
                f"NVMe KV restore: {entry.prefix_len} tok ({entry.file_bytes / (1 << 20):.1f} MiB) "
                f"in {total_ms:.1f} ms (read {read_ms:.1f} ms, verify {verify_ms:.1f} ms [{expected_alg}], "
                f"h2d {h2d_ms:.1f} ms, pinned={self._read_slab.is_pinned}, unbuffered={unbuf})"
            )
            return True
        except Exception as exc:  # noqa: BLE001
            if self.device.type == "cuda":
                try:
                    torch.cuda.synchronize(self.device)
                except Exception:  # noqa: BLE001
                    pass
            with self._lock:
                self.errors += 1
            logger.warning(f"NVMe KV restore failed for {entry.path.name}: {exc}")
            self._remove_entry(entry)
            return False

    def clear(self) -> None:
        with self._fg_lock:
            with self._lock:
                self._clear_gen += 1
            self.flush()
            with self._lock:
                entries = list(self._by_digest.values())
                unreclaimed = dict(self._unreclaimed_paths)
                self._by_len.clear()
                self._by_digest.clear()
                self._used_bytes = 0
            for entry in entries:
                self._unlink_or_track(entry.path, entry.file_bytes)
            for p, sz in unreclaimed.items():
                self._unlink_or_track(p, sz)
            # Clean up any leftover .tmp files for this PID/schema and track if locked
            prefix = f"pid{self._pid}_{self.schema_hash[:8]}_"
            try:
                tmp_files = list(self.cache_dir.glob(f"{prefix}*.tmp"))
            except OSError:
                tmp_files = []
            for p in tmp_files:
                self._unlink_or_track(p, _ALIGN)

    def close(self) -> None:
        with self._fg_lock:
            if self._atexit_cb is not None:
                try:
                    atexit.unregister(self._atexit_cb)
                except Exception:  # noqa: BLE001
                    pass
                self._atexit_cb = None
            with self._lock:
                self._closed = True
                self._clear_gen += 1
            self.flush()
            if self._io_executor is not None:
                self._io_executor.shutdown(wait=True)
                self._io_executor = None
            if self._crc_executor is not None:
                self._crc_executor.shutdown(wait=True)
                self._crc_executor = None
            if self._cleanup_on_exit:
                self.clear()
            self._write_slab.close()
            self._read_slab.close()
            self.kv_cache = None
            self.linear_state_pool = None
            self.mtp_kv_cache = None
