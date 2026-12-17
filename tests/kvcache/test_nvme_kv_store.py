from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from freetoken.kvcache.nvme_kv_store import NvmeKvStore, compute_nvme_schema_hash
from freetoken.scheduler.cache import CacheManager


class _FakeQsaPool:
    def __init__(
        self,
        num_pages: int,
        page_size: int,
        *,
        num_layers: int = 2,
        kv_heads: int = 2,
        head_dim: int = 16,
        index_ratio: int = 4,
        index_dim: int = 8,
        mrope: bool = False,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.kv_format = types.SimpleNamespace(name="nvfp4")
        self._index_ratio = index_ratio
        self._index_fp8 = True
        self._kv_buffer = torch.zeros(
            (2, num_layers, num_pages, page_size, kv_heads, head_dim),
            dtype=torch.uint8,
            device=device,
        )
        self._scale_buffer = torch.zeros(
            (2, num_layers, num_pages * page_size, kv_heads, 2),
            dtype=torch.uint8,
            device=device,
        )
        self._cmp_k_buffer = torch.zeros(
            (num_layers, num_pages * page_size // index_ratio + 4, index_dim),
            dtype=torch.uint8,
            device=device,
        )
        self._rope_positions = (
            torch.zeros((num_pages * page_size, 3), dtype=torch.int32, device=device)
            if mrope
            else None
        )


class _FakeLinearStatePool:
    def __init__(self, num_slots: int = 8, device: torch.device = torch.device("cpu")) -> None:
        self._num_slots = num_slots
        self.num_slots = num_slots
        self.padding_slot = 0
        self._free_slots = list(range(1, num_slots))
        self.conv_states = torch.zeros((3, num_slots, 16, 3), dtype=torch.bfloat16, device=device)
        self.recurrent_states = torch.zeros((3, num_slots, 4, 8, 8), dtype=torch.float32, device=device)
        self.slot_states = {
            "ple_conv": torch.zeros((1, num_slots, 16, 2), dtype=torch.bfloat16, device=device),
            "ple_ngram_ctx": torch.zeros((1, num_slots, 2), dtype=torch.int32, device=device),
        }

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    def alloc(self, n: int) -> list[int]:
        assert len(self._free_slots) >= n
        out = [self._free_slots.pop() for _ in range(n)]
        return out

    def free(self, slots: list[int]) -> None:
        for s in slots:
            assert s not in self._free_slots and s != self.padding_slot
            self._free_slots.append(s)

    def reclaim_all_slots(self) -> None:
        self._free_slots = list(range(1, self._num_slots))


def _pages_to_kv_indices(page_ids: list[int], page_size: int) -> torch.Tensor:
    out = []
    for p in page_ids:
        out.extend(range(p * page_size, (p + 1) * page_size))
    return torch.tensor(out, dtype=torch.int32)


def _make_pending_req(tokens: list[int]):
    t = torch.tensor(tokens, dtype=torch.int32)
    return types.SimpleNamespace(input_ids=t, input_len=len(tokens))


class TestNvmeKvStoreUnit:
    def test_bit_exact_save_and_restore_across_scrambled_pages_and_slots(self, tmp_path: Path):
        page_size = 64
        kv = _FakeQsaPool(num_pages=10, page_size=page_size, mrope=True)
        mtp = _FakeQsaPool(num_pages=10, page_size=page_size, num_layers=1, mrope=True)
        lsp = _FakeLinearStatePool(num_slots=8)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-test",
            page_size=page_size,
            radix_lookahead=True,
            kv_cache=kv,
            linear_state_pool=lsp,
            mtp_kv_cache=mtp,
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            mtp_kv_cache=mtp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        try:
            # Populate scrambled non-monotonic source pages [5, 1, 7, 3] and GDN slot 2
            src_pages = [5, 1, 7, 3]
            src_kv = _pages_to_kv_indices(src_pages, page_size)
            src_slot = 2
            gen = torch.Generator().manual_seed(12345)

            orig_kv = torch.randint(0, 255, (2, 2, 4, page_size, 2, 16), dtype=torch.uint8, generator=gen)
            orig_scale = torch.randint(0, 255, (2, 2, 4 * page_size, 2, 2), dtype=torch.uint8, generator=gen)
            orig_cmp = torch.randint(0, 255, (2, 4 * page_size // 4, 8), dtype=torch.uint8, generator=gen)
            orig_rope = torch.randint(0, 1000, (4 * page_size, 3), dtype=torch.int32, generator=gen)
            orig_conv = torch.randn((3, 16, 3), generator=gen).to(torch.bfloat16)
            orig_rec = torch.randn((3, 4, 8, 8), dtype=torch.float32, generator=gen)
            orig_ple = torch.randn((1, 16, 2), generator=gen).to(torch.bfloat16)
            orig_ng = torch.tensor([[42, 99]], dtype=torch.int32)
            orig_mtp_kv = torch.randint(0, 255, (2, 1, 4, page_size, 2, 16), dtype=torch.uint8, generator=gen)

            kv._kv_buffer[:, :, src_pages] = orig_kv
            kv._scale_buffer[:, :, src_kv.long()] = orig_scale
            kv._cmp_k_buffer[:, (src_kv[::4] // 4).long()] = orig_cmp
            kv._rope_positions[src_kv.long()] = orig_rope
            lsp.conv_states[:, src_slot] = orig_conv
            lsp.recurrent_states[:, src_slot] = orig_rec
            lsp.slot_states["ple_conv"][:, src_slot] = orig_ple
            lsp.slot_states["ple_ngram_ctx"][:, src_slot] = orig_ng
            mtp._kv_buffer[:, :, src_pages] = orig_mtp_kv

            keys = torch.arange(100, 100 + 4 * page_size, dtype=torch.int64)
            assert store.save_snapshot(keys, src_kv, src_slot) is True
            assert store.saves == 1
            assert store.num_entries == 1

            # Destructively zero ALL pools
            kv._kv_buffer.zero_()
            kv._scale_buffer.zero_()
            kv._cmp_k_buffer.zero_()
            kv._rope_positions.zero_()
            lsp.conv_states.zero_()
            lsp.recurrent_states.zero_()
            for t in lsp.slot_states.values():
                t.zero_()
            mtp._kv_buffer.zero_()

            # Lookup and restore into completely different pages [0, 6, 2, 4] and GDN slot 5!
            query = torch.cat([keys, torch.tensor([999, 998], dtype=torch.int64)])
            entry = store.lookup(query, min_len=0)
            assert entry is not None and entry.prefix_len == 4 * page_size

            dst_pages = [0, 6, 2, 4]
            dst_kv = _pages_to_kv_indices(dst_pages, page_size)
            dst_slot = 5
            assert store.restore_snapshot(entry, dst_kv, dst_slot) is True
            assert store.restores == 1

            assert torch.equal(kv._kv_buffer[:, :, dst_pages], orig_kv)
            assert torch.equal(kv._scale_buffer[:, :, dst_kv.long()], orig_scale)
            assert torch.equal(kv._cmp_k_buffer[:, (dst_kv[::4] // 4).long()], orig_cmp)
            assert torch.equal(kv._rope_positions[dst_kv.long()], orig_rope)
            assert torch.equal(lsp.conv_states[:, dst_slot], orig_conv)
            assert torch.equal(lsp.recurrent_states[:, dst_slot], orig_rec)
            assert torch.equal(lsp.slot_states["ple_conv"][:, dst_slot], orig_ple)
            assert torch.equal(lsp.slot_states["ple_ngram_ctx"][:, dst_slot], orig_ng)
            assert torch.equal(mtp._kv_buffer[:, :, dst_pages], orig_mtp_kv)
        finally:
            store.close()

    def test_cache_manager_ping_pong_spill_restore_and_integrity(self, tmp_path: Path):
        page_size = 64
        num_pages = 8  # 512 tokens total VRAM
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-test",
            page_size=page_size,
            radix_lookahead=False,
            kv_cache=kv,
            linear_state_pool=lsp,
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        cm = CacheManager(
            num_pages=num_pages,
            page_size=page_size,
            page_table=page_table,
            type="hybrid_radix",
            linear_state_pool=lsp,
            radix_lookahead=False,
            nvme_store=store,
        )
        try:
            # Session A: 6 pages = 384 tokens inserted into HybridRadixCache
            pages_a = cm._allocate(6)
            offsets = torch.arange(page_size, dtype=torch.int32)
            kv_a = (pages_a.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_a = lsp.alloc(1)[0]
            # Stamp distinct payload for Session A
            kv._kv_buffer[:, :, (pages_a // page_size).long()] = 0x5A
            lsp.recurrent_states[:, slot_a] = 3.25
            keys_a = torch.arange(1000, 1000 + 384, dtype=torch.int32)
            cm.prefix_cache.insert(keys_a, kv_a, slot_a)
            cm.check_integrity()

            # Session B: needs 6 pages -> evicts Session A -> automatically spills A to NVMe!
            pages_b = cm._allocate(6)
            kv_b = (pages_b.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_b = lsp.alloc(1)[0]
            kv._kv_buffer[:, :, (pages_b // page_size).long()] = 0x3C
            lsp.recurrent_states[:, slot_b] = -7.5
            keys_b = torch.arange(5000, 5000 + 384, dtype=torch.int32)
            cm.prefix_cache.insert(keys_b, kv_b, slot_b)
            cm.check_integrity()
            assert store.saves == 1
            assert store.num_entries == 1

            # Session A returns! match_req should spill B to NVMe and restore A into VRAM!
            req_a = _make_pending_req(keys_a.tolist() + [9999])
            mr_a = cm.match_req(req_a)
            assert mr_a.cuda_handle.cached_len == 384
            assert mr_a.mamba_value is not None
            assert store.saves == 2  # Session B spilled during A's restore
            assert store.restores == 1
            restored_pages_a = (mr_a.cuda_handle.get_matched_indices()[::page_size] // page_size).long()
            assert torch.all(kv._kv_buffer[:, :, restored_pages_a] == 0x5A)
            assert torch.allclose(lsp.recurrent_states[:, mr_a.mamba_value], torch.tensor(3.25))
            cm.check_integrity()

            # Explicit flush must clear BOTH VRAM and NVMe without spilling again!
            saves_before_flush = store.saves
            cm.flush()
            assert store.saves == saves_before_flush
            assert store.num_entries == 0
            assert list(tmp_path.glob("*.nvkv")) == []
            cm.check_integrity()
        finally:
            store.close()

    def test_pin_entry_protects_restoring_snapshot_under_tight_disk_budget(self, tmp_path: Path):
        page_size = 64
        num_pages = 8
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-tight",
            page_size=page_size,
            radix_lookahead=False,
            kv_cache=kv,
            linear_state_pool=lsp,
        )
        # Allow enough space for only ONE 384-token snapshot on disk!
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            max_bytes=64 * (1 << 20),  # floor is 64 MiB; override directly after init to test 1-entry cap
            min_tokens=128,
            pin_cuda=False,
        )
        cm = CacheManager(
            num_pages=num_pages,
            page_size=page_size,
            page_table=page_table,
            type="hybrid_radix",
            linear_state_pool=lsp,
            radix_lookahead=False,
            nvme_store=store,
        )
        try:
            offsets = torch.arange(page_size, dtype=torch.int32)
            pages_a = cm._allocate(6)
            kv_a = (pages_a.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_a = lsp.alloc(1)[0]
            kv._kv_buffer[:, :, (pages_a // page_size).long()] = 0x77
            keys_a = torch.arange(100, 100 + 384, dtype=torch.int32)
            cm.prefix_cache.insert(keys_a, kv_a, slot_a)

            # Evict A to NVMe by inserting B
            pages_b = cm._allocate(6)
            kv_b = (pages_b.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_b = lsp.alloc(1)[0]
            keys_b = torch.arange(2000, 2000 + 384, dtype=torch.int32)
            cm.prefix_cache.insert(keys_b, kv_b, slot_b)
            assert store.num_entries == 1
            # Tighten cap to exact size of 1 snapshot so spilling B would try to evict A!
            store.max_bytes = store.used_bytes

            req_a = _make_pending_req(keys_a.tolist() + [42])
            mr_a = cm.match_req(req_a)
            assert mr_a.cuda_handle.cached_len == 384
            restored_pages_a = (mr_a.cuda_handle.get_matched_indices()[::page_size] // page_size).long()
            assert torch.all(kv._kv_buffer[:, :, restored_pages_a] == 0x77)
            cm.check_integrity()
        finally:
            store.close()

    def test_corrupt_snapshot_degrades_cleanly_with_zero_leaks(self, tmp_path: Path):
        page_size = 64
        num_pages = 8
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-corrupt",
            page_size=page_size,
            radix_lookahead=False,
            kv_cache=kv,
            linear_state_pool=lsp,
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        cm = CacheManager(
            num_pages=num_pages,
            page_size=page_size,
            page_table=page_table,
            type="hybrid_radix",
            linear_state_pool=lsp,
            radix_lookahead=False,
            nvme_store=store,
        )
        try:
            offsets = torch.arange(page_size, dtype=torch.int32)
            pages_a = cm._allocate(6)
            kv_a = (pages_a.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_a = lsp.alloc(1)[0]
            keys_a = torch.arange(100, 100 + 384, dtype=torch.int32)
            cm.prefix_cache.insert(keys_a, kv_a, slot_a)

            # Spill A
            cm._allocate(6)
            assert store.num_entries == 1
            # Corrupt the file on disk!
            entry = next(iter(store._by_digest.values()))
            raw = bytearray(entry.path.read_bytes())
            raw[:10] = b"BADMAGIC!!"
            entry.path.write_bytes(bytes(raw))

            # Clear allocated 6 pages back to free_slots so VRAM has room to attempt restore
            cm.free_slots = torch.arange(num_pages, dtype=torch.int32) * page_size
            cm.check_integrity()

            req_a = _make_pending_req(keys_a.tolist() + [7])
            mr = cm.match_req(req_a)
            assert mr.cuda_handle.cached_len == 0
            assert store.errors == 1
            assert store.num_entries == 0
            # Critical: zero leaked pages or GDN slots after failed restore!
            cm.check_integrity()
        finally:
            store.close()

    def test_from_env_opt_in_and_schema_hash_sensitivity(self, monkeypatch, tmp_path: Path):
        monkeypatch.delenv("FREETOKEN_KV_NVME_DIR", raising=False)
        kv = _FakeQsaPool(num_pages=4, page_size=64)
        lsp = _FakeLinearStatePool(num_slots=4)
        assert (
            NvmeKvStore.from_env(
                model_id="m",
                kv_cache=kv,
                linear_state_pool=lsp,
                page_size=64,
                device=torch.device("cpu"),
                radix_lookahead=True,
            )
            is None
        )

        h1 = compute_nvme_schema_hash(
            model_id="m1", page_size=64, radix_lookahead=True, kv_cache=kv, linear_state_pool=lsp
        )
        h2 = compute_nvme_schema_hash(
            model_id="m2", page_size=64, radix_lookahead=True, kv_cache=kv, linear_state_pool=lsp
        )
        h3 = compute_nvme_schema_hash(
            model_id="m1", page_size=64, radix_lookahead=False, kv_cache=kv, linear_state_pool=lsp
        )
        assert len({h1, h2, h3}) == 3

        monkeypatch.setenv("FREETOKEN_KV_NVME_DIR", str(tmp_path))
        store = NvmeKvStore.from_env(
            model_id="m1",
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=64,
            device=torch.device("cpu"),
            radix_lookahead=True,
        )
        assert store is not None
        store.close()

    def test_partial_vram_prefix_dedup_and_free_disk_floor(self, monkeypatch, tmp_path: Path):
        page_size = 64
        num_pages = 10
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-dedup",
            page_size=page_size,
            radix_lookahead=False,
            kv_cache=kv,
            linear_state_pool=lsp,
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        cm = CacheManager(
            num_pages=num_pages,
            page_size=page_size,
            page_table=page_table,
            type="hybrid_radix",
            linear_state_pool=lsp,
            radix_lookahead=False,
            nvme_store=store,
        )
        try:
            offsets = torch.arange(page_size, dtype=torch.int32)
            # Save a 256-token (4-page) snapshot directly to NVMe
            pages_full = cm._allocate(4)
            kv_full = (pages_full.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_full = lsp.alloc(1)[0]
            kv._kv_buffer[:, :, (pages_full // page_size).long()] = 0x22
            keys_full = torch.arange(10, 10 + 256, dtype=torch.int32)
            assert store.save_snapshot(keys_full, kv_full, slot_full) is True
            lsp.free([slot_full])
            cm._free(kv_full)

            # Now keep ONLY the 128-token (2-page) shared head in VRAM!
            pages_head = cm._allocate(2)
            kv_head = (pages_head.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_head = lsp.alloc(1)[0]
            kv._kv_buffer[:, :, (pages_head // page_size).long()] = 0x11
            cm.prefix_cache.insert(keys_full[:128], kv_head, slot_head)
            cm.check_integrity()

            # Match full 256-token prompt -> restores 256 from NVMe and dedups the 128-token head cleanly!
            req = _make_pending_req(keys_full.tolist() + [777])
            mr = cm.match_req(req)
            assert mr.cuda_handle.cached_len == 256
            assert store.restores == 1
            cm.check_integrity()

            # Verify low-disk-space floor refuses spill cleanly without raising
            import freetoken.kvcache.nvme_kv_store as nvme_mod

            monkeypatch.setattr(
                nvme_mod.shutil,
                "disk_usage",
                lambda _p: types.SimpleNamespace(total=100, used=99, free=1024),
            )
            keys_other = torch.arange(9000, 9000 + 256, dtype=torch.int32)
            assert store.save_snapshot(keys_other, kv_full, slot_head) is False
        finally:
            store.close()

    def test_failed_restore_rematches_fresh_when_allocate_evicted_vram_prefix(self, tmp_path: Path):
        """Regression test for stale vram_match bug: when _allocate evicts the prior VRAM head
        and NVMe restore fails, match_req must return a fresh match (0), never freed pages/slots."""
        page_size = 64
        num_pages = 8
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-stale", page_size=page_size, radix_lookahead=False, kv_cache=kv, linear_state_pool=lsp
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        cm = CacheManager(
            num_pages=num_pages,
            page_size=page_size,
            page_table=page_table,
            type="hybrid_radix",
            linear_state_pool=lsp,
            radix_lookahead=False,
            nvme_store=store,
        )
        try:
            offsets = torch.arange(page_size, dtype=torch.int32)
            # Save a 384-token (6-page) entry on disk, then free its VRAM pages/slot
            pages_6 = cm._allocate(6)
            kv_6 = (pages_6.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_6 = lsp.alloc(1)[0]
            keys_6 = torch.arange(100, 100 + 384, dtype=torch.int32)
            assert store.save_snapshot(keys_6, kv_6, slot_6) is True
            lsp.free([slot_6])
            cm._free(kv_6)

            # Corrupt disk magic
            entry = next(iter(store._by_digest.values()))
            raw = bytearray(entry.path.read_bytes())
            raw[:10] = b"CORRUPTED!"
            entry.path.write_bytes(bytes(raw))

            # Insert ONLY the matching 192-token (3-page) head into VRAM (5 free pages left;
            # restoring 6 pages MUST evict these 3 VRAM pages first!)
            pages_3 = cm._allocate(3)
            kv_3 = (pages_3.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            slot_3 = lsp.alloc(1)[0]
            cm.prefix_cache.insert(keys_6[:192], kv_3, slot_3)
            cm.check_integrity()

            req = _make_pending_req(keys_6.tolist() + [999])
            mr = cm.match_req(req)
            # Must NOT return the evicted 192-token handle!
            assert mr.cuda_handle.cached_len == 0
            assert mr.mamba_value is None
            assert len(cm.free_slots) == num_pages
            assert lsp.num_free_slots == 7
            cm.check_integrity()
        finally:
            store.close()

    def test_same_size_payload_bitflip_detected_before_gpu_write(self, tmp_path: Path):
        """Flipping a single byte inside the payload (same file size) must fail CRC32
        before mutating any destination GPU buffer."""
        page_size = 64
        kv = _FakeQsaPool(num_pages=6, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=6)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-crc", page_size=page_size, radix_lookahead=False, kv_cache=kv, linear_state_pool=lsp
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        try:
            src_kv = _pages_to_kv_indices([0, 1], page_size)
            kv._kv_buffer[:, :, [0, 1]] = 0x12
            keys = torch.arange(500, 500 + 128, dtype=torch.int64)
            assert store.save_snapshot(keys, src_kv, mamba_slot=1) is True

            # Flip byte 4096 (first byte of payload), keeping exact file size and header intact!
            entry = next(iter(store._by_digest.values()))
            raw = bytearray(entry.path.read_bytes())
            raw[4096] ^= 0x01
            entry.path.write_bytes(bytes(raw))

            # Sentinel destination buffer must remain untouched when CRC32 rejects the payload
            dst_kv = _pages_to_kv_indices([2, 3], page_size)
            kv._kv_buffer[:, :, [2, 3]] = 0xEE
            assert store.restore_snapshot(entry, dst_kv, dst_mamba_slot=2) is False
            assert store.errors == 1
            assert store.num_entries == 0
            assert torch.all(kv._kv_buffer[:, :, [2, 3]] == 0xEE)
        finally:
            store.close()

    def test_tp_gt_1_disabled_and_rebind_pools_updates_mtp_kv(self, monkeypatch, tmp_path: Path):
        kv = _FakeQsaPool(num_pages=4, page_size=64)
        mtp1 = _FakeQsaPool(num_pages=4, page_size=64, num_layers=1)
        mtp2 = _FakeQsaPool(num_pages=6, page_size=64, num_layers=1)
        lsp = _FakeLinearStatePool(num_slots=4)
        monkeypatch.setenv("FREETOKEN_KV_NVME_DIR", str(tmp_path))

        assert (
            NvmeKvStore.from_env(
                model_id="m",
                kv_cache=kv,
                linear_state_pool=lsp,
                page_size=64,
                device=torch.device("cpu"),
                radix_lookahead=True,
                mtp_kv_cache=mtp1,
                tp_size=2,
            )
            is None
        )
        store = NvmeKvStore.from_env(
            model_id="m",
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=64,
            device=torch.device("cpu"),
            radix_lookahead=True,
            mtp_kv_cache=mtp1,
            tp_size=1,
        )
        assert store is not None
        try:
            assert store.mtp_kv_cache is mtp1
            store.rebind_pools(kv_cache=kv, linear_state_pool=lsp, mtp_kv_cache=mtp2)
            assert store.mtp_kv_cache is mtp2
            assert store.num_entries == 0
        finally:
            store.close()

    def test_index_expansion_memory_error_returns_reserved_pages_without_leak(self, monkeypatch, tmp_path: Path):
        """Fault-inject MemoryError both at torch.arange (pre-reserve) and during page->token expansion
        after _allocate() reserves pages; assert exact free-page IDs, slot counts, and integrity."""
        page_size = 64
        num_pages = 8
        kv = _FakeQsaPool(num_pages=num_pages, page_size=page_size)
        lsp = _FakeLinearStatePool(num_slots=8)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-oom", page_size=page_size, radix_lookahead=False, kv_cache=kv, linear_state_pool=lsp
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        try:
            page_table = torch.zeros((4, num_pages * page_size), dtype=torch.int32)
            cm = CacheManager(
                num_pages=num_pages,
                page_size=page_size,
                page_table=page_table,
                type="hybrid_radix",
                linear_state_pool=lsp,
                radix_lookahead=False,
                nvme_store=store,
            )

            # Seed a 6-page (384-tok) snapshot on NVMe while all 8 pages stay free in VRAM
            keys_a = torch.arange(1000, 1000 + 6 * page_size + 5, dtype=torch.int32)
            src_kv = _pages_to_kv_indices([0, 1, 2, 3, 4, 5], page_size)
            assert store.save_snapshot(keys_a[: 6 * page_size], src_kv, mamba_slot=0) is True
            expected_free = sorted(cm.free_slots.tolist())
            expected_mamba_free = lsp.num_free_slots
            assert len(expected_free) == num_pages

            # Fault 1: torch.arange raises MemoryError BEFORE _allocate
            orig_arange = torch.arange

            def _boom_arange(*args, **kwargs):
                raise MemoryError("injected arange OOM")

            monkeypatch.setattr(torch, "arange", _boom_arange)
            m1 = cm.match_req(_make_pending_req(keys_a.tolist()))
            assert m1.cuda_handle.cached_len == 0
            assert sorted(cm.free_slots.tolist()) == expected_free
            assert lsp.num_free_slots == expected_mamba_free
            cm.check_integrity()
            monkeypatch.setattr(torch, "arange", orig_arange)

            # Fault 2: index expansion raises MemoryError AFTER _allocate reserved 6 of 8 pages!
            orig_allocate = cm._allocate

            def _alloc_then_fail_unsqueeze(n: int) -> torch.Tensor:
                raw = orig_allocate(n)
                assert len(cm.free_slots) == num_pages - n

                class _Proxy:
                    def __init__(self, inner: torch.Tensor):
                        self._inner = inner

                    def unsqueeze(self, *_a, **_kw):
                        raise MemoryError("injected post-allocate expansion OOM")

                    def __getattr__(self, item: str):
                        return getattr(self._inner, item)

                return _Proxy(raw)  # type: ignore[return-value]

            orig_cat = torch.cat

            def _cat_unwrap(tensors, *args, **kwargs):
                unwrapped = [t._inner if hasattr(t, "_inner") else t for t in tensors]
                return orig_cat(unwrapped, *args, **kwargs)

            monkeypatch.setattr(cm, "_allocate", _alloc_then_fail_unsqueeze)
            monkeypatch.setattr(torch, "cat", _cat_unwrap)

            m2 = cm.match_req(_make_pending_req(keys_a.tolist()))
            monkeypatch.setattr(cm, "_allocate", orig_allocate)
            monkeypatch.setattr(torch, "cat", orig_cat)

            assert m2.cuda_handle.cached_len == 0
            assert sorted(cm.free_slots.tolist()) == expected_free
            assert lsp.num_free_slots == expected_mamba_free
            cm.check_integrity()
        finally:
            store.close()

    def test_close_unregisters_atexit_and_release_pools_drops_gpu_refs(self, tmp_path: Path):
        import gc
        import weakref

        page_size = 64
        kv = _FakeQsaPool(num_pages=4, page_size=page_size)
        mtp = _FakeQsaPool(num_pages=4, page_size=page_size, num_layers=1)
        lsp = _FakeLinearStatePool(num_slots=4)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-life", page_size=page_size, radix_lookahead=False, kv_cache=kv, linear_state_pool=lsp, mtp_kv_cache=mtp
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv,
            linear_state_pool=lsp,
            mtp_kv_cache=mtp,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
            cleanup_on_exit=True,
        )
        assert store._atexit_cb is not None
        keys = torch.arange(10, 10 + 128, dtype=torch.int64)
        assert store.save_snapshot(keys, _pages_to_kv_indices([0, 1], page_size), mamba_slot=0) is True
        assert store.num_entries == 1

        mtp_ref = weakref.ref(mtp)
        del mtp

        # release_pools() clears NVMe entries AND releases GPU pool references before reallocation
        store.release_pools()
        assert store.num_entries == 0
        assert store.kv_cache is None and store.linear_state_pool is None and store.mtp_kv_cache is None
        assert store.save_snapshot(keys, _pages_to_kv_indices([0, 1], page_size), mamba_slot=0) is False
        gc.collect()
        assert mtp_ref() is None, "Old MTP KV pool should be collectable before resize reallocation!"

        # Rebind new pools, then close() must unregister atexit and release all pool refs
        mtp2 = _FakeQsaPool(num_pages=6, page_size=page_size, num_layers=1)
        store.rebind_pools(kv_cache=kv, linear_state_pool=lsp, mtp_kv_cache=mtp2)
        assert store.mtp_kv_cache is mtp2
        store.close()
        assert store._atexit_cb is None
        assert store.kv_cache is None and store.linear_state_pool is None and store.mtp_kv_cache is None

    def test_scheduler_rebuild_preserves_store_on_pre_teardown_rejection_and_rebinds_on_success(
        self, monkeypatch, tmp_path: Path
    ):
        """Pre-teardown rebuild rejection must keep NVMe entries and all 3 pool references intact
        (subsequent lookup/spill still work); a successful teardown resize releases old pool refs
        at the teardown boundary and rebinds new pools afterwards."""
        from freetoken.kvcache.base import CacheRebuildRejected
        from freetoken.scheduler.scheduler import Scheduler

        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)

        page_size = 64
        kv1 = _FakeQsaPool(num_pages=4, page_size=page_size)
        mtp1 = _FakeQsaPool(num_pages=4, page_size=page_size, num_layers=1)
        lsp1 = _FakeLinearStatePool(num_slots=4)
        schema = compute_nvme_schema_hash(
            model_id="qwen4-sched-rebuild",
            page_size=page_size,
            radix_lookahead=False,
            kv_cache=kv1,
            linear_state_pool=lsp1,
            mtp_kv_cache=mtp1,
        )
        store = NvmeKvStore(
            tmp_path,
            kv_cache=kv1,
            linear_state_pool=lsp1,
            mtp_kv_cache=mtp1,
            page_size=page_size,
            device=torch.device("cpu"),
            schema_hash=schema,
            min_tokens=128,
            pin_cuda=False,
        )
        try:
            keys_a = torch.arange(100, 100 + 128, dtype=torch.int64)
            assert store.save_snapshot(keys_a, _pages_to_kv_indices([0, 1], page_size), mamba_slot=0) is True
            assert store.num_entries == 1

            pt1 = torch.zeros((4, 4 * page_size), dtype=torch.int32)
            cm = CacheManager(
                num_pages=4,
                page_size=page_size,
                page_table=pt1,
                type="hybrid_radix",
                linear_state_pool=lsp1,
                radix_lookahead=False,
                nvme_store=store,
            )

            sched = Scheduler.__new__(Scheduler)
            sched.prefill_manager = types.SimpleNamespace(runnable=False)
            sched.decode_manager = types.SimpleNamespace(runnable=False)
            sched.device = torch.device("cpu")
            sched.config = types.SimpleNamespace(tp_info=types.SimpleNamespace(size=1), max_extend_tokens=8192)
            sched.cache_manager = cm
            sched.table_manager = types.SimpleNamespace(rebuild=lambda pt: None, token_pool=pt1)
            sched.spec = types.SimpleNamespace(proposer=types.SimpleNamespace(kv=mtp1))

            # 1. Pre-teardown rejection: on_before_teardown MUST NOT run; store stays intact & usable!
            def _reject_before_teardown(**kw):
                sched.engine.rebuild_teardown_started = False
                raise CacheRebuildRejected("budget exceeded before teardown")

            sched.engine = types.SimpleNamespace(
                rebuild_runtime_cache=_reject_before_teardown,
                rebuild_teardown_started=False,
                num_pages=4,
                page_table=pt1,
                kv_cache=kv1,
                linear_state_pool=lsp1,
            )
            with pytest.raises(CacheRebuildRejected):
                Scheduler.rebuild_cache(sched, num_pages=6)

            assert store.num_entries == 1
            assert store.kv_cache is kv1 and store.linear_state_pool is lsp1 and store.mtp_kv_cache is mtp1
            assert store.lookup(keys_a) is not None
            keys_b = torch.arange(500, 500 + 128, dtype=torch.int64)
            assert store.save_snapshot(keys_b, _pages_to_kv_indices([2, 3], page_size), mamba_slot=1) is True
            assert store.num_entries == 2

            # 2. Successful teardown resize: on_before_teardown drops refs BEFORE realloc, then rebind!
            kv2 = _FakeQsaPool(num_pages=6, page_size=page_size)
            mtp2 = _FakeQsaPool(num_pages=6, page_size=page_size, num_layers=1)
            lsp2 = _FakeLinearStatePool(num_slots=6)
            pt2 = torch.zeros((4, 6 * page_size), dtype=torch.int32)
            saw_released_at_teardown = []

            def _accept_and_reallocate(*, on_before_teardown=None, **_kw):
                sched.engine.rebuild_teardown_started = True
                assert on_before_teardown is not None
                on_before_teardown()
                saw_released_at_teardown.append(
                    (store.kv_cache is None, store.linear_state_pool is None, store.mtp_kv_cache is None, store.num_entries)
                )
                sched.engine.num_pages = 6
                sched.engine.page_table = pt2
                sched.engine.kv_cache = kv2
                sched.engine.linear_state_pool = lsp2
                sched.cache_manager.linear_state_pool = lsp2
                sched.spec.proposer.kv = mtp2

            sched.engine.rebuild_runtime_cache = _accept_and_reallocate
            Scheduler.rebuild_cache(sched, num_pages=6)

            assert saw_released_at_teardown == [(True, True, True, 0)]
            assert store.kv_cache is kv2 and store.linear_state_pool is lsp2 and store.mtp_kv_cache is mtp2
            assert store.num_entries == 0
        finally:
            store.close()
