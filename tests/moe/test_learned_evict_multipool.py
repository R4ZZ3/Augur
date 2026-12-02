"""Unit test for multi-pool LearnedEvict (e.g. Inkling 2 Mini: Pool 0 NVFP4 + Pool 1 MXFP8)."""
from __future__ import annotations

import pytest
import torch

from freetoken.moe.learned_evict import LearnedEvict, learned_ensure, learned_ensure_hybrid


class _FakeTwoPoolCache:
    """Minimal 2-pool OffloadMoeCache mock matching cache.pool_state(layer_id)."""

    def __init__(self, num_layers: int, num_experts: int, pool0_layers: int, pool0_slots: int, pool1_slots: int, device: torch.device):
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.pool0_layers = pool0_layers
        self.pool_sizes = [pool0_slots, pool1_slots]
        self.cache_size = pool0_slots + pool1_slots
        self.slot_for_id = torch.full((num_layers, num_experts), -1, dtype=torch.int32, device=device)
        self.id_of_slot = torch.full((self.cache_size,), -1, dtype=torch.int32, device=device)
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=device)
        self.step = torch.zeros((1,), dtype=torch.int64, device=device)
        self.src_indices = torch.zeros((256,), dtype=torch.int32, device=device)
        self.evict_slots = torch.zeros((256,), dtype=torch.int32, device=device)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=device)
        self.collect_stats = False
        self.lru_stats = None

    def pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_id < self.pool0_layers:
            s = self.pool_sizes[0]
            return self.id_of_slot[:s], self.usage[:s]
        s = self.pool_sizes[0]
        return self.id_of_slot[s:], self.usage[s:]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton learned_ensure")
def test_two_pool_learned_ensure_isolation():
    dev = torch.device("cuda")
    L, E = 24, 128
    cache = _FakeTwoPoolCache(L, E, pool0_layers=20, pool0_slots=64, pool1_slots=32, device=dev)
    keep = torch.rand((L, E), dtype=torch.float32, device=dev)
    rule = LearnedEvict(
        keep=keep,
        valid=torch.ones(1, dtype=torch.int32, device=dev),
        target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
        start_layer=0,
        counters=torch.zeros(3, dtype=torch.int64, device=dev),
        global_rule=True,
    )

    # Fill Pool 0 (layer 0) and Pool 1 (layer 20)
    ids0 = torch.arange(16, dtype=torch.int32, device=dev).view(2, 8)
    ids1 = torch.arange(16, dtype=torch.int32, device=dev).view(2, 8)
    learned_ensure(cache, 0, ids0, rule)
    learned_ensure(cache, 20, ids1, rule)

    # Pool 0 slots must be in [0, 64), Pool 1 slots in [0, 32)
    assert ids0.min().item() >= 0 and ids0.max().item() < 64
    assert ids1.min().item() >= 0 and ids1.max().item() < 32
    # Pool 0 id_of_slot must only contain layer < 20 ids; Pool 1 only layer >= 20 ids
    p0_ids = cache.id_of_slot[:64]
    p1_ids = cache.id_of_slot[64:]
    assert ((p0_ids >= 0) & (p0_ids // E >= 20)).sum().item() == 0
    assert ((p1_ids >= 0) & (p1_ids // E < 20)).sum().item() == 0

    # Also verify 3-way learned_ensure_hybrid on both pools with O(1) victim queue
    cache.pool_of_layer = [0 if i < 20 else 1 for i in range(L)]
    rule.bind_cache(cache, queue_size=32)
    rule.refresh_victims(cache)
    ids0_h = torch.arange(16, 32, dtype=torch.int32, device=dev).view(2, 8)
    w0 = torch.full((2, 8), 0.125, dtype=torch.float32, device=dev)
    gpu_slots, gpu_w, cpu_ids = learned_ensure_hybrid(cache, 5, ids0_h, w0, rule, max_fetch=2)
    assert gpu_slots.max().item() < 64
    ids1_h = torch.arange(16, 32, dtype=torch.int32, device=dev).view(2, 8)
    gpu_slots1, gpu_w1, cpu_ids1 = learned_ensure_hybrid(cache, 22, ids1_h, w0, rule, max_fetch=2)
    assert gpu_slots1.max().item() < 32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton learned_ensure_hybrid")
def test_score_gated_admission_and_victim_queue():
    dev = torch.device("cuda")
    L, E = 4, 32
    cache = _FakeTwoPoolCache(L, E, pool0_layers=2, pool0_slots=8, pool1_slots=4, device=dev)
    cache.pool_of_layer = [0, 0, 1, 1]
    keep = torch.full((L, E), 0.80, dtype=torch.float32, device=dev)
    # Cold miss expert 10 (keep=0.05), hot miss expert 11 (keep=0.95), coldest resident expert 3 (keep=0.50)
    keep[0, 3] = 0.50
    keep[0, 10] = 0.05
    keep[0, 11] = 0.95
    rule = LearnedEvict(
        keep=keep,
        valid=torch.ones(1, dtype=torch.int32, device=dev),
        target_of_layer=torch.arange(L, dtype=torch.int32, device=dev),
        start_layer=0,
        counters=torch.zeros(3, dtype=torch.int64, device=dev),
        global_rule=True,
        admit_gate=True,
        use_victim_queue=True,
    )
    rule.bind_cache(cache, queue_size=8)

    # Fill all 8 slots of Pool 0 with experts 0..7
    init_ids = torch.arange(8, dtype=torch.int32, device=dev).view(1, 8)
    learned_ensure(cache, 0, init_ids, rule)
    rule.refresh_victims(cache)

    # 1. Cold miss (expert 10, keep=0.05 < coldest resident 0.50) -> MUST be rejected (0 copies, routed to CPU)
    q_cold = torch.tensor([[0, 10]], dtype=torch.int32, device=dev)
    w_cold = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev)
    _, gpu_w, cpu_ids = learned_ensure_hybrid(cache, 0, q_cold, w_cold, rule, max_fetch=2)
    assert cache.num_indices.item() == 0, f"Cold miss should not trigger PCIe copy, got {cache.num_indices.item()}"
    assert cpu_ids[0, 1].item() == 10 and gpu_w[0, 1].item() == 0.0
    assert cache.slot_for_id[0, 3].item() >= 0, "Hot resident expert 3 must not be evicted for cold miss"

    # 2. Hot miss (expert 11, keep=0.95 > coldest resident 0.50) -> MUST be admitted and evict expert 3!
    q_hot = torch.tensor([[0, 11]], dtype=torch.int32, device=dev)
    w_hot = torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev)
    _, gpu_w2, cpu_ids2 = learned_ensure_hybrid(cache, 0, q_hot, w_hot, rule, max_fetch=2)
    assert cache.num_indices.item() == 1, f"Hot miss should trigger 1 PCIe copy, got {cache.num_indices.item()}"
    assert cpu_ids2[0, 1].item() == -1 and gpu_w2[0, 1].item() == 0.5
    assert cache.slot_for_id[0, 11].item() >= 0
    assert cache.slot_for_id[0, 3].item() == -1, "Coldest resident expert 3 should have been evicted"
