"""Unit tests for opt-in CPU MoE latency/barrier telemetry and host-core reservation layout."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch


def _make_bf16_cache(num_experts: int = 8, h: int = 256, inter: int = 512, seed: int = 41):
    g = torch.Generator().manual_seed(seed)
    gu = (torch.randn(num_experts, 2 * inter, h, generator=g) * 0.1).to(torch.bfloat16)
    dn = (torch.randn(num_experts, h, inter, generator=g) * 0.1).to(torch.bfloat16)
    return SimpleNamespace(
        num_layers=1,
        num_experts=num_experts,
        quant_format="bf16",
        bank_sources={"gate_up": [gu], "down": [dn]},
    )


def test_cpu_moe_log_stats_summary_and_reset(monkeypatch):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    monkeypatch.setenv("FREETOKEN_CPU_MOE_LOG_STATS", "1")
    h, inter, num_experts, top_k, bs = 256, 512, 8, 4, 2
    ex = CpuMoeExecutor(
        _make_bf16_cache(num_experts=num_experts, h=h, inter=inter),
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=4,
        max_tokens=bs,
        device=torch.device("cpu"),
    )
    torch.manual_seed(44)
    ex._io["x"][:bs].copy_((torch.randn(bs, h) * 0.2).to(torch.bfloat16))
    ex._io["ids"][:bs].copy_(torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32))
    ex._io["w"][:bs].fill_(0.25)

    for _ in range(10):
        ex._ext.run(0, bs)

    st = ex.stats_summary()
    assert st["tasks_recorded"] == 10
    assert st["total_tasks"] == 10
    assert st["num_threads"] == 4
    assert isinstance(st["isa_name"], str) and len(st["isa_name"]) > 0
    assert st["submit_to_done_p50_us"] > 0.0
    assert st["submit_to_done_p95_us"] >= st["submit_to_done_p50_us"]
    assert st["mean_active_routes"] == pytest.approx(8.0)
    assert st["mean_active_unique"] == pytest.approx(6.0)

    # Zero-route task does not pollute active stats
    ex._io["ids"][:bs].fill_(-1)
    ex._ext.run(0, bs)
    assert ex.stats_summary()["total_tasks"] == 10

    ex.reset_stats()
    st_after = ex.stats_summary()
    assert st_after["tasks_recorded"] == 0
    assert st_after["total_tasks"] == 0


def test_cpu_moe_log_stats_disabled_by_default(monkeypatch):
    from freetoken.moe.cpu_executor import CpuMoeExecutor

    monkeypatch.delenv("FREETOKEN_CPU_MOE_LOG_STATS", raising=False)
    h, inter, num_experts, top_k, bs = 256, 512, 8, 4, 2
    ex = CpuMoeExecutor(
        _make_bf16_cache(num_experts=num_experts, h=h, inter=inter),
        top_k=top_k,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=2,
        max_tokens=bs,
        device=torch.device("cpu"),
    )
    ex._io["x"][:bs].zero_()
    ex._io["ids"][:bs].copy_(torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]], dtype=torch.int32))
    ex._io["w"][:bs].fill_(0.25)
    ex._ext.run(0, bs)
    st = ex.stats_summary()
    assert st["tasks_recorded"] == 0
    assert st["total_tasks"] == 0


def test_reserve_host_cores_auto_pool_layout(monkeypatch):
    from freetoken.moe import cpu_topology

    monkeypatch.setattr(cpu_topology, "physical_core_cpus", lambda: list(range(16)))
    n0, c0, coord0 = cpu_topology.resolve_auto_pool_layout(0, flag_sync=True, reserve_host_cores=0)
    n1, c1, coord1 = cpu_topology.resolve_auto_pool_layout(0, flag_sync=True, reserve_host_cores=1)
    n2, c2, coord2 = cpu_topology.resolve_auto_pool_layout(0, flag_sync=True, reserve_host_cores=2)
    assert (n0, coord0) == (15, 15)
    assert (n1, coord1) == (14, 14)
    assert (n2, coord2) == (13, 13)
    assert len(c0) == 15 and len(c1) == 14 and len(c2) == 13
