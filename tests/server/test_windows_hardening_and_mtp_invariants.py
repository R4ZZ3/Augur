from __future__ import annotations

import ctypes
import json
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch

from freetoken.engine import graph as graph_mod
from freetoken.server import launch as launch_mod
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.generation import render_messages
from freetoken.spec.proposer import SpecProposal
from freetoken.spec.runner import SpecRunner


class TestWddmFreeMemoryFloor:
    def test_wddm_caps_cuda_free_with_nvml_free(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (15_000_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: 14_700_000_000)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 14_700_000_000

    def test_wddm_respects_nvml_zero_free(self, monkeypatch):
        """A valid NVML reading of 0 bytes free must cap cuda_free to 0, not fall back."""
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (500_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: 0)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 0

    def test_wddm_keeps_cuda_free_when_lower_than_nvml(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (14_200_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: 14_700_000_000)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 14_200_000_000

    def test_wddm_falls_back_when_nvml_unavailable(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (15_000_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: None)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 15_000_000_000

    def test_nvml_rejects_unverified_ordinal_on_remapped_or_multi_gpu(self, monkeypatch):
        """When UUID lookup fails, never blindly map CUDA ordinal to NVML index under
        CUDA_VISIBLE_DEVICES or multi-GPU hosts."""
        fake_lib = MagicMock()
        fake_lib.nvmlDeviceGetHandleByUUID.return_value = 6  # NVML_ERROR_NOT_FOUND

        def _count_two(ptr):
            ptr._obj.value = 2
            return 0

        fake_lib.nvmlDeviceGetCount_v2.side_effect = _count_two
        monkeypatch.setattr(graph_mod, "_load_nvml", lambda: fake_lib)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: types.SimpleNamespace(uuid="deadbeef-0000-0000-0000-000000000000"),
        )

        # Case 1: CUDA_VISIBLE_DEVICES set -> must return None (no unverified index lookup)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        assert graph_mod._nvml_free_memory(torch.device("cuda:0")) is None
        fake_lib.nvmlDeviceGetHandleByIndex_v2.assert_not_called()

        # Case 2: Multi-GPU (NVML reports 2 GPUs) -> must return None
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert graph_mod._nvml_free_memory(torch.device("cuda:0")) is None
        fake_lib.nvmlDeviceGetHandleByIndex_v2.assert_not_called()

        # Case 3: Single physical GPU (NVML=1, CUDA=1) -> safe verified fallback to index 0
        def _count_one(ptr):
            ptr._obj.value = 1
            return 0

        def _get_mem(_handle, mem_ptr):
            mem_ptr._obj.total = 16_000_000_000
            mem_ptr._obj.free = 12_345_000_000
            mem_ptr._obj.used = 3_655_000_000
            return 0

        fake_lib.nvmlDeviceGetCount_v2.side_effect = _count_one
        fake_lib.nvmlDeviceGetHandleByIndex_v2.return_value = 0
        fake_lib.nvmlDeviceGetMemoryInfo.side_effect = _get_mem
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        assert graph_mod._nvml_free_memory(torch.device("cuda:0")) == 12_345_000_000

    def test_non_wddm_skips_nvml(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: False)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (15_000_000_000, 16_000_000_000))
        called = False

        def _boom(_dev):
            nonlocal called
            called = True
            return 1

        monkeypatch.setattr(graph_mod, "_nvml_free_memory", _boom)
        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 15_000_000_000
        assert not called

    @pytest.mark.skipif(sys.platform != "win32" or not torch.cuda.is_available(), reason="Windows CUDA live check")
    def test_live_windows_nvml_floor_is_bounded(self):
        dev = torch.device("cuda:0")
        total = torch.cuda.mem_get_info(dev)[1]
        free = graph_mod.get_free_memory(dev)
        assert 0 <= free <= total


class TestWindowsBackgroundPriorityGuard:
    def test_non_windows_noop(self, monkeypatch):
        monkeypatch.setattr(launch_mod.sys, "platform", "linux")
        assert launch_mod._leave_background_priority_windows() is False

    def test_windows_calls_set_priority_class(self, monkeypatch):
        monkeypatch.setattr(launch_mod.sys, "platform", "win32")
        fake_kernel32 = MagicMock()
        fake_kernel32.GetCurrentProcess.return_value = 0x1234
        fake_kernel32.SetPriorityClass.return_value = 1
        fake_ctypes = types.SimpleNamespace(windll=types.SimpleNamespace(kernel32=fake_kernel32))
        with patch.dict(sys.modules, {"ctypes": fake_ctypes}):
            assert launch_mod._leave_background_priority_windows() is True
        fake_kernel32.GetCurrentProcess.assert_called_once_with()
        fake_kernel32.SetPriorityClass.assert_called_once_with(0x1234, 0x00200000)

    def test_windows_exception_is_swallowed(self, monkeypatch):
        monkeypatch.setattr(launch_mod.sys, "platform", "win32")
        fake_kernel32 = MagicMock()
        fake_kernel32.GetCurrentProcess.side_effect = OSError("access denied")
        fake_ctypes = types.SimpleNamespace(windll=types.SimpleNamespace(kernel32=fake_kernel32))
        with patch.dict(sys.modules, {"ctypes": fake_ctypes}):
            assert launch_mod._leave_background_priority_windows() is False


class TestQwen4ToolCallAndMtpInvariants:
    def test_qwen3_coder_boolean_roundtrip_normalizes_json(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Edit a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "dry_run": {"type": "boolean"},
                            "count": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        raw = (
            "<tool_call>\n<function=edit_file>\n"
            "<parameter=path>\nfoo.py\n</parameter>\n"
            "<parameter=dry_run>\ntrue\n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        parser = FunctionCallParser(tools, "qwen3_coder")
        parsed = parser.parse_non_stream(raw)
        assert len(parsed.calls) == 1
        assert parsed.calls[0].name == "edit_file"
        assert json.loads(parsed.calls[0].parameters) == {
            "path": "foo.py",
            "dry_run": True,
            "count": 3,
        }

        rendered = render_messages(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Plan",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": parsed.calls[0].parameters,
                            },
                        }
                    ],
                }
            ]
        )
        assert rendered[0]["tool_calls"][0]["function"]["arguments"] == {
            "path": "foo.py",
            "dry_run": True,
            "count": 3,
        }

    @pytest.mark.parametrize("case", ["eos_token", "max_tokens_full_accept", "partial_reject"])
    def test_mtp_spec_runner_calls_post_verify_behaviorally(self, monkeypatch, case):
        """Behavioral regression test for Strata #9996 class: verify_step must invoke
        proposer.post_verify unconditionally on EOS, full accept (max_tokens), and
        partial rejection with the exact emitted tokens."""
        from freetoken.spec import runner as runner_mod

        runner = object.__new__(SpecRunner)
        runner.k = 3
        runner.timing = None
        runner._host = torch.zeros(2, 5, dtype=torch.int64)
        proposer = MagicMock()
        proposer.feature_sink.return_value = None
        runner.proposer = proposer

        eos_id = 151645
        if case == "eos_token":
            expected_out = torch.tensor([[eos_id, 0, 0, 0]], dtype=torch.int64)
            expected_emitted = torch.tensor([0], dtype=torch.int64)
        elif case == "max_tokens_full_accept":
            expected_out = torch.tensor([[11, 12, 13, 14]], dtype=torch.int64)
            expected_emitted = torch.tensor([3], dtype=torch.int64)
        else:
            expected_out = torch.tensor([[11, 99, 0, 0]], dtype=torch.int64)
            expected_emitted = torch.tensor([1], dtype=torch.int64)

        runner._proposal = SpecProposal(torch.tensor([[11, 12, 13]], dtype=torch.int64))

        fake_engine = types.SimpleNamespace(
            decode_hooks=None,
            sampler=MagicMock(),
            stream=MagicMock(),
            forward_logits=lambda _batch: torch.zeros(4, 16),
        )
        runner.engine = fake_engine

        monkeypatch.setattr(runner_mod, "reject", lambda *a, **kw: (expected_out, expected_emitted))
        monkeypatch.setattr(torch.cuda, "Event", lambda: MagicMock())

        batch = types.SimpleNamespace(
            size=1,
            input_ids=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
            features=None,
        )
        res = runner.verify_step(batch, sample_args=MagicMock())
        proposer.post_verify.assert_called_once()
        called_batch, called_out, called_emitted = proposer.post_verify.call_args.args
        assert called_batch is batch
        assert torch.equal(called_out, expected_out)
        assert torch.equal(called_emitted, expected_emitted)
        assert torch.equal(res.next_tokens_gpu, expected_out)
