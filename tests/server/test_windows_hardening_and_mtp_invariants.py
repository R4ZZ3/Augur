from __future__ import annotations

import json
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch

from freetoken.engine import graph as graph_mod
from freetoken.server import launch as launch_mod
from freetoken.server.function_call_parser import FunctionCallParser
from freetoken.server.generation import render_messages


class TestWddmFreeMemoryFloor:
    def test_wddm_caps_cuda_free_with_nvml_free(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (15_000_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: 14_700_000_000)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 14_700_000_000

    def test_wddm_keeps_cuda_free_when_lower_than_nvml(self, monkeypatch):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (14_200_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: 14_700_000_000)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 14_200_000_000

    @pytest.mark.parametrize("nvml_val", [None, 0])
    def test_wddm_falls_back_when_nvml_unavailable(self, monkeypatch, nvml_val):
        monkeypatch.setattr(graph_mod, "_is_wddm_platform", lambda: True)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev: (15_000_000_000, 16_000_000_000))
        monkeypatch.setattr(graph_mod, "_nvml_free_memory", lambda _dev: nvml_val)

        assert graph_mod.get_free_memory(torch.device("cuda:0")) == 15_000_000_000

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
    def test_live_windows_nvml_floor_is_positive_and_bounded(self):
        dev = torch.device("cuda:0")
        cuda_free = torch.cuda.mem_get_info(dev)[0]
        nvml_free = graph_mod._nvml_free_memory(dev)
        free = graph_mod.get_free_memory(dev)
        assert free > 0
        assert free <= cuda_free
        if nvml_free is not None:
            assert free == min(cuda_free, nvml_free)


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

    def test_mtp_spec_runner_calls_post_verify_on_eos(self):
        """Regression guard for Strata #9996 class: post_verify must run unconditionally
        on every verify step (including EOS/max_tokens) so draft KV stays synchronized."""
        import inspect
        from freetoken.spec.runner import SpecRunner

        src = inspect.getsource(SpecRunner.verify_step)
        assert "self.proposer.post_verify(batch, out, emitted)" in src
        # Ensure post_verify is not gated behind an EOS / finished check inside verify_step.
        for line in src.splitlines():
            if "post_verify" in line:
                assert not line.lstrip().startswith("if ")
