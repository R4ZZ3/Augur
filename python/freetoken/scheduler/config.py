from __future__ import annotations

import sys
from dataclasses import dataclass, field

from freetoken.engine import EngineConfig


def _get_pid_suffix() -> str:
    import os

    return f".pid={os.getpid()}"


def zmq_local_addr(idx: int, suffix: str) -> str:
    if sys.platform != "win32":
        return f"ipc:///tmp/freetoken_{idx}{suffix}"
    # Windows libzmq has no ipc:// transport; derive deterministic loopback TCP ports
    # from the parent PID embedded in suffix so spawned workers match the server.
    try:
        pid = int(suffix.rsplit("=", 1)[-1])
    except ValueError:
        pid = sum(ord(c) for c in suffix)
    # Keep ports in 32000..47000 (below Windows Hyper-V/WSL excluded ranges in 49152..65535).
    port = 32000 + (pid % 3000) * 5 + idx
    return f"tcp://127.0.0.1:{port}"


@dataclass(frozen=True)
class SchedulerConfig(EngineConfig):
    max_extend_tokens: int = 8192
    cache_type: str = "radix"
    offline_mode: bool = False
    decode_log_interval: int = 40
    special_token_ckpt: bool = False

    # networking config
    _unique_suffix: str = field(default_factory=_get_pid_suffix)

    @property
    def zmq_backend_addr(self) -> str:
        return zmq_local_addr(0, self._unique_suffix)

    @property
    def zmq_detokenizer_addr(self) -> str:
        return zmq_local_addr(1, self._unique_suffix)

    @property
    def zmq_scheduler_broadcast_addr(self) -> str:
        return zmq_local_addr(2, self._unique_suffix)

    @property
    def max_forward_len(self) -> int:
        return self.max_extend_tokens

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return True
