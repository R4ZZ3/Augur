"""Wall time of the parts of one speculative step (research, off by default).

FREETOKEN_SPEC_TIMING=<file>: the runner marks the start and end of the draft, of the route
predictor and of the verify forward, and writes one JSON line per verify step. Every mark waits
for the device, so the parts add up to the step, but the step itself gets slower: the draft and
the copies no longer overlap host work. Use the file for the split, not for tokens per second.
"""
from __future__ import annotations

import json
import os
import time

import torch


class StepTiming:
    def __init__(self, path: str) -> None:
        self.file = open(path, "a", buffering=1)
        self.marks: dict[str, float] = {}

    @classmethod
    def from_env(cls) -> "StepTiming | None":
        path = os.environ.get("FREETOKEN_SPEC_TIMING")
        return cls(path) if path else None

    def mark(self, name: str) -> None:
        torch.cuda.synchronize()
        self.marks[name] = time.perf_counter()

    def write(self, **values) -> None:
        self.file.write(json.dumps({**self.marks, **values}) + "\n")
