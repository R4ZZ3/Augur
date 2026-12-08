"""CUDA/HIP toolchain/torch consistency checks.

Standalone on purpose: setup.py and the kernel-cache build backend load this
file by path, so it must not import the freetoken package.
"""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess

ALLOW_MISMATCH_ENV = "FREETOKEN_ALLOW_CUDA_MISMATCH"
_TRUE_VALUES = {"1", "true", "yes", "on"}


def _is_rocm() -> bool:
    import torch
    return getattr(torch.version, "hip", None) is not None


def _nvcc_path() -> str | None:
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME:
        for name in ("nvcc.exe", "nvcc"):
            cand = os.path.join(CUDA_HOME, "bin", name)
            if os.path.isfile(cand):
                return cand
    return shutil.which("nvcc")


def nvcc_release(nvcc: str) -> tuple[int, int] | None:
    try:
        proc = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    match = re.search(r"release (\d+)\.(\d+)", proc.stdout)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def torch_cuda_major() -> int | None:
    import torch

    cuda = getattr(torch.version, "cuda", None)
    return int(cuda.split(".")[0]) if cuda else None


@functools.cache
def check_nvcc_matches_torch() -> None:
    """Preflight CUDA toolkit check: require nvcc >= 13.0 matching torch's CUDA major.

    nvcc-built binaries link libcudart.so.<nvcc major>; at runtime only the
    torch wheel's own CUDA runtime is guaranteed to be loadable.
    """
    if _is_rocm():
        return  # ROCm uses hipcc, not nvcc
    if os.getenv(ALLOW_MISMATCH_ENV, "").strip().lower() in _TRUE_VALUES:
        return
    torch_major = torch_cuda_major()
    if torch_major is None:
        return
    nvcc = _nvcc_path()
    if nvcc is None:
        raise RuntimeError(
            f"CUDA {torch_major}.x nvcc was not found on PATH or CUDA_HOME. "
            f"Augur JIT-compiles CUDA kernels and requires nvcc >= {max(13, torch_major)}.0 "
            f"(install the CUDA {torch_major}.x toolkit or set CUDA_HOME/PATH; "
            f"set {ALLOW_MISMATCH_ENV}=1 to skip this check)."
        )
    release = nvcc_release(nvcc)
    if release is None:
        return
    min_major = max(13, torch_major)
    if release[0] < min_major or release[0] != torch_major:
        import torch

        raise RuntimeError(
            f"nvcc {release[0]}.{release[1]} ({nvcc}) is incompatible: Augur requires "
            f"nvcc >= {min_major}.0 matching torch {torch.__version__} CUDA {torch.version.cuda}. "
            f"Install a CUDA {torch_major}.x toolkit and put its bin/ directory first on PATH "
            f"(or set CUDA_HOME), or set {ALLOW_MISMATCH_ENV}=1 to override."
        )
