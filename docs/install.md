# Install Augur (Windows Native, WSL2, and Linux)

Augur runs natively on **Windows 11 (CUDA 13 + MSVC)**, **WSL2**, and **Linux x86_64**.

> **Using a coding agent?** Point your agent at [`AGENTS.md`](../AGENTS.md) and it will check your GPU, pick the right tier, install dependencies, and run an apples-to-apples benchmark automatically.

---

## Requirements

- **GPU:** NVIDIA RTX / datacenter GPU, driver r580+ (CUDA 13)
- **CUDA Toolkit:** `nvcc >= 13.0` on `PATH` (or `CUDA_HOME` set) for JIT CUDA kernels
- **Python:** 3.10 to 3.13 (3.12 recommended)
- **Host RAM:** 32 GB+ for Inkling 2 Mini or Qwen4-35B-A3B-NVFP4 with `--ple-backend disk` (`21.7 GiB` process RAM on Native Windows); 48 to 64 GB+ for pinned-PLE Qwen4-NVFP4, Qwen4-FP8 (`31.9 GiB` with `--ple-backend disk`), or Qwen3.6-35B-A3B-FP8

---

## Option A: Native Windows (Zero WSL2, Recommended on Windows)

Native Windows runs the full Track 1 lossless stack with `triton-windows` and MSVC-compiled AVX-512/AVX2 CPU MoE kernels (no `flashinfer` or `sgl_kernel` required, and faster than WSL2 in our RTX 4080 benchmarks).

1. Install **Visual Studio 2022 Build Tools** ("Desktop development with C++", `MSVC 14.4x`; see note below if using VS 2026) and **Miniconda / Miniforge**.
2. Create a clean Python 3.12 environment with CUDA 13 `nvcc` and PyTorch cu130:

```powershell
conda create -y -p E:\envs\augur-win python=3.12
conda activate E:\envs\augur-win
conda install -y -c nvidia/label/cuda-13.0.0 cuda-nvcc cuda-cudart-dev
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install "triton-windows>=3.6,<3.10" flashlib==0.4.0 apache-tvm-ffi==0.1.13.post3
```

3. Build and install Augur from an **x64 Native Tools Command Prompt for VS** (or after running `vcvars64.bat`):

```cmd
git clone https://github.com/R4ZZ3/Augur.git && cd Augur
set DISTUTILS_USE_SDK=1
pip install --no-build-isolation -e .
```

4. Verify:

```powershell
python -m freetoken.cli --version
```

---

## Option B: Linux / WSL2

```bash
git clone https://github.com/R4ZZ3/Augur.git && cd Augur
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[accel]"
```

If you use conda/pip instead of `uv`:

```bash
conda create -y -n augur python=3.12 && conda activate augur
conda install -y -c nvidia/label/cuda-13.0.0 cuda-nvcc cuda-cudart-dev
pip install --no-build-isolation -e ".[accel]"
```

### WSL2 / Windows Notes

- **Check `nvcc --version`:** Ubuntu's default `apt` toolkit is CUDA 12.x, which will fail Augur's CUDA 13 preflight check. Ensure CUDA 13 `nvcc` is first on `PATH` (or set `CUDA_HOME`).
- **Native Windows VS 2026 (`MSVC 14.51`) + `cuda-nvcc 13.0.48` build crash:** Visual Studio 2026's `MSVC 14.51` toolset is rejected by CUDA 13.0 `host_config.h`, and even with `NVCC_APPEND_FLAGS=-allow-unsupported-compiler`, `cudafe++` can crash with `0xC0000005 (ACCESS_VIOLATION)` compiling `locked_fetch_io.cu` and `gpu_sync_io.cu`. Install the VS 2022 `MSVC 14.44` side-by-side toolset and initialize your build shell with `vcvars64.bat -vcvars_ver=14.44`, build inside WSL2/Linux, or upgrade the conda toolkit to **CUDA `13.5+`** (`cuda-nvcc 13.5.79` + `cuda-cudart-dev 13.5.76` + `NVCC_APPEND_FLAGS=-allow-unsupported-compiler`), which is now verified on VS 2026 `MSVC 14.51` (compiling all 12 `.cp312-win_amd64.pyd` extensions cleanly with zero `cudafe++` crash).
- **WDDM VRAM safety:** Augur automatically detects Windows and WSL2 and caps `--moe-cache-auto` at `0.86` (`0.84` on `<= 12 GB` GPUs) to avoid silent WDDM shared-RAM paging. Set `FREETOKEN_ALLOW_WDDM_OVERCOMMIT=1` only if you want to override this.
- **Pinned host RAM:** On 64 GB RAM machines running Qwen4-35B-A3B-NVFP4 with `--ple-backend pinned`, set `FREETOKEN_PIN_BUDGET_GB=44` (`35` for Qwen4-FP8 with `--ple-backend disk`; `32` for Inkling 2 Mini or Qwen3.6). On **32 GB RAM** machines running Qwen4-35B-A3B-NVFP4, pass `--ple-backend disk --pin-budget-gb 24` (now supported natively on Windows, WSL2, and Linux; uses only `~21.7 GiB` total process RAM).
- **Disk cache on WSL2:** Set `HF_HUB_CACHE=/mnt/e/hf_cache` (or another spacious drive) so 40 GB checkpoints do not fill `C:`.

---

## Reproduce in 5 Minutes (One-Command A/B)

Once installed, run a matched Plain LRU vs. Augur Track 1 benchmark with one command:

```bash
# Single-repo Qwen4-NVFP4 (bundled 1207 MTP k=4 + native MTP predictor, zero extra draft download):
python scripts/bench_ab.py \
  --preset qwen4-mtp \
  --model RadixArk/Qwen4-35B-A3B-NVFP4
# Add --ple-backend disk --pin-budget-gb 24 on 32 GB RAM PCs!
```

Pretrained predictors (`FREETOKEN_SPEC_PREDICTOR=auto`) download and cache automatically from Hugging Face. See [`AGENTS.md`](../AGENTS.md) for GPU-tier launch commands (8 GB to 32 GB+).
