# TensorRT-LLM Setup & Benchmarking Notes — RTX 5070 (SM-120)

**Model**: Qwen/Qwen3-4B-Instruct-2507
**GPU**: NVIDIA GeForce RTX 5070 (12 GB GDDR7, SM-120 Blackwell)
**Driver**: 575.57.08 | CUDA 12.9 (host)
**Date**: 2026-03-04 / 2026-03-05

## Summary

TensorRT-LLM 1.0.0 runs successfully on the RTX 5070 via NVIDIA's official Docker container (`nvcr.io/nvidia/tensorrt-llm/release:1.0.0`). Native pip install is not viable due to dependency conflicts. The setup required multiple iterations to resolve driver compatibility, API changes, and Docker configuration issues.

## What Worked

- **Container**: `nvcr.io/nvidia/tensorrt-llm/release:1.0.0` (based on PyTorch 25.06, CUDA 12.8)
- **TRT-LLM version**: 1.0.0 (PyTorch backend, loads directly from HuggingFace checkpoints)
- **Driver compatibility**: Container requires driver 575+ — matches our 575.57.08
- **Smoke test result**: 68.1 tok/s at batch=1, FP16, short prompt (comparable to vLLM's 66.6 tok/s)

## Docker Run Command

```bash
docker run --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
    -v $(pwd)/results:/workspace/qbench/results \
    -v $(pwd)/data:/workspace/qbench/data \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    qbench-trtllm python scripts/run_tier2_trtllm.py \
        --precision fp16 fp8
```

Key flags:
- `--ipc=host` — required for shared memory (CUDA IPC)
- `--ulimit memlock=-1 --ulimit stack=67108864` — NVIDIA-recommended for PyTorch
- `-v ~/.cache/huggingface:/root/.cache/huggingface` — avoids re-downloading the model (~8 GB)

## Setup Journey (Issues Encountered)

### 1. Native pip install failed

The `.venv-trtllm` venv was broken — `setup_trtllm.sh` installed only PyTorch nightly but the `tensorrt-llm` pip install failed silently (MPI headers / ABI mismatch). The venv had `python` and `torchrun` but no `pip`, `pydantic`, `numpy`, or `tensorrt-llm`.

### 2. Docker not installed

The system had `docker-ce-cli` (client) but not `docker-ce` (engine). Fixed with:
```bash
sudo apt-get install docker-ce docker-ce-rootless-extras
```

### 3. Docker credential helper error

`~/.docker/config.json` had `"credsStore": "desktop"` left over from Docker Desktop. Removing that line fixed `docker pull` failures.

### 4. NVIDIA Container Toolkit missing

`docker run --gpus all` failed with "could not select device driver with capabilities: [[gpu]]". Fixed with:
```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### 5. Docker group permissions

`docker run` requires root or `docker` group membership. Fixed with:
```bash
sudo usermod -aG docker keshav
# Requires logout/login to take effect; use `newgrp docker` for immediate session fix
```

### 6. Building from scratch failed (nvidia/cuda base image)

Original Dockerfile used `nvidia/cuda:12.8.0-devel-ubuntu22.04` and installed deps manually. Failed at multiple stages:

- **Timeout downloading NVIDIA wheels**: Large NVIDIA packages (900 MB+) timed out. Fixed with `ENV UV_HTTP_TIMEOUT=300`.
- **uv can't resolve tensorrt-llm**: The `tensorrt-llm` PyPI package is a stub that downloads from `pypi.nvidia.com` — needed `--extra-index-url https://pypi.nvidia.com/`.
- **uv rejects git URL transitive deps**: tensorrt-llm depends on `etcd3` via a git URL, which uv refuses to resolve as a transitive dependency. Switched to `pip` for tensorrt-llm install.
- **git not installed in container**: The `etcd3` git dep needed git. Added `git` to apt-get.
- **torch version conflict**: tensorrt-llm 1.1.0 (PyPI) requires `torch<=2.9.0,>=2.9.0a0`, but we'd installed torch 2.12.0 nightly for SM-120. Pip tried to download torch 2.9.0 (900 MB) which then timed out.

**Conclusion**: Building from a bare CUDA image is not viable for TRT-LLM. Use the official container.

### 7. Container version compatibility (driver 575 vs 590)

`nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc6` (latest) requires driver 590.44+ (based on PyTorch 25.12 container). Our driver is 575.57.08. Error: "This container was built for NVIDIA Driver Release 590.44 or later".

**Fix**: Use `1.0.0` release which is based on PyTorch 25.06 container (requires driver 575+).

### 8. CUDA init error 3 (without --ipc=host)

Running without `--ipc=host --ulimit memlock=-1 --ulimit stack=67108864` caused "CUDA failed to initialize (error 3)". These flags are required for GPU containers.

### 9. TRT-LLM API changes (1.0 vs older)

- `tensorrt_llm._torch.LLM` is deprecated → use `tensorrt_llm.LLM` directly
- `LLM.save()` no longer exists — TRT-LLM 1.0 uses a PyTorch backend that loads from HuggingFace directly, no separate engine build/save step needed
- `LLM()` constructor accepts `max_batch_size`, `max_input_len`, `max_seq_len` directly

### 10. Dockerfile PLAN.md missing

`pip install -e .` failed because `pyproject.toml` has `readme = "PLAN.md"` which wasn't copied into the container. Fix: skip editable install entirely — the scripts use `sys.path.insert` to find the `qbench` package.

## Final Dockerfile

```dockerfile
FROM nvcr.io/nvidia/tensorrt-llm/release:1.0.0
ENV PYTHONUNBUFFERED=1
WORKDIR /workspace/qbench
COPY pyproject.toml src/ configs/ scripts/ ./
RUN pip install --no-cache-dir pydantic nvidia-ml-py pandas matplotlib accelerate
CMD ["python", "scripts/run_tier2_trtllm.py", "--help"]
```

## .dockerignore (essential)

Without this, Docker sends all venvs (~10+ GB) as build context:
```
.venv/
.venv-*/
results/
data/
.git/
```

## Benchmark Results

### FP16 — Working (10 iterations, 5 warmup, all prompt lengths)

TRT-LLM beats vLLM (eager mode) by **5-9%** across all FP16 configs:

| Batch | Prompt | TRT-LLM tok/s | vLLM tok/s | TRT-LLM Advantage |
|-------|--------|--------------|-----------|-------------------|
| 1     | short  | 70.2         | 66.6      | +5.4% |
| 4     | short  | 270.2        | 254.2     | +6.3% |
| 8     | short  | 534.1        | 497.9     | +7.3% |
| 8     | medium | 519.1        | 475.1     | +9.3% |
| 8     | long   | 484.7        | 443.3     | +9.3% |

TRT-LLM achieves 100% GPU utilization consistently (vs vLLM's 94-97%).

### FP8 — Unsupported on SM-120

```
RuntimeError: Unsupported SM version for FP8 block scaling GEMM
```

TRT-LLM 1.0.0's `fp8_block_scaling_gemm` kernel does not support SM-120 (consumer Blackwell). FP8 support for SM-120 likely exists in TRT-LLM 1.3.0rc2+, but those containers require driver 590+ (our driver is 575.57.08).

This is the same class of issue seen with SGLang's DeepGemm "Unknown recipe" error — FP8 kernel coverage for consumer Blackwell (SM-120) is incomplete across all frameworks except vLLM (which handles FP8 quantization at a higher level).

### Limitation: Batch Size Capped at 8

TRT-LLM's `max_batch_size` was set to 8 for FP16 in the load config. Unlike vLLM which uses PagedAttention to handle arbitrarily large request queues, TRT-LLM pre-allocates based on `max_batch_size`. Testing larger batches would require rebuilding with a higher `max_batch_size`, which may OOM on 12 GB VRAM since TRT-LLM pre-allocates KV cache for all batch slots upfront.

## Key Learnings

1. **Always use NVIDIA's official TRT-LLM container** — building from scratch is a dependency nightmare (torch version pins, NVIDIA index redirects, MPI headers, git URL deps).
2. **Check driver compatibility before pulling containers** — newer containers require newer drivers. Match container version to your driver.
3. **TRT-LLM 1.0+ uses a PyTorch backend** — no engine build step. It loads HF checkpoints directly and optimizes on-the-fly. This is simpler but means first-run warmup includes model compilation.
4. **Mount the HuggingFace cache** — saves ~8 GB download per container run.
5. **SM-120 has known TRT-LLM issues** — kernel occupancy warnings, FP8 unsupported, possible stability issues (see [GitHub #11386](https://github.com/NVIDIA/TensorRT-LLM/issues/11386)).
6. **FP8 on consumer Blackwell is a gap across frameworks** — vLLM is the only engine that successfully runs FP8 on SM-120. Both SGLang (DeepGemm) and TRT-LLM (fp8_block_scaling_gemm) fail. This likely requires driver 590+ and newer framework versions.
7. **TRT-LLM's batch size model differs from vLLM** — TRT-LLM pre-allocates for max_batch_size upfront, whereas vLLM manages KV cache dynamically with PagedAttention. This means vLLM can handle batch=1000 on 12 GB while TRT-LLM is capped at what fits in VRAM at load time.
