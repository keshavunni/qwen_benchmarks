"""Tier 2 — Modular MAX offline inference backend.

Uses the MAX ``LLM`` class (max.entrypoints) for offline batched generation.

SM-120 limitation: MAX's custom Mojo/MOGG kernels (including RMSNorm)
fail to resolve on SM-120 with ``ValueError: Failed to resolve module
path for 'MOGGKernelAPI'``. This affects ALL precisions on Blackwell
consumer GPUs (RTX 5070/5080/5090). FP8/FP4 additionally require
tcgen05 which doesn't exist on SM-120.

Driver requirement: MAX requires NVIDIA driver >= 580 and CUDA >= 13.0.
"""

from __future__ import annotations

from ..config import BenchmarkConfig, Precision
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml


def load(
    config: BenchmarkConfig,
    max_length: int = 2048,
    max_batch_size: int = 8,
    quantization_encoding: str | None = None,
) -> tuple[object, float]:
    """Load a MAX engine. Returns (llm, model_vram_mb).

    Raises RuntimeError for FP8 on SM-120.
    """
    if config.precision == Precision.FP8:
        raise RuntimeError(
            "MAX FP8 kernels use tcgen05 instruction which is not available "
            "on SM-120 (RTX 5070). See https://github.com/modularml/modular/issues/5707"
        )

    from max.entrypoints.llm import LLM, PipelineConfig

    model_id = config.get_model_id()

    # -- model config --
    model_kwargs: dict = dict(model_path=model_id)
    if max_length is not None:
        model_kwargs["max_length"] = max_length

    # Determine quantization_encoding: explicit arg takes priority,
    # otherwise map precision to MAX's encoding names.
    encoding = quantization_encoding
    if encoding is None and config.precision == Precision.BF16:
        encoding = "bfloat16"
    if encoding:
        model_kwargs["quantization_encoding"] = encoding

    # -- runtime config --
    # Set max_batch_size to avoid the default (512) which OOMs on 12GB.
    runtime_kwargs: dict = dict(max_batch_size=max_batch_size)

    pipeline_kwargs: dict = dict(model=model_kwargs, runtime=runtime_kwargs)

    vram_before = measure_vram_nvml()

    pipeline_config = PipelineConfig(**pipeline_kwargs)
    llm = LLM(pipeline_config)

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return llm, model_vram_mb


def run(
    config: BenchmarkConfig,
    llm: object,
    model_vram_mb: float,
    prompt_text: str,
    input_tokens: int,
) -> BenchmarkResult:
    """Run the MAX benchmark for one (prompt, batch_size) combo.

    MAX generate() returns Sequence[str]. Token counting uses
    output_tokens from config (exact count is set via max_new_tokens).
    """
    prompts = [prompt_text] * config.batch_size

    def generate_fn() -> GenerateOutput:
        outputs = llm.generate(
            prompts,
            max_new_tokens=config.output_tokens,
            use_tqdm=False,
        )
        # generate() returns Sequence[str] — we requested exactly
        # config.output_tokens per prompt, use that as the count.
        # Actual generated tokens may be fewer if EOS is hit early.
        total_tokens = len(outputs) * config.output_tokens
        return GenerateOutput(num_tokens=total_tokens)

    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
