"""Tier 2 — SGLang offline inference backend.

Uses the SGLang ``Engine`` class for offline batched generation.
SM-120 safety: ``disable_cuda_graph=True`` by default.
"""

from __future__ import annotations

import sglang as sgl

from ..config import BenchmarkConfig, Precision
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml


def load(
    config: BenchmarkConfig,
    disable_cuda_graph: bool = True,
    mem_fraction: float = 0.85,
) -> tuple[sgl.Engine, float]:
    """Load an SGLang engine. Returns (engine, model_vram_mb)."""
    model_id = config.get_model_id()

    vram_before = measure_vram_nvml()

    kwargs: dict = dict(
        model_path=model_id,
        disable_cuda_graph=disable_cuda_graph,
        mem_fraction_static=mem_fraction,
        dtype="float16",
    )
    if config.precision == Precision.FP8:
        kwargs["quantization"] = "fp8"
        kwargs["dtype"] = "auto"

    engine = sgl.Engine(**kwargs)

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return engine, model_vram_mb


def run(
    config: BenchmarkConfig,
    engine: sgl.Engine,
    model_vram_mb: float,
    prompt_chat: str,
    input_tokens: int,
) -> BenchmarkResult:
    """Run the SGLang benchmark for one (prompt, batch_size) combo."""
    sampling_params = {"max_new_tokens": config.output_tokens, "temperature": 0}
    prompts = [prompt_chat] * config.batch_size

    def generate_fn() -> GenerateOutput:
        outputs = engine.generate(prompts, sampling_params)
        total_tokens = 0
        for o in outputs:
            meta = o.get("meta_info", {})
            if "completion_tokens" in meta:
                total_tokens += meta["completion_tokens"]
            elif "completion_tokens_wo_jump_forward" in meta:
                total_tokens += meta["completion_tokens_wo_jump_forward"]
            else:
                # Rough fallback: estimate from output text
                total_tokens += config.output_tokens
        # SGLang offline batch mode does not expose TTFT
        return GenerateOutput(num_tokens=total_tokens, ttft_ms=None)

    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
