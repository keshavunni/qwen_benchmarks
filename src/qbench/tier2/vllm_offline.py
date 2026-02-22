"""Tier 2 — vLLM offline inference backend.

Uses the vLLM ``LLM`` class for offline batched generation.
SM-120 safety: ``enforce_eager=True`` by default (disables CUDA graphs).
"""

from __future__ import annotations

from vllm import LLM, SamplingParams

from ..config import BenchmarkConfig, Precision
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml


def load(
    config: BenchmarkConfig,
    enforce_eager: bool = True,
    max_model_len: int = 2048,
    gpu_memory_utilization: float = 0.85,
) -> tuple[LLM, float]:
    """Load a vLLM engine. Returns (llm, model_vram_mb)."""
    model_id = config.get_model_id()

    vram_before = measure_vram_nvml()

    kwargs: dict = dict(
        model=model_id,
        enforce_eager=enforce_eager,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype="float16",
    )
    if config.precision == Precision.FP8:
        kwargs["quantization"] = "fp8"
        kwargs["dtype"] = "auto"

    llm = LLM(**kwargs)

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return llm, model_vram_mb


def run(
    config: BenchmarkConfig,
    llm: LLM,
    model_vram_mb: float,
    prompt_chat: str,
) -> BenchmarkResult:
    """Run the vLLM benchmark for one (prompt, batch_size) combo."""
    sampling_params = SamplingParams(
        max_tokens=config.output_tokens,
        temperature=0,
    )
    prompts = [prompt_chat] * config.batch_size

    # Count input tokens from the first prompt
    input_tokens = len(llm.get_tokenizer().encode(prompt_chat))

    def generate_fn() -> GenerateOutput:
        outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

        # Extract TTFT if available (vLLM v0.14+)
        ttft_ms = None
        try:
            first = outputs[0]
            if hasattr(first, "metrics") and first.metrics is not None:
                if hasattr(first.metrics, "first_token_time") and first.metrics.first_token_time:
                    ttft_ms = first.metrics.first_token_time * 1000
        except (AttributeError, IndexError):
            pass

        return GenerateOutput(num_tokens=total_tokens, ttft_ms=ttft_ms)

    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
