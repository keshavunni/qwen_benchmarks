"""Tier 2 — TensorRT-LLM offline inference backend.

TRT-LLM 1.0+ uses a PyTorch backend that loads directly from HuggingFace
checkpoints — no separate engine build/save step needed.
"""

from __future__ import annotations

from ..config import BenchmarkConfig, Precision
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml


def _max_batch_for_precision(precision: Precision) -> int:
    """Conservative max batch size for 12GB VRAM."""
    if precision == Precision.FP8:
        return 64
    return 8


def load(
    config: BenchmarkConfig,
    engine_dir=None,
    auto_build: bool = True,
) -> tuple:
    """Load a TRT-LLM model directly from HuggingFace.

    Returns (llm, model_vram_mb).
    """
    from tensorrt_llm import LLM as TrtLLM

    model_id = config.get_model_id()
    max_batch = _max_batch_for_precision(config.precision)

    dtype = "float16"
    if config.precision == Precision.FP8:
        dtype = "fp8"

    vram_before = measure_vram_nvml()

    llm = TrtLLM(
        model=model_id,
        dtype=dtype,
        max_batch_size=max_batch,
        max_input_len=2048,
        max_seq_len=2048 + 256,
    )

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return llm, model_vram_mb


def build_engine(config: BenchmarkConfig, output_dir=None):
    """No-op for TRT-LLM 1.0+ PyTorch backend (kept for script compatibility)."""
    print("  TRT-LLM 1.0+ uses PyTorch backend — no separate engine build needed.")
    return None


def run(
    config: BenchmarkConfig,
    llm,
    model_vram_mb: float,
    prompt_chat: str,
    input_tokens: int,
) -> BenchmarkResult:
    """Run the TRT-LLM benchmark for one (prompt, batch_size) combo."""
    from tensorrt_llm import SamplingParams

    sampling_params = SamplingParams(
        max_tokens=config.output_tokens,
        temperature=0,
    )
    prompts = [prompt_chat] * config.batch_size

    def generate_fn() -> GenerateOutput:
        outputs = llm.generate(prompts, sampling_params=sampling_params)
        total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        return GenerateOutput(num_tokens=total_tokens, ttft_ms=None)

    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
