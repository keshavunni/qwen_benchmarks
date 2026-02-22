"""Tier 2 — TensorRT-LLM offline inference backend.

Requires an engine build step (HF checkpoint -> TRT-LLM checkpoint -> TRT engine).
Engines are cached in ``data/trtllm_engines/<precision>/`` to avoid expensive rebuilds.
"""

from __future__ import annotations

from pathlib import Path

from ..config import BenchmarkConfig, Precision
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml

# Default cache directory for built engines
ENGINE_CACHE_DIR = Path(__file__).resolve().parents[3] / "data" / "trtllm_engines"


def _max_batch_for_precision(precision: Precision) -> int:
    """Conservative max batch size for engine build on 12GB VRAM."""
    if precision == Precision.FP8:
        return 64
    return 8


def build_engine(
    config: BenchmarkConfig,
    output_dir: Path | None = None,
    max_input_len: int = 2048,
    max_output_len: int = 256,
) -> Path:
    """Build a TRT-LLM engine from a HuggingFace checkpoint.

    Skips the build if the engine directory already exists and contains
    a valid engine file.
    """
    from tensorrt_llm import BuildConfig
    from tensorrt_llm._torch import LLM as TrtLLM

    precision = config.precision
    engine_dir = output_dir or (ENGINE_CACHE_DIR / precision.value)

    # Check for cached engine
    if engine_dir.exists() and (any(engine_dir.glob("*.engine")) or any(engine_dir.glob("rank*"))):
        print(f"  Using cached TRT-LLM engine: {engine_dir}")
        return engine_dir

    engine_dir.mkdir(parents=True, exist_ok=True)
    model_id = config.get_model_id()
    max_batch = _max_batch_for_precision(precision)

    print(f"  Building TRT-LLM engine for {model_id} ({precision.value})...")
    print(f"  max_batch_size={max_batch}, max_input_len={max_input_len}")

    build_config = BuildConfig(
        max_batch_size=max_batch,
        max_input_len=max_input_len,
        max_seq_len=max_input_len + max_output_len,
    )

    dtype = "float16"
    if precision == Precision.FP8:
        dtype = "fp8"

    llm = TrtLLM(
        model=model_id,
        dtype=dtype,
        build_config=build_config,
    )
    llm.save(str(engine_dir))
    del llm

    print(f"  Engine saved to: {engine_dir}")
    return engine_dir


def load(
    config: BenchmarkConfig,
    engine_dir: Path | None = None,
    auto_build: bool = True,
) -> tuple:
    """Load a TRT-LLM engine. Builds it first if needed.

    Returns (llm, model_vram_mb).
    """
    from tensorrt_llm._torch import LLM as TrtLLM

    resolved_dir = engine_dir or (ENGINE_CACHE_DIR / config.precision.value)

    # Build if directory doesn't exist or is empty
    if auto_build and (not resolved_dir.exists() or not any(resolved_dir.iterdir())):
        resolved_dir = build_engine(config, resolved_dir)

    vram_before = measure_vram_nvml()

    llm = TrtLLM(model=str(resolved_dir))

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return llm, model_vram_mb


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
