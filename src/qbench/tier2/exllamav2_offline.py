"""Tier 2 — ExLlamaV2 offline inference backend (experimental).

No official SM-120 (Blackwell) support. INT4 (GPTQ/EXL2) only, batch=1 only.
Wrapped entirely in try/except — returns status="error" on failure.
"""

from __future__ import annotations

from ..config import BenchmarkConfig
from ..metrics import BenchmarkResult, GenerateOutput
from ..runner import run_benchmark
from . import estimate_model_vram, measure_vram_nvml

# Known INT4-GPTQ model for Qwen3-4B (user may need to update this)
DEFAULT_INT4_MODEL = "Qwen/Qwen3-4B-Instruct-2507-GPTQ-Int4"


def load(
    config: BenchmarkConfig,
    model_dir: str | None = None,
) -> tuple:
    """Load an ExLlamaV2 model. Returns (generator, model_vram_mb).

    Raises ImportError or RuntimeError on SM-120 incompatibility.
    """
    from exllamav2 import ExLlamaV2, ExLlamaV2Cache, ExLlamaV2Config, ExLlamaV2Tokenizer
    from exllamav2.generator import ExLlamaV2DynamicGenerator

    model_id = model_dir or DEFAULT_INT4_MODEL

    vram_before = measure_vram_nvml()

    ex_config = ExLlamaV2Config(model_id)
    ex_config.prepare()

    model = ExLlamaV2(ex_config)
    model.load()

    tokenizer = ExLlamaV2Tokenizer(ex_config)
    cache = ExLlamaV2Cache(model, max_seq_len=2048)

    generator = ExLlamaV2DynamicGenerator(
        model=model,
        cache=cache,
        tokenizer=tokenizer,
    )

    vram_after = measure_vram_nvml()
    model_vram_mb = estimate_model_vram(vram_before, vram_after)

    return generator, model_vram_mb


def run(
    config: BenchmarkConfig,
    generator,
    model_vram_mb: float,
    prompt_chat: str,
    input_tokens: int,
) -> BenchmarkResult:
    """Run the ExLlamaV2 benchmark. Batch=1 only."""
    def generate_fn() -> GenerateOutput:
        output = generator.generate(
            prompt=prompt_chat,
            max_new_tokens=config.output_tokens,
            encode_special_tokens=True,
        )
        # Tokenize the output to count tokens accurately
        num_tokens = len(generator.tokenizer.encode(output)[0])
        return GenerateOutput(num_tokens=num_tokens, ttft_ms=None)

    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
