"""Tier 1a — HuggingFace transformers in eager mode (no compilation, no fused attention)."""

from __future__ import annotations

from ..config import BenchmarkConfig
from ..metrics import BenchmarkResult
from ..runner import run_benchmark
from ..utils.model_loader import load_model
from . import make_generate_fn


def load(config: BenchmarkConfig):
    """Load model with eager attention implementation."""
    return load_model(config, attn_implementation="eager")


def run(
    config: BenchmarkConfig,
    model,
    tokenizer,
    model_vram_mb: float,
    prompt_chat: str,
) -> BenchmarkResult:
    """Run the eager-mode benchmark for one (prompt, batch_size) combo."""
    generate_fn, input_tokens = make_generate_fn(model, tokenizer, config, prompt_chat)
    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
