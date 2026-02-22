"""Tier 1c — HuggingFace transformers with SDPA (Scaled Dot-Product Attention)."""

from __future__ import annotations

from ..config import BenchmarkConfig
from ..metrics import BenchmarkResult
from ..runner import run_benchmark
from ..utils.model_loader import load_model
from . import make_generate_fn


def load(config: BenchmarkConfig):
    """Load model with SDPA attention implementation."""
    return load_model(config, attn_implementation="sdpa")


def run(
    config: BenchmarkConfig,
    model,
    tokenizer,
    model_vram_mb: float,
    prompt_chat: str,
) -> BenchmarkResult:
    """Run the SDPA benchmark for one (prompt, batch_size) combo."""
    generate_fn, input_tokens = make_generate_fn(model, tokenizer, config, prompt_chat)
    return run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
