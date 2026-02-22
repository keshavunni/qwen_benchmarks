"""Tier 1b — HuggingFace transformers + torch.compile (inductor backend)."""

from __future__ import annotations

import time

import torch

from ..config import BenchmarkConfig
from ..metrics import BenchmarkResult
from ..runner import run_benchmark
from ..utils.model_loader import load_model
from . import make_generate_fn


def load(config: BenchmarkConfig):
    """Load model and apply torch.compile.

    Returns (model, tokenizer, model_vram_mb, compile_time_s).
    """
    model, tokenizer, model_vram_mb = load_model(config, attn_implementation="eager")
    model.generation_config.cache_implementation = "static"
    
    t0 = time.perf_counter()
    model = torch.compile(model, mode="reduce-overhead")
    compile_time_s = time.perf_counter() - t0

    return model, tokenizer, model_vram_mb, compile_time_s


def run(
    config: BenchmarkConfig,
    model,
    tokenizer,
    model_vram_mb: float,
    prompt_chat: str,
    compile_time_s: float = 0.0,
) -> BenchmarkResult:
    """Run the torch.compile benchmark for one (prompt, batch_size) combo."""
    generate_fn, input_tokens = make_generate_fn(model, tokenizer, config, prompt_chat)
    result = run_benchmark(generate_fn, config, input_tokens, model_vram_mb)
    result.compilation_time_s = compile_time_s
    return result
