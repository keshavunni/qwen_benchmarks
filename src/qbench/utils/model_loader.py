"""Unified model loading across precision variants."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..config import BenchmarkConfig, Precision


def _torch_dtype(precision: Precision) -> torch.dtype:
    if precision == Precision.BF16:
        return torch.bfloat16
    # FP16 for fp16; FP8/INT4 models carry their own quantization
    return torch.float16


def load_tokenizer(model_id: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    config: BenchmarkConfig,
    attn_implementation: str = "eager",
) -> tuple[AutoModelForCausalLM, AutoTokenizer, float]:
    """Load model + tokenizer and return (model, tokenizer, model_vram_mb).

    Parameters
    ----------
    config : BenchmarkConfig
    attn_implementation : str
        One of ``"eager"``, ``"sdpa"``, ``"flash_attention_2"``.

    Returns
    -------
    model, tokenizer, model_vram_mb
    """
    model_id = config.get_model_id()
    tokenizer = load_tokenizer(model_id)

    # Measure VRAM before loading
    torch.cuda.reset_peak_memory_stats()
    vram_before = torch.cuda.memory_allocated() / (1024**2)

    kwargs: dict = dict(
        device_map="auto",
        dtype=_torch_dtype(config.precision),
        attn_implementation=attn_implementation,
    )

    # GPTQ / AWQ models are auto-detected by transformers when
    # the model repo contains quantization config
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    vram_after = torch.cuda.memory_allocated() / (1024**2)
    model_vram_mb = vram_after - vram_before

    return model, tokenizer, model_vram_mb
