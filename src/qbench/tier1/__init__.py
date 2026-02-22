"""Tier 1 — HuggingFace transformer baselines.

Shared generation logic used by all Tier 1 backend modules.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import torch
from transformers import LogitsProcessor

from ..config import BenchmarkConfig
from ..metrics import GenerateOutput

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


class _TTFTMeasurer(LogitsProcessor):
    """Records the wallclock time of the first forward-pass completion.

    Inserted into ``logits_processor`` for ``model.generate()``.
    The first invocation marks the end of the prefill phase (TTFT).
    """

    def __init__(self):
        self.first_token_time: float | None = None
        self._calls = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self._calls == 0:
            torch.cuda.synchronize()
            self.first_token_time = time.perf_counter()
        self._calls += 1
        return scores


def make_generate_fn(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    config: BenchmarkConfig,
    prompt_chat: str,
) -> tuple[callable, int]:
    """Build a zero-argument generate closure for the benchmark runner.

    Returns ``(generate_fn, input_token_count)``.
    """
    enc = tokenizer(prompt_chat, return_tensors="pt")
    input_ids: torch.Tensor = enc["input_ids"].to(model.device)
    attention_mask: torch.Tensor = enc["attention_mask"].to(model.device)

    if config.batch_size > 1:
        input_ids = input_ids.expand(config.batch_size, -1).contiguous()
        attention_mask = attention_mask.expand(config.batch_size, -1).contiguous()

    input_len = input_ids.shape[1]

    def generate() -> GenerateOutput:
        ttft_measurer = _TTFTMeasurer()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=config.output_tokens,
                do_sample=False,
                logits_processor=[ttft_measurer],
            )

        torch.cuda.synchronize()
        num_new = (outputs.shape[1] - input_len) * outputs.shape[0]

        ttft_ms = None
        if ttft_measurer.first_token_time is not None:
            ttft_ms = (ttft_measurer.first_token_time - t0) * 1000

        return GenerateOutput(num_tokens=num_new, ttft_ms=ttft_ms)

    return generate, input_len
