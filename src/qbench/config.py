"""Benchmark configuration models."""

from __future__ import annotations

import uuid
from enum import Enum

from pydantic import BaseModel, Field


class Precision(str, Enum):
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT4_GPTQ = "int4-gptq"
    INT4_AWQ = "int4-awq"


class Backend(str, Enum):
    HF_EAGER = "hf-eager"
    HF_COMPILE = "hf-compile"
    HF_SDPA = "hf-sdpa"
    HF_OPTIMUM = "hf-optimum"
    VLLM = "vllm"
    TRTLLM = "trtllm"
    SGLANG = "sglang"
    EXLLAMAV2 = "exllamav2"
    MODULAR = "modular"
    CUBLAS_GEMM = "cublas-gemm"


class PromptLength(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


PROMPT_TOKEN_TARGETS = {
    PromptLength.SHORT: 100,
    PromptLength.MEDIUM: 500,
    PromptLength.LONG: 1500,
}

DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"

# Model IDs per precision (only FP8 has a distinct official variant)
MODEL_IDS: dict[Precision, str] = {
    Precision.FP16: DEFAULT_MODEL_ID,
    Precision.BF16: DEFAULT_MODEL_ID,
    Precision.FP8: "Qwen/Qwen3-4B-Instruct-2507-FP8",
}

# Max safe batch sizes per precision on 12 GB VRAM
MAX_BATCH_SIZES: dict[Precision, int] = {
    Precision.FP16: 8,
    Precision.BF16: 8,
    Precision.FP8: 32,
    Precision.INT4_GPTQ: 64,
    Precision.INT4_AWQ: 64,
}

# Default batch sizes to sweep per precision
BATCH_SIZES: dict[Precision, list[int]] = {
    Precision.FP16: [1, 4, 8],
    Precision.BF16: [1, 4, 8],
    Precision.FP8: [1, 4, 8, 16, 32],
    Precision.INT4_GPTQ: [1, 4, 8, 16, 32, 64],
    Precision.INT4_AWQ: [1, 4, 8, 16, 32, 64],
}

# Tier 2 batch sizes — different from Tier 1 to match engine sweet spots
TIER2_BATCH_SIZES: dict[Precision, list[int]] = {
    Precision.FP16: [1, 4, 8],
    Precision.BF16: [1, 4, 8],
    Precision.FP8: [1, 8, 32, 64],
}


class BenchmarkConfig(BaseModel):
    model_id: str = DEFAULT_MODEL_ID
    precision: Precision = Precision.FP16
    backend: Backend = Backend.HF_EAGER
    prompt_length: PromptLength = PromptLength.MEDIUM
    output_tokens: int = 128
    batch_size: int = 1
    num_warmup: int = 5
    num_iterations: int = 20
    device: str = "cuda:0"
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])

    def get_model_id(self) -> str:
        """Return the HuggingFace model ID for the configured precision."""
        if self.model_id != DEFAULT_MODEL_ID:
            return self.model_id
        return MODEL_IDS.get(self.precision, self.model_id)
