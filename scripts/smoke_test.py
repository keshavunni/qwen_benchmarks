#!/usr/bin/env python3
"""Smoke test — verify the model loads and generates on this GPU."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running without pip install -e .
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from qbench.config import Backend, BenchmarkConfig, Precision
from qbench.prompts import build_chat_prompt
from qbench.utils.compat import print_system_info
from qbench.utils.model_loader import load_model, load_tokenizer


def smoke(precision: Precision, backend: Backend, attn_impl: str) -> bool:
    label = f"{backend.value} / {precision.value}"
    print(f"\n{'=' * 60}")
    print(f"Smoke test: {label}")
    print("=" * 60)

    config = BenchmarkConfig(precision=precision, backend=backend)
    model_id = config.get_model_id()

    try:
        model, tokenizer, vram_mb = load_model(config, attn_implementation=attn_impl)
        print(f"  Model loaded: {model_id} ({vram_mb:.0f} MB)")

        prompt = build_chat_prompt(tokenizer, "Hello, what is 2+2?")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
            )

        generated = tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :],
            skip_special_tokens=True,
        )
        print(f"  Output: {generated[:120]}...")
        print(f"  PASS")

        del model
        torch.cuda.empty_cache()
        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        torch.cuda.empty_cache()
        return False


def main():
    print("=" * 60)
    print("System Information")
    print("=" * 60)
    print_system_info()

    tests = [
        (Precision.FP16, Backend.HF_EAGER, "eager"),
        (Precision.FP16, Backend.HF_SDPA, "sdpa"),
        (Precision.FP8, Backend.HF_EAGER, "eager"),
    ]

    results = {}
    for prec, backend, attn in tests:
        results[f"{backend.value}/{prec.value}"] = smoke(prec, backend, attn)

    print(f"\n{'=' * 60}")
    print("Summary")
    print("=" * 60)
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {name:30s} {status}")

    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
