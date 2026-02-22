"""Prompt generation and management for benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

from .config import PROMPT_TOKEN_TARGETS, PromptLength

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic"

SYNTHETIC_BASE = "The quick brown fox jumps over the lazy dog. "


def generate_synthetic_prompt(tokenizer, target_tokens: int) -> str:
    """Generate text that tokenizes to approximately *target_tokens*."""
    # Over-generate then truncate to the exact token count
    raw_text = SYNTHETIC_BASE * (target_tokens // 2 + 20)
    token_ids = tokenizer.encode(raw_text, add_special_tokens=False)
    token_ids = token_ids[:target_tokens]
    return tokenizer.decode(token_ids, skip_special_tokens=True)


def build_chat_prompt(tokenizer, content: str) -> str:
    """Wrap raw content in the model's chat template (thinking disabled)."""
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate_all_prompts(tokenizer) -> dict[str, dict]:
    """Generate synthetic prompts for every configured length.

    Returns ``{prompt_length_name: {"text": ..., "chat": ..., "target_tokens": ...}}``.
    """
    prompts: dict[str, dict] = {}
    for length, target in PROMPT_TOKEN_TARGETS.items():
        raw = generate_synthetic_prompt(tokenizer, target)
        chat = build_chat_prompt(tokenizer, raw)
        actual = len(tokenizer.encode(chat))
        prompts[length.value] = {
            "text": raw,
            "chat": chat,
            "target_tokens": target,
            "actual_tokens": actual,
        }
    return prompts


def save_prompts(prompts: dict[str, dict]) -> Path:
    """Persist prompts to data/synthetic/ for reproducibility."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / "prompts.json"
    with open(out, "w") as f:
        json.dump(prompts, f, indent=2)
    return out


def load_prompts() -> dict[str, dict] | None:
    """Load previously saved prompts, or return None."""
    p = DATA_DIR / "prompts.json"
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def get_or_create_prompts(tokenizer) -> dict[str, dict]:
    """Load existing prompts or generate and save new ones."""
    existing = load_prompts()
    if existing is not None:
        return existing
    prompts = generate_all_prompts(tokenizer)
    save_prompts(prompts)
    return prompts
