"""Pure data-shaping helpers shared by the prepare pipeline and training.

These functions must not import torch/transformers so they are trivially
testable in CI without a GPU or a model download.
"""

from __future__ import annotations

import hashlib
import random
from typing import TypeAlias

MIN_CHARS = 20
MAX_CHARS = 12_000

Example: TypeAlias = dict[str, str | None]


def is_usable(ex: Example) -> bool:
    user = (ex.get("user") or "").strip()
    assistant = (ex.get("assistant") or "").strip()
    if not user or not assistant:
        return False
    return MIN_CHARS <= len(user) + len(assistant) <= MAX_CHARS


def dedupe_key(ex: Example) -> str:
    return hashlib.sha1(f"{ex.get('user')}||{ex.get('assistant')}".encode()).hexdigest()


def split_examples(
    examples: list[Example],
    seed: int = 42,
    train_frac: float = 0.95,
) -> tuple[list[Example], list[Example]]:
    if len(examples) < 2:
        return examples, []
    rng = random.Random(seed)
    shuffled = examples[:]
    rng.shuffle(shuffled)
    cut = max(1, int(len(shuffled) * train_frac))
    return shuffled[:cut], shuffled[cut:]


def build_labels(prefix_tokens: list[int], full_tokens: list[int], pad_id: int = -100) -> list[int]:
    """Build training labels that mask everything before the response.

    `prefix_tokens` is the system+user (plus the assistant header, via
    `add_generation_prompt=True`); `full_tokens` is the complete conversation.
    Only the suffix added by the assistant response receives a real label.
    """
    if len(prefix_tokens) >= len(full_tokens) or full_tokens[: len(prefix_tokens)] != prefix_tokens:
        return []
    labels = [pad_id] * len(prefix_tokens)
    labels.extend(full_tokens[len(prefix_tokens) :])
    return labels
