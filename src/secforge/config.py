"""Central configuration for SecForge.

Every value can be overridden with a `SECFORGE_*` environment variable, so a
single config drives a 4 GB laptop (1.5B model) and a Colab T4 (3B/7B model)
without editing code. Importing this module must stay dependency-free so it is
safe to load in tests, CI, and the meta-CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(_env(name, str(default)))


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelConfig:
    model_id: str = field(default_factory=lambda: _env("SECFORGE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    max_seq_length: int = field(default_factory=lambda: _env_int("SECFORGE_MAX_SEQ", 2048))
    load_in_4bit: bool = field(default_factory=lambda: _env_bool("SECFORGE_4BIT", True))
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: str = field(default_factory=lambda: _env("SECFORGE_DTYPE", "fp16"))


@dataclass(frozen=True)
class LoraConfig:
    r: int = field(default_factory=lambda: _env_int("SECFORGE_LORA_R", 16))
    lora_alpha: int = field(default_factory=lambda: _env_int("SECFORGE_LORA_ALPHA", 32))
    lora_dropout: float = field(default_factory=lambda: _env_float("SECFORGE_LORA_DROPOUT", 0.05))
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


@dataclass(frozen=True)
class TrainConfig:
    output_dir: str = field(default_factory=lambda: _env("SECFORGE_OUT", "models/secforge-adapter"))
    epochs: int = field(default_factory=lambda: _env_int("SECFORGE_EPOCHS", 2))
    max_steps: int | None = None
    per_device_batch_size: int = field(default_factory=lambda: _env_int("SECFORGE_BATCH", 1))
    gradient_accumulation: int = field(default_factory=lambda: _env_int("SECFORGE_GRAD_ACC", 4))
    learning_rate: float = field(default_factory=lambda: _env_float("SECFORGE_LR", 2e-4))
    weight_decay: float = field(default_factory=lambda: _env_float("SECFORGE_WD", 0.01))
    warmup_ratio: float = field(default_factory=lambda: _env_float("SECFORGE_WARMUP", 0.03))
    fp16: bool = field(default_factory=lambda: _env_bool("SECFORGE_FP16", True))
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    seed: int = field(default_factory=lambda: _env_int("SECFORGE_SEED", 42))


@dataclass(frozen=True)
class DataConfig:
    data_dir: str = field(default_factory=lambda: _env("SECFORGE_DATA", "data/processed"))
    train_file: str = "train.jsonl"
    valid_file: str = "valid.jsonl"


@dataclass(frozen=True)
class ServeConfig:
    model: str = field(default_factory=lambda: _env("SECFORGE_SERVE_MODEL", "models/secforge-merged"))
    host: str = field(default_factory=lambda: _env("SECFORGE_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _env_int("SECFORGE_PORT", 8000))


SYSTEM_PROMPT = (
    "You are SecForge, a security-focused coding assistant. You help with "
    "learning, CTF and lab scenarios, secure code review, and authorized "
    "security testing. Explain the underlying mechanisms, give concrete code, "
    "and always point out safe practices and mitigations. If a request is "
    "outside authorized testing or would harm a system you do not own, decline "
    "and explain what legitimate scope would look like."
)

MODEL = ModelConfig()
LORA = LoraConfig()
TRAIN = TrainConfig()
DATA = DataConfig()
SERVE = ServeConfig()
