"""Central configuration for SecForge training, evaluation, and serving.

Every value can be overridden with an environment variable of the same name,
so a single config can drive both a 4GB laptop (1.5B model) and a Colab T4
(3B/7B model) without editing code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class ModelConfig:
    model_id: str = field(default_factory=lambda: _env("SECFORGE_MODEL", "Qwen/Qwen2.5-Coder-1.5B-Instruct"))
    max_seq_length: int = int(_env("SECFORGE_MAX_SEQ", "2048"))
    load_in_4bit: bool = _env("SECFORGE_4BIT", "1") == "1"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class LoraConfig:
    r: int = int(_env("SECFORGE_LORA_R", "16"))
    lora_alpha: int = int(_env("SECFORGE_LORA_ALPHA", "32"))
    lora_dropout: float = float(_env("SECFORGE_LORA_DROPOUT", "0.05"))
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainConfig:
    output_dir: str = _env("SECFORGE_OUT", "models/secforge-adapter")
    epochs: int = int(_env("SECFORGE_EPOCHS", "2"))
    per_device_batch_size: int = int(_env("SECFORGE_BATCH", "1"))
    gradient_accumulation: int = int(_env("SECFORGE_GRAD_ACC", "4"))
    learning_rate: float = float(_env("SECFORGE_LR", "2e-4"))
    weight_decay: float = float(_env("SECFORGE_WD", "0.01"))
    warmup_ratio: float = float(_env("SECFORGE_WARMUP", "0.03"))
    fp16: bool = _env("SECFORGE_FP16", "1") == "1"
    gradient_checkpointing: bool = True
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    seed: int = 42


@dataclass
class DataConfig:
    data_dir: str = _env("SECFORGE_DATA", "data/processed")
    train_file: str = "train.jsonl"
    valid_file: str = "valid.jsonl"


@dataclass
class ServeConfig:
    model: str = _env("SECFORGE_SERVE_MODEL", "models/secforge-merged")
    host: str = _env("SECFORGE_HOST", "127.0.0.1")
    port: int = int(_env("SECFORGE_PORT", "8000"))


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
