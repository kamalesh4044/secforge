from __future__ import annotations

from secforge.config import LoraConfig, ModelConfig, ServeConfig, TrainConfig


def test_model_config_env_override(monkeypatch) -> None:
    monkeypatch.setenv("SECFORGE_MODEL", "Qwen/Qwen2.5-Coder-3B-Instruct")
    monkeypatch.setenv("SECFORGE_MAX_SEQ", "1024")
    monkeypatch.setenv("SECFORGE_4BIT", "0")
    cfg = ModelConfig()
    assert cfg.model_id == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg.max_seq_length == 1024
    assert cfg.load_in_4bit is False


def test_model_config_defaults() -> None:
    cfg = ModelConfig()
    assert cfg.load_in_4bit is True
    assert cfg.bnb_4bit_quant_type == "nf4"
    assert cfg.bnb_4bit_use_double_quant is True


def test_lora_config_contains_qwen_modules() -> None:
    cfg = LoraConfig()
    for module in ("q_proj", "k_proj", "v_proj", "o_proj"):
        assert module in cfg.target_modules


def test_train_config_env_override(monkeypatch) -> None:
    monkeypatch.setenv("SECFORGE_EPOCHS", "3")
    monkeypatch.setenv("SECFORGE_LR", "1e-5")
    cfg = TrainConfig()
    assert cfg.epochs == 3
    assert cfg.learning_rate == 1e-5


def test_serve_config_env_override(monkeypatch) -> None:
    monkeypatch.setenv("SECFORGE_PORT", "9000")
    assert ServeConfig().port == 9000


def test_system_prompt_mentions_scope() -> None:
    from secforge.config import SYSTEM_PROMPT

    assert "authorized" in SYSTEM_PROMPT
    assert "decline" in SYSTEM_PROMPT
