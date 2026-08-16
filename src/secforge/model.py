"""Model loading helpers.

Heavy imports (torch, transformers, peft, bitsandbytes) are performed lazily
inside functions so the rest of the package stays importable without a GPU
stack installed.
"""

from __future__ import annotations

from pathlib import Path


def detect_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _torch_dtype(compute_dtype: str):
    import torch

    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[compute_dtype]


def load_tokenizer(path_or_id: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path_or_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model_for_training(model_id: str, load_in_4bit: bool, compute_dtype: str):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    device = detect_device()
    kwargs: dict = {}

    if load_in_4bit and device == "cuda":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_torch_dtype(compute_dtype),
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32

    return AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", **kwargs)


def load_for_inference(path_or_id: str, load_in_4bit: bool, compute_dtype: str):
    import torch
    from transformers import AutoModelForCausalLM

    device = detect_device()
    kwargs: dict = {"device_map": "auto"}
    if load_in_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=_torch_dtype(compute_dtype),
        )
    else:
        kwargs["torch_dtype"] = torch.float16 if device == "cuda" else torch.float32

    if _is_adapter(path_or_id):
        from peft import AutoPeftModelForCausalLM

        return AutoPeftModelForCausalLM.from_pretrained(path_or_id, **kwargs)
    return AutoModelForCausalLM.from_pretrained(path_or_id, **kwargs)


def _is_adapter(path_or_id: str) -> bool:
    if not Path(path_or_id).exists():
        return False
    return (Path(path_or_id) / "adapter_config.json").exists()


def count_parameters(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
