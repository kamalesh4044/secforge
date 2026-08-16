"""QLoRA supervised fine-tuning for SecForge."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from secforge.config import LORA, MODEL, SYSTEM_PROMPT, TRAIN
from secforge.data.format import Example, build_labels
from secforge.log import get_logger

log = get_logger("secforge.train")


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("train", help="Fine-tune with QLoRA.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-train",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default=MODEL.model_id, help="Base model id or local path.")
    parser.add_argument("--train", default="data/processed/train.jsonl", help="Training examples.")
    parser.add_argument("--valid", default="data/processed/valid.jsonl", help="Validation examples.")
    parser.add_argument("--out", default=TRAIN.output_dir, help="Adapter output directory.")
    parser.add_argument("--max-seq", type=int, default=MODEL.max_seq_length)
    parser.add_argument("--epochs", type=int, default=TRAIN.epochs)
    parser.add_argument("--max-steps", type=int, default=TRAIN.max_steps, help="Override epochs (smoke tests).")
    parser.add_argument("--batch", type=int, default=TRAIN.per_device_batch_size)
    parser.add_argument("--grad-acc", type=int, default=TRAIN.gradient_accumulation)
    parser.add_argument("--lr", type=float, default=TRAIN.learning_rate)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization (CPU smoke tests).")
    parser.add_argument("--dtype", default=MODEL.compute_dtype, choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--no-fp16", action="store_true", help="Disable fp16 autocast.")
    return parser


def run(args: argparse.Namespace) -> None:
    train_rows = _read_rows(Path(args.train))
    valid_rows = _read_rows(Path(args.valid))
    if not train_rows:
        log.error("No training examples in %s", args.train)
        sys.exit(1)
    log.info("loaded %d train / %d valid examples", len(train_rows), len(valid_rows))

    tokenizer = _load_tokenizer(args)
    train_ds = _tokenize(tokenizer, train_rows, args.max_seq)
    valid_ds = _tokenize(tokenizer, valid_rows, args.max_seq) if valid_rows else None
    log.info("tokenized %d train / %d valid examples", len(train_ds), len(valid_ds) or 0)
    if not train_ds:
        log.error("No train examples survived tokenization (check max-seq).")
        sys.exit(1)

    model = _load_model(args)
    _attach_lora(model)

    import torch
    from transformers import Trainer, TrainingArguments

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_acc,
        learning_rate=args.lr,
        weight_decay=TRAIN.weight_decay,
        warmup_ratio=TRAIN.warmup_ratio,
        fp16=(not args.no_fp16) and torch.cuda.is_available(),
        bf16=False,
        logging_steps=TRAIN.logging_steps,
        save_steps=TRAIN.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if valid_ds else "no",
        eval_steps=TRAIN.eval_steps,
        seed=TRAIN.seed,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=TRAIN.gradient_checkpointing,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=_make_collate(tokenizer.pad_token_id),
    )
    trainer.train()

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    log.info("adapter saved to %s", args.out)


def _read_rows(path: Path) -> list[Example]:
    if not path.exists():
        return []
    rows: list[Example] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_tokenizer(args: argparse.Namespace):
    from secforge.model import load_tokenizer

    return load_tokenizer(args.model)


def _load_model(args: argparse.Namespace):
    from secforge.model import load_model_for_training

    log.info("loading base model %s (4-bit: %s)", args.model, not args.no_4bit)
    return load_model_for_training(args.model, load_in_4bit=not args.no_4bit, compute_dtype=args.dtype)


def _attach_lora(model):
    from peft import LoraConfig, get_peft_model

    lora_config = LoraConfig(
        r=LORA.r,
        lora_alpha=LORA.lora_alpha,
        lora_dropout=LORA.lora_dropout,
        target_modules=list(LORA.target_modules),
        task_type="CAUSAL_LM",
        bias="none",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.print_trainable_parameters()
    return peft_model


def _tokenize(tokenizer, rows: list[Example], max_seq: int) -> list[dict]:
    out: list[dict] = []
    dropped = 0
    for ex in rows:
        msgs = [
            {"role": "system", "content": (ex.get("system") or SYSTEM_PROMPT)},
            {"role": "user", "content": ex.get("user") or ""},
            {"role": "assistant", "content": ex.get("assistant") or ""},
        ]
        prefix_ids = tokenizer.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        full_ids = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
        labels = build_labels(prefix_ids, full_ids)
        if not labels or len(full_ids) > max_seq:
            dropped += 1
            continue
        out.append(
            {
                "input_ids": full_ids,
                "labels": labels,
                "attention_mask": [1] * len(full_ids),
            }
        )
    if dropped:
        log.info("dropped %d examples (empty response or over %d tokens)", dropped, max_seq)
    return out


def _make_collate(pad_id: int):
    import torch

    def collate(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, labels, attention_mask = [], [], []
        for x in batch:
            pad = max_len - len(x["input_ids"])
            input_ids.append([pad_id] * pad + x["input_ids"])
            labels.append([-100] * pad + x["labels"])
            attention_mask.append([0] * pad + x["attention_mask"])
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attention_mask),
        }

    return collate


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
