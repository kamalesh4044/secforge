"""Merge a trained LoRA adapter back into the base model."""

from __future__ import annotations

import argparse

from secforge.config import TRAIN
from secforge.log import get_logger

log = get_logger("secforge.merge")


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("merge", help="Merge the LoRA adapter into the base model.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-merge",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--adapter", default=TRAIN.output_dir, help="Directory produced by secforge-train.")
    parser.add_argument("--out", default="models/secforge-merged", help="Merged model output directory.")
    parser.add_argument("--dtype", default="bf16", choices=["fp16", "bf16", "fp32"])
    return parser


def run(args: argparse.Namespace) -> None:
    import torch
    from peft import AutoPeftModelForCausalLM

    dtype = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.dtype]

    log.info("loading adapter from %s", args.adapter)
    model = AutoPeftModelForCausalLM.from_pretrained(args.adapter, torch_dtype=dtype, device_map="auto")
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    model.config.save_pretrained(args.out)

    try:
        tokenizer = _load_tokenizer(args.adapter)
        tokenizer.save_pretrained(args.out)
    except Exception as exc:  # noqa: BLE001
        log.warning("could not save tokenizer from adapter: %s", exc)

    log.info("merged model saved to %s", args.out)
    log.info("next: secforge chat --model %s", args.out)


def _load_tokenizer(adapter_dir: str):
    from secforge.model import load_tokenizer

    return load_tokenizer(adapter_dir)


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
