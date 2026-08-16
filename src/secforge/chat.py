"""Interactive chat with a SecForge model (merged or adapter)."""

from __future__ import annotations

import argparse

from secforge.config import SYSTEM_PROMPT
from secforge.log import get_logger

log = get_logger("secforge.chat")


def register(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("chat", help="Chat with a SecForge model.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-chat",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="models/secforge-merged", help="Merged model or adapter dir.")
    parser.add_argument("--system", default=SYSTEM_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization.")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    return parser


def run(args: argparse.Namespace) -> None:
    from secforge.model import load_for_inference, load_tokenizer

    log.info("loading %s", args.model)
    tokenizer = load_tokenizer(args.model)
    model = load_for_inference(args.model, load_in_4bit=not args.no_4bit, compute_dtype=args.dtype)

    history: list[dict] = [{"role": "system", "content": args.system}]
    print("SecForge ready. Type /quit to exit, /clear to reset the conversation.\n")

    while True:
        user_input = input("you> ").strip()
        if user_input.lower() in {"/quit", "/exit", "/q"}:
            break
        if user_input.lower() in {"/clear", "/new"}:
            history = [{"role": "system", "content": args.system}]
            print("(conversation reset)\n")
            continue
        if not user_input:
            continue

        history.append({"role": "user", "content": user_input})
        print("secforge> ", end="", flush=True)
        reply = _generate(model, tokenizer, history, args)
        print(reply + "\n")
        history.append({"role": "assistant", "content": reply})

    print("\nbye.")


def _generate(model, tokenizer, history: list[dict], args: argparse.Namespace) -> str:
    import torch

    input_ids = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True)
    tensors = torch.tensor([input_ids])
    gen = model.generate(
        tensors,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        do_sample=True,
        top_p=0.9,
        pad_token_id=tokenizer.pad_token_id,
    )
    generated = gen[0, len(input_ids) :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
