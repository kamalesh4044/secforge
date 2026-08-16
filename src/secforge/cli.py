"""SecForge meta CLI: one entry point for every command."""

from __future__ import annotations

import argparse
import sys

from secforge.__version__ import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge",
        description="Fine-tune a small, security-focused coding LLM with QLoRA.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    from secforge.chat import register as register_chat
    from secforge.data.prepare import register as register_prepare
    from secforge.evaluate import register as register_eval
    from secforge.merge import register as register_merge
    from secforge.serve.runtime import register as register_serve
    from secforge.train import register as register_train

    register_prepare(subparsers)
    register_train(subparsers)
    register_merge(subparsers)
    register_eval(subparsers)
    register_chat(subparsers)
    register_serve(subparsers)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
