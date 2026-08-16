"""Concrete ModelRuntime that loads a SecForge model and streams completions."""

from __future__ import annotations

import argparse
import threading
from collections.abc import Iterator
from typing import Any

from secforge.log import get_logger

log = get_logger("secforge.serve.runtime")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("serve", help="Serve a SecForge model over an OpenAI-compatible API.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-serve",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="models/secforge-merged", help="Merged model or adapter dir.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit quantization.")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    return parser


def run(args: argparse.Namespace) -> None:
    import uvicorn

    from secforge.serve.app import create_app

    runtime = LocalRuntime(args.model, load_in_4bit=not args.no_4bit, compute_dtype=args.dtype)
    app = create_app(runtime)
    log.info("serving %s at http://%s:%d/v1", args.model, args.host, args.port)
    log.info("point OPENAI_BASE_URL=http://%s:%d/v1 at this server", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


class LocalRuntime:
    def __init__(self, model_path: str, *, load_in_4bit: bool = True, compute_dtype: str = "fp16") -> None:
        self.model_path = model_path
        self.model_id = model_path
        self._load_in_4bit = load_in_4bit
        self._compute_dtype = compute_dtype
        self._model: Any = None
        self._tokenizer: Any = None

    def ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from secforge.model import load_for_inference, load_tokenizer

        log.info("loading %s", self.model_path)
        self._tokenizer = load_tokenizer(self.model_path)
        self._model = load_for_inference(
            self.model_path,
            load_in_4bit=self._load_in_4bit,
            compute_dtype=self._compute_dtype,
        )
        log.info("model ready")

    def generate(
        self,
        messages: list[dict[str, object]],
        *,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[str]:
        from transformers import TextIteratorStreamer

        self.ensure_loaded()
        input_ids = self._tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=60.0,
        )

        import torch

        tensors = torch.tensor([input_ids], device=self._model.device)
        generation_kwargs = dict(
            input_ids=tensors,
            streamer=streamer,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=self._tokenizer.pad_token_id,
        )
        thread = threading.Thread(target=self._model.generate, kwargs=generation_kwargs)
        thread.start()
        try:
            yield from streamer
        finally:
            thread.join()
