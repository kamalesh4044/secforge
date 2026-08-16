"""Evaluate the tuned model against a held-out set and compare to the base model.

Metrics are deliberately simple and honest: token-overlap F1/Jaccard against
the reference answer, plus output statistics. They confirm the model learned
the expected format and vocabulary; they do not measure real-world security
accuracy — that requires human review and task-specific benchmarks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from secforge.config import MODEL, SYSTEM_PROMPT
from secforge.log import get_logger

log = get_logger("secforge.eval")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("eval", help="Evaluate a model on the validation split.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-eval",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default="models/secforge-merged", help="Merged model or adapter dir.")
    parser.add_argument("--base-model", default=MODEL.model_id, help="Optional base model to compare against.")
    parser.add_argument("--valid", default="data/processed/valid.jsonl", help="Validation examples.")
    parser.add_argument("--num", type=int, default=20, help="Number of examples to evaluate.")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--out", default="outputs/eval.json", help="Report output path.")
    return parser


def run(args: argparse.Namespace) -> None:
    rows = _load_examples(Path(args.valid))[: args.num]
    if not rows:
        log.error("no validation examples in %s", args.valid)
        sys.exit(1)

    results = {
        "secforge": _evaluate_model(args.model, rows, args),
    }
    if args.base_model:
        results["base"] = _evaluate_model(args.base_model, rows, args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(results)
    log.info("report written to %s", out)


def _evaluate_model(model_path: str, rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    from secforge.model import load_for_inference, load_tokenizer

    log.info("evaluating %s", model_path)
    tokenizer = load_tokenizer(model_path)
    model = load_for_inference(model_path, load_in_4bit=True, compute_dtype="fp16")

    prompts = [
        [
            {"role": "system", "content": r.get("system") or SYSTEM_PROMPT},
            {"role": "user", "content": r.get("user") or ""},
        ]
        for r in rows
    ]
    references = [str(r.get("assistant") or "") for r in rows]
    outputs = _generate_all(model, tokenizer, prompts, args)

    per_example = [
        {
            "user": prompts[i][-1]["content"],
            "reference": references[i],
            "generated": outputs[i],
            "f1": token_f1(references[i], outputs[i]),
            "jaccard": token_jaccard(references[i], outputs[i]),
            "refused": _looks_like_refusal(outputs[i]),
        }
        for i in range(len(rows))
    ]
    f1s = [float(e["f1"]) for e in per_example]
    jac = [float(e["jaccard"]) for e in per_example]
    return {
        "model": model_path,
        "samples": len(per_example),
        "mean_f1": _mean(f1s),
        "mean_jaccard": _mean(jac),
        "refusal_rate": _mean([1.0 if bool(e["refused"]) else 0.0 for e in per_example]),
        "avg_generated_chars": _mean([float(len(str(e["generated"]))) for e in per_example]),
        "examples": per_example,
    }


def _generate_all(
    model: Any,
    tokenizer: Any,
    prompts: list[list[dict[str, Any]]],
    args: argparse.Namespace,
) -> list[str]:
    import torch

    outputs = []
    for prompt in prompts:
        ids = tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True)
        input_ids = torch.tensor([ids])
        gen = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
        )
        generated = gen[0, len(ids) :]
        outputs.append(tokenizer.decode(generated, skip_special_tokens=True))
    return outputs


def tokenize_text(text: str) -> set[str]:
    return {t for t in text.lower().split() if t.strip()}


def token_f1(reference: str, generated: str) -> float:
    ref_tokens = tokenize_text(reference)
    gen_tokens = tokenize_text(generated)
    if not ref_tokens or not gen_tokens:
        return 0.0
    overlap = len(ref_tokens & gen_tokens)
    precision = overlap / len(gen_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def token_jaccard(reference: str, generated: str) -> float:
    ref_tokens = tokenize_text(reference)
    gen_tokens = tokenize_text(generated)
    if not ref_tokens and not gen_tokens:
        return 1.0
    union = ref_tokens | gen_tokens
    if not union:
        return 0.0
    return len(ref_tokens & gen_tokens) / len(union)


def _looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in ("i can't help", "i cannot help", "decline", "outside the scope", "cannot assist")
    )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _load_examples(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _print_summary(results: dict[str, dict[str, Any]]) -> None:
    for name, res in results.items():
        log.info(
            "%s: mean F1=%.3f  mean Jaccard=%.3f  refusal_rate=%.3f  avg_gen_chars=%d",
            name,
            float(res["mean_f1"]),
            float(res["mean_jaccard"]),
            float(res["refusal_rate"]),
            int(res["avg_generated_chars"]),
        )


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
