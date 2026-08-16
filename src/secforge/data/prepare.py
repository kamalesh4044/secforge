"""Build SecForge train/valid datasets from local files and Hugging Face hubs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from secforge.config import DATA
from secforge.data.format import Example, split_examples
from secforge.data.loaders import collect_examples
from secforge.log import get_logger

log = get_logger("secforge.prepare")


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("prepare", help="Build train/valid datasets.")
    _add_args(parser)
    parser.set_defaults(func=run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="secforge-prepare",
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    return _add_args(parser)


def _add_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--local",
        action="append",
        default=[],
        metavar="PATH",
        help="Local .jsonl/.json/.csv file (repeatable). CVEFixes-style CSVs "
        "with before_change/after_change become security-review examples.",
    )
    parser.add_argument(
        "--hub",
        action="append",
        default=[],
        metavar="ID:LIMIT",
        help="Hugging Face dataset id with optional :LIMIT (repeatable), e.g. "
        "bigcode/self-oss-instruct-sc2-exec-filter-50k:2000",
    )
    parser.add_argument("--limit", type=int, default=None, help="Cap total examples after filtering.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.95)
    parser.add_argument("--out", default=DATA.data_dir, help="Output directory for train.jsonl/valid.jsonl.")
    return parser


def run(args: argparse.Namespace) -> None:
    examples, skipped = collect_examples(args.local, args.hub, args.limit)
    if not examples:
        log.error("No usable examples found. Check your sources and filters.")
        sys.exit(1)

    train, valid = split_examples(examples, seed=args.seed, train_frac=args.train_frac)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("valid.jsonl", valid)):
        _write(out_dir / name, rows)

    _report(examples, train, valid, skipped, out_dir)


def _write(path: Path, rows: list[Example]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for ex in rows:
            fh.write(json.dumps(ex, ensure_ascii=False) + "\n")


def _report(
    examples: list[Example],
    train: list[Example],
    valid: list[Example],
    skipped: int,
    out_dir: Path,
) -> None:
    total = len(examples)
    user_chars = sum(len(e.get("user") or "") for e in examples)
    assistant_chars = sum(len(e.get("assistant") or "") for e in examples)
    log.info("total examples     : %d", total)
    log.info("skipped (unusable) : %d", skipped)
    log.info("train / valid      : %d / %d", len(train), len(valid))
    log.info("avg user chars     : %d", user_chars // max(total, 1))
    log.info("avg assistant chars: %d", assistant_chars // max(total, 1))
    log.info("wrote              : %s", out_dir)


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
