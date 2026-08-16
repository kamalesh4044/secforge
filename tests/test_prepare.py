from __future__ import annotations

import json
from pathlib import Path

import pytest

from secforge.data.prepare import build_parser, run


def test_prepare_creates_splits(tmp_path: Path, sample_examples_file: Path) -> None:
    args = build_parser().parse_args(["--local", str(sample_examples_file), "--out", str(tmp_path / "processed")])
    run(args)

    train_path = tmp_path / "processed" / "train.jsonl"
    valid_path = tmp_path / "processed" / "valid.jsonl"
    assert train_path.exists()
    assert valid_path.exists()

    train_rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    valid_rows = [json.loads(line) for line in valid_path.read_text(encoding="utf-8").splitlines()]
    assert len(train_rows) + len(valid_rows) == 3
    for row in train_rows + valid_rows:
        assert row["system"]
        assert row["user"]
        assert row["assistant"]


def test_prepare_dedupes(sample_examples_file: Path, tmp_path: Path) -> None:
    args = build_parser().parse_args(
        ["--local", str(sample_examples_file), "--local", str(sample_examples_file), "--out", str(tmp_path / "out")]
    )
    run(args)
    train_path = tmp_path / "out" / "train.jsonl"
    valid_path = tmp_path / "out" / "valid.jsonl"
    total = sum(1 for _ in train_path.open(encoding="utf-8")) + sum(1 for _ in valid_path.open(encoding="utf-8"))
    assert total == 3


def test_prepare_no_sources_fails(tmp_path: Path) -> None:
    args = build_parser().parse_args(["--local", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as excinfo:
        run(args)
    assert excinfo.value.code == 1
