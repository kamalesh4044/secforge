"""Shared fixtures for SecForge tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def sample_examples_file(tmp_path: Path) -> Path:
    rows = [
        {
            "system": "You are SecForge.",
            "user": "What is SQL injection?",
            "assistant": "SQL injection happens when user input is concatenated "
            "into a query. Use parameterized queries to prevent it.",
        },
        {
            "system": "You are SecForge.",
            "user": "How should passwords be stored?",
            "assistant": "Use a slow hashing algorithm such as bcrypt or argon2 with a unique salt per password.",
        },
        {
            "system": "You are SecForge.",
            "user": "Explain a format string vulnerability.",
            "assistant": "A format string vulnerability occurs when untrusted "
            "input is passed as the format string to printf-family functions.",
        },
    ]
    path = tmp_path / "examples.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path
