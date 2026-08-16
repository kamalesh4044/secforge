"""Load and normalize examples from local files and Hugging Face hubs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from secforge.config import SYSTEM_PROMPT
from secforge.data.format import Example, dedupe_key, is_usable
from secforge.log import get_logger

log = get_logger("secforge.loaders")

Row = dict[str, Any]

__all__ = ["Example", "collect_examples", "convert_row", "load_hub", "load_local"]


def _wrap(user: str, assistant: str, system: str | None, source: str) -> Example | None:
    ex: Example = {
        "system": (system or SYSTEM_PROMPT).strip(),
        "user": user.strip(),
        "assistant": assistant.strip(),
        "source": source,
    }
    return ex if is_usable(ex) else None


def convert_row(row: Row, source: str) -> Example | None:
    """Convert any supported row shape into the canonical system/user/assistant form."""
    if "before_change" in row or "after_change" in row:
        return _from_cvefixes(row, source)
    if "messages" in row or "conversations" in row:
        return _from_messages(row, source)
    if "instruction" in row:
        return _from_instruction(row, source)
    if "user" in row or "prompt" in row:
        return _wrap(
            row.get("user") or row.get("prompt") or "",
            row.get("assistant") or row.get("completion") or row.get("response") or "",
            row.get("system"),
            source,
        )
    return None


def _from_messages(row: Row, source: str) -> Example | None:
    msgs = row.get("messages") or row.get("conversations") or []
    roles = {m.get("role"): m.get("content") for m in msgs if isinstance(m, dict) and m.get("content")}
    user = roles.get("user") or roles.get("human")
    assistant = roles.get("assistant") or roles.get("gpt")
    if not user or not assistant:
        return None
    return _wrap(str(user), str(assistant), str(roles["system"]) if roles.get("system") else None, source)


def _from_instruction(row: Row, source: str) -> Example | None:
    instruction = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    output = row.get("output") or row.get("response") or ""
    if not instruction or not output:
        return None
    user = instruction + (f"\n\n{inp}" if inp else "")
    return _wrap(user, str(output), row.get("system"), source)


def _from_cvefixes(row: Row, source: str) -> Example | None:
    before = (row.get("before_change") or "").strip()
    after = (row.get("after_change") or "").strip()
    cwe = (row.get("cwe_id") or "").strip()
    if not before or not after:
        return None
    user = (
        "Review this code for security vulnerabilities. Describe the "
        "vulnerability, why it is dangerous, and what the fix does.\n\n"
        f"## Code\n```\n{before}\n```"
    )
    weakness = f" related to {cwe}" if cwe else ""
    fix_note = f"\n\nRelevant weakness: {cwe}." if cwe else ""
    assistant = (
        f"## Vulnerability\nThis code contains a security issue{weakness}.\n\n"
        f"## Fix\n```\n{after}\n```\n\nThe corrected version above applies "
        f"the standard mitigation{fix_note} Secure handling like this is the "
        "defensive pattern to follow."
    )
    return _wrap(user, assistant, None, source)


def load_local(path: Path) -> list[Row]:
    rows: list[Row] = []
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            rows.extend(csv.DictReader(fh))
    elif path.suffix.lower() == ".json":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        rows.extend(data if isinstance(data, list) else [data])
    else:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def load_hub(spec: str) -> list[Row]:
    from datasets import load_dataset

    dataset_id, _, limit = spec.partition(":")
    ds = load_dataset(dataset_id, split="train")
    if limit:
        ds = ds.select(range(int(limit)))
    return list(ds)


def collect_examples(local_paths: list[str], hub_specs: list[str], limit: int | None) -> tuple[list[Example], int]:
    examples: list[Example] = []
    seen: set[str] = set()
    skipped = 0

    for raw in local_paths:
        try:
            rows = load_local(Path(raw))
        except OSError as exc:
            log.warning("skipping %s: %s", raw, exc)
            skipped += 1
            continue
        for row in rows:
            ex = convert_row(row, f"local:{Path(raw).name}")
            if ex is not None and _is_new(ex, seen):
                examples.append(ex)
            elif ex is None:
                skipped += 1

    for spec in hub_specs:
        for row in load_hub(spec):
            ex = convert_row(row, f"hub:{spec}")
            if ex is not None and _is_new(ex, seen):
                examples.append(ex)
            elif ex is None:
                skipped += 1

    if limit:
        examples = examples[:limit]
    return examples, skipped


def _is_new(ex: Example, seen: set[str]) -> bool:
    key = dedupe_key(ex)
    if key in seen:
        return False
    seen.add(key)
    return True
