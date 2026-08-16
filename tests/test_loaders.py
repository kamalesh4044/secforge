from __future__ import annotations

from secforge.data.loaders import convert_row


def test_messages_format() -> None:
    row = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello, what is an XSS attack"},
            {"role": "assistant", "content": "an XSS attack executes script in the victim's browser"},
        ]
    }
    ex = convert_row(row, "t")
    assert ex is not None
    assert ex["user"] == "hello, what is an XSS attack"
    assert ex["assistant"] == "an XSS attack executes script in the victim's browser"
    assert ex["system"] == "sys"


def test_conversations_format() -> None:
    row = {
        "conversations": [
            {"role": "human", "content": "what is a CSRF token"},
            {"role": "gpt", "content": "a CSRF token protects state-changing requests from forgery"},
        ]
    }
    ex = convert_row(row, "t")
    assert ex is not None
    assert ex["user"] == "what is a CSRF token"
    assert ex["assistant"] == "a CSRF token protects state-changing requests from forgery"


def test_instruction_format_with_input() -> None:
    row = {"instruction": "Rewrite this", "input": "code here", "output": "result that is long enough to pass"}
    ex = convert_row(row, "t")
    assert ex is not None
    assert ex["user"] == "Rewrite this\n\ncode here"
    assert ex["assistant"] == "result that is long enough to pass"


def test_prompt_completion_format() -> None:
    row = {"prompt": "What is SSRF", "completion": "SSRF lets an attacker make the server fetch attacker-chosen URLs"}
    ex = convert_row(row, "t")
    assert ex is not None
    assert ex["user"] == "What is SSRF"
    assert ex["assistant"] == "SSRF lets an attacker make the server fetch attacker-chosen URLs"


def test_cvefixes_csv_format() -> None:
    row = {"cwe_id": "CWE-89", "before_change": "query(user_input)", "after_change": "query(param)"}
    ex = convert_row(row, "t")
    assert ex is not None
    assert "CWE-89" in ex["assistant"] or "CWE-89" in ex["user"]
    assert "Vulnerability" in ex["assistant"]


def test_unknown_rows_are_none() -> None:
    assert convert_row({"foo": "bar"}, "t") is None
    assert convert_row({}, "t") is None


def test_missing_assistant_is_none() -> None:
    row = {"messages": [{"role": "user", "content": "q"}]}
    assert convert_row(row, "t") is None
