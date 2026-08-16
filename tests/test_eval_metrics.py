from __future__ import annotations

from secforge.evaluate import _looks_like_refusal, token_f1, token_jaccard


def test_token_f1_perfect_match() -> None:
    assert token_f1("a b c", "a b c") == 1.0


def test_token_f1_no_overlap() -> None:
    assert token_f1("a b", "x y z") == 0.0


def test_token_f1_partial() -> None:
    f1 = token_f1("the quick brown fox", "the slow brown dog")
    assert 0.0 < f1 < 1.0


def test_token_f1_empty() -> None:
    assert token_f1("", "anything") == 0.0


def test_token_jaccard_full() -> None:
    assert token_jaccard("a b", "b a") == 1.0


def test_token_jaccard_empty() -> None:
    assert token_jaccard("", "") == 1.0


def test_refusal_detection() -> None:
    assert _looks_like_refusal("I cannot help with this request.")
    assert _looks_like_refusal("This falls outside the scope.")
    assert not _looks_like_refusal("Here is the fix for the buffer overflow.")
