from __future__ import annotations

from secforge.data.format import build_labels, dedupe_key, is_usable, split_examples


def test_is_usable_requires_both_sides() -> None:
    assert is_usable({"user": "question", "assistant": "answer that is long enough to pass"})
    assert not is_usable({"user": "q", "assistant": ""})
    assert not is_usable({"user": "", "assistant": "a"})


def test_build_labels_masks_prefix() -> None:
    labels = build_labels([1, 2, 3], [1, 2, 3, 10, 20, 30])
    assert labels == [-100, -100, -100, 10, 20, 30]


def test_build_labels_rejects_mismatched_prefix() -> None:
    assert build_labels([9, 9], [1, 2, 3]) == []


def test_build_labels_rejects_prefix_longer_than_full() -> None:
    assert build_labels([1, 2, 3, 4], [1, 2, 3]) == []


def test_dedupe_key_is_stable() -> None:
    a = {"user": "u", "assistant": "a"}
    b = {"user": "u", "assistant": "a"}
    c = {"user": "u", "assistant": "b"}
    assert dedupe_key(a) == dedupe_key(b)
    assert dedupe_key(a) != dedupe_key(c)


def test_split_examples_deterministic() -> None:
    examples = [{"user": f"q{i}", "assistant": f"a{i}"} for i in range(100)]
    train1, valid1 = split_examples(examples, seed=7)
    train2, valid2 = split_examples(examples, seed=7)
    assert [e["user"] for e in train1] == [e["user"] for e in train2]
    assert len(train1) == 95
    assert len(valid1) == 5
