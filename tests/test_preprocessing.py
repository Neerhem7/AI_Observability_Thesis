"""Tests for generic preprocessing helpers."""

import pytest

from src.preprocessing import (
    assert_not_raw_path,
    deterministic_sample,
    normalize_answer,
    normalize_whitespace,
)


def test_normalize_whitespace():
    assert normalize_whitespace("  a \n\t b  ") == "a b"


def test_normalize_answer_squad_style():
    assert normalize_answer("The  Quick, brown fox!") == "quick brown fox"


def test_deterministic_sample_is_reproducible():
    items = list(range(100))
    a = deterministic_sample(items, 10, seed=42)
    b = deterministic_sample(items, 10, seed=42)
    c = deterministic_sample(items, 10, seed=7)
    assert a == b
    assert a != c
    assert a == sorted(a)  # original order preserved
    assert len(set(a)) == 10


def test_deterministic_sample_edge_cases():
    items = [1, 2, 3]
    assert deterministic_sample(items, None, seed=1) == items
    assert deterministic_sample(items, 10, seed=1) == items
    assert deterministic_sample(items, 0, seed=1) == []
    with pytest.raises(ValueError):
        deterministic_sample(list(range(10)), -1, seed=1)


def test_deterministic_sample_does_not_change_global_random_state():
    import random

    random.seed(123)
    expected = random.random()
    random.seed(123)
    deterministic_sample(list(range(50)), 5, seed=0)
    assert random.random() == expected


def test_assert_not_raw_path(tmp_path):
    raw = tmp_path / "data" / "raw"
    assert_not_raw_path(tmp_path / "data" / "processed" / "x.jsonl", raw)
    with pytest.raises(PermissionError):
        assert_not_raw_path(raw / "qasper" / "x.jsonl", raw)
