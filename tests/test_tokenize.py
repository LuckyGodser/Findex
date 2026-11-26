"""Tests for Unicode normalization, streaming tokenization, and properties."""

from __future__ import annotations

import inspect

import pytest
from hypothesis import given
from hypothesis import strategies as st

from findex.tokenize import normalize_text, tokenize, tokenize_with_positions


def test_tokenize_is_generator() -> None:
    assert inspect.isgeneratorfunction(tokenize)
    assert inspect.isgeneratorfunction(tokenize_with_positions)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("", []),
        ("   ,,, !!! --- ", []),
        ("Hello, World!", ["hello", "world"]),
        ("Straße STRASSE", ["strasse", "strasse"]),
        ("café cafe\u0301", ["café", "café"]),
        ("Київський авіаційний інститут — КАІ", ["київський", "авіаційний", "інститут", "каі"]),
        ("don't п'ять", ["don't", "п'ять"]),
        ("fly-by-wire turbofan-engine", ["fly-by-wire", "turbofan-engine"]),
        ("Boeing 737 MAX 272", ["boeing", "737", "max", "272"]),
    ],
)
def test_tokenize_cases(raw: str, expected: list[str]) -> None:
    assert list(tokenize(raw)) == expected


def test_tokenize_with_positions_offsets() -> None:
    tokens = list(tokenize_with_positions("Alpha, beta!"))
    assert [t.term for t in tokens] == ["alpha", "beta"]
    assert [t.position for t in tokens] == [0, 1]
    assert tokens[0].start == 0
    assert tokens[1].start == 7


@given(st.text())
def test_hypothesis_tokenize_never_yields_empty_and_is_idempotent(text: str) -> None:
    first_pass = list(tokenize(text))
    assert all(len(tok) > 0 for tok in first_pass)
    assert all(tok == normalize_text(tok) for tok in first_pass)
    second_pass = list(tokenize(" ".join(first_pass)))
    assert second_pass == first_pass
