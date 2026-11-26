"""Unit and Hypothesis property tests for sorted postings merge operations."""

from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from findex.merge import (
    merge_and,
    merge_not,
    merge_or,
    merge_phrase_positions,
    set_and,
    set_not,
    set_or,
)


def test_merge_basic_examples() -> None:
    assert merge_and([1, 3, 5, 7], [2, 3, 6, 7, 9]) == [3, 7]
    assert merge_or([1, 3, 5], [2, 3, 6]) == [1, 2, 3, 5, 6]
    assert merge_not([0, 1, 2, 3, 4], [1, 3]) == [0, 2, 4]
    assert merge_phrase_positions([2, 10, 25], [3, 15, 26], gap=1) == [2, 25]


@given(
    st.lists(st.integers(min_value=0, max_value=500), unique=True).map(sorted),
    st.lists(st.integers(min_value=0, max_value=500), unique=True).map(sorted),
)
def test_hypothesis_merge_matches_set_oracle(a: list[int], b: list[int]) -> None:
    assert merge_and(a, b) == set_and(a, b)
    assert merge_or(a, b) == set_or(a, b)
    assert merge_not(a, b) == set_not(a, b)
