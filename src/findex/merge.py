"""Sorted postings merge algorithms and set-based oracle implementations."""

from __future__ import annotations

from collections.abc import Sequence


def merge_and(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Two-pointer intersection of two strictly ascending doc_id sequences. O(|a| + |b|)."""
    result: list[int] = []
    i = 0
    j = 0
    len_a = len(a)
    len_b = len(b)
    while i < len_a and j < len_b:
        va = a[i]
        vb = b[j]
        if va == vb:
            result.append(va)
            i += 1
            j += 1
        elif va < vb:
            i += 1
        else:
            j += 1
    return result


def merge_or(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Two-pointer union of two strictly ascending doc_id sequences. O(|a| + |b|)."""
    result: list[int] = []
    i = 0
    j = 0
    len_a = len(a)
    len_b = len(b)
    while i < len_a and j < len_b:
        va = a[i]
        vb = b[j]
        if va == vb:
            result.append(va)
            i += 1
            j += 1
        elif va < vb:
            result.append(va)
            i += 1
        else:
            result.append(vb)
            j += 1
    while i < len_a:
        result.append(a[i])
        i += 1
    while j < len_b:
        result.append(b[j])
        j += 1
    return result


def merge_not(universe: Sequence[int], exclude: Sequence[int]) -> list[int]:
    """Two-pointer difference `universe - exclude` on ascending doc_id sequences."""
    result: list[int] = []
    i = 0
    j = 0
    len_u = len(universe)
    len_e = len(exclude)
    while i < len_u and j < len_e:
        vu = universe[i]
        ve = exclude[j]
        if vu == ve:
            i += 1
            j += 1
        elif vu < ve:
            result.append(vu)
            i += 1
        else:
            j += 1
    while i < len_u:
        result.append(universe[i])
        i += 1
    return result


def merge_phrase_positions(pos_a: Sequence[int], pos_b: Sequence[int], gap: int = 1) -> list[int]:
    """Return positions `p` in `pos_a` such that `p + gap` exists in `pos_b`."""
    matches: list[int] = []
    i = 0
    j = 0
    len_a = len(pos_a)
    len_b = len(pos_b)
    while i < len_a and j < len_b:
        target = pos_a[i] + gap
        vb = pos_b[j]
        if target == vb:
            matches.append(pos_a[i])
            i += 1
            j += 1
        elif target < vb:
            i += 1
        else:
            j += 1
    return matches


def set_and(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Set-based intersection baseline for benchmarking and property testing."""
    return sorted(set(a) & set(b))


def set_or(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Set-based union baseline for benchmarking and property testing."""
    return sorted(set(a) | set(b))


def set_not(universe: Sequence[int], exclude: Sequence[int]) -> list[int]:
    """Set-based difference baseline for benchmarking and property testing."""
    return sorted(set(universe) - set(exclude))
