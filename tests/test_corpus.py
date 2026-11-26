"""Tests for lazy corpus streaming and encoding recovery."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from findex.corpus import iter_documents


def test_iter_documents_is_generator() -> None:
    assert inspect.isgeneratorfunction(iter_documents)


def test_iter_documents_lazy_first_item(sample_corpus_dir: Path) -> None:
    gen = iter_documents(sample_corpus_dir)
    first = next(gen)
    assert first.doc_id == 0
    assert "Turbofan" in first.title


def test_iter_documents_jsonl_and_bad_utf8(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "notes.jsonl"
    jsonl_path.write_text(
        '{"title": "Note A", "text": "First entry"}\n'
        "invalid json line\n"
        '{"text": "Second entry"}\n',
        encoding="utf-8",
    )
    docs = list(iter_documents(jsonl_path))
    assert len(docs) == 2
    assert docs[0].title == "Note A"
    assert docs[1].text == "Second entry"

    bad_txt = tmp_path / "broken.txt"
    bad_txt.write_bytes(b"Valid prefix \xff\xfe valid suffix")
    txt_docs = list(iter_documents(bad_txt))
    assert len(txt_docs) == 1
    assert "Valid prefix" in txt_docs[0].text


def test_iter_documents_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(iter_documents(tmp_path / "does_not_exist"))
