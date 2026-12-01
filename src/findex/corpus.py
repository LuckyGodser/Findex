"""Lazy, constant-memory corpus streaming over text files and JSON-lines."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from findex.models import Document

log = logging.getLogger(__name__)


def _iter_jsonl_file(path: Path, start_id: int) -> Iterator[Document]:
    """Yield one Document per line from a JSON-lines (.jsonl) file."""
    doc_id = start_id
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning("Skipping malformed JSON at %s:%d (%s)", path, line_no, exc)
                continue
            if not isinstance(payload, dict):
                log.warning("Skipping non-object JSON line at %s:%d", path, line_no)
                continue
            raw_text: object = cast(dict[str, Any], payload).get("text", "")
            text = raw_text if isinstance(raw_text, str) else str(raw_text)
            raw_title: object = cast(dict[str, Any], payload).get("title")
            title = (
                raw_title
                if isinstance(raw_title, str) and raw_title.strip()
                else f"{path.name}:{line_no}"
            )
            yield Document(
                doc_id=doc_id,
                path=f"{path}:{line_no}",
                title=title,
                text=text,
            )
            doc_id += 1


def _read_txt_file(path: Path, doc_id: int) -> Document:
    """Read a single UTF-8 text file safely with replacement on bad bytes."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        log.warning("Invalid UTF-8 bytes in %s; decoding with replacement characters", path)
        text = raw.decode("utf-8", errors="replace")
    first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    title = first_line[:80] if first_line else path.stem
    return Document(doc_id=doc_id, path=str(path), title=title, text=text)


def iter_documents(root: Path) -> Iterator[Document]:
    """Lazily yield Document objects one at a time from a file or directory tree.

    Supports:
    - A single `.jsonl` file (one JSON object per line with a `text` field).
    - A single `.txt` file.
    - A directory tree containing `.txt` and/or `.jsonl` files discovered via `rglob`.
    """
    if not root.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {root}")

    if root.is_file():
        if root.suffix.lower() == ".jsonl":
            yield from _iter_jsonl_file(root, start_id=0)
        else:
            yield _read_txt_file(root, doc_id=0)
        return

    doc_id = 0
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    for path in paths:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            for doc in _iter_jsonl_file(path, start_id=doc_id):
                yield doc
                doc_id = doc.doc_id + 1
        elif suffix == ".txt":
            yield _read_txt_file(path, doc_id=doc_id)
            doc_id += 1
