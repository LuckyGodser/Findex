"""Index persistence in compact binary (`array('I')` + JSON header) and `pickle` formats."""

from __future__ import annotations

import json
import pickle
import struct
import time
import tracemalloc
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from findex.decorators import timed
from findex.index import Index
from findex.models import DocMeta, Posting, PostingPlain

MAGIC_BINARY = b"FIDX0001"
FormatName = Literal["binary", "pickle"]


@dataclass(frozen=True, slots=True)
class MemoryBenchmarkRow:
    """Measured build memory, serialized size, and load time for one postings representation."""

    label: str
    peak_build_bytes: int
    file_size_bytes: int
    load_time_ms: float


@timed
def save_pickle(index: Index, path: Path) -> None:
    """Serialize `Index` using Python's `pickle` protocol.

    SECURITY WARNING: `pickle.load()` executes arbitrary Python bytecode embedded in the
    stream. Only load pickle files that you created yourself and trust completely.
    """
    payload = {
        "postings": dict(index.items()),
        "doc_meta": {doc_id: index.get_doc_meta(doc_id) for doc_id in index.all_doc_ids()},
        "has_positions": index.has_positions,
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


@timed
def load_pickle(path: Path) -> Index:
    """Load an `Index` previously saved with `save_pickle`.

    SECURITY WARNING: Never call this on untrusted or network-downloaded files.
    """
    with path.open("rb") as handle:
        payload = pickle.load(handle)  # noqa: S301
    return Index(
        postings=payload["postings"],
        doc_meta=payload["doc_meta"],
        has_positions=bool(payload.get("has_positions", True)),
    )


@timed
def save_binary(index: Index, path: Path) -> None:
    """Serialize `Index` into a safe custom binary container (`FIDX0001`).

    Layout:
    - 8 bytes magic header `FIDX0001`
    - 4 bytes uint32 little-endian JSON header byte length
    - UTF-8 JSON metadata header mapping each term to `(doc_ids_offset, count, pos_offset)`
    - Contiguous `array('I')` payload of doc_ids, tfs, and optional flattened positions
    """
    doc_ids_buf = array("I")
    tfs_buf = array("I")
    pos_counts_buf = array("I")
    pos_buf = array("I")

    term_table: dict[str, list[int]] = {}
    for term, plist in index.items():
        start_idx = len(doc_ids_buf)
        count = len(plist)
        pos_start = len(pos_buf)
        for p in plist:
            doc_ids_buf.append(p.doc_id)
            tfs_buf.append(p.tf)
            if index.has_positions:
                pos_counts_buf.append(len(p.positions))
                pos_buf.extend(p.positions)
        term_table[term] = [start_idx, count, pos_start]

    docs_header = [
        [meta.doc_id, meta.path, meta.title, meta.length]
        for meta in (index.get_doc_meta(did) for did in index.all_doc_ids())
    ]

    header_obj = {
        "has_positions": index.has_positions,
        "total_postings": len(doc_ids_buf),
        "total_positions": len(pos_buf),
        "docs": docs_header,
        "terms": term_table,
    }
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    with path.open("wb") as handle:
        handle.write(MAGIC_BINARY)
        handle.write(struct.pack("<I", len(header_bytes)))
        handle.write(header_bytes)
        doc_ids_buf.tofile(handle)
        tfs_buf.tofile(handle)
        if index.has_positions:
            pos_counts_buf.tofile(handle)
            pos_buf.tofile(handle)


@timed
def load_binary(path: Path) -> Index:
    """Load an `Index` safely from a custom `FIDX0001` binary file."""
    raw = path.read_bytes()
    if len(raw) < 12 or raw[:8] != MAGIC_BINARY:
        raise ValueError(f"Invalid or unsupported index file format: {path}")

    (header_len,) = struct.unpack("<I", raw[8:12])
    header_end = 12 + header_len
    header_obj = json.loads(raw[12:header_end].decode("utf-8"))

    has_positions = bool(header_obj["has_positions"])
    total_postings = int(header_obj["total_postings"])
    total_positions = int(header_obj["total_positions"])

    offset = header_end
    u32_size = 4

    doc_ids_buf = array("I")
    doc_ids_buf.frombytes(raw[offset : offset + total_postings * u32_size])
    offset += total_postings * u32_size

    tfs_buf = array("I")
    tfs_buf.frombytes(raw[offset : offset + total_postings * u32_size])
    offset += total_postings * u32_size

    pos_counts_buf = array("I")
    pos_buf = array("I")
    if has_positions:
        pos_counts_buf.frombytes(raw[offset : offset + total_postings * u32_size])
        offset += total_postings * u32_size
        pos_buf.frombytes(raw[offset : offset + total_positions * u32_size])

    doc_meta: dict[int, DocMeta] = {}
    for did, dpath, dtitle, dlen in header_obj["docs"]:
        doc_meta[int(did)] = DocMeta(
            doc_id=int(did),
            path=str(dpath),
            title=str(dtitle),
            length=int(dlen),
        )

    postings: dict[str, list[Posting]] = {}
    for term, (start_idx, count, pos_start) in header_obj["terms"].items():
        plist: list[Posting] = []
        p_cursor = int(pos_start)
        for idx in range(int(start_idx), int(start_idx) + int(count)):
            if has_positions:
                plen = int(pos_counts_buf[idx])
                positions = tuple(pos_buf[p_cursor : p_cursor + plen])
                p_cursor += plen
            else:
                positions = ()
            plist.append(
                Posting(
                    doc_id=int(doc_ids_buf[idx]),
                    tf=int(tfs_buf[idx]),
                    positions=positions,
                )
            )
        postings[str(term)] = plist

    return Index(postings=postings, doc_meta=doc_meta, has_positions=has_positions)


def save(index: Index, path: Path, fmt: FormatName = "binary") -> None:
    """Save `index` to `path` using the requested serialization format."""
    if fmt == "binary":
        save_binary(index, path)
    elif fmt == "pickle":
        save_pickle(index, path)
    else:
        raise ValueError(f"Unsupported format: {fmt}")


def load(path: Path) -> Index:
    """Load an `Index` from `path`, auto-detecting binary vs. pickle format."""
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")
    with path.open("rb") as handle:
        magic = handle.read(8)
    if magic == MAGIC_BINARY:
        return load_binary(path)
    return load_pickle(path)


def benchmark_postings_representations(index: Index, tmp_dir: Path) -> list[MemoryBenchmarkRow]:
    """Compare memory footprint, file size, and load speed across 3 postings layouts."""
    rows: list[MemoryBenchmarkRow] = []

    # 1. Plain @dataclass without __slots__
    tracemalloc.start()
    plain_map: dict[str, list[PostingPlain]] = {}
    for term, plist in index.items():
        plain_map[term] = [PostingPlain(p.doc_id, p.tf, p.positions) for p in plist]
    _, peak_plain = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    plain_path = tmp_dir / "plain.pkl"
    with plain_path.open("wb") as f:
        pickle.dump(plain_map, f, protocol=pickle.HIGHEST_PROTOCOL)
    t0 = time.perf_counter()
    with plain_path.open("rb") as f:
        _ = pickle.load(f)  # noqa: S301
    load_plain_ms = (time.perf_counter() - t0) * 1000.0
    rows.append(
        MemoryBenchmarkRow(
            label="list[Posting] (plain @dataclass)",
            peak_build_bytes=peak_plain,
            file_size_bytes=plain_path.stat().st_size,
            load_time_ms=load_plain_ms,
        )
    )
    del plain_map

    # 2. Slotted frozen @dataclass
    tracemalloc.start()
    slotted_map: dict[str, list[Posting]] = {}
    for term, plist in index.items():
        slotted_map[term] = [Posting(p.doc_id, p.tf, p.positions) for p in plist]
    _, peak_slotted = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    slotted_path = tmp_dir / "slotted.pkl"
    save_pickle(index, slotted_path)
    t0 = time.perf_counter()
    _ = load_pickle(slotted_path)
    load_slotted_ms = (time.perf_counter() - t0) * 1000.0
    rows.append(
        MemoryBenchmarkRow(
            label="list[Posting] (slots=True)",
            peak_build_bytes=peak_slotted,
            file_size_bytes=slotted_path.stat().st_size,
            load_time_ms=load_slotted_ms,
        )
    )
    del slotted_map

    # 3. Raw array('I') pairs (no per-posting Python objects)
    tracemalloc.start()
    array_map: dict[str, tuple[array[int], array[int]]] = {}
    for term, plist in index.items():
        d_arr = array("I", (p.doc_id for p in plist))
        t_arr = array("I", (p.tf for p in plist))
        array_map[term] = (d_arr, t_arr)
    _, peak_array = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    bin_path = tmp_dir / "compact.bin"
    save_binary(index, bin_path)
    t0 = time.perf_counter()
    _ = load_binary(bin_path)
    load_bin_ms = (time.perf_counter() - t0) * 1000.0
    rows.append(
        MemoryBenchmarkRow(
            label="array('I') pairs (doc_ids, tfs)",
            peak_build_bytes=peak_array,
            file_size_bytes=bin_path.stat().st_size,
            load_time_ms=load_bin_ms,
        )
    )
    del array_map

    return rows
