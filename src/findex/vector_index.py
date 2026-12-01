"""Contiguous NumPy int32 postings views and memory-mapped persistence."""

from __future__ import annotations

import json
from array import array
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from findex.index import Index


@dataclass(frozen=True, slots=True)
class NumpyIndexView:
    """Contiguous NumPy int32 arrays representing an inverted index for vectorized scoring."""

    num_docs: int
    avg_doc_length: float
    dense_to_doc_id: NDArray[np.int32]
    doc_id_to_dense: dict[int, int]
    doc_lengths: NDArray[np.int32]
    term_doc_ids: dict[str, NDArray[np.int32]]
    term_tfs: dict[str, NDArray[np.int32]]

    @classmethod
    def from_index(cls, index: Index) -> NumpyIndexView:
        """Build contiguous int32 postings arrays via zero-copy `np.frombuffer` views."""
        sorted_ids = index.all_doc_ids()
        dense_to_doc_id = np.asarray(sorted_ids, dtype=np.int32)
        doc_id_to_dense = {doc_id: dense_idx for dense_idx, doc_id in enumerate(sorted_ids)}

        lengths_buf = array("i", (index.doc_length(doc_id) for doc_id in sorted_ids))
        doc_lengths = np.frombuffer(lengths_buf, dtype=np.int32).copy()

        term_doc_ids: dict[str, NDArray[np.int32]] = {}
        term_tfs: dict[str, NDArray[np.int32]] = {}

        for term, postings in index.items():
            d_buf = array("i", (doc_id_to_dense[p.doc_id] for p in postings))
            tf_buf = array("i", (p.tf for p in postings))
            term_doc_ids[term] = np.frombuffer(d_buf, dtype=np.int32).copy()
            term_tfs[term] = np.frombuffer(tf_buf, dtype=np.int32).copy()

        return cls(
            num_docs=index.num_docs,
            avg_doc_length=index.avg_doc_length,
            dense_to_doc_id=dense_to_doc_id,
            doc_id_to_dense=doc_id_to_dense,
            doc_lengths=doc_lengths,
            term_doc_ids=term_doc_ids,
            term_tfs=term_tfs,
        )

    def save_memmap(self, directory: Path) -> None:
        """Persist packed postings and document lengths for zero-copy `np.memmap` loading."""
        directory.mkdir(parents=True, exist_ok=True)
        terms = sorted(self.term_doc_ids.keys())
        offsets: dict[str, tuple[int, int]] = {}

        all_d_chunks: list[NDArray[np.int32]] = []
        all_tf_chunks: list[NDArray[np.int32]] = []
        cursor = 0
        for term in terms:
            d_arr = self.term_doc_ids[term]
            tf_arr = self.term_tfs[term]
            length = int(d_arr.shape[0])
            offsets[term] = (cursor, cursor + length)
            all_d_chunks.append(d_arr)
            all_tf_chunks.append(tf_arr)
            cursor += length

        packed_d = (
            np.concatenate(all_d_chunks).astype(np.int32)
            if all_d_chunks
            else np.empty(0, dtype=np.int32)
        )
        packed_tf = (
            np.concatenate(all_tf_chunks).astype(np.int32)
            if all_tf_chunks
            else np.empty(0, dtype=np.int32)
        )

        np.save(directory / "dense_to_doc_id.npy", self.dense_to_doc_id)
        np.save(directory / "doc_lengths.npy", self.doc_lengths)
        packed_d.tofile(directory / "postings_doc_ids.bin")
        packed_tf.tofile(directory / "postings_tfs.bin")

        meta = {
            "num_docs": self.num_docs,
            "avg_doc_length": self.avg_doc_length,
            "total_postings": cursor,
            "offsets": {t: [s, e] for t, (s, e) in offsets.items()},
        }
        (directory / "memmap_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load_memmap(cls, directory: Path) -> NumpyIndexView:
        """Load postings via read-only `np.memmap` without copying postings into heap RAM."""
        meta_raw = json.loads((directory / "memmap_meta.json").read_text(encoding="utf-8"))
        num_docs = int(meta_raw["num_docs"])
        avg_doc_length = float(meta_raw["avg_doc_length"])
        total_postings = int(meta_raw["total_postings"])
        raw_offsets: dict[str, list[int]] = meta_raw["offsets"]

        dense_to_doc_id: NDArray[np.int32] = np.load(
            directory / "dense_to_doc_id.npy",
            mmap_mode="r",
        )
        doc_lengths: NDArray[np.int32] = np.load(
            directory / "doc_lengths.npy",
            mmap_mode="r",
        )
        doc_id_to_dense = {int(doc_id): idx for idx, doc_id in enumerate(dense_to_doc_id.tolist())}

        if total_postings > 0:
            packed_d: NDArray[np.int32] = np.memmap(
                directory / "postings_doc_ids.bin",
                dtype=np.int32,
                mode="r",
                shape=(total_postings,),
            )
            packed_tf: NDArray[np.int32] = np.memmap(
                directory / "postings_tfs.bin",
                dtype=np.int32,
                mode="r",
                shape=(total_postings,),
            )
        else:
            packed_d = np.empty(0, dtype=np.int32)
            packed_tf = np.empty(0, dtype=np.int32)

        term_doc_ids: dict[str, NDArray[np.int32]] = {}
        term_tfs: dict[str, NDArray[np.int32]] = {}
        for term, bounds in raw_offsets.items():
            start, end = int(bounds[0]), int(bounds[1])
            term_doc_ids[term] = packed_d[start:end]
            term_tfs[term] = packed_tf[start:end]

        return cls(
            num_docs=num_docs,
            avg_doc_length=avg_doc_length,
            dense_to_doc_id=dense_to_doc_id,
            doc_id_to_dense=doc_id_to_dense,
            doc_lengths=doc_lengths,
            term_doc_ids=term_doc_ids,
            term_tfs=term_tfs,
        )
