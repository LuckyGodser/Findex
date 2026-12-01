"""Dense passage embeddings, cosine similarity search, and Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import importlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from findex.models import Document
from findex.tokenize import tokenize

log = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIM = 384


@runtime_checkable
class _SentenceTransformerLike(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> NDArray[np.float32]: ...


def chunk_text(text: str, *, chunk_words: int = 160, overlap_words: int = 32) -> list[str]:
    """Split text into overlapping word passages suitable for passage-level embeddings."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]

    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = words[start : start + chunk_words]
        if piece:
            chunks.append(" ".join(piece))
        if start + chunk_words >= len(words):
            break
    return chunks


def _l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return (matrix / safe_norms).astype(np.float32)


def _l2_normalize_vec(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec
    return (vec / norm).astype(np.float32)


def _load_sbert_model(model_name: str) -> _SentenceTransformerLike | None:
    try:
        mod = importlib.import_module("sentence_transformers")
        cls = getattr(mod, "SentenceTransformer", None)
        if cls is None:
            return None
        model: _SentenceTransformerLike = cls(model_name)
        return model
    except Exception as exc:  # noqa: BLE001
        log.info("sentence-transformers unavailable (%s); using NumPy LSA embedder", exc)
        return None


def _semantic_features(text: str) -> list[str]:
    """Extract normalized tokens plus morphological stems/character 4-grams for semantic recall."""
    tokens = list(tokenize(text))
    features: list[str] = []
    for tok in tokens:
        features.append(tok)
        if len(tok) > 5:
            features.append(f"stem:{tok[:5]}")
        clean = re.sub(r"[^a-z0-9\u0400-\u04ff]", "", tok)
        if len(clean) >= 4:
            for idx in range(len(clean) - 3):
                features.append(f"ng:{clean[idx : idx + 4]}")
    return features


@dataclass(slots=True)
class SemanticIndex:
    """L2-normalized passage embedding matrix `E: float32[N_chunks, d]` with doc mapping."""

    embeddings: NDArray[np.float32]
    chunk_doc_ids: NDArray[np.int32]
    chunk_texts: list[str]
    model_name: str
    backend: str
    vocab: dict[str, int]
    idf: NDArray[np.float32]
    basis: NDArray[np.float32]
    _sbert: _SentenceTransformerLike | None = None

    @classmethod
    def build(
        cls,
        docs: Iterable[Document],
        *,
        model_name: str = "all-MiniLM-L6-v2",
        dim: int = DEFAULT_EMBEDDING_DIM,
        use_sbert: bool = True,
    ) -> SemanticIndex:
        """Chunk documents and compute unit-length passage embeddings."""
        chunk_doc_list: list[int] = []
        chunk_texts: list[str] = []

        for doc in docs:
            passages = chunk_text(doc.text)
            if not passages and doc.title.strip():
                passages = [doc.title.strip()]
            for passage in passages:
                chunk_doc_list.append(doc.doc_id)
                chunk_texts.append(passage)

        chunk_doc_ids = np.asarray(chunk_doc_list, dtype=np.int32)
        if not chunk_texts:
            empty_e = np.zeros((0, dim), dtype=np.float32)
            return cls(
                embeddings=empty_e,
                chunk_doc_ids=chunk_doc_ids,
                chunk_texts=[],
                model_name=model_name,
                backend="lsa",
                vocab={},
                idf=np.zeros(0, dtype=np.float32),
                basis=np.zeros((0, dim), dtype=np.float32),
            )

        sbert = _load_sbert_model(model_name) if use_sbert else None
        if sbert is not None:
            raw_emb = sbert.encode(
                chunk_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            emb = _l2_normalize_rows(np.asarray(raw_emb, dtype=np.float32))
            return cls(
                embeddings=emb,
                chunk_doc_ids=chunk_doc_ids,
                chunk_texts=chunk_texts,
                model_name=model_name,
                backend="sbert",
                vocab={},
                idf=np.zeros(0, dtype=np.float32),
                basis=np.zeros((0, int(emb.shape[1])), dtype=np.float32),
                _sbert=sbert,
            )

        # Pure-NumPy Truncated-SVD (LSA) dense semantic projection fallback
        tokenized_chunks = [_semantic_features(txt) for txt in chunk_texts]
        df_counts: Counter[str] = Counter()
        for feats in tokenized_chunks:
            for feat in set(feats):
                df_counts[feat] += 1

        max_vocab = 8192
        most_common = df_counts.most_common(max_vocab)
        vocab = {feat: idx for idx, (feat, _) in enumerate(most_common)}
        v_size = len(vocab)
        n_chunks = len(chunk_texts)

        idf = np.zeros(v_size, dtype=np.float32)
        for feat, idx in vocab.items():
            df = df_counts[feat]
            idf[idx] = math.log((n_chunks + 1.0) / (df + 1.0)) + 1.0

        tfidf_mat = np.zeros((n_chunks, v_size), dtype=np.float32)
        for row_idx, feats in enumerate(tokenized_chunks):
            tf_counts = Counter(feats)
            for feat, cnt in tf_counts.items():
                col_idx = vocab.get(feat)
                if col_idx is not None:
                    tfidf_mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * float(idf[col_idx])

        if v_size == 0:
            emb = np.zeros((n_chunks, dim), dtype=np.float32)
            basis = np.zeros((0, dim), dtype=np.float32)
        else:
            u, _s, vt = np.linalg.svd(tfidf_mat, full_matrices=False)
            rank = min(dim, int(vt.shape[0]))
            basis = np.zeros((v_size, dim), dtype=np.float32)
            basis[:, :rank] = vt[:rank, :].T.astype(np.float32)
            raw_proj = np.zeros((n_chunks, dim), dtype=np.float32)
            raw_proj[:, :rank] = (u[:, :rank] * _s[:rank]).astype(np.float32)
            emb = _l2_normalize_rows(raw_proj)

        return cls(
            embeddings=emb,
            chunk_doc_ids=chunk_doc_ids,
            chunk_texts=chunk_texts,
            model_name=model_name,
            backend="lsa",
            vocab=vocab,
            idf=idf,
            basis=basis,
        )

    def encode_query(self, query: str) -> NDArray[np.float32]:
        """Encode a natural-language query into a unit-length float32 embedding vector."""
        if self.backend == "sbert":
            if self._sbert is None:
                self._sbert = _load_sbert_model(self.model_name)
            if self._sbert is not None:
                vec = self._sbert.encode(
                    [query],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return _l2_normalize_vec(np.asarray(vec[0], dtype=np.float32))

        dim = int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else DEFAULT_EMBEDDING_DIM
        if not self.vocab or self.basis.size == 0:
            return np.zeros(dim, dtype=np.float32)

        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        feats = _semantic_features(query)
        tf_counts = Counter(feats)
        for feat, cnt in tf_counts.items():
            col_idx = self.vocab.get(feat)
            if col_idx is not None:
                q_vec[col_idx] = (1.0 + math.log(cnt)) * float(self.idf[col_idx])

        proj = q_vec @ self.basis
        return _l2_normalize_vec(proj.astype(np.float32))

    def search_semantic(self, query: str, *, k: int = 10) -> list[tuple[int, float, str]]:
        """Compute `E @ q` cosine similarities and aggregate best-chunk score per document."""
        if self.embeddings.shape[0] == 0 or k <= 0:
            return []

        q_vec = self.encode_query(query)
        if float(np.linalg.norm(q_vec)) <= 1e-12:
            return []

        sims: NDArray[np.float32] = self.embeddings @ q_vec

        best_score_by_doc: dict[int, float] = {}
        best_chunk_by_doc: dict[int, str] = {}
        for chunk_idx, (doc_id_raw, sim_raw) in enumerate(
            zip(self.chunk_doc_ids.tolist(), sims.tolist(), strict=True)
        ):
            doc_id = int(doc_id_raw)
            sim = float(sim_raw)
            prev = best_score_by_doc.get(doc_id)
            if prev is None or sim > prev:
                best_score_by_doc[doc_id] = sim
                best_chunk_by_doc[doc_id] = self.chunk_texts[chunk_idx]

        ranked = sorted(
            best_score_by_doc.items(),
            key=lambda item: (-item[1], item[0]),
        )[:k]
        return [(doc_id, score, best_chunk_by_doc[doc_id]) for doc_id, score in ranked]

    def save(self, directory: Path) -> None:
        """Save `embeddings.npy`, `chunk_doc_ids.npy`, and projection metadata to `directory`."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        np.save(directory / "chunk_doc_ids.npy", self.chunk_doc_ids)
        if self.idf.size > 0:
            np.save(directory / "lsa_idf.npy", self.idf)
        if self.basis.size > 0:
            np.save(directory / "lsa_basis.npy", self.basis)

        meta = {
            "model_name": self.model_name,
            "backend": self.backend,
            "num_chunks": int(self.embeddings.shape[0]),
            "dim": int(self.embeddings.shape[1]) if self.embeddings.ndim == 2 else 0,
            "vocab": self.vocab,
            "chunk_texts": self.chunk_texts,
        }
        (directory / "semantic_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> SemanticIndex:
        """Load a saved semantic embedding store from `directory`."""
        meta = json.loads((directory / "semantic_meta.json").read_text(encoding="utf-8"))
        embeddings: NDArray[np.float32] = np.load(directory / "embeddings.npy")
        chunk_doc_ids: NDArray[np.int32] = np.load(directory / "chunk_doc_ids.npy")
        idf_path = directory / "lsa_idf.npy"
        basis_path = directory / "lsa_basis.npy"
        idf: NDArray[np.float32] = (
            np.load(idf_path) if idf_path.exists() else np.zeros(0, dtype=np.float32)
        )
        basis: NDArray[np.float32] = (
            np.load(basis_path) if basis_path.exists() else np.zeros((0, 0), dtype=np.float32)
        )
        return cls(
            embeddings=embeddings,
            chunk_doc_ids=chunk_doc_ids,
            chunk_texts=list(meta.get("chunk_texts", [])),
            model_name=str(meta.get("model_name", "all-MiniLM-L6-v2")),
            backend=str(meta.get("backend", "lsa")),
            vocab={str(k): int(v) for k, v in meta.get("vocab", {}).items()},
            idf=idf,
            basis=basis,
        )


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked doc_id lists via Reciprocal Rank Fusion: `sum(1 / (k + rank))`."""
    fused: defaultdict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] += 1.0 / (rrf_k + rank)

    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))
