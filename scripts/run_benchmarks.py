"""Run all Lab 01 - Lab 03 benchmarks and print Markdown tables for README.md."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from findex.corpus import iter_documents
from findex.index import Index
from findex.merge import merge_and, set_and
from findex.scoring import BM25, TfIdf
from findex.search import search
from findex.stats import compute_stats_eager, compute_stats_lazy
from findex.store import (
    benchmark_postings_representations,
    load_binary,
    load_pickle,
    save_binary,
    save_pickle,
)


def main() -> None:
    corpus_dir = Path("data")
    if not corpus_dir.exists():
        from scripts.make_corpus import main as make_corpus

        make_corpus()

    print("### Lab 01: Eager vs. Lazy Stats\n")
    lazy_stats = compute_stats_lazy(iter_documents(corpus_dir))
    eager_stats = compute_stats_eager(iter_documents(corpus_dir))
    print("| Version | Documents | Peak memory | Elapsed |")
    print("|---|---:|---:|---:|")
    print(
        f"| eager (lists) | {eager_stats.doc_count} | "
        f"{eager_stats.peak_bytes / 1024:.1f} KiB | {eager_stats.elapsed_sec * 1000:.1f} ms |"
    )
    print(
        f"| lazy (generators) | {lazy_stats.doc_count} | "
        f"{lazy_stats.peak_bytes / 1024:.1f} KiB | {lazy_stats.elapsed_sec * 1000:.1f} ms |"
    )

    ix = Index.build(iter_documents(corpus_dir), store_positions=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        print("\n### Lab 02: Postings Memory Study\n")
        rows = benchmark_postings_representations(ix, tmp_path)
        print("| Postings representation | Peak memory (build) | Index file size | Load time |")
        print("|---|---:|---:|---:|")
        for r in rows:
            print(
                f"| {r.label} | {r.peak_build_bytes / 1024:.1f} KiB | "
                f"{r.file_size_bytes / 1024:.1f} KiB | {r.load_time_ms:.2f} ms |"
            )

        p_bin = tmp_path / "bench.bin"
        p_pkl = tmp_path / "bench.pkl"
        t0 = time.perf_counter()
        save_binary(ix, p_bin)
        sb_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        _ = load_binary(p_bin)
        lb_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        save_pickle(ix, p_pkl)
        sp_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        _ = load_pickle(p_pkl)
        lp_ms = (time.perf_counter() - t0) * 1000

        print("\n### Lab 02: Serialization Formats\n")
        print("| Format | File size | Save time | Load time |")
        print("|---|---:|---:|---:|")
        print(
            f"| Custom binary (`array('I')`) | {p_bin.stat().st_size / 1024:.1f} KiB | "
            f"{sb_ms:.2f} ms | {lb_ms:.2f} ms |"
        )
        print(
            f"| Python `pickle` | {p_pkl.stat().st_size / 1024:.1f} KiB | "
            f"{sp_ms:.2f} ms | {lp_ms:.2f} ms |"
        )

    # Merge vs Set benchmark
    sorted_terms = sorted(ix.keys(), key=lambda t: ix.df(t))
    rare_a, rare_b = sorted_terms[0], sorted_terms[1]
    comm_a, comm_b = sorted_terms[-1], sorted_terms[-2]
    print("\n### Lab 02: Two-Pointer Merge vs. Set Intersection (1,000 iterations)\n")
    print("| Term pair | Merge time | Set time |")
    print("|---|---:|---:|")
    for label, t1, t2 in [("Common terms", comm_a, comm_b), ("Rare terms", rare_a, rare_b)]:
        a_ids = ix.doc_ids_for(t1)
        b_ids = ix.doc_ids_for(t2)
        t0 = time.perf_counter()
        for _ in range(1000):
            merge_and(a_ids, b_ids)
        m_ms = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        for _ in range(1000):
            set_and(a_ids, b_ids)
        s_ms = (time.perf_counter() - t0) * 1000
        print(f"| {label} (`{t1}` & `{t2}`) | {m_ms:.2f} ms | {s_ms:.2f} ms |")

    # Precision@5 evaluation across 10 domain queries
    topic_docs = {t: {i for i in range(1000) if i % 5 == t} for t in range(5)}
    queries = [
        ("turbofan stall", topic_docs[0]),
        ("fly-by-wire airspeed", topic_docs[1]),
        ("python generator memory", topic_docs[2]),
        ("gnss ads-b trajectory", topic_docs[3]),
        ("авіаційна безпека", topic_docs[4]),
        ('"exhaust gas temperature"', topic_docs[0]),
        ('"generator functions"', topic_docs[2]),
        ("compressor surge", topic_docs[0]),
        ("inertial reference", topic_docs[1]),
        ("силових установок", topic_docs[4]),
    ]
    tfidf_p5 = []
    bm25_p5 = []
    for q, rel in queries:
        r_tfidf = [r.doc_id for r in search(ix, q, scorer=TfIdf(), k=5)]
        r_bm25 = [r.doc_id for r in search(ix, q, scorer=BM25(), k=5)]
        tfidf_p5.append(sum(1 for d in r_tfidf if d in rel) / 5.0)
        bm25_p5.append(sum(1 for d in r_bm25 if d in rel) / 5.0)

    print("\n### Lab 03: Ranking Evaluation (Precision@5 over 10 queries)\n")
    print("| Scorer | Mean Precision@5 |")
    print("|---|---:|")
    print(f"| TF-IDF | {sum(tfidf_p5) / len(tfidf_p5):.2f} |")
    print(f"| BM25 (`k1=1.5, b=0.75`) | {sum(bm25_p5) / len(bm25_p5):.2f} |")


if __name__ == "__main__":
    main()
