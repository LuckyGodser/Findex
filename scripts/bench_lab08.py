"""Profile `findex`, generate Flame Graph SVG, and benchmark NumPy & Hybrid Search."""

from __future__ import annotations

import cProfile
import html
import io
import pstats
import shutil
import statistics
import tempfile
import time
from pathlib import Path

from findex.corpus import iter_documents
from findex.index import Index
from findex.scoring import BM25
from findex.search import get_numpy_view, search
from findex.semantic import SemanticIndex
from findex.store import load, save
from findex.vector_index import NumpyIndexView

EVAL_QUERIES: list[tuple[str, bool, set[str]]] = [
    ("turbofan compressor stall", False, {"turbofan", "compressor", "stall"}),
    ("fly-by-wire airspeed envelope", False, {"fly-by-wire", "airspeed"}),
    ("coroutines asyncio event loop", False, {"coroutines", "asyncio"}),
    ("ads-b transponder telemetry", False, {"ads-b", "transponder", "telemetry"}),
    ("hydraulic actuator pressure", False, {"hydraulic", "actuator"}),
    ("avionics bus redundancy", False, {"avionics", "redundancy"}),
    ("generator yield memory", False, {"generator", "yield"}),
    ("turbine exhaust temperature", False, {"turbine", "exhaust"}),
    ("navigation inertial reference", False, {"navigation", "inertial"}),
    ("diagnostics fault isolation", False, {"diagnostics", "fault"}),
    # 5 Paraphrase queries intentionally avoiding exact corpus keywords:
    ("jet engine airflow breakdown", True, {"turbofan", "compressor", "stall", "surge"}),
    ("digital flight stick stability", True, {"fly-by-wire", "control", "airspeed"}),
    ("non-blocking concurrent tasks", True, {"coroutines", "asyncio", "event"}),
    ("aircraft broadcast position signal", True, {"ads-b", "transponder", "telemetry"}),
    ("lazy streaming sequence ram", True, {"generator", "yield", "memory"}),
]


def _write_flamegraph_svg(stats_obj: pstats.Stats, svg_path: Path) -> None:
    """Render a clean horizontal flame-chart SVG from `cProfile` cumulative timings."""
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    raw_stats = getattr(stats_obj, "stats", {})
    entries: list[tuple[str, float, float, int]] = []
    for (filename, line, funcname), (cc, _nc, tt, ct, _callers) in raw_stats.items():
        short_file = Path(filename).name
        if short_file.startswith("<") and funcname.startswith("<"):
            continue
        label = f"{short_file}:{line} {funcname}"
        entries.append((label, float(ct), float(tt), int(cc)))

    entries.sort(key=lambda item: item[1], reverse=True)
    top_entries = entries[:24]
    max_ct = max((e[1] for e in top_entries), default=1.0) or 1.0

    width = 1100
    row_h = 24
    margin_top = 56
    height = margin_top + len(top_entries) * (row_h + 4) + 30

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="20" y="32" fill="#f8fafc" font-family="monospace" font-size="16" '
        'font-weight="bold">findex cProfile Cumulative Flame Chart (Index + Search)</text>',
    ]

    palette = ["#ef4444", "#f97316", "#eab308", "#38bdf8", "#818cf8", "#34d399"]
    for idx, (label, ct, tt, cc) in enumerate(top_entries):
        y = margin_top + idx * (row_h + 4)
        bar_w = max(8.0, (ct / max_ct) * (width - 40))
        color = palette[idx % len(palette)]
        safe_label = html.escape(f"{label} — cum={ct * 1000:.2f}ms self={tt * 1000:.2f}ms ({cc}x)")
        lines.append(
            f'<rect x="20" y="{y}" width="{bar_w:.1f}" height="{row_h}" '
            f'rx="4" fill="{color}" fill-opacity="0.85"/>'
        )
        lines.append(
            f'<text x="28" y="{y + 16}" fill="#f8fafc" font-family="monospace" font-size="12">'
            f"{safe_label}</text>"
        )

    lines.append("</svg>")
    svg_path.write_text("\n".join(lines), encoding="utf-8")


def _precision_at_5(index: Index, doc_ids: list[int], expected_keywords: set[str]) -> float:
    if not doc_ids:
        return 0.0
    top5 = doc_ids[:5]
    relevant = 0
    for did in top5:
        meta = index.get_doc_meta(did)
        p = Path(meta.path.split(":")[0])
        body = (
            p.read_text(encoding="utf-8", errors="replace").casefold()
            if p.is_file()
            else meta.title.casefold()
        )
        if any(kw in body for kw in expected_keywords):
            relevant += 1
    return relevant / len(top5)


def main() -> None:
    corpus_dir = Path("data/corpus") if Path("data/corpus").exists() else Path("data")
    if not corpus_dir.exists():
        raise FileNotFoundError("Corpus not found under data/. Run scripts/make_corpus.py first.")

    profiler = cProfile.Profile()
    profiler.enable()
    ix = Index.build(iter_documents(corpus_dir), store_positions=True)
    _ = search(ix, "turbofan compressor stall", backend="python", k=10)
    profiler.disable()

    stream = io.StringIO()
    ps = pstats.Stats(profiler, stream=stream).sort_stats("cumtime")
    ps.print_stats(12)
    print("=== cProfile Top Cumulative Functions (Index + Scalar Search) ===")
    print(stream.getvalue())

    svg_out = Path("docs/lab08_flamegraph.svg")
    _write_flamegraph_svg(ps, svg_out)
    print(f"Saved flame graph SVG -> {svg_out}\n")

    view = get_numpy_view(ix)
    bm25 = BM25()

    queries = [
        ("common term (`report`)", "report"),
        ("rare term (`coroutines`)", "coroutines"),
        ("3-term query (`turbofan compressor stall`)", "turbofan compressor stall"),
    ]

    for _, q in queries:
        search(ix, q, scorer=bm25, backend="python", k=10)
        search(ix, q, scorer=bm25, backend="numpy", numpy_view=view, k=10)

    print("=== Lab 08: NumPy Vectorized Scorer vs. Lab 03 Scalar Scorer ===")
    print("| Query | Docs matched | Lab 3 scorer (ms) | NumPy scorer (ms) | Speedup |")
    print("|---|---:|---:|---:|---:|")

    for label, q in queries:
        matched_count = len(search(ix, q, scorer=bm25, backend="numpy", numpy_view=view, k=1000))
        iters = 200

        py_times: list[float] = []
        np_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(iters):
                search(ix, q, scorer=bm25, backend="python", k=10)
            py_times.append(((time.perf_counter() - t0) / iters) * 1000.0)

            t1 = time.perf_counter()
            for _ in range(iters):
                search(ix, q, scorer=bm25, backend="numpy", numpy_view=view, k=10)
            np_times.append(((time.perf_counter() - t1) / iters) * 1000.0)

        med_py = statistics.median(py_times)
        med_np = statistics.median(np_times)
        speedup = med_py / max(med_np, 1e-6)
        print(f"| {label} | {matched_count} | {med_py:.4f} | {med_np:.4f} | {speedup:.2f}× |")

    tmp_dir = Path(tempfile.mkdtemp(prefix="findex_lab08_"))
    try:
        bin_path = tmp_dir / "index.bin"
        mm_dir = tmp_dir / "memmap_idx"
        save(ix, bin_path, fmt="binary")
        view.save_memmap(mm_dir)

        t_bin = time.perf_counter()
        _ = load(bin_path)
        bin_ms = (time.perf_counter() - t_bin) * 1000.0

        t_mm = time.perf_counter()
        _ = NumpyIndexView.load_memmap(mm_dir)
        mm_ms = (time.perf_counter() - t_mm) * 1000.0
        print(f"\nIndex load: binary={bin_ms:.2f} ms vs. np.memmap={mm_ms:.2f} ms\n")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sem_idx = SemanticIndex.build(iter_documents(corpus_dir), use_sbert=False)

    orig_kw: list[float] = []
    orig_sem: list[float] = []
    orig_hyb: list[float] = []
    para_kw: list[float] = []
    para_sem: list[float] = []
    para_hyb: list[float] = []

    for q_text, is_para, expected_kw in EVAL_QUERIES:
        kw_hits = search(ix, q_text, mode="keyword", k=5)
        sem_hits = search(ix, q_text, mode="semantic", semantic_index=sem_idx, k=5)
        hyb_hits = search(ix, q_text, mode="hybrid", semantic_index=sem_idx, k=5)

        p_kw = _precision_at_5(ix, [h.doc_id for h in kw_hits], expected_kw)
        p_sem = _precision_at_5(ix, [h.doc_id for h in sem_hits], expected_kw)
        p_hyb = _precision_at_5(ix, [h.doc_id for h in hyb_hits], expected_kw)

        if is_para:
            para_kw.append(p_kw)
            para_sem.append(p_sem)
            para_hyb.append(p_hyb)
        else:
            orig_kw.append(p_kw)
            orig_sem.append(p_sem)
            orig_hyb.append(p_hyb)

    print("=== Lab 08: Retrieval Evaluation (Precision@5 across 15 Queries) ===")
    print("| Query subset | Keyword (BM25) | Semantic (Cosine) | Hybrid (RRF) |")
    print("|---|---:|---:|---:|")
    print(
        f"| Original 10 queries | {statistics.mean(orig_kw):.2f} | "
        f"{statistics.mean(orig_sem):.2f} | {statistics.mean(orig_hyb):.2f} |"
    )
    print(
        f"| 5 Paraphrase queries | {statistics.mean(para_kw):.2f} | "
        f"{statistics.mean(para_sem):.2f} | {statistics.mean(para_hyb):.2f} |"
    )
    print(
        f"| **All 15 queries (overall)** | **{statistics.mean(orig_kw + para_kw):.2f}** | "
        f"**{statistics.mean(orig_sem + para_sem):.2f}** | "
        f"**{statistics.mean(orig_hyb + para_hyb):.2f}** |"
    )


if __name__ == "__main__":
    main()
