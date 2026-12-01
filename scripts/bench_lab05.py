"""Benchmark serial, threaded, and process-based indexing + plot speedup curve."""

from __future__ import annotations

import os
import platform
import statistics
import sys
import threading
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from findex.index import ExecutorName, build_parallel


def _peak_rss_mb() -> float:
    """Return parent process peak RSS in MiB (cross-platform, stdlib only)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.PeakWorkingSetSize / (1024 * 1024)
        return 0.0

    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024.0


def measure_once(
    paths: list[Path],
    workers: int,
    executor: ExecutorName,
) -> tuple[float, float, float, float]:
    tracemalloc.start()
    t_wall_0 = time.perf_counter()
    t_cpu_0 = time.process_time()

    _, merge_s = build_parallel(paths, workers=workers, executor=executor)

    wall_s = time.perf_counter() - t_wall_0
    cpu_s = time.process_time() - t_cpu_0
    _, py_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = max(_peak_rss_mb(), py_peak / (1024 * 1024))
    return wall_s, cpu_s, rss_mb, merge_s


def _read_only(path: Path) -> int:
    return len(path.read_bytes())


def bench_io_bound_reads(paths: list[Path], workers: int = 8) -> None:
    """Pure I/O-bound file reads scale well with threads even under GIL."""
    t0 = time.perf_counter()
    serial_bytes = sum(_read_only(p) for p in paths)
    serial_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        thread_bytes = sum(pool.map(_read_only, paths))
    thread_s = time.perf_counter() - t1

    assert serial_bytes == thread_bytes
    print(
        f"\n[Bonus I/O-bound Disk Read] Files={len(paths)} | Serial={serial_s:.4f}s | "
        f"Threads(w={workers})={thread_s:.4f}s | Speedup={serial_s / max(thread_s, 1e-9):.2f}x"
    )


def demo_free_threaded_race() -> None:
    """Demonstrate lost updates on shared counter without Lock (exposed on 3.13t)."""
    n_threads = 8
    iters = 250_000
    expected = n_threads * iters

    unsafe_counter = 0

    def _inc_unsafe() -> None:
        nonlocal unsafe_counter
        for _ in range(iters):
            unsafe_counter += 1

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for f in [pool.submit(_inc_unsafe) for _ in range(n_threads)]:
            f.result()

    safe_counter = 0
    lock = threading.Lock()

    def _inc_safe() -> None:
        nonlocal safe_counter
        for _ in range(iters):
            with lock:
                safe_counter += 1

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        for f in [pool.submit(_inc_safe) for _ in range(n_threads)]:
            f.result()

    print(f"[Race Demo] Expected={expected} | Unsafe={unsafe_counter} | With Lock={safe_counter}")


def _save_plot(
    rows: list[tuple[ExecutorName, int, float, float, float, float, float]],
    worker_counts: list[int],
    gil_enabled: bool,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[Info] matplotlib not installed in this interpreter; skipping PNG plot.")
        return

    Path("docs").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    max_w = max(worker_counts)
    ax.plot([1, max_w], [1, max_w], "--", color="gray", label="Ideal linear speedup")

    for ex, marker in (("threads", "o"), ("processes", "s")):
        xs = [1] + [r[1] for r in rows if r[0] == ex]
        ys = [1.0] + [r[6] for r in rows if r[0] == ex]
        ax.plot(xs, ys, marker=marker, linewidth=2, label=ex)

    ax.set_xlabel("Workers")
    ax.set_ylabel("Speedup (x)")
    ax.set_title(f"findex indexing speedup (Python {sys.version.split()[0]}, GIL={gil_enabled})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_png = Path("docs/lab05_speedup.png")
    fig.savefig(out_png, dpi=150)
    print(f"\nSaved plot -> {out_png}")


def main() -> None:
    corpus_dir = Path("data/corpus")
    if not corpus_dir.exists():
        alt = Path("corpus")
        if alt.exists():
            corpus_dir = alt

    paths = sorted(p for p in corpus_dir.rglob("*.txt") if p.is_file())
    if not paths:
        raise SystemExit(
            f"Corpus not found in {corpus_dir}. Generate it first with: "
            "python -m uv run python scripts/make_corpus.py"
        )

    build_parallel(paths[: min(50, len(paths))], workers=1, executor="serial")

    cpu_cores = os.cpu_count() or 4
    worker_counts = sorted({1, 2, 4, 8, cpu_cores})
    configs: list[tuple[ExecutorName, int]] = [("serial", 1)]
    for ex in ("threads", "processes"):
        for w in worker_counts:
            if w > 1:
                configs.append((ex, w))

    rows: list[tuple[ExecutorName, int, float, float, float, float, float]] = []
    baseline_wall = 0.0

    for ex, w in configs:
        runs = [measure_once(paths, w, ex) for _ in range(3)]
        med_wall = statistics.median(r[0] for r in runs)
        med_cpu = statistics.median(r[1] for r in runs)
        med_rss = statistics.median(r[2] for r in runs)
        med_merge = statistics.median(r[3] for r in runs)
        if ex == "serial" and w == 1:
            baseline_wall = med_wall
        speedup = baseline_wall / med_wall if med_wall > 0 else 1.0
        rows.append((ex, w, med_wall, med_cpu, med_rss, med_merge, speedup))

    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    print(f"CPU: {platform.processor() or platform.machine()} ({cpu_cores} logical cores)")
    print(f"Python: {sys.version.split()[0]} | GIL enabled: {gil_enabled} | Docs: {len(paths)}\n")

    print(
        "| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MB) | Merge (s) | Speedup |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for ex, w, wall, cpu, rss, merge_s, sp in rows:
        print(f"| {ex} | {w} | {wall:.3f} | {cpu:.3f} | {rss:.1f} | {merge_s:.3f} | {sp:.2f}x |")

    _save_plot(rows, worker_counts, gil_enabled)
    bench_io_bound_reads(paths, workers=min(8, cpu_cores))
    demo_free_threaded_race()


if __name__ == "__main__":
    main()
