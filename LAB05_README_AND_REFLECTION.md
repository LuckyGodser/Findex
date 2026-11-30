# Lab 05 — README Section & Whiteboard Reflection Cheat-Sheet

## 1. Ready-to-Paste Section for `README.md`
*(Replace the placeholder numbers in brackets `[...]` with the actual numbers printed by `scripts/bench_lab05.py`)*

```markdown
## Lab 05: Parallel Indexing, Concurrency, and the GIL

### Machine & Methodology
- **CPU:** [YOUR CPU MODEL, e.g., AMD Ryzen 7 / Intel Core i7] ([N] logical cores)
- **Corpus:** [N_DOCS] documents (`data/corpus`)
- **Methodology:** 1 warm-up run followed by 3 timed runs per configuration (`time.perf_counter()` for wall time, `time.process_time()` for parent CPU time, peak RSS, and isolated sequential `merge()` time).

### Benchmark Results (Standard CPython vs. Free-Threaded `3.13t`)

| Executor | Workers | Wall (s, median) | CPU (s) | Peak RSS (MB) | Merge (s) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| serial | 1 | [0.000] | [0.000] | [0.0] | [0.000] | 1.00× |
| threads (GIL=True) | 2 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| threads (GIL=True) | 4 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| threads (GIL=True) | 8 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| processes | 2 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| processes | 4 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| processes | 8 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| threads (`3.13t`, GIL=False) | 4 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |
| threads (`3.13t`, GIL=False) | 8 | [0.000] | [0.000] | [0.0] | [0.000] | [0.00×] |

![Indexing Speedup](docs/lab05_speedup.png)

### Why One Strategy Wins: GIL, Pickling Tax, Amdahl's Law, and Free-Threading

1. **CPU-Bound vs. I/O-Bound & Why Threads Stalled Under the GIL:**
   Indexing in `findex` is predominantly **CPU-bound**: regex tokenization, lowercase normalization, position tracking, and building `dict`/`Posting` objects spend ~90% of execution time evaluating Python bytecode. In standard CPython, the **Global Interpreter Lock (GIL)** serializes bytecode execution so only one thread holds the lock at any instant (switching roughly every `5 ms`). Adding 4 or 8 threads introduces lock contention and OS context-switching overhead without parallelizing CPU work—resulting in `~1.0×` (or slightly slower) wall time. Conversely, when benchmarking pure disk reads (an **I/O-bound** task where C `read()` syscalls release the GIL), threads overlap wait times and scale cleanly.

2. **Why Processes Scaled — and What They Cost (Pickling Tax & Memory):**
   `ProcessPoolExecutor` spawns separate OS processes, each with its own Python interpreter, memory space, and independent GIL. All worker cores execute tokenization simultaneously, making `--executor processes` the fastest backend (and our new CLI default). However, escaping the GIL has a measurable price:
   - **Data transfer (pickling tax):** Workers receive only compact file paths (`list[Path]`) and pre-assigned `start_doc_id` offsets rather than raw document strings, minimizing input IPC, but each worker still pickles its `PartialIndex` back over a pipe to the parent process.
   - **Process startup & RSS:** Under the `spawn` start method, each worker initializes a fresh interpreter and re-imports `findex`, multiplying total memory footprint across workers and adding serialization CPU overhead.

3. **Amdahl's Law in the Sequential `merge()` Step:**
   Our architecture follows a **map-reduce** pattern: `build_partial` runs in parallel across chunks, while `merge()` concatenates and sorts posting lists per term sequentially in the parent process. By **Amdahl's law** ($S_{\max} = rac{1}{(1 - p) + p/N}$), the unparallelizable `merge()` fraction $(1 - p)$ caps maximum theoretical speedup regardless of core count. As worker count increases from 4 to 8+, the speedup curve flattens toward the ceiling dictated by `merge()` time and IPC deserialization.

4. **Free-Threaded Python (`3.13t`, PEP 703) & Race Condition Analysis:**
   Running the exact same `ThreadPoolExecutor` code on `python3.13t` (`sys._is_gil_enabled() == False`) removes the interpreter-wide lock, allowing multiple threads to execute Python bytecode concurrently on separate cores without multi-process pickling overhead. However, removing the GIL also removes accidental serialization of non-atomic bytecode sequences: a shared `counter += 1` (`LOAD_GLOBAL` → `BINARY_OP` → `STORE_GLOBAL`) loses updates under concurrent execution (`Unsafe < Expected`). Protecting shared state with `threading.Lock()`—or eliminating shared mutable state altogether via isolated per-chunk `PartialIndex` return values—restores deterministic correctness.
```

---

## 2. Whiteboard Reflection Cheat-Sheet (5-Minute Defense)

1. **What is the GIL, precisely? What does it protect and NOT protect?**
   - It is a mutex inside CPython ensuring only one thread executes Python bytecode at a time. It protects CPython's internal memory management (non-atomic reference counting `ob_refcnt` and internal C structures). It does **not** protect your application-level invariants: multi-bytecode operations like `counter += 1` or check-then-act on dicts/lists can still interleave every ~5 ms (`sys.getswitchinterval()`).
2. **Walk through what 8 threads were doing during threaded indexing:**
   - One thread held the GIL and tokenized documents while 7 threads waited on the GIL condition variable. Every ~5 ms, the interpreter forced a GIL drop/acquire cycle, causing thread wakeups, CPU cache invalidation, and zero true parallel CPU execution.
3. **Why did processes show 8 s wall time and 45 s CPU time?**
   - Wall time measures real clock duration; CPU time sums user+system CPU ticks across cores (or parent + child work). 8 cores working concurrently for ~5–6 s each accumulate ~40+ CPU-seconds, plus extra CPU cycles spent pickling/unpickling `PartialIndex` objects over IPC pipes.
4. **Why must `ProcessPoolExecutor` targets be module-level functions? What happens with a lambda?**
   - `pickle` serializes functions by importing their module and looking up `__qualname__` (`findex.index.build_partial`). Lambdas and nested functions have no importable top-level name and raise `PicklingError: Can't pickle <function <lambda>>`.
5. **`fork` vs `spawn`, danger of `fork`, and `if __name__ == "__main__"`:**
   - `fork` clones the parent's virtual memory (copy-on-write, fast, Unix-only), which is dangerous if the parent already started threads because locks held by other threads stay locked forever in the child (deadlock). `spawn` (default on Windows/macOS and Python 3.14+) starts a clean interpreter and re-imports the entry module. Without `if __name__ == "__main__":`, re-importing the script recursively spawns infinite worker processes.
6. **Amdahl's law when `merge` is 15% of serial time:**
   - $S_{\max} = rac{1}{1 - p} = rac{1}{0.15} pprox 6.67	imes$ maximum possible speedup even with infinite CPU cores.
7. **Why did `3.13t` expose a bug that standard Python hid?**
   - Under the GIL, a single bytecode or short sequence often completed within one 5 ms switch interval without true simultaneous execution on two cores. On `3.13t`, two cores execute `LOAD` and `STORE` at the exact same nanosecond, causing lost increments. The code was *never* thread-safe on normal Python—the GIL merely made the race rare.
8. **Why `counter += 1` is not atomic (`dis` bytecodes):**
   - `dis.dis` shows `LOAD_FAST` / `LOAD_DEREF` → `LOAD_CONST 1` → `BINARY_OP (+=)` → `STORE_FAST`. If Thread A loads `10`, gets preempted before `STORE`, Thread B loads `10` and writes `11`, and Thread A resumes and writes `11`, one increment is lost.
9. **Workloads for threads vs. processes vs. neither (→ Lab 6):**
   - **Threads:** blocking disk/network I/O with moderate concurrency (e.g., reading hundreds of files or calling C libraries like NumPy that release the GIL).
   - **Processes:** CPU-bound pure-Python work (tokenizing, parsing, index construction).
   - **Neither (`asyncio`, Lab 6):** massive network I/O (thousands of concurrent HTTP requests) where thousands of OS threads waste too much RAM and context-switching overhead.
