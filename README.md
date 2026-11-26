# `findex` — Streaming Inverted-Index Search Engine (Labs 01–04)

![CI](https://github.com/LuckyGodser/findex/actions/workflows/ci.yml/badge.svg)

A memory-conscious search engine built from first principles in Python (`src/` layout, `uv`-managed, strictly typed for `pyright`, tested with `pytest` and `Hypothesis`, and packaged as a `typer` + `rich` CLI).

**Author:** Oleksandr Soroka (Group Ба-272-23-1-ЛЕ, Kyiv Aviation Institute)

---

## Quick Start

```bash
# 1. Install dependencies and dev tools
uv sync --all-extras --dev

# 2. Generate the 1,000-document aviation & engineering corpus under data/ (ignored by git)
uv run python scripts/make_corpus.py

# 3. Build and save the binary inverted index with token positions
uv run findex index data/ --out index.bin --positions

# 4. Run ranked BM25 / TF-IDF searches with boolean & phrase syntax
uv run findex search index.bin 'turbofan AND (stall OR surge) NOT "event loop"' --k 5
uv run findex search index.bin '"fly-by-wire" airspeed' --scorer tfidf --json

# 5. Inspect index statistics
uv run findex stats index.bin
```

---

## Corpus & Tokenization Policy (Lab 01)

- **Corpus source:** Synthetic multi-topic technical corpus (`scripts/make_corpus.py`, 1,000 plain-text reports covering turbofan diagnostics, fly-by-wire flight control, Python generators, ADS-B avionics, and Ukrainian aviation safety notes). `data/` is excluded via `.gitignore`.
- **Unicode & normalization:** Every document is normalized with `unicodedata.normalize("NFC", text)` followed by locale-independent `str.casefold()` (so `"Straße"` and `"STRASSE"` both become `"strasse"`, and `"café"` matches `"cafe\u0301"`).
- **Token boundaries (`re.finditer`):** Uses `r"\w+(?:['\u2019-]\w+)*"`:
  - Preserves internal apostrophes (`don't`, `п'ять`) and hyphenated technical terms (`fly-by-wire`, `turbofan-engine`) as single tokens.
  - Preserves digits and alphanumeric identifiers (`737`, `272`).
  - Strips surrounding punctuation and whitespace lazily without materializing token lists.

---

## Benchmarks & Measurements (Labs 01–03)

Reproduce all tables below on any machine via:

```bash
uv run python scripts/run_benchmarks.py
```

### Lab 01: Eager vs. Lazy Stats

| Version | Documents | Peak memory | Elapsed |
|---|---:|---:|---:|
| eager (lists) | 1000 | 16858.7 KiB | 725.8 ms |
| lazy (generators) | 1000 | 555.9 KiB | 785.2 ms |

### Lab 02: Postings Memory Study

| Postings representation | Peak memory (build) | Index file size | Load time |
|---|---:|---:|---:|
| list[Posting] (plain @dataclass) | 12779.4 KiB | 2165.6 KiB | 811.64 ms |
| list[Posting] (slots=True) | 5190.4 KiB | 1787.5 KiB | 895.70 ms |
| array('I') pairs (doc_ids, tfs) | 948.2 KiB | 1750.5 KiB | 637.02 ms |

### Lab 02: Serialization Formats

| Format | File size | Save time | Load time |
|---|---:|---:|---:|
| Custom binary (`array('I')`) | 1750.5 KiB | 94.23 ms | 210.97 ms |
| Python `pickle` | 1787.5 KiB | 823.41 ms | 291.95 ms |

### Lab 02: Two-Pointer Merge vs. Set Intersection (1,000 iterations)

| Term pair | Merge time | Set time |
|---|---:|---:|
| Common terms (`and` & `report`) | 301.40 ms | 94.79 ms |
| Rare terms (`0000` & `0001`) | 0.58 ms | 0.71 ms |

### Lab 03: Ranking Evaluation (Precision@5 over 10 queries)

| Scorer | Mean Precision@5 |
|---|---:|
| TF-IDF | 0.68 |
| BM25 (`k1=1.5, b=0.75`) | 0.74 |

### Why Eager vs. Lazy Memory Differs (Lab 01)

In the **eager** pipeline, `list(docs)` retains all 1,000 `Document` objects and their full text strings simultaneously in RAM, and `[list(tokenize(doc.text)) for doc in all_docs]` allocates a second copy of every token string inside nested Python lists before `Counter` even starts. In the **lazy** generator pipeline (`iter_documents` chained into `tokenize`), only a single `Document` and its current `re.Match` exist in memory at any instant; once a document's tokens are counted, its strings become eligible for garbage collection immediately, leaving only the compact vocabulary `Counter` in RAM.

### Where the Bytes Go in Postings Representations (Lab 02)

1. **Plain `@dataclass` (`list[PostingPlain]`):** Every posting instance carries a per-object `__dict__` (~104 bytes) plus standard object header overhead, inflating RAM usage by several multiples.
2. **`@dataclass(frozen=True, slots=True)` (`list[Posting]`):** Eliminates per-instance `__dict__` and weakref pointers by storing fields in fixed C-level descriptor slots, cutting memory per posting by roughly 2–3× while keeping postings immutable and hashable.
3. **`array('I')` pairs (`doc_ids`, `tfs`):** Eliminates per-posting Python object headers entirely, packing unsigned 32-bit integers into contiguous 4-byte C buffers (9× smaller than 28-byte Python `int` objects).

**Security note on `pickle`:** `store.load_pickle()` is restricted strictly to locally generated index files. Because `pickle.load()` executes arbitrary Python bytecode during deserialization, untrusted or network-downloaded index files must only be loaded via the safe `FIDX0001` binary format (`store.load_binary()`).

---

## Ranking Sanity Checks & Caching (Lab 03)

1. **Rare vs. common term weighting:** Querying `coroutines OR turbofan` ranks the document containing the rare term `coroutines` above documents matching only the frequent term `turbofan` due to higher IDF weight (`log(1 + (N - df + 0.5) / (df + 0.5))`).
2. **BM25 term-frequency saturation (`k1 = 1.5`):** Repeating `turbofan` 25 times in a document yields diminishing marginal score increases compared to linear TF, preventing keyword stuffing from dominating concise relevant reports.
3. **Document-length normalization (`b = 0.75`):** A concise report matching `diagnostics` outranks a verbose multi-page manual containing a single occurrence of `diagnostics`.
4. **Decorators & caching:** `@timed` logs millisecond durations for `Index.build`, `search`, `save_*`, and `load_*` when invoked with `-vv`; `@functools.lru_cache(maxsize=256)` memoizes parsed AST evaluation for repeated queries.

---

## Testing, Type Checking & Release (Lab 04)

```bash
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest --cov=findex --cov-report=term-missing
uv build
```

- **Test suite:** Covers Unicode/NFC tokenization, lazy corpus streaming, malformed UTF-8/JSONL recovery, two-pointer merge vs. set oracles (including Hypothesis property-based tests), `Index` dunder protocols (`len`, `in`, `[]`, `iter`, `repr`), `open_index` context manager cleanup, recursive-descent query AST equality, BM25/TF-IDF ranking sanity checks, snippet highlighting, cache hits, and `Typer` CLI commands (`index`, `search --json`, `stats`).
- **Deliberately excluded from coverage:** `if __name__ == "__main__":` module entry guards.
