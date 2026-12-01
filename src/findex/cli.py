"""Command-line interface for `findex` powered by Typer and Rich."""

from __future__ import annotations

import asyncio
import itertools
import json
import logging
import os
import re
import sys
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from findex.corpus import iter_documents
from findex.crawler.crawl import CrawlStats, crawl
from findex.crawler.fetch import CrawlLogRecord, write_crawl_log
from findex.index import ExecutorName, Index, build_parallel, open_index
from findex.models import Document
from findex.query import EngineMode, QuerySyntaxError
from findex.scoring import BM25, Scorer, TfIdf
from findex.search import ScorerBackend, ScorerName, SearchMode, search
from findex.semantic import SemanticIndex
from findex.store import FormatName, save

app = typer.Typer(
    name="findex",
    help="Streaming inverted-index search engine CLI.",
    no_args_is_help=True,
)
stdout_console = Console(width=160)
stderr_console = Console(stderr=True)


def _configure_logging(verbosity: int) -> None:
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG
    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


@app.callback()
def root_callback(
    verbose: Annotated[
        int,
        typer.Option("-v", "--verbose", count=True, help="Increase diagnostic verbosity (-v/-vv)."),
    ] = 0,
) -> None:
    """Configure application-wide stderr logging once."""
    _configure_logging(verbose)


def _render_crawl_table(stats: CrawlStats, seed_url: str, max_pages: int) -> Table:
    table = Table(title=f"Crawling {seed_url} (budget: {max_pages} pages)")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Pages fetched", f"{stats.pages_fetched} / {max_pages}")
    table.add_row("Throughput", f"{stats.pages_per_sec:.2f} pages/s")
    table.add_row("In-flight requests", str(stats.in_flight))
    table.add_row("Frontier queue depth", str(stats.queue_depth))
    table.add_row("Errors", str(stats.errors))
    table.add_row("Downloaded", f"{stats.bytes_downloaded / 1024:.1f} KiB")
    return table


def _format_rich_snippet(snippet: str) -> str:
    escaped = escape(snippet)
    return re.sub(r"\\\[([^\]]+)\]", r"[bold yellow]\1[/bold yellow]", escaped)


@app.command("embed")
def embed_cmd(
    corpus: Annotated[
        Path,
        typer.Argument(help="Directory of .txt files, .jsonl file, or saved index."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination directory for semantic embeddings."),
    ] = Path("index_sem"),
    model: Annotated[
        str,
        typer.Option("--model", "-m", help="Embedding model identifier."),
    ] = "all-MiniLM-L6-v2",
) -> None:
    """Chunk documents and compute unit-normalized dense semantic embeddings."""
    try:
        if not corpus.exists():
            raise FileNotFoundError(f"Corpus path not found: {corpus}")

        t0 = time.perf_counter()
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=stderr_console,
            transient=True,
        ) as progress:
            progress.add_task(f"Computing dense passage embeddings ({model})...", total=None)
            if corpus.is_file() and corpus.suffix.lower() in {".bin", ".pkl"}:
                with open_index(corpus) as ix:
                    docs: list[Document] = []
                    for did in ix.all_doc_ids():
                        meta = ix.get_doc_meta(did)
                        p = Path(meta.path.split(":")[0])
                        txt = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
                        docs.append(
                            Document(doc_id=did, path=meta.path, title=meta.title, text=txt)
                        )
                sem = SemanticIndex.build(docs, model_name=model)
            else:
                sem = SemanticIndex.build(iter_documents(corpus), model_name=model)
            sem.save(out)

        elapsed_s = time.perf_counter() - t0
        n_chunks, dim = sem.embeddings.shape
        stdout_console.print(
            f"[green]Embedded[/green] {n_chunks} passages (dim={dim}, backend={sem.backend}) -> "
            f"[bold]{out}[/bold] in {elapsed_s:.2f}s"
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        stderr_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("serve")
def serve_cmd(
    index_path: Annotated[
        Path,
        typer.Argument(help="Path to a saved binary/pickle index file."),
    ] = Path("index.bin"),
    sem_dir: Annotated[
        Path | None,
        typer.Option("--sem-dir", help="Optional semantic embeddings directory."),
    ] = None,
    host: Annotated[
        str,
        typer.Option("--host", "-h", help="Bind interface address."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", "-p", min=1, max=65535, help="Bind TCP port."),
    ] = 8000,
    reload: Annotated[
        bool,
        typer.Option("--reload", help="Enable auto-reload during development."),
    ] = False,
) -> None:
    """Serve the inverted index over HTTP with FastAPI and Uvicorn."""
    if not index_path.exists():
        stderr_console.print(f"[red]Error:[/red] Index file not found: {index_path}")
        raise typer.Exit(code=1)

    os.environ["FINDEX_INDEX_PATH"] = str(index_path.resolve())
    if sem_dir is not None and sem_dir.exists():
        os.environ["FINDEX_SEMANTIC_DIR"] = str(sem_dir.resolve())

    stdout_console.print(
        f"[green]Serving[/green] [bold]{index_path}[/bold] at "
        f"[cyan]http://{host}:{port}[/cyan] (OpenAPI docs: /docs)"
    )
    uvicorn.run("findex.api:app", host=host, port=port, reload=reload)


@app.command("crawl")
def crawl_cmd(
    seed_url: Annotated[str, typer.Argument(help="Starting seed URL to crawl.")],
    max_pages: Annotated[
        int,
        typer.Option("--max-pages", "-m", min=1, help="Maximum number of pages to fetch."),
    ] = 500,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", "-c", min=1, help="Maximum concurrent in-flight requests."),
    ] = 10,
    per_host: Annotated[
        int,
        typer.Option("--per-host", help="Maximum concurrent requests per host."),
    ] = 2,
    delay: Annotated[
        float,
        typer.Option("--delay", min=0.0, help="Minimum delay (seconds) between same-host hits."),
    ] = 0.1,
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination JSON-lines (.jsonl) corpus file."),
    ] = Path("data/crawl.jsonl"),
    log_file: Annotated[
        Path,
        typer.Option("--log", help="Destination per-URL crawl log file."),
    ] = Path("crawl.log"),
    debug: Annotated[
        bool,
        typer.Option("--debug", help="Run asyncio event loop in debug mode."),
    ] = False,
) -> None:
    """Politely crawl web pages starting from SEED_URL and stream them to JSONL."""
    stats = CrawlStats()
    records: list[CrawlLogRecord] = []

    async def _run_crawl() -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with (
            out.open("w", encoding="utf-8") as handle,
            Live(
                _render_crawl_table(stats, seed_url, max_pages),
                console=stderr_console,
                refresh_per_second=8,
                transient=True,
            ) as live,
        ):
            async for page in crawl(
                [seed_url],
                max_pages=max_pages,
                concurrency=concurrency,
                per_host=per_host,
                min_delay=delay,
                stats=stats,
                log_records=records,
            ):
                payload = {
                    "url": page.url,
                    "title": page.title,
                    "text": page.text,
                    "fetched_at": page.fetched_at,
                }
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                handle.flush()
                live.update(_render_crawl_table(stats, seed_url, max_pages))

    try:
        asyncio.run(_run_crawl(), debug=debug)
        write_crawl_log(log_file, records)
        stdout_console.print(
            f"[green]Crawled[/green] {stats.pages_fetched} pages in {stats.elapsed_s:.2f}s "
            f"({stats.pages_per_sec:.2f} pages/s, errors={stats.errors}) -> "
            f"[bold]{out}[/bold] (log: {log_file})"
        )
    except (ValueError, OSError) as exc:
        stderr_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("index")
def index_cmd(
    corpus: Annotated[Path, typer.Argument(help="Directory of .txt files or a .jsonl file.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output index file path.")],
    positions: Annotated[
        bool,
        typer.Option("--positions/--no-positions", help="Store token offsets for phrase search."),
    ] = True,
    limit: Annotated[
        int | None,
        typer.Option("--limit", "-n", help="Index only the first N documents."),
    ] = None,
    fmt: Annotated[
        FormatName,
        typer.Option("--format", "-f", help="Serialization format (binary or pickle)."),
    ] = "binary",
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", min=1, help="Number of parallel workers."),
    ] = os.cpu_count() or 4,
    executor: Annotated[
        ExecutorName,
        typer.Option("--executor", "-x", help="Executor backend (serial, threads, processes)."),
    ] = "processes",
) -> None:
    """Build an inverted index from CORPUS and save it to OUT."""
    try:
        if not corpus.exists():
            raise FileNotFoundError(f"Corpus path not found: {corpus}")

        tracemalloc.start()
        t0 = time.perf_counter()
        merge_s = 0.0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=stderr_console,
            transient=True,
        ) as progress:
            task = progress.add_task(
                f"Indexing corpus ({executor}, workers={workers})...",
                total=None,
            )

            if corpus.is_dir():
                doc_paths = sorted(p for p in corpus.rglob("*.txt") if p.is_file())
                if limit is not None:
                    doc_paths = doc_paths[:limit]
                ix, merge_s = build_parallel(
                    doc_paths,
                    workers=workers,
                    executor=executor,
                    store_positions=positions,
                )
            else:
                raw_stream: Iterable[Document] = iter_documents(corpus)
                if limit is not None:
                    raw_stream = itertools.islice(raw_stream, limit)
                ix = Index.build(raw_stream, store_positions=positions)

            progress.update(task, description="Saving index to disk...")
            save(ix, out, fmt=fmt)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        stdout_console.print(
            f"[green]Indexed[/green] {ix.num_docs} docs ({len(ix)} terms) -> [bold]{out}[/bold] "
            f"[{executor}, w={workers}] in {elapsed_ms:.1f} ms "
            f"(merge: {merge_s * 1000:.1f} ms, peak RAM: {peak / 1024:.1f} KiB)"
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        stderr_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("search")
def search_cmd(
    index_path: Annotated[Path, typer.Argument(help="Path to a saved index file.")],
    query: Annotated[str, typer.Argument(help="Boolean/phrase or natural-language search query.")],
    k: Annotated[int, typer.Option("--k", "-k", help="Maximum number of results.")] = 10,
    scorer: Annotated[
        ScorerName,
        typer.Option("--scorer", "-s", help="Ranking function (bm25 or tfidf)."),
    ] = "bm25",
    engine: Annotated[
        EngineMode,
        typer.Option("--engine", "-e", help="Boolean intersection engine (merge or set)."),
    ] = "merge",
    backend: Annotated[
        ScorerBackend,
        typer.Option("--backend", "-b", help="Scoring engine (numpy or python)."),
    ] = "numpy",
    mode: Annotated[
        SearchMode,
        typer.Option("--mode", "-m", help="Retrieval mode (keyword, semantic, or hybrid)."),
    ] = "keyword",
    sem_dir: Annotated[
        Path,
        typer.Option("--sem-dir", help="Directory containing saved semantic embeddings."),
    ] = Path("index_sem"),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON lines to stdout for piping."),
    ] = False,
) -> None:
    """Query a saved inverted index and print ranked results."""
    try:
        scorer_impl: Scorer = BM25() if scorer == "bm25" else TfIdf()
        sem_idx = SemanticIndex.load(sem_dir) if mode != "keyword" and sem_dir.exists() else None
        with open_index(index_path) as ix:
            results = search(
                ix,
                query,
                scorer=scorer_impl,
                k=k,
                engine=engine,
                backend=backend,
                mode=mode,
                semantic_index=sem_idx,
            )

        if as_json:
            for res in results:
                record = {
                    "doc_id": res.doc_id,
                    "score": round(res.score, 6),
                    "title": res.title,
                    "snippet": res.snippet,
                }
                sys.stdout.write(json.dumps(record, ensure_ascii=False) + "\n")
            return

        if not results:
            stdout_console.print("[yellow]No matching documents found.[/yellow]")
            return

        label = f"{mode.upper()}/{scorer.upper()}" if mode != "keyword" else scorer.upper()
        table = Table(title=f"Search results for: {query!r} ({label})", width=150)
        table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
        table.add_column("Doc ID", justify="right", style="magenta", no_wrap=True)
        table.add_column("Score", justify="right", style="green", no_wrap=True)
        table.add_column("Title", style="bold", no_wrap=True)
        table.add_column("Snippet")

        for rank, res in enumerate(results, start=1):
            table.add_row(
                str(rank),
                str(res.doc_id),
                f"{res.score:.4f}",
                res.title,
                _format_rich_snippet(res.snippet),
            )
        stdout_console.print(table)
    except (FileNotFoundError, QuerySyntaxError, ValueError, OSError) as exc:
        stderr_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command("stats")
def stats_cmd(
    index_path: Annotated[Path, typer.Argument(help="Path to a saved index file.")],
    top: Annotated[int, typer.Option("--top", help="Show top N most frequent terms.")] = 15,
) -> None:
    """Display summary statistics for a saved inverted index."""
    try:
        with open_index(index_path) as ix:
            total_tokens = sum(ix.doc_length(did) for did in ix.all_doc_ids())
            term_totals: Counter[str] = Counter()
            for term, plist in ix.items():
                term_totals[term] = sum(p.tf for p in plist)

            summary = Table(title=f"Index Statistics: {index_path.name}")
            summary.add_column("Metric", style="bold cyan")
            summary.add_column("Value", justify="right")
            summary.add_row("Documents", str(ix.num_docs))
            summary.add_row("Total tokens", str(total_tokens))
            summary.add_row("Vocabulary size", str(len(ix)))
            summary.add_row("Avg doc length", f"{ix.avg_doc_length:.2f}")
            summary.add_row("Positions stored", "Yes" if ix.has_positions else "No")
            stdout_console.print(summary)

            top_table = Table(title=f"Top-{top} Terms")
            top_table.add_column("Rank", justify="right", style="cyan")
            top_table.add_column("Term", style="bold")
            top_table.add_column("Collection TF", justify="right", style="green")
            top_table.add_column("Doc Freq (DF)", justify="right")
            for rank, (term, tf_sum) in enumerate(term_totals.most_common(top), start=1):
                top_table.add_row(str(rank), term, str(tf_sum), str(ix.df(term)))
            stdout_console.print(top_table)
    except (FileNotFoundError, ValueError, OSError) as exc:
        stderr_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
