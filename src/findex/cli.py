"""Command-line interface for `findex` powered by Typer and Rich."""

from __future__ import annotations

import itertools
import json
import logging
import os
import sys
import time
import tracemalloc
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from findex.corpus import iter_documents
from findex.index import ExecutorName, Index, build_parallel, open_index
from findex.models import Document
from findex.query import EngineMode, QuerySyntaxError
from findex.scoring import BM25, Scorer, TfIdf
from findex.search import ScorerName, search
from findex.store import FormatName, save

app = typer.Typer(
    name="findex",
    help="Streaming inverted-index search engine CLI.",
    no_args_is_help=True,
)
stdout_console = Console()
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
    query: Annotated[str, typer.Argument(help="Boolean/phrase search query.")],
    k: Annotated[int, typer.Option("--k", "-k", help="Maximum number of results.")] = 10,
    scorer: Annotated[
        ScorerName,
        typer.Option("--scorer", "-s", help="Ranking function (bm25 or tfidf)."),
    ] = "bm25",
    engine: Annotated[
        EngineMode,
        typer.Option("--engine", "-e", help="Boolean intersection engine (merge or set)."),
    ] = "merge",
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON lines to stdout for piping."),
    ] = False,
) -> None:
    """Query a saved inverted index and print ranked results."""
    try:
        scorer_impl: Scorer = BM25() if scorer == "bm25" else TfIdf()
        with open_index(index_path) as ix:
            results = search(ix, query, scorer=scorer_impl, k=k, engine=engine)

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

        table = Table(title=f"Search results for: {query!r} ({scorer.upper()})")
        table.add_column("Rank", justify="right", style="cyan", no_wrap=True)
        table.add_column("Doc ID", justify="right", style="magenta")
        table.add_column("Score", justify="right", style="green")
        table.add_column("Title", style="bold")
        table.add_column("Snippet")

        for rank, res in enumerate(results, start=1):
            rich_snippet = res.snippet.replace("[", "[bold yellow]").replace("]", "[/bold yellow]")
            table.add_row(
                str(rank),
                str(res.doc_id),
                f"{res.score:.4f}",
                res.title,
                rich_snippet,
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
