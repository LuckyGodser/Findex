"""Tests for parallel partial indexing, merging, and executor equivalence."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from findex.cli import app
from findex.corpus import iter_documents
from findex.index import ExecutorName, Index, build_parallel, build_partial, merge
from findex.store import save

runner = CliRunner()


def test_serial_partial_merge_matches_lab4_build(sample_corpus_dir: Path) -> None:
    doc_paths = sorted(p for p in sample_corpus_dir.rglob("*.txt") if p.is_file())
    expected = Index.build(iter_documents(sample_corpus_dir), store_positions=True)
    actual = merge([build_partial(doc_paths, start_doc_id=0, store_positions=True)])

    assert actual.num_docs == expected.num_docs
    assert actual.avg_doc_length == pytest.approx(expected.avg_doc_length)
    assert dict(actual.items()) == dict(expected.items())
    for doc_id in expected.all_doc_ids():
        assert actual.get_doc_meta(doc_id) == expected.get_doc_meta(doc_id)


@pytest.mark.parametrize("executor", ["serial", "threads", "processes"])
@pytest.mark.parametrize("workers", [1, 2, 4])
def test_executors_produce_byte_identical_indexes(
    sample_corpus_dir: Path,
    tmp_path: Path,
    executor: ExecutorName,
    workers: int,
) -> None:
    doc_paths = sorted(p for p in sample_corpus_dir.rglob("*.txt") if p.is_file())
    baseline_ix, _ = build_parallel(doc_paths, workers=1, executor="serial")
    baseline_bin = tmp_path / "baseline.bin"
    save(baseline_ix, baseline_bin, fmt="binary")

    ix, merge_s = build_parallel(doc_paths, workers=workers, executor=executor)
    out_bin = tmp_path / f"{executor}_{workers}.bin"
    save(ix, out_bin, fmt="binary")

    assert merge_s >= 0.0
    assert dict(ix.items()) == dict(baseline_ix.items())
    assert out_bin.read_bytes() == baseline_bin.read_bytes()


def test_parallel_empty_corpus() -> None:
    ix, _ = build_parallel([], workers=4, executor="processes")
    assert ix.num_docs == 0
    assert len(ix) == 0


@pytest.mark.parametrize("executor", ["threads", "processes"])
def test_worker_exception_surfaces_immediately(
    tmp_path: Path,
    executor: ExecutorName,
) -> None:
    valid = tmp_path / "ok.txt"
    valid.write_text("turbofan engine airflow", encoding="utf-8")
    missing = tmp_path / "does_not_exist.txt"

    with pytest.raises(FileNotFoundError):
        build_parallel([valid, missing], workers=2, executor=executor)


def test_cli_index_executor_flags(sample_corpus_dir: Path, tmp_path: Path) -> None:
    out_threads = tmp_path / "threads.bin"
    out_procs = tmp_path / "procs.bin"

    res1 = runner.invoke(
        app,
        [
            "index",
            str(sample_corpus_dir),
            "--out",
            str(out_threads),
            "--executor",
            "threads",
            "-w",
            "2",
        ],
    )
    assert res1.exit_code == 0

    res2 = runner.invoke(
        app,
        [
            "index",
            str(sample_corpus_dir),
            "--out",
            str(out_procs),
            "--executor",
            "processes",
            "-w",
            "2",
        ],
    )
    assert res2.exit_code == 0
    assert out_threads.read_bytes() == out_procs.read_bytes()
