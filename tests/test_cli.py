"""End-to-end CLI tests via Typer CliRunner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from findex.cli import app

runner = CliRunner()


def test_cli_index_search_stats_flow(sample_corpus_dir: Path, tmp_path: Path) -> None:
    idx_file = tmp_path / "test.bin"

    res_idx = runner.invoke(app, ["-vv", "index", str(sample_corpus_dir), "--out", str(idx_file)])
    assert res_idx.exit_code == 0
    assert idx_file.exists()

    res_search = runner.invoke(app, ["search", str(idx_file), "turbofan", "--k", "2"])
    assert res_search.exit_code == 0
    assert "Turbofan" in res_search.stdout

    res_json = runner.invoke(app, ["search", str(idx_file), '"event loop"', "--json"])
    assert res_json.exit_code == 0
    lines = [json.loads(line) for line in res_json.stdout.strip().splitlines()]
    assert len(lines) == 1
    assert lines[0]["doc_id"] == 2

    res_stats = runner.invoke(app, ["stats", str(idx_file), "--top", "5"])
    assert res_stats.exit_code == 0
    assert "Documents" in res_stats.stdout


def test_cli_error_exits_nonzero(tmp_path: Path) -> None:
    missing = tmp_path / "missing.bin"
    res = runner.invoke(app, ["search", str(missing), "hello"])
    assert res.exit_code == 1
