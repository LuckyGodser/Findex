"""Shared pytest fixtures for findex test suite."""

from __future__ import annotations

from pathlib import Path

import pytest

from findex.corpus import iter_documents
from findex.index import Index


@pytest.fixture(scope="session")
def sample_corpus_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("corpus")
    docs = {
        "doc0.txt": (
            "Turbofan Engine Diagnostics\n"
            "Modern high-bypass turbofan engines use vibration sensors and exhaust gas "
            "temperature monitoring to detect compressor stall early."
        ),
        "doc1.txt": (
            "Flight Control Systems\n"
            "Fly-by-wire flight control computers process airspeed, angle of attack, and "
            "inertial reference data in real time."
        ),
        "doc2.txt": (
            "Python Async Event Loop\n"
            "Python async and await syntax schedules coroutines on an event loop without "
            "blocking OS threads."
        ),
        "doc3.txt": (
            "Turbofan Compressor Maintenance\n"
            "Compressor blade inspection prevents surge and stall. Turbofan maintenance "
            "schedules rely on flight cycles and turbine temperature logs."
        ),
        "doc4.txt": (
            "Авіаційна навігація та безпека\n"
            "Сучасні повітряні судна використовують супутникову навігацію та інерціальні "
            "системи для точного контролю маршруту."
        ),
        "doc5.txt": (
            "Repeated Term Stress Document\n"
            + ("turbofan " * 25)
            + "engine diagnostics summary in a much longer technical report covering airframe "
            "hydraulics avionics landing gear and fuel systems across fifty pages of manuals."
        ),
    }
    for name, content in docs.items():
        (root / name).write_text(content, encoding="utf-8")
    return root


@pytest.fixture(scope="session")
def built_index(sample_corpus_dir: Path) -> Index:
    return Index.build(iter_documents(sample_corpus_dir), store_positions=True)
