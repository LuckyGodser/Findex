"""findex: A streaming, memory-conscious search engine."""

from findex.index import Index, open_index
from findex.models import DocMeta, Document, Posting, SearchResult
from findex.scoring import BM25, Scorer, TfIdf
from findex.search import search

__version__ = "0.4.0"

__all__ = [
    "BM25",
    "DocMeta",
    "Document",
    "Index",
    "Posting",
    "Scorer",
    "SearchResult",
    "TfIdf",
    "__version__",
    "open_index",
    "search",
]
