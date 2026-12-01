r"""Unicode-aware streaming tokenizer.

Tokenization policy:
1. Normalize input with Unicode NFC (`unicodedata.normalize("NFC", text)`) so canonically
   equivalent sequences (e.g., composed vs. decomposed accents) map to identical tokens.
2. Apply locale-independent `str.casefold()` for aggressive lowercase matching.
3. Extract tokens lazily using `re.finditer` with pattern `r"\w+(?:['\u2019-]\w+)*"`:
   - Keeps Unicode word characters (Latin, Cyrillic, digits, underscores).
   - Preserves internal apostrophes (e.g., `don't`, `п'ять`) and internal hyphens
     (e.g., `fly-by-wire`, `turbofan-engine`) as single lexical units.
   - Strips leading/trailing punctuation and whitespace.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass

TOKEN_PATTERN: re.Pattern[str] = re.compile(r"\w+(?:['\u2019-]\w+)*", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class Token:
    """A normalized token together with its ordinal position and character span."""

    term: str
    position: int
    start: int
    end: int


def normalize_text(text: str) -> str:
    """Apply NFC Unicode normalization and casefolding."""
    return unicodedata.normalize("NFC", text).casefold()


def tokenize_with_positions(text: str) -> Iterator[Token]:
    """Lazily yield normalized Token instances with ordinal positions and char offsets."""
    normalized = normalize_text(text)
    for pos, match in enumerate(TOKEN_PATTERN.finditer(normalized)):
        yield Token(
            term=match.group(0),
            position=pos,
            start=match.start(),
            end=match.end(),
        )


def tokenize(text: str) -> Iterator[str]:
    """Lazily yield normalized token strings from input text."""
    normalized = normalize_text(text)
    for match in TOKEN_PATTERN.finditer(normalized):
        yield match.group(0)
