"""Recursive-descent query parser and composable boolean/phrase AST nodes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from findex.index import Index
from findex.merge import (
    merge_and,
    merge_not,
    merge_or,
    merge_phrase_positions,
    set_and,
    set_not,
    set_or,
)
from findex.tokenize import tokenize

EngineMode = Literal["merge", "set"]


class QuerySyntaxError(ValueError):
    """Raised when a user query string has invalid boolean or quote syntax."""


class QueryNode:
    """Base AST node supporting `&`, `|`, and `~` query composition."""

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        raise NotImplementedError

    def positive_terms(self) -> set[str]:
        """Return normalized terms that should contribute to relevance scoring and snippets."""
        return set()

    def __and__(self, other: QueryNode) -> And:
        return And(self, other)

    def __or__(self, other: QueryNode) -> Or:
        return Or(self, other)

    def __invert__(self) -> Not:
        return Not(self)


@dataclass(frozen=True, slots=True)
class Term(QueryNode):
    """Single normalized search term."""

    term: str

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        return index.doc_ids_for(self.term)

    def positive_terms(self) -> set[str]:
        return {self.term}


@dataclass(frozen=True, slots=True)
class Phrase(QueryNode):
    """Ordered sequence of adjacent normalized terms."""

    terms: tuple[str, ...]

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        if not self.terms:
            return []
        if len(self.terms) == 1:
            return index.doc_ids_for(self.terms[0])
        if not index.has_positions:
            raise ValueError(
                "Index was built without positions; phrase queries require --positions"
            )

        # First narrow candidate documents using postings intersection.
        candidates = index.doc_ids_for(self.terms[0])
        for term in self.terms[1:]:
            term_docs = index.doc_ids_for(term)
            candidates = (
                merge_and(candidates, term_docs)
                if engine == "merge"
                else set_and(candidates, term_docs)
            )
            if not candidates:
                return []

        candidate_set = set(candidates)
        postings_by_term = [
            {p.doc_id: p.positions for p in index[term] if p.doc_id in candidate_set}
            for term in self.terms
        ]

        matched_docs: list[int] = []
        for doc_id in candidates:
            starts = postings_by_term[0][doc_id]
            ok = True
            for offset in range(1, len(self.terms)):
                starts = merge_phrase_positions(
                    starts, postings_by_term[offset][doc_id], gap=offset
                )
                if not starts:
                    ok = False
                    break
            if ok:
                matched_docs.append(doc_id)
        return matched_docs

    def positive_terms(self) -> set[str]:
        return set(self.terms)


@dataclass(frozen=True, slots=True)
class And(QueryNode):
    """Conjunction of two query expressions."""

    left: QueryNode
    right: QueryNode

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        lhs = self.left.evaluate(index, engine=engine)
        rhs = self.right.evaluate(index, engine=engine)
        return merge_and(lhs, rhs) if engine == "merge" else set_and(lhs, rhs)

    def positive_terms(self) -> set[str]:
        return self.left.positive_terms() | self.right.positive_terms()


@dataclass(frozen=True, slots=True)
class Or(QueryNode):
    """Disjunction of two query expressions."""

    left: QueryNode
    right: QueryNode

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        lhs = self.left.evaluate(index, engine=engine)
        rhs = self.right.evaluate(index, engine=engine)
        return merge_or(lhs, rhs) if engine == "merge" else set_or(lhs, rhs)

    def positive_terms(self) -> set[str]:
        return self.left.positive_terms() | self.right.positive_terms()


@dataclass(frozen=True, slots=True)
class Not(QueryNode):
    """Negation of a query expression relative to the full corpus."""

    operand: QueryNode

    def evaluate(self, index: Index, engine: EngineMode = "merge") -> list[int]:
        universe = index.all_doc_ids()
        excluded = self.operand.evaluate(index, engine=engine)
        return merge_not(universe, excluded) if engine == "merge" else set_not(universe, excluded)

    def positive_terms(self) -> set[str]:
        return set()


_LEX_RE = re.compile(r'\s*(?:(\()|(\))|"([^"]*)"|([^\s()"]+))')


@dataclass(frozen=True, slots=True)
class _LexToken:
    kind: Literal["LPAREN", "RPAREN", "PHRASE", "WORD", "AND", "OR", "NOT"]
    value: str


def _lex_query(raw: str) -> list[_LexToken]:
    tokens: list[_LexToken] = []
    pos = 0
    while pos < len(raw):
        if raw[pos].isspace():
            pos += 1
            continue
        if raw[pos] == '"':
            end_quote = raw.find('"', pos + 1)
            if end_quote == -1:
                raise QuerySyntaxError("Unclosed quotation mark in query")
            phrase_body = raw[pos + 1 : end_quote]
            tokens.append(_LexToken("PHRASE", phrase_body))
            pos = end_quote + 1
            continue
        match = _LEX_RE.match(raw, pos)
        if match is None:
            raise QuerySyntaxError(f"Unexpected character at position {pos}: {raw[pos]!r}")
        lparen, rparen, _, word = match.groups()
        pos = match.end()
        if lparen is not None:
            tokens.append(_LexToken("LPAREN", "("))
        elif rparen is not None:
            tokens.append(_LexToken("RPAREN", ")"))
        elif word is not None:
            if word == "AND":
                tokens.append(_LexToken("AND", word))
            elif word == "OR":
                tokens.append(_LexToken("OR", word))
            elif word == "NOT":
                tokens.append(_LexToken("NOT", word))
            else:
                tokens.append(_LexToken("WORD", word))
    return tokens


class _Parser:
    def __init__(self, tokens: list[_LexToken]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _LexToken | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _consume(self) -> _LexToken:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> QueryNode:
        if not self._tokens:
            raise QuerySyntaxError("Query cannot be empty")
        node = self._parse_or()
        if self._peek() is not None:
            raise QuerySyntaxError(f"Unexpected token: {self._peek()!r}")
        return node

    def _parse_or(self) -> QueryNode:
        node = self._parse_and()
        while (tok := self._peek()) is not None and tok.kind == "OR":
            self._consume()
            rhs = self._parse_and()
            node = Or(node, rhs)
        return node

    def _parse_and(self) -> QueryNode:
        node = self._parse_not()
        while (tok := self._peek()) is not None:
            if tok.kind == "AND":
                self._consume()
                rhs = self._parse_not()
                node = And(node, rhs)
            elif tok.kind in ("WORD", "PHRASE", "LPAREN", "NOT"):
                rhs = self._parse_not()
                node = And(node, rhs)
            else:
                break
        return node

    def _parse_not(self) -> QueryNode:
        tok = self._peek()
        if tok is not None and tok.kind == "NOT":
            self._consume()
            return Not(self._parse_not())
        return self._parse_atom()

    def _parse_atom(self) -> QueryNode:
        tok = self._peek()
        if tok is None:
            raise QuerySyntaxError("Unexpected end of query")
        if tok.kind == "LPAREN":
            self._consume()
            inner = self._parse_or()
            closing = self._peek()
            if closing is None or closing.kind != "RPAREN":
                raise QuerySyntaxError("Expected closing ')'")
            self._consume()
            return inner
        if tok.kind == "PHRASE":
            self._consume()
            words = tuple(tokenize(tok.value))
            if not words:
                raise QuerySyntaxError("Quoted phrase contains no searchable tokens")
            if len(words) == 1:
                return Term(words[0])
            return Phrase(words)
        if tok.kind == "WORD":
            self._consume()
            words = tuple(tokenize(tok.value))
            if not words:
                raise QuerySyntaxError(f"Token {tok.value!r} normalized to empty string")
            if len(words) == 1:
                return Term(words[0])
            node: QueryNode = Term(words[0])
            for w in words[1:]:
                node = And(node, Term(w))
            return node
        raise QuerySyntaxError(f"Unexpected token in atom position: {tok.value!r}")


def parse_query(raw: str) -> QueryNode:
    """Parse a query string into an AST of Term, Phrase, And, Or, and Not nodes."""
    tokens = _lex_query(raw)
    return _Parser(tokens).parse()
