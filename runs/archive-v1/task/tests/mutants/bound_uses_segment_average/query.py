"""Checking queries against the schema, matching them in one segment and bounding their weights."""

from __future__ import annotations

from .analysis import Analyzer
from .api import Bool, Keyword, Number, Phrase, Query, QueryError, Range, Sort, Term, Text
from .bm25 import norm
from .merge import Part
from .phrase import phrase_frequency
from .segment import Segment
from .stats import Stats


def check_query(analyzer: Analyzer, query: Query) -> None:
    if isinstance(query, Bool):
        for clause in (*query.must, *query.should, *query.must_not, *query.filter):
            check_query(analyzer, clause)
        return
    if not isinstance(query, Term | Phrase | Range):
        raise QueryError(f"not a query: {query!r}")
    spec = analyzer.fields.get(query.field)
    wanted = Number if isinstance(query, Range) else (Text, Keyword)
    if not isinstance(spec, wanted):
        raise QueryError(f"unknown field or wrong kind: {query.field!r}")
    if isinstance(query, Phrase) and query.slop < 0:
        raise QueryError("slop must not be negative")


def check_sort(analyzer: Analyzer, sort: Sort) -> None:
    field, direction = sort
    if not isinstance(analyzer.fields.get(field), Number):
        raise QueryError(f"not a number field: {field!r}")
    if direction not in ("asc", "desc"):
        raise QueryError(f"not a direction: {direction!r}")


class Evaluator:
    """Queries have to be checked before."""

    def __init__(self, analyzer: Analyzer, stats: Stats) -> None:
        self._analyzer = analyzer
        self._stats = stats

    def matches(self, part: Part, query: Query) -> dict[int, float]:
        """The weight of every live document of the segment that matches."""
        segment, overlay = part
        if not overlay.live(segment):
            return {}
        if isinstance(query, Term):
            postings = segment.postings(query.field, query.text)
            if postings is None:
                return {}
            idf = self._stats.idf(query.field, query.text)
            return {
                doc: idf * self._norm(segment, query.field, len(positions), doc)
                for doc, positions in postings.items()
                if overlay.is_live(doc)
            }
        if isinstance(query, Phrase):
            return self._phrase(part, query)
        if isinstance(query, Range):
            found = {}
            for doc in range(len(segment)):
                if not overlay.is_live(doc):
                    continue
                number = overlay.number(segment, query.field, doc)
                if (
                    number is not None
                    and (query.low is None or query.low <= number)
                    and (query.high is None or number <= query.high)
                ):
                    found[doc] = 0.0
            return found
        return self._bool(part, query)

    def bound(self, segment: Segment, query: Query) -> float | None:
        """No document of the segment has a greater weight; None if none can match."""
        if isinstance(query, Term):
            return self._bound_terms(segment, query.field, [query.text], 0)
        if isinstance(query, Phrase):
            terms = [term for term, _ in self._analyzer.phrase_terms(query.field, query.text)]
            return self._bound_terms(segment, query.field, terms, query.slop)
        if isinstance(query, Range):
            return 0.0
        total = 0.0
        required = (*query.must, *query.filter)
        for number, clause in enumerate(required):
            bound = self.bound(segment, clause)
            if bound is None:
                return None
            if number < len(query.must):
                total += bound
        optional = [self.bound(segment, clause) for clause in query.should]
        if not required and optional and all(bound is None for bound in optional):
            return None
        for bound in optional:
            total += bound or 0.0
        return total

    def _bound_terms(self, segment: Segment, field: str, terms: list[str], slop: int) -> float | None:
        infos = []
        for term in terms:
            info = segment.info(field, term)
            if info is None or not self._stats.frequency(field, term):
                return None
            infos.append(info)
        if not infos:
            return None
        # Without slop all terms of a placement move together; with it each position may add one shift.
        frequencies = [info.max_tf for info in infos]
        frequency = min(frequencies) if slop == 0 else sum(frequencies)
        shortest = max(info.min_length for info in infos)
        idf = sum(self._stats.idf(field, term) for term in terms)
        average = segment.length_totals[field] / segment.length_counts[field]
        return idf * norm(frequency, shortest, average)

    def _norm(self, segment: Segment, field: str, frequency: int, doc: int) -> float:
        return norm(frequency, segment.lengths[field][doc], self._stats.field(field)[1])

    def _phrase(self, part: Part, query: Phrase) -> dict[int, float]:
        segment, overlay = part
        terms = self._analyzer.phrase_terms(query.field, query.text)
        lists = []
        for term, _ in terms:
            postings = segment.postings(query.field, term)
            if postings is None:
                return {}
            lists.append(postings)
        if not lists:
            return {}
        found: dict[int, float] = {}
        for doc in min(lists, key=len):
            if not overlay.is_live(doc) or not all(doc in postings for postings in lists):
                continue
            frequency = phrase_frequency(terms, [postings[doc] for postings in lists], query.slop)
            if frequency:
                idf = sum(self._stats.idf(query.field, term) for term, _ in terms)
                found[doc] = idf * self._norm(segment, query.field, frequency, doc)
        return found

    def _bool(self, part: Part, query: Bool) -> dict[int, float]:
        segment, overlay = part
        must = [self.matches(part, clause) for clause in query.must]
        required = must + [self.matches(part, clause) for clause in query.filter]
        should = [self.matches(part, clause) for clause in query.should]
        if required:
            docs = set(required[0]).intersection(*required[1:])
        elif query.should:
            docs = set().union(*should)
        else:
            docs = {doc for doc in range(len(segment)) if overlay.is_live(doc)}
        for clause in query.must_not:
            docs.difference_update(self.matches(part, clause))
        found = {}
        for doc in docs:
            weight = 0.0
            for matches in must:
                weight += matches[doc]
            for matches in should:
                weight += matches.get(doc, 0.0)
            found[doc] = weight
        return found
