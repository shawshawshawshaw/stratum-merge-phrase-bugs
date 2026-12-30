"""Queries, weights, ranking, sorting, paging and facets."""

import math

import pytest
from helpers import keys, new_index

from stratum import K1, B, Bool, Hit, Index, Phrase, QueryError, Range, Term


def library() -> Index:
    index = new_index()
    index.put("a", {"title": "apple pie", "tag": ["food", "sweet"], "year": 2001})
    index.put("b", {"title": "apple apple", "tag": "food", "year": 1999})
    index.put("c", {"title": "banana bread", "tag": "food"})
    index.put("d", {"title": "car engine", "year": 2001})
    return index


def bm25(n: int, df: int, f: int, length: int, average: float) -> float:
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    return idf * f * (K1 + 1) / (f + K1 * (1 - B + B * length / average))


def test_term_scores_follow_bm25() -> None:
    hits = library().searcher().search(Term("title", "apple"))
    assert hits == [
        Hit("b", round(bm25(4, 2, 2, 2, 2.0), 6)),
        Hit("a", round(bm25(4, 2, 1, 2, 2.0), 6)),
    ]


def test_equal_scores_keep_insertion_order_and_a_new_put_moves_to_the_end() -> None:
    index = new_index()
    for key in "abc":
        index.put(key, {"title": "same"})
    index.put("a", {"title": "same"})
    assert keys(index.searcher(), Term("title", "same")) == ["b", "c", "a"]


def test_bool_combines_clauses() -> None:
    searcher = library().searcher()
    apple, food = Term("title", "apple"), Term("tag", "food")
    assert keys(searcher, Bool(must=(food,), must_not=(apple,))) == ["c"]
    assert keys(searcher, Bool(should=(apple, Term("title", "car")))) == ["d", "b", "a"]
    assert searcher.count(Bool()) == 4
    assert searcher.count(Bool(filter=(food,), should=(apple,))) == 3
    assert [h.score for h in searcher.search(Bool(filter=(apple,)))] == [0.0, 0.0]


def test_range_matches_numbers_only() -> None:
    searcher = library().searcher()
    assert keys(searcher, Range("year", 2000)) == ["a", "d"]
    assert keys(searcher, Range("year", None, 2000)) == ["b"]
    assert searcher.count(Range("year")) == 3


def test_phrase_needs_the_order_unless_slop_allows() -> None:
    searcher = library().searcher()
    assert keys(searcher, Phrase("title", "apple pie")) == ["a"]
    assert keys(searcher, Phrase("title", "pie apple")) == []
    assert keys(searcher, Phrase("title", "pie apple", 2)) == ["a"]
    assert keys(searcher, Phrase("title", "apple apple")) == ["b"]
    assert keys(searcher, Phrase("title", "the of")) == []


def test_phrase_frequency_counts_smallest_shifts() -> None:
    index = new_index()
    index.put("a", {"body": "x y x y x y"})
    hit = index.searcher().search(Phrase("body", "x y"))[0]
    assert hit.score == round(2 * bm25(1, 1, 3, 6, 6.0), 6)


def test_sorting_puts_missing_numbers_last_in_both_directions() -> None:
    searcher = library().searcher()
    up = searcher.search(Bool(), sort=("year", "asc"))
    down = searcher.search(Bool(), sort=("year", "desc"))
    assert [(h.key, h.value) for h in up] == [("b", 1999), ("a", 2001), ("d", 2001), ("c", None)]
    assert [h.value for h in down] == [2001, 2001, 1999, None]


@pytest.mark.parametrize("sort", [None, ("year", "asc"), ("year", "desc")])
def test_after_pages_through_the_full_ranking(sort: tuple[str, str] | None) -> None:
    searcher = library().searcher()
    query = Bool(should=(Term("title", "apple"), Term("tag", "food"), Range("year")))
    order = None if sort is None else (sort[0], "asc" if sort[1] == "asc" else "desc")
    full = searcher.search(query, 100, order)  # type: ignore[arg-type]
    paged: list[Hit] = []
    while page := searcher.search(query, 1, order, paged[-1] if paged else None):  # type: ignore[arg-type]
        paged += page
    assert paged == full


def test_facets_count_documents_per_value() -> None:
    searcher = library().searcher()
    assert searcher.facet("tag") == {"food": 3, "sweet": 1}
    assert searcher.facet("tag", Term("title", "apple")) == {"food": 2, "sweet": 1}
    assert searcher.facet("tag", Term("title", "car")) == {}


@pytest.mark.parametrize(
    "query",
    [Term("nope", "x"), Term("year", "x"), Range("title"), Phrase("title", "x", -1), Phrase("year", "1")],
)
def test_bad_queries_are_refused(query: Term | Range | Phrase) -> None:
    searcher = new_index().searcher()
    with pytest.raises(QueryError):
        searcher.search(query)
    with pytest.raises(QueryError):
        searcher.count(Bool(must_not=(query,)))


def test_bad_sorts_and_facets_are_refused() -> None:
    searcher = new_index().searcher()
    with pytest.raises(QueryError):
        searcher.search(Bool(), sort=("title", "asc"))
    with pytest.raises(QueryError):
        searcher.facet("title")


def test_a_searcher_never_changes() -> None:
    index = library()
    index.flush()
    searcher = index.searcher()
    before = searcher.search(Term("title", "apple"), sort=("year", "asc"))
    index.set_number("a", "year", 1)
    index.delete("b")
    index.put("e", {"title": "apple"})
    index.maybe_merge()
    assert searcher.search(Term("title", "apple"), sort=("year", "asc")) == before
    assert searcher.count(Bool()) == 4
