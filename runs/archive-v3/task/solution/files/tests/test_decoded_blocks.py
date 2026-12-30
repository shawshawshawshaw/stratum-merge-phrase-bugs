"""How many blocks of postings are decoded, and the statistics that have to be right without decoding."""

from collections.abc import Callable

from stratum import Bool, Directory, Index, Number, Phrase, Query, Range, Schema, Searcher, Term, Text
from stratum.blocks import RANGE, meter

SCHEMA: Schema = {"f": Text(), "n": Number()}


def segment_of(*texts: str) -> Index:
    """One segment; the keys are "0", "1", ... and every document fills a range of its own."""
    index = Index.create(Directory(), SCHEMA)
    for number, text in enumerate(texts):
        index.put(str(number), {"f": text, "n": number})
        for filler in range(RANGE - 1):
            index.put(f"{number}-{filler}", {"f": "filler"})
    index.flush()
    return index


def decoded(call: Callable[[], object]) -> int:
    before = meter.decoded
    call()
    return meter.decoded - before


def found(searcher: Searcher, query: Query, limit: int = 10) -> list[str]:
    return [hit.key for hit in searcher.search(query, limit)]


def reopened(index: Index, directory: Directory) -> Index:
    index.commit()
    return Index.open(directory.crash(), SCHEMA)


def test_ranges_with_low_ceilings_are_left_out() -> None:
    searcher = segment_of("x a b c", "x a b", "x a", "x x x x", "x a b c d").searcher()
    assert decoded(lambda: found(searcher, Term("f", "x"), 1)) == 1
    assert found(searcher, Term("f", "x"), 1) == ["3"]
    assert decoded(lambda: segment_of("x a b c", "x a", "x").searcher().search(Term("f", "x"), 2)) <= 2


def test_the_ceiling_is_that_of_one_document() -> None:
    index = Index.create(Directory(), SCHEMA)
    long, short = "x x x x " + "y " * 60, "x"
    for number in range(2 * RANGE):
        text = "filler"
        if number == 1:
            text = "x x x"
        if number == RANGE:
            text = long
        if number == RANGE + 1:
            text = short
        index.put(str(number), {"f": text})
    index.flush()
    searcher = index.searcher()
    assert decoded(lambda: found(searcher, Term("f", "x"), 1)) == 1
    assert found(searcher, Term("f", "x"), 1) == ["1"]


def test_sorted_search_stops_behind_the_last_hit() -> None:
    searcher = segment_of("x", "x", "y x", "x", "x").searcher()
    assert decoded(lambda: searcher.search(Term("f", "x"), 1, ("n", "asc"))) == 1
    assert decoded(lambda: searcher.search(Term("f", "x"), 2, ("n", "desc"))) <= 2
    first = searcher.search(Term("f", "x"), 1, ("n", "asc"))[0]
    assert decoded(lambda: searcher.search(Term("f", "x"), 1, ("n", "asc"), first)) <= 1


def test_only_ranges_that_can_match_are_decoded() -> None:
    searcher = segment_of("x", "x y", "y", "x").searcher()
    both = Bool(must=(Term("f", "x"), Term("f", "y")))
    assert decoded(lambda: searcher.count(both)) <= 2
    filtered = Bool(must=(Term("f", "x"),), filter=(Range("n", 3, 3),))
    assert decoded(lambda: searcher.count(filtered)) <= 1
    assert decoded(lambda: searcher.count(Phrase("f", "y x"))) <= 2
    assert searcher.count(filtered) == 1


def scores_without(index: Index, *keys: str) -> list[tuple[str, float]]:
    """What a new index without the documents ``keys`` gives for x."""
    fresh = Index.create(Directory(), SCHEMA)
    searcher = index.searcher()
    for hit in searcher.search(Bool(), 1000):
        fields = searcher.get(hit.key)
        assert fields is not None
        if hit.key not in keys:
            fresh.put(hit.key, fields)
    return [(hit.key, hit.score) for hit in fresh.searcher().search(Term("f", "x"))]


def check(searcher: Searcher, expected: list[tuple[str, float]]) -> None:
    assert [(hit.key, hit.score) for hit in searcher.search(Term("f", "x"))] == expected


def test_deletions_change_statistics_without_decoding() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    for number in range(40):
        index.put(str(number), {"f": "x y z" if number % 3 else "x"})
    index.commit()
    expected = scores_without(index, "1", "2", "3")
    index.delete("1")
    old = index.searcher()
    seen = [(hit.key, hit.score) for hit in old.search(Term("f", "x"))]
    assert decoded(lambda: (index.delete("2"), index.delete("3"), index.searcher())) == 0
    check(index.searcher(), expected)
    check(old, seen)
    fresh_copy = index.searcher()
    assert decoded(lambda: fresh_copy.search(Term("f", "x"), 1)) <= 3
    check(reopened(index, directory).searcher(), expected)
    index.rollback()
    check(index.searcher(), expected)


def test_deletions_during_a_merge_change_statistics() -> None:
    index = segment_of("x", "x y", "x y y", "x x")
    expected = scores_without(index, "1", "2")
    merge = index.begin_merge([s.name for s in index.segments()])
    index.delete("1")
    assert decoded(merge.run) <= 8 + 4
    index.delete("2")
    assert decoded(lambda: index.finish_merge(merge)) == 0
    check(index.searcher(), expected)


def test_a_searcher_keeps_its_statistics() -> None:
    index = segment_of("x", "x y", "x y y", "x x")
    index.delete("0")
    searcher = index.searcher()
    expected = scores_without(index)
    index.delete("1")
    check(searcher, expected)
