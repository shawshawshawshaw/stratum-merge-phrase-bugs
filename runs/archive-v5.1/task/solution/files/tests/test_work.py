"""Section 9: the work of a call does not grow with the index."""

import gc
import math
import sys
import tracemalloc
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import CodeType

import pytest

import stratum
from stratum import Bool, Config, Directory, Index, Number, Range, Schema, Term, Text

SCHEMA: Schema = {"f": Text(), "n": Number()}
DOCS = 4000


def work(call: Callable[[], object]) -> int:
    package, fixed = Path(stratum.__file__).parent, {"api.py", "blocks.py", "directory.py"}
    files = {str(path) for path in package.rglob("*.py") if path.name not in fixed}
    count, monitoring = 0, sys.monitoring

    def step(code: CodeType, offset: int) -> object:
        nonlocal count
        if code.co_filename not in files:
            return monitoring.DISABLE
        count += 1
        return None

    monitoring.use_tool_id(4, "work")
    monitoring.register_callback(4, monitoring.events.INSTRUCTION, step)
    gc.collect()
    tracemalloc.start()
    monitoring.set_events(4, monitoring.events.INSTRUCTION)
    try:
        call()
    finally:
        monitoring.set_events(4, 0)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        monitoring.register_callback(4, monitoring.events.INSTRUCTION, None)
        monitoring.free_tool_id(4)
    return count + peak // 32


@pytest.fixture
def index() -> Index:
    """One segment with many deleted and changed documents; only document 7 is about x alone."""
    index = Index.create(Directory(), SCHEMA, Config(buffer_docs=2 * DOCS))
    for number in range(DOCS):
        text = "x" if number == 7 else f"x y z t{number % 50} filler"
        index.put(str(number), {"f": text, "n": number})
    index.flush()
    for number in range(1000, 2500):
        index.delete(str(number))
        index.set_number(str(number + 1500), "n", -1)
    index.commit()
    return index


def test_changes_and_searchers(index: Index) -> None:
    pictures = [index.searcher()]
    for number in range(100, 104):
        assert work(lambda: pictures.append(index.searcher())) <= 2_500
        assert work(partial(index.delete, str(number))) <= 12_500 + 300 * 7
        assert work(partial(index.set_number, str(number + 10), "n", 5)) <= 12_500 + 300 * 7
    assert [picture.count(Bool()) for picture in pictures] == [2500, 2500, 2499, 2498, 2497]


def test_finishing_a_merge(index: Index) -> None:
    index.put("late", {"f": "x"})
    index.flush()
    merge = index.begin_merge([s.name for s in index.segments()])
    merge.run()
    index.delete("100")
    index.set_number("101", "n", 3)
    assert work(lambda: index.finish_merge(merge)) <= 14_000 + 2 * (12_000 + 300 * 7)
    assert index.searcher().count(Bool()) == 2500


def test_rollback(index: Index) -> None:
    index.delete_where(Term("f", "t3"))
    assert work(index.rollback) <= 13_000
    assert index.searcher().count(Bool()) == 2500


def test_the_best_hit(index: Index) -> None:
    searcher = index.searcher()
    # Range 0 and, at worst, the ranges without a live document: 94.
    assert work(lambda: searcher.search(Term("f", "x"), 1)) <= 27_400 + 10_000 * 95
    fresh = Index.create(Directory(), SCHEMA, Config(buffer_docs=2 * DOCS))
    for number in range(DOCS):
        fresh.put(str(number), {"f": "x" if number == 7 else "x y"})
    fresh.flush()
    searcher = fresh.searcher()
    assert work(lambda: searcher.search(Term("f", "x"), 1)) <= 37_400


def test_the_first_hits_by_number() -> None:
    index = Index.create(Directory(), SCHEMA, Config(buffer_docs=2 * DOCS))
    for number in range(DOCS):
        index.put(str(number), {"f": "x", "n": number // 2})
    index.flush()
    index.set_number("3999", "n", 0)
    index.set_number("0", "n", 7000)
    searcher = index.searcher()
    limit = 27_000 + 2_000 + 5_000 * 5
    assert work(lambda: searcher.search(Bool(), 3, ("n", "asc"))) <= limit
    assert work(lambda: searcher.search(Bool(), 3, ("n", "desc"))) <= limit
    assert [hit.key for hit in searcher.search(Bool(), 3, ("n", "asc"))] == ["1", "3999", "2"]
    assert [hit.key for hit in searcher.search(Bool(), 3, ("n", "desc"))] == ["0", "3998", "3996"]
    third = searcher.search(Bool(), 3, ("n", "asc"))[-1]
    assert work(lambda: searcher.search(Bool(), 2, ("n", "asc"), third)) <= limit


def test_long_documents_with_synonyms() -> None:
    words = [f"w{number}" for number in range(1000)]
    schema: Schema = {"f": Text(synonyms={word: (word + "a", word + "b", word + "c") for word in words})}
    index = Index.create(Directory(), schema)
    for start in range(0, 1000, 5):
        index.put(str(start), {"f": " ".join(words[start : start + 5])})
    sizes = (50, 200, 1000)
    for size in sizes:
        index.put(f"long{size}", {"f": " ".join(words[:: 1000 // size])})
    index.flush()
    for size in sizes:
        assert work(partial(index.delete, f"long{size}")) <= 12_500 + 300 * (size + 1)
    assert index.searcher().count(Term("f", "w3b")) == 1


def ranked(texts: Callable[[int], str]) -> Index:
    """``n`` rises with the insertion order, ``m`` is in no order."""
    schema: Schema = {"f": Text(), "n": Number(), "m": Number()}
    index = Index.create(Directory(), schema, Config(buffer_docs=2 * DOCS))
    for number in range(DOCS):
        index.put(str(number), {"f": texts(number), "n": number, "m": number * 7 % DOCS})
    index.flush()
    return index


def test_equal_scores() -> None:
    searcher = ranked(lambda number: "x").searcher()
    assert work(lambda: searcher.search(Term("f", "x"), 1)) <= 27_400 + 20_000
    first = searcher.search(Term("f", "x"), 1)[0]
    assert work(lambda: searcher.search(Term("f", "x"), 1, after=first)) <= 27_400 + 20_000


def test_a_rare_term_late_in_the_order() -> None:
    searcher = ranked(lambda number: "x" if number == DOCS - 9 else "y").searcher()
    assert work(lambda: searcher.search(Term("f", "x"), 1, ("n", "asc"))) <= 27_000 + 5_000 * 16
    assert [hit.key for hit in searcher.search(Term("f", "x"), 1, ("n", "asc"))] == [str(DOCS - 9)]


def test_narrow_ranges() -> None:
    index = ranked(lambda number: "x")
    index.set_number("5", "n", 3001)
    index.delete("3003")
    searcher = index.searcher()
    query = Range("n", 3000, 3004)
    limit = 27_000 + 2_000 + 5_000 * 6
    assert work(lambda: searcher.count(query)) <= limit
    assert work(lambda: searcher.search(query, 3, ("m", "desc"))) <= limit
    assert searcher.count(query) == 5
    hits = searcher.search(query, 9, ("n", "desc"))
    assert [hit.key for hit in hits] == ["3004", "3002", "5", "3001", "3000"]


def test_a_series_of_small_commits() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA, Config(buffer_docs=2 * DOCS))
    for number in range(DOCS):
        index.put(str(number), {"f": "x", "n": number})
    index.commit()
    for number in range(0, 3000, 2):
        index.delete(str(number))
        index.set_number(str(number + 1), "n", 7 * number)
    index.commit()
    index.hold()
    index = Index.open(directory, SCHEMA, Config(buffer_docs=2 * DOCS))
    before, used, changes, stored = directory.written, 0, 0, DOCS
    for commits in range(1, 121):
        index.delete(str(3000 + commits))
        index.set_number(str(3500 + commits % 9), "n", -commits)
        changes += 2
        used += work(index.commit)
        factor = 1 + math.log2(1 + stored)
        assert directory.written - before <= commits * 600 + 60 * changes * factor + 40 * stored
        assert len(directory.names()) <= 3 + 2 + math.log2(1 + stored)
        assert used <= commits * (23_000 + 2_000 * 20) + 600 * changes * factor + 150 * stored
    again = Index.open(directory.crash(), SCHEMA).searcher()
    assert again.count(Bool()) == DOCS - 1500 - 120
    assert [hit.key for hit in again.search(Bool(), 1, ("n", "asc"))] == ["3503"]
    assert again.get("1") == {"f": ["x"], "n": 0}


def test_a_series_that_ends_with_nothing() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA, Config(buffer_docs=1))
    for number in range(100):
        index.put(str(number), {"n": 0})
    index.commit()
    index.rollback()
    before = directory.written
    for commits in range(1, 101):
        index.set_number("0", "n", commits)
        index.commit()
        assert directory.written - before <= commits * (400 + 200 * 100) + 40 * 100
    assert index.delete_where(Bool()) == 100
    index.commit()
    assert len(directory.names()) <= 3
    assert Index.open(directory.crash(), SCHEMA).searcher().count(Bool()) == 0


def test_a_long_word_does_not_make_a_delete_expensive() -> None:
    index = Index.create(Directory(), SCHEMA)
    for key in ("a", "b", "c"):
        index.put(key, {"f": "w" * 1_000_000, "n": 1})
    index.flush()
    merge = index.begin_merge([s.name for s in index.segments()])
    merge.run()
    assert work(lambda: index.delete("a")) <= 12_000 + 500 + 300 * 2
    assert work(lambda: index.finish_merge(merge)) <= 12_000 + 1_000 + 12_000 + 300 * 2
    index.commit()
    assert work(lambda: index.delete("b")) <= 12_000 + 500 + 300 * 2
