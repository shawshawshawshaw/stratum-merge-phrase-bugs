"""Section 9: the work of a call does not grow with the index."""

import gc
import sys
import tracemalloc
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import CodeType

import pytest

import stratum
from stratum import Bool, Config, Directory, Index, Number, Schema, Term, Text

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
