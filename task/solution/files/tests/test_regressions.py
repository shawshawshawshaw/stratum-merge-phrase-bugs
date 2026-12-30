"""Merges with changes in between, positions, statistics, ranking, commits and failures."""

import math
from collections.abc import Callable

import pytest
from helpers import SCHEMA, keys, new_index

from stratum import (
    K1,
    B,
    Bool,
    CommitError,
    Config,
    Directory,
    Hit,
    Index,
    Keyword,
    Merge,
    MergeError,
    Number,
    Phrase,
    Range,
    Schema,
    StorageError,
    StratumError,
    Term,
    Text,
)
from stratum.blocks import meter

PLAIN: Schema = {"f": Text(gap=10), "n": Number()}


def names(index: Index) -> list[str]:
    return [s.name for s in index.segments()]


def started(index: Index) -> Merge:
    merge = index.begin_merge(names(index))
    merge.run()
    return merge


def index_of(*texts: str, schema: Schema = PLAIN) -> Index:
    """One segment per document; the keys are "0", "1", ..."""
    index = Index.create(Directory(), schema)
    for number, text in enumerate(texts):
        index.put(str(number), {"f": text, "n": number})
        index.flush()
    return index


def bm25(n: int, df: int, f: int, length: int, average: float) -> float:
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    return round(idf * f * (K1 + 1) / (f + K1 * (1 - B + B * length / average)), 6)


def reopened(directory: Directory, generation: int | None = None) -> list[str]:
    return keys(Index.open(directory.crash(), SCHEMA, generation=generation).searcher(), Bool())


@pytest.mark.parametrize("early", [True, False])
def test_deletions_during_a_merge_stay(early: bool) -> None:
    index = index_of("x", "x", "x", "x")
    merge = index.begin_merge(names(index))
    if not early:
        merge.run()
    index.delete("0")
    index.delete_where(Range("n", 2, 2))
    index.put("3", {"f": "new"})
    if early:
        merge.run()
    index.finish_merge(merge)
    assert keys(index.searcher(), Bool()) == ["1", "3"]
    assert keys(index.searcher(), Term("f", "x")) == ["1"]
    assert index.segments()[0].live == 1


def test_a_merge_finishes_when_nothing_is_left_of_its_segments() -> None:
    index = index_of("x", "x")
    merge = started(index)
    index.delete("0")
    index.delete("1")
    index.commit()
    index.finish_merge(merge)
    assert keys(index.searcher(), Bool()) == []


def test_numbers_changed_during_a_merge_stay() -> None:
    index = index_of("x", "x", "x")
    index.set_number("1", "n", 7)
    merge = started(index)
    index.set_number("0", "n", 5)
    index.set_number("1", "n", 1)
    index.set_number("2", "n", None)
    index.finish_merge(merge)
    searcher = index.searcher()
    assert [searcher.get(k) for k in "012"] == [{"f": ["x"], "n": 5}, {"f": ["x"], "n": 1}, {"f": ["x"]}]


def test_merging_segments_that_are_not_neighbours_keeps_the_order() -> None:
    index = index_of("x", "x", "x", "x")
    first, second, third, fourth = names(index)
    for pair in ([first, third], [fourth, second]):
        merge = index.begin_merge(pair)
        merge.run()
        index.finish_merge(merge)
    assert keys(index.searcher(), Term("f", "x")) == ["0", "1", "2", "3"]


def test_gaps_lie_between_values_with_tokens() -> None:
    index = new_index()
    index.put("a", {"body": ["...", "red fish", "", "blue cat"]})
    searcher = index.searcher()
    assert keys(searcher, Phrase("body", "fish blue")) == []
    assert keys(searcher, Phrase("body", "fish blue", 4)) == []
    assert keys(searcher, Phrase("body", "fish blue", 5)) == ["a"]


def test_stopwords_at_the_end_of_a_value_take_positions() -> None:
    schema: Schema = {"f": Text(stopwords=frozenset({"the"}), gap=1)}
    index = Index.create(Directory(), schema)
    index.put("a", {"f": ["red the", "the fox"]})
    searcher = index.searcher()
    assert keys(searcher, Phrase("f", "red fox", 2)) == []
    assert keys(searcher, Phrase("f", "red fox", 3)) == ["a"]
    assert keys(searcher, Phrase("f", "red the x the fox")) == []


def test_lengths_leave_out_gaps_and_stopwords() -> None:
    index = Index.create(Directory(), {"f": Text(stopwords=frozenset({"the"}), gap=10)})
    index.put("a", {"f": ["the red", "fox the", "x"]})
    index.put("b", {"f": "red"})
    assert index.searcher().search(Term("f", "red")) == [
        Hit("b", bm25(2, 2, 1, 1, 2.0)),
        Hit("a", bm25(2, 2, 1, 3, 2.0)),
    ]


def test_a_term_is_at_a_position_once() -> None:
    index = Index.create(Directory(), {"f": Text(synonyms={"tv": ("tv", "set", "set")})})
    index.put("a", {"f": "tv"})
    for term in ("tv", "set"):
        assert index.searcher().search(Term("f", term)) == [Hit("a", bm25(1, 1, 1, 1, 1.0))]


def test_removed_documents_leave_no_trace_in_scores() -> None:
    index = index_of("x y y y", "x", "z")
    index.finish_merge(started(index))
    index.delete("0")
    assert index.searcher().search(Term("f", "x")) == [Hit("1", bm25(2, 1, 1, 1, 1.0))]


def test_equal_phrase_terms_need_different_positions() -> None:
    index = index_of("a b", "a a", "a b a")
    searcher = index.searcher()
    assert keys(searcher, Phrase("f", "a a", 5)) == ["1", "2"]
    assert keys(searcher, Phrase("f", "a a")) == ["1"]


def test_the_best_hit_is_found_in_any_segment() -> None:
    index = index_of("x " + "y " * 40, "x " + "y " * 30, "x x " + "z " * 5, "x x " + "z " * 5, "q", "q")
    index.put("6", {"f": "x y"})
    index.put("7", {"f": "y " * 200})
    index.flush()
    searcher = index.searcher()
    for query in (Term("f", "x"), Phrase("f", "x y", 1), Phrase("f", "x x", 0)):
        full = searcher.search(query, 100)
        assert [searcher.search(query, n) for n in (1, 2, 3)] == [full[:n] for n in (1, 2, 3)]


def test_equal_numbers_keep_insertion_order_in_both_directions() -> None:
    index = index_of("x", "x", "x")
    for key in "012":
        index.set_number(key, "n", 1)
    for direction in ("asc", "desc"):
        hits = index.searcher().search(Bool(), sort=("n", "asc" if direction == "asc" else "desc"))
        assert [h.key for h in hits] == ["0", "1", "2"]


def test_facets_count_copies_and_repeated_values_once() -> None:
    index = Index.create(Directory(), {"t": Text(copy_to=("k",)), "k": Keyword()})
    index.put("a", {"k": ["Red", "Red"], "t": ["Red", "a b"]})
    index.flush()
    assert index.searcher().facet("k") == {"Red": 1, "a b": 1}


def test_own_values_come_before_copies() -> None:
    index = Index.create(Directory(), {"t": Text(copy_to=("all",)), "all": Text(gap=0)})
    index.put("a", {"t": "copy", "all": "own"})
    assert keys(index.searcher(), Phrase("all", "own copy")) == ["a"]
    assert keys(index.searcher(), Phrase("all", "copy own")) == []


def test_an_open_searcher_does_not_see_number_changes() -> None:
    index = index_of("x", "x")
    index.set_number("0", "n", 5)
    searcher = index.searcher()
    index.set_number("0", "n", 6)
    index.set_number("1", "n", 7)
    index.delete("1")
    assert [searcher.get(k) for k in "01"] == [{"f": ["x"], "n": 5}, {"f": ["x"], "n": 1}]


def test_a_buffered_number_changes_after_a_searcher_was_opened() -> None:
    index = new_index()
    index.put("a", {"year": 1})
    index.searcher()
    index.set_number("a", "year", 2)
    assert index.searcher().get("a") == {"year": 2}
    index.flush()
    assert index.searcher().get("a") == {"year": 2}


def filled() -> tuple[Directory, Index]:
    """Committed: a, b, c in three segments."""
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    for key in "abc":
        index.put(key, {"title": "x", "year": 1})
        index.flush()
    index.commit()
    return directory, index


def test_number_changes_are_committed_every_time() -> None:
    directory, index = filled()
    for number in (2, 3, None):
        index.set_number("a", "year", number)
        index.commit()
        found = Index.open(directory.crash(), SCHEMA).searcher().get("a")
        assert found is not None and found.get("year") == number


def test_a_prepared_commit_does_not_see_later_changes() -> None:
    directory, index = filled()
    index.delete("a")
    index.set_number("b", "year", 2)
    index.prepare_commit()
    index.set_number("b", "year", 3)
    index.delete("c")
    index.finish_merge(started(index))
    index.publish()
    assert reopened(directory) == ["b", "c"]
    index.rollback()
    assert keys(index.searcher(), Range("year", 2, 2)) == ["b"]
    index.delete("b")
    index.rollback()
    assert keys(index.searcher(), Bool()) == ["b", "c"]


def test_a_commit_between_run_and_finish_keeps_the_merged_file() -> None:
    directory, index = filled()
    merge = started(index)
    index.delete("a")
    index.commit()
    index.finish_merge(merge)
    index.commit()
    assert reopened(directory) == ["b", "c"]


def test_held_and_last_commits_survive_merges() -> None:
    directory, index = filled()
    held = index.hold()
    index.put("d", {"title": "x"})
    index.commit()
    index.finish_merge(started(index))
    assert reopened(directory) == ["a", "b", "c", "d"]
    assert reopened(directory, held) == ["a", "b", "c"]
    index.commit()
    assert reopened(directory, held) == ["a", "b", "c"]


def test_rollback_ends_merges_and_the_index_stays_usable() -> None:
    directory, index = filled()
    ran, fresh = index.begin_merge(names(index)[:2]), index.begin_merge(names(index)[2:])
    ran.run()
    index.rollback()
    with pytest.raises(MergeError):
        fresh.run()
    index.finish_merge(started(index))
    index.commit()
    assert reopened(directory) == ["a", "b", "c"]


def test_an_older_commit_can_be_opened_and_continued() -> None:
    directory, index = filled()
    held = index.hold()
    index.delete("a")
    newest = index.commit()
    older = Index.open(directory, SCHEMA, generation=held)
    older.put("z", {"title": "x"})
    assert older.commit() > newest
    assert reopened(directory) == ["a", "b", "c", "z"]
    with pytest.raises(CommitError):
        reopened(directory, newest)


CALLS: dict[str, Callable[[Index, Merge], object]] = {
    "put": lambda index, _: index.put("a", {"title": "new"}),
    "flush": lambda index, _: index.flush(),
    "commit": lambda index, _: index.commit(),
    "prepare": lambda index, _: index.prepare_commit(),
    "maybe_merge": lambda index, _: index.maybe_merge(),
    "run": lambda _, merge: merge.run(),
}


@pytest.mark.parametrize("name", CALLS)
def test_a_failed_call_changes_nothing(name: str) -> None:
    for successes in range(20):
        directory = Directory()
        index = Index.create(directory, SCHEMA, Config(buffer_docs=2, max_segments=1))
        for key in "abcdef":
            index.put(key, {"title": "x", "year": 1})
        index.commit()
        index.delete("d")
        index.set_number("c", "year", 2)
        index.put("g", {"title": "x"})
        merge = index.begin_merge(names(index)[:1])
        segments, before = index.segments(), index.searcher().search(Bool(), 99, ("year", "asc"))
        directory.fail_after(successes)
        try:
            CALLS[name](index, merge)
        except StorageError:
            pass
        else:
            assert successes
            return
        assert index.segments() == segments
        assert index.searcher().search(Bool(), 99, ("year", "asc")) == before
        assert reopened(directory) == list("abcdef")
        index.commit()
        assert reopened(directory) == list("abcefg")
        if name != "run":
            merge.run()
            index.finish_merge(merge)
        index.maybe_merge()
        index.commit()
        assert reopened(directory) == list("abcefg")
    raise AssertionError("the call never succeeds")


def test_rollback_after_publish_gives_what_was_prepared() -> None:
    _, index = filled()
    index.delete("a")
    index.prepare_commit()
    index.delete("b")
    index.set_number("c", "year", 9)
    index.publish()
    index.rollback()
    assert keys(index.searcher(), Bool()) == ["b", "c"]
    assert keys(index.searcher(), Range("year", 9, 9)) == []


def test_a_removed_number_is_ranked_last_and_once() -> None:
    index = index_of("x", "x", "x")
    index.set_number("0", "n", None)
    index.set_number("1", "n", 5)
    hits = index.searcher().search(Bool(), sort=("n", "asc"))
    assert [(hit.key, hit.value) for hit in hits] == [("2", 2), ("1", 5), ("0", None)]


def test_synonyms_of_removed_documents_leave_no_trace() -> None:
    index = Index.create(Directory(), {"f": Text(synonyms={"tv": ("set",)})})
    index.put("a", {"f": "tv"})
    index.put("b", {"f": "set"})
    index.flush()
    index.delete("a")
    assert index.searcher().search(Term("f", "set")) == [Hit("b", bm25(1, 1, 1, 1, 1.0))]


def test_a_number_that_was_changed_back_leaves_no_file() -> None:
    directory, index = filled()
    index.set_number("a", "year", 5)
    index.set_number("a", "year", 1)
    index.commit()
    index = Index.open(directory, SCHEMA)
    index.commit()
    generation = index.commit()
    for name in directory.names():
        damaged = directory.crash()
        damaged.delete(name)
        with pytest.raises(StratumError):
            Index.open(damaged, SCHEMA, generation=generation)


@pytest.mark.parametrize("changed", [False, True])
def test_a_merge_before_publish_leaves_few_files(changed: bool) -> None:
    def prepared() -> tuple[Directory, Index]:
        directory = Directory()
        index = Index.create(directory, PLAIN)
        for number in range(16):
            index.put(str(number), {"f": "x y", "n": number})
            index.flush()
        index.delete("7")
        index.set_number("8", "n", 80)
        index.prepare_commit()
        if changed:
            index.delete("3")
            index.set_number("4", "n", 40)
        index.finish_merge(started(index))
        return directory, index

    def state(index: Index) -> tuple[list[Hit], list[Hit]]:
        searcher = index.searcher()
        return searcher.search(Term("f", "x"), 20), searcher.search(Bool(), 20, sort=("n", "asc"))

    expected = index_of(*["x y"] * 16)
    expected.delete("7")
    expected.set_number("8", "n", 80)
    wanted = state(expected)
    for writes in range(20):
        directory, index = prepared()
        directory.fail_after(writes)
        decoded = meter.decoded
        try:
            index.publish()
        except StorageError:
            index.publish()
        directory.fail_after(None)
        assert meter.decoded == decoded
        needed = 0
        for name in directory.names():
            damaged = directory.crash()
            damaged.delete(name)
            try:
                Index.open(damaged, PLAIN)
            except StratumError:
                needed += 1
        assert needed <= 3 + (2 + math.log2(1 + 15))
        assert state(Index.open(directory.crash(), PLAIN)) == wanted
        assert index.searcher().count(Bool()) == (14 if changed else 15)
        index.rollback()
        assert state(index) == wanted
        index = Index.open(directory, PLAIN) if writes % 2 else index
        written = directory.written
        for key in ("0", "1", "2"):
            index.delete(key)
            index.commit()
        assert directory.written - written <= 3 * (400 + 200 * 15) + 60 * 3 * (1 + math.log2(17)) + 40 * 16
        assert Index.open(directory.crash(), PLAIN).searcher().count(Bool()) == 12
        for name in directory.names():
            damaged = directory.crash()
            damaged.delete(name)
            with pytest.raises(StratumError):
                Index.open(damaged, PLAIN)


def test_deletes_before_publish_do_not_lose_the_commit() -> None:
    directory = Directory()
    index = Index.create(directory, PLAIN)
    for number in range(16):
        index.put(str(number), {"f": "x"})
        index.flush()
    index.prepare_commit()
    assert index.delete_where(Bool()) == 16
    index.publish()
    parts = len(index.segments())
    stored = sum(s.docs for s in index.segments())
    assert len(directory.names()) <= 3 + parts * (2 + math.log2(1 + stored))
    assert Index.open(directory.crash(), PLAIN).searcher().count(Bool()) == 16
    index.commit()
    assert index.segments() == ()
    assert Index.open(directory.crash(), PLAIN).searcher().count(Bool()) == 0
