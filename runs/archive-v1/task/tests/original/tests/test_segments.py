"""The buffer, segments, deletions, numbers and merges."""

import pytest
from helpers import keys, new_index

from stratum import Bool, DocumentError, MergeError, Range, Term


def test_put_flushes_when_the_buffer_is_full() -> None:
    index = new_index(buffer_docs=2)
    index.put("a", {"title": "one"})
    assert index.segments() == ()
    index.put("b", {"title": "two"})
    assert [(s.docs, s.live) for s in index.segments()] == [(2, 2)]


def test_delete_and_replace_across_segments() -> None:
    index = new_index()
    index.put("a", {"title": "one"})
    index.put("b", {"title": "two"})
    index.flush()
    index.put("a", {"title": "three"})
    assert index.delete("b")
    assert not index.delete("b")
    searcher = index.searcher()
    assert keys(searcher, Term("title", "one")) == []
    assert keys(searcher, Bool()) == ["a"]
    assert searcher.get("b") is None


def test_set_number_changes_buffered_and_stored_documents() -> None:
    index = new_index()
    index.put("a", {"year": 1})
    index.flush()
    index.put("b", {"year": 2})
    assert index.set_number("a", "year", 10)
    assert index.set_number("b", "year", None)
    assert not index.set_number("c", "year", 1)
    searcher = index.searcher()
    assert searcher.get("a") == {"year": 10}
    assert searcher.get("b") == {}
    assert keys(searcher, Range("year", 5)) == ["a"]
    with pytest.raises(DocumentError):
        index.set_number("c", "title", 1)


def test_delete_where_removes_every_match() -> None:
    index = new_index()
    for i in range(6):
        index.put(str(i), {"year": i})
        if i == 3:
            index.flush()
    assert index.delete_where(Range("year", 2, 4)) == 3
    assert keys(index.searcher(), Bool()) == ["0", "1", "5"]


def test_merge_drops_deleted_documents_and_keeps_numbers() -> None:
    index = new_index()
    for key in "abcd":
        index.put(key, {"title": "word", "tag": key, "year": 1})
        index.flush()
    index.delete("a")
    index.set_number("b", "year", 2)
    index.set_number("c", "year", None)
    merge = index.begin_merge([s.name for s in index.segments()])
    merge.run()
    index.finish_merge(merge)
    (segment,) = index.segments()
    assert (segment.docs, segment.live) == (3, 3)
    searcher = index.searcher()
    assert [searcher.get(k) for k in "abcd"] == [
        None,
        {"title": ["word"], "tag": ["b"], "year": 2},
        {"title": ["word"], "tag": ["c"]},
        {"title": ["word"], "tag": ["d"], "year": 1},
    ]
    assert searcher.facet("tag") == {"b": 1, "c": 1, "d": 1}


def test_merge_does_not_change_what_is_found() -> None:
    index = new_index()
    for i in range(9):
        index.put(str(i), {"body": "tv show " * (i % 3 + 1), "tag": str(i % 2)})
        index.flush()
    before = index.searcher()
    merge = index.begin_merge([s.name for s in index.segments()])
    merge.run()
    index.finish_merge(merge)
    after = index.searcher()
    for query in (Term("body", "television"), Term("all", "1")):
        assert after.search(query, 20) == before.search(query, 20)
    assert after.facet("tag") == before.facet("tag")


def test_merge_calls_out_of_order_are_refused() -> None:
    index = new_index()
    index.put("a", {"title": "x"})
    index.flush()
    name = index.segments()[0].name
    for names in ([], [name, name], ["nope"]):
        with pytest.raises(MergeError):
            index.begin_merge(names)
    merge = index.begin_merge([name])
    with pytest.raises(MergeError):
        index.begin_merge([name])
    with pytest.raises(MergeError):
        index.finish_merge(merge)
    merge.run()
    with pytest.raises(MergeError):
        merge.run()
    index.abort_merge(merge)
    with pytest.raises(MergeError):
        index.abort_merge(merge)
    with pytest.raises(MergeError):
        merge.run()


def test_maybe_merge_leaves_at_most_max_segments() -> None:
    index = new_index(max_segments=3)
    for i in range(10):
        index.put(str(i), {"title": "x"})
        index.flush()
    index.maybe_merge()
    assert len(index.segments()) <= 3
    assert sum(s.live for s in index.segments()) == 10
