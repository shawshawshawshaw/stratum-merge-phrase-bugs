"""Commits, crashes, holds, rollback and storage failures."""

import pytest
from helpers import SCHEMA, keys, new_index

from stratum import Bool, CommitError, Directory, Index, MergeError, StorageError, StratumError


def reopen(directory: Directory, generation: int | None = None) -> list[str]:
    index = Index.open(directory.crash(), SCHEMA, generation=generation)
    return keys(index.searcher(), Bool())


def test_only_committed_documents_survive_a_crash() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    index.put("a", {"title": "x"})
    assert reopen(directory) == []
    index.commit()
    index.put("b", {"title": "x"})
    index.flush()
    assert reopen(directory) == ["a"]


def test_prepare_captures_the_state() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    index.put("a", {"year": 1})
    index.prepare_commit()
    index.set_number("a", "year", 2)
    index.put("b", {})
    assert reopen(directory) == []
    first = index.publish()
    opened = Index.open(directory.crash(), SCHEMA, generation=first)
    assert opened.searcher().get("a") == {"year": 1}
    assert reopen(directory) == ["a"]


def test_commit_calls_out_of_order_are_refused() -> None:
    index = new_index()
    with pytest.raises(CommitError):
        index.publish()
    with pytest.raises(CommitError):
        index.cancel_commit()
    index.prepare_commit()
    with pytest.raises(CommitError):
        index.commit()
    index.cancel_commit()
    with pytest.raises(CommitError):
        index.release(index.commit())
    with pytest.raises(CommitError):
        Index.open(Directory(), SCHEMA)


def test_rollback_returns_to_the_last_commit() -> None:
    index = new_index()
    index.put("a", {"title": "x"})
    index.commit()
    merge = index.begin_merge([index.segments()[0].name])
    index.delete("a")
    index.put("b", {"title": "x"})
    index.prepare_commit()
    index.rollback()
    assert keys(index.searcher(), Bool()) == ["a"]
    with pytest.raises(MergeError):
        index.finish_merge(merge)
    with pytest.raises(CommitError):
        index.publish()


def test_a_held_commit_stays_until_released() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    index.put("a", {"title": "x"})
    held = index.commit()
    assert index.hold() == held == index.hold()
    index.delete("a")
    index.put("b", {"title": "x"})
    assert index.commit() > held
    assert reopen(directory, held) == ["a"]
    index.release(held)
    index.commit()
    with pytest.raises(CommitError):
        Index.open(directory, SCHEMA, generation=held)
    assert reopen(directory) == ["b"]


def test_every_file_is_needed_after_a_commit() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    for key in "abc":
        index.put(key, {"year": 1})
        index.flush()
    index.delete("b")
    generation = index.commit()
    for name in directory.names():
        damaged = directory.crash()
        damaged.delete(name)
        with pytest.raises(StratumError):
            Index.open(damaged, SCHEMA, generation=generation)


def test_damaged_files_are_detected() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    index.put("a", {"title": "some words"})
    index.delete("zzz")
    index.commit()
    for name in directory.names():
        data = directory.read(name)
        for wrong in (data[:-1], data[:3], data[:-1] + bytes([data[-1] ^ 1])):
            damaged = directory.crash()
            damaged.delete(name)
            damaged.write(name, wrong)
            with pytest.raises(StorageError):
                Index.open(damaged, SCHEMA)


def test_a_failed_publish_stays_pending() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    index.put("a", {"title": "x"})
    index.prepare_commit()
    directory.fail_after(0)
    with pytest.raises(StorageError):
        index.publish()
    assert reopen(directory) == []
    index.publish()
    assert reopen(directory) == ["a"]


def test_a_commit_after_deletions_writes_little() -> None:
    directory = Directory()
    index = Index.create(directory, SCHEMA)
    for i in range(200):
        index.put(str(i), {"body": f"document number {i} " * 50, "year": i})
    index.commit()
    for i in range(0, 200, 2):
        index.delete(str(i))
        index.set_number(str(i + 1), "year", 10**12)
    before = directory.written
    index.commit()
    assert directory.written - before <= 1000 + 40 * 200
