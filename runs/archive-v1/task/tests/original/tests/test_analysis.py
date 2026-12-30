"""Tokens, positions, synonyms, copies and document checks."""

from typing import Any

import pytest
from helpers import keys, new_index

from stratum import DocumentError, Phrase, Term


def test_text_is_split_on_non_alphanumeric_characters_and_lowercased() -> None:
    index = new_index()
    index.put("a", {"title": "Hello, WORLD-wide_web 42!"})
    searcher = index.searcher()
    for term in ("hello", "world", "wide", "web", "42"):
        assert keys(searcher, Term("title", term)) == ["a"]
    assert keys(searcher, Term("title", "Hello")) == []


def test_keyword_values_are_taken_as_they_are() -> None:
    index = new_index()
    index.put("a", {"tag": ["New York", ""]})
    searcher = index.searcher()
    assert keys(searcher, Term("tag", "New York")) == ["a"]
    assert keys(searcher, Term("tag", "")) == ["a"]
    assert keys(searcher, Term("tag", "new york")) == []


def test_stopwords_keep_their_position() -> None:
    index = new_index()
    index.put("a", {"title": "king of the hill"})
    searcher = index.searcher()
    assert keys(searcher, Term("title", "of")) == []
    assert keys(searcher, Phrase("title", "king of the hill")) == ["a"]
    assert keys(searcher, Phrase("title", "king hill")) == []
    assert keys(searcher, Phrase("title", "king hill", 2)) == ["a"]


def test_synonyms_share_the_position_of_their_token() -> None:
    index = new_index()
    index.put("a", {"body": "old tv set"})
    searcher = index.searcher()
    assert keys(searcher, Phrase("body", "old television set")) == ["a"]
    assert keys(searcher, Phrase("body", "old tv set")) == ["a"]


def test_copy_to_adds_to_the_target_but_not_to_the_document() -> None:
    index = new_index()
    index.put("a", {"title": "Moby Dick", "tag": "Sea Story"})
    searcher = index.searcher()
    assert keys(searcher, Term("all", "moby")) == ["a"]
    assert keys(searcher, Term("all", "sea")) == ["a"]
    assert searcher.get("a") == {"title": ["Moby Dick"], "tag": ["Sea Story"]}


@pytest.mark.parametrize(
    "fields", [{"nope": "x"}, {"title": 1}, {"title": ["x", 1]}, {"year": "1"}, {"year": True}]
)
def test_bad_documents_are_refused(fields: dict[str, Any]) -> None:
    index = new_index()
    index.put("a", {"title": "kept"})
    with pytest.raises(DocumentError):
        index.put("a", fields)
    assert index.searcher().get("a") == {"title": ["kept"]}


def test_the_index_shares_no_mutable_objects() -> None:
    index = new_index()
    values = ["one"]
    index.put("a", {"tag": values})
    values.append("two")
    got = index.searcher().get("a")
    assert got == {"tag": ["one"]}
    assert isinstance(got["tag"], list)
    got["tag"].append("three")
    assert index.searcher().get("a") == {"tag": ["one"]}
