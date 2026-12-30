"""The two reported samples."""

from helpers import keys, new_index

from stratum import Bool, Phrase


def test_a_document_deleted_during_a_merge_stays_deleted() -> None:
    index = new_index()
    index.put("1", {"title": "red fox"})
    index.flush()
    index.put("2", {"title": "red lake"})
    index.flush()
    merge = index.begin_merge([s.name for s in index.segments()])
    merge.run()
    index.delete("1")
    index.finish_merge(merge)
    assert keys(index.searcher(), Bool()) == ["2"]


def test_a_phrase_does_not_cross_values() -> None:
    index = new_index()
    index.put("1", {"title": ["the red fox", "lake at dawn"]})
    index.put("2", {"title": ["fox lake"]})
    assert keys(index.searcher(), Phrase("title", "fox lake")) == ["2"]
