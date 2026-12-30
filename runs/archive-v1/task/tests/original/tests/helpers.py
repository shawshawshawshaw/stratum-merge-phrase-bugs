"""A small schema that the tests share."""

from stratum import Config, Directory, Index, Keyword, Number, Query, Schema, Searcher, Text

SCHEMA: Schema = {
    "title": Text(stopwords=frozenset({"the", "a", "of"}), copy_to=("all",)),
    "body": Text(synonyms={"tv": ("television",)}, gap=5, copy_to=("all",)),
    "tag": Keyword(copy_to=("all",)),
    "all": Text(),
    "year": Number(),
}


def new_index(**config: int) -> Index:
    return Index.create(Directory(), SCHEMA, Config(**config))


def keys(searcher: Searcher, query: Query) -> list[str]:
    return [hit.key for hit in searcher.search(query, limit=100)]
