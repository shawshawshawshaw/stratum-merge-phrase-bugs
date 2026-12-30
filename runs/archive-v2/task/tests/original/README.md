# stratum

A small full-text search kernel: analysis, an inverted index, BM25, phrase queries, immutable segments, merges in steps, and commits that
survive a crash. Pure Python, no dependencies. What it promises is written down in [docs/CONTRACT.md](docs/CONTRACT.md).

```python
from stratum import Directory, Index, Number, Phrase, Text

index = Index.create(Directory(), {"title": Text(), "year": Number()})
index.put("1", {"title": ["red fox", "lake at dawn"], "year": 2001})
index.commit()
print(index.searcher().search(Phrase("title", "red fox")))
```

| Module | Purpose |
|---|---|
| `api.py`, `directory.py`, `blocks.py` | public vocabulary; the directory that index files live in; postings in blocks |
| `analysis.py` | field values to terms with positions |
| `codec.py`, `postings.py`, `segment.py`, `overlay.py` | encodings; postings of a term in blocks; immutable segments; their deletions and changed numbers |
| `buffer.py`, `merge.py`, `commit.py`, `index.py` | documents before the first flush; merges; commits; the index that ties them together |
| `query.py`, `phrase.py`, `stats.py`, `bm25.py`, `facets.py`, `searcher.py` | searching |
| `cli.py` | `python -m stratum run FILE` runs a script of calls, see `examples/` |

Development: `python -m pytest`, `ruff check .`, `ruff format --check .`, `mypy`.
