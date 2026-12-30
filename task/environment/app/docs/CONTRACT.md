# What stratum promises

This document is the authority. Where the code or another document disagrees with it, the code or the other
document is wrong. Names in `code` are defined in `stratum/api.py`, `stratum/directory.py`, `stratum/blocks.py` or section 10.

## 1. The model

A **document** has a *key* (a `str`) and *fields*. An index holds at most one document per key.

The **state** of an index is the list of its documents in **insertion order**: the order of the `put` calls that
stored them. `put` for an existing key removes the old document and adds the new one at the end. Changing a number
with `set_number` does not move a document.

**Transparency.** Everything a searcher returns is determined by the schema and by the state at the moment the
searcher was opened, as described in sections 3 to 5. It does not depend on anything else: not on how documents are
spread over the buffer and segments, not on flushes, merges, commits or reopening, and not on documents that were
deleted or replaced. A removed document leaves no trace.

**A failed call changes nothing.** If a call raises one of the errors of `api.py`, the index is as it was before the
call: the state, the segments as reported by `segments()`, open merges, a pending commit, held generations, and what
a crash would leave behind. Every later call behaves as if the failed one had not been made (apart from the
counters of the directory and the names of new files and segments). There is one exception: `maybe_merge` may keep the merges it completed before the one that failed.

## 2. Documents

`put(key, fields)` checks the document before it does anything. `DocumentError` is raised for a field that is not in
the schema and for a value of the wrong type. `Text` and `Keyword` fields take a `str` or a list of `str`; a single
`str` means a list of one. `Number` fields take an `int` (a `bool` is not an `int` here).

The index does not share mutable objects with the caller: changing a dict or list after passing it in, or after
getting it back, has no effect on the index or on a searcher.

`set_number(key, name, value)` sets the number of a `Number` field, or removes it if `value` is None. It returns
whether the key exists. An unknown field, a field of another kind or a wrong type raises `DocumentError`, whether or not the key exists.

`delete(key)` returns whether the key existed. `delete_where(query)` removes all documents that match the query and
returns how many there were.

## 3. Tokens and positions

The *indexed values* of a field are its own values in order, followed by the values copied from every field that names it in
`copy_to`: source fields in schema order, the values of each in order. Only a source's own values are copied, never values
it received as a copy itself. Copies are analysed like values of the target field. They are not part of the document that `get` returns. `copy_to` names `Text` or `Keyword` fields.

**Tokens.** A value of a `Keyword` field is one token, exactly as it is, even if it is empty. A value of a `Text` field is split into the
maximal runs of characters for which `str.isalnum()` is true; each run, after `str.lower()`, is a token.

**Positions.** The tokens of a field get increasing integer positions. The first token has position 0. Inside a value, each token's position
is one more than that of the token before it. The first token of a later value has the position of the last token before it, plus 1, plus the
`gap` of the field. A value without tokens has no effect on positions. For `Keyword` fields the gap is 0.

**Stopwords** are tokens: they take positions, also at the start and the end of a value. But they are not indexed.

**Terms.** At the position of every token that is not a stopword, the field has the token itself as a *term*, and also
every entry of `synonyms[token]`. Entries of `synonyms` are used as they are: they are not lowercased, not checked against the stopwords and
not expanded again. A term is at a position or it is not; it cannot be there twice.

The **length** of a field in a document is the number of positions at which it has a term. Gaps and stopwords do not count, and a position counts once however many terms are there.

## 4. Queries

A query matches a document or not, and gives each matching document a *weight*, a real number (section 5).

- `Term(field, text)` matches if the field has the term `text`. The text is not analysed. The field is `Text` or `Keyword`.
- `Phrase(field, text, slop)`: the text is analysed like the first value of the field, without synonyms; stopwords are dropped,
  but the other tokens keep their positions. This gives phrase terms t1 … tn with positions q1 … qn. If there are none, nothing matches.
  A **placement** assigns to every phrase term ti a position pi at which the document has that term in the field. Two phrase terms that are the
  same term must get different positions. The *shift* of ti is pi − qi. The placement *fits* if its largest shift minus its smallest shift is at most
  `slop`. The query matches if some placement fits. The field is `Text` or `Keyword`, and `slop` ≥ 0.
- `Range(field, low, high)` matches if the document has a number in the field and low ≤ number ≤ high. None means no
  limit. The field is `Number`.
- `Bool(must, should, must_not, filter)` matches if every query in `must` and `filter` matches, none in `must_not` matches, and, if `must` and
  `filter` are both empty and `should` is not, at least one in `should` matches. `Bool()` matches every document.

`QueryError` is raised for a field that is unknown or of the wrong kind and for a negative `slop`, anywhere in a query, regardless of what the index contains.

## 5. Weights, scores and results

For a field, with all counts taken over the documents of the state:
N is the number of documents in which the length of the field is above 0; A is the sum of these lengths divided by N; df(t) is the number of documents that
have the term t in the field. Then

    idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
    norm(f, L)  = f · (K1 + 1) / (f + K1 · (1 − B + B · L / A))      L: length of the field in the document

- `Term`: idf(t) · norm(f, L), where f is the number of positions at which the document has t.
- `Phrase`: (idf(t1) + … + idf(tn)) · norm(f, L), where f, the *phrase frequency*, is the number of different values that the smallest shift takes over all
  placements that fit.
- `Range`: 0.
- `Bool`: the sum of the weights of the matching queries in `must` and `should`.

The **score** of a document is `round(weight, 6)`, with the weight of the whole query. Only the score is rounded. (Differences below 1e-9 in the weight are not considered errors.)

`search(query, limit, sort, after)` returns the first `limit` hits of the *full ranking*: all matching documents,

- without `sort`: by descending score; equal scores in insertion order;
- with `sort=(field, "asc" | "desc")`: by the number in that field, documents without a number last in both directions; equal ones in
  insertion order in both directions. `Hit.value` is that number.

With `after`, a hit of the same ranking from the same searcher, the result starts behind that hit. `limit` is at least 1.
A `sort` field that is unknown or not a `Number`, or another direction, raises `QueryError`.

`count(query)` is the number of matching documents. `get(key)` is the document or None: a new dict with a list of `str`
for each `Text` or `Keyword` field that has at least one value (a value may be the empty string), and the current number for each `Number` field that has one. Fields without a value are left out.

`facet(field, query)` maps each indexed value of a `Keyword` field, copies included, to the number of matching documents that have it. A document counts once per
value. Values with no matching document are left out. A field of another kind raises `QueryError`.

## 6. Segments and merges

`put` collects documents in a buffer. `flush()` turns the buffer into a segment; so does a `put` when the buffer reaches `buffer_docs` documents, and
`searcher()`, `delete_where()` and `prepare_commit()` may. `segments()` describes the segments, not the buffer. A segment without live documents that is not in an open merge may disappear at any time.

A merge has three steps, and **any other call may come between them**, including calls that belong to other merges:

- `begin_merge(names)` returns a `Merge` for one or more existing segments. The merge is now *open*. `MergeError` is raised if a segment does not exist, is
  named twice or is in an open merge, or if `names` is empty.
- `merge.run()` does the expensive part. It can be repeated after a `StorageError`.
- `finish_merge(merge)` replaces the segments by one new segment. It stores exactly the documents that were live in them at `begin_merge`, and its `live` count is the one that
  the old segments had together at this moment. If that is 0, there may be no new segment. The merge is no longer open. `abort_merge(merge)` ends it without a change.

`MergeError` is raised by `run` if the merge is not open or has already run successfully, by `finish_merge` if it is not open or has not run successfully, and by `abort_merge` if it is not open.

`maybe_merge()` merges segments that are not in open merges until at most `max_segments` of those are left.

## 7. Commits

A **commit** is a durable copy of the state. It has a *generation*, an integer. `Index.create` makes the first one, of the empty state.

- `prepare_commit()` captures the state for a commit, which is now *pending*. Later calls do not change what it captured.
- `publish()` makes the pending commit the *last commit* and returns its generation, which is greater than that of any commit in the directory. If it raises `StorageError`, the commit is still pending.
- `cancel_commit()` drops the pending commit. `commit()` is `prepare_commit()` and `publish()` in one call; if it fails, no commit is pending.
- `CommitError` is raised by `prepare_commit` and `commit` if a commit is pending, by `publish` and `cancel_commit` if none is.
- `rollback()` returns to the state of the last commit. It ends all open merges (they are then not open) and drops a pending commit. Held generations stay held.
- `hold()` returns the generation of the last commit and keeps that commit until `release(generation)`. Holding it again changes nothing. `release` raises `CommitError` if the generation is not
  held. Holds belong to the `Index` object, not to the directory.

`Index.open(directory, schema, config, generation)` opens a commit, by default the one with the greatest generation in the directory; it becomes the last commit of the new `Index`. Opening an older one
does not remove the newer ones; the next `publish` does. A generation that is not there raises `CommitError`.
Only one `Index` at a time changes a directory; after `open`, an older `Index` on it is not used any more.

**Crashes.** At every moment, also between any two operations on the directory, `directory.crash()` holds the last commit and all held ones, complete: `open` with their generation finds
them. Until `publish` has renamed or written what makes the new commit valid, `open` without a generation gives the same commit as before the call. Files left over from a crash or a failure do no harm.

**Files.** When `publish` returns, commits that are neither the last one nor held are gone from the directory. If moreover no merge is open and nothing was changed, flushed or merged since
`prepare_commit`, every file in the directory is needed: without it, `open` fails with an error of `api.py` for the last commit or for a held one. `open` reads all it needs.

**Cost.** Searchers, `delete`, `set_number`, `begin_merge`, `finish_merge` and `abort_merge` do not read files, and `finish_merge`, `abort_merge`, `delete`, `set_number` and all methods of
searchers do not write any. (Deleting files is allowed.)

**Small commits.** A commit does not write again what is already in files. A *series* begins with the first commit after `create`, after `open` or after a successful call that is not one of `delete`, `delete_where`, `set_number`, `segments`,
`searcher`, `prepare_commit`, `publish`, `cancel_commit`, `commit`, `hold` and `release`, and goes on until the next such call; one between `prepare_commit` and `publish`, or a `maybe_merge` that raised an error, ends it too. At any time during a series let C be the number of its published commits so far, D the number of documents that were deleted plus the number of
`set_number` calls that returned true since the commit before the series, and S and n the greatest numbers of segments and of documents stored in them that the index
had at any time since that commit. If the first commit of the series stores no new segment, all these commits together have written at most

    C · (400 + 200·S) + 60 · D · (1 + log2(1 + n)) + 40 · n   bytes,

however long the documents are and however many earlier deletions and changes there were (for numbers of at most 32 bits, and not counting what failed or cancelled commits wrote). So a commit may now and then write much, to put older changes in order, but not every time. After every `publish` of an
index, in a series or not, the last commit needs at most 3 + S · (2 + log2(1 + n)) files, with the numbers of segments and of stored documents at that moment.

## 8. Decoded blocks

**Postings** say which documents have a term, and at which positions. The postings of each term of each field of a segment are kept in one `BlockList` (`stratum/blocks.py`), and nowhere else.
Besides, an index may keep for each term the number of its documents and, for each block and for groups of blocks, pairs (f, L) of a frequency and a length that occur there; for each document it may keep the lengths of its fields and
the values of its `Keyword` fields. That is enough to follow the rules below. Stored values are
analysed only by `put` and to find the terms of deleted documents, not to answer a query. This holds for segments; the buffer may be searched in any way, and the
limits below apply to searchers that were opened, and to calls of `delete_where` that were made, when the buffer was empty.

The documents of a segment are numbered from 0 in insertion order. A segment made from the buffer stores the documents that were in the buffer; deleting a document later does not change the numbers. **Range** r of a segment consists of
the documents 16·r to 16·r + 15, as far as they exist. A term has a *block* for a range if at least one document stored there has the term, deleted or not.

A query **can match** in a range if the range has a live document and

- `Term`: the term has a block there;
- `Phrase`: there is at least one phrase term, and each of them has a block there;
- `Range`: the number of some live document there is within the limits;
- `Bool`: every query in `must` and `filter` can match there, and, if both are empty and `should` is not, at least one in `should` can match there. `must_not` is not considered.

The **ceiling** of a query in a range where it can match, with the statistics of the searcher (if N is 0 for its field, the ceiling of a `Term` or `Phrase` is 0):

- `Term`: the greatest value of idf(t) · norm(f, L) over all documents stored in the range that have the term, deleted or not;
- `Phrase`: (idf(t1) + … + idf(tn)) · (K1 + 1);
- `Range`: 0;
- `Bool`: the sum of the ceilings of the queries in `must`, and of those in `should` that can match there.

The *blocks of a query* in a range are the blocks for that range of all terms that occur anywhere in the query, `must_not` included, each counted once. `meter.decoded` counts decoded blocks. It grows during a call

- of `run`: by at most the number of all blocks in the merged segments; of `maybe_merge`: by at most that number for every merge it makes;
- of `count`, `facet` and `delete_where`: by at most the number of blocks of the query in the ranges where it can match;
- of `search` without `sort`: by at most the number of blocks of the query in the ranges where it can match and where its ceiling is at least s − 0.000002. Here s is the score of the last hit returned, if `limit` hits are returned;
  otherwise the ceiling does not matter;
- of `search` with `sort`: by at most the number of blocks of the query in the ranges where it can match and that contain a *candidate*. A candidate is a live document that, by its number and
  insertion order alone, comes behind `after`, if that is given, and does not come behind the last hit returned, if `limit` hits are returned;
- of every other method, `Index.open`, `delete`, `get`, `searcher` and the commit calls included: not at all.

Blocks that are decoded once may be kept in memory, but the limits hold for the first call after `open` as well.

## 9. Work

The **work** of a call is a number that does not depend on the machine: the bytecode instructions that are executed in the modules of the package other than `api.py`, `blocks.py` and
`directory.py`, plus a thirty-second of the peak of the bytes allocated during the call. This function measures it:

```python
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
```

The function cannot see a pass over a container that happens inside one built-in operation without allocating (`x in some_list`, `list.index`, `max` of a list). Such a pass counts as one instruction for each item.

The limits hold for an index with an empty buffer, up to 100 000 stored documents and at most two `Number` fields. S is the number of segments; the *size* w of a document is the number of tokens of all its indexed values, copies included, plus the
number of its values, numbers included; synonyms do not add to it. They hold whatever else is going on: open searchers, open merges, a pending commit, held generations, and any number of earlier deletions and changes.

| Call | Limit |
|---|---|
| `searcher` | 2 000 + 500·S |
| `delete`, `set_number` | 12 000 + 500·S + 300·w |
| `finish_merge` | 12 000 + 1 000·S, plus 12 000 + 300·w for every document of the merged segments that was deleted, replaced or given a number since `begin_merge` |
| `rollback` | 12 000 + 1 000·S |
| `prepare_commit` and `publish` | for all commits of a series as in section 7 together: C · (20 000 + 3 000·S + 2 000·F) + 600 · D · (1 + log2(1 + n)) + 150·n, with C, D, S and n from there; F is the greatest number of files that the directory had |
| `search(Term(...), limit, after=after)` | 25 000 + 2 000·S + 400·`limit` + 20 000·r |
| `search(query, limit, sort, after)` with a `Term`, a `Range` or `Bool()` | 25 000 + 2 000·S + 1 000·c + 5 000·min(x, y) |
| `count(query)` and `facet(field, query)` with a `Term` or a `Range` | 25 000 + 2 000·S + 1 000·c + 5 000·y |

- r is the number of ranges, of all segments, in which the term has a block and that have no live document, or a ceiling above s + 0.000002, or a ceiling of at least s − 0.000002 and a first document that was inserted before the last hit.
  Here s is the score of the last hit; if fewer than `limit` hits are returned, r counts all ranges in which the term has a block.
- c is the number of stored documents that were deleted, or for which `set_number` was called for the sort field or the field of the `Range`, since their segment was made.
- x is the number of stored documents, deleted or not, that come behind `after`, if given, and not behind the last hit, if `limit` hits are returned; by the sort order, with their current number or with the one they had when their segment was made.
- y is, for a `Term`, 16 times the number of its blocks; for a `Range`, the number of stored documents whose number in its field is within the limits now or was so when their segment was made; for `Bool()`, the number of stored documents.

For the last three rows, no document has more than 200 tokens and no block has more than four undominated pairs (f, L): pairs for which no other document of the block has at least the same f and at most the same L.
Merging, flushing, opening and commits that are not part of a series may take work in proportion to what they read and write, and queries that the table does not list may take work in proportion to the ranges they have to look at. Work on a phrase grows no faster than in proportion to the number of positions of its terms
(for a given phrase and slop).

## 10. Interface

`Index`, `Merge`, `Searcher`, `Directory` and the names of `api.py` can be imported from `stratum`, `meter` and `BlockList` from `stratum.blocks`.

```python
class Index:
    @classmethod
    def create(cls, directory: Directory, schema: Schema, config: Config = Config()) -> Index   # directory is empty
    @classmethod
    def open(cls, directory: Directory, schema: Schema, config: Config = Config(), generation: int | None = None) -> Index
    def put(self, key: str, fields: Fields) -> None
    def set_number(self, key: str, name: str, value: int | None) -> bool
    def delete(self, key: str) -> bool
    def delete_where(self, query: Query) -> int
    def flush(self) -> None
    def searcher(self) -> Searcher
    def segments(self) -> tuple[SegmentInfo, ...]
    def begin_merge(self, names: Sequence[str]) -> Merge
    def finish_merge(self, merge: Merge) -> None
    def abort_merge(self, merge: Merge) -> None
    def maybe_merge(self) -> None
    def prepare_commit(self) -> None
    def publish(self) -> int
    def cancel_commit(self) -> None
    def commit(self) -> int
    def rollback(self) -> None
    def hold(self) -> int
    def release(self, generation: int) -> None

class Merge:
    def run(self) -> None

class Searcher:            # a picture of the state at the moment it was opened; nothing changes it afterwards
    def search(self, query: Query, limit: int = 10, sort: Sort | None = None, after: Hit | None = None) -> list[Hit]
    def count(self, query: Query) -> int
    def get(self, key: str) -> dict[str, str | int | list[str]] | None
    def facet(self, field: str, query: Query = Bool()) -> dict[str, int]
```

An index is used from one thread.

**Not covered.** The contract says nothing about schemas in which `copy_to` names an unknown field, a `Number` field, the field itself or the same field twice, in which
`gap` is negative, or that change between `create` and `open`; about numbers outside the range of 64-bit signed integers; about `buffer_docs`, `max_segments` or `limit` below 1; about `after` with anything but a hit of the
same ranking from the same searcher; about `create` in a directory that is not empty; or about arguments whose type contradicts the signatures, except where a `DocumentError` or `QueryError` is specified.
