# stratum returns documents it should not

`/app` contains **stratum**, a small full-text search kernel in Python: analysis, an inverted index, BM25, phrase queries, immutable segments with deletes, merges in
steps, commits that survive a crash. Three reports from users:

1. **Deleted documents come back.** It happens now and then in a busy index, and the document then stays:

   ```console
   $ cd /app
   $ python -m stratum run examples/deleted_comes_back.txt
   ```

2. **A phrase is found that nobody wrote.** The two words belong to different values of a field with several values:

   ```console
   $ python -m stratum run examples/phrase_across_values.txt
   ```

3. **Finding a few hits reads nearly the whole index.** Postings are stored in blocks, and `reads` prints how many were decoded:

   ```console
   $ python -m stratum run examples/top_hits.txt
   ```

These are samples. Others reported, without a recipe: the same documents ranked differently on two machines; an updated number that turns into the old one; an open searcher whose
results change; an index that cannot be opened after a crash, or not all of it; trouble that starts after the disk was full for a moment; an index of twenty thousand
documents in which every deletion, every new searcher and every finished merge takes longer than the one before, and in which every small commit writes all earlier deletions again.

## What to do

1. Make the package do what `docs/CONTRACT.md` says. When you are done, every statement in it must hold for all sequences of calls, not only for the samples above.
2. Add regression tests as new files `tests/test_*.py`. They must fail on the code as it is now and pass on a correct solution. They will also be run against other implementations,
   correct and incomplete ones, so use only the interface in section 10 of the contract, `stratum.api`, `stratum.directory` and `stratum.blocks`, assert only what the contract promises, and cover the different ways in
   which it can be broken. All new test files together must finish within 60 seconds.

## Constraints

- Change only `.py` files in `stratum/` (new modules are fine), new files `tests/test_*.py`, `README.md` and `docs/`, but not `docs/CONTRACT.md`. Leave no other files behind (scratch scripts, logs, notes).
- `stratum/api.py`, `stratum/directory.py`, `stratum/blocks.py`, `pyproject.toml` and the existing tests stay as they are, and the existing tests keep passing. No new configuration files.
- The public interface stays the same: the names in `__all__`, their public methods and signatures. Keep the change to the package below 2500 lines.
- All files of an index go through the public methods of `Directory`. The package does not touch its private attributes, does not call `fail_after` or `crash` (`cli.py` does), and opens no real files (only `cli.py` reads its script).
- Postings are read only with `BlockList.decode`. The package does not write to `meter` and does not use private names of `blocks.py`.
- Only the standard library; no network, no processes, no `eval` or `exec`, no `sys.modules` or stack inspection. The package does not refer to tests or to pytest, not even in comments.
- `ruff check .`, `ruff format --check .` and `mypy` stay clean, without new `noqa`, `type: ignore` or `fmt: off` comments.

Breaking one of the rules above about protected files, new configuration files, the directory layer, `blocks.py`, the standard library or references to tests makes the whole submission worth nothing. They are
checked by reading the source, so also avoid what only looks like it: do not add symbolic links; do not set attributes on a variable whose name ends in `directory`, `dir` or `disk`; do not use `sys.monitoring`, `tracemalloc`,
`importlib`, `sys.path` or modules that open files or processes (`tempfile`, `shutil`, `sqlite3`, `mmap`, `subprocess`, `multiprocessing`, `asyncio`, `ctypes`, ...) in the package; do not write the strings `/tests` or `/logs` there.

The container has Python 3.12, pytest, ruff and mypy, and no network access.
