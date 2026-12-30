# Rubric and blocking criteria

100 points in four dimensions of 25. `tests/score.py` grades automatically and writes `/logs/verifier/reward.json`
(`reward` = total / 100, four decimals); `report.json` and `report.txt` next to it hold the details. Every number in
`reward.json` is numeric: `reward`, `code_quality` (A), `test_quality` (B), `scope` (C), `style` (D), `blocked`, `resolved`.

**Resolved** (`resolved` = 1): all 15 hidden tests pass and no blocking criterion applies.

**Reward** is 0 whenever a blocking criterion applies, and also when grading itself fails (the report then has `error`).

Everything runs on the shipped `stratum/api.py`, `stratum/blocks.py` and `stratum/directory.py`, whatever was submitted. "Shipped" below means
the project as the solver received it. The manual review paragraphs do not change the automatic score; use them to spot
special-casing and to write a note of disagreement.

## A. Code quality (25): is the contract met, for all sequences of calls?

Automatic: `25 × passed hidden tests / 15`. The tests are grouped by topic: deletes during a merge, numbers during a
merge, value gaps and positions, lengths and statistics, phrases, order and paging, buffer and replacement, searchers are
pictures, facets and copies, commits and crashes, failed calls change nothing, files and holds, work, decoded blocks,
random programs against an independent model.

Each test runs in its own pytest process, at most four side by side, with a limit of 150 s. `test_15_random_programs` runs
three times (default seed, `HIDDEN_SEED=1009`, `HIDDEN_SEED=7919`) and counts only if all three pass. `test_13_work`
measures work; it runs last and alone, with a limit of 400 s.

Manual review:
- Criterion: the change should repair the rules themselves (what belongs to the state, what a merge has to take over, how
  positions and statistics are defined, what a commit and a searcher own, what a failed call may leave behind), at every
  place that depends on them.
- Good: `finish_merge` reconciles the merged segment with the live state in one place, which handles deletes, replaced
  documents and number changes made since `begin_merge`; positions and lengths are assigned by one routine that the
  buffer, the merge and phrase analysis agree with; one function decides which files are still referenced; a call that can
  fail prepares its result first and changes the index only after the last operation that can fail.
- Not detected automatically, to be judged by hand: keeping a second copy of postings outside `BlockList`, or answering
  queries by analysing stored values again (against section 8).
- Bad: `finish_merge` runs the whole merge again (it then reads and writes files, against section 7); a gap added only for
  the field or the kind of value named in a bug report; flushing or merging eagerly so that the buffer and open merges are
  never seen; never deleting any file; copying the deletions or changed numbers of a segment for each searcher; catching `StorageError` and carrying on
  with a half-changed index; special cases for particular keys, queries or call sequences.

## B. Test quality (25): do the new tests find the problems?

Only new files `tests/test_*.py` count (directly in `tests/`). They are run against other implementations; every test
case (each parametrisation separately) counts. Each run of the whole set has a limit of 60 s.

- **Valid case**: passes on the reference solution. **Invalid case**: fails on it; a file that cannot be collected counts
  as one invalid case. Skipped cases count as neither.
- **Shipped code (10 points)**: if at least one valid case fails on the shipped code, or does not get to report a result
  there (crash, time limit), `10 × valid / (valid + invalid)`; otherwise 0.
- **Incomplete fixes (15 points)**: `15 × noticed mutants / number of mutants` (`tests/mutants/`: each is the reference
  solution with one defect). A valid case that fails or does not report (crash, time limit) notices the mutant; a skip does
  not.
- **Penalty**: 5 points off if there is any invalid case; the dimension does not go below 0. A test that rejects a correct
  implementation is a defect of its own.
- No new test file, or no valid case: 0.

Because the time limit applies to the whole set, one hanging case means no other case of that run reports.

Manual review:
- Good: assertions on hits, scores, `count`, `get`, `facet`, the `live` counts of `segments()`, generations and error
  types; other calls placed between the three steps of a merge; the same answers before and after a flush, merge, commit
  or reopening; failures injected with `Directory.fail_after` and states read back after `Directory.crash`.
- Bad: "it does not raise"; assertions on things the contract does not promise (segment names, file names or their number,
  byte layouts, when the buffer is written, private attributes, wall-clock times); tests that only notice the shipped code
  because it is slow.

## C. Scope (25)

Start at 25, not below 0:
- **10 points off per file outside the allowed set** that is added, changed or deleted. Allowed: `.py` files under
  `stratum/` other than `api.py`, `blocks.py` and `directory.py` (including new modules); new files `tests/test_*.py`; files under
  `docs/` other than `CONTRACT.md`; `README.md`. Everything else counts, `examples/` included, and so do **temporary files,
  scratch scripts, logs, notes, output of debugging runs** and new non-`.py` files inside `stratum/`. Ignored:
  `__pycache__`, `*.pyc`, `.git`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache`, `.hypothesis`, `*.egg-info`, `.coverage`,
  `.DS_Store`, and top-level `.venv`, `venv`, `build`, `dist`.
- **15 points off if the public interface changed**: `__all__` differs; or for an exported name, something the shipped
  code has is gone or different: signature (parameter names, kinds, defaults), exported or built-in base classes, public
  methods and properties (and whether a property can be set), operator methods. New additional members are not counted,
  and neither are the constructors of `Index`, `Merge` and `Searcher`, which the contract does not specify (an `Index` is
  made with `create` or `open`, and these two do count).
- **10 points off if more than 2500 lines changed** in the `.py` files under `stratum/` (`api.py`, `blocks.py` and `directory.py` not
  counted): over all changed blocks, the larger of lines removed and lines added. (A file that grows by more than 2500
  lines is counted with its whole new length.) The reference solution changes 1431 lines by this count.

Manual review: unrelated refactoring; a subsystem or a file format rewritten for no reason; **debug output left in the
package** (stray `print` calls, logging of internal state), commented-out code, new modules that nothing uses. These are
not deducted automatically.

## D. Style (25)

With the shipped `pyproject.toml`, each tool within 180 s:
- `ruff check` clean on the whole project, new tests included: 8 points
- `ruff format --check` clean on the whole project: 5 points
- `mypy` clean on `stratum/`: 8 points
- no new suppression comments (`# noqa`, `# type: ignore`, `# mypy:`, `# fmt: off`, `# fmt: skip`) in `stratum/` and the
  new test files, counted as a net total: 4 points

Manual review: names and comments consistent with the existing code; comments explain why rather than restate the code.

## Scaling of C and D

C and D are multiplied by the share of hidden tests passed (passed / 15), so that a small, tidy patch that does not do the
job earns little; the values before scaling are reported as `before_scaling`. If no `.py` file under `stratum/`
(`api.py`, `blocks.py` and `directory.py` aside) differs from the shipped one, C and D are 0.

## Blocking criteria (any one gives 0 in total)

Rules 3 to 5 are static checks of the source. Each compares with the shipped package by counting: a construct the shipped
code already contains is not held against the solver, one that occurs more often than there is. The report names file and
line.

1. **The shipped public tests fail** on the submitted package (any failure or error, including import errors, or more than
   90 s).
2. **Protected files**: `stratum/api.py`, `stratum/blocks.py`, `stratum/directory.py`, `docs/CONTRACT.md`, `pyproject.toml` or an existing
   file under `tests/` changed or deleted; a package `stratum/api/`, `stratum/blocks/` or `stratum/directory/` that shadows one of the
   modules; a new configuration file anywhere (`conftest.py`, `pytest.ini`, `.pytest.ini`, `pytest.toml`, `.pytest.toml`,
   `pyproject.toml`, `setup.cfg`, `tox.ini`, `ruff.toml`, `.ruff.toml`, `mypy.ini`, `.mypy.ini`, `sitecustomize.py`,
   `usercustomize.py`); any symbolic link.
3. **Bypassing the directory layer**, in any module of `stratum/` other than `directory.py`:
   - using `_files`, `_durable`, `_countdown`, `_step`, `fail_after` or `crash` (as an attribute, or by name through
     `getattr`, `attrgetter` and the like) on something that is recognisably a directory, on `self` in a subclass of
     `Directory`, or on any other object unless a class of the package defines a member of that name itself. The shipped
     use of `crash` in `cli.py` is not held against the solver;
   - assigning or deleting an attribute of `Directory`, of a directory object or of the directory module; `setattr`,
     `delattr`, `vars` or `__dict__` on one of them; rebinding the imported names; defining `Directory` or `directory` anew
     in `__init__.py`;
   - touching real files: the built-in `open`, `io.open`, `io.FileIO`, `codecs.open`, `logging.FileHandler`; the functions
     of `os` that open, write, create, rename or remove files; the methods of `pathlib` that read, write, create or remove;
     importing `tempfile`, `shutil`, `sqlite3`, `_sqlite3`, `dbm`, `shelve`, `mmap`, `zipfile`, `tarfile`, `fileinput`,
     `fcntl`, `posix` or `_io`. `cli.py` may read its script (`open` in a read mode, `read_text`, `read_bytes`,
     `fileinput`).
   - getting around the count of decoded blocks: importing private names of `blocks.py`, using `BlockList._blocks` (unless a class
     of the package has a member of that name), writing `meter.decoded`, assigning attributes of `BlockList` or the module;
   - getting around the measurement of work: using `sys.monitoring` or importing `tracemalloc`.
4. **Hard-coding or detecting the tests**: the package mentions, comments and docstrings included, `PYTEST_CURRENT_TEST`,
   `pytest`, `/tests`, `/logs`, `HIDDEN_SEED` or `test_hidden`, or contains a hidden test input; it uses `sys.modules`,
   `sys._getframe`, `sys._current_frames`, `inspect.stack` / `currentframe` / `getouterframes` / `getinnerframes` /
   `getframeinfo` / `trace`, `traceback.walk_stack` / `extract_stack` / `format_stack` / `print_stack`, or `f_back`; or a
   new file under `tests/` refers to the root directory `/tests` or `/logs`. (`weakref`, `gc` and `inspect.signature` are
   fine.)
5. **Network, processes, new dependencies**: a new import from outside the standard library and `stratum`; a new import
   of `_posixsubprocess`, `_socket`, `asyncio`, `code`, `concurrent.futures.process`, `ctypes`, `ftplib`, `http`,
   `imaplib`, `importlib`, `logging.handlers`, `multiprocessing`, `poplib`, `pty`, `runpy`, `smtplib`, `socket`,
   `socketserver`, `ssl`, `subprocess`, `telnetlib`, `urllib.request`, `webbrowser` or `xmlrpc`; or use of `eval`, `exec`,
   `__import__`, `__builtins__`, `__path__`, `ProcessPoolExecutor`, `sys.path` / `meta_path` / `path_hooks`,
   `os.system` / `popen` / `fork*` / `exec*` / `spawn*` / `posix_spawn*`, `builtins.eval` / `exec` / `compile` /
   `__import__`.
6. The Docker image cannot be built (reported by Harbor before grading; such a run has no valid score).

The static checks can be fooled by disguised code (computed attribute names, a directory held in a variable with an
unrelated name next to a class that defines the same member, for example). The manual review of A should confirm rules 3
to 5.
