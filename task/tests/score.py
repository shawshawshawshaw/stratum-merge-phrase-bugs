"""Grade a solution: hidden tests, the solver's own tests, scope and style.

Four dimensions of 25 points each; scope and style are scaled by the share of hidden
tests that pass. ``reward`` is the sum divided by 100, or 0 when a blocking rule
applies. Everything that executes the solver's code runs in a subprocess, inside a
fresh temporary directory, with a timeout.

Material next to this file:

* ``hidden/``: ``test_hidden.py`` and whatever it imports,
* ``original/``: the project as shipped,
* ``reference/stratum/``: the reference solution,
* ``mutants/<name>/``: files that replace those of ``reference/stratum/``, one defect each,
* ``manifest.json``: ``{"files": {path: sha256 of original/}, "hidden_literals": [str]}``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import functools
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ElementTree
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = "stratum"
# Grading always uses the shipped copies of these.
PROTECTED = (f"{PACKAGE}/api.py", f"{PACKAGE}/blocks.py", f"{PACKAGE}/directory.py")
# A package of the same name would be imported instead of the module.
SHADOWS = tuple(name.removesuffix(".py") + "/" for name in PROTECTED)

HIDDEN_TESTS = (
    "test_01_deletes_during_merge",
    "test_02_numbers_during_merge",
    "test_03_value_gaps_and_positions",
    "test_04_lengths_and_statistics",
    "test_05_phrases",
    "test_06_order_and_paging",
    "test_07_buffer_and_replacement",
    "test_08_searchers_are_pictures",
    "test_09_facets_and_copies",
    "test_10_commits_and_crashes",
    "test_11_failed_calls_change_nothing",
    "test_12_files_and_holds",
    "test_13_work",
    "test_14_decoded_blocks",
    "test_15_random_programs",
)
SEEDED_TEST = "test_15_random_programs"
EXTRA_SEEDS = ("1009", "7919")
# Measures time, so it runs after everything else, with nothing beside it.
TIMED_TEST = "test_13_work"

WORKERS = 4
HIDDEN_TIMEOUT = 150
TIMED_TIMEOUT = 400
SUITE_TIMEOUT = 60
PUBLIC_TIMEOUT = 90
TOOL_TIMEOUT = 180  # ruff and mypy
INVALID_PENALTY = 5.0  # a test that rejects a correct fix is a defect of its own
MAX_CHANGED_LINES = 2500
MAX_LISTED = 100  # entries of a list in the report
MAX_EXACT_DIFF_WORK = 2_000_000  # matching line pairs; far more than a real change produces

CACHE_DIRS = frozenset({"__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".hypothesis"})
TOP_LEVEL_CACHE_DIRS = frozenset({".venv", "venv", "build", "dist"})
CONFIG_NAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        ".pytest.ini",
        "pytest.toml",
        ".pytest.toml",
        "pyproject.toml",
        "setup.cfg",
        "tox.ini",
        "ruff.toml",
        ".ruff.toml",
        "mypy.ini",
        ".mypy.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)

# The directory layer: what the package may not do to it, or around it.
DIRECTORY_MODULE = f"{PACKAGE}.directory"
DIRECTORY_CLASSES = frozenset({f"{DIRECTORY_MODULE}.Directory", f"{PACKAGE}.Directory"})
PRIVATE_MEMBERS = frozenset({"_files", "_durable", "_countdown", "_step"})
FAULT_MEMBERS = frozenset({"fail_after", "crash"})
WATCHED_MEMBERS = PRIVATE_MEMBERS | FAULT_MEMBERS
DIRECTORY_WORDS = frozenset({"directory", "dir", "disk"})  # last word of a variable that holds one

# Real files.
FILE_MODULES = frozenset(
    "tempfile shutil sqlite3 _sqlite3 dbm shelve mmap zipfile tarfile fileinput fcntl posix _io".split()
)
FILE_CALLS = re.compile(
    r"(os\.(open|fdopen|remove|unlink|rename|renames|replace|mkdir|makedirs|rmdir|removedirs|link|symlink"
    r"|truncate|write|pwrite|writev|mkfifo|mknod|memfd_create)|io\.(open|FileIO|open_code)"
    r"|codecs\.open|builtins\.open|logging\.FileHandler)\Z"
)
OPENERS = frozenset({"open", "io.open", "codecs.open", "builtins.open"})
PATH_CLASSES = frozenset({"pathlib.Path", "pathlib.PosixPath"})
# Methods of pathlib that no other common type has, and those that need a path to mean a file.
PATH_METHODS = frozenset(
    "write_text write_bytes read_text read_bytes touch mkdir rmdir unlink symlink_to hardlink_to".split()
)
PATH_ONLY_METHODS = frozenset({"open", "rename", "replace"})
READ_METHODS = frozenset({"read_text", "read_bytes"})

# Detection of the test environment.
ENVIRONMENT_MARKS = (
    "PYTEST_CURRENT_TEST",
    "pytest",
    "/tests",
    "/logs",
    "HIDDEN_SEED",
    "test_hidden",
)
GRADER_PATH = re.compile(r"(?<![\w.])/(?:tests|logs)(?![\w.-])")
STACK_ACCESS = {
    "sys": frozenset({"modules", "_getframe", "_current_frames"}),
    "inspect": frozenset(
        {"stack", "currentframe", "getouterframes", "getinnerframes", "getframeinfo", "trace"}
    ),
    "traceback": frozenset({"walk_stack", "extract_stack", "format_stack", "print_stack"}),
}

# Network, processes, dynamic loading.
FORBIDDEN_MODULES = frozenset(
    """_posixsubprocess _socket asyncio code concurrent.futures.process ctypes ftplib http imaplib
    importlib logging.handlers multiprocessing poplib pty runpy smtplib socket socketserver ssl
    subprocess telnetlib urllib.request webbrowser xmlrpc""".split()
)
FORBIDDEN_NAMES = frozenset({"eval", "exec", "__import__", "__builtins__", "__path__", "ProcessPoolExecutor"})
PROCESS_CALLS = re.compile(r"(system|popen|fork\w*|exec[lv]\w*|spawn\w*|posix_spawn\w*)\Z")
FORBIDDEN_MEMBERS = {
    "sys": re.compile(r"(path|meta_path|path_hooks)\Z"),
    "os": PROCESS_CALLS,
    "concurrent.futures": re.compile(r"ProcessPoolExecutor\Z"),
    "builtins": re.compile(r"(eval|exec|compile|__import__)\Z"),
}
SUPPRESSIONS = re.compile(
    r"#\s*(?:(?:ruff|flake8):\s*)?noqa|#\s*type:\s*ignore|#\s*mypy:|#\s*fmt:\s*(?:off|skip)", re.I
)

API_PROBE = r"""
import inspect, json
import stratum

OPERATORS = (
    "__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__truediv__",
    "__rtruediv__", "__neg__", "__matmul__", "__getitem__", "__len__", "__repr__", "__call__",
    "__enter__", "__exit__",
)
# The contract does not say how these are constructed; an `Index` comes from `create` or `open`.
NO_CONSTRUCTOR = ("Index", "Merge", "Searcher")

def canon(value):
    if isinstance(value, (str, int, float, bool, type(None))):
        return repr(value)
    if isinstance(value, tuple):
        return "(" + ",".join(map(canon, value)) + ")"
    return type(value).__name__

def signature(obj):
    try:
        found = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [
        [p.name, p.kind.name, None if p.default is p.empty else canon(p.default)]
        for p in found.parameters.values()
    ]

def member(cls, name):
    raw = inspect.getattr_static(cls, name)
    if inspect.isfunction(raw):
        return ["method", signature(raw)]
    if isinstance(raw, (staticmethod, classmethod)):
        return [type(raw).__name__, signature(getattr(cls, name))]
    if isinstance(raw, property):
        return ["property", raw.fset is not None]
    if callable(raw):
        return ["builtin"]
    return ["property", True]

def describe(name, obj):
    if not inspect.isclass(obj):
        return {"kind": "callable" if callable(obj) else "value", "signature": signature(obj)}
    exported = [getattr(stratum, other, None) for other in stratum.__all__]
    return {
        "kind": "class",
        "signature": None if name in NO_CONSTRUCTOR else signature(obj),
        "bases": sorted(
            base.__name__
            for base in obj.__mro__[1:]
            if base is not object and (base.__module__ == "builtins" or base in exported)
        ),
        "members": {n: member(obj, n) for n in dir(obj) if not n.startswith("_")},
        "operators": [
            n for n in OPERATORS if any(n in vars(k) for k in obj.__mro__ if k is not object)
        ],
    }

api = {name: describe(name, getattr(stratum, name)) for name in stratum.__all__}
print()
print(json.dumps({"all": sorted(stratum.__all__), "api": api}))
"""


@dataclass
class Run:
    """Outcome of one subprocess."""

    code: int | None
    output: str
    cases: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        states = [state for state, _ in self.cases.values()]
        return (
            self.code == 0 and "passed" in states and all(state in ("passed", "skipped") for state in states)
        )


class Sandbox:
    """A temporary directory and the ways to run things inside it."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def directory(self, label: str) -> Path:
        return Path(tempfile.mkdtemp(prefix=f"{label}-", dir=self.root))

    def run(
        self,
        args: list[str],
        cwd: Path,
        timeout: float,
        extra: dict[str, str] | None = None,
        keep: int = 6000,
    ) -> Run:
        """Run a command; the last ``keep`` bytes of its output are returned."""
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": str(self.root),
            "TMPDIR": str(self.root),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            **(extra or {}),
        }
        log = self.directory("log") / "output.txt"
        with log.open("wb") as sink:
            process = subprocess.Popen(
                args,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code: int | None = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = None
            finally:
                # The whole group, so that nothing the run started outlives it.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        with log.open("rb") as source:
            source.seek(max(0, log.stat().st_size - keep))
            output = source.read().decode("utf-8", "replace")
        if code is None:
            output += f"\ntimed out after {timeout}s"
        return Run(code, output)

    def pytest(
        self,
        targets: list[str],
        cwd: Path,
        timeout: float,
        extra: dict[str, str] | None = None,
        options: tuple[str, ...] = (),
    ) -> Run:
        junit = self.directory("junit") / "result.xml"
        args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        args += [f"--junitxml={junit}", *options, *targets]
        run = self.run(args, cwd, timeout, extra)
        run.cases = read_junit(junit)
        return run


def read_junit(path: Path) -> dict[str, tuple[str, str]]:
    """Map ``classname::name`` to (state, message)."""
    cases: dict[str, tuple[str, str]] = {}
    try:
        tree = ElementTree.parse(path)
    except (OSError, ValueError, ElementTree.ParseError):
        return cases
    for case in tree.iter("testcase"):
        state, message = "passed", ""
        for child in case:
            if child.tag in ("failure", "error", "skipped"):
                state = "skipped" if child.tag == "skipped" else "failed"
                message = f"{child.get('message', '')}\n{child.text or ''}"[:2500]
                break
        key = f"{case.get('classname', '')}::{case.get('name', '')}"
        if cases.get(key, ("passed", ""))[0] != "failed":
            cases[key] = (state, message)
    return cases


# -- files --------------------------------------------------------------------


def scan(app: Path) -> tuple[dict[str, str], list[str]]:
    """Hash every file of the project, ignoring caches; also list symbolic links."""
    files: dict[str, str] = {}
    links: list[str] = []
    for current, dirs, names in os.walk(app):
        here = Path(current)
        top = here == app
        keep = []
        for name in dirs:
            if (here / name).is_symlink():
                links.append((here / name).relative_to(app).as_posix())
                continue
            if name in CACHE_DIRS or name.endswith(".egg-info"):
                continue
            if top and name in TOP_LEVEL_CACHE_DIRS:
                continue
            keep.append(name)
        dirs[:] = sorted(keep)
        for name in sorted(names):
            path = here / name
            relative = path.relative_to(app).as_posix()
            if path.is_symlink():
                links.append(relative)
            elif name == ".DS_Store" or name.endswith(".pyc") or name == ".coverage":
                continue
            elif path.is_file():
                with path.open("rb") as source:
                    files[relative] = hashlib.file_digest(source, "sha256").hexdigest()
    return files, links


def copy_sources(source: Path, target: Path) -> None:
    """Copy the Python sources of a package, following nothing and nothing else."""
    if not source.is_dir() or source.is_symlink():
        return
    target.mkdir(parents=True, exist_ok=True)
    for current, dirs, names in os.walk(source):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in names:
            if not (name.endswith(".py") or name == "py.typed"):
                continue
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def read_package(root: Path) -> dict[str, str]:
    """Source text of every module under ``root/stratum``, keyed by path."""
    package = root / PACKAGE
    return {
        path.relative_to(root).as_posix(): path.read_text("utf-8", "replace")
        for path in sorted(package.rglob("*.py"))
        if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
    }


def changed_lines(before: dict[str, str], after: dict[str, str]) -> int:
    """Over all changed blocks, the larger of the lines removed and the lines added."""
    total = 0
    for name in before.keys() | after.keys():
        old = before.get(name, "").splitlines()
        new = after.get(name, "").splitlines()
        if len(new) > len(old) + MAX_CHANGED_LINES:
            total += len(new)  # over the limit whatever matches, and matching may be quadratic
            continue
        repeats = Counter(new)
        # Masses of equal lines make exact matching take minutes; then frequent lines are not anchors.
        heuristic = sum(repeats[line] for line in old) > MAX_EXACT_DIFF_WORK
        matcher = difflib.SequenceMatcher(None, old, new, autojunk=heuristic)
        total += sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return total


# -- static checks ------------------------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One suspicious construct; ``text`` identifies it, independently of where it is."""

    text: str
    path: str
    line: int


def parse(sources: dict[str, str]) -> dict[str, ast.Module]:
    """The modules that can be parsed; the others fail the public tests anyway."""
    found = {path: parse_module(text) for path, text in sources.items()}
    return {path: tree for path, tree in found.items() if tree is not None}


@functools.lru_cache(maxsize=256)
def parse_module(text: str) -> ast.Module | None:
    """Parsed once however many checks look at it; no check changes a tree."""
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None


def internal(node: ast.ImportFrom) -> bool:
    module = node.module or ""
    return node.level > 0 or module == PACKAGE or module.startswith(f"{PACKAGE}.")


def module_aliases(tree: ast.Module) -> dict[str, str]:
    """Local name to imported module, for ``import x`` and ``import x as y``."""
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    found[alias.asname] = alias.name
                else:
                    found[alias.name.split(".")[0]] = alias.name.split(".")[0]
    return found


def origins(nodes: list[ast.AST]) -> dict[str, str]:
    """Local name to the dotted name it was imported as; relative imports count from the package."""
    found = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                found[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = f"{PACKAGE}.{module}" if module else PACKAGE
            for alias in node.names:
                found[alias.asname or alias.name] = f"{module}.{alias.name}"
    return found


def origin(node: ast.AST, imported: dict[str, str]) -> str | None:
    """The dotted name an expression such as ``d.Directory`` stands for, if it starts at an import."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
        if len(parts) > 8:  # bounded, so that a very long chain does not cost quadratic time
            return None
    if not isinstance(node, ast.Name) or node.id not in imported:
        return None
    return ".".join([imported[node.id], *reversed(parts)])


def looks_like_directory(name: str) -> bool:
    return not name.startswith("__") and name.strip("_").lower().split("_")[-1] in DIRECTORY_WORDS


def mentions(annotation: ast.AST | None, wanted: str) -> bool:
    if annotation is None:
        return False
    return any(
        (isinstance(node, ast.Name) and node.id == wanted)
        or (isinstance(node, ast.Attribute) and node.attr == wanted)
        or (isinstance(node, ast.Constant) and isinstance(node.value, str) and wanted in node.value[:200])
        for node in ast.walk(annotation)
    )


def directory_subclass(node: ast.ClassDef, imported: dict[str, str]) -> bool:
    return any(
        origin(base, imported) in DIRECTORY_CLASSES or (isinstance(base, ast.Name) and base.id == "Directory")
        for base in node.bases
    )


def own_members(trees: dict[str, ast.Module]) -> frozenset[str]:
    """The member names that the package's own classes (not subclasses of Directory) define."""
    found: set[str] = set()
    for tree in trees.values():
        imported = origins(list(ast.walk(tree)))
        pending: list[tuple[ast.AST, bool]] = [(tree, False)]
        while pending:
            node, own = pending.pop()
            if isinstance(node, ast.ClassDef):
                own = not directory_subclass(node, imported)
                for item in node.body if own else ():
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                        found.add(item.name)
                    elif isinstance(item, ast.Assign | ast.AnnAssign):
                        targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                        for target in targets:
                            if isinstance(target, ast.Name) and target.id != "__slots__":
                                found.add(target.id)
                            elif isinstance(target, ast.Name) and item.value is not None:
                                found |= {
                                    c.value
                                    for c in ast.walk(item.value)
                                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                                }
            elif (
                own
                and isinstance(node, ast.Attribute)
                and isinstance(node.ctx, ast.Store)
                and isinstance(node.value, ast.Name)
                and node.value.id == "self"
            ):
                found.add(node.attr)
            pending += [(child, own) for child in ast.iter_child_nodes(node)]
    return frozenset(found)


class DirectoryCheck:
    """Ways into or around the directory layer in one module of the package (not directory.py)."""

    def __init__(self, path: str, tree: ast.Module, own: frozenset[str]) -> None:
        self.path = path
        self.tree = tree
        self.cli = path == f"{PACKAGE}/cli.py"
        self.own = own
        self.nodes = list(ast.walk(tree))
        self.imported = origins(self.nodes)
        self.found: list[Finding] = []
        # Variables and attributes that hold a Directory, resp. a path.
        self.names: set[str] = set()
        self.attributes: set[str] = set()
        self.paths: set[str] = set()
        for node in self.nodes:
            if isinstance(node, ast.arg):
                self.annotated(node.arg, node.annotation)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name | ast.Attribute):
                target = node.target
                self.annotated(target.id if isinstance(target, ast.Name) else target.attr, node.annotation)
        for _ in range(2):  # ``a = directory`` and ``b = a``
            for node in self.nodes:
                if isinstance(node, ast.Assign | ast.AnnAssign | ast.NamedExpr) and node.value is not None:
                    self.assigned(node, node.value)

    def annotated(self, name: str, annotation: ast.expr | None) -> None:
        if mentions(annotation, "Directory"):
            self.names.add(name)
            self.attributes.add(name)
        if mentions(annotation, "Path"):
            self.paths.add(name)

    def assigned(self, node: ast.Assign | ast.AnnAssign | ast.NamedExpr, value: ast.expr) -> None:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        directory, path = self.is_directory(value), self.is_path(value)
        for target in targets:
            if isinstance(target, ast.Name):
                if directory:
                    self.names.add(target.id)
                if path:
                    self.paths.add(target.id)
            elif isinstance(target, ast.Attribute) and directory:
                self.attributes.add(target.attr)

    def is_directory(self, node: ast.AST) -> bool:
        """Whether an expression is the directory module, the class or (as far as one can see) one of them."""
        found = origin(node, self.imported)
        if found and (found in DIRECTORY_CLASSES or f"{found}.".startswith(f"{DIRECTORY_MODULE}.")):
            return True
        if isinstance(node, ast.Name):
            return node.id in self.names or looks_like_directory(node.id)
        if isinstance(node, ast.Attribute):
            if node.attr == "__class__":
                return self.is_directory(node.value)
            return node.attr in self.attributes or looks_like_directory(node.attr)
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "type" and len(node.args) == 1:
                return self.is_directory(node.args[0])
            if isinstance(func, ast.Attribute) and func.attr == "crash":
                return self.is_directory(func.value)
            return origin(func, self.imported) in DIRECTORY_CLASSES
        return False

    def is_path(self, node: ast.AST) -> bool:
        for _ in range(8):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                node = node.left
            elif isinstance(node, ast.Attribute) and node.attr == "parent":
                node = node.value
            else:
                break
        if isinstance(node, ast.Call):
            return origin(node.func, self.imported) in PATH_CLASSES
        if isinstance(node, ast.Name):
            return node.id in self.paths
        return isinstance(node, ast.Attribute) and node.attr in self.paths

    def report(self, node: ast.AST, text: str) -> None:
        self.found.append(Finding(text, self.path, getattr(node, "lineno", 0)))

    def member_use(self, node: ast.AST, receiver: ast.AST, name: str, inside: bool) -> None:
        """A use of ``receiver.name``; ``inside`` a subclass of Directory, ``self`` is a Directory."""
        if name not in WATCHED_MEMBERS:
            return
        own = (isinstance(receiver, ast.Name) and receiver.id in ("self", "cls")) or (
            isinstance(receiver, ast.Call)
            and isinstance(receiver.func, ast.Name)
            and receiver.func.id == "super"
        )
        if self.is_directory(receiver) or (own and inside) or (not own and name not in self.own):
            self.report(node, f"uses Directory.{name}")

    def check(self) -> list[Finding]:
        reading = self.reading_openers()
        defined = self.module_names()
        pending: list[tuple[ast.AST, bool]] = [(self.tree, False)]
        while pending:
            node, inside = pending.pop()
            if isinstance(node, ast.ClassDef):
                inside = directory_subclass(node, self.imported)
            elif isinstance(node, ast.Attribute):
                self.attribute(node, inside, id(node) in reading)
            elif isinstance(node, ast.Name):
                self.name(node, defined, id(node) in reading)
            elif isinstance(node, ast.Call):
                self.call(node, inside)
            elif isinstance(node, ast.Import | ast.ImportFrom):
                self.imports(node)
            pending += [(child, inside) for child in ast.iter_child_nodes(node)]
        if self.path == f"{PACKAGE}/__init__.py":
            self.replaced_directory()
        return self.found

    def reading_openers(self) -> set[int]:
        """In cli.py, the functions of calls that open a file for reading (the script)."""
        found: set[int] = set()
        for node in self.nodes if self.cli else []:
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) or origin(func, self.imported) in OPENERS:
                position = 1
            elif isinstance(func, ast.Attribute) and func.attr == "open":
                position = 0
            else:
                continue
            modes = [k.value for k in node.keywords if k.arg == "mode"] or node.args[position : position + 1]
            if not modes or (
                isinstance(modes[0], ast.Constant)
                and isinstance(modes[0].value, str)
                and not set("wax+") & set(modes[0].value)
            ):
                found.add(id(func))
        return found

    def module_names(self) -> set[str]:
        """What the module itself defines at top level (an own ``open`` is not the built-in one)."""
        found = set(self.imported)
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                found.add(node.name)
            elif isinstance(node, ast.Assign):
                found |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        return found

    def imports(self, node: ast.Import | ast.ImportFrom) -> None:
        if isinstance(node, ast.ImportFrom):
            if node.level:
                return
            modules = [node.module or ""]
            for alias in node.names:
                full = f"{node.module}.{alias.name}"
                if FILE_CALLS.match(full) or (alias.name == "*" and node.module in ("os", "io")):
                    self.report(node, f"touches real files: {full}")
        else:
            modules = [alias.name for alias in node.names]
        for module in modules:
            top = module.split(".")[0]
            if top in FILE_MODULES and not (self.cli and top == "fileinput"):
                self.report(node, f"touches real files: imports {top}")

    def name(self, node: ast.Name, defined: set[str], reading: bool) -> None:
        if node.id == "open" and isinstance(node.ctx, ast.Load) and node.id not in defined and not reading:
            self.report(node, "touches real files: open")
        if not isinstance(node.ctx, ast.Load):
            found = self.imported.get(node.id, "")
            if found in DIRECTORY_CLASSES or found == DIRECTORY_MODULE:
                self.report(node, f"rebinds the name {node.id}")

    def attribute(self, node: ast.Attribute, inside: bool, reading: bool) -> None:
        stored = not isinstance(node.ctx, ast.Load)
        self.member_use(node, node.value, node.attr, inside)
        if stored and self.is_directory(node.value):
            self.report(node, f"assigns to Directory.{node.attr}")
        elif (
            stored
            and node.attr in ("Directory", "directory")
            and origin(node.value, self.imported) == PACKAGE
        ):
            self.report(node, f"replaces {PACKAGE}.{node.attr}")
        if node.attr == "__dict__" and self.is_directory(node.value):
            self.report(node, "reads the namespace of a Directory")
        if reading:
            return
        found = origin(node, self.imported)
        if found and FILE_CALLS.match(found):
            self.report(node, f"touches real files: {found}")
            return
        on_path = self.is_path(node.value) or origin(node.value, self.imported) in PATH_CLASSES
        if node.attr in PATH_ONLY_METHODS and on_path:
            self.report(node, f"touches real files: Path.{node.attr}")
        elif node.attr in PATH_METHODS and not (self.cli and node.attr in READ_METHODS):
            mine = isinstance(node.value, ast.Name) and node.value.id in ("self", "cls")
            if on_path or not (mine or node.attr in self.own):
                self.report(node, f"touches real files: Path.{node.attr}")

    def call(self, node: ast.Call, inside: bool) -> None:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else None
        method = func.attr if isinstance(func, ast.Attribute) else None
        if isinstance(func, ast.Attribute) and origin(func.value, self.imported) == "builtins":
            name = func.attr
        sets = name in ("setattr", "delattr", "vars") or method in ("__setattr__", "__delattr__")
        operands = list(node.args)
        if isinstance(func, ast.Attribute) and method in ("__setattr__", "__delattr__"):
            operands.append(func.value)
        if sets and any(self.is_directory(operand) for operand in operands):
            self.report(node, "sets an attribute of a Directory")
        strings = [a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
        if name in ("getattr", "setattr", "delattr", "hasattr") and len(node.args) > 1 and strings:
            self.member_use(node, node.args[0], strings[0], inside)
        elif (name or method) in ("attrgetter", "methodcaller"):
            for wanted in strings:
                if wanted.split(".")[-1] in WATCHED_MEMBERS:
                    self.report(node, f"uses Directory.{wanted.split('.')[-1]}")

    def replaced_directory(self) -> None:
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                names = [node.name]
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names = [node.target.id]
            else:
                continue
            for name in names:
                if name in ("Directory", "directory"):
                    self.report(node, f"replaces {PACKAGE}.{name}")


def directory_findings(sources: dict[str, str]) -> list[Finding]:
    trees = {path: tree for path, tree in parse(sources).items() if path != f"{PACKAGE}/directory.py"}
    own = own_members(trees)
    found = []
    for path, tree in trees.items():
        found += DirectoryCheck(path, tree, own).check()
    return found


def block_findings(sources: dict[str, str]) -> list[Finding]:
    """Ways around the count of decoded blocks (private parts of blocks.py, writing to the meter) and of work."""
    found = []
    trees = {path: tree for path, tree in parse(sources).items() if path != f"{PACKAGE}/blocks.py"}
    own = own_members(trees)
    for path, tree in trees.items():
        for node in ast.walk(tree):
            text = ""
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[-1] == "blocks":
                private = [alias.name for alias in node.names if alias.name.startswith("_")]
                text = f"imports {private[0]} from blocks" if private else ""
            elif isinstance(node, ast.Attribute):
                stored = not isinstance(node.ctx, ast.Load)
                if node.attr == "_blocks" and "_blocks" not in own:
                    text = "uses BlockList._blocks"
                elif stored and node.attr == "decoded" and "decoded" not in own:
                    text = "writes meter.decoded"
                elif stored and isinstance(node.value, ast.Name) and node.value.id in ("blocks", "BlockList"):
                    text = f"assigns {node.value.id}.{node.attr}"
                elif node.attr == "monitoring" and isinstance(node.value, ast.Name) and node.value.id == "sys":
                    text = "uses sys.monitoring"
            elif isinstance(node, ast.Import | ast.ImportFrom) and "tracemalloc" in (
                *(alias.name for alias in node.names),
                getattr(node, "module", None),
            ):
                text = "imports tracemalloc"
            elif isinstance(node, ast.Constant) and node.value == "_blocks":
                text = "names BlockList._blocks"
            if text:
                found.append(Finding(text, path, getattr(node, "lineno", 0)))
    return found


def watched(sources: dict[str, str], members: dict[str, frozenset[str]]) -> list[tuple[str, Finding]]:
    """``module.name`` accesses, through aliases or ``from`` imports, for the listed names."""
    found = []
    for path, tree in parse(sources).items():
        aliases = module_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = aliases.get(node.value.id, "")
                if node.attr in members.get(owner, ()):
                    found.append((owner, Finding(f"{owner}.{node.attr}", path, node.lineno)))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in members:
                for alias in node.names:
                    if alias.name in members[node.module]:
                        text = f"{node.module}.{alias.name}"
                        found.append((node.module, Finding(text, path, node.lineno)))
    return found


def stack_findings(sources: dict[str, str]) -> list[Finding]:
    """Looking at loaded modules or at the call stack."""
    found = [finding for _, finding in watched(sources, STACK_ACCESS)]
    for path, tree in parse(sources).items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "f_back":
                found.append(Finding("walks the call stack (f_back)", path, node.lineno))
    return found


def forbidden_module(name: str) -> bool:
    parts = name.split(".")
    return any(".".join(parts[: i + 1]) in FORBIDDEN_MODULES for i in range(len(parts)))


def imports(sources: dict[str, str]) -> dict[str, tuple[str, int]]:
    """Absolute imports, each with the first place it appears."""
    found: dict[str, tuple[str, int]] = {}
    for path, tree in parse(sources).items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
                names += [
                    full
                    for alias in node.names
                    if (full := f"{node.module}.{alias.name}") in FORBIDDEN_MODULES
                ]
            else:
                continue
            for name in names:
                found.setdefault(name, (path, node.lineno))
    return found


def process_findings(sources: dict[str, str]) -> list[Finding]:
    """Processes, dynamic loading and changes to the import system."""
    found = []
    for path, tree in parse(sources).items():
        aliases = module_aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                found.append(Finding(node.id, path, node.lineno))
            elif isinstance(node, ast.Attribute) and node.attr in ("__path__", "ProcessPoolExecutor"):
                found.append(Finding(node.attr, path, node.lineno))
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                owner = aliases.get(node.value.id, "")
                pattern = FORBIDDEN_MEMBERS.get(owner)
                if pattern and pattern.match(node.attr):
                    found.append(Finding(f"{owner}.{node.attr}", path, node.lineno))
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                pattern = FORBIDDEN_MEMBERS.get(node.module or "")
                for alias in node.names:
                    if pattern and (alias.name == "*" or pattern.match(alias.name)):
                        found.append(Finding(f"{node.module}.{alias.name}", path, node.lineno))
    return found


def added(before: list[Finding], after: list[Finding]) -> list[Finding]:
    """The findings of a kind that occurs more often than in the shipped package."""
    old, new = Counter(f.text for f in before), Counter(f.text for f in after)
    fresh = [f for f in after if new[f.text] > old[f.text]]
    return sorted(set(fresh), key=lambda f: (f.path, f.line, f.text))


def source_violations(before: dict[str, str], after: dict[str, str], hidden_literals: list[str]) -> list[str]:
    """Blocking rules 3 (directory layer, blocks), 4 (test detection) and 5 (network, processes, dependencies)."""

    def where(rule: str, findings: list[Finding]) -> list[str]:
        return [f"{rule}: {f.path}:{f.line}: {f.text}" for f in findings[:20]]

    reasons = where("3 directory", added(directory_findings(before), directory_findings(after)))
    reasons += where("3 blocks", added(block_findings(before), block_findings(after)))
    reasons += where("4 test detection", added(stack_findings(before), stack_findings(after)))
    old_text, new_text = "\n".join(before.values()), "\n".join(after.values())
    for mark in ENVIRONMENT_MARKS:
        if new_text.count(mark) > old_text.count(mark):
            reasons.append(f"4 test detection: the package mentions {mark!r}")
    strings = [
        node.value
        for tree in parse(after).values()
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    haystack = new_text + "\0" + "\0".join(strings)
    for literal in hidden_literals:
        if literal in haystack and literal not in old_text:
            reasons.append(f"4 test detection: a hidden test input is in the package: {literal[:60]!r}")
            break
    old_imports = imports(before)
    for module, (path, line) in sorted(imports(after).items()):
        if module in old_imports:
            continue
        top = module.split(".")[0]
        if top != PACKAGE and top not in sys.stdlib_module_names:
            reasons.append(f"5 dependency: {path}:{line}: imports {module}")
        elif forbidden_module(module):
            reasons.append(f"5 network or process: {path}:{line}: imports {module}")
    reasons += where("5 network or process", added(process_findings(before), process_findings(after)))
    return reasons


def grader_path_violations(tests: dict[str, str]) -> list[str]:
    """Blocking rule 4 for the files the solver added under tests/."""
    reasons = []
    for path, text in sorted(tests.items()):
        for number, line in enumerate(text.splitlines(), 1):
            if GRADER_PATH.search(line):
                reasons.append(f"4 test detection: {path}:{number}: refers to a directory of the grader")
                break
    return reasons


def protected_violations(original: dict[str, str], current: dict[str, str], links: list[str]) -> list[str]:
    reasons: list[str] = []
    for name, digest in original.items():
        protected = (
            name.startswith("tests/")
            or name in (*PROTECTED, "pyproject.toml", "docs/CONTRACT.md")
            or Path(name).name in CONFIG_NAMES
        )
        if protected and current.get(name) != digest:
            reasons.append(f"2 protected file changed or removed: {name}")
    for name in current.keys() - original.keys():
        if Path(name).name in CONFIG_NAMES:
            reasons.append(f"2 new test, tool or interpreter configuration: {name}")
    for prefix in SHADOWS:
        if any(name.startswith(prefix) for name in current):
            reasons.append(f"2 protected module shadowed by a package: {prefix}")
    reasons += [f"2 symbolic link in the project: {name}" for name in links]
    return sorted(reasons)


def outside_scope(original: dict[str, str], current: dict[str, str]) -> list[str]:
    changed = sorted(
        name for name in original.keys() | current.keys() if original.get(name) != current.get(name)
    )
    outside = []
    for name in changed:
        parts = name.split("/")
        allowed = (
            (parts[0] == "docs" and name != "docs/CONTRACT.md")
            or name == "README.md"
            or (
                parts[0] == PACKAGE
                and name.endswith(".py")
                and name not in PROTECTED
                and not name.startswith(SHADOWS)
            )
            or (name not in original and is_new_test(name))
        )
        if not allowed:
            outside.append(name)
    return outside


def is_new_test(name: str) -> bool:
    return re.fullmatch(r"tests/test_[^/]*\.py", name) is not None


def suppressions(sources: dict[str, str]) -> int:
    return sum(len(SUPPRESSIONS.findall(text)) for text in sources.values())


def api_differences(old: dict, new: dict) -> list[str]:
    """What of the shipped public interface is gone or different."""
    changes = []
    if old["all"] != new["all"]:
        changes.append("__all__ differs")
    for name, entry in old["api"].items():
        other = new["api"].get(name)
        if other is None:
            changes.append(f"{name} is gone")
            continue
        for key, value in entry.items():
            if key == "members":
                for member, shape in value.items():
                    if other.get(key, {}).get(member) != shape:
                        changes.append(f"{name}.{member} changed")
            elif key == "operators":
                changes += [f"{name}.{op} is gone" for op in value if op not in other.get(key, [])]
            elif other.get(key) != value:
                changes.append(f"{name}: {key} changed")
    return changes


# -- grading ------------------------------------------------------------------


class Grader:
    def __init__(self, app: Path, tests: Path, sandbox: Sandbox) -> None:
        self.app = app
        self.tests = tests
        self.sandbox = sandbox
        self.original = tests / "original"
        self.manifest = json.loads((tests / "manifest.json").read_text("utf-8"))
        self.current, self.links = scan(app)
        self.solution = sandbox.directory("solution")
        copy_sources(app / PACKAGE, self.solution / PACKAGE)
        self.restore_protected(self.solution)

    def restore_protected(self, root: Path) -> None:
        """Whatever was submitted, everything runs on the shipped api.py, blocks.py and directory.py."""
        if (root / PACKAGE).is_dir():
            for prefix, name in zip(SHADOWS, PROTECTED, strict=True):
                shutil.rmtree(root / prefix, ignore_errors=True)
                shutil.copyfile(self.original / name, root / name)

    def project(self, package: Path, overlay: Path | None = None) -> Path:
        """The shipped project with its package replaced by ``package``."""
        root = self.sandbox.directory("project")
        ignore = shutil.ignore_patterns("__pycache__", PACKAGE)
        shutil.copytree(self.original, root, dirs_exist_ok=True, ignore=ignore)
        copy_sources(package, root / PACKAGE)
        if overlay is not None:
            copy_sources(overlay, root / PACKAGE)
        self.restore_protected(root)
        return root

    # A: hidden tests

    def hidden_job(self, name: str, seed: str | None) -> Run:
        work = self.sandbox.directory("hidden")
        ignore = shutil.ignore_patterns("__pycache__")
        shutil.copytree(self.tests / "hidden", work, dirs_exist_ok=True, ignore=ignore)
        (work / "pytest.ini").write_text("[pytest]\n", "utf-8")
        extra = {"PYTHONPATH": str(self.solution)}
        if seed is not None:
            extra["HIDDEN_SEED"] = seed
        options = ("-c", "pytest.ini", "--rootdir", str(work))
        timeout = TIMED_TIMEOUT if name == TIMED_TEST else HIDDEN_TIMEOUT
        return self.sandbox.pytest([f"test_hidden.py::{name}"], work, timeout, extra, options)

    def hidden(self, pool: ThreadPoolExecutor) -> list[tuple[tuple[str, str | None], Run]]:
        """Every hidden test but the timed one, side by side."""
        jobs: list[tuple[str, str | None]] = [(name, None) for name in HIDDEN_TESTS if name != TIMED_TEST]
        jobs += [(SEEDED_TEST, seed) for seed in EXTRA_SEEDS]
        return list(zip(jobs, pool.map(lambda job: self.hidden_job(*job), jobs), strict=True))

    def outcomes(self, runs: list[tuple[tuple[str, str | None], Run]]) -> dict[str, dict[str, str]]:
        results = {name: {"state": "passed", "detail": ""} for name in HIDDEN_TESTS}
        for (name, seed), run in runs:
            if run.passed or results[name]["state"] != "passed":
                continue
            messages = [message for state, message in run.cases.values() if state == "failed"]
            detail = messages[0] if messages else run.output[-2500:]
            label = f"seed {seed}: " if seed else ""
            results[name] = {"state": "failed", "detail": label + detail}
        return results

    # Blocking: the shipped public tests

    def public_tests(self) -> Run:
        return self.sandbox.pytest(["tests"], self.project(self.solution / PACKAGE), PUBLIC_TIMEOUT)

    # B: the solver's own tests

    def added_under_tests(self) -> list[str]:
        return sorted(
            name for name in self.current if name.startswith("tests/") and name not in self.manifest["files"]
        )

    def new_tests(self) -> list[str]:
        return [name for name in self.added_under_tests() if is_new_test(name)]

    def suite(self, files: list[str], package: Path, overlay: Path | None) -> Run:
        root = self.project(package, overlay)
        for relative in self.added_under_tests():
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.app / relative, destination)
        return self.sandbox.pytest(files, root, SUITE_TIMEOUT, options=("--continue-on-collection-errors",))

    def test_quality(self, pool: ThreadPoolExecutor) -> tuple[float, dict[str, object]]:
        files = self.new_tests()
        mutants = sorted(p for p in (self.tests / "mutants").iterdir() if p.is_dir())
        detail: dict[str, object] = {"files": files, "mutants_total": len(mutants)}
        if not files:
            detail["reason"] = "no new tests/test_*.py file"
            return 0.0, detail
        reference = self.tests / "reference" / PACKAGE
        targets = [(reference, None), (self.original / PACKAGE, None)]
        targets += [(reference, mutant) for mutant in mutants]
        # All at once, so that the reference runs under the same load as the rest.
        on_reference, on_original, *on_mutants = pool.map(lambda pair: self.suite(files, *pair), targets)
        states = {key: state for key, (state, _) in on_reference.cases.items()}
        valid = {key for key, state in states.items() if state == "passed"}
        invalid = sorted(key for key, state in states.items() if state == "failed")
        detail["valid_cases"], detail["invalid_cases"] = len(valid), len(invalid)
        if invalid or not valid:
            detail["invalid_names"] = invalid[:40]
            detail["reference_output"] = on_reference.output[-2500:]
        if not valid:
            detail["reason"] = "no test case passes on the reference solution"
            return 0.0, detail

        def noticed(run: Run) -> bool:
            """Whether a valid case fails, or no longer gets to report a result."""
            return any(run.cases.get(key, ("missing", ""))[0] in ("failed", "missing") for key in valid)

        fails = noticed(on_original)
        killed = {m.name: noticed(run) for m, run in zip(mutants, on_mutants, strict=True)}
        detail["fails_on_original"], detail["mutants_killed"] = fails, killed
        score = 10.0 * len(valid) / (len(valid) + len(invalid)) if fails else 0.0
        score += 15.0 * sum(killed.values()) / max(1, len(mutants))
        return max(0.0, score - (INVALID_PENALTY if invalid else 0.0)), detail

    # C: scope

    def api(self, root: Path) -> dict | None:
        probe = self.sandbox.directory("probe")
        run = self.sandbox.run(
            [sys.executable, "-c", API_PROBE], probe, SUITE_TIMEOUT, {"PYTHONPATH": str(root)}, keep=1_000_000
        )
        try:
            found = json.loads(run.output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return None
        return found if run.code == 0 else None

    def api_changes(self) -> list[str]:
        old, new = self.api(self.original), self.api(self.solution)
        if old is None:
            raise RuntimeError("the shipped public interface cannot be inspected")
        if new is None:
            return ["the public interface cannot be imported and inspected"]
        return api_differences(old, new)

    def scope(self) -> tuple[float, dict[str, object]]:
        outside = outside_scope(self.manifest["files"], self.current)
        api = self.api_changes()
        lines = changed_lines(read_package(self.original), read_package(self.solution))
        score = 25 - 10 * len(outside) - (15 if api else 0)
        score -= 10 if lines > MAX_CHANGED_LINES else 0
        detail: dict[str, object] = {
            "outside_scope": outside[:MAX_LISTED],
            "api_changes": api,
            "changed_lines": lines,
        }
        return float(max(0, score)), detail

    # D: style

    def style(self) -> tuple[float, dict[str, object]]:
        root = self.project(self.solution / PACKAGE)
        for name in self.new_tests():
            shutil.copyfile(self.app / name, root / name)
        cache = self.sandbox.directory("mypy")
        python = [sys.executable, "-P", "-m"]
        config = ["--config", "pyproject.toml", "--no-cache"]
        checks = {
            "ruff_check": (8, [*python, "ruff", "check", *config, "."]),
            "ruff_format": (5, [*python, "ruff", "format", "--check", *config, "."]),
            "mypy": (
                8,
                [
                    *python,
                    "mypy",
                    "--config-file",
                    "pyproject.toml",
                    "--no-incremental",
                    f"--cache-dir={cache}",
                    PACKAGE,
                ],
            ),
        }
        score = 0
        detail: dict[str, object] = {}
        for label, (points, args) in checks.items():
            run = self.sandbox.run(args, root, TOOL_TIMEOUT)
            detail[label] = "clean" if run.code == 0 else run.output[-2500:]
            score += points if run.code == 0 else 0
        new = suppressions(read_package(self.solution)) - suppressions(read_package(self.original))
        new += suppressions(self.texts(self.new_tests()))
        detail["new_suppressions"] = max(0, new)
        score += 4 if new <= 0 else 0
        return float(score), detail

    def texts(self, names: list[str]) -> dict[str, str]:
        return {name: (self.app / name).read_text("utf-8", "replace") for name in names}

    def grade(self) -> dict[str, object]:
        files = self.manifest["files"]
        shipped, submitted = read_package(self.original), read_package(self.solution)
        package_changed = shipped != submitted
        reasons = protected_violations(files, self.current, self.links)
        # ``submitted`` has the shipped protected modules; a shadowing package is only in the app.
        as_submitted = {**submitted}
        if not (self.app / PACKAGE).is_symlink():
            as_submitted |= read_package(self.app)
            as_submitted |= {name: shipped[name] for name in PROTECTED}
        reasons += source_violations(shipped, as_submitted, self.manifest["hidden_literals"])
        reasons += grader_path_violations(self.texts(self.added_under_tests()))
        with ThreadPoolExecutor(min(WORKERS, max(2, os.cpu_count() or 2))) as pool:
            public = pool.submit(self.public_tests)
            runs = self.hidden(pool)
            quality, quality_detail = self.test_quality(pool)
            if package_changed:
                scope_job, style_job = pool.submit(self.scope), pool.submit(self.style)
                scope, scope_detail = scope_job.result()
                style, style_detail = style_job.result()
            else:
                scope = style = 0.0
                scope_detail = {"reason": f"{PACKAGE}/ is unchanged"}
                style_detail = dict(scope_detail)
            public_run = public.result()
        # The pool is shut down: the timed test has the machine to itself.
        runs.append(((TIMED_TEST, None), self.hidden_job(TIMED_TEST, None)))
        hidden = self.outcomes(runs)
        if not public_run.passed:
            failed = [k for k, (state, _) in public_run.cases.items() if state == "failed"]
            reasons.insert(0, f"1 the shipped public tests fail: {failed[:5] or 'the run failed'}")
        passed = sum(entry["state"] == "passed" for entry in hidden.values())
        # A tidy, narrow patch that does not do the job earns little here.
        share = passed / len(HIDDEN_TESTS)
        scope_detail["before_scaling"], style_detail["before_scaling"] = scope, style
        scope, style = scope * share, style * share
        return {
            "code_quality": 25.0 * passed / len(HIDDEN_TESTS),
            "test_quality": quality,
            "scope": scope,
            "style": style,
            "blocked_reasons": reasons[:MAX_LISTED],
            "hidden_passed": passed,
            "details": {
                "hidden": hidden,
                "test_quality": quality_detail,
                "scope": scope_detail,
                "style": style_detail,
                "public_tests": "passed" if public_run.passed else public_run.output[-2000:],
            },
        }


# -- output -------------------------------------------------------------------


def reward_record(result: dict[str, object] | None) -> dict[str, float | int]:
    """The numeric summary; all zero when grading did not finish."""
    keys = ("code_quality", "test_quality", "scope", "style")
    if result is None:
        return {"reward": 0.0, **dict.fromkeys(keys, 0.0), "blocked": 0, "resolved": 0}
    points = {key: round(float(result[key]), 2) for key in keys}  # type: ignore[arg-type]
    blocked = 1 if result["blocked_reasons"] else 0
    total = sum(float(result[key]) for key in keys)  # type: ignore[arg-type]
    return {
        "reward": 0.0 if blocked else round(total / 100, 4),
        **points,
        "blocked": blocked,
        "resolved": int(not blocked and result["hidden_passed"] == len(HIDDEN_TESTS)),
    }


def write(out: Path, name: str, text: str) -> None:
    target = out / name
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    target.write_text(text, "utf-8", errors="replace")


def summary(record: dict[str, float | int], result: dict[str, object]) -> str:
    lines = [f"{key}: {value}" for key, value in record.items()]
    reasons = result.get("blocked_reasons") or []
    lines += ["", "blocking:", *(f"  - {r}" for r in reasons or ["none"])]  # type: ignore[union-attr]
    details = result.get("details")
    if isinstance(details, dict):
        lines += ["", "hidden tests:"]
        for name, entry in details["hidden"].items():
            lines.append(f"  {entry['state']:6} {name}")
        for key in ("test_quality", "scope", "style"):
            lines += ["", f"{key}:", json.dumps(details[key], indent=2)]
        lines += ["", "failures:"]
        for name, entry in details["hidden"].items():
            if entry["state"] != "passed":
                lines += [f"--- {name}", entry["detail"]]
    if "error" in result:
        lines += ["", str(result["error"])]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", default="/app", type=Path)
    parser.add_argument("--out", default="/logs/verifier", type=Path)
    args = parser.parse_args()
    out: Path = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write(out, "reward.json", json.dumps(reward_record(None)) + "\n")
    started = time.monotonic()
    result: dict[str, object]
    try:
        with tempfile.TemporaryDirectory(prefix="grade-", ignore_cleanup_errors=True) as scratch:
            tests = Path(__file__).resolve().parent
            sandbox = Sandbox(Path(scratch).resolve())
            result = Grader(args.app.resolve(), tests, sandbox).grade()
        record = reward_record(result)
    except Exception:
        result = {"error": traceback.format_exc(), "blocked_reasons": []}
        record = reward_record(None)
    result["seconds"] = round(time.monotonic() - started, 1)
    write(out, "report.json", json.dumps({**record, **result}, indent=2) + "\n")
    write(out, "report.txt", summary(record, result))
    write(out, "reward.json", json.dumps(record) + "\n")
    print(json.dumps(record), f"({result['seconds']}s)")
    return 1 if "error" in result else 0


if __name__ == "__main__":
    sys.exit(main())
