"""``python -m stratum run FILE``: run a script of index calls and print what they return.

One command per line; lines starting with ``#`` and text after a command starting with ``#`` are comments.
The first command may be a schema as a JSON object, e.g. ``{"title": "text", "year": "number"}`` or
``{"title": {"type": "text", "stopwords": ["the"], "synonyms": {"tv": ["television"]}, "gap": 1,
"copy_to": ["all"]}, "all": "text"}``.

    put KEY JSON                      flush             search term FIELD "TEXT"
    number KEY FIELD N|none           commit            search phrase FIELD "TEXT" [SLOP]
    delete KEY                        reopen            count
    get KEY                           facet FIELD
    merge begin NAME | merge run NAME | merge finish NAME
    reads                             blocks decoded since the last `reads` or the start of the script
"""

from __future__ import annotations

import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .api import Bool, Keyword, Number, Phrase, Query, Schema, StratumError, Term, Text
from .blocks import meter
from .directory import Directory
from .index import Index
from .merge import Merge

USAGE = "usage: python -m stratum run FILE"

DEFAULT_SCHEMA: Schema = {"title": Text(), "body": Text(), "tag": Keyword(), "year": Number()}


class ScriptError(Exception):
    """A line of the script cannot be understood."""


def parse_schema(line: str) -> Schema:
    schema: dict[str, Text | Keyword | Number] = {}
    try:
        for name, spec in json.loads(line).items():
            options: dict[str, Any] = {"type": spec} if isinstance(spec, str) else dict(spec)
            kind = options.pop("type")
            if "copy_to" in options:
                options["copy_to"] = tuple(options["copy_to"])
            if "stopwords" in options:
                options["stopwords"] = frozenset(options["stopwords"])
            if "synonyms" in options:
                options["synonyms"] = {k: tuple(v) for k, v in options["synonyms"].items()}
            schema[name] = {"text": Text, "keyword": Keyword, "number": Number}[kind](**options)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ScriptError(f"bad schema: {error}") from error
    return schema


class Session:
    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self.directory = Directory()
        self.index = Index.create(self.directory, schema)
        self.merges: dict[str, Merge] = {}
        self.decoded_before = meter.decoded

    def run(self, line: str) -> str:
        command, _, rest = line.partition(" ")
        if command == "put":
            return self._put(rest.strip())
        words = shlex.split(rest, comments=True)
        match command, words:
            case "number", [key, field, text]:
                number = None if text == "none" else int(text)
                return "ok" if self.index.set_number(key, field, number) else "no such key"
            case "delete", [key]:
                return "ok" if self.index.delete(key) else "no such key"
            case "flush", []:
                self.index.flush()
                segments = self.index.segments()
                return " ".join(f"{s.name}:{s.live}/{s.docs}" for s in segments) or "(no segments)"
            case "commit", []:
                return f"generation {self.index.commit()}"
            case "reopen", []:
                self.directory = self.directory.crash()
                self.index = Index.open(self.directory, self.schema)
                self.merges = {}
                return "ok"
            case "merge", [step, name]:
                return self._merge(step, name)
            case "search", ["term", field, text]:
                return self._search(Term(field, text))
            case "search", ["phrase", field, text, *slop] if len(slop) <= 1:
                return self._search(Phrase(field, text, int(slop[0]) if slop else 0))
            case "reads", []:
                decoded = meter.decoded - self.decoded_before
                self.decoded_before = meter.decoded
                return str(decoded)
            case "count", []:
                return str(self.index.searcher().count(Bool()))
            case "get", [key]:
                return json.dumps(self.index.searcher().get(key), sort_keys=True)
            case "facet", [field]:
                found = self.index.searcher().facet(field)
                return json.dumps(found, sort_keys=True)
        raise ScriptError(f"cannot read: {line}")

    def _put(self, rest: str) -> str:
        key, _, text = rest.partition(" ")
        text = text.strip()
        fields, end = json.JSONDecoder().raw_decode(text)
        tail = text[end:].strip()
        if not isinstance(fields, dict) or (tail and not tail.startswith("#")):
            raise ScriptError("put takes a key and a JSON object")
        self.index.put(key, fields)
        return "ok"

    def _merge(self, step: str, name: str) -> str:
        if step == "begin":
            busy = {n for merge in self.merges.values() if merge.open for n in merge.names}
            names = [s.name for s in self.index.segments() if s.name not in busy]
            self.merges[name] = self.index.begin_merge(names)
            return " ".join(names)
        merge = self.merges.get(name)
        if merge is None or step not in ("run", "finish"):
            raise ScriptError(f"no merge {name!r} or no step {step!r}")
        if step == "run":
            merge.run()
        else:
            self.index.finish_merge(merge)
        return "ok"

    def _search(self, query: Query) -> str:
        hits = self.index.searcher().search(query)
        return " ".join(f"{hit.key}:{hit.score:.6f}" for hit in hits) or "(none)"


def run_script(lines: Sequence[str]) -> int:
    session: Session | None = None
    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if session is None:
                if line.startswith("{"):
                    session = Session(parse_schema(line))
                    continue
                session = Session(DEFAULT_SCHEMA)
            print(session.run(line))
        except StratumError as error:
            print(f"{type(error).__name__}: {error}")
        except (ScriptError, ValueError) as error:
            print(f"line {number}: {error}", file=sys.stderr)
            return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else list(argv)
    if len(arguments) != 2 or arguments[0] != "run":
        print(USAGE, file=sys.stderr)
        return 2
    try:
        lines = Path(arguments[1]).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        print(error, file=sys.stderr)
        return 2
    return run_script(lines)
