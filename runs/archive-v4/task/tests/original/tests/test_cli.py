"""The script runner."""

import subprocess
import sys
from pathlib import Path

import pytest

from stratum.cli import main

SCRIPT = """\
# two documents and a merge
put a {"title": "green tea", "tag": "drink", "year": 1}
put b {"title": "black tea", "tag": "drink"}
flush
merge begin m
merge run m
merge finish m
delete b
commit
put c {"title": "tea"}
reopen
count
search term title "tea"
search phrase title "green tea"
facet tag
get a
get c
number a year none
get a
"""


def test_a_script_prints_one_line_per_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "script"
    path.write_text(SCRIPT, encoding="utf-8")
    assert main(["run", str(path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["ok", "ok"]
    assert lines[10] == "1"
    assert lines[11].startswith("a:")
    assert lines[13:] == [
        '{"drink": 1}',
        '{"tag": ["drink"], "title": ["green tea"], "year": 1}',
        "null",
        "ok",
        '{"tag": ["drink"], "title": ["green tea"]}',
    ]


def test_the_module_runs_with_its_own_schema(tmp_path: Path) -> None:
    path = tmp_path / "script"
    path.write_text(
        '{"name": {"type": "text", "stopwords": ["the"]}}\nput a {"name": "The End"}\n'
        'search term name "end"\nput b {"title": "x"}\n',
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, "-B", "-m", "stratum", "run", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).parents[1],
    )
    assert done.returncode == 0
    assert done.stdout.splitlines()[-1] == "DocumentError: unknown field: 'title'"
    assert done.stdout.splitlines()[1].startswith("a:")


def test_an_unreadable_line_stops_the_script(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "script"
    path.write_text("frobnicate\n", encoding="utf-8")
    assert main(["run", str(path)]) == 2
    assert "line 1" in capsys.readouterr().err
