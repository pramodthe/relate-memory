"""The database layer: paths, closing, threads, and the quote check."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
import relate

from relate_memory import MemoryConfig
from relate_memory.graph import Database
from relate_memory.ingestion.extractor import supported_by


def test_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert MemoryConfig(":memory:").database_path == ":memory:"
    assert MemoryConfig("m.rl").database_path == str(tmp_path.resolve() / "m.rl")
    assert MemoryConfig("~/m.rl").database_path == str(Path.home() / "m.rl")


def test_close_twice_and_use_after_close() -> None:
    db = Database(MemoryConfig(":memory:"))
    db.close()
    db.close()  # no error
    with pytest.raises(relate.Error, match="closed"):
        db.run("RETURN 1 AS x")


def test_usable_from_any_thread() -> None:
    db = Database(MemoryConfig(":memory:"))
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(db.run("RETURN $i AS i", i=i)[0]["i"]))
               for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == list(range(8))
    db.close()


def test_exit_without_close_is_clean(tmp_path) -> None:
    # A program that forgets close() must not crash while Python shuts down.
    script = f"""
from relate_memory import MemoryConfig
from relate_memory.graph import Database
db = Database(MemoryConfig({str(tmp_path / "x.rl")!r}))
db.run("CREATE (:X)")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    assert "panicked" not in done.stderr and "Exception ignored" not in done.stderr


@pytest.mark.parametrize("quote, ok", [
    ("I hate apples", True), ("i hate   apples", True), ("my sister Anna", True),
    ("Anna's favourite hotel", True), ("I love apples", False), ("hate apple", False), ("", False), (None, False),
])
def test_quote_check(quote, ok) -> None:
    message = "Honestly, I HATE apples! My sister Anna’s favourite hotel is the Granvia."
    assert supported_by(quote, message) is ok
