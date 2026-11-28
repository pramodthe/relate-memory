"""The connection to the memory graph: an embedded Relate database in one file.

Relate runs inside this Python process (no server, no password); the whole
graph lives in one file, `memory.rl` by default. The rest of the code calls
`db.run(query, **params)` and gets back a list of dicts.

    db = Database(Settings.from_env())
    rows = db.run("MATCH (u:User {id: $user_id}) RETURN u.id AS id", user_id="alice")
    db.close()

Two Relate rules shape this class:
- A connection may only be used on the thread that opened it, but Streamlit
  and the evaluations call memory from many threads.
- Only one connection may write to a file at a time, even within one process.
So one worker thread owns the only connection, and every query is handed to
it and waited for. Queries therefore run one at a time; LLM calls, which take
most of the time, still run in parallel.
"""

from __future__ import annotations

import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import relate

from relate_memory.config import Settings


class Database:
    """The one connection to the memory graph file, usable from any thread.

    Attributes:
        path: The database file, e.g. Path(".../memory.rl"), or ":memory:"
            for a database that only lives until it is closed.
    """

    def __init__(self, settings: Settings) -> None:
        """Open (or create) the database file.

        Args:
            settings: Where the file is (`settings.database_path`).

        Raises:
            relate.OperationalError: If the file is already open for writing
                ("storage locked"), by another program or by another Database
                in this process, e.g. the app while an evaluation uses it.
        """
        self.path = settings.database_path
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._closed = False
        self._close_lock = threading.Lock()
        # One worker thread owns the connection (see the module docstring).
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="relate")
        try:
            self._conn = self._worker.submit(relate.connect, str(self.path)).result()
        except Exception:
            self._worker.shutdown()
            raise
        # Close at exit even if the program never calls close(). Ordinary atexit
        # hooks run too late: the worker thread that must close the connection is
        # already gone, and Relate then fails while Python shuts down. Hooks
        # registered here run first (concurrent.futures uses the same one).
        threading._register_atexit(_close_at_exit, weakref.ref(self))

    def run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        """Run one Cypher statement and return its rows.

        Each statement commits on its own (auto-commit). Values come back as
        plain Python: strings, numbers, lists, dicts and `datetime`s.

        Args:
            query: The Cypher statement, with `$name` placeholders for values.
            **params: The values for the placeholders, e.g. user_id="alice".
                Every placeholder needs one; a missing value fails the query.

        Returns:
            One dict per row, keyed by the RETURN names, in the query's order.
            Empty if the query returns nothing.

        Raises:
            relate.Error: If the query is invalid or fails, or the database
                is closed.
        """
        return self._submit(self._run_here, query, params)

    def run_raw(self, query: str, **params: Any) -> list[Any]:
        """Run one Cypher statement and return its rows with graph objects kept.

        Like run(), but nodes, relationships and paths stay `relate.Node`,
        `relate.Relationship` and `relate.Path` (with ids, labels and types)
        instead of becoming plain dicts. Used to draw the graph.

        Args:
            query: The Cypher statement, e.g. "MATCH (a)-[r]->(b) RETURN a, r, b".
            **params: The values for its `$name` placeholders.

        Returns:
            One mapping per row, keyed by the RETURN names. Empty if none.

        Raises:
            relate.Error: If the query is invalid or fails, or the database
                is closed.
        """
        return self._submit(self._run_raw_here, query, params)

    def close(self) -> None:
        """Close the connection (on its own thread) and stop the worker thread.

        Safe to call more than once; later calls do nothing.
        """
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._worker.submit(self._conn.close).result()
        finally:
            self._worker.shutdown()

    def _submit(self, run_here: Any, query: str, params: dict[str, Any]) -> Any:
        # Hand the query to the worker thread and wait for its answer.
        if self._closed:
            raise relate.ProgrammingError(f"the database {self.path} is closed")
        return self._worker.submit(run_here, query, params).result()

    def _run_here(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        # Runs on the worker thread, the only one allowed to use the connection.
        return [_plain(record.data()) for record in self._conn.execute(query, params)]

    def _run_raw_here(self, query: str, params: dict[str, Any]) -> list[Any]:
        return self._conn.execute(query, params).fetchall()


def _plain(value: Any) -> Any:
    """Turn Relate's `Temporal` values into `datetime`s, at any depth.

    Relate returns a `Temporal` instead of a `datetime` when a time has more
    than `datetime` can hold: nanoseconds (Linux clocks give them, so
    `datetime()` does there) or a named time zone. Memory only needs
    microseconds, so it is converted, and every caller gets a `datetime`.
    """
    if isinstance(value, relate.Temporal):
        return value.to_native()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    return value


def _close_at_exit(ref: weakref.ref[Database]) -> None:
    # Called once as Python shuts down; a Database already collected is skipped.
    db = ref()
    if db is not None:
        db.close()
