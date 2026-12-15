"""grace.storage — the audit event store seam.

One table, one write verb: every emission in a GRACE composition becomes one
row in `events`, written at event time, live-pollable, queryable by SQL. The
protocol below mandates SEMANTICS, not layout — how a backend lays out its
tables is private to it; what it must honor is written on the method.

`StoreWriter` is GRACE's one dependency on storage (the single ingestion
point): implement `push` over your database — Postgres, a message log, a
file — and pass the object as `GRACE(store=...)`. The read side is
deliberately NOT a protocol: readers are tool-specific and consume a store
duck-typed (the viewer REQUIRES `snapshot`; everything else is SQL).

The shipped implementation is `grace.storage.sqlite`: `SqliteSession` (the
writer: one file per experiment, stdlib only, nothing to run) and
`SqliteReader` (the cross-process read surface over such a file). Both are
re-exported here. Nothing in this package imports beyond the stdlib.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

# The shipped implementation (imports nothing from this module: no cycle).
from grace.storage.sqlite import SqliteReader as SqliteReader
from grace.storage.sqlite import SqliteSession as SqliteSession

__all__ = [
    "SqliteReader",
    "SqliteSession",
    "StoreWriter",
]


@runtime_checkable
class StoreWriter(Protocol):
    """What GRACE — the single ingestion point — requires of storage."""

    def push(
        self,
        channel: str,
        payload: Mapping[str, Any],
        *,
        emitter: str | None = None,
    ) -> None:
        """Durably add one event to `channel`, at call time.

        Contract: one call = one entry, stored VERBATIM (the payload arrives
        already stamped; the store never alters it); entries of a run are
        totally ordered across all lanes; lane names are plain addresses —
        nothing validates them (a misfiled lane shows up in
        `SELECT DISTINCT channel`); the only payload check is
        JSON-serializability; every entry is stamped with write time and
        `emitter`; called from the producing (run-loop) thread; failures
        raise (the caller contains them).
        """
