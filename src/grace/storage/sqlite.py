"""The shipped store: SQLite, one file per experiment, stdlib only.

`SqliteSession` implements `grace.storage.StoreWriter` over stdlib sqlite3
(WAL + synchronous=FULL on file databases; `":memory:"` is the
ephemeral/testing mode). Everything beyond the protocol (`new_run`,
`history`, `tail`, `close`) is deliberately concrete surface: used by whoever
composed the store, never by the pipeline.

`SqliteReader` is the cross-process counterpart: the duck-typed read surface
over a store FILE, for a process that does not share the writer's memory
(the viewer, a notebook, an auditing script). It adds `alive(run_id)` —
writer liveness probed via the OS advisory lock each `SqliteSession` holds on
`<db>.locks/<run_id>.alive` for the life of its process (kernel-released on
death; see the lock helpers at the bottom of this module).

This is the reference for anyone writing a store over another database:
the write contract is on `StoreWriter.push`; this file shows what honoring
it looks like.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import sys
import threading
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Self
from urllib.parse import quote

__all__ = ["SqliteReader", "SqliteSession"]

_SCHEMA_VERSION = "1"


class SqliteSession:
    """The shipped `StoreWriter` over one SQLite database — a SESSION in the
    database sense: the handle with an identity in the file. It authors runs
    (mints the run_id, owns that run's seq, holds its liveness lock) and only
    ever writes into its own current run. Its one read surface is
    self-interested — `tail` finds command rows addressed to it; ALL
    spectating, the window's included, is `SqliteReader`'s job (identity-free,
    read-only, any run — a second connection on the same file, in the same
    process or another).

    `path` is a filesystem path (missing parent directories are created) or
    `":memory:"` (RAM-backed — the ephemeral and testing mode; note that no
    second connection can ever see an in-memory database, so a window cannot
    attach to one). One shared connection guarded by a lock serializes the
    writing thread and the command poller (microseconds at GRACE's rates);
    WAL mode on file databases lets readers — windows, viewers, external
    processes — read live.

    Concrete surface beyond the protocols: `history` and `close` (also a
    context manager). The composition that constructs the store owns its
    lifecycle. The store never deletes committed evidence — retention is
    file management (archive or remove whole database files).
    """

    def __init__(self, path: str) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._run_id: str | None = None  # no run until the first push
        # Liveness beacon (file databases only): while a run is open, this
        # store holds an OS advisory lock on <db>.locks/<run_id>.alive. The
        # kernel releases it when the process dies, however it dies — a
        # SqliteReader probes it via `alive()`. The file's content is
        # irrelevant; the lock is the signal.
        self._run_lock: tuple[IO[bytes], Path] | None = None
        if path != ":memory:":
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._lock_dir: Path | None = p.parent / (p.name + ".locks")
        else:
            self._lock_dir = None
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._init_schema()

    # ── schema ───────────────────────────────────────────────────────────

    def _init_schema(self) -> None:
        cur = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
        )
        if cur.fetchone() is None:
            with self._conn:
                self._conn.execute(
                    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT"
                )
                self._conn.execute(
                    "INSERT INTO meta VALUES ('schema_version', ?)",
                    (_SCHEMA_VERSION,),
                )
                self._conn.execute(
                    "CREATE TABLE runs ("
                    " run_id TEXT PRIMARY KEY,"
                    " started_at TEXT NOT NULL,"
                    " instance TEXT"
                    ") STRICT"
                )
                self._conn.execute(
                    "CREATE TABLE events ("
                    " run_id TEXT NOT NULL REFERENCES runs(run_id),"
                    " seq INTEGER NOT NULL,"
                    " channel TEXT NOT NULL,"
                    " created_at TEXT NOT NULL,"
                    " emitter TEXT,"
                    " payload_json TEXT NOT NULL,"
                    " step INTEGER GENERATED ALWAYS AS"
                    "  (json_extract(payload_json, '$.step')),"
                    " UNIQUE (run_id, seq)"
                    ") STRICT"
                )
            return
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
        found = row[0] if row else None
        if found != _SCHEMA_VERSION:
            raise RuntimeError(
                f"storage schema version {found!r} is not supported by this "
                f"SDK (expected {_SCHEMA_VERSION!r}). Open the file with a "
                f"matching SDK version, or archive it and start fresh."
            )
        # Pre-release, the v1 definition changes IN PLACE (no migrations; no
        # released databases exist). Detect a file from before the
        # `runs.instance` column (2026-10-28) and refuse clearly.
        has_instance = self._conn.execute(
            "SELECT 1 FROM pragma_table_info('runs') WHERE name='instance'"
        ).fetchone()
        if has_instance is None:
            raise RuntimeError(
                "this database predates a pre-release schema change "
                "(runs.instance). Archive or delete the file and regenerate "
                "— pre-release files are not migrated."
            )

    # ── StoreWriter ──────────────────────────────────────────────────────

    def push(
        self,
        channel: str,
        payload: Mapping[str, Any],
        *,
        emitter: str | None = None,
    ) -> None:
        text = json.dumps(dict(payload))  # serializability check + the stored form
        with self._lock:
            self._ensure_open()
            run_id = self._current_run_locked()
            seq = self._next_seq_locked(run_id)
            with self._conn:
                self._conn.execute(
                    "INSERT INTO events"
                    " (run_id, seq, channel, created_at, emitter, payload_json)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, seq, channel, _now(), emitter, text),
                )
                # SqliteSession-private convenience, the ONE payload peek: the
                # run manifest's instance label is promoted to runs.instance
                # so run listings need no json_extract. The manifest row
                # stays the authoritative fact.
                if channel == "grace" and payload.get("kind") == "run_manifest":
                    label = payload.get("instance")
                    if isinstance(label, str):
                        self._conn.execute(
                            "UPDATE runs SET instance = ? WHERE run_id = ?",
                            (label, run_id),
                        )

    def new_run(self) -> None:
        """End the current run; the next push opens a fresh one.

        DELETES NOTHING — prior runs stay readable (the review substrate).
        Called on Restart, from the run-loop thread.
        """
        with self._lock:
            self._ensure_open()
            # A finished run can never continue — its liveness beacon dies
            # with it (the process lives on; the NEXT run gets a fresh lock).
            self._release_run_lock_locked()
            self._run_id = None  # next push opens a fresh run

    # ── concrete surface (composition-owned; not part of the protocols) ──

    def history(self, channel: str) -> list[dict[str, Any]]:
        """All entries of `channel` in the current run, in write order — each
        with its envelope: {"seq", "created_at", "emitter", "payload"}. Empty
        before the run's first push."""
        with self._lock:
            self._ensure_open()
            if self._run_id is None:
                return []
            rows = self._conn.execute(
                "SELECT seq, created_at, emitter, payload_json"
                " FROM events WHERE run_id = ? AND channel = ? ORDER BY seq",
                (self._run_id, channel),
            ).fetchall()
        return [
            {
                "seq": seq,
                "created_at": created_at,
                "emitter": emitter,
                "payload": json.loads(payload_json),
            }
            for seq, created_at, emitter, payload_json in rows
        ]

    def tail(self, channel: str, after_rowid: int = 0) -> list[dict[str, Any]]:
        """Entries of `channel` ACROSS ALL RUNS with rowid > `after_rowid`,
        in file order — each {"rowid", "run_id", "seq", "created_at",
        "emitter", "payload"}.

        The generic cross-run lane tail: remember the last row's `rowid`,
        ask again with it. Built for command pollers (commands sit in their
        WRITERS' runs, addressed via payload, so a per-run read cannot see
        them) — but generic on purpose: the lane is the caller's word, the
        store stays content-blind."""
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                "SELECT rowid, run_id, seq, created_at, emitter, payload_json"
                " FROM events WHERE channel = ? AND rowid > ? ORDER BY rowid",
                (channel, after_rowid),
            ).fetchall()
        return [
            {
                "rowid": rowid,
                "run_id": run_id,
                "seq": seq,
                "created_at": created_at,
                "emitter": emitter,
                "payload": json.loads(payload_json),
            }
            for rowid, run_id, seq, created_at, emitter, payload_json in rows
        ]

    @property
    def run_id(self) -> str | None:
        """The current run's id, or None before the run's first push (runs
        are minted lazily). The address a command poller filters targets
        against."""
        with self._lock:
            return self._run_id

    def close(self) -> None:
        """Final checkpoint and connection release (idempotent). After a
        clean close, a plain file-copy of the database is safe."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._release_run_lock_locked()
            with contextlib.suppress(sqlite3.Error):  # close must not fail
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._conn.close()

    # Context-manager protocol: `with SqliteSession(...) as db:` binds the
    # `as` target to __enter__'s return value; __exit__ runs on every exit
    # from the block, exceptions included — close() cannot be skipped.
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ── internals (all called with the lock held) ────────────────────────

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("store is closed")

    def _current_run_locked(self) -> str:
        if self._run_id is None:
            self._run_id = uuid.uuid4().hex
            with self._conn:
                self._conn.execute(
                    "INSERT INTO runs (run_id, started_at) VALUES (?, ?)",
                    (self._run_id, _now()),
                )
            self._acquire_run_lock_locked(self._run_id)
        return self._run_id

    def _acquire_run_lock_locked(self, run_id: str) -> None:
        if self._lock_dir is None:
            return
        # Liveness is observability — a failure here (read-only mount, odd
        # filesystem) must never break writing; the run then just probes as
        # not-alive.
        try:
            self._lock_dir.mkdir(parents=True, exist_ok=True)
            lock_path = self._lock_dir / f"{run_id}.alive"
            # Not a `with`: the open handle IS the lock, held for the run's
            # lifetime and closed in _release_run_lock_locked.
            f = lock_path.open("a+b")
            if f.tell() == 0:
                f.write(b"\0")  # msvcrt region locks need at least one byte
                f.flush()
            if _try_lock(f):
                self._run_lock = (f, lock_path)
            else:  # pragma: no cover — run_ids are fresh; defensive only
                f.close()
        except OSError:  # pragma: no cover
            self._run_lock = None

    def _release_run_lock_locked(self) -> None:
        if self._run_lock is None:
            return
        f, lock_path = self._run_lock
        self._run_lock = None
        try:
            _unlock(f)
            f.close()
            lock_path.unlink(missing_ok=True)  # clean exit leaves no leftovers
        except OSError:  # pragma: no cover — cleanup must not fail
            pass

    def _next_seq_locked(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) FROM events WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return int(row[0]) + 1


class SqliteReader:
    """Read-only view of a store FILE — the window's store seam, embedded
    (a second connection in the writer's own process) or across processes
    (the frontend split's read path). The counterpart of `SqliteSession`:
    no identity in the file (no run, no seq, no lock — a spectator), and in
    exchange it may look at every process's runs, one in focus at a time.

    Duck-compatible with the read surface the window consumes — `snapshot`
    (the one REQUIRED capability) plus `alive` (writer liveness) and the
    concrete conveniences `runs`/`history`. Never writes: the connection is
    opened read-only (`mode=ro` + `PRAGMA query_only`), and there is
    deliberately no `new_run` — an observer cannot end someone else's run.

    `run` selects whose trail to read: a concrete run_id pins one run;
    `"newest"` (the default) follows the newest run in the file, resolved on
    every call — a restart of the watched agent moves the view along.

    Works on a LIVE file (the writer's WAL mode admits concurrent readers)
    and equally on a dead one — the review case needs no agent anywhere.
    """

    def __init__(self, path: str, run: str = "newest") -> None:
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(
                f"no store file at {p} — SqliteReader observes an existing "
                f"database; start the agent (or point at its file) first."
            )
        self._path = p
        self._lock_dir = p.parent / (p.name + ".locks")
        self._run = run
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            f"file:{quote(str(p.resolve()))}?mode=ro",
            uri=True,
            check_same_thread=False,
        )
        self._conn.execute("PRAGMA query_only=ON")

    # ── the window's read surface (mirrors SqliteSession's contracts) ──────

    def snapshot(
        self, channel: str, *, run: str | None = None
    ) -> tuple[int, dict[str, Any] | None]:
        """(version, latest payload of `channel` in the observed run — or in
        `run`, a pinned run_id overriding the construction-time selection
        for this one call).

        THE poller contract (the window's one required capability): the
        version is a cheap monotonic change marker — equal versions
        guarantee an unchanged result, so pollers compare it before touching
        payloads; (0, None) before the lane's first entry. The marker is the
        newest rowid of (run, channel): rowids grow file-globally, so it is
        monotonic per lane even across run switches under `run="newest"`.
        """
        with self._lock:
            run_id = self._resolve_run_locked(run)
            if run_id is None:
                return (0, None)
            row = self._conn.execute(
                "SELECT COALESCE(MAX(rowid), 0) FROM events"
                " WHERE run_id = ? AND channel = ?",
                (run_id, channel),
            ).fetchone()
            version = int(row[0])
            if version == 0:
                return (0, None)
            payload_row = self._conn.execute(
                "SELECT payload_json FROM events"
                " WHERE run_id = ? AND channel = ? ORDER BY seq DESC LIMIT 1",
                (run_id, channel),
            ).fetchone()
            return (version, json.loads(payload_row[0]))

    # Deliberately NO `new_run`: an observer cannot end someone else's run.
    # (Steering a run is a command row through the viewer's own session.)

    # ── liveness ─────────────────────────────────────────────────────────

    def alive(self, run_id: str | None = None) -> bool:
        """True iff the writer of `run_id` (default: the observed run) is a
        live process — probed via the OS advisory lock on its
        `<db>.locks/<run_id>.alive` file. A probe that ACQUIRES the lock
        found a dead writer's leftover and deletes it (self-cleaning);
        an unlocked or missing file can never mean alive. False for runs
        written before the lock machinery or by stores without it."""
        if run_id is None:
            with self._lock:
                run_id = self._resolve_run_locked()
            if run_id is None:
                return False
        lock_path = self._lock_dir / f"{run_id}.alive"
        try:
            # Not a `with`: a failure to open means "no beacon" and is handled
            # here alone; the probe below closes the handle in its finally.
            f = lock_path.open("r+b")
        except OSError:
            return False  # no beacon — dead, pre-lock, or lockless store
        try:
            acquired = _try_lock(f)
            if acquired:
                _unlock(f)
        finally:
            f.close()
        if not acquired:
            return True
        # Delete only after the handle is closed: Windows refuses to unlink a
        # file that is still open. A concurrent prober may hold it open too —
        # then the leftover simply survives until the next probe.
        with contextlib.suppress(OSError):  # cleanup must not fail
            lock_path.unlink(missing_ok=True)
        return False

    # ── concrete surface (viewer-owned conveniences) ─────────────────────

    @property
    def path(self) -> Path:
        """The store file this reader observes."""
        return self._path

    @property
    def run_id(self) -> str | None:
        """The run this reader currently observes — the pinned id, or what
        `"newest"` resolves to right now (None for an empty file). The
        address a steering side puts into a command's `target`."""
        with self._lock:
            return self._resolve_run_locked()

    def runs(self) -> list[dict[str, Any]]:
        """All runs in the file, oldest first — {"run_id", "started_at",
        "instance", "manifest", "events", "last_event_at"} each (instance is
        the writer's label, None if unnamed; manifest is True iff the run
        carries a grace-lane manifest — agent runs do, steering processes'
        command-runs never do; events counts its rows, last_event_at is its
        newest row's write time or None). The picker's substrate; probe
        liveness per run via `alive`."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT r.run_id, r.started_at, r.instance,"
                " EXISTS (SELECT 1 FROM events e"
                "  WHERE e.run_id = r.run_id AND e.channel = 'grace'),"
                " (SELECT COUNT(*) FROM events e WHERE e.run_id = r.run_id),"
                " (SELECT MAX(created_at) FROM events e WHERE e.run_id = r.run_id)"
                " FROM runs r ORDER BY r.rowid"
            ).fetchall()
        return [
            {
                "run_id": run_id,
                "started_at": started_at,
                "instance": instance,
                "manifest": bool(manifest),
                "events": int(count),
                "last_event_at": last_at,
            }
            for run_id, started_at, instance, manifest, count, last_at in rows
        ]

    def events(self, *, run: str | None = None) -> list[dict[str, Any]]:
        """Every entry of the observed run (or the pinned `run`) across ALL
        lanes, in seq order — each {"seq", "channel", "created_at",
        "emitter", "payload"}. The review table's substrate."""
        with self._lock:
            run_id = self._resolve_run_locked(run)
            if run_id is None:
                return []
            rows = self._conn.execute(
                "SELECT seq, channel, created_at, emitter, payload_json"
                " FROM events WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        return [
            {
                "seq": seq,
                "channel": channel,
                "created_at": created_at,
                "emitter": emitter,
                "payload": json.loads(payload_json),
            }
            for seq, channel, created_at, emitter, payload_json in rows
        ]

    def history(self, channel: str, *, run: str | None = None) -> list[dict[str, Any]]:
        """All entries of `channel` in the observed run (or the pinned
        `run`), in write order — same shape as `SqliteSession.history`."""
        with self._lock:
            run_id = self._resolve_run_locked(run)
            if run_id is None:
                return []
            rows = self._conn.execute(
                "SELECT seq, created_at, emitter, payload_json"
                " FROM events WHERE run_id = ? AND channel = ? ORDER BY seq",
                (run_id, channel),
            ).fetchall()
        return [
            {
                "seq": seq,
                "created_at": created_at,
                "emitter": emitter,
                "payload": json.loads(payload_json),
            }
            for seq, created_at, emitter, payload_json in rows
        ]

    def close(self) -> None:
        """Release the read connection (idempotent)."""
        with self._lock, contextlib.suppress(sqlite3.Error):  # close must not fail
            self._conn.close()

    # Context-manager protocol, as on SqliteSession: `as` binds __enter__'s
    # return; __exit__ closes on every block exit, exceptions included.
    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ── internals ────────────────────────────────────────────────────────

    def _resolve_run_locked(self, run: str | None = None) -> str | None:
        if run is not None:
            return run
        if self._run != "newest":
            return self._run
        # "newest" means the newest AGENT run: a run carrying a grace-lane
        # manifest. Steering processes write their command rows into runs of
        # their own, which are manifest-less BY DESIGN — an observer must not
        # follow those (nor list them in a picker). Falls back to the newest
        # run of any kind for files without manifests.
        row = self._conn.execute(
            "SELECT r.run_id FROM runs r WHERE EXISTS ("
            " SELECT 1 FROM events e"
            " WHERE e.run_id = r.run_id AND e.channel = 'grace')"
            " ORDER BY r.rowid DESC LIMIT 1"
        ).fetchone()
        if row is not None:
            return str(row[0])
        row = self._conn.execute(
            "SELECT run_id FROM runs ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return str(row[0]) if row else None


# ── liveness lock helpers (OS advisory locks; kernel-released on death) ──

if sys.platform == "win32":  # pragma: no cover — Windows shim
    import msvcrt

    def _try_lock(f: IO[bytes]) -> bool:
        try:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    def _unlock(f: IO[bytes]) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(f: IO[bytes]) -> bool:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except OSError:
            return False

    def _unlock(f: IO[bytes]) -> None:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _now() -> str:
    return datetime.now(UTC).isoformat()
