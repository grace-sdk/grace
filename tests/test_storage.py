"""`grace.storage` — the event store: protocols, envelope, runs, lifecycle.

Every test runs against both backing modes (`":memory:"` and a file DB):
same class, same semantics; the file mode additionally exercises WAL +
on-disk schema. GRACE-side ingestion (stamping, routing, emitter wiring) is
covered in its own tests — here the store is exercised directly, as any
backend implementation would be against the protocol docstrings.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from grace.storage import SqliteReader, SqliteSession, StoreWriter

LANES = ("reasoning_theory", "reasoning_steps", "sr", "dmm", "guard")


@pytest.fixture(params=["memory", "file"])
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Any:
    path = ":memory:" if request.param == "memory" else str(tmp_path / "run.db")
    s = SqliteSession(path)
    yield s
    s.close()


class TestProtocols:
    def test_sqlite_session_satisfies_the_writer_protocol(
        self, store: SqliteSession
    ) -> None:
        assert isinstance(store, StoreWriter)
        # the read side is deliberately protocol-free (duck-typed): the
        # window polls `snapshot` — which lives on SqliteReader; the
        # session's own read surface is only the cross-run `tail`
        assert callable(store.new_run) and callable(store.tail)
        assert not hasattr(store, "snapshot")  # spectating is the reader's job


class TestPush:
    def test_roundtrip_identical_for_every_lane(self, store: SqliteSession) -> None:
        for i, lane in enumerate(LANES):
            payload = {"kind": "x", "n": i, "nested": {"deep": [1, 2]}}
            store.push(lane, payload)
            assert store.history(lane)[-1]["payload"] == payload

    def test_lane_names_are_plain_addresses(self, store: SqliteSession) -> None:
        """No lane registration: any name is accepted (names are addresses,
        not vocabulary — a misfiled lane is visible via DISTINCT channel)."""
        store.push("dmm_deliberation", {"phase": "reflect"})
        assert store.history("dmm_deliberation")[-1]["payload"] == {"phase": "reflect"}

    def test_unserializable_payload_is_rejected(self, store: SqliteSession) -> None:
        with pytest.raises(TypeError):
            store.push("sr", {"bad": object()})

    def test_payload_stored_verbatim(self, store: SqliteSession) -> None:
        payload = {"step": 7, "episode_step": 3, "status": "tie"}
        store.push("reasoning_steps", payload)
        (entry,) = store.history("reasoning_steps")
        assert entry["payload"] == payload


class TestEnvelope:
    def test_seq_is_a_total_order_across_lanes(self, store: SqliteSession) -> None:
        store.push("reasoning_theory", {"reasons": []})
        store.push("sr", {"kind": "conflict"})
        store.push("reasoning_steps", {"episode_step": 1})
        seqs = [
            e["seq"]
            for lane in ("reasoning_theory", "sr", "reasoning_steps")
            for e in store.history(lane)
        ]
        assert sorted(seqs) == [1, 2, 3]

    def test_theory_behind_an_event_is_derivable_from_seq(
        self, store: SqliteSession
    ) -> None:
        """No epoch column: the theory an event was reasoned under is the
        newest reasoning_theory row with a smaller seq (schema-on-read)."""
        store.push("sr", {"kind": "early"})  # before any theory row
        store.push("reasoning_theory", {"reasons": []})
        store.push("sr", {"kind": "mid"})
        store.push("reasoning_theory", {"reasons": [1]})
        store.push("sr", {"kind": "late"})

        def theory_behind(seq: int) -> Any:
            row = store._conn.execute(
                "SELECT payload_json FROM events"
                " WHERE run_id=? AND channel='reasoning_theory' AND seq < ?"
                " ORDER BY seq DESC LIMIT 1",
                (store._run_id, seq),
            ).fetchone()
            return row and row[0]

        seqs = {e["payload"]["kind"]: e["seq"] for e in store.history("sr")}
        assert theory_behind(seqs["early"]) is None
        assert theory_behind(seqs["mid"]) == '{"reasons": []}'
        assert theory_behind(seqs["late"]) == '{"reasons": [1]}'

    def test_emitter_is_stamped_and_distinguishes_same_type(
        self, store: SqliteSession
    ) -> None:
        store.push("dmm", {"kind": "decision"}, emitter="dmm#1")
        store.push("dmm", {"kind": "decision"}, emitter="dmm#2")
        store.push("sr", {"kind": "conflict"}, emitter="sr.inference_engine")
        assert [e["emitter"] for e in store.history("dmm")] == ["dmm#1", "dmm#2"]
        assert store.history("sr")[0]["emitter"] == "sr.inference_engine"

    def test_created_at_is_stamped(self, store: SqliteSession) -> None:
        store.push("sr", {"kind": "x"})
        (entry,) = store.history("sr")
        assert entry["created_at"]  # ISO-8601 UTC, store-stamped

    def test_generated_step_column_reads_the_stamped_step(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        with SqliteSession(path) as s:
            s.push("sr", {"kind": "conflict", "step": 4})
            s.push("reasoning_theory", {"reasons": []})  # no "step" key
        rows = (
            sqlite3.connect(path)
            .execute("SELECT channel, step FROM events ORDER BY seq")
            .fetchall()
        )
        assert rows == [("sr", 4), ("reasoning_theory", None)]


class TestRuns:
    def test_new_run_opens_fresh_seq_space_and_preserves_rows(
        self, store: SqliteSession
    ) -> None:
        store.push("reasoning_steps", {"episode_step": 1})
        old_history = store.history("reasoning_steps")
        store.new_run()
        assert store.history("reasoning_steps") == []  # current run is empty
        store.push("reasoning_steps", {"episode_step": 1})
        assert store.history("reasoning_steps")[0]["seq"] == 1  # fresh seq space
        assert old_history  # the old run's rows were never touched
        # (that a POLLER notices the reset is the reader's contract — see
        # the SqliteReader run-switching tests)

    def test_each_run_is_catalogued(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        with SqliteSession(path) as s:
            s.push("sr", {"kind": "a"})
            s.new_run()
            s.push("sr", {"kind": "b"})
        rows = (
            sqlite3.connect(path)
            .execute("SELECT run_id, started_at FROM runs")
            .fetchall()
        )
        assert len(rows) == 2
        assert all(run_id and started_at for run_id, started_at in rows)

    def test_process_restart_opens_a_new_run(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        with SqliteSession(path) as s:
            s.push("sr", {"kind": "a"})
        with SqliteSession(path) as s:  # a "new process"
            s.push("sr", {"kind": "b"})
            runs = s._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        assert runs == 2


class TestLifecycle:
    def test_close_is_idempotent_and_blocks_pushes(self, store: SqliteSession) -> None:
        store.push("sr", {"kind": "x"})
        store.close()
        store.close()
        with pytest.raises(RuntimeError, match="closed"):
            store.push("sr", {"kind": "y"})

    def test_clean_close_makes_plain_file_copy_safe(self, tmp_path: Path) -> None:
        path = tmp_path / "run.db"
        with SqliteSession(str(path)) as s:
            s.push("sr", {"kind": "x"})
        copy = tmp_path / "copy.db"
        copy.write_bytes(path.read_bytes())
        rows = (
            sqlite3.connect(str(copy))
            .execute("SELECT COUNT(*) FROM events")
            .fetchone()[0]
        )
        assert rows == 1

    def test_missing_parent_directories_are_created(self, tmp_path: Path) -> None:
        path = tmp_path / "a" / "b" / "x.db"
        with SqliteSession(str(path)) as s:
            s.push("sr", {"kind": "hello"})
            assert s.history("sr")[0]["payload"] == {"kind": "hello"}
        assert path.exists()

    def test_schema_version_mismatch_is_refused(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        SqliteSession(path).close()
        conn = sqlite3.connect(path)
        with conn:
            conn.execute("UPDATE meta SET value='99' WHERE key='schema_version'")
        conn.close()
        with pytest.raises(RuntimeError, match="schema version"):
            SqliteSession(path)


class TestThreading:
    def test_writer_and_tail_poller_run_concurrently(
        self, store: SqliteSession
    ) -> None:
        """The session's surviving concurrent read is `tail` (the command
        poller's thread) — one lock serializes it against the writer."""
        stop = threading.Event()
        seen: list[int] = []

        def poll() -> None:
            while not stop.is_set():
                seen.append(len(store.tail("reasoning_steps", 0)))

        poller = threading.Thread(target=poll)
        poller.start()
        try:
            for i in range(50):
                store.push("reasoning_steps", {"episode_step": i})
        finally:
            stop.set()
            poller.join()
        assert len(store.tail("reasoning_steps", 0)) == 50
        assert seen == sorted(seen)  # the lane only ever grows


# ---------------------------------------------------------------------------
# SqliteReader — the cross-process read surface (frontend split, stage 1)
# ---------------------------------------------------------------------------


class TestSqliteReader:
    def _file_store(self, tmp_path: Path) -> tuple[SqliteSession, str]:
        path = str(tmp_path / "run.db")
        return SqliteSession(path), path

    def test_requires_an_existing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="SqliteReader observes"):
            SqliteReader(str(tmp_path / "missing.db"))

    def test_snapshot_mirrors_the_writers_latest(self, tmp_path: Path) -> None:
        store, path = self._file_store(tmp_path)
        store.push("sr", {"kind": "infer", "n": 1}, emitter="sr")
        store.push("sr", {"kind": "infer", "n": 2}, emitter="sr")
        with SqliteReader(path) as reader:
            version, payload = reader.snapshot("sr")
            assert payload == {"kind": "infer", "n": 2}
            assert reader.snapshot("sr") == (version, payload)  # stable marker
            assert reader.snapshot("empty_lane") == (0, None)
        store.close()

    def test_version_moves_only_with_new_rows(self, tmp_path: Path) -> None:
        store, path = self._file_store(tmp_path)
        store.push("sr", {"n": 1}, emitter="sr")
        with SqliteReader(path) as reader:
            v1, _ = reader.snapshot("sr")
            store.push("dmm", {"n": 1}, emitter="dmm")  # other lane: no move
            assert reader.snapshot("sr")[0] == v1
            store.push("sr", {"n": 2}, emitter="sr")
            v2, payload = reader.snapshot("sr")
            assert v2 != v1 and payload == {"n": 2}
        store.close()

    def test_newest_follows_a_run_switch(self, tmp_path: Path) -> None:
        store, path = self._file_store(tmp_path)
        store.push("sr", {"run": "first"}, emitter="sr")
        store.new_run()
        store.push("sr", {"run": "second"}, emitter="sr")
        with SqliteReader(path) as reader:  # default run="newest"
            assert reader.snapshot("sr")[1] == {"run": "second"}
        store.close()

    def test_pinned_run_stays_put(self, tmp_path: Path) -> None:
        store, path = self._file_store(tmp_path)
        store.push("sr", {"run": "first"}, emitter="sr")
        store.new_run()
        store.push("sr", {"run": "second"}, emitter="sr")
        with SqliteReader(path) as any_reader:
            first_run = any_reader.runs()[0]["run_id"]
        with SqliteReader(path, run=first_run) as reader:
            assert reader.snapshot("sr")[1] == {"run": "first"}
            assert [e["payload"] for e in reader.history("sr")] == [{"run": "first"}]
        store.close()

    def test_has_no_new_run_capability(self, tmp_path: Path) -> None:
        """Deliberate absence: an observer cannot end someone else's run.
        The window treats `new_run` as optional and degrades (no Restart
        control) instead of requiring a lying no-op."""
        store, path = self._file_store(tmp_path)
        store.push("sr", {"n": 1}, emitter="sr")
        with SqliteReader(path) as reader:
            assert not hasattr(reader, "new_run")
            assert reader.snapshot("sr")[1] == {"n": 1}
        store.close()

    def test_reader_cannot_write(self, tmp_path: Path) -> None:
        store, path = self._file_store(tmp_path)
        store.push("sr", {"n": 1}, emitter="sr")
        reader = SqliteReader(path)
        with pytest.raises(sqlite3.OperationalError):
            reader._conn.execute(
                "INSERT INTO runs (run_id, started_at) VALUES ('x','y')"
            )
        reader.close()
        store.close()


# ---------------------------------------------------------------------------
# Run liveness — the per-run lock beacon (<db>.locks/<run_id>.alive)
# ---------------------------------------------------------------------------


class TestRunLiveness:
    def test_live_writer_probes_alive(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        store = SqliteSession(path)
        store.push("sr", {"n": 1}, emitter="sr")  # mints the run + its lock
        with SqliteReader(path) as reader:
            assert reader.alive() is True
        store.close()

    def test_close_releases_and_cleans(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        store = SqliteSession(path)
        store.push("sr", {"n": 1}, emitter="sr")
        lock_dir = tmp_path / "run.db.locks"
        assert list(lock_dir.glob("*.alive"))  # beacon exists while open
        store.close()
        assert not list(lock_dir.glob("*.alive"))  # clean exit leaves nothing
        with SqliteReader(path) as reader:
            assert reader.alive() is False

    def test_new_run_retires_the_old_beacon(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        store = SqliteSession(path)
        store.push("sr", {"n": 1}, emitter="sr")
        store.new_run()
        store.push("sr", {"n": 2}, emitter="sr")
        with SqliteReader(path) as reader:
            first, second = (r["run_id"] for r in reader.runs())
            assert reader.alive(first) is False  # finished run: beacon gone
            assert reader.alive(second) is True  # current run: held lock
        store.close()

    def test_stale_leftover_is_self_cleaning(self, tmp_path: Path) -> None:
        """An unlocked file (crashed writer's leftover) never means alive —
        and the prober that acquires it deletes it."""
        path = str(tmp_path / "run.db")
        SqliteSession(path).close()  # create the db, no run
        lock_dir = tmp_path / "run.db.locks"
        lock_dir.mkdir(exist_ok=True)
        stale = lock_dir / "deadbeef.alive"
        stale.write_bytes(b"\0")
        with SqliteReader(path) as reader:
            assert reader.alive("deadbeef") is False
        assert not stale.exists()

    def test_memory_store_has_no_lock_machinery(self) -> None:
        store = SqliteSession(":memory:")
        store.push("sr", {"n": 1}, emitter="sr")  # must not touch any filesystem
        store.new_run()
        store.close()


# ---------------------------------------------------------------------------
# runs.instance — the store-private promotion of the manifest label
# ---------------------------------------------------------------------------


class TestInstancePromotion:
    def test_manifest_instance_lands_in_the_runs_table(self, tmp_path: Path) -> None:
        path = str(tmp_path / "run.db")
        store = SqliteSession(path)
        store.push(
            "grace",
            {"kind": "run_manifest", "seed": 7, "instance": "vehicle-1"},
            emitter="grace",
        )
        with SqliteReader(path) as reader:
            (run,) = reader.runs()
            assert run["instance"] == "vehicle-1"
        store.close()

    def test_unnamed_runs_stay_null(self, store: Any) -> None:
        store.push("grace", {"kind": "run_manifest", "seed": None}, emitter="grace")
        row = store._conn.execute("SELECT instance FROM runs").fetchone()
        assert row == (None,)

    def test_ordinary_payloads_are_never_peeked(self, store: Any) -> None:
        store.push("sr", {"kind": "infer", "instance": "spoof"}, emitter="sr")
        row = store._conn.execute("SELECT instance FROM runs").fetchone()
        assert row == (None,)

    def test_file_from_before_the_column_is_refused(self, tmp_path: Path) -> None:
        """Pre-release in-place change: a v1 file without runs.instance gets a
        clear refusal, not a bare sqlite error on first use."""
        path = tmp_path / "old.db"
        conn = sqlite3.connect(path)
        with conn:
            conn.execute(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT"
            )
            conn.execute("INSERT INTO meta VALUES ('schema_version', '1')")
            conn.execute(
                "CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL) STRICT"
            )
        conn.close()
        with pytest.raises(RuntimeError, match="pre-release schema change"):
            SqliteSession(str(path))


# ---------------------------------------------------------------------------
# tail() + run_id — the command poller's substrate
# ---------------------------------------------------------------------------


class TestTailAndRunId:
    def test_run_id_follows_the_lazy_run(self, store: Any) -> None:
        assert store.run_id is None  # runs are minted lazily
        store.push("sr", {"n": 1}, emitter="sr")
        first = store.run_id
        assert first is not None
        store.new_run()
        assert store.run_id is None
        store.push("sr", {"n": 2}, emitter="sr")
        assert store.run_id not in (None, first)

    def test_tail_crosses_runs_and_filters_the_lane(self, store: Any) -> None:
        store.push("commands", {"kind": "step", "target": "a"}, emitter="viewer")
        store.push("sr", {"kind": "infer"}, emitter="sr")  # other lane: unseen
        store.new_run()
        store.push("commands", {"kind": "replay", "target": "a"}, emitter="viewer")
        rows = store.tail("commands", 0)
        assert [r["payload"]["kind"] for r in rows] == ["step", "replay"]
        assert len({r["run_id"] for r in rows}) == 2  # across runs
        assert rows[0]["rowid"] < rows[1]["rowid"]  # file order

    def test_tail_cursor_returns_only_newer(self, store: Any) -> None:
        store.push("commands", {"kind": "step", "target": "a"}, emitter="viewer")
        cursor = store.tail("commands", 0)[-1]["rowid"]
        assert store.tail("commands", cursor) == []
        store.push("commands", {"kind": "replay", "target": "a"}, emitter="viewer")
        newer = store.tail("commands", cursor)
        assert [r["payload"]["kind"] for r in newer] == ["replay"]

    def test_newest_skips_manifestless_command_runs(self, tmp_path: Path) -> None:
        """An observer follows the newest AGENT run (grace-lane manifest);
        a steering process's own command-run — manifest-less by design —
        must not capture "newest" just by being younger."""
        path = str(tmp_path / "shared.db")
        agent = SqliteSession(path)
        agent.push("grace", {"kind": "run_manifest", "seed": 1}, emitter="grace")
        agent.push("sr", {"kind": "infer"}, emitter="sr")
        viewer = SqliteSession(path)  # younger run, commands only
        viewer.push("commands", {"kind": "step", "target": "x"}, emitter="viewer")
        with SqliteReader(path) as reader:
            assert reader.snapshot("sr")[1] == {"kind": "infer"}
        viewer.close()
        agent.close()


class TestReaderSelection:
    """Phase-3 run selection substrate: the manifest flag (picker filter),
    pinned per-call reads (Review), and the resolved run id (command target)."""

    def _file(self, tmp_path):
        path = str(tmp_path / "run.db")
        agent = SqliteSession(path)
        agent.push("grace", {"kind": "run_manifest"}, emitter="grace")
        agent.push("sr", {"n": 1}, emitter="sr")
        first = agent.run_id
        agent.new_run()
        agent.push("grace", {"kind": "run_manifest"}, emitter="grace")
        agent.push("sr", {"n": 2}, emitter="sr")
        steerer = SqliteSession(path)
        steerer.push("commands", {"kind": "step"}, emitter="viewer")
        return path, agent, steerer, first

    def test_runs_flag_manifest_carrying_runs(self, tmp_path):
        path, agent, steerer, _first = self._file(tmp_path)
        listed = SqliteReader(path).runs()
        assert [r["manifest"] for r in listed] == [True, True, False]
        assert listed[-1]["run_id"] == steerer.run_id  # the command-run
        agent.close()
        steerer.close()

    def test_pinned_reads_override_the_selection_per_call(self, tmp_path):
        path, agent, steerer, first = self._file(tmp_path)
        reader = SqliteReader(path)  # "newest" → the second agent run
        assert reader.snapshot("sr")[1] == {"n": 2}
        assert reader.snapshot("sr", run=first)[1] == {"n": 1}
        assert [e["payload"] for e in reader.history("sr", run=first)] == [{"n": 1}]
        assert reader.snapshot("sr")[1] == {"n": 2}  # selection unchanged
        agent.close()
        steerer.close()

    def test_run_id_is_the_resolved_observed_run(self, tmp_path):
        path, agent, steerer, first = self._file(tmp_path)
        assert SqliteReader(path).run_id == agent.run_id  # not the command-run
        assert SqliteReader(path, run=first).run_id == first
        agent.close()
        steerer.close()
