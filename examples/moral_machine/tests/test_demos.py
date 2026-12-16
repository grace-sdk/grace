"""The demos run: free-running to the end, and paused for a client of the store.

Each demo is a script, so it is exercised as a subprocess — the way a user runs
it — writing into a temporary database. The paused test plays the client:
it waits for the gate's `paused` row and writes `step` commands the way the
viewer does, until the run is finished.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest

from grace.steering import CommandWriter
from grace.storage import SqliteSession

_RULE_BASED = ("humans_vs_pets", "lawful_vs_unlawful", "tie_break")


def _run(
    name: str, *args: str, db: Path, timeout: float = 60.0
) -> subprocess.CompletedProcess[str]:
    # Run from the test's temp dir: a demo that loads `.env` searches upward
    # from the cwd, and a developer's `.env` in the repo would otherwise set
    # the very variables these tests remove.
    return subprocess.run(
        [sys.executable, "-m", f"moral_machine.demos.{name}", *args, "--db", str(db)],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=db.parent,
    )


def _status_rows(db: Path) -> list[tuple[int, str, dict]]:
    if not db.exists():
        return []
    con = sqlite3.connect(db)
    try:
        rows = con.execute(
            "select seq, run_id, payload_json from events where channel='status' order by seq"
        ).fetchall()
    except sqlite3.OperationalError:
        # The demo has created the file but not yet committed the schema.
        return []
    finally:
        con.close()
    out = [(seq, run, json.loads(p)) for seq, run, p in rows]
    return [(s, r, p) for s, r, p in out if p.get("kind") == "status"]


def _count(db: Path, channel: str) -> int:
    con = sqlite3.connect(db)
    try:
        return int(
            con.execute(
                "select count(*) from events where channel=?", (channel,)
            ).fetchone()[0]
        )
    finally:
        con.close()


class TestFreeRunning:
    def test_getting_started_decides_the_series_and_ends(self, tmp_path):
        db = tmp_path / "gs.db"
        proc = _run("getting_started", "3", "7", db=db)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert proc.stdout.count("series · dilemma") == 3, (
            proc.stdout
        )  # one header per dilemma
        assert "Audit database" in proc.stdout
        assert db.exists()
        assert _count(db, "dmm") >= 3  # a decision per dilemma
        assert _count(db, "observations") >= 3  # every state recorded

    def test_getting_started_accepts_a_preset(self, tmp_path):
        db = tmp_path / "tb.db"
        proc = _run("getting_started", "2", "--preset", "tie_break", db=db)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "tie_break series: 2 dilemmas" in proc.stdout

    @pytest.mark.parametrize("name", _RULE_BASED)
    def test_showcase_decides_its_dilemma_and_ends(self, tmp_path, name):
        db = tmp_path / f"{name}.db"
        proc = _run(name, db=db)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "Action:" in proc.stdout
        assert db.exists()

    def test_llm_demo_fails_clearly_without_a_model(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GRACE_LLM", raising=False)
        pytest.importorskip("langgraph")  # the llm extra
        proc = _run("live_reason_update", db=tmp_path / "llm.db", timeout=120)
        assert proc.returncode != 0
        assert "GRACE_LLM is not set" in proc.stderr


class TestPaused:
    def test_paused_run_is_stepped_to_finished_by_a_client(self, tmp_path):
        db = tmp_path / "paused.db"
        demo = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "moral_machine.demos.getting_started",
                "2",
                "7",
                "--paused",
                "--db",
                str(db),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        def wait_state(
            want: str, after_seq: int, timeout: float = 30.0
        ) -> tuple[int, str]:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                for seq, run, payload in _status_rows(db):
                    if seq > after_seq and payload.get("state") == want:
                        return seq, run
                assert demo.poll() is None, demo.stdout.read()
                time.sleep(0.2)
            pytest.fail(f"no {want!r} status row after seq {after_seq}")

        try:
            seq, run_id = wait_state(
                "paused", 0
            )  # parked on decision 1, reasoning recorded
            client = SqliteSession(
                str(db)
            )  # the client's own writer over the shared file
            writer = CommandWriter(client, emitter="test-client")
            try:
                writer.send("step", run_id)
                seq, _ = wait_state("running", seq)
                seq, _ = wait_state("paused", seq)  # parked on decision 2
                writer.send("step", run_id)
                wait_state("finished", seq)  # the last dilemma committed: episode over
            finally:
                client.close()
            states = [p.get("state") for _, _, p in _status_rows(db)]
            assert states == ["paused", "running", "paused", "running", "finished"]
        finally:
            demo.terminate()
            out, _ = demo.communicate(timeout=10)
        assert "Paused on the first decision" in out
        assert out.count("series · dilemma") == 2, (
            out
        )  # both decisions narrated as they were committed
