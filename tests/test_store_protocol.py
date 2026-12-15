"""The control-plane protocol (docs/store-protocol.md): the exact row shapes both
sides exchange, pinned.

A real store file plays the shared transport; `InteractiveSession` +
`CommandPoller` play the agent process around a minimal hand-written loop
(decide-before-gate, so the recompute handshake is exercised too);
`CommandWriter` over its own session plays the steering client. Each test
asserts a payload EXACTLY — a key added here is a protocol change, and the
page must change with it.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from grace.steering import (
    CommandPoller,
    CommandWriter,
    InteractiveSession,
    RecordingEnv,
)
from grace.storage import SqliteReader, SqliteSession

FIELDS = (
    {"key": "premise", "label": "Premise"},
    {"key": "conclusion", "label": "Conclusion"},
)


class _SR:
    """An SR offering feedback and theory restore (so the descriptor is full)."""

    offers_feedback = True
    update_fields = FIELDS

    def __init__(self) -> None:
        self.updates: list[tuple[dict, str]] = []
        self.restored: list[tuple[dict, str]] = []
        self.revisions = 0

    def update(self, record: Any, *, origin: str = "programmatic") -> None:
        if record.get("premise") == "bad":
            raise ValueError("premise rejected")
        self.updates.append((dict(record), origin))

    def replace_theory(self, record: Any, *, origin: str = "programmatic") -> None:
        self.restored.append((dict(record), origin))

    def mark_revision(self) -> None:
        self.revisions += 1


class _Agent:
    """The agent process's GRACE stand-in: a store, an SR, a manifest per run."""

    seed = None

    def __init__(self, path: str) -> None:
        self.store = SqliteSession(path)
        self.symbolic_reasoning = _SR()
        self.decisions: list[Any] = []
        self._manifest()

    def _manifest(self) -> None:
        self.store.push(
            "grace", {"kind": "run_manifest", "seed": None}, emitter="grace"
        )

    def new_run(self) -> None:
        self.store.new_run()
        self._manifest()

    def take_action(self, observation: Any) -> Any:
        self.decisions.append(observation)
        return f"act({observation})"


class _Env:
    """Two-step episodes."""

    def reset(self, seed=None):
        self.t = 0
        return "s0", {}

    def step(self, action):
        self.t += 1
        return f"s{self.t}", self.t >= 2, {}


def _until(cond, timeout=3.0) -> bool:
    deadline = time.time() + timeout
    while not cond() and time.time() < deadline:
        time.sleep(0.005)
    return cond()


class _Harness:
    """Agent process (session + poller + decide-before-gate loop) and a
    steering client over one file."""

    def __init__(self, tmp_path):
        self.path = str(tmp_path / "shared.db")
        self.agent = _Agent(self.path)
        self.session = InteractiveSession(self.agent)
        self.controls = self.session.controls
        self.controls.enable_recompute_on_feedback()
        self.poller = CommandPoller(self.agent.store, self.controls)
        self.client = CommandWriter(SqliteSession(self.path), emitter="viewer")
        self._thread: threading.Thread | None = None

    def loop(self, controls) -> None:
        env = RecordingEnv(_Env(), self.agent.store)
        obs, _ = env.reset()
        while True:
            action = self.agent.take_action(obs)
            while controls.wait_if_paused() == "recompute":
                self.agent.symbolic_reasoning.mark_revision()
                action = self.agent.take_action(obs)
            obs, terminated, _ = env.step(action)
            if terminated:
                return

    def start(self) -> _Harness:
        self._thread = threading.Thread(
            target=lambda: self.session.run(self.loop), daemon=True
        )
        self._thread.start()
        assert self.settled("paused", 1)
        self.poller.drain()  # the descriptor lands once the run exists
        return self

    def parked(self, state: str) -> bool:
        return _until(lambda: self.controls.run_state == state)

    def send(self, kind: str, **fields) -> None:
        self.client.send(kind, target=self.agent.store.run_id, **fields)
        self.poller.drain()

    def status(self, run: str | None = None) -> list[dict]:
        rows = (
            self.agent.store.history("status")
            if run is None
            else SqliteReader(self.path, run=run).history("status")
        )
        return [{"payload": r["payload"], "emitter": r["emitter"]} for r in rows]

    def gate(self, run: str | None = None) -> list[dict]:
        return [
            r["payload"] for r in self.status(run) if r["payload"]["kind"] == "status"
        ]

    def settled(self, state: str, gate_rows: int) -> bool:
        """The run reached `state` AND its status row is written: the gate
        flips the state under the lock and records it just after, so a
        reader must wait for the row, not the state."""
        return self.parked(state) and _until(lambda: len(self.gate()) == gate_rows)

    def stop(self) -> None:
        self.controls.shutdown()
        if self.controls.run_state == "paused":
            self.controls.resume()
        if self._thread is not None:
            self._thread.join(timeout=5)


@pytest.fixture
def h(tmp_path):
    harness = _Harness(tmp_path).start()
    yield harness
    harness.stop()


# ── §4.1 commands ───────────────────────────────────────────────────────


class TestCommandRows:
    def test_the_four_command_kinds_exactly(self, tmp_path):
        agent = SqliteSession(str(tmp_path / "f.db"))
        agent.push("grace", {"kind": "run_manifest", "seed": None}, emitter="grace")
        client = CommandWriter(SqliteSession(str(tmp_path / "f.db")), emitter="viewer")
        target = agent.run_id
        client.send("step", target=target)
        client.send("replay", target=target)
        client.send(
            "feedback", target=target, values={"premise": "p", "conclusion": "c"}
        )
        client.send("load_theory", target=target, record={"theory_id": "abc"})
        rows = agent.tail("commands", 0)
        assert [r["payload"] for r in rows] == [
            {"kind": "step", "target": target},
            {"kind": "replay", "target": target},
            {
                "kind": "feedback",
                "target": target,
                "values": {"premise": "p", "conclusion": "c"},
            },
            {"kind": "load_theory", "target": target, "record": {"theory_id": "abc"}},
        ]
        # own run, addressed: the command rows are NOT in the agent's run
        assert {r["run_id"] for r in rows} != {target}
        assert {r["emitter"] for r in rows} == {"viewer"}


# ── §4.2 status ─────────────────────────────────────────────────────────


class TestStatusRows:
    def test_descriptor_shape_and_position(self, h):
        rows = h.status()
        descriptor = [r for r in rows if r["payload"]["kind"] == "steering"]
        assert descriptor == [
            {
                "payload": {
                    "kind": "steering",
                    "commands": ["step", "replay", "feedback", "load_theory"],
                    "feedback_fields": [dict(f) for f in FIELDS],
                },
                "emitter": "commands",
            }
        ]

    def test_descriptor_offers_only_what_the_sr_can_serve(self, tmp_path):
        agent = _Agent(str(tmp_path / "g.db"))
        agent.symbolic_reasoning = object()  # no update, no replace_theory
        poller = CommandPoller(agent.store, InteractiveSession(agent).controls)
        poller.drain()
        (row,) = [
            r
            for r in agent.store.history("status")
            if r["payload"]["kind"] == "steering"
        ]
        assert row["payload"] == {
            "kind": "steering",
            "commands": ["step", "replay"],
            "feedback_fields": None,
        }

    def test_paused_then_step_then_finished(self, h):
        h.send("step")
        assert h.settled("paused", 3)
        h.send("step")
        assert h.settled("finished", 5)
        gate = [r for r in h.status() if r["payload"]["kind"] == "status"]
        assert gate == [
            {"payload": {"kind": "status", "state": "paused"}, "emitter": "gate"},
            {
                "payload": {"kind": "status", "state": "running", "via": "step"},
                "emitter": "gate",
            },
            {"payload": {"kind": "status", "state": "paused"}, "emitter": "gate"},
            {
                "payload": {"kind": "status", "state": "running", "via": "step"},
                "emitter": "gate",
            },
            {"payload": {"kind": "status", "state": "finished"}, "emitter": "gate"},
        ]

    def test_feedback_spends_the_park_and_recomputes(self, h):
        h.send("feedback", values={"premise": "p", "conclusion": "c"})
        assert h.settled("paused", 3)
        assert h.agent.symbolic_reasoning.revisions == 1
        assert h.gate() == [
            {"kind": "status", "state": "paused"},
            {"kind": "status", "state": "paused", "via": "feedback"},
            {"kind": "status", "state": "paused"},  # re-parked on the revised decision
        ]
        assert h.agent.symbolic_reasoning.updates == [
            ({"premise": "p", "conclusion": "c"}, "operator_feedback")
        ]
        assert h.agent.decisions == ["s0", "s0"]  # re-decided, same observation

    def test_second_feedback_in_the_same_park_fails(self, h):
        h.send("feedback", values={"premise": "p", "conclusion": "c"})
        assert h.settled("paused", 3)
        h.send("feedback", values={"premise": "q", "conclusion": "c"})
        failures = [r for r in h.status() if r["payload"]["kind"] == "command_failed"]
        assert len(failures) == 1
        assert failures[0]["emitter"] == "commands"
        assert failures[0]["payload"]["command"] == "feedback"
        assert set(failures[0]["payload"]) == {"kind", "command", "error"}

    def test_rejected_feedback_is_a_command_failed_row(self, h):
        h.send("feedback", values={"premise": "bad", "conclusion": "c"})
        (row,) = [r for r in h.status() if r["payload"]["kind"] == "command_failed"]
        assert row == {
            "payload": {
                "kind": "command_failed",
                "command": "feedback",
                "error": "premise rejected",
            },
            "emitter": "commands",
        }
        # nothing spent, no recompute: the gate rows are untouched
        assert h.gate() == [{"kind": "status", "state": "paused"}]

    def test_load_theory_has_no_via_but_recomputes(self, h):
        h.send("load_theory", record={"theory_id": "abc"})
        assert h.settled("paused", 2)
        assert h.agent.symbolic_reasoning.revisions == 1
        assert h.agent.symbolic_reasoning.restored == [
            ({"theory_id": "abc"}, "operator_restore")
        ]
        assert h.gate() == [
            {"kind": "status", "state": "paused"},
            {"kind": "status", "state": "paused"},
        ]

    def test_replay_from_paused_ends_the_run_and_opens_a_fresh_one(self, h):
        old = h.agent.store.run_id
        h.send("replay")
        assert _until(lambda: h.agent.store.run_id not in (None, old))
        assert h.settled("paused", 1)
        h.poller.drain()  # the new run gets its own descriptor
        assert h.gate(run=old) == [
            {"kind": "status", "state": "paused"},
            {"kind": "status", "state": "finished", "via": "replay"},
        ]
        new = h.status()
        assert [r["payload"]["kind"] for r in new] == ["status", "steering"]
        assert new[0]["payload"] == {"kind": "status", "state": "paused"}

    def test_commands_for_other_targets_and_unknown_kinds_are_ignored(self, h):
        h.client.send("step", target="someone-else")
        h.client.send("dance", target=h.agent.store.run_id)
        h.poller.drain()
        assert h.controls.run_state == "paused"
        assert [r["payload"]["kind"] for r in h.status()] == ["status", "steering"]


# ── §4.3 observations, §4.4 manifest ────────────────────────────────────


class TestTelemetryRows:
    def test_observation_rows_exactly(self, h):
        h.send("step")
        assert h.settled("paused", 3)
        rows = h.agent.store.history("observations")
        assert [(r["payload"], r["emitter"]) for r in rows] == [
            ({"kind": "reset", "observation": "s0", "info": {}}, "env"),
            (
                {
                    "kind": "transition",
                    "action": "act(s0)",
                    "observation": "s1",
                    "info": {},
                    "terminated": False,
                },
                "env",
            ),
        ]

    def test_manifest_is_the_first_row_of_a_run(self, h):
        (first, *_rest) = SqliteReader(h.path, run=h.agent.store.run_id).events()
        assert first["channel"] == "grace"
        assert first["payload"] == {"kind": "run_manifest", "seed": None}
        assert first["emitter"] == "grace"
