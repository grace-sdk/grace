"""The commands lane: CommandWriter (steering side) + CommandPoller (agent
side). Two real SqliteSession instances over one FILE play the two processes;
controls are a recording fake — the poller's job is pure
translation, so translation is what's tested."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from grace.steering.commands import CommandPoller, CommandWriter
from grace.storage import SqliteSession


class _Controls:
    feedback_available = False
    feedback_fields = None
    restore_available = False

    def __init__(self) -> None:
        self.calls: list = []

    def step_once(self) -> None:
        self.calls.append("step")

    def request_restart(self) -> None:
        self.calls.append("restart")

    def submit_feedback(self, values: Any) -> None:
        self.calls.append(("feedback", dict(values)))

    def restore_theory(self, record: Any) -> None:
        self.calls.append(("restore", dict(record)))


class _FullControls(_Controls):
    """A composition with a feedback handler AND a theory restorer."""

    feedback_available = True
    feedback_fields = ({"key": "note", "label": "Note"},)
    restore_available = True


def _pair(tmp_path: Path):
    """(agent_store, viewer_writer) over one shared file — the two 'processes'."""
    path = str(tmp_path / "shared.db")
    agent = SqliteSession(path)
    agent.push("sr", {"kind": "infer"}, emitter="sr")  # mints the agent's run
    viewer = CommandWriter(SqliteSession(path), emitter="viewer")
    return agent, viewer


class TestCommandWriter:
    def test_rows_are_target_addressed_in_the_writers_own_run(self, tmp_path):
        agent, viewer = _pair(tmp_path)
        viewer.send("step", target=agent.run_id)
        (row,) = agent.tail("commands", 0)
        assert row["payload"] == {"kind": "step", "target": agent.run_id}
        assert row["emitter"] == "viewer"
        assert row["run_id"] != agent.run_id  # the viewer's own run
        agent.close()

    def test_rejects_pushless_stores(self):
        with pytest.raises(TypeError, match="cannot push"):
            CommandWriter(object())


class TestCommandPoller:
    def _poller(self, agent, **kw):
        kw.setdefault("controls", _Controls())
        return (
            CommandPoller(
                agent,
                kw["controls"],
                **{k: v for k, v in kw.items() if k != "controls"},
            ),
            kw["controls"],
        )

    def test_dispatches_the_step_only_vocabulary(self, tmp_path):
        agent, viewer = _pair(tmp_path)
        poller, controls = self._poller(agent)
        record = {"reasons": [], "priorities": [], "theory_id": "sha256:ab"}
        viewer.send("step", target=agent.run_id)
        viewer.send("replay", target=agent.run_id)
        viewer.send("feedback", target=agent.run_id, values={"reason": "r"})
        viewer.send("load_theory", target=agent.run_id, record=record)
        assert poller.drain() == 4
        assert controls.calls == [
            "step",
            "restart",
            ("feedback", {"reason": "r"}),
            ("restore", record),  # through the controls' parked pipe
        ]
        agent.close()

    def test_retired_new_run_kind_is_skipped_as_unknown(self, tmp_path):
        """`new_run` left the vocabulary with the scenario selector (user
        decision 2026-10-29) — a row from an older steering side is logged
        and skipped like any unknown kind, never dispatched."""
        agent, viewer = _pair(tmp_path)
        poller, controls = self._poller(agent)
        viewer.send("new_run", target=agent.run_id, scenario="tie_break")
        assert poller.drain() == 0  # advanced past, not dispatched
        assert controls.calls == []
        agent.close()

    def test_only_rows_newer_than_start(self, tmp_path):
        agent, viewer = _pair(tmp_path)
        viewer.send("step", target=agent.run_id)  # a previous life's command
        poller, controls = self._poller(agent)
        assert poller.drain() == 0  # orphan never fires
        viewer.send("step", target=agent.run_id)
        assert poller.drain() == 1 and controls.calls == ["step"]
        agent.close()

    def test_other_targets_are_ignored_but_consumed(self, tmp_path):
        agent, viewer = _pair(tmp_path)
        poller, controls = self._poller(agent)
        viewer.send("step", target="someone-else")
        assert poller.drain() == 0
        assert poller.drain() == 0  # cursor advanced: not re-read
        assert controls.calls == []
        agent.close()

    def test_unknown_kinds_are_skipped(self, tmp_path, caplog):
        agent, viewer = _pair(tmp_path)
        poller, _controls = self._poller(agent)
        viewer.send("dance", target=agent.run_id)
        with caplog.at_level("WARNING"):
            assert poller.drain() == 0
        assert any("unknown command kind" in r.message for r in caplog.records)
        agent.close()

    def test_dispatch_failures_are_contained(self, tmp_path, caplog):
        agent, viewer = _pair(tmp_path)

        class _Broken(_Controls):
            def step_once(self):
                raise RuntimeError("controls on fire")

        poller, controls = self._poller(agent, controls=_Broken())
        viewer.send("step", target=agent.run_id)
        viewer.send("replay", target=agent.run_id)
        with caplog.at_level("WARNING"):
            assert poller.drain() == 1  # the replay still lands
        assert controls.calls == ["restart"]
        agent.close()

    def test_rejected_restore_is_contained(self, tmp_path, caplog):
        agent, viewer = _pair(tmp_path)

        class _NoRestore(_Controls):
            def restore_theory(self, record):
                raise ValueError("no theory restorer wired")

        poller, _controls = self._poller(agent, controls=_NoRestore())
        viewer.send("load_theory", target=agent.run_id, record={})
        with caplog.at_level("WARNING"):
            assert poller.drain() == 0
        assert any("dispatch failed" in r.message for r in caplog.records)
        agent.close()

    def test_requires_a_tailing_store(self):
        with pytest.raises(TypeError, match="no tail"):
            CommandPoller(object(), _Controls())

    def test_requires_a_store_that_knows_its_run(self):
        class _NoRunId:
            def tail(self, channel, after_rowid):
                return []

            def push(self, channel, payload, *, emitter=None):
                pass

        with pytest.raises(TypeError, match="no run_id"):
            CommandPoller(_NoRunId(), _Controls())

    def test_thread_lifecycle(self, tmp_path):
        agent, viewer = _pair(tmp_path)
        poller, controls = self._poller(agent)
        poller._interval = 0.01
        poller.start()
        try:
            viewer.send("step", target=agent.run_id)
            import time

            deadline = time.time() + 2
            while not controls.calls and time.time() < deadline:
                time.sleep(0.005)
            assert controls.calls == ["step"]
        finally:
            poller.stop()
        agent.close()


class TestSteeringDescriptor:
    """The poller announces what it can serve, once per agent run, on the
    status lane — the viewer's only source for steerability and the form."""

    def _descriptors(self, agent):
        return [
            e["payload"]
            for e in agent.history("status")
            if e["payload"].get("kind") == "steering"
        ]

    def test_minimal_composition_serves_step_and_replay(self, tmp_path):
        agent, _ = _pair(tmp_path)
        CommandPoller(agent, _Controls()).drain()
        assert self._descriptors(agent) == [
            {
                "kind": "steering",
                "commands": ["step", "replay"],
                "feedback_fields": None,
            }
        ]
        agent.close()

    def test_capabilities_extend_the_listed_commands(self, tmp_path):
        agent, _ = _pair(tmp_path)
        CommandPoller(agent, _FullControls()).drain()
        (d,) = self._descriptors(agent)
        assert d["commands"] == ["step", "replay", "feedback", "load_theory"]
        assert d["feedback_fields"] == [{"key": "note", "label": "Note"}]
        agent.close()

    def test_announced_once_per_run_and_again_after_new_run(self, tmp_path):
        agent, _ = _pair(tmp_path)
        poller = CommandPoller(agent, _Controls())
        poller.drain()
        poller.drain()
        assert len(self._descriptors(agent)) == 1  # not per tick
        agent.new_run()
        poller.drain()  # run not minted yet: nothing to announce into
        agent.push("grace", {"kind": "run_manifest"}, emitter="grace")
        poller.drain()
        assert len(self._descriptors(agent)) == 1  # fresh run has its own
        agent.close()

    def test_lands_in_the_agents_run_not_a_steerers(self, tmp_path):
        agent, _viewer = _pair(tmp_path)
        CommandPoller(agent, _Controls()).drain()
        rows = [
            r for r in agent.tail("status", 0) if r["payload"].get("kind") == "steering"
        ]
        assert [r["run_id"] for r in rows] == [agent.run_id]
        assert rows[0]["emitter"] == "commands"
        agent.close()


class TestFailureReport:
    def test_rejected_command_becomes_a_row_in_the_agents_run(self, tmp_path):
        agent, viewer = _pair(tmp_path)

        class _Rejecting(_Controls):
            def submit_feedback(self, values):
                raise ValueError("'reason' must not be empty.")

        poller = CommandPoller(agent, _Rejecting())
        viewer.send("feedback", target=agent.run_id, values={})
        assert poller.drain() == 0
        failures = [
            e["payload"]
            for e in agent.history("status")
            if e["payload"].get("kind") == "command_failed"
        ]
        assert failures == [
            {
                "kind": "command_failed",
                "command": "feedback",
                "error": "'reason' must not be empty.",
            }
        ]
        agent.close()
