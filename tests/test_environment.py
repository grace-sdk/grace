"""grace.steering.environment: recording env states — each exactly once, by
whoever drives the env, with the env's own readable form where it offers one."""

from __future__ import annotations

import logging

import pytest

from grace.steering import RecordingEnv, record_observation
from grace.storage import SqliteSession


class _Store:
    def __init__(self):
        self.rows = []

    def push(self, channel, payload, *, emitter=None):
        self.rows.append((channel, dict(payload), emitter))


class _Env:
    """One-shot-ish: two steps per episode, string states."""

    def __init__(self):
        self.t = 0
        self.preset = "fixed"

    def reset(self, seed=None):
        self.t = 0
        return "s0", {"seed": seed}

    def step(self, action):
        self.t += 1
        return f"s{self.t}", self.t >= 2, {"t": self.t}


class _DescribingEnv(_Env):
    def describe(self, observation):
        return {"state": observation.upper()}


class TestRecordObservation:
    def test_row_shape_lane_and_emitter(self):
        store = _Store()
        assert record_observation(
            store, "transition", {"a": 1}, action="go", terminated=False
        )
        assert store.rows == [
            (
                "observations",
                {
                    "kind": "transition",
                    "action": "go",
                    "terminated": False,
                    "observation": {"a": 1},
                },
                "env",
            )
        ]

    def test_unserializable_state_still_writes_the_row(self):
        store = _Store()
        assert not record_observation(store, "transition", object(), action="go")
        ((_, row, _),) = store.rows
        assert "observation" not in row and row["action"] == "go"

    def test_unserializable_fields_drop_action_falls_back_to_repr(self):
        store = _Store()
        record_observation(
            store, "transition", "s", action=object(), info={"h": object()}
        )
        ((_, row, _),) = store.rows
        assert "info" not in row and row["action"].startswith("<object")

    def test_store_failures_never_raise(self, caplog):
        class _Broken:
            def push(self, *a, **k):
                raise OSError("disk full")

        with caplog.at_level(logging.WARNING):
            record_observation(_Broken(), "reset", "s")
        assert any("observation record failed" in r.message for r in caplog.records)


class TestRecordingEnv:
    def test_records_each_state_once_and_returns_what_the_env_returns(self):
        store = _Store()
        env = RecordingEnv(_Env(), store)
        assert env.reset(seed=3) == ("s0", {"seed": 3})
        assert env.step("a") == ("s1", False, {"t": 1})
        assert env.step("b") == ("s2", True, {"t": 2})
        assert [
            (r["kind"], r.get("action"), r["observation"]) for _, r, _ in store.rows
        ] == [
            ("reset", None, "s0"),
            ("transition", "a", "s1"),
            ("transition", "b", "s2"),
        ]
        assert store.rows[-1][1]["terminated"] is True

    def test_describe_supplies_the_recorded_form(self):
        store = _Store()
        env = RecordingEnv(_DescribingEnv(), store)
        obs, _ = env.reset()
        assert obs == "s0"  # the caller still gets the raw observation
        assert store.rows[0][1]["observation"] == {"state": "S0"}

    def test_other_attributes_pass_through(self):
        env = RecordingEnv(_Env(), _Store())
        assert env.preset == "fixed"
        assert isinstance(env.env, _Env)

    def test_unserializable_states_warn_once(self, caplog):
        class _ObjEnv(_Env):
            def reset(self, seed=None):
                return object(), {}

            def step(self, action):
                return object(), False, {}

        store = _Store()
        env = RecordingEnv(_ObjEnv(), store)
        with caplog.at_level(logging.WARNING):
            env.reset()
            env.step("a")
            env.step("b")
        assert len(store.rows) == 3  # rows written regardless
        assert sum("describe(observation)" in r.message for r in caplog.records) == 1

    def test_rejects_non_envs_and_pushless_stores(self):
        with pytest.raises(TypeError, match="record_observation"):
            RecordingEnv(object(), _Store())
        with pytest.raises(TypeError, match="no push"):
            RecordingEnv(_Env(), object())

    def test_wrong_step_shape_is_a_friendly_error(self):
        class _Gymish(_Env):
            def step(self, action):
                return "s", 0.0, False, False, {}

        env = RecordingEnv(_Gymish(), _Store())
        with pytest.raises(TypeError, match=r"obs, terminated, info"):
            env.step("a")

    def test_rows_land_in_the_current_run_of_a_real_store(self, tmp_path):
        store = SqliteSession(str(tmp_path / "run.db"))
        env = RecordingEnv(_Env(), store)
        env.reset()
        env.step("a")
        assert [e["payload"]["kind"] for e in store.history("observations")] == [
            "reset",
            "transition",
        ]
        store.close()
