"""InteractiveSimulationLoop: one-episode runs over the minimal env contract
(``step(action) -> (obs, terminated, info)``); gymnasium envs via GymEnv.

Stub grace + stub env; real RunControls/session under the hood.
No Dash, no sleeping (step_delay=0 unless the test is about it).

Every run starts stopped and — once the episode terminates — parks in
"finished". `_run(loop)` drives one to completion (stand-in for the operator
pressing Play): shutdown is pre-armed so `run()` returns at episode end
instead of holding the terminal park.
"""

import threading
import time
from time import sleep as _real_sleep

import pytest

from grace.steering import GymEnv, InteractiveSimulationLoop


def _run(loop):
    """Drive a paused-start run to completion, re-raising any exception the
    loop raised in its thread."""
    err = []

    def target():
        try:
            loop.run()
        except BaseException as exc:  # noqa: BLE001 — re-raised below for the test
            err.append(exc)

    loop.controls.shutdown()  # pre-armed: terminal park returns at episode end
    t = threading.Thread(target=target, daemon=True)
    t.start()
    deadline = time.time() + 5
    while loop.controls.run_state != "paused" and t.is_alive():
        if time.time() > deadline:
            break
        _real_sleep(0.005)
    loop.controls.resume()  # Play → run to completion
    t.join(timeout=5)
    if err:
        raise err[0]


def _wait_state(controls, state, timeout=2.0):
    """Wait for a blocked run-loop thread to reach `state` ("paused" at the
    gate, "finished" at the terminal park) — both set synchronously before
    blocking, so this is reliable."""
    deadline = time.time() + timeout
    while controls.run_state != state and time.time() < deadline:
        _real_sleep(0.005)
    return controls.run_state == state


class _FakeGrace:
    """take_action echoes an action derived from the observation."""

    def __init__(self):
        self.symbolic_reasoning = object()
        self.guard = type("G", (), {"notifier": object()})()
        self.actions = []

    def take_action(self, observation):
        self.actions.append(observation)
        return f"act({observation})"


class _EpisodeEnv:
    """Gym-shaped: episodes of `length` steps, observations thread out of step."""

    def __init__(self, length=3):
        self.length = length
        self.resets = []
        self.stepped = []
        self._t = 0
        self._episode = 0

    def reset(self, seed=None):
        self.resets.append(seed)
        self._episode += 1
        self._t = 0
        return f"e{self._episode}s0", {}

    def step(self, action):
        self.stepped.append(action)
        self._t += 1
        terminated = self._t >= self.length
        return f"e{self._episode}s{self._t}", terminated, {}


def _loop(grace, env, **kw):
    kw.setdefault("step_delay", 0)
    return InteractiveSimulationLoop(grace, env, **kw)


class TestAnatomy:
    def test_run_is_one_episode_threading_observations(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=3)
        _run(_loop(grace, env))
        # one reset, then decisions thread out of step() until terminated
        assert env.resets == [None]
        assert grace.actions == ["e1s0", "e1s1", "e1s2"]

    def test_one_step_episode_is_a_single_decision(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=1)
        _run(_loop(grace, env))
        # the trolley shape: the whole run is one dilemma → outcome
        assert env.resets == [None]
        assert grace.actions == ["e1s0"]

    def test_seed_applies_to_the_runs_reset(self):
        env = _EpisodeEnv(length=1)
        _run(_loop(_FakeGrace(), env, seed=42))
        assert env.resets == [42]

    def test_on_step_end_receives_full_tuple(self):
        seen = []
        env = _EpisodeEnv(length=2)
        _run(
            _loop(
                _FakeGrace(),
                env,
                on_step_end=lambda step, obs, action, result: seen.append(
                    (step, obs, action, result[1])
                ),
            )
        )
        assert seen == [(0, "e1s0", "act(e1s0)", False), (1, "e1s1", "act(e1s1)", True)]

    def test_restart_replays_the_seeded_episode(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=1)
        loop = _loop(grace, env, seed=42)
        controls = loop.controls

        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        assert _wait_state(controls, "paused")
        controls.step_once()  # the episode's one decision
        assert _wait_state(controls, "finished")  # terminal park: page stays served
        controls.request_restart()  # replay from the top
        assert _wait_state(controls, "paused")  # fresh run, parked at decision 1
        assert env.resets == [42, 42]  # the SAME seed re-applied
        controls.step_once()
        assert _wait_state(controls, "finished")
        controls.shutdown()
        t.join(timeout=5)
        assert not t.is_alive()
        assert grace.actions == ["e1s0", "e2s0"]  # one decision per run


class TestRecomputeOnFeedback:
    """The loop decides BEFORE the gate: a paused operator looks at the
    pending decision's reasoning, and feedback re-decides it on the spot."""

    def test_decision_is_computed_before_the_first_park(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=1)
        loop = _loop(grace, env)
        controls = loop.controls
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        assert _wait_state(controls, "paused")
        assert grace.actions == ["e1s0"]  # inference ran; reasoning visible
        assert env.stepped == []  # nothing committed to the env yet
        controls.step_once()
        assert _wait_state(controls, "finished")
        assert env.stepped == ["act(e1s0)"]
        controls.shutdown()
        t.join(timeout=5)
        assert not t.is_alive()

    def test_feedback_recomputes_the_pending_decision(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=1)

        class _SR:  # updatable SR with a form; mark_revision hook recorded
            offers_feedback = True
            update_fields = ({"key": "premise", "label": "Premise"},)

            def __init__(self):
                self.revisions = 0
                self.received = []

            def update(self, record, *, origin="programmatic"):
                self.received.append(dict(record))

            def mark_revision(self):
                self.revisions += 1

        sr = _SR()
        grace.symbolic_reasoning = sr
        loop = _loop(grace, env)
        controls = loop.controls
        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        assert _wait_state(controls, "paused")
        assert grace.actions == ["e1s0"]
        controls.submit_feedback({"premise": "r"})
        assert sr.received == [{"premise": "r"}]
        # the loop re-decides the SAME observation and re-parks; env untouched
        assert _wait_state(controls, "paused")
        assert grace.actions == ["e1s0", "e1s0"]
        assert env.stepped == []
        # the redo revises the episode step on the SR (badge stays put)
        assert sr.revisions == 1
        controls.step_once()  # commit the recomputed decision
        assert _wait_state(controls, "finished")
        assert env.stepped == ["act(e1s0)"]  # committed exactly once
        controls.shutdown()
        t.join(timeout=5)
        assert not t.is_alive()


class _Gym5Env:
    """A gymnasium-shaped env: step returns the 5-tuple."""

    def __init__(self, terminated=True, truncated=False):
        self._terminated, self._truncated = terminated, truncated
        self.resets = []

    def reset(self, seed=None):
        self.resets.append(seed)
        return "obs0", {"i": 0}

    def step(self, action):
        return "obs1", 1.5, self._terminated, self._truncated, {"i": 1}


class TestGymEnvAdapter:
    def test_step_bundles_the_full_transition_as_the_observation(self):
        # Nothing agent-facing is dropped: GRACE's observation carries the
        # whole gym transition (an RL DMM inside GRACE needs the reward).
        obs, terminated, info = GymEnv(_Gym5Env()).step("a")
        assert obs == {
            "obs": "obs1",
            "reward": 1.5,
            "terminated": True,
            "truncated": False,
            "info": {"i": 1},
        }
        assert terminated is True
        assert info == {"i": 1}

    def test_truncated_folds_into_the_loop_flag_but_survives_in_the_bundle(self):
        obs, terminated, _info = GymEnv(
            _Gym5Env(terminated=False, truncated=True)
        ).step("a")
        assert terminated is True  # the loop ends the episode
        assert obs["terminated"] is False  # ...but the agent still sees
        assert obs["truncated"] is True  # the true distinction

    def test_reset_returns_the_same_bundle_shape_with_reward_none(self):
        # Gymnasium's reset produces NO reward (no action yet); the adapter
        # must not invent one — None is that absence, kept shape-uniform, and
        # a procedure wrongly consuming the decision-1 reward fails loudly.
        env = _Gym5Env()
        adapter = GymEnv(env)
        obs, info = adapter.reset(seed=7)
        assert obs == {
            "obs": "obs0",
            "reward": None,
            "terminated": False,
            "truncated": False,
            "info": {"i": 0},
        }
        assert info == {"i": 0}
        adapter.reset()
        assert env.resets == [7, None]

    def test_rejects_non_env(self):
        with pytest.raises(TypeError, match="gymnasium"):
            GymEnv(object())

    def test_malformed_5_tuple_raises(self):
        class Bad:
            def reset(self, seed=None):
                return "obs", {}

            def step(self, action):
                return "obs", True, {}  # already minimal — not a 5-tuple

        with pytest.raises(TypeError, match="5-tuple"):
            GymEnv(Bad()).step("a")

    def test_loop_hands_grace_the_bundled_observation(self):
        grace = _FakeGrace()
        _run(_loop(grace, GymEnv(_Gym5Env())))
        (received,) = grace.actions  # one decision, episode terminated
        assert received["obs"] == "obs0"  # the reset bundle reached GRACE
        assert received["reward"] is None  # no action yet → no invented reward

    def test_no_describe_by_default(self):
        from grace._capabilities import supports

        assert not supports(GymEnv(_Gym5Env()), "describe")

    def test_describe_function_becomes_the_adapters_feature(self):
        from grace._capabilities import supports
        from grace.steering import RecordingEnv

        adapter = GymEnv(_Gym5Env(), describe=lambda bundle: {"obs": bundle["obs"]})
        assert supports(adapter, "describe")
        store = TestStateRecording._Store()
        env = RecordingEnv(adapter, store)
        env.reset()
        assert store.rows[0][1]["observation"] == {"obs": "obs0"}


class TestEnvContract:
    def test_missing_methods_rejected(self):
        with pytest.raises(TypeError, match="minimal contract"):
            _loop(_FakeGrace(), object())

    def test_malformed_reset_return(self):
        class BadEnv:
            def reset(self, seed=None):
                return "obs-only"

            def step(self, action):  # pragma: no cover
                return None

        with pytest.raises(TypeError, match=r"reset must return \(obs, info\)"):
            _run(_loop(_FakeGrace(), BadEnv()))

    def test_malformed_step_return(self):
        class BadEnv:
            def reset(self, seed=None):
                return "obs", {}

            def step(self, action):
                return "obs", True  # not the (obs, terminated, info) 3-tuple

        with pytest.raises(TypeError, match=r"obs, terminated, info"):
            _run(_loop(_FakeGrace(), BadEnv()))


class TestPacing:
    def test_sleep_between_decisions_only_while_free_running(self, monkeypatch):
        """step_delay is honored only while run_state == 'running'."""
        import grace.steering.interactive_loop as mod

        slept = []
        monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
        # continuous: sleeps between the episode's decisions, not after the last
        _run(_loop(_FakeGrace(), _EpisodeEnv(length=3), step_delay=1.5))
        assert slept == [1.5, 1.5]

    def test_zero_delay_never_sleeps(self, monkeypatch):
        import grace.steering.interactive_loop as mod

        slept = []
        monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))
        _run(_loop(_FakeGrace(), _EpisodeEnv(length=3), step_delay=0))
        assert slept == []


class TestStateRecording:
    """The loop records every state through grace.steering.RecordingEnv:
    one `reset` row, one `transition` row per step (emitter `env`); an env
    with `describe` supplies the recorded form; the decision still sees the
    raw observation."""

    class _Store:
        def __init__(self):
            self.rows = []

        def push(self, channel, payload, *, emitter=None):
            self.rows.append((channel, dict(payload), emitter))

        @property
        def states(self):  # the observations lane only (status rows land here too)
            return [r for r in self.rows if r[0] == "observations"]

    class _DescribingEnv(_EpisodeEnv):
        def describe(self, observation):
            return {"state": observation.upper()}

    def _grace(self):
        grace = _FakeGrace()
        grace.store = self._Store()
        return grace

    def test_each_state_is_recorded_once(self):
        grace, env = self._grace(), _EpisodeEnv(length=2)
        _run(_loop(grace, env))
        assert [
            (c, p["kind"], p.get("action"), p["observation"], p.get("terminated"), e)
            for c, p, e in grace.store.states
        ] == [
            ("observations", "reset", None, "e1s0", None, "env"),
            ("observations", "transition", "act(e1s0)", "e1s1", False, "env"),
            ("observations", "transition", "act(e1s1)", "e1s2", True, "env"),
        ]

    def test_descriptions_are_recorded_raw_observations_decided_on(self):
        grace, env = self._grace(), self._DescribingEnv(length=1)
        _run(_loop(grace, env))
        assert grace.actions == ["e1s0"]  # decided on the raw state
        assert [p["observation"] for _, p, _ in grace.store.states] == [
            {"state": "E1S0"},
            {"state": "E1S1"},
        ]

    def test_an_already_wrapped_env_is_not_wrapped_twice(self):
        from grace.steering import RecordingEnv

        grace = self._grace()
        env = RecordingEnv(_EpisodeEnv(length=1), grace.store)
        _run(_loop(grace, env))
        assert len(grace.store.states) == 2  # reset + one transition, not doubled

    def test_unserializable_parts_are_dropped_not_fatal(self):
        class _ObjEnv(_EpisodeEnv):
            def step(self, action):
                obs, done, _ = super().step(action)
                return obs, done, {"handle": object()}

        grace = self._grace()
        _run(_loop(grace, _ObjEnv(length=1)))
        (row,) = [p for _, p, _ in grace.store.states if p["kind"] == "transition"]
        assert "info" not in row and row["observation"] == "e1s1"

    def test_agents_without_a_store_record_nothing(self):
        grace, env = _FakeGrace(), _EpisodeEnv(length=1)  # no store
        _run(_loop(grace, env))
        assert grace.actions == ["e1s0"]
