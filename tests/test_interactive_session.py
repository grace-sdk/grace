"""InteractiveSession: wiring order, run(loop) contract, modes. No env, no Dash."""

import threading
import time
from typing import ClassVar

import pytest

from grace.steering import InteractiveSession
from grace.steering.run_control import RunControls


class _FakeGrace:
    def __init__(self, seed=None):
        self.symbolic_reasoning = object()
        self.guard = type("G", (), {"notifier": object()})()
        self.seed = seed
        self.seed_calls = []
        self.new_runs = 0

    def new_run(self, extra=None):
        self.new_runs += 1

    def set_seed(self, seed):
        self.seed = seed
        self.seed_calls.append(seed)


class _SeedlessGrace:
    """A duck-typed agent without set_seed — restart must simply skip it."""

    def __init__(self):
        self.symbolic_reasoning = object()
        self.guard = type("G", (), {"notifier": object()})()


class _Handler:
    def submit(self, values):
        pass


def _wait_state(controls, state, timeout=2.0):
    """Wait for a blocked run-loop thread to reach `state` (e.g. the gate
    parking → "paused"). The gate sets that state synchronously before it
    blocks, so this is reliable; it stays a bounded poll only because a blocked
    thread cannot signal an Event about its own blocking."""
    deadline = time.time() + timeout
    while controls.run_state != state and time.time() < deadline:
        time.sleep(0.005)
    return controls.run_state == state


class TestConstruction:
    def test_feedback_handler_kwarg_removed(self):
        # Feedback is derived from the SR (update + update_fields), never passed.
        with pytest.raises(TypeError):
            InteractiveSession(_FakeGrace(), feedback_handler=object())

    def test_view_kwarg_removed(self):
        # The session holds no frontend: viewers live in their own process.
        with pytest.raises(TypeError):
            InteractiveSession(_FakeGrace(), view=object())

    def test_always_starts_paused(self):
        # One run mode: every interactive run starts stopped (pause-pending).
        assert InteractiveSession(_FakeGrace()).controls.run_state == "pause_requested"

    def test_mode_kwarg_removed(self):
        with pytest.raises(TypeError):
            InteractiveSession(_FakeGrace(), mode="continuous")


class TestRun:
    def test_run_invokes_loop_once_with_own_controls(self):
        session = InteractiveSession(_FakeGrace())
        session.controls.shutdown()  # pre-armed: run() returns at loop completion
        seen = []
        session.run(lambda controls: seen.append(controls))  # loop ignores the gate
        assert seen == [session.controls]

    def test_run_rejects_non_callable(self):
        session = InteractiveSession(_FakeGrace())
        with pytest.raises(TypeError, match="loop function"):
            session.run(42)

    def test_warns_when_loop_never_calls_the_gate(self, caplog):
        session = InteractiveSession(_FakeGrace())
        # Pre-armed shutdown: the terminal park returns immediately once the
        # loop completes, so the synchronous run() call comes back.
        session.controls.shutdown()
        with caplog.at_level("WARNING"):
            session.run(lambda controls: None)
        assert any("never called" in r.message for r in caplog.records)

    def test_gate_parks_and_play_releases_inside_user_loop(self):
        session = InteractiveSession(_FakeGrace())
        controls: RunControls = session.controls
        cond = threading.Condition()
        count = [0]

        def my_loop(c):
            for _ in range(1000):
                c.wait_if_paused()
                with cond:
                    count[0] += 1
                    cond.notify_all()
                time.sleep(0.002)  # pace the loop so the test can Stop it mid-run

        def wait_count(n, timeout=2.0):
            with cond:
                return cond.wait_for(lambda: count[0] >= n, timeout)

        threading.Thread(target=session.run, args=(my_loop,), daemon=True).start()
        # Starts stopped: parks at the first gate before any decision.
        assert _wait_state(controls, "paused")
        assert count[0] == 0
        controls.resume()  # Play → runs
        assert wait_count(1)
        controls.request_pause()  # Stop → re-parks
        assert _wait_state(controls, "paused")
        frozen = count[0]
        with cond:  # provably parked: does not advance while paused
            advanced = cond.wait_for(lambda: count[0] > frozen, 0.15)
        assert not advanced and controls.run_state == "paused"

    def test_restart_re_invokes_loop_and_opens_a_new_run(self):
        grace = _FakeGrace()
        session = InteractiveSession(grace)
        controls = session.controls
        controls.shutdown()  # pre-armed: run() returns once the re-run completes
        invocations = [0]

        cond = threading.Condition()

        def my_loop(c):
            with cond:
                invocations[0] += 1
                cond.notify_all()
            c.wait_if_paused()  # first invocation restarts here; second plays through

        def driver():
            # first invocation parks at its gate → restart → second invocation
            _wait_state(controls, "paused")
            controls.request_restart()
            # wait for the re-invocation before watching for the second park —
            # otherwise we could observe the stale "paused" from the first park
            # (before the gate processes the restart) and resume too early.
            with cond:
                cond.wait_for(lambda: invocations[0] >= 2, 2)
            _wait_state(controls, "paused")  # second invocation re-parks
            controls.resume()  # let it finish

        threading.Thread(target=driver, daemon=True).start()
        session.run(my_loop)
        assert invocations[0] == 2  # loop re-invoked from the top
        assert grace.new_runs == 1  # fresh run on restart

    def test_loop_completion_parks_finished_and_restart_reinvokes(self):
        grace = _FakeGrace()
        session = InteractiveSession(grace)
        controls = session.controls
        invocations = [0]

        def my_loop(c):
            invocations[0] += 1
            c.wait_if_paused()  # the run's one decision

        t = threading.Thread(target=session.run, args=(my_loop,), daemon=True)
        t.start()
        assert _wait_state(controls, "paused")
        controls.step_once()  # decision runs → loop returns
        assert _wait_state(controls, "finished")  # terminal park: page stays served
        assert invocations[0] == 1
        controls.request_restart()  # the one active control here
        assert _wait_state(controls, "paused")  # re-invoked, parked at decision 1
        assert invocations[0] == 2
        assert grace.new_runs == 1  # fresh run between runs
        controls.step_once()
        assert _wait_state(controls, "finished")
        controls.shutdown()  # end the session
        t.join(timeout=2)
        assert not t.is_alive()


class TestRestartReseeding:
    """Restart is a FRESH episode: the session re-seeds the agent's SDK
    randomness at every episode boundary, so internal stochastic state (e.g.
    the inference engine's tie-break commitment, cleared by set_seed) cannot
    leak from one episode into its replay."""

    def _run_one_restart(self, grace):
        """Drive one finished run → Restart → finish; return the session."""
        session = InteractiveSession(grace)
        controls = session.controls
        t = threading.Thread(
            target=session.run,
            args=(lambda c: c.wait_if_paused(),),
            daemon=True,
        )
        t.start()
        assert _wait_state(controls, "paused")
        controls.step_once()
        assert _wait_state(controls, "finished")
        controls.request_restart()
        assert _wait_state(controls, "paused")
        controls.shutdown()
        controls.resume()  # release the parked gate so the thread can exit
        t.join(timeout=2)
        assert not t.is_alive()

    def test_unseeded_agent_gets_a_fresh_random_seed_per_restart(self):
        grace = _FakeGrace(seed=None)
        self._run_one_restart(grace)
        assert len(grace.seed_calls) == 1  # one restart → one re-seed
        assert isinstance(grace.seed_calls[0], int)

    def test_seeded_agent_advances_deterministically(self):
        grace = _FakeGrace(seed=41)
        self._run_one_restart(grace)
        assert grace.seed_calls == [42]  # base + 1: reproducible replay

    def test_agent_without_set_seed_is_skipped(self):
        self._run_one_restart(_SeedlessGrace())  # no AttributeError anywhere


class _StatusStore:
    def __init__(self):
        self.rows = []

    def push(self, channel, payload, *, emitter=None):
        self.rows.append((channel, dict(payload), emitter))


class _NewRunGrace(_FakeGrace):
    def __init__(self):
        super().__init__()
        self.new_runs = 0

    def new_run(self, extra=None):
        self.new_runs += 1


class TestStatusEvents:
    def test_gate_transitions_become_status_rows(self):
        grace = _FakeGrace()
        grace.store = _StatusStore()
        session = InteractiveSession(grace)
        session.controls.shutdown()
        session.run(lambda controls: None)  # loop returns; terminal park ends
        assert grace.store.rows == [
            ("status", {"kind": "status", "state": "finished"}, "gate")
        ]

    def test_replay_from_paused_ends_the_run_cleanly(self):
        """Regression (Lisa's smoke run): a run left via Replay must not read
        as crashed — the session records its clean end before the new run."""
        grace = _NewRunGrace()
        grace.store = _StatusStore()
        session = InteractiveSession(grace)
        controls = session.controls
        controls.shutdown()  # the second invocation's return ends the session

        calls = [0]

        def my_loop(c):
            calls[0] += 1
            if calls[0] == 1:
                c.wait_if_paused()  # parked → replay raises here

        def driver():
            _wait_state(controls, "paused")
            controls.request_restart()

        threading.Thread(target=driver, daemon=True).start()
        session.run(my_loop)
        states = [(p["state"], p.get("via")) for _, p, _ in grace.store.rows]
        i = states.index(("finished", "replay"))
        assert states[i - 1] == ("paused", None)  # the replayed run's last state
        assert grace.new_runs == 1  # ...then the fresh run

    def test_no_store_no_wiring(self):
        session = InteractiveSession(_FakeGrace())
        session.controls.shutdown()
        session.run(lambda controls: None)  # must simply not crash


class TestRestartRouting:
    def test_prefers_grace_new_run(self):
        grace = _NewRunGrace()
        InteractiveSession(grace)._open_new_run()
        assert grace.new_runs == 1

    def test_duck_agents_get_their_sr_rearmed(self):
        class _SR:
            resets = 0

            def reset_episode(self):
                self.resets += 1

        grace = _SeedlessGrace()  # no new_run
        grace.symbolic_reasoning = _SR()
        InteractiveSession(grace)._open_new_run()
        assert grace.symbolic_reasoning.resets == 1


class TestTheoryRestorerWiring:
    """The session installs the restore pipe iff the SR declares the
    capability; the record reaches replace_theory with the operator origin."""

    class _RestorableSR:
        supports_replace_theory = True

        def __init__(self):
            self.replaced = []

        def replace_theory(self, record, *, origin="programmatic"):
            self.replaced.append((record, origin))

    def test_capable_sr_gets_the_pipe(self):
        grace = _FakeGrace()
        grace.symbolic_reasoning = self._RestorableSR()
        session = InteractiveSession(grace)
        assert session.controls.restore_available
        t = threading.Thread(target=session.controls.wait_if_paused, daemon=True)
        t.start()
        assert _wait_state(session.controls, "paused")
        session.controls.restore_theory({"reasons": []})
        assert grace.symbolic_reasoning.replaced == [
            ({"reasons": []}, "operator_restore")
        ]

    def test_vetoing_sr_gets_no_pipe(self):
        grace = _FakeGrace()
        sr = self._RestorableSR()
        sr.supports_replace_theory = False  # method present, capability vetoed
        grace.symbolic_reasoning = sr
        assert not InteractiveSession(grace).controls.restore_available

    def test_sr_without_the_method_gets_no_pipe(self):
        session = InteractiveSession(_FakeGrace())
        assert not session.controls.restore_available


class TestFeedbackWiring:
    """The session wires feedback iff the SR can update, declares an operator
    form and offers feedback; the form values go straight to sr.update."""

    FIELDS: ClassVar[list[dict[str, str]]] = [
        {"key": "premise", "label": "Premise"},
        {"key": "conclusion", "label": "Conclusion"},
    ]

    class _UpdatableSR:
        offers_feedback = True

        def __init__(self, fields):
            self.update_fields = fields
            self.updates = []

        def update(self, record, *, origin="programmatic"):
            self.updates.append((record, origin))

    def _session(self, sr):
        grace = _FakeGrace()
        grace.symbolic_reasoning = sr
        return InteractiveSession(grace)

    def test_capable_sr_gets_the_pipe_and_its_form(self):
        sr = self._UpdatableSR(self.FIELDS)
        session = self._session(sr)
        assert session.controls.feedback_available
        assert session.controls.feedback_fields == self.FIELDS
        t = threading.Thread(target=session.controls.wait_if_paused, daemon=True)
        t.start()
        assert _wait_state(session.controls, "paused")
        session.controls.submit_feedback({"premise": "p", "conclusion": "c"})
        assert sr.updates == [
            ({"premise": "p", "conclusion": "c"}, "operator_feedback")
        ]

    def test_no_form_no_feedback(self):
        assert not self._session(self._UpdatableSR(None)).controls.feedback_available

    def test_opted_out_sr_gets_no_feedback(self):
        sr = self._UpdatableSR(self.FIELDS)
        sr.offers_feedback = False  # build_sr(..., feedback=False)
        assert not self._session(sr).controls.feedback_available

    def test_sr_without_update_gets_no_feedback(self):
        class _FormOnly:
            update_fields = TestFeedbackWiring.FIELDS

        assert not self._session(_FormOnly()).controls.feedback_available
