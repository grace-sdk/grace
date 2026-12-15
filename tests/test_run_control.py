"""RunControls: gate semantics, step/recompute tickets, feedback pipe. No Dash, no env."""

import contextlib
import threading
import time

import pytest

from grace.steering.run_control import RunControls, _RestartRun


class _Worker:
    """Drives the gate from a background thread, counting released decisions.

    Signals each release through a `Condition`, so tests block on it
    deterministically (`wait_count`) instead of sleep-polling a counter."""

    def __init__(self, controls):
        self.controls = controls
        self._cond = threading.Condition()
        self.count = 0
        self._stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop:
            self.controls.wait_if_paused()
            if self._stop:
                return
            with self._cond:
                self.count += 1
                self._cond.notify_all()

    def start(self):
        self.thread.start()
        return self

    def wait_count(self, n, timeout=2.0):
        """Block until at least `n` decisions have been released. Deterministic
        — returns True as soon as the worker notifies, no polling."""
        with self._cond:
            return self._cond.wait_for(lambda: self.count >= n, timeout)

    def stalls_at(self, n, settle=0.15):
        """Assert the worker is parked at exactly `n`: it must not advance past
        `n` within `settle`. An inherent bounded wait — you cannot prove a
        thread is blocked, only that it hasn't progressed."""
        with self._cond:
            advanced = self._cond.wait_for(lambda: self.count > n, settle)
        return not advanced and self.count == n

    def stop(self):
        self._stop = True
        self.controls.resume()
        self.controls.step_once()
        self.thread.join(timeout=2)


def _wait_until(pred, timeout=2.0):
    """Wait for a state transition of a *blocked* thread (e.g. the gate parking
    → run_state == "paused"). The gate sets that state synchronously before it
    blocks, so this is reliable; it stays a bounded poll only because a blocked
    thread cannot signal an Event about its own blocking."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


class TestGate:
    def test_passthrough_while_running(self):
        c = RunControls()
        c.wait_if_paused()  # returns immediately
        assert c.run_state == "running"

    def test_pause_parks_and_resume_releases(self):
        c = RunControls()
        w = _Worker(c).start()
        assert w.wait_count(1)
        c.request_pause()
        assert _wait_until(lambda: c.run_state == "paused")  # provably parked
        frozen = w.count
        assert w.stalls_at(frozen)  # does not advance while parked
        c.resume()
        assert w.wait_count(frozen + 1)
        w.stop()

    def test_pause_idempotent_resume_noop_outside_paused(self):
        c = RunControls()
        c.request_pause()
        c.request_pause()
        assert c.run_state == "pause_requested"
        c.resume()  # no-op: not yet parked ("Stopping…" must finish the step)
        assert c.run_state == "pause_requested"

    def test_start_paused_parks_the_first_gate_call(self):
        c = RunControls(start_paused=True)
        w = _Worker(c).start()
        assert w.stalls_at(0)  # never releases decision 1
        assert c.run_state == "paused"
        w.stop()


class TestStepTicket:
    def test_n_tickets_release_exactly_n_decisions(self):
        c = RunControls(start_paused=True)
        w = _Worker(c).start()
        assert _wait_until(lambda: c.run_state == "paused")
        for i in range(5):
            c.step_once()
            assert w.wait_count(i + 1), (w.count, i)
            assert _wait_until(lambda: c.run_state == "paused")
        assert w.stalls_at(5)  # no lost pulses, no extra releases
        w.stop()

    def test_step_once_noop_unless_paused(self):
        c = RunControls()
        c.step_once()  # running: no-op
        assert c.run_state == "running"
        c.request_pause()
        c.step_once()  # pause_requested: no-op (not parked yet)
        assert c.run_state == "pause_requested"


class TestRestart:
    def test_request_restart_raises_from_the_parked_gate_and_reparks(self):
        c = RunControls(start_paused=True)
        raised = threading.Event()

        def worker():
            try:
                c.wait_if_paused()
            except _RestartRun:
                raised.set()

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.request_restart()
        assert raised.wait(2)  # deterministic: the gate raised _RestartRun
        t.join(timeout=2)
        assert c.run_state == "pause_requested"  # re-parks at decision 1

    def test_request_restart_noop_unless_parked(self):
        c = RunControls()
        c.request_restart()  # running: no-op
        assert c.run_state == "running"
        c.wait_if_paused()  # must not raise
        c.request_pause()
        c.request_restart()  # pause_requested (not parked): no-op
        assert c.run_state == "pause_requested"


class TestFinished:
    def _park_finished(self, c):
        """Run wait_restart on a worker thread; return (thread, directives)."""
        directives = []
        t = threading.Thread(
            target=lambda: directives.append(c.wait_restart()), daemon=True
        )
        t.start()
        assert _wait_until(lambda: c.run_state == "finished")
        return t, directives

    def test_restart_releases_the_terminal_park_and_reparks(self):
        c = RunControls()
        t, directives = self._park_finished(c)
        c.request_restart()
        t.join(timeout=2)
        assert directives == ["restart"]
        assert c.run_state == "pause_requested"  # re-run parks at decision 1

    def test_shutdown_releases_the_terminal_park(self):
        c = RunControls()
        t, directives = self._park_finished(c)
        c.shutdown()
        t.join(timeout=2)
        assert directives == ["shutdown"]

    def test_prearmed_shutdown_returns_immediately(self):
        c = RunControls()
        c.shutdown()  # armed before the run ever finishes
        assert c.wait_restart() == "shutdown"  # no park, no other thread needed

    def test_only_restart_acts_at_finished(self):
        c = RunControls()
        t, directives = self._park_finished(c)
        c.resume()  # no-op: nothing to resume
        c.step_once()  # no-op: no more decisions
        assert c.run_state == "finished" and not directives

        class H:
            def submit(self, values):  # pragma: no cover - must not be reached
                raise AssertionError

        c.set_feedback(H().submit)
        with pytest.raises(ValueError, match="only accepted while"):
            c.submit_feedback({})  # feedback stays paused-only
        c.request_restart()
        t.join(timeout=2)
        assert directives == ["restart"]


class TestFeedback:
    def _park(self, c):
        t = threading.Thread(target=c.wait_if_paused, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        return t

    def test_rejects_without_handler(self):
        c = RunControls(start_paused=True)
        self._park(c)
        with pytest.raises(ValueError, match="no feedback wired"):
            c.submit_feedback({})

    def test_rejects_unless_paused(self):
        c = RunControls()

        class H:
            def submit(self, values):  # pragma: no cover - must not be reached
                raise AssertionError

        c.set_feedback(H().submit)
        with pytest.raises(ValueError, match="only accepted while"):
            c.submit_feedback({})

    def test_forwards_values_and_propagates_handler_errors(self):
        c = RunControls(start_paused=True)
        got = {}

        class H:
            def submit(self, values):
                got.update(values)
                if values.get("boom"):
                    raise ValueError("invalid input")

        c.set_feedback(H().submit)
        assert c.feedback_available
        self._park(c)
        with pytest.raises(ValueError, match="invalid input"):
            c.submit_feedback({"boom": "1"})
        assert c.run_state == "paused"  # still paused after errors
        assert c.feedback_allowed  # a rejected submission spends nothing
        got.clear()
        c.submit_feedback({"reason": "r"})
        assert got == {"reason": "r"}

    def test_feedback_available_flag(self):
        c = RunControls()
        assert not c.feedback_available

    def test_fields_travel_with_the_pipe(self):
        c = RunControls()
        c.set_feedback(lambda values: None, [{"key": "premise", "label": "Premise"}])
        assert c.feedback_fields == [{"key": "premise", "label": "Premise"}]


class TestOneFeedbackPerPark:
    """A successful feedback spends the park's feedback until the run
    advances (Step / resume) or restarts; the spend is reported to the state
    listener as ("paused", "feedback")."""

    def _parked(self):
        c = RunControls(start_paused=True)
        c.set_feedback(lambda values: None)
        seen = []
        c.set_state_listener(lambda state, via: seen.append((state, via)))
        w = _Worker(c).start()
        assert _wait_until(lambda: c.run_state == "paused")
        return c, w, seen

    def test_second_feedback_on_the_same_park_is_rejected(self):
        c, w, seen = self._parked()
        c.submit_feedback({"premise": "p"})
        assert not c.feedback_allowed
        assert ("paused", "feedback") in seen
        with pytest.raises(ValueError, match="already given"):
            c.submit_feedback({"premise": "q"})
        w.stop()

    def test_step_restores_it(self):
        c, w, _ = self._parked()
        c.submit_feedback({"premise": "p"})
        c.step_once()
        assert c.feedback_allowed
        w.stop()

    def test_restart_restores_it(self):
        c = RunControls(start_paused=True)
        c.set_feedback(lambda values: None)

        def gate():
            with contextlib.suppress(_RestartRun):  # the restart signal ends this gate
                c.wait_if_paused()

        t = threading.Thread(target=gate, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.submit_feedback({"premise": "p"})
        c.request_restart()
        assert c.feedback_allowed
        t.join(timeout=2)


class TestRecompute:
    """The recompute handshake: for compute-before-gate loops (opt-in via
    enable_recompute_on_feedback), a successful feedback releases the parked
    gate with "recompute" — the loop re-decides and re-parks."""

    class _H:
        def __init__(self, fail=False):
            self.fail = fail
            self.calls = 0

        def submit(self, values):
            self.calls += 1
            if self.fail:
                raise ValueError("invalid input")

    def test_feedback_releases_gate_with_recompute_then_reparks(self):
        c = RunControls(start_paused=True)
        c.set_feedback(self._H().submit)
        c.enable_recompute_on_feedback()
        signals = []
        cond = threading.Condition()

        def worker():  # gates until the first non-recompute release
            while True:
                s = c.wait_if_paused()
                with cond:
                    signals.append(s)
                    cond.notify_all()
                if s != "recompute":
                    return

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.submit_feedback({"reason": "r"})
        with cond:
            assert cond.wait_for(lambda: len(signals) == 1, 2)
        assert signals == ["recompute"]
        assert _wait_until(lambda: c.run_state == "paused")  # re-parked
        c.step_once()
        with cond:
            assert cond.wait_for(lambda: len(signals) == 2, 2)
        assert signals == ["recompute", "advance"]
        t.join(timeout=2)

    def test_feedback_rejected_while_recomputing(self):
        # Between the "recompute" release and the re-park the state is
        # "pause_requested" — the loop is mid-inference, so a second feedback
        # must be rejected until it is provably parked again.
        c = RunControls(start_paused=True)
        c.set_feedback(self._H().submit)
        c.enable_recompute_on_feedback()
        t = threading.Thread(target=c.wait_if_paused, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.submit_feedback({})
        t.join(timeout=2)  # gate released with "recompute"
        assert c.run_state == "pause_requested"
        with pytest.raises(ValueError, match="only accepted while"):
            c.submit_feedback({})

    def test_without_enable_feedback_leaves_the_run_parked(self):
        # Default behavior pinned: gate-before-compute loops must not have
        # their gate released by feedback.
        c = RunControls(start_paused=True)
        h = self._H()
        c.set_feedback(h.submit)
        w = _Worker(c).start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.submit_feedback({})
        assert h.calls == 1
        assert w.stalls_at(0)  # gate not released
        assert c.run_state == "paused"
        w.stop()

    def test_failed_handler_arms_no_ticket(self):
        c = RunControls(start_paused=True)
        c.set_feedback(self._H(fail=True).submit)
        c.enable_recompute_on_feedback()
        w = _Worker(c).start()
        assert _wait_until(lambda: c.run_state == "paused")
        with pytest.raises(ValueError, match="invalid input"):
            c.submit_feedback({})
        assert w.stalls_at(0)  # still parked; no recompute release
        assert c.run_state == "paused"
        w.stop()


class TestTheoryRestore:
    """The restore pipe shares feedback's safety contract: parked-only,
    failures leave the run untouched, success re-decides via recompute."""

    def _park(self, c):
        t = threading.Thread(target=c.wait_if_paused, daemon=True)
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        return t

    def test_rejects_without_restorer(self):
        c = RunControls(start_paused=True)
        assert not c.restore_available
        self._park(c)
        with pytest.raises(ValueError, match="no theory restorer"):
            c.restore_theory({})

    def test_rejects_unless_paused(self):
        # The race the pipe closes: a swap must never land mid-inference.
        c = RunControls()
        c.set_theory_restorer(lambda r: pytest.fail("must not be reached"))
        with pytest.raises(ValueError, match="only accepted while"):
            c.restore_theory({})

    def test_forwards_record_and_failure_leaves_run_parked(self):
        c = RunControls(start_paused=True)
        got = []

        def restorer(record):
            got.append(record)
            if record.get("bad"):
                raise ValueError("invalid record")

        c.set_theory_restorer(restorer)
        c.enable_recompute_on_feedback()
        w = _Worker(c).start()
        assert _wait_until(lambda: c.run_state == "paused")
        with pytest.raises(ValueError, match="invalid record"):
            c.restore_theory({"bad": True})
        assert w.stalls_at(0)  # no recompute ticket on failure
        assert c.run_state == "paused"
        assert got == [{"bad": True}]
        w.stop()

    def test_success_releases_gate_with_recompute(self):
        c = RunControls(start_paused=True)
        c.set_theory_restorer(lambda r: None)
        c.enable_recompute_on_feedback()
        result = []
        t = threading.Thread(
            target=lambda: result.append(c.wait_if_paused()), daemon=True
        )
        t.start()
        assert _wait_until(lambda: c.run_state == "paused")
        c.restore_theory({"reasons": []})
        t.join(timeout=2)
        assert result == ["recompute"]


class TestGateCallCounter:
    def test_counts_gate_calls(self):
        c = RunControls()
        assert c.gate_calls == 0
        c.wait_if_paused()
        c.wait_if_paused()
        assert c.gate_calls == 2


# ---------------------------------------------------------------------------
# State listener — activity transitions as observable events
# ---------------------------------------------------------------------------


class TestStateListener:
    def _parked_gate(self):
        """A gate thread parked at wait_if_paused, with a recording listener."""
        import threading
        import time

        controls = RunControls(start_paused=True)
        events: list = []
        controls.set_state_listener(lambda s, via: events.append((s, via)))
        advanced = threading.Event()

        def gate_loop():
            while True:
                controls.wait_if_paused()
                advanced.set()
                time.sleep(0.005)  # pace: a resumed gate must not spin hot

        threading.Thread(target=gate_loop, daemon=True).start()
        deadline = time.time() + 2
        while controls.run_state != "paused" and time.time() < deadline:
            time.sleep(0.005)
        assert controls.run_state == "paused"
        return controls, events, advanced

    def test_park_step_and_resume_transitions(self):
        import time

        controls, events, _advanced = self._parked_gate()
        assert events == [("paused", None)]
        controls.step_once()  # one decision: running(step), then re-park
        deadline = time.time() + 2
        while len(events) < 3 and time.time() < deadline:
            time.sleep(0.005)
        assert events[1] == ("running", "step")
        assert events[2] == ("paused", None)
        controls.resume()
        assert events[3] == ("running", "resume")
        controls.request_pause()  # re-park the daemon gate: no hot loop
        # outliving this test

    def test_finished_transition(self):
        controls = RunControls(start_paused=True)
        events: list = []
        controls.set_state_listener(lambda s, via: events.append((s, via)))
        controls.shutdown()  # pre-armed: wait_restart returns immediately
        assert controls.wait_restart() == "shutdown"
        assert events == [("finished", None)]

    def test_listener_exceptions_never_break_the_gate(self, caplog):
        controls = RunControls(start_paused=True)

        def broken(state, via):
            raise RuntimeError("listener on fire")

        controls.set_state_listener(broken)
        controls.shutdown()
        with caplog.at_level("WARNING"):
            assert controls.wait_restart() == "shutdown"  # survives the listener
        assert any("state listener failed" in r.message for r in caplog.records)
