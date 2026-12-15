"""RunControls: the thread-safe channel between a run loop and any frontend.

The control plane of steering. Two threads meet here and nowhere else:
the run-loop thread calls `wait_if_paused()` (the gate) once per decision;
steering threads call `request_pause` / `resume` / `step_once` /
`request_restart` / `submit_feedback` / `restore_theory` (the command
poller does — but any frontend or test can).

States: "running" -> "pause_requested" -> "paused" -> "running", plus the
terminal "finished" (the loop returned; only Restart — or shutdown — leaves
it). "paused" is entered only by the gate itself and "finished" only by
`wait_restart` — the invariant feedback safety hangs on (see
`submit_feedback`): both mean the run-loop thread is provably parked here.

Recompute handshake (opt-in per loop): a loop that computes the decision
BEFORE its gate call may enable `enable_recompute_on_feedback()`. Then a
successful `submit_feedback` releases the parked gate with a one-shot
*recompute ticket* (symmetric to `step_once`'s step ticket): the gate
returns "recompute", the loop re-decides under the updated theory and
re-parks. Loops that gate before computing must NOT enable it — releasing
their gate on feedback would advance the run instead of re-deciding.

One feedback per park: a successful `submit_feedback` SPENDS the run's
feedback until it advances (`step_once` / `resume`) or restarts — the
recompute re-parks the gate, and stacking revision upon revision on one
decision is not what the control flow means. `feedback_allowed` reports it;
the state listener records it as ("paused", "feedback").
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any, Literal

logger = logging.getLogger(__name__)

# While parked, the gate wakes briefly at this interval instead of blocking
# forever in Event.wait(): keeps Ctrl-C responsive on every platform (Windows
# cannot interrupt an untimed wait). Costs ~4 no-op wakes/second, paused only.
_WAIT_SLICE_S = 0.25


class _RestartRun(BaseException):
    """Internal control-flow signal, not an error: raised by the gate when the
    operator requests a restart, caught by `InteractiveSession.run` to re-run
    the loop from the top.

    Derives from `BaseException` (like `KeyboardInterrupt`/`SystemExit`) so a
    user loop's ``try/except Exception`` cannot accidentally swallow it and
    silently turn a restart into a "continue". The gate contract: let it
    propagate — never wrap the gate in a bare ``except:`` / ``except
    BaseException:``.
    """


class RunControls:
    """State machine (running | pause_requested | paused | finished), gate,
    terminal park, feedback pipe.

    Requires: nothing.
    Optional: `start_paused=True` initializes pause-pending, so the first
    gate call parks before decision 1 (what `InteractiveSession` always
    does — every interactive run starts stopped); `set_feedback` to
    enable feedback.
    """

    def __init__(self, start_paused: bool = False) -> None:
        self._lock = threading.Lock()
        self._resume_event = threading.Event()
        self._step_ticket = False
        self._recompute_ticket = False
        self._recompute_on_feedback = False
        self._restart = False
        self._shutdown = False
        self._feedback_submit: Callable[[Mapping[str, Any]], None] | None = None
        self._feedback_fields: Any = None
        # Spent by a successful submit; cleared when the run advances or
        # restarts (see "One feedback per park" in the module docstring).
        self._feedback_spent = False
        self._theory_restorer: Callable[[Mapping[str, Any]], None] | None = None
        self._state_listener: Callable[[str, str | None], None] | None = None
        self._gate_calls = 0
        if start_paused:
            self._state = "pause_requested"  # first gate call parks
        else:
            self._state = "running"
            self._resume_event.set()  # gate passes through

    # ── run-loop thread only ────────────────────────────────────────────

    def wait_if_paused(self) -> Literal["advance", "recompute"]:
        """The gate. Call once per decision, at the step boundary.

        Fast path is one Event check — zero cost while running. On a pause
        request it flips the state to "paused" (the frontend shows Play /
        Step / Feedback / Restart only now, when the loop is provably parked
        here), then waits outside the lock until `resume` / `step_once` /
        `request_restart`. The re-check loop makes an instant re-pause after
        resume converge instead of racing.

        Returns "advance" (proceed with the decision) — or "recompute" when
        a feedback submission released the gate (see the recompute handshake
        in the module docstring): the loop must re-decide under the updated
        theory and call the gate again, not advance the run. Loops that gate
        before computing never see "recompute" and may ignore the return
        value.

        On a restart request it raises `_RestartRun` (a control-flow signal,
        NOT an error — do not wrap the gate in a bare ``except:``); the state
        returns to pause-pending so the re-run parks again at decision 1.
        """
        with self._lock:
            self._gate_calls += 1
        while True:
            parked = False
            with self._lock:
                if self._restart:  # restart takes precedence
                    self._restart = False
                    self._state = "pause_requested"  # re-run parks at decision 1
                    self._recompute_ticket = (
                        False  # stale: the re-run re-decides anyway
                    )
                    self._resume_event.clear()
                    raise _RestartRun
                if self._recompute_ticket:  # before the step ticket: a
                    self._recompute_ticket = False  # pending re-decide must
                    self._resume_event.clear()  # not be an advance
                    return "recompute"  # re-decide, then gate again
                if self._step_ticket:  # consume exactly one ticket
                    self._step_ticket = False
                    self._resume_event.clear()
                    return "advance"  # one decision runs; next parks
                if self._resume_event.is_set():
                    return "advance"  # running: fast path
                if self._state == "pause_requested":
                    self._state = "paused"  # parked — provably at this line
                    parked = True
            if parked:
                self._notify("paused")
            while not self._resume_event.wait(_WAIT_SLICE_S):
                pass  # sliced wait: Ctrl-C responsive
            # woken by resume()/step_once()/submit_feedback()/
            # restore_theory()/request_restart(); loop to re-check

    def wait_restart(self) -> str:
        """The terminal park. Called by `InteractiveSession.run` after the
        loop returned (the run — one episode, for the convenience loop — is
        over; its terminal state stays on display).

        Enters "finished": the frontend greys every control except Restart.
        Blocks (sliced, Ctrl-C responsive) until `request_restart()` — returns
        ``"restart"`` and re-enters pause-pending so the re-run parks at
        decision 1 — or `shutdown()` — returns ``"shutdown"``, ending the
        session. Like "paused", "finished" is entered only by this parked
        wait, so feedback safety's provably-parked invariant extends to it
        (feedback itself stays rejected outside "paused")."""
        with self._lock:
            self._state = "finished"
            self._step_ticket = False  # stale tickets don't apply here
            self._recompute_ticket = False
            self._restart = False
            self._resume_event.clear()
        self._notify("finished")
        while True:
            with self._lock:
                if self._shutdown:
                    return "shutdown"
                if self._restart:
                    self._restart = False
                    self._state = "pause_requested"  # re-run parks at decision 1
                    self._resume_event.clear()
                    return "restart"
            while not self._resume_event.wait(_WAIT_SLICE_S):
                pass  # sliced wait: Ctrl-C responsive
            # woken by request_restart()/shutdown(); loop to re-check

    # ── any thread (frontend callbacks, tests) ──────────────────────────

    def request_pause(self) -> None:
        """running -> pause_requested; takes effect at the next gate. No-op otherwise."""
        with self._lock:
            if self._state == "running":
                self._state = "pause_requested"
                self._resume_event.clear()

    def resume(self) -> None:
        """paused -> running; releases the gate. No-op otherwise (incl. while
        "Stopping…" — the current decision must finish first)."""
        resumed = False
        with self._lock:
            if self._state == "paused":
                self._state = "running"
                self._feedback_spent = False  # the run advances
                self._resume_event.set()
                resumed = True
        if resumed:
            self._notify("running", "resume")

    def step_once(self) -> None:
        """From paused: release the gate for exactly one decision, then
        re-park at the next gate. A one-shot *ticket*, not a resume/pause
        pulse — the sliced wait cannot miss it. No-op unless paused."""
        stepped = False
        with self._lock:
            if self._state == "paused":
                self._step_ticket = True
                self._state = "pause_requested"  # next gate parks again
                self._feedback_spent = False  # the run advances
                self._resume_event.set()  # wake the parked gate
                stepped = True
        if stepped:
            # To an observer the decision now in flight is "running"; the
            # re-park reports "paused" again from the gate.
            self._notify("running", "step")

    def request_restart(self) -> None:
        """Re-run the loop from the top. From paused: wakes the parked gate,
        which raises `_RestartRun`; `InteractiveSession.run` catches it and
        re-invokes the loop. From finished: releases `wait_restart`, which
        returns "restart" to the same effect. No-op otherwise."""
        with self._lock:
            if self._state in ("paused", "finished"):
                self._restart = True
                self._feedback_spent = False  # a fresh episode, fresh feedback
                self._resume_event.set()  # wake the parked wait

    def shutdown(self) -> None:
        """End the session: releases a `wait_restart` park (its caller
        returns). The human path to the same end is Ctrl-C — this method is
        for programmatic drivers (tests, embedding code). Idempotent. A run
        not yet at `wait_restart` is unaffected until it gets there (the flag
        is checked on entry); only a finished-park is woken here — waking the
        event in any other state would spuriously release the *gate*."""
        with self._lock:
            self._shutdown = True
            if self._state == "finished":
                self._resume_event.set()

    def set_feedback(
        self,
        submit: Callable[[Mapping[str, Any]], None] | None,
        fields: Any = None,
    ) -> None:
        """Enable feedback: `submit(values)` applies the operator's form
        values (raising on invalid input), `fields` is the form they come
        from — plain data, published by the command poller. The session
        wires the SR's `update` and `update_fields` here."""
        with self._lock:
            self._feedback_submit = submit
            self._feedback_fields = fields

    def set_theory_restorer(
        self, restorer: Callable[[Mapping[str, Any]], None] | None
    ) -> None:
        """Enable theory restore: `restorer(record)` swaps a stored theory
        record into the live agent (the session wires the SR's
        `replace_theory` here iff it declares `supports_replace_theory`)."""
        with self._lock:
            self._theory_restorer = restorer

    def set_state_listener(
        self, listener: Callable[[str, str | None], None] | None
    ) -> None:
        """Observe activity-state transitions: `listener(state, via)` with
        state in ("running", "paused", "finished") and `via` naming the
        trigger where one exists ("resume", "step", "feedback" — the
        feedback was spent while parked). Fired on actual
        transitions only (the internal "pause_requested" is still "running"
        to an observer), OUTSIDE the controls lock, on whichever thread
        caused the transition. One listener; the session wires the one that
        records status events into the store. Listener exceptions are
        contained — observability never breaks the gate."""
        with self._lock:
            self._state_listener = listener

    def _notify(self, state: str, via: str | None = None) -> None:
        # Called OUTSIDE the lock (listeners may do I/O, e.g. a store push).
        with self._lock:
            listener = self._state_listener
        if listener is None:
            return
        try:
            listener(state, via)
        except Exception:
            logger.warning("state listener failed", exc_info=True)

    def enable_recompute_on_feedback(self) -> None:
        """Opt this run's loop into the recompute handshake (module docstring).

        Call only from a loop that computes the decision BEFORE its gate call
        and re-decides on a "recompute" return (store-protocol.md §5.1 rule 8;
        `InteractiveSimulationLoop` does). For gate-before-compute loops,
        feedback keeps today's behavior: the theory updates and the run stays
        parked.
        """
        with self._lock:
            self._recompute_on_feedback = True

    def submit_feedback(self, values: Mapping[str, Any]) -> None:
        """Form-agnostic pipe: forwards `values` to the wired `submit`.

        INVARIANT this relies on: "paused" is entered only by the gate, so
        whenever we run `submit` the run-loop thread is provably parked at
        `wait_if_paused` — never mid-inference. And because `resume()` /
        `step_once()` need this same lock, the loop cannot be released while
        a theory update is in flight. Exceptions (an invalid record,
        CyclicPriorityError) propagate to the caller — the viewer shows them
        as a `command_failed` row; state stays paused, nothing is spent and
        no recompute ticket is armed on failure. Feedback already given for
        this decision is rejected (one feedback per park).

        With `enable_recompute_on_feedback()` set, a successful update then
        releases the gate with a recompute ticket (like `step_once`, but the
        gate returns "recompute"): the loop re-decides under the updated
        theory and re-parks. While it recomputes the state is
        "pause_requested", so further feedback is rejected until the loop is
        provably parked again.
        """
        with self._lock:
            if self._feedback_submit is None:
                raise ValueError(
                    "no feedback wired — the composed SR offers none (no "
                    "update / operator form, or build_sr(feedback=False))."
                )
            if self._state != "paused":
                raise ValueError("feedback is only accepted while the run is paused.")
            if self._feedback_spent:
                raise ValueError(
                    "feedback already given for this decision — press Step to "
                    "commit it before revising again."
                )
            self._feedback_submit(values)
            self._feedback_spent = True
            if self._recompute_on_feedback:
                self._recompute_ticket = True
                self._state = "pause_requested"  # loop re-parks after re-deciding
                self._resume_event.set()  # wake the parked gate
        self._notify("paused", "feedback")  # recorded: this park's feedback is spent

    def restore_theory(self, record: Mapping[str, Any]) -> None:
        """The restore pipe — same safety contract as `submit_feedback`:
        accepted only while the run is provably parked (so the swap can never
        land mid-inference), restorer exceptions (an invalid record) propagate
        with the state untouched, and with `enable_recompute_on_feedback()`
        a successful swap re-decides the paused decision under the restored
        theory via the recompute ticket."""
        with self._lock:
            if self._theory_restorer is None:
                raise ValueError(
                    "no theory restorer wired — the composed SR does not "
                    "declare supports_replace_theory."
                )
            if self._state != "paused":
                raise ValueError(
                    "theory restore is only accepted while the run is paused."
                )
            self._theory_restorer(record)
            if self._recompute_on_feedback:
                self._recompute_ticket = True
                self._state = "pause_requested"  # loop re-parks after re-deciding
                self._resume_event.set()  # wake the parked gate

    # ── read-only ───────────────────────────────────────────────────────

    @property
    def run_state(self) -> str:
        with self._lock:
            return self._state

    @property
    def feedback_available(self) -> bool:
        """Whether feedback is wired at all — a configuration fact. For
        whether it may be submitted right now, see `feedback_allowed`."""
        with self._lock:
            return self._feedback_submit is not None

    @property
    def feedback_allowed(self) -> bool:
        """Whether feedback may be submitted right NOW: wired, and none
        given since the run last advanced (one feedback per park)."""
        with self._lock:
            return self._feedback_submit is not None and not self._feedback_spent

    @property
    def restore_available(self) -> bool:
        with self._lock:
            return self._theory_restorer is not None

    @property
    def feedback_fields(self) -> Any:
        """The wired feedback form (plain data), or None. Published by the
        command poller in the steering descriptor; the viewer renders it."""
        with self._lock:
            return self._feedback_fields

    @property
    def gate_calls(self) -> int:
        """How often the gate has been called. Diagnostic: `session.run` warns
        after a custom loop returns without ever calling the gate (buttons
        would have had no effect)."""
        with self._lock:
            return self._gate_calls
