"""InteractiveSession: the run-time composer of steering.

Provides the gate (`RunControls`), wires the agent-side capabilities into
it (operator feedback, theory restore, status events — each derived from
what the composed SR can do, nothing to pass in), and runs *your*
loop: `session.run(my_loop)` invokes it with the controls. It holds no
frontend: the viewer is another process that reads the store file and
steers by command rows, which a `grace.steering.commands.CommandPoller` beside
this session translates into control calls. The session never touches the environment —
any env API, any loop anatomy. What a loop owes the protocol is specified in
docs/store-protocol.md §5.1; for episodic simulations the SDK ships one,
`grace.steering.InteractiveSimulationLoop`, entering through this same
`run(...)` door.

# ── THE SHAPE OF A HAND-WRITTEN LOOP ─────────────────────────────────────
# Your loop function receives the controls; these are the vital steps
# (the normative list is store-protocol.md §5.1):
#
#   def my_loop(controls):
#       env = RecordingEnv(my_env, grace.store)  # 0. every state recorded,
#       obs, info = env.reset()                  #    before it is decided on
#       while True:
#           controls.wait_if_paused()        # 1. THE GATE — once per decision,
#                                            #    at the boundary. Step/Replay
#                                            #    land here; forget it and the
#                                            #    buttons silently do nothing.
#                                            #    It may raise to abort-and-rerun
#                                            #    on Replay — let it propagate;
#                                            #    never wrap it in a bare except:.
#           action = grace.take_action(obs)  # 2. the governed decision
#           obs, terminated, info = env.step(action)   # 3. your env, your API
#           if terminated:
#               return                       # 4. one run = one episode
#           time.sleep(3)                    # 5. narration/pacing: plain code —
#                                            #    it is YOUR loop
#
#   session = InteractiveSession(grace)      # feedback/restore: from the SR
#   CommandPoller(grace.store, session.controls).start()   # steerable
#   launch_viewer(db_path)                                 # watch it
#   session.run(my_loop)
#
# The viewer needs no lines in the loop: everything it shows is already in
# the store file (reasoning records, guard rows, the recorded observation).
#
# When your loop RETURNS, the session does not exit: it parks in "finished" —
# whatever your loop last displayed stays on screen and only Replay is
# active (it re-invokes your loop from the top, in a fresh run). `run` itself
# returns on Ctrl-C or a programmatic controls.shutdown().
#
# A loop that decides BEFORE it gates (the operator pauses looking at the
# reasoning) must opt into the recompute handshake — see
# RunControls.enable_recompute_on_feedback and store-protocol.md §5.1 rule 8.
# ─────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from typing import Any

from grace._capabilities import call_hook, supports
from grace.steering.run_control import RunControls, _RestartRun

logger = logging.getLogger(__name__)


class InteractiveSession:
    """Provides the gate and wires agent-side capabilities; the loop is the user's.

    Requires: a GRACE instance.

    Operator feedback is wired iff the SR can update (`supports_update`),
    declares an operator form (`update_fields`) and offers feedback (not
    `build_sr(..., feedback=False)`): the form's values go straight to
    `sr.update(values, origin="operator_feedback")`. Theory restore likewise
    iff the SR supports `replace_theory`.

    The run always starts **stopped** (paused before the first decision):
    the operator advances it with Step (one decision) and re-runs it with
    Replay while stopped or after it finished — a finished run stays parked
    with only Replay ahead. There is no free-running start — human
    oversight begins in control.
    """

    def __init__(self, grace: Any) -> None:
        self._grace = grace
        self._controls = RunControls(start_paused=True)
        self._status_sink: Callable[[str, str | None], None] | None = None

        # Operator feedback: the form's values ARE a reason record, so they go
        # straight to the SR's update — no adapter in between.
        sr: Any = getattr(grace, "symbolic_reasoning", None)
        fields = getattr(sr, "update_fields", None)
        if supports(sr, "update") and fields and getattr(sr, "offers_feedback", True):
            self._controls.set_feedback(
                lambda values: sr.update(dict(values), origin="operator_feedback"),
                fields,
            )

        # Theory restore rides the same parked-gate pipe as feedback, iff the
        # SR declares the capability (absence = no restore, nothing else).
        if supports(sr, "replace_theory"):
            self._controls.set_theory_restorer(
                lambda record: sr.replace_theory(record, origin="operator_restore")
            )

        # Activity-state events: the gate's transitions become ordinary rows
        # on the `status` lane (chip + audit — recorded, not derived from
        # event age). Wired only when the agent exposes its store.
        store: Any = getattr(grace, "store", None)
        if supports(store, "push"):

            def _push_status(state: str, via: str | None) -> None:
                payload: dict[str, Any] = {"kind": "status", "state": state}
                if via is not None:
                    payload["via"] = via
                try:
                    store.push("status", payload, emitter="gate")
                except Exception:
                    logger.warning("status event persistence failed", exc_info=True)

            self._controls.set_state_listener(_push_status)
            self._status_sink = _push_status

    @property
    def controls(self) -> RunControls:
        return self._controls

    def run(self, loop: Callable[[RunControls], None]) -> None:
        """Serve the operator: calls ``loop(controls)``, and when it returns,
        holds the finished run for them.

        The loop owns everything between gates — env API, anatomy, narration,
        pacing (see the shape template in the module docstring). Its one
        obligation: call ``controls.wait_if_paused()`` once per decision, at
        the boundary.

        Restart: when the operator restarts a stopped run, the gate raises
        `_RestartRun`, which unwinds the user's loop; this method re-seeds the
        agent's SDK-internal stochastic state (a restart is a FRESH episode:
        engine tie-break commitments must not leak into it — see
        `_reseed_agent`), opens a fresh run, and re-invokes the loop from the
        top (env re-resets, the episode replays — theory changes from
        feedback persist).

        End of run: when the loop returns (for the convenience loop: the
        episode reached its terminal state), the session parks in "finished"
        — only Replay is served. Replay re-invokes the loop from the top;
        `run` itself returns only on Ctrl-C (`KeyboardInterrupt` propagates)
        or a programmatic `controls.shutdown()`.
        """
        if not callable(loop):
            raise TypeError(
                "run(loop): pass your loop function — it will be called as "
                "loop(controls). See the shape template in "
                "grace.steering.interactive_session."
            )
        while True:
            before = self._controls.gate_calls
            try:
                loop(self._controls)
            except _RestartRun:
                # On the loop thread, between the aborted run and the re-run —
                # the one instant nothing is publishing (the SR's lock-free
                # counters must not be reset from a steering thread).
                # The replayed run ENDS cleanly here — record it, or a reader
                # would see a released lock after "paused" and call it crashed.
                if self._status_sink is not None:
                    self._status_sink("finished", "replay")
                self._reseed_agent()
                self._open_new_run()
                continue
            if self._controls.gate_calls == before:
                logger.warning(
                    "your loop never called controls.wait_if_paused() — the "
                    "Step/Replay commands had no effect this run. See "
                    "the loop shape template in grace.steering.interactive_session."
                )
            # Loop completed: hold the run in "finished" (only Replay served)
            # until the operator replays — then open a fresh run and go
            # again — or the session is ended.
            if self._controls.wait_restart() == "shutdown":
                return
            self._reseed_agent()
            self._open_new_run()

    def _reseed_agent(self) -> None:
        """Episode boundary: re-seed the agent's SDK-internal stochastic state
        so the new episode starts as from a fresh process — most visibly, the
        inference engine's tie-break RNG and its scenario commitment (which
        would otherwise carry the previous episode's draw into the replay:
        `set_seed` clears it). Unseeded runs draw fresh entropy, so a restart
        can land a tie the other way; seeded runs advance deterministically
        (base seed, +1, +2, …), so restart sequences stay reproducible.
        Guarded so duck-typed agents without `set_seed` simply skip this."""
        seed = getattr(self._grace, "seed", None)
        call_hook(
            self._grace,
            "set_seed",
            random.randrange(2**32) if seed is None else seed + 1,
        )

    def _open_new_run(self) -> None:
        """Run boundary on restart: `grace.new_run()` — the store opens a
        fresh run that is SELF-CONTAINED (manifest re-pushed; SR re-armed via
        reset_episode, which re-emits the theory scaffold). Duck-typed agents
        without `new_run` get at least the SR re-armed."""
        if supports(self._grace, "new_run"):
            self._grace.new_run()
            return
        call_hook(getattr(self._grace, "symbolic_reasoning", None), "reset_episode")
