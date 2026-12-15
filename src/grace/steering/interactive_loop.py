"""InteractiveSimulationLoop: the pre-written agent loop for episodic envs.

The SDK's implementation of the agent role of the store protocol
(docs/store-protocol.md §5.1) for the common case — a convenience built on the
gate (`grace.steering.InteractiveSession`), not the only way to run an
agent: write your own loop against the same obligations when your world
has another shape.

Bring an environment following the minimal contract — ``reset(seed=...) ->
(obs, info)``, ``step(action) -> (obs, terminated, info)`` (gymnasium envs:
wrap in `grace.steering.GymEnv`). The loop records every state the env
produces by wrapping it in `grace.steering.RecordingEnv` (unless it already
is one), decides BEFORE it gates (so the operator pauses looking at the
reasoning) and therefore runs the recompute handshake, and treats one run
as one episode.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from grace._capabilities import call_hook, require, supports
from grace.steering.environment import RecordingEnv
from grace.steering.interactive_session import InteractiveSession
from grace.steering.run_control import RunControls

logger = logging.getLogger(__name__)


class InteractiveSimulationLoop:
    """Batteries-included interactive run for episodic simulations.

    Requires: a GRACE instance and an env with the loop's minimal contract
    (``reset(seed=...) -> (obs, info)``, ``step(action) -> (obs, terminated,
    info)``); wrap gymnasium envs in `grace.steering.GymEnv`.
    The env's states are recorded through `RecordingEnv` on the agent's store
    (an env passed already wrapped is used as is).
    Optional: everything else — see `__init__`.
    """

    def __init__(
        self,
        grace: Any,
        env: Any,
        *,
        seed: int | None = None,
        on_step_end: Callable[[int, Any, Any, Any], None] | None = None,
        step_delay: float = 3.0,  # watchable pacing; 0 for headless/tests
    ) -> None:
        # env: duck-check presence; tuple shapes are checked at the first
        # call with friendly errors (see _reset / run).
        for method in ("reset", "step"):
            require(
                env,
                method,
                f"{type(env).__name__} is not an environment (missing "
                f"`{method}`); expected the loop's minimal contract: "
                "reset(seed=...) -> (obs, info), "
                "step(action) -> (obs, terminated, info). "
                "Adapt your env to this contract (gymnasium envs: wrap "
                "in GymEnv(...)), or drive an any-API environment with "
                "a hand-written loop via InteractiveSession.",
            )
        # Every state the env produces is recorded — once, before it is
        # decided on — by the recording wrapper (skipped for agents without a
        # store; an already-wrapped env is not wrapped twice). Protocol §5.1
        # rule 2.
        store: Any = getattr(grace, "store", None)
        if not isinstance(env, RecordingEnv) and supports(store, "push"):
            env = RecordingEnv(env, store)
        self._grace, self._env = grace, env
        self._seed = seed
        self._on_step_end = on_step_end
        self._step_delay = step_delay

        # The composer, factored once — wiring/validation identical to the
        # custom-loop path (composition, not inheritance: the run contracts
        # differ, and the session is the general thing).
        self._session = InteractiveSession(grace)
        # This loop computes the decision BEFORE its gate call (the operator
        # pauses looking at the reasoning), so feedback re-decides on the
        # spot — the recompute handshake (protocol §5.1 rule 8).
        self._session.controls.enable_recompute_on_feedback()

    @property
    def controls(self) -> RunControls:
        return self._session.controls

    @property
    def session(self) -> InteractiveSession:
        return self._session

    def run(self) -> None:
        """Run the general episodic anatomy through the session's DI point."""
        self._session.run(self._episodic_loop)

    # ── the canned loop (a user loop, written once) ──────────────────────

    def _episodic_loop(self, controls: RunControls) -> None:
        env, grace = self._env, self._grace
        observation, _info = self._reset(seed=self._seed)  # THE episode of this run
        step = 0

        while True:  # decisions of ONE episode
            # Decide BEFORE the gate: while parked, the operator looks at the
            # reasoning this decision produced (also on open and restart).
            # Feedback releases the gate with "recompute" — the theory has
            # been updated, so re-decide and park again on the revised
            # reasoning; each recompute is a fresh take_action (fresh log
            # step). "advance" (Step/Play) commits the action to the env.
            while True:
                action = grace.take_action(observation)
                if controls.wait_if_paused() == "recompute":
                    # The redo revises THIS episode step: tell the SR to keep
                    # its step number (optional capability, duck-typed — the
                    # reasoning panel then overwrites in place instead of
                    # counting a new step).
                    call_hook(
                        getattr(grace, "symbolic_reasoning", None), "mark_revision"
                    )
                    continue
                break
            result = env.step(action)
            try:
                next_obs, terminated, _info = result
            except (TypeError, ValueError):
                raise TypeError(
                    f"{type(env).__name__}.step must return "
                    "(obs, terminated, info) — got "
                    f"{type(result).__name__}. Adapt your env to this "
                    "contract; for gymnasium environments (5-tuple step), "
                    "wrap in GymEnv(...)."
                ) from None

            if self._on_step_end:
                self._on_step_end(step, observation, action, result)
            step += 1

            if terminated:
                return  # episode over — the session parks in "finished"
            observation = next_obs  # world continues causally

            if self._step_delay and controls.run_state == "running":
                # Pacing only while free-running: stepping and Stop stay instant.
                time.sleep(self._step_delay)

    def _reset(self, seed: int | None = None) -> tuple[Any, Any]:
        result = self._env.reset(seed=seed) if seed is not None else self._env.reset()
        try:
            observation, info = result
        except (TypeError, ValueError):
            raise TypeError(
                f"{type(self._env).__name__}.reset must return (obs, info) — "
                f"got {type(result).__name__}."
            ) from None
        return observation, info
