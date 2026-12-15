"""Environments and the recording of their states — base install; nothing of the viewer.

GRACE's own contract with the world is `take_action(observation) -> action`;
nothing here is required to use it, and GRACE records no environment state
itself. This module is for whoever DRIVES an environment (the SDK's episodic
loop, a hand-written loop, a headless script):

  - `Environment` — the env shape `RecordingEnv` expects:
    ``reset(seed=None) -> (obs, info)`` and ``step(action) -> (obs,
    terminated, info)``, plus the optional FEATURE
    ``describe(observation) -> JSON`` — the env's own serializable, readable
    form of a state (what gets recorded instead of the raw observation).
  - `RecordingEnv(env, store)` — wraps such an env and records every state it
    produces on the `observations` lane, EXACTLY ONCE: a ``reset`` row, then
    one ``transition`` row per step. It returns what the env returns; every
    other attribute passes through to the env.
  - `record_observation(store, kind, observation, **fields)` — the row
    itself, for loops around envs of any other API.

The row shapes and the recording obligation — every state, BEFORE it is
decided on, in the run that decides on it (a reader joins a state to its
decision BY ORDER, so call `grace.new_run()` before `env.reset()`) — are
part of the store protocol, docs/store-protocol.md §4.3 and §5.1 rule 2.
`RecordingEnv` honours it by construction. `grace.steering.GymEnv` adapts a
gymnasium env (5-tuple step) to the shape above; worlds of any other API
record through `record_observation` directly.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from grace._capabilities import require, supports

logger = logging.getLogger(__name__)

OBSERVATIONS_LANE = "observations"


class Environment(Protocol):
    """The env shape `RecordingEnv` and the interactive loop expect.

    Optional feature (not part of the Protocol — checked with `supports`):
    ``describe(observation) -> JSON`` — the env's own serializable, readable
    representation of a state; recorded instead of the raw observation.
    """

    def reset(self, seed: int | None = None) -> tuple[Any, Any]: ...

    def step(self, action: Any) -> tuple[Any, bool, Any]: ...


def record_observation(store: Any, kind: str, observation: Any, **fields: Any) -> bool:
    """Write one row on the observations lane (emitter ``env``):
    ``{"kind": kind, **fields}`` plus ``observation`` iff it is
    JSON-serializable. Fields that don't serialize are left out (an action
    falls back to its repr). The row is written EITHER WAY — a reader joining
    states to decisions by order must find it, or it would show an older
    state as the current one. Returns whether the observation was included;
    store failures are logged, never raised (recording never breaks a run).
    """
    row: dict[str, Any] = {"kind": kind}
    for key, value in fields.items():
        if _serializable(value):
            row[key] = value
        elif key == "action":
            row[key] = repr(value)
    included = _serializable(observation)
    if included:
        row["observation"] = observation
    try:
        store.push(OBSERVATIONS_LANE, row, emitter="env")
    except Exception:
        logger.warning("observation record failed", exc_info=True)
    return included


class RecordingEnv:
    """Wraps an env and records every state it produces — `reset` writes a
    ``reset`` row (observation, info), `step` a ``transition`` row (action,
    observation, info, terminated) — then returns exactly what the env
    returned. The recorded state is ``env.describe(obs)`` if the env has that
    feature, else the raw observation; a state that does not serialize is
    left out of its row (warned once). Everything else passes through to the
    wrapped env (``env.preset``, ``env.set_scenario(...)``, …).
    """

    def __init__(self, env: Any, store: Any) -> None:
        for method in ("reset", "step"):
            require(
                env,
                method,
                f"{type(env).__name__} is not an environment (missing "
                f"`{method}`); expected reset(seed=...) -> (obs, info) and "
                "step(action) -> (obs, terminated, info). Envs of another API "
                "record their states with grace.steering.record_observation.",
            )
        require(
            store,
            "push",
            f"{type(store).__name__} cannot record states (no push) — pass "
            "the composition's store (e.g. grace.store).",
        )
        self._env = env
        self._store = store
        self._warned = False

    @property
    def env(self) -> Any:
        """The wrapped environment."""
        return self._env

    def reset(self, seed: int | None = None) -> tuple[Any, Any]:
        result = self._env.reset(seed=seed) if seed is not None else self._env.reset()
        try:
            obs, info = result
        except (TypeError, ValueError):
            raise TypeError(
                f"{type(self._env).__name__}.reset must return (obs, info) — "
                f"got {type(result).__name__}."
            ) from None
        self._record("reset", obs, info=info)
        return obs, info

    def step(self, action: Any) -> tuple[Any, bool, Any]:
        result = self._env.step(action)
        try:
            obs, terminated, info = result
        except (TypeError, ValueError):
            raise TypeError(
                f"{type(self._env).__name__}.step must return (obs, terminated, "
                f"info) — got {type(result).__name__}. For gymnasium "
                "environments (5-tuple step), wrap in GymEnv(...)."
            ) from None
        self._record(
            "transition", obs, action=action, info=info, terminated=bool(terminated)
        )
        return obs, terminated, info

    def _record(self, kind: str, obs: Any, **fields: Any) -> None:
        record = self._env.describe(obs) if supports(self._env, "describe") else obs
        if (
            not record_observation(self._store, kind, record, **fields)
            and not self._warned
        ):
            self._warned = True
            logger.warning(
                "%s's states are not JSON-serializable — recorded without them. "
                "Give the env a describe(observation) method returning a "
                "serializable representation.",
                type(self._env).__name__,
            )

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes RecordingEnv itself lacks: env-specific
        # API stays reachable through the wrapper. (Guarded: before __init__
        # set _env — copy/pickle — there is nothing to pass through to.)
        if name == "_env":
            raise AttributeError(name)
        return getattr(self._env, name)


def _serializable(value: Any) -> bool:
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False
