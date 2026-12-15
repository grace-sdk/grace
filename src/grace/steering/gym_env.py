"""GymEnv: adapt a gymnasium environment to the minimal env contract that
`InteractiveSimulationLoop` and `RecordingEnv` expect — ``reset(seed=None)
-> (obs, info)``, ``step(action) -> (obs, terminated, info)``. Duck-typed:
gymnasium itself is not imported."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from grace._capabilities import require


class GymEnv:
    """Adapt a gymnasium environment to the `Environment` shape — preserving
    the FULL gym transition as the observation.

    Shape: gymnasium's ``step`` returns ``(obs, reward, terminated,
    truncated, info)``; the adapter returns ``(bundle, terminated or
    truncated, info)`` — both flags end an episode. Content: nothing
    agent-facing is dropped — the observation handed on is the dict::

        {"obs": ..., "reward": ..., "terminated": ..., "truncated": ..., "info": ...}

    so a reward-consuming DMM inside GRACE (an RL agent) receives the
    signal: at decision t+1 the bundle carries the reward for action t —
    the standard RL framing. Components that don't consume it read
    ``observation["obs"]``.

    ``reset`` returns the same bundle shape with ``reward=None`` — no reward
    exists at reset, and the adapter must not invent one (a procedure that
    wrongly consumes it fails loudly on ``None`` instead of learning from a
    phantom ``0.0``); the flags are ``False``, which is true at reset.

    ``describe`` (optional): a function bundle -> JSON — the readable,
    serializable form of a state for the record (gym observations are often
    arrays). A gym env cannot be given the method itself; the adapter offers
    it as its own `describe`.
    """

    def __init__(self, env: Any, describe: Callable[[Any], Any] | None = None) -> None:
        for method in ("reset", "step"):
            require(
                env,
                method,
                f"{type(env).__name__} is not a gymnasium environment "
                f"(missing `{method}`).",
            )
        self._env = env
        self._describe = describe

    @property
    def supports_describe(self) -> bool:
        """`describe` is a feature only when a function was given (the
        method always exists on the adapter)."""
        return self._describe is not None

    def describe(self, observation: Any) -> Any:
        if self._describe is None:
            raise TypeError("GymEnv was given no describe function.")
        return self._describe(observation)

    def reset(self, seed: int | None = None) -> tuple[Any, Any]:
        obs, info = (
            self._env.reset(seed=seed) if seed is not None else self._env.reset()
        )
        return self._bundle(obs, None, False, False, info), info

    def step(self, action: Any) -> tuple[Any, bool, Any]:
        result = self._env.step(action)
        try:
            obs, reward, terminated, truncated, info = result
        except (TypeError, ValueError):
            raise TypeError(
                f"{type(self._env).__name__}.step must return the gymnasium "
                "5-tuple (obs, reward, terminated, truncated, info) — got "
                f"{type(result).__name__}."
            ) from None
        return (
            self._bundle(obs, reward, terminated, truncated, info),
            bool(terminated or truncated),
            info,
        )

    @staticmethod
    def _bundle(
        obs: Any, reward: Any, terminated: Any, truncated: Any, info: Any
    ) -> dict[str, Any]:
        return {
            "obs": obs,
            "reward": reward,
            "terminated": terminated,
            "truncated": truncated,
            "info": info,
        }
