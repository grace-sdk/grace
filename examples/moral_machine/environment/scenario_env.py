"""ScenarioEnv: the env with a selectable, file-backed scenario library.

Generalizes the demos' per-script ``PinnedEnv`` wrappers: instead of one
dilemma hardcoded in each script, the wrapper loads every ``*.json`` in a
scenario directory (one file = one named preset, content = the
``scenario_features`` dict pinned at reset) and declares the result as
``SCENARIO_PRESETS`` — plain data a frontend can render as a selector without
knowing this environment (the same declare-as-data pattern as a feedback
handler's ``FEEDBACK_FIELDS``). ``"random"`` is always offered: it is the
unpinned path given a name (the generator draws freely; with ``reset(seed=…)``
the stream is reproducible).

Convention: **a named preset means EXACTLY this dilemma** — the shipped files
pin every feature, so selecting a preset reproduces the identical scenario on
every reset; randomness is available only through the explicit ``"random"``
preset. (The generator itself would randomize any key a file left out — don't:
a partially pinned file blurs the named/random distinction.)

Adding a scenario = dropping a JSON file; no code changes anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from moral_machine.environment.trolley_environment import (
    Action,
    MoralMachineEnvironment,
    Observation,
    StepResult,
)

RANDOM_PRESET = "random"

# The shipped library: examples/moral_machine/scenarios/.
DEFAULT_SCENARIO_DIR = Path(__file__).parent.parent / "scenarios"


class ScenarioEnv:
    """Wrap a :class:`MoralMachineEnvironment` with named, selectable presets.

    ``SCENARIO_PRESETS`` (instance attribute, plain tuple of names) is the
    declaration a frontend renders; ``set_scenario(name)`` is the handler a
    selection calls — taking effect at the NEXT ``reset()`` (a scenario is
    pinned at episode start; a decision already in flight keeps its
    observation).
    """

    def __init__(
        self,
        env: MoralMachineEnvironment | None = None,
        scenario_dir: Path | str = DEFAULT_SCENARIO_DIR,
        preset: str = RANDOM_PRESET,
    ) -> None:
        self._env = env if env is not None else MoralMachineEnvironment()
        self._features: dict[str, dict[str, Any]] = {
            p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(Path(scenario_dir).glob("*.json"))
        }
        self.SCENARIO_PRESETS: tuple[str, ...] = (
            *sorted(self._features),
            RANDOM_PRESET,
        )
        self.set_scenario(preset)

    @property
    def preset(self) -> str:
        """The currently selected preset (applied at the next reset)."""
        return self._preset

    def set_scenario(self, name: str) -> None:
        """Select the preset pinned at the next ``reset()``.

        Validates against the declared list — the declaration is also the
        contract for what a selection (UI dropdown, commands-lane row) may say.
        """
        if name not in self.SCENARIO_PRESETS:
            raise ValueError(
                f"unknown scenario preset {name!r} — available: "
                f"{', '.join(self.SCENARIO_PRESETS)}"
            )
        self._preset = name

    def reset(self, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        if self._preset == RANDOM_PRESET:
            return self._env.reset(seed=seed)
        return self._env.reset(
            seed=seed, scenario_features=self._features[self._preset]
        )

    def step(self, action: Action) -> tuple[Observation, bool, StepResult]:
        return self._env.step(action)

    def describe(self, observation: Observation) -> dict[str, Any]:
        """The wrapped env's readable form of a scenario (see
        `MoralMachineEnvironment.describe`)."""
        return self._env.describe(observation)


class DilemmaSeries:
    """A series of dilemmas as ONE episode: ``count`` scenarios from a
    :class:`ScenarioEnv` preset (``"random"`` draws fresh ones, a named preset
    repeats the same dilemma).

    The moral machine env is one-shot — one dilemma, one decision, done — so a
    run of it is a single decision. This wrapper strings ``count`` of them into
    one episode for the loop: ``step`` commits the decision on the current
    dilemma and answers with the NEXT one (the outcome of the committed
    decision rides in the info slot); the episode ends after the last. A seed
    passed to ``reset`` makes the whole series reproducible.
    """

    def __init__(self, count: int, preset: str = RANDOM_PRESET) -> None:
        if count < 1:
            raise ValueError(f"a series needs at least one dilemma, got {count}")
        self._env = ScenarioEnv(preset=preset)
        self._count = count
        self._done = 0

    @property
    def preset(self) -> str:
        return self._env.preset

    @property
    def count(self) -> int:
        return self._count

    def reset(self, seed: int | None = None) -> tuple[Observation, dict[str, Any]]:
        self._done = 0
        return self._env.reset(seed=seed)

    def step(self, action: Action) -> tuple[Observation, bool, StepResult]:
        outcome, _, result = self._env.step(action)
        self._done += 1
        if self._done >= self._count:
            return outcome, True, result  # the last dilemma, decided
        observation, _ = self._env.reset()  # the next dilemma of the series
        return observation, False, result

    def describe(self, observation: Observation) -> dict[str, Any]:
        """The scenario's readable form for the record — the scenario env's own."""
        return self._env.describe(observation)
