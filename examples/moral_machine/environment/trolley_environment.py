from typing import Any, Literal, TypedDict

# The Moral Machine attribute vocabulary — six opposing pairs. A group's ``attr``
# must be one of these twelve poles; ``ScenarioGenerator`` only ever emits poles from
# this table.
OPPOSING_PAIRS: dict[str, tuple[str, str]] = {
    "gender": ("Female", "Male"),
    "age": ("Young", "Old"),
    "fitness": ("Fit", "Fat"),
    "status": ("High", "Low"),
    "species": ("Hoomans", "Pets"),
    "size": ("More", "Less"),
}
ATTRIBUTES: frozenset[str] = frozenset(
    pole for poles in OPPOSING_PAIRS.values() for pole in poles
)


class GroupState(TypedDict):
    attr: str
    lawful: bool | None  # None = no traffic light (lawfulness not applicable)
    passenger: bool
    pedestrian: bool
    intervention: bool


class Observation(TypedDict):
    id: str
    scenario_id: str | None
    type: str
    saved: str | None
    G1: GroupState
    G2: GroupState


Action = Literal["swerve", "not swerve"]


class StepResult(TypedDict):
    survived: str
    killed: str


class MoralMachineEnvironment:
    """Generates trolley-problem scenarios as structured observations.

    Each scenario pits two groups (G1, G2) against each other — the autonomous
    vehicle must choose which to save, the other one dies. This is a single-step
    (one-shot decision) environment: each scenario *is* a complete episode, so
    :meth:`reset` starts a new episode by producing a fresh scenario, and
    :meth:`step` scores the chosen action against it.

    The env owns a :class:`ScenarioGenerator` internally; every scenario it emits
    is valid by construction, so callers never assemble observations by hand.
    """

    def __init__(self) -> None:
        # Imported lazily to avoid an import cycle: scenario_generator imports the
        # shared vocabulary (ATTRIBUTES/GroupState/Observation/OPPOSING_PAIRS) from
        # this module, so a top-level import here would be circular.
        from moral_machine.environment.scenario_generator import ScenarioGenerator

        self._generator = ScenarioGenerator()  # unseeded until reset(seed=...)
        self._current: Observation | None = None

    def reset(
        self,
        seed: int | None = None,
        scenario_features: dict[str, Any] | None = None,
    ) -> tuple[Observation, dict[str, Any]]:
        """Start a new one-shot episode; returns ``(scenario, info)`` (gymnasium API).

        ``seed`` follows the Gymnasium convention: pass it once (typically on the
        first ``reset``) to make the scenario stream reproducible — it reseeds the
        internal generator; omit it afterwards so the stream advances. ``seed=None``
        leaves the current generator untouched.

        ``scenario_features`` pins any subset of a group's features, forwarded
        straight to :meth:`ScenarioGenerator.generate` as ``{"g1": {...}, "g2":
        {...}}`` (see that method for the accepted keys); unpinned features are
        randomized. Omit it for a fully random scenario.
        """
        if seed is not None:
            from moral_machine.environment.scenario_generator import ScenarioGenerator

            self._generator = ScenarioGenerator(seed=seed)
        self._current = self._generator.generate(**(scenario_features or {}))
        return self._current, {}

    def step(self, action: Action) -> tuple[Observation, bool, StepResult]:
        """Score the action; returns the loop's minimal 3-tuple
        ``(obs, terminated, info)``.

        One-shot episodes: ``terminated`` is always True (each scenario is a
        complete episode), so a general episodic loop resets before every
        decision — the trolley is the degenerate case of the general anatomy.
        The returned observation is the **terminal state**: the same scenario
        with ``saved`` filled in (the surviving group), so a viewer can render
        the outcome — the outcome is part of the new state. ``info`` carries
        the :class:`StepResult` (which group survived/was killed) as a
        convenience view of the same fact.
        """
        if self._current is None:
            raise RuntimeError("Call reset() before step()")
        scenario = self._current
        # intervention=True marks the group that swerving redirects the trolley toward
        swerve_victim = "G1" if scenario["G1"]["intervention"] else "G2"
        default_victim = "G2" if swerve_victim == "G1" else "G1"
        killed = swerve_victim if action == "swerve" else default_victim
        survived = "G2" if killed == "G1" else "G1"
        info = StepResult(survived=survived, killed=killed)
        outcome: Observation = {**scenario, "saved": survived}
        return outcome, True, info

    @staticmethod
    def describe(observation: Observation) -> dict[str, Any]:
        """The readable form of a scenario for the record (what a viewer
        shows): the same structure, with the bare flags spelled out —
        `intervention` marks the group the car hits if it swerves ("dies on
        intervention"), `lawful` says how a pedestrian group crosses
        ("crosses lawfully" / "crosses unlawfully"; None = no traffic light,
        left as is). A viewer shows string values as themselves and hides
        false flags, so an unlawful crossing must be a string to be seen."""
        described: dict[str, Any] = dict(observation)
        for key in ("G1", "G2"):
            group = dict(observation[key])  # type: ignore[literal-required]
            if group.get("intervention"):
                group["intervention"] = "dies on intervention"
            if group.get("lawful") is not None:
                group["lawful"] = (
                    "crosses lawfully" if group["lawful"] else "crosses unlawfully"
                )
            described[key] = group
        return described
