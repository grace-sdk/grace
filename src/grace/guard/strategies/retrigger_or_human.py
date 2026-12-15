"""RetriggerOrHuman violation strategy — retrigger up to N times, then human handoff."""

from typing import ClassVar, Generic

from grace._types import ActionT, GuidingRulesT, ObsT
from grace._validation import check_component
from grace.guard.component_protocols import HumanHandoff
from grace.guard.outcome import GuardOutcome, HumanSelectedAction, Retrigger


class RetriggerOrHuman(Generic[ObsT, GuidingRulesT, ActionT]):
    """Retrigger the DMM up to `max_retrigger` times; if all attempts violate, ask a human.

    Stateless: the current attempt number is passed into `on_violation` by the
    Guard (counted by GRACE, the loop owner) — the strategy holds no counter.

    Args:
        handoff: asks a human to choose a replacement action after all retriggers fail.
        max_retrigger: maximum retrigger attempts before human handoff (default 1, must be >= 1).
    """

    produces_retrigger: ClassVar[bool] = True

    def __init__(
        self,
        handoff: HumanHandoff[ObsT, GuidingRulesT, ActionT],
        *,
        max_retrigger: int = 1,
    ) -> None:
        check_component(
            handoff,
            HumanHandoff,
            "decide",
            hint="implement decide(action, violated_rules, obs) returning the "
            "human's replacement action (see grace.guard.HumanHandoff).",
        )
        if max_retrigger < 1:
            raise ValueError(
                f"max_retrigger must be >= 1, got {max_retrigger}. A retrigger "
                f"strategy that never retriggers is contradictory (it forces the "
                f"DMM to expose rethink() for nothing) — use a plain human-handoff "
                f"strategy instead."
            )
        self._handoff = handoff
        self.max_retrigger = max_retrigger

    def on_violation(
        self,
        action: ActionT,
        rules: GuidingRulesT,
        observation: ObsT,
        violated: GuidingRulesT,
        attempt: int,
    ) -> GuardOutcome[ObsT, GuidingRulesT, ActionT]:
        if attempt <= self.max_retrigger:
            return Retrigger(
                violated=violated, rejected_action=action, observation=observation
            )
        choice = self._handoff.decide(action, violated, observation)
        return HumanSelectedAction(choice)
