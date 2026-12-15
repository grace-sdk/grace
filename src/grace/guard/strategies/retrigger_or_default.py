"""RetriggerOrDefault violation strategy — retrigger up to N times, then default."""

from typing import ClassVar, Generic

from grace._types import ActionT, GuidingRulesT, ObsT
from grace._validation import check_component
from grace.guard.component_protocols import DefaultActionSelector
from grace.guard.outcome import DefaultAction, GuardOutcome, Retrigger


class RetriggerOrDefault(Generic[ObsT, GuidingRulesT, ActionT]):
    """Retrigger the DMM up to `max_retrigger` times; if all attempts violate, default.

    Stateless: the current attempt number is passed into `on_violation` by the
    Guard (counted by GRACE, the loop owner) — the strategy holds no counter.

    Args:
        default_selector: returns a safe fallback action after all retriggers fail.
        max_retrigger: maximum retrigger attempts before falling back (default 1, must be >= 1).
    """

    produces_retrigger: ClassVar[bool] = True

    def __init__(
        self,
        default_selector: DefaultActionSelector[ObsT, GuidingRulesT, ActionT],
        *,
        max_retrigger: int = 1,
    ) -> None:
        check_component(
            default_selector,
            DefaultActionSelector,
            "select_default",
            hint="implement select_default(action, violated_rules, obs) "
            "returning a safe fallback action (see grace.guard.DefaultActionSelector).",
        )
        if max_retrigger < 1:
            raise ValueError(
                f"max_retrigger must be >= 1, got {max_retrigger}. A retrigger "
                f"strategy that never retriggers is contradictory (it forces the "
                f"DMM to expose rethink() for nothing) — use DefaultOnly instead."
            )
        self._default_selector = default_selector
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
        fallback = self._default_selector.select_default(action, violated, observation)
        return DefaultAction(fallback)
