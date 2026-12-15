"""DefaultOnly violation strategy — on violation, use the default selector."""

from typing import ClassVar, Generic

from grace._types import ActionT, GuidingRulesT, ObsT
from grace._validation import check_component
from grace.guard.component_protocols import DefaultActionSelector
from grace.guard.outcome import DefaultAction, GuardOutcome


class DefaultOnly(Generic[ObsT, GuidingRulesT, ActionT]):
    """No retriggering — the default selector chooses the fallback action on every violation.

    Args:
        default_selector: returns a safe fallback action given the violated rules.
    """

    produces_retrigger: ClassVar[bool] = False

    def __init__(
        self,
        default_selector: DefaultActionSelector[ObsT, GuidingRulesT, ActionT],
    ) -> None:
        check_component(
            default_selector,
            DefaultActionSelector,
            "select_default",
            hint="implement select_default(action, violated_rules, obs) "
            "returning a safe fallback action (see grace.guard.DefaultActionSelector).",
        )
        self._default_selector = default_selector

    def on_violation(
        self,
        action: ActionT,
        rules: GuidingRulesT,
        observation: ObsT,
        violated: GuidingRulesT,
        attempt: int,
    ) -> GuardOutcome[ObsT, GuidingRulesT, ActionT]:
        fallback = self._default_selector.select_default(action, violated, observation)
        return DefaultAction(fallback)
