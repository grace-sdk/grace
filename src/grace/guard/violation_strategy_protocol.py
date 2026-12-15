"""ViolationStrategy Protocol — post-violation policy composed into the Guard.

The `Guard` handles audit + notify + logging; the post-violation
outcome (retrigger / default / human-handoff) is delegated to an injected
`ViolationStrategy`. SDK ships three concrete strategies at
`grace.guard.strategies`; you can also write your own.
"""

from typing import ClassVar, Protocol, runtime_checkable

from grace._types import ActionT, GuidingRulesT, ObsT
from grace.guard.outcome import GuardOutcome


@runtime_checkable
class ViolationStrategy(Protocol[ObsT, GuidingRulesT, ActionT]):
    """Post-violation policy composed into the `Guard`.

    Strategies stay pure: input → outcome, no side effects. The Guard logs
    the returned outcome itself (by inspecting the variant), so strategies
    don't need a logging hook.

    `produces_retrigger` is a required class-level attribute: every strategy
    declares explicitly whether it may return a `Retrigger` outcome. GRACE
    reads it (forwarded through `Guard.produces_retrigger`) at construction
    time to ensure the paired DMM supports `rethink()` when needed.

    Why ClassVar here but a property on `Guard`: a strategy's capability is
    intrinsic to its class (a `DefaultOnly` can never retrigger), so it is
    declared per-class; a Guard's capability depends on which strategy was
    injected, so the Guard reports it per-instance by delegation. Same flag,
    declared at the level where the fact actually lives — the DMM side mirrors
    this with `DMMSkeleton.supports_rethink` (per-instance, derived from the
    wrapped architecture).

    Statelessness and termination: strategies hold no mutable per-action state.
    GRACE owns the retry loop — it counts attempts and passes the current
    `attempt` number into every `on_violation` call, so the strategy decides
    from its arguments alone. A retrigger-capable strategy must return a
    terminal outcome once `attempt` exceeds its bound, and should declare that
    bound as a `max_retrigger` attribute (immutable config, duck-typed): GRACE
    reads it (forwarded through `Guard.max_retrigger`) and raises
    `RetriggerLimitError` on any `Retrigger` past the bound. Strategies without
    a declared bound fall under GRACE's generic `max_retriggers_per_action`
    backstop instead.
    """

    produces_retrigger: ClassVar[bool]

    def on_violation(
        self,
        action: ActionT,
        rules: GuidingRulesT,
        observation: ObsT,
        violated: GuidingRulesT,
        attempt: int,
    ) -> GuardOutcome[ObsT, GuidingRulesT, ActionT]:
        """Decide the post-violation outcome.

        Args:
            action: the DMM-proposed action that was audited.
            rules: full guiding-rule set the auditor was given.
            observation: env observation in effect.
            violated: subset of rules the action violated.
            attempt: 1-based audit round within the current take_action —
                1 for the initial action, 2 for the first rethought action, etc.
                Counted by GRACE and passed through the Guard.

        Returns:
            A `GuardOutcome` variant — `DefaultAction`, `HumanSelectedAction`,
            or `Retrigger`. Strategies do not return `ConfirmedAction` (that
            path doesn't go through `on_violation`).
        """
        ...
