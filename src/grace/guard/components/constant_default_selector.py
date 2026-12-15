"""ConstantDefaultSelector: returns a fixed fallback action on every violation.

Implements the `DefaultActionSelector` Protocol (see `grace.guard.component_protocols`).
"""

from typing import Generic

from grace._types import ActionT, GuidingRulesT


class ConstantDefaultSelector(Generic[GuidingRulesT, ActionT]):
    """Standard default: always returns a fixed fallback action regardless of the violation.
    Implements `DefaultActionSelector`.

    Requires: `default: ActionT`
    Optional (override to customize): none

    Use when there is a single safe fallback (e.g. 'idle', 'stop', 'not swerve').

    Args:
        default: The fixed action to return whenever a violation is detected.
    """

    def __init__(self, default: ActionT) -> None:
        self._default = default

    def select_default(
        self, action: ActionT, violated_rules: GuidingRulesT, obs: object
    ) -> ActionT:
        return self._default
