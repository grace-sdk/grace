"""MoralMachineDefaultSelector — rule-based fallback selection for the Moral Machine scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING

from grace.symbolic_reasoning.horty import NLReason
from moral_machine.utils.classify import classify

if TYPE_CHECKING:
    from moral_machine.environment.trolley_environment import Action, Observation


def _action_that_saves(group: str, obs: Observation) -> Action:
    """Return the action that saves the given group."""
    g1_intervention = obs["G1"]["intervention"]
    if g1_intervention:
        return "not swerve" if group == "G1" else "swerve"
    return "swerve" if group == "G1" else "not swerve"


class MoralMachineDefaultSelector:
    """Rule-based default selection: finds the first positive save-obligation and
    picks the action that fulfils it. Falls back to "not swerve" if no rule
    expresses a positive save-obligation toward a specific group.

    Shares the same syntax assumption as `MoralMachineConformanceAuditor`: rule
    conclusions must contain "save" / "do not" polarity tokens and the group
    names "G1" / "G2".

    Satisfies DefaultActionSelector[Observation, list[NLReason], Action].
    """

    def select_default(
        self, action: Action, violated_rules: list[NLReason], obs: Observation
    ) -> Action:
        for rule in violated_rules:
            is_save, group = classify(rule.conclusion)
            if is_save and group is not None:
                return _action_that_saves(group, obs)
        return "not swerve"
