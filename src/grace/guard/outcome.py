"""GuardOutcome sum type — pure frozen dataclasses; no methods, no control-flow logic.

Control-flow logic lives in GRACE.take_action (grace.py) via match/case dispatch.
"""

from dataclasses import dataclass
from typing import Generic, TypeAlias

from grace._types import ActionT, GuidingRulesT, ObsT


@dataclass(frozen=True)
class ConfirmedAction(Generic[ActionT]):
    """DMM's action conformed to the rules; carries the DMM-chosen action."""

    action: ActionT


@dataclass(frozen=True)
class Retrigger(Generic[ObsT, GuidingRulesT, ActionT]):
    """DMM should be re-invoked; carries structured retrigger context.

    The DMM transforms (violated, rejected_action, observation) into whatever its
    architecture needs (LLM prompt, structured features, etc.) — keeping the guard
    architecture-agnostic. The DMM owns its Interpreter and re-interprets internally.
    """

    violated: GuidingRulesT
    rejected_action: ActionT
    observation: ObsT


@dataclass(frozen=True)
class HumanSelectedAction(Generic[ActionT]):
    """Resolved via human handoff inside the skeleton; carries the human-chosen action."""

    action: ActionT


@dataclass(frozen=True)
class DefaultAction(Generic[ActionT]):
    """Resolved via the default selector inside the skeleton; carries the default action."""

    action: ActionT


# Retrigger leads the union: a TypeAlias's parameter order is the order of first
# TypeVar occurrence, and Retrigger is the only member naming all three — leading
# with it makes `GuardOutcome[ObsT, GuidingRulesT, ActionT]` follow the SDK's
# canonical parameter order (see grace._types).
GuardOutcome: TypeAlias = (
    Retrigger[ObsT, GuidingRulesT, ActionT]
    | ConfirmedAction[ActionT]
    | HumanSelectedAction[ActionT]
    | DefaultAction[ActionT]
)
