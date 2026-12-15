"""Inference-outcome variants returned by SR backends.

Mirrors `grace.guard.outcome`: frozen dataclass variants, dispatched by
match/case in `GRACE.take_action`. An SR backend may return either a plain
rules iterable (normalized to `RuleGuidance` by `SRSkeleton.infer`) or one of
these variants directly.

Every variant exposes `rules` (the binding set), so logging consumes any
outcome uniformly — `SRSkeleton.infer` serializes `outcome.rules` without
branching on the variant.
"""

from dataclasses import dataclass
from typing import Any, Generic, TypeAlias

from grace._types import GuidingRulesT


@dataclass(frozen=True)
class RuleGuidance(Generic[GuidingRulesT]):
    """Normal inference result: binding requirements that guide the DMM."""

    rules: GuidingRulesT


@dataclass(frozen=True)
class PrimitiveActionRequired(Generic[GuidingRulesT]):
    """A reason carrying a `primitive_action` field is in the binding set.

    Such a reason is defeasible like any other — it reaches here only by
    surviving inference. Because distinct actions conflict, the binding set
    never holds two different actions, so `action` is unambiguous even when the
    primitive reason co-binds with others.

    GRACE forwards `action` to the environment directly — the DMM and the
    Guard are bypassed (the theory itself mandated the action; there is
    nothing to deliberate or audit against). `action` is typed `Any` because
    the SR side has no ActionT parameter; it must match the environment's
    action space (author's responsibility — the value of the reason's
    `primitive_action` field is forwarded as-is).
    """

    action: Any
    # The representative primitive reason (the mandated action's source). When
    # several reasons mandate the same action, this is a deterministic pick.
    reason: Any
    # Uniform-logging field (see module docstring): the full binding set, which
    # may include co-binding reasons beyond `reason`.
    rules: GuidingRulesT


InferenceOutcome: TypeAlias = (
    RuleGuidance[GuidingRulesT] | PrimitiveActionRequired[GuidingRulesT]
)
