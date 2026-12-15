"""SR subsystem. Backends are concrete implementations of logical frameworks
for symbolic processing;
the SDK wraps them in `SRSkeleton` via `build_sr()`.
"""

from grace.symbolic_reasoning.grounding_protocol import (
    Grounding as Grounding,
)
from grace.symbolic_reasoning.outcome import (
    InferenceOutcome as InferenceOutcome,
)
from grace.symbolic_reasoning.outcome import (
    PrimitiveActionRequired as PrimitiveActionRequired,
)
from grace.symbolic_reasoning.outcome import (
    RuleGuidance as RuleGuidance,
)

__all__: list[str] = [
    "Grounding",
    "InferenceOutcome",
    "PrimitiveActionRequired",
    "RuleGuidance",
]
