"""Horty SR backend."""

# Side-effect imports — trigger registry registration of builders and engines.
import grace.symbolic_reasoning.horty.engines
import grace.symbolic_reasoning.horty.logic  # noqa: F401
from grace.symbolic_reasoning.horty.engines.resolution import (
    ReasonVerdict as ReasonVerdict,
)
from grace.symbolic_reasoning.horty.engines.resolution import (
    StepResolution as StepResolution,
)
from grace.symbolic_reasoning.horty.logic.builder.base import (
    HortyTheory as HortyTheory,
)
from grace.symbolic_reasoning.horty.logic.builder.base import (
    Priority as Priority,
)
from grace.symbolic_reasoning.horty.logic.builder.nl import (
    NLGroundedReason as NLGroundedReason,
)
from grace.symbolic_reasoning.horty.logic.builder.nl import (
    NLReason as NLReason,
)
from grace.symbolic_reasoning.horty.logic.conflict_checker import (
    ConflictChecker as ConflictChecker,
)
from grace.symbolic_reasoning.horty.logic.exceptions import (
    UnknownRepresentationError as UnknownRepresentationError,
)

# User-facing API
from grace.symbolic_reasoning.horty.reasoning_module import (
    ReasoningModule as ReasoningModule,
)

__all__ = [
    "ReasoningModule",
    "ConflictChecker",
    "StepResolution",
    "ReasonVerdict",
    "HortyTheory",
    "Priority",
    "UnknownRepresentationError",
    "NLReason",
    "NLGroundedReason",
]

try:
    from grace.symbolic_reasoning.horty.logic.builder.pl import (
        PLGroundedReason as PLGroundedReason,
    )
    from grace.symbolic_reasoning.horty.logic.builder.pl import (
        PLReason as PLReason,
    )

    __all__ += ["PLReason", "PLGroundedReason"]
except ImportError:
    pass  # nltk not installed; PL types unavailable — pip install 'grace-sdk[pl]'
