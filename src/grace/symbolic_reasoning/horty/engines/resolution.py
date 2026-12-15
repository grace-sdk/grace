"""`StepResolution` — the complete result of one inference step.

Produced by `InferenceEngine.infer`. Everything
else reads them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from grace.symbolic_reasoning.horty.logic.builder.base import Reason


@dataclass(frozen=True)
class ReasonVerdict:
    """The per-reason outcome of an inference step — what happened to one
    triggered reason and why. The value type in `StepResolution.verdicts`.

    A verdict exists only for reasons the engine reasoned about (the triggered
    ones); a reason absent from `StepResolution.verdicts` simply wasn't triggered.
    """

    status: Literal["binding", "defeated", "tie"]
    # Binding reason ids that BOTH dominate (in the priority closure) AND
    # conflict with this one — i.e. defeated it by priority. Empty unless
    # status == "defeated".
    overridden_by: frozenset[str]
    # Binding reason ids this one conflicts with but is NOT outranked by — the
    # reasons it lost the tie-break to. Empty unless status == "tie".
    tied_with: frozenset[str]


@dataclass(frozen=True)
class StepResolution:
    """The complete result of one inference step, returned by `infer()`.

    Stores the provenance; `binding` and `triggered` are derived views.
    """

    # One entry per triggered reason instance (keys == the triggered set).
    verdicts: dict[Reason, ReasonVerdict]
    # Dominance pairs (higher_id, lower_id) that resolved a conflict this step —
    # includes transitive pairs inherited through non-triggered intermediates.
    # For the "relevant priorities" legend.
    operative_overrides: frozenset[tuple[str, str]]
    # The declared priority edges (higher_id, lower_id) that lie on a working
    # path realizing an operative override — the concrete chain to highlight
    # (a transitive override lights every declared edge along its path). For
    # red edge-coloring.
    operative_edges: frozenset[tuple[str, str]]

    @property
    def binding(self) -> frozenset[Reason]:
        """The winning scenario — the reasons whose verdict is `binding`."""
        return frozenset(r for r, v in self.verdicts.items() if v.status == "binding")

    @property
    def triggered(self) -> frozenset[Reason]:
        """The reasons grounded for this step (exactly the verdict keys)."""
        return frozenset(self.verdicts)

    def verdict_for(self, reason: Reason) -> ReasonVerdict | None:
        """This reason's verdict, or None if it wasn't triggered this step."""
        return self.verdicts.get(reason)
