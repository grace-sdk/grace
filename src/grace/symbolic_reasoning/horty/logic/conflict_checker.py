from typing import Protocol, runtime_checkable

from grace.symbolic_reasoning.horty.logic.builder.base import Reason


@runtime_checkable
class ConflictChecker(Protocol):
    """User-implemented strategy for detecting conflicts between reasons.

    Implement this to detect both domain conflicts (e.g. S(G1) vs S(G2) when only
    one group can be saved) and syntactic polarity conflicts (e.g. S(G1) vs ¬S(G1)).

    # TODO: Move syntactic polarity conflict detection (S(G) vs ¬S(G)) into the
    #       engine so implementations don't need to handle it manually.

    Receives full Reason objects — both the conclusion (`reason.conclusion`) and,
    when the reason mandates one, the concrete environment action
    (`reason.primitive_action`, else None) are accessible. You never have to
    detect "two different mandated actions conflict": the engine enforces that
    automatically (`StandardInferenceEngine._conflicted`); the action is exposed
    so you *may* declare further action-aware conflicts if you want.
    """

    def conflicted(self, a: Reason, b: Reason) -> bool:
        """Return True if a and b are conflicted (keyed on their conclusions).

        a, b — Reason objects; `a.conclusion`/`b.conclusion` for the conclusion,
        `a.primitive_action`/`b.primitive_action` for the mandated action (or None).
        """
        ...
