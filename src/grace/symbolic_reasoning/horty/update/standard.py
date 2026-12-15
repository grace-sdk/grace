import dataclasses

from grace.symbolic_reasoning.horty.logic.builder.base import (
    HortyTheory,
    Priority,
    Reason,
)
from grace.symbolic_reasoning.horty.update.registry import register


class StandardUpdateProcedure:
    """
    Step 1 — add the reason
    If the new reason isn't already in the theory, append it. Duplicate guard via ID comparison.

    Step 2 — add priority relations
    If there are currently binding reasons, add a priority reason > r for each binding reason r
    that isn't the reason itself. This encodes: the new reason outranks everything that was
    already binding. The added set is kept MINIMAL: the engine resolves against the transitive
    closure (`HortyTheory.dominance`), so an edge is added only to the binding set's maximal
    elements — a binding reason already dominated by another binding member (or by `reason`
    itself, from an earlier update) is outranked transitively without an explicit entry. This
    mirrors how hand-authored theories economize edges (a > b > c needs no a > c), and keeps
    `priorities` an honest record of only the relations that carry information.

    Step 3 — return a new HortyTheory
    dataclasses.replace produces an immutable copy. The caller replaces the module's active
    theory with this new one — all subsequent inference steps use the updated theory.
    """

    def update(
        self, theory: HortyTheory, reason: Reason, binding: frozenset[Reason] | None
    ) -> HortyTheory:
        existing_ids = {r.id for r in theory.reasons}
        new_reasons = list(theory.reasons)
        if reason.id not in existing_ids:
            new_reasons.append(reason)

        new_priorities = list(theory.priorities)
        if binding:
            # KNOWN LIMITATION (review V2): if the theory already ranks a binding
            # reason ABOVE `reason` (an inverse priority `r > reason` exists),
            # appending `reason > r` here creates a cycle. The theory validator
            # rejects cyclic priorities, so `ReasoningLogic.update` raises
            # CyclicPriorityError and the update fails loudly — the theory is
            # never silently corrupted. How this case SHOULD be resolved
            # (drop the inverse priority? reject the update? ask the advisor?)
            # is an open design decision.
            #
            # Sorted iteration: frozenset order is process-dependent (salted string
            # hashes), and the appended priorities should serialize identically
            # across reproducible runs.
            dominance = theory.dominance
            for r in sorted(binding, key=lambda r: (r.id, str(r))):
                if r.id == reason.id:
                    continue
                if (reason.id, r.id) in dominance:
                    # An earlier update already outranks r (directly or through
                    # a chain) — a new edge would say nothing.
                    continue
                if any(
                    other.id != r.id and (other.id, r.id) in dominance
                    for other in binding
                ):
                    # r is not maximal within the binding set: some other
                    # binding member dominates it, and that member receives
                    # (or already has) its own `reason > other` edge — so
                    # `reason > r` follows transitively.
                    continue
                candidate = Priority(higher=reason.id, lower=r.id)
                if candidate not in new_priorities:
                    new_priorities.append(candidate)

        return dataclasses.replace(
            theory, reasons=new_reasons, priorities=new_priorities
        )


register("standard", StandardUpdateProcedure)
