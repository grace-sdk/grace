from typing import Protocol, runtime_checkable

from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory, Reason


@runtime_checkable
class UpdateProcedure(Protocol):
    def update(
        self, theory: HortyTheory, reason: Reason, binding: frozenset[Reason] | None
    ) -> HortyTheory:
        """Return a new HortyTheory that integrates `reason`, prioritized over `binding`."""
        ...
