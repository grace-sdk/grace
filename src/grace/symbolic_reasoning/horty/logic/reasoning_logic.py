from pathlib import Path
from typing import Any, cast

from grace._capabilities import supports
from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory
from grace.symbolic_reasoning.horty.logic.builder.registry import get_builder
from grace.symbolic_reasoning.horty.logic.converter.registry import get_converter


class ReasoningLogic:
    def __init__(self, theory_path: str | Path, representation: str = "nl") -> None:
        self._builder = get_builder(representation)()
        self._theory = self._builder.load(theory_path)
        self._representation = representation
        self._cache: dict[str, object] = {}

    @property
    def theory(self) -> HortyTheory:
        return self._theory

    def validate(self, theory: HortyTheory) -> None:
        self._builder.validate(theory)

    def convert(self, representation: str) -> object:
        if representation not in self._cache:
            converter_cls = get_converter(self._representation, representation)
            self._cache[representation] = converter_cls(self._theory).convert()
        return self._cache[representation]

    def update(self, new_theory: HortyTheory) -> None:
        """Replace the loaded theory and invalidate the conversion cache."""
        self._builder.validate(new_theory)
        self._theory = new_theory
        self._cache.clear()

    @property
    def supports_from_record(self) -> bool:
        """Whether this representation's builder can rebuild a theory from
        an emitted record (duck-typed `from_record` — the nl builder has it;
        a representation whose records don't round-trip simply doesn't)."""
        return supports(self._builder, "from_record")

    def from_record(self, record: object) -> HortyTheory:
        """Builder-delegated record round trip (validated; see the builder's
        `from_record`). Raises TypeError for representations without it."""
        if not self.supports_from_record:
            raise TypeError(
                f"the {self._representation!r} representation does not "
                f"support theory restore (its builder has no from_record)."
            )
        return cast(HortyTheory, cast(Any, self._builder).from_record(record))

    @property
    def operator_fields(self) -> tuple[dict[str, Any], ...] | None:
        """The representation's operator form (its builder's
        OPERATOR_FIELDS declaration), or None if it declares none — then
        reasons of this representation are not built from records."""
        if not supports(self._builder, "reason_from_record"):
            return None
        return getattr(self._builder, "OPERATOR_FIELDS", None)

    def reason_from_record(self, record: Any) -> Any:
        """One reason from a reason record (validated; see the builder's
        `reason_from_record`). Raises TypeError for representations without it."""
        if not supports(self._builder, "reason_from_record"):
            raise TypeError(
                f"the {self._representation!r} representation cannot build "
                f"a reason from a record (its builder has no reason_from_record)."
            )
        return cast(Any, self._builder).reason_from_record(record)
