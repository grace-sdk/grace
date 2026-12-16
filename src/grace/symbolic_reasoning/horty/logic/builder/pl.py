from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict

from grace.symbolic_reasoning.horty.logic.builder.base import (
    HortyTheory,
    RawPriority,
    RawReasonBase,
    ReasonBase,
    TheoryBuilder,
)
from grace.symbolic_reasoning.horty.logic.builder.parser.registry import get_parser
from grace.symbolic_reasoning.horty.logic.builder.registry import register
from grace.symbolic_reasoning.horty.logic.validation import ReasonBasedValidator

if TYPE_CHECKING:
    from nltk.sem.logic import Expression


_INSTALL_MSG = "pip install 'grace-sdk[pl]'"


def _require_nltk() -> None:
    try:
        import nltk  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"The PL representation requires nltk. Install with: {_INSTALL_MSG}"
        ) from exc


@dataclass(frozen=True)
class PLReason(ReasonBase):
    rule: Expression

    def __str__(self) -> str:
        return str(self.rule)

    @property
    def premise(self) -> Expression:
        return self.rule.first

    @property
    def conclusion(self) -> Expression:
        return self.rule.second


@dataclass(frozen=True)
class PLFact:
    reason_id: str
    expression: Expression


@dataclass(frozen=True)
class PLGroundedReason:
    reason_id: str
    rule: Expression
    # Concrete environment action for this grounding (instantiated by the
    # grounding when templated); None = normal reason. Carried into `to_reason`.
    # compare=False: action values may be unhashable (e.g. dicts), and grounded
    # instances go in a frozenset — keep hashing/equality on (reason_id, rule).
    primitive_action: Any = field(default=None, compare=False)

    @property
    def premise(self) -> Expression:
        return self.rule.first

    @property
    def conclusion(self) -> Expression:
        return self.rule.second

    def to_reason(self) -> PLReason:
        return PLReason(
            id=self.reason_id,
            rule=self.rule,
            primitive_action=self.primitive_action,
        )


class _RawReason(RawReasonBase):
    name: str
    rule: str


class _RawTheory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasons: list[_RawReason]
    priorities: list[RawPriority]


class PLTheoryBuilder(TheoryBuilder):
    def __init__(self) -> None:
        _require_nltk()
        self._parser = get_parser("standard")()
        self._validator = ReasonBasedValidator()

    def load(self, path: str | Path) -> HortyTheory:
        from pydantic import ValidationError

        from grace.symbolic_reasoning.horty.logic.exceptions import MalformedTheoryError

        try:
            raw = _RawTheory.model_validate_json(Path(path).read_text(encoding="utf-8"))
        except ValidationError as exc:
            raise MalformedTheoryError(
                f"{path}: not a valid 'pl' theory file — expected "
                f'{{"reasons": [{{"name", "rule"}}, …], '
                f'"priorities": [{{"higher", "lower"}}, …]}}: {exc}'
            ) from exc
        reasons = []
        for r in raw.reasons:
            try:
                expression = self._parser.parse(r.rule)
            except Exception as exc:
                raise MalformedTheoryError(
                    f"Reason {r.name!r}: cannot parse PL rule {r.rule!r} "
                    f"(NLTK first-order syntax, e.g. "
                    f"'pedestrian(G1) -> S(G1)'): {exc}"
                ) from exc
            reasons.append(
                PLReason(
                    id=self._make_id(r.rule),
                    rule=expression,
                    name=r.name,
                    primitive_action=r.primitive_action,
                    metadata=r.metadata,
                )
            )
        priorities = self._resolve_priorities(
            [r.name for r in raw.reasons], reasons, raw.priorities
        )
        theory = HortyTheory(reasons=reasons, priorities=priorities)
        self._validator.validate(theory)
        return theory

    def validate(self, theory: HortyTheory) -> None:
        self._validator.validate(theory)


register("pl", PLTheoryBuilder)
