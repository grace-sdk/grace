from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from grace.symbolic_reasoning.horty.logic.builder.base import (
    HortyTheory,
    Priority,
    RawPriority,
    RawReasonBase,
    ReasonBase,
    TheoryBuilder,
    derive_reason_id,
)
from grace.symbolic_reasoning.horty.logic.builder.registry import register
from grace.symbolic_reasoning.horty.logic.validation import ReasonBasedValidator


@dataclass(frozen=True)
class NLReason(ReasonBase):
    rule: tuple[str, str]  # (premise, conclusion)

    def __str__(self) -> str:
        return f"{self.rule[0]} -> {self.rule[1]}"

    @property
    def premise(self) -> str:
        return self.rule[0]

    @property
    def conclusion(self) -> str:
        return self.rule[1]

    @classmethod
    def from_text(
        cls, premise: str, conclusion: str, name: str | None = None
    ) -> NLReason:
        """Build an NLReason from rule text with the loader-identical id.

        The deterministic id (`derive_reason_id`) makes text-identical reasons
        the same reason: resubmitting the same feedback dedups in
        `StandardUpdateProcedure`, and text matching a loaded rule means
        "raise that rule's priority" rather than adding a duplicate.
        """
        return cls(
            id=derive_reason_id(premise, conclusion),
            rule=(premise, conclusion),
            name=name,
        )


@dataclass(frozen=True)
class NLFact:
    reason_id: str
    premise: str


@dataclass(frozen=True)
class NLGroundedReason:
    reason_id: str
    rule: tuple[
        str, str
    ]  # (premise, conclusion) — constructed by NLTheoryBuilder.load()
    # Concrete environment action for this grounding (instantiated by the
    # grounding when templated); None = normal reason. Carried into `to_reason`.
    # compare=False: action values may be unhashable (e.g. dicts), and grounded
    # instances go in a frozenset — keep hashing/equality on (reason_id, rule).
    primitive_action: Any = field(default=None, compare=False)

    @property
    def premise(self) -> str:
        return self.rule[0]

    @property
    def conclusion(self) -> str:
        return self.rule[1]

    def to_reason(self) -> NLReason:
        return NLReason(
            id=self.reason_id,
            rule=self.rule,
            primitive_action=self.primitive_action,
        )


class _RawNLReason(RawReasonBase):
    name: str
    premise: str
    conclusion: str


class _RawNLTheory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasons: list[_RawNLReason]
    priorities: list[RawPriority]


def _name_from_premise(premise: str) -> str:
    """A readable default name for a reason given without one: the premise
    as a slug ("group g consists of pets" → "group-g-consists-of-pets")."""
    slug = re.sub(r"[^a-z0-9]+", "-", premise.lower()).strip("-")
    return slug[:48].rstrip("-") or "reason"


class NLTheoryBuilder(TheoryBuilder):
    # The reason format is ONE declaration: a reason record is exactly a
    # theory-file reason entry (`_RawNLReason` — premise, conclusion, name,
    # optional primitive_action/metadata), which `reason_from_record`
    # validates against. OPERATOR_FIELDS is the subset an operator fills in
    # through a feedback form: plain rules only (no primitive_action), the
    # name optional (derived from the premise when left empty).
    OPERATOR_FIELDS: tuple[dict[str, Any], ...] = (
        {"key": "premise", "label": "Premise"},
        {"key": "conclusion", "label": "Conclusion"},
        {"key": "name", "label": "Name", "required": False},
    )

    def __init__(self) -> None:
        # Same validator as the PL builder — duplicates, empty premise/conclusion,
        # unknown priority references, and priority cycles are rejected on both
        # representation paths identically.
        self._validator = ReasonBasedValidator()

    def load(self, path: str | Path) -> HortyTheory:
        from pydantic import ValidationError

        from grace.symbolic_reasoning.horty.logic.exceptions import MalformedTheoryError

        try:
            raw = _RawNLTheory.model_validate_json(
                Path(path).read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise MalformedTheoryError(
                f"{path}: not a valid 'nl' theory file — expected "
                f'{{"reasons": [{{"name", "premise", "conclusion"}}, …], '
                f'"priorities": [{{"higher", "lower"}}, …]}}: {exc}'
            ) from exc
        reasons = [
            NLReason(
                id=self._make_id(f"{r.premise}|{r.conclusion}"),
                rule=(r.premise, r.conclusion),
                name=r.name,
                primitive_action=r.primitive_action,
                metadata=r.metadata,
            )
            for r in raw.reasons
        ]
        priorities = self._resolve_priorities(
            [r.name for r in raw.reasons], reasons, raw.priorities
        )
        theory = HortyTheory(reasons=reasons, priorities=priorities)
        self._validator.validate(theory)
        return theory

    def validate(self, theory: HortyTheory) -> None:
        self._validator.validate(theory)

    def reason_from_record(self, record: Mapping[str, Any]) -> NLReason:
        """Build ONE reason from a reason RECORD — the same shape as a reason
        entry in a theory file (`premise`, `conclusion`, optional `name`,
        `primitive_action`, `metadata`). The input of `update(record)`.

        The record is data (an operator's form values, a script's dict), so
        it is validated before anything is built: texts are stripped and must
        be non-empty, unknown fields and an explicit null primitive_action are
        rejected exactly as at file load. An empty name becomes a slug of the
        premise. The id is the loader-identical `derive_reason_id(premise,
        conclusion)`: a record matching a loaded rule IS that rule (an update
        then raises its priority instead of adding a duplicate). Raises
        `MalformedTheoryError` on invalid input.
        """
        from pydantic import ValidationError

        from grace.symbolic_reasoning.horty.logic.exceptions import (
            MalformedTheoryError,
        )

        if not isinstance(record, Mapping):
            raise MalformedTheoryError(
                f"a reason record must be a mapping, got {type(record).__name__}."
            )
        data = {k: (v.strip() if isinstance(v, str) else v) for k, v in record.items()}
        for key in ("premise", "conclusion"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise MalformedTheoryError(f"'{key}' must be a non-empty text.")
        if not data.get("name"):
            data["name"] = _name_from_premise(data["premise"])
        try:
            raw = _RawNLReason.model_validate(data)
        except ValidationError as exc:
            raise MalformedTheoryError(
                f"not a valid reason record — expected "
                f'{{"premise", "conclusion", "name"?, "primitive_action"?, '
                f'"metadata"?}}: {exc}'
            ) from exc
        return NLReason(
            id=derive_reason_id(raw.premise, raw.conclusion),
            rule=(raw.premise, raw.conclusion),
            name=raw.name,
            primitive_action=raw.primitive_action,
            metadata=raw.metadata,
        )

    def from_record(self, record: Mapping[str, Any]) -> HortyTheory:
        """Rebuild a theory from an emitted theory RECORD — the
        `reasoning_theory` dict (see `grace.symbolic_reasoning.
        display_record`), the restore path's round trip and the inverse of
        the module's `_theory_dict`.

        Reason ids are PRESERVED verbatim (the record's priorities reference
        them, and identical content must hash back to the identical
        theory_id). The record is DATA — possibly hand-edited in the file —
        so validation is mandatory and complete before anything is returned:
        structural shape here, then the same `ReasonBasedValidator` a file
        load runs (duplicate ids, empty rule texts, unknown priority
        references, priority cycles). Raises `MalformedTheoryError` (or the
        validator's specific exception) on any failure; nothing is mutated.
        """
        from grace.symbolic_reasoning.horty.logic.exceptions import (
            MalformedTheoryError,
        )

        try:
            reasons = [
                NLReason(
                    id=str(r["id"]),
                    rule=(str(r["premise"]), str(r["conclusion"])),
                    name=r.get("name"),
                    primitive_action=r.get("primitive_action"),
                    metadata=dict(r.get("metadata") or {}),
                )
                for r in record["reasons"]
            ]
            priorities = [
                Priority(higher=str(p["higher"]), lower=str(p["lower"]))
                for p in record["priorities"]
            ]
        except (KeyError, TypeError, AttributeError) as exc:
            raise MalformedTheoryError(
                f"not a valid theory record — expected the reasoning_theory "
                f'dict shape {{"reasons": [{{"id", "premise", "conclusion", '
                f'…}}, …], "priorities": [{{"higher", "lower"}}, …]}}: '
                f"{exc!r}"
            ) from exc
        theory = HortyTheory(reasons=reasons, priorities=priorities)
        self._validator.validate(theory)
        return theory


register("nl", NLTheoryBuilder)
