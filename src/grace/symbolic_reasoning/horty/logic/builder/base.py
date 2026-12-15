from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --- JSON boundary types (shared by all builders) ---


class RawPriority(BaseModel):
    # extra="forbid" across all raw models: a mistyped field name in theory.json
    # fails loudly at load instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")

    higher: str
    lower: str


class RawReasonBase(BaseModel):
    """Representation-independent per-reason fields; the concrete builders'
    raw models subclass this and add their representation's rule fields.

    `extra="forbid"` is inherited, so any mistyped field on a reason entry
    fails at load.
    """

    model_config = ConfigDict(extra="forbid")

    # Exact environment action the reason mandates when binding;
    # (None/absent = normal reason).
    primitive_action: Any = None
    # Free-form annotations
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _reject_explicit_null_primitive_action(self) -> RawReasonBase:
        # Absence means "normal reason"; an explicit null is a meaningless
        # action and almost certainly an authoring mistake — fail loudly
        # instead of silently collapsing the two cases.
        if (
            "primitive_action" in self.model_fields_set
            and self.primitive_action is None
        ):
            raise ValueError(
                "Primitive_action must not be null. Omit the field for a "
                "normal reason, or set it to the exact environment action "
                "to execute."
            )
        return self


# --- Internal types (shared by all builders) ---


@dataclass(frozen=True)
class Priority:
    higher: str
    lower: str


@dataclass(frozen=True)
class HortyTheory:
    # Sequence, not list: builders supply list[NLReason] / list[PLReason], and
    # list is invariant — Sequence is covariant in its element type. Also honest
    # for a frozen dataclass (consumers iterate/index; nobody may mutate).
    reasons: Sequence[Reason]
    priorities: Sequence[Priority]

    @cached_property
    def dominance(self) -> frozenset[tuple[str, str]]:
        """Transitive closure of `priorities`, as (higher, lower) id pairs.

        The inference engine resolves conflicts against this, so declared
        priorities chain: a > b and b > c makes a outrank c without an explicit
        entry. `priorities` stays exactly as declared — audit logs and the
        visualizer show only what the user wrote.

        On a validated theory this is a strict partial order (validation
        rejects cycles before inference). The computation itself is iterative
        reachability, so it terminates on an unvalidated cyclic theory rather
        than recursing forever.
        """
        adj: dict[str, set[str]] = {}
        for p in self.priorities:
            adj.setdefault(p.higher, set()).add(p.lower)
        closed: set[tuple[str, str]] = set()
        for start, direct in adj.items():
            stack = list(direct)
            reached: set[str] = set()
            while stack:
                node = stack.pop()
                if node in reached:
                    continue
                reached.add(node)
                stack.extend(adj.get(node, ()))
            closed.update((start, node) for node in reached)
        return frozenset(closed)


@runtime_checkable
class Reason(Protocol):
    # Read-only properties, not plain attributes: concrete reasons are frozen
    # dataclasses, whose fields are read-only and thus can't satisfy a mutable
    # protocol attribute under mypy.
    @property
    def id(self) -> str: ...
    @property
    def rule(self) -> Any: ...
    @property
    def premise(self) -> Any: ...
    @property
    def conclusion(self) -> Any: ...
    @property
    def metadata(self) -> Mapping[str, Any]: ...
    @property
    def primitive_action(self) -> Any: ...  # None = normal reason
    def __str__(self) -> str: ...


@dataclass(frozen=True)
class ReasonBase:
    """Representation-independent reason fields shared by the concrete reasons
    (`NLReason`, `PLReason`). Subclasses add their own `rule` type plus the
    `premise`/`conclusion`/`__str__` that interpret it; together they satisfy
    the `Reason` protocol above.

    Every field is `kw_only` so a subclass can declare a *required* positional
    `rule` after these defaulted fields without tripping the dataclass
    "non-default argument follows default argument" rule. Every construction
    site already passes these by keyword, so this is transparent to callers.
    """

    id: str = field(default_factory=lambda: str(uuid.uuid4()), kw_only=True)
    # Human-readable name from theory.json, kept for tooling/visualization.
    # Excluded from equality/hash: a grounded instantiation (name=None) must
    # stay equal to an identically-ruled reason regardless of naming.
    name: str | None = field(default=None, compare=False, kw_only=True)
    # Exact environment action this reason mandates when it binds; the field's
    # presence is the whole marker (None = normal reason). Excluded from
    # equality/hash — grounded instantiations don't carry it (the theory is
    # authoritative; consumers look it up by reason id).
    primitive_action: Any = field(default=None, compare=False, kw_only=True)
    # Free-form annotations from theory.json — never interpreted by the SDK
    # (pure annotation channel for tooling/visualization/humans). Excluded
    # from equality/hash.
    metadata: Mapping[str, Any] = field(
        default_factory=dict, compare=False, kw_only=True
    )


@runtime_checkable
class GroundedReason(Protocol):
    reason_id: str
    rule: Any
    # The concrete environment action this grounded instance mandates, produced
    # (and instantiated, if templated) by the grounding module. None = normal
    # reason. Carried through `to_reason()` onto the triggered/binding reason.
    primitive_action: Any

    @property
    def premise(self) -> Any: ...
    @property
    def conclusion(self) -> Any: ...
    def to_reason(self) -> Reason: ...


@runtime_checkable
class Fact(Protocol):
    reason_id: str


Groundings: TypeAlias = frozenset[GroundedReason]
GuidingRules: TypeAlias = list[Reason]


# --- Builder contract ---


_REASON_ID_NS: uuid.UUID = uuid.UUID(
    "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
)  # RFC 4122 DNS namespace


def derive_reason_id(premise: object, conclusion: object) -> str:
    """Deterministic reason id from rule text (uuid5 of "premise|conclusion").

    The one owner of the id scheme: theory loaders and runtime reason
    construction (`NLReason.from_text`) both delegate here, so a reason
    re-entered with identical text gets the identical id — which makes
    resubmitting the same feedback a dedup no-op in `StandardUpdateProcedure`,
    and text matching an existing rule mean "raise that rule's priority".
    """
    return str(uuid.uuid5(_REASON_ID_NS, f"{premise}|{conclusion}"))


class TheoryBuilder(ABC):
    _NS: uuid.UUID = _REASON_ID_NS

    @abstractmethod
    def load(self, path: str | Path) -> HortyTheory: ...

    @abstractmethod
    def validate(self, theory: HortyTheory) -> None: ...

    @staticmethod
    def _make_id(text: str) -> str:
        return str(uuid.uuid5(_REASON_ID_NS, text))

    def _resolve_priorities(
        self,
        names: Sequence[str],
        reasons: Sequence[Reason],
        raw_priorities: Sequence[RawPriority],
    ) -> list[Priority]:
        """Resolve file-level, name-based priority entries into id-based
        `Priority` objects. Shared load-time step for all representation
        builders: builds the name→id map (rejecting duplicate names) and maps
        each priority's `higher`/`lower` name to the corresponding reason id
        (rejecting unknown names).

        `names` and `reasons` are parallel: the raw reason names in file order
        and the reasons constructed from them.
        """
        from grace.symbolic_reasoning.horty.logic.exceptions import MalformedTheoryError

        name_to_id: dict[str, str] = {}
        for name, reason in zip(names, reasons, strict=True):
            if name in name_to_id:
                raise MalformedTheoryError(f"Duplicate reason name: {name!r}")
            name_to_id[name] = reason.id
        priorities: list[Priority] = []
        for p in raw_priorities:
            if p.higher not in name_to_id:
                raise MalformedTheoryError(
                    f"Priority references unknown reason name: {p.higher!r}"
                )
            if p.lower not in name_to_id:
                raise MalformedTheoryError(
                    f"Priority references unknown reason name: {p.lower!r}"
                )
            priorities.append(
                Priority(higher=name_to_id[p.higher], lower=name_to_id[p.lower])
            )
        return priorities
