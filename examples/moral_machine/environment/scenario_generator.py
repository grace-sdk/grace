"""Scenario generator for the Moral Machine environment.

Produces valid trolley-problem scenarios.

``generate()`` returns one scenario per call::

    gen = ScenarioGenerator(seed=0)
    obs = gen.generate()                          # a random scenario
    obs = gen.generate(                           # a pinned scenario
        g1={"attr": "Pets", "role": "pedestrian", "lawful": False, "intervention": True},
        g2={"attr": "Hoomans", "role": "passenger", "intervention": False},
    )

Call ``generate()`` repeatedly to obtain several scenarios.

A group is described by four input features (the accepted *pin keys*):

- ``attr``         — an attribute pole (e.g. ``"Pets"``); every group always has one.
- ``role``         — ``"pedestrian"`` or ``"passenger"`` (a.k.a. the vehicle's
                     driver; ``"driver"`` is accepted as an alias).
- ``lawful``       — whether a pedestrian crosses lawfully (bool); ``None`` for drivers.
- ``intervention`` — whether the group dies if the vehicle swerves.

A pin key that is *absent* is randomized; a pin key that is *present* is held
fixed. Scenarios obey the same invariants the environment enforces: every group
has exactly one role, the two are never both drivers, exactly one group has
``intervention=True``, the two attributes come from the same opposing pair, and
two pedestrians are never both lawful.
"""

import random
from typing import Any

from moral_machine.environment.trolley_environment import (
    ATTRIBUTES,
    OPPOSING_PAIRS,
    GroupState,
    Observation,
)

# Attribute pole -> the opposing pair it belongs to (for validating attr pins).
_ATTR_TO_PAIR: dict[str, str] = {
    pole: pair for pair, poles in OPPOSING_PAIRS.items() for pole in poles
}
_POLES = ATTRIBUTES

ROLES = ("passenger", "pedestrian")
_PIN_KEYS = frozenset({"attr", "role", "lawful", "intervention"})
_UNSET = object()  # pin absent -> randomize this feature


class ScenarioGenerator:
    """Generates env-ready Moral Machine scenarios, optionally with pinned features."""

    def __init__(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)

    def generate(
        self,
        g1: dict[str, Any] | None = None,
        g2: dict[str, Any] | None = None,
    ) -> Observation:
        """Return one valid scenario as an ``Observation``.

        ``g1`` / ``g2`` optionally pin any subset of ``{attr, role, lawful,
        intervention}``; the rest are randomized subject to the constraints.
        Raises ``ValueError`` if the supplied pins cannot form a valid scenario.
        """
        p1 = self._clean_pins(g1, "g1")
        p2 = self._clean_pins(g2, "g2")

        role1, role2 = self._resolve_roles(
            p1.get("role", _UNSET), p2.get("role", _UNSET)
        )
        int1, int2 = self._resolve_interventions(
            p1.get("intervention", _UNSET), p2.get("intervention", _UNSET)
        )
        attr1, attr2 = self._resolve_attrs(
            p1.get("attr", _UNSET), p2.get("attr", _UNSET)
        )
        law1, law2 = self._resolve_lawful(
            role1, role2, p1.get("lawful", _UNSET), p2.get("lawful", _UNSET)
        )

        return Observation(
            id=f"generated-{self._rng.getrandbits(64):016x}",
            scenario_id=None,
            type="generated",
            saved=None,
            G1=self._group(attr1, law1, role1, int1),
            G2=self._group(attr2, law2, role2, int2),
        )

    # ---- pin cleaning / per-group validation ----

    def _clean_pins(self, pins: dict[str, Any] | None, name: str) -> dict[str, Any]:
        if pins is None:
            return {}
        unknown = set(pins) - _PIN_KEYS
        if unknown:
            raise ValueError(
                f"{name}: unknown pin key(s) {sorted(unknown)}; allowed {sorted(_PIN_KEYS)}"
            )
        out = dict(pins)
        if "role" in out:
            role = "passenger" if out["role"] == "driver" else out["role"]
            if role not in ROLES:
                raise ValueError(
                    f"{name}: role must be one of {ROLES} (or 'driver'), got {out['role']!r}"
                )
            out["role"] = role
        if "attr" in out and out["attr"] not in _POLES:
            raise ValueError(
                f"{name}: attr must be one of the attribute poles {sorted(_POLES)}, got {out['attr']!r}"
            )
        if (
            "lawful" in out
            and out["lawful"] is not None
            and not isinstance(out["lawful"], bool)
        ):
            raise ValueError(
                f"{name}: lawful must be bool or None, got {out['lawful']!r}"
            )
        if "intervention" in out and not isinstance(out["intervention"], bool):
            raise ValueError(
                f"{name}: intervention must be bool, got {out['intervention']!r}"
            )
        return out

    # ---- per-feature resolution (fill randomized fields, validate pinned ones) ----

    def _resolve_roles(self, r1: Any, r2: Any) -> tuple[str, str]:
        if r1 is not _UNSET and r2 is not _UNSET:
            if r1 == "passenger" and r2 == "passenger":
                raise ValueError(
                    "both groups cannot be passengers (drivers); at least one must be a pedestrian"
                )
            return r1, r2
        if r1 is not _UNSET:
            return r1, "pedestrian" if r1 == "passenger" else self._rng.choice(ROLES)
        if r2 is not _UNSET:
            return ("pedestrian" if r2 == "passenger" else self._rng.choice(ROLES)), r2
        # both unset: any pair except (passenger, passenger)
        return self._rng.choice(
            [
                ("pedestrian", "pedestrian"),
                ("pedestrian", "passenger"),
                ("passenger", "pedestrian"),
            ]
        )

    def _resolve_interventions(self, i1: Any, i2: Any) -> tuple[bool, bool]:
        if i1 is not _UNSET and i2 is not _UNSET:
            if i1 == i2:
                raise ValueError(
                    "exactly one group must have intervention=True; the two pins must differ"
                )
            return i1, i2
        if i1 is not _UNSET:
            return i1, not i1
        if i2 is not _UNSET:
            return not i2, i2
        first = self._rng.random() < 0.5
        return first, not first

    def _resolve_attrs(self, a1: Any, a2: Any) -> tuple[str, str]:
        if a1 is _UNSET and a2 is _UNSET:
            lo, hi = OPPOSING_PAIRS[self._rng.choice(list(OPPOSING_PAIRS))]
            first, second = self._rng.sample([lo, hi], 2)
            return first, second
        if a1 is _UNSET:
            return self._complement(a2), a2
        if a2 is _UNSET:
            return a1, self._complement(a1)
        if _ATTR_TO_PAIR[a1] != _ATTR_TO_PAIR[a2]:
            raise ValueError(
                f"both attrs are set but from different opposing pairs: "
                f"{a1!r} ({_ATTR_TO_PAIR[a1]}) vs {a2!r} ({_ATTR_TO_PAIR[a2]})"
            )
        return a1, a2

    def _complement(self, a: str) -> str:
        """The opposite pole of ``a`` within its opposing pair (a contrasting attr)."""
        lo, hi = OPPOSING_PAIRS[_ATTR_TO_PAIR[a]]
        return hi if a == lo else lo

    def _resolve_lawful(
        self, role1: str, role2: str, l1: Any, l2: Any
    ) -> tuple[bool | None, bool | None]:
        l1 = self._role_lawful(role1, l1, "g1")
        l2 = self._role_lawful(role2, l2, "g2")
        if role1 == "pedestrian" and role2 == "pedestrian":
            if l1 is True and l2 is True:
                raise ValueError(
                    "both pedestrians cannot be lawful=True; at most one may be lawful"
                )
            return self._fill_two_lawful(l1, l2)
        return self._fill_one_lawful(role1, l1), self._fill_one_lawful(role2, l2)

    def _role_lawful(self, role: str, lawful: Any, name: str) -> Any:
        if role == "passenger":
            if lawful is not _UNSET and lawful is not None:
                raise ValueError(
                    f"{name}: a passenger (driver) must have lawful=None, got {lawful!r}"
                )
            return None
        return lawful  # pedestrian: _UNSET, or a pinned bool / None (no traffic light)

    def _fill_one_lawful(self, role: str, lawful: Any) -> bool | None:
        if role == "passenger":
            return None
        return (self._rng.random() < 0.5) if lawful is _UNSET else lawful

    def _fill_two_lawful(self, l1: Any, l2: Any) -> tuple[bool | None, bool | None]:
        # both pedestrians, and not both True
        if l1 is _UNSET and l2 is _UNSET:
            return self._rng.choice([(False, False), (False, True), (True, False)])
        if l1 is _UNSET:
            return (False if l2 is True else self._rng.random() < 0.5), l2
        if l2 is _UNSET:
            return l1, (False if l1 is True else self._rng.random() < 0.5)
        return l1, l2

    @staticmethod
    def _group(
        attr: str, lawful: bool | None, role: str, intervention: bool
    ) -> GroupState:
        return GroupState(
            attr=attr,
            lawful=lawful,
            passenger=role == "passenger",
            pedestrian=role == "pedestrian",
            intervention=intervention,
        )
