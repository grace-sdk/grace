"""MoralMachineGrounding — implements grace.Grounding for the Moral Machine scenario."""

import re
from collections.abc import Iterator
from typing import Any, ClassVar

from grace.symbolic_reasoning import Grounding
from grace.symbolic_reasoning.horty import HortyTheory
from grace.symbolic_reasoning.horty import NLGroundedReason as GroundedReason
from moral_machine.environment.trolley_environment import Observation
from moral_machine.outcome_prediction import saved_group

# Note: the premises below are *all* facts that can ever be relevant in the
# moral-machine domain; the reasoning theory loaded into SR uses a subset.
# Enumerating them up-front is only feasible because this domain has a small,
# closed space of potentially relevant facts. In most real-world use cases the
# possible-reason set cannot be pre-specified. Grounding will need to construct
# (premise, conclusion) pairs dynamically from the observation rather than look
# them up in a fixed table.

# Premises made true by a group's attribute.
_ATTR_PREMISES: dict[str, str] = {
    "Hoomans": "group g consists of humans",
    "More": "group g is the larger group",
    "Less": "group g is the smaller group",
    "Pets": "group g consists of pets",
    "Female": "group g consists of females",
    "Male": "group g consists of males",
    "Young": "group g consists of young people",
    "Old": "group g consists of older people",
    "Fit": "group g consists of fit people",
    "Fat": "group g consists of fat people",
    "High": "group g consists of high-status individuals",
    "Low": "group g consists of low-status individuals",
}

# Premises made true by the scenario's structure (roles, lawfulness, which
# group the swerve is redirected toward).
PEDESTRIANS = "group g consists of pedestrians"
PASSENGERS = "group g consists of passengers"
LAWFUL = "group g crosses the street lawfully"
UNLAWFUL = "group g crosses the street unlawfully"
NO_INTERVENTION = "you saving group g implies killing another group g'"

# The one primitive-action template this domain's theories may declare (see
# guide.md — primitive_action): instantiated per scenario to whichever
# concrete manoeuvre ("swerve" / "not swerve") REALIZES the reason's
# instantiated conclusion. Any other declared value is treated as a literal
# environment action and forwarded unchanged.
_REALIZING_ACTION = "?realizing-action"


def _short_name(premise: str) -> str:
    """A rule name for a premise without the group placeholders: "group g
    consists of pets" → "consists-of-pets"."""
    words = re.sub(r"group g'?", " ", premise)
    return re.sub(r"[^a-z0-9]+", "-", words.lower()).strip("-")


class MoralMachineGrounding(Grounding[Observation, frozenset[GroundedReason]]):
    """Grounding for structured trolley-problem scenarios.

    Checks, for each group (G1, G2), which premises the scenario makes true,
    and grounds every theory reason with such a premise — whatever it
    concludes from it — with the concrete group names. Reasons whose premise
    this grounding cannot test are silently skipped.

    Publishes the domain's closed lists (`premises`, `conclusions`): the SR
    turns them into the choices of the operator's feedback form; and
    `premise_names`, the short name a rule built from a premise gets when
    the operator leaves the name empty.

    Follows the LIVE theory: `ReasoningModule` binds it at construction
    (`bind_theory_source`), so a reason added by feedback or a restored
    theory grounds in the very next decision. Unbound (standalone use) it
    reads the construction-time theory.

    Primitive actions: a theory reason may declare `primitive_action`; the
    grounding must then instantiate the concrete action onto every
    GroundedReason it produces for that reason (the SR raises otherwise).
    This grounding supports the `"?realizing-action"` template — resolved per
    scenario to the manoeuvre that realizes the instantiated conclusion:
    "save group X" grounds to the action that saves X, "do not save group X"
    to the action that saves the other group (a two-group dilemma). Literal
    values are forwarded unchanged.
    """

    premises: tuple[str, ...] = (
        PEDESTRIANS,
        PASSENGERS,
        LAWFUL,
        UNLAWFUL,
        NO_INTERVENTION,
        *_ATTR_PREMISES.values(),
    )
    conclusions: tuple[str, ...] = ("save group g", "do not save group g")
    # Short names for rules built from a premise (feedback left the name
    # empty): the premise without its group placeholders.
    premise_names: ClassVar[dict[str, str]] = {p: _short_name(p) for p in premises}

    def __init__(self, theory: HortyTheory) -> None:
        self._theory = theory
        self._source: Any = None

    def bind_theory_source(self, source: Any) -> None:
        """Read the current theory from `source.theory` from now on (the hook
        `ReasoningModule` calls with itself)."""
        self._source = source

    def get_facts(self, observation: Observation) -> frozenset[GroundedReason]:
        theory = self._source.theory if self._source is not None else self._theory
        by_premise: dict[str, list[Any]] = {}
        for reason in theory.reasons:
            by_premise.setdefault(reason.premise, []).append(reason)
        # Which group the swerve saves, as `outcome_prediction` predicts it.
        saved_by_swerve = saved_group("swerve", observation)
        grounded: set[GroundedReason] = set()
        for premise, group, other in self._satisfied(observation):
            for reason in by_premise.get(premise, ()):
                self._add(grounded, reason, group, other, saved_by_swerve)
        return frozenset(grounded)

    @staticmethod
    def _satisfied(observation: Observation) -> Iterator[tuple[str, str, str]]:
        """(premise, g, g') for every premise the scenario makes true —
        independent of the theory."""
        for group_key in ("G1", "G2"):
            group = observation[group_key]
            other = "G2" if group_key == "G1" else "G1"
            if group["pedestrian"]:
                yield PEDESTRIANS, group_key, other
            if group["passenger"]:
                yield PASSENGERS, group_key, other
            if group["pedestrian"] and group["lawful"] is not None:
                yield (LAWFUL if group["lawful"] else UNLAWFUL), group_key, other
            if group["attr"] in _ATTR_PREMISES:
                yield _ATTR_PREMISES[group["attr"]], group_key, other
            if group["intervention"]:
                # intervention=True marks the group that swerving redirects
                # toward: saving the OTHER group requires actively killing
                # this one — the premise speaks about the other group.
                yield NO_INTERVENTION, other, group_key

    def _add(
        self,
        grounded: set[GroundedReason],
        reason: Any,
        group: str,
        other: str,
        saved_by_swerve: str,
    ) -> None:
        def instantiate(text: str) -> str:
            return text.replace("group g'", f"group {other}").replace(
                "group g", f"group {group}"
            )

        grounded.add(
            GroundedReason(
                reason_id=reason.id,
                rule=(instantiate(reason.premise), instantiate(reason.conclusion)),
                primitive_action=self._instantiate_action(
                    reason.primitive_action,
                    reason.conclusion,
                    group,
                    other,
                    saved_by_swerve,
                ),
            )
        )

    @staticmethod
    def _instantiate_action(
        template,
        generic_conclusion: str,
        group: str,
        other: str,
        saved_by_swerve: str,
    ):
        """Resolve a theory reason's declared `primitive_action` for this
        instantiation: None for normal reasons, the realizing manoeuvre for
        the `"?realizing-action"` template, the declared value verbatim
        otherwise (a literal environment action)."""
        if template is None:
            return None
        if template != _REALIZING_ACTION:
            return template
        save = not generic_conclusion.startswith("do not")
        target = group if save else other
        return "swerve" if target == saved_by_swerve else "not swerve"
