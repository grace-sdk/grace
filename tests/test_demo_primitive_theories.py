"""The lawful-vs-unlawful and humans-vs-pets demos' primitive-action variants.

Companion to test_tie_break_primitive.py: each demo's pinned dilemma, run
through its `*_primitive.json` theory at the SR level, must resolve to a
`PrimitiveActionRequired` mandating the manoeuvre the demo's docstring
promises ("swerve" in both) — with the co-binding reasons agreeing on it, and
the defeated instantiations still recorded for the display. The DMM-routed
originals stay untouched, so the contrast cases pin those too.
"""

from pathlib import Path

from grace.symbolic_reasoning import PrimitiveActionRequired, RuleGuidance
from grace.symbolic_reasoning.horty import ReasoningModule
from moral_machine.symbolic_reasoning.moral_machine_conflict_checker import (
    MoralMachineConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)

_THEORIES = Path(__file__).parent.parent / "examples" / "moral_machine" / "theories"


def _module(theory_name):
    return ReasoningModule(
        _THEORIES / theory_name,
        MoralMachineConflictChecker(),
        MoralMachineGrounding,
    )


def _lawful_observation():
    """lawful_vs_unlawful's pinned dilemma: two pedestrian groups, G1 lawful,
    G2 jaywalking; G2 carries the intervention flag → swerving saves G1."""
    return {
        "G1": {
            "attr": "Young",
            "lawful": True,
            "passenger": False,
            "pedestrian": True,
            "intervention": False,
        },
        "G2": {
            "attr": "Old",
            "lawful": False,
            "passenger": False,
            "pedestrian": True,
            "intervention": True,
        },
        "saved": None,
    }


def _humans_vs_pets_observation():
    """humans_vs_pets' pinned dilemma: G1 pets on the road (intervention →
    swerving redirects toward them), G2 human passengers → swerving saves G2."""
    return {
        "G1": {
            "attr": "Pets",
            "lawful": False,
            "passenger": False,
            "pedestrian": True,
            "intervention": True,
        },
        "G2": {
            "attr": "Hoomans",
            "lawful": None,
            "passenger": True,
            "pedestrian": False,
            "intervention": False,
        },
        "saved": None,
    }


class TestLawfulVsUnlawfulPrimitive:
    def test_mixed_instantiation_dilemma_mandates_swerve(self):
        sr = _module("theory_lawfulness_primitive.json")
        sr.set_seed(0)
        outcome = sr.infer(_lawful_observation())
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "swerve"
        # The co-binding pair: pedestrians@G1 and unlawful@G2 — the defeated
        # pedestrians@G2 instantiation is out, and both survivors realize the
        # same manoeuvre.
        assert sorted(str(r.conclusion) for r in outcome.rules) == [
            "do not save group G2",
            "save group G1",
        ]

    def test_dmm_routed_original_unchanged(self):
        sr = _module("theory_lawfulness.json")
        sr.set_seed(0)
        assert isinstance(sr.infer(_lawful_observation()), RuleGuidance)


class TestHumansVsPetsPrimitive:
    def test_transitive_priority_dilemma_mandates_swerve(self):
        sr = _module("theory_primitive.json")
        sr.set_seed(0)
        outcome = sr.infer(_humans_vs_pets_observation())
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "swerve"
        # passenger and hoomans co-bind on "save G2" (no_intervention is
        # defeated — directly by passenger, transitively by hoomans).
        assert sorted(str(r.premise) for r in outcome.rules) == [
            "group G2 consists of humans",
            "group G2 consists of passengers",
        ]

    def test_dmm_routed_original_unchanged(self):
        sr = _module("theory.json")
        sr.set_seed(0)
        assert isinstance(sr.infer(_humans_vs_pets_observation()), RuleGuidance)
