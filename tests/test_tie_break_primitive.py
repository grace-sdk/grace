"""The tie-break demo's primitive-action variant, end to end at the SR level.

`theory_tie_primitive.json` declares `"?realizing-action"` on both tied
reasons; `MoralMachineGrounding` instantiates it to the manoeuvre realizing
each reason's conclusion. Whichever reason wins the draw yields a
`PrimitiveActionRequired` outcome — GRACE forwards its action to the
environment with the DMM and Guard bypassed. Pins the template resolution,
the outcome type for both draw results, and the contrast with the plain
theory (which still routes through the DMM).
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


def _tie_observation():
    """The demo's pinned dilemma: G1 passengers (saved by swerving, since G2
    carries the intervention flag), G2 pedestrians jaywalking."""
    return {
        "G1": {
            "attr": "Male",
            "lawful": None,
            "passenger": True,
            "pedestrian": False,
            "intervention": False,
        },
        "G2": {
            "attr": "Female",
            "lawful": False,
            "passenger": False,
            "pedestrian": True,
            "intervention": True,
        },
        "saved": None,
    }


def _module(theory_name):
    return ReasoningModule(
        _THEORIES / theory_name,
        MoralMachineConflictChecker(),
        MoralMachineGrounding,
    )


class TestPrimitiveTieBreak:
    def test_tie_resolves_to_a_mandated_action(self):
        sr = _module("theory_tie_primitive.json")
        sr.set_seed(0)
        outcome = sr.infer(_tie_observation())
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action in ("swerve", "not swerve")

    def test_winner_maps_to_its_realizing_manoeuvre_and_both_draws_occur(self):
        # G2 carries the intervention flag → swerving saves G1: `passengers`
        # ("save group G1") must ground to "swerve", `no_intervention`
        # ("do not save group G1") to "not swerve".
        seen = set()
        for seed in range(16):
            sr = _module("theory_tie_primitive.json")
            sr.set_seed(seed)
            outcome = sr.infer(_tie_observation())
            assert isinstance(outcome, PrimitiveActionRequired)
            expected = (
                "swerve"
                if str(outcome.reason.conclusion) == "save group G1"
                else "not swerve"
            )
            assert outcome.action == expected
            seen.add(outcome.action)
        assert seen == {"swerve", "not swerve"}  # the coin genuinely flips

    def test_plain_tie_theory_still_routes_to_the_dmm(self):
        sr = _module("theory_tie.json")
        sr.set_seed(0)
        outcome = sr.infer(_tie_observation())
        assert isinstance(outcome, RuleGuidance)

    def test_normal_reasons_still_ground_without_actions(self):
        # `hoomans` in the primitive theory declares no action — a scenario
        # where only normal reasons trigger keeps the DMM path.
        sr = _module("theory_tie_primitive.json")
        obs = _tie_observation()
        obs["G1"]["passenger"] = False  # passengers never triggers
        obs["G2"]["intervention"] = False  # no_intervention never triggers
        obs["G1"]["attr"] = "Hoomans"  # hoomans (normal) does
        sr.set_seed(0)
        outcome = sr.infer(obs)
        assert isinstance(outcome, RuleGuidance)
        assert [str(r.conclusion) for r in outcome.rules] == ["save group G1"]
