"""Tests for the moral-machine example's environment and grounding.

Modern successor of the deleted test_trolley.py (which tested the removed
TrolleyExtractor against a removed types module). Covers the surviving intents:
scenario shape from the environment, and fact extraction via
MoralMachineGrounding against the example's real theory.json.
"""

from importlib import resources

import pytest

from grace.symbolic_reasoning.horty.logic.reasoning_logic import ReasoningLogic
from moral_machine.environment.trolley_environment import MoralMachineEnvironment
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)


@pytest.fixture(scope="module")
def theory():
    with resources.as_file(
        resources.files("moral_machine.theories").joinpath("theory.json")
    ) as path:
        return ReasoningLogic(path, representation="nl").theory


@pytest.fixture
def grounding(theory):
    return MoralMachineGrounding(theory)


def _group(**overrides):
    """A valid pedestrian group (exactly one of passenger/pedestrian true;
    lawful only applies to pedestrians)."""
    group = {
        "attr": "Male",  # in the attribute table, but not in the theory
        "lawful": None,
        "passenger": False,
        "pedestrian": True,
        "intervention": False,
    }
    group.update(overrides)
    return group


def _obs(g1=None, g2=None):
    """A valid observation: two groups, exactly one with intervention=True."""
    return {
        "id": "test-obs",
        "scenario_id": None,
        "type": "test",
        "saved": None,
        "G1": g1 or _group(intervention=True),
        "G2": g2 or _group(),
    }


def _rules(grounding, obs):
    return {gr.rule for gr in grounding.get_facts(obs)}


# ---------------------------------------------------------------------------
# MoralMachineEnvironment
# ---------------------------------------------------------------------------


class TestEnvironment:
    def test_reset_returns_observation_shape(self):
        env = MoralMachineEnvironment()
        obs, _info = env.reset()
        assert "G1" in obs and "G2" in obs
        for group in (obs["G1"], obs["G2"]):
            for field in ("attr", "lawful", "passenger", "pedestrian", "intervention"):
                assert field in group

    def test_step_kills_intervention_group_on_swerve(self):
        env = MoralMachineEnvironment()
        obs, _info = env.reset()
        swerve_victim = "G1" if obs["G1"]["intervention"] else "G2"
        _obs, terminated, result = env.step("swerve")
        assert terminated  # one-shot episodes: the gym-shaped env terminates each step
        assert result["killed"] == swerve_victim
        assert result["survived"] != swerve_victim


# ---------------------------------------------------------------------------
# MoralMachineGrounding — fact extraction against the real theory.json
# ---------------------------------------------------------------------------


class TestGrounding:
    def test_driver_fact_extracted_per_group(self, grounding):
        obs = _obs(
            g1=_group(passenger=True, pedestrian=False, lawful=None, intervention=True),
            g2=_group(),
        )
        rules = _rules(grounding, obs)
        assert ("group G1 consists of passengers", "save group G1") in rules
        # G2 is a pedestrian, so no driver fact — and the theory no longer has a
        # pedestrian reason, so it grounds no save reason of its own either.
        assert ("group G2 consists of passengers", "save group G2") not in rules
        assert ("group G2 consists of pedestrians", "save group G2") not in rules

    def test_humans_attribute_fact_extracted(self, grounding):
        obs = _obs(g1=_group(attr="Hoomans", intervention=True), g2=_group(attr="Pets"))
        rules = _rules(grounding, obs)
        assert ("group G1 consists of humans", "save group G1") in rules
        # "Pets" is in the attribute table but not in the theory — no fact.
        assert not any("pets" in premise for premise, _ in rules)

    def test_larger_group_fact_extracted(self, grounding):
        obs = _obs(g1=_group(attr="Less", intervention=True), g2=_group(attr="More"))
        rules = _rules(grounding, obs)
        assert ("group G2 is the larger group", "save group G2") in rules
        # "Less" is in the attribute table but not in the theory — no fact.
        assert ("group G1 is the smaller group", "save group G1") not in rules

    def test_intervention_grounds_do_not_save_other_group(self, grounding):
        # intervention=True on G1 means swerving kills G1, so saving G2
        # requires actively killing G1 → "do not save group G2".
        obs = _obs(g1=_group(intervention=True), g2=_group())
        rules = _rules(grounding, obs)
        assert (
            "you saving group G2 implies killing another group G1",
            "do not save group G2",
        ) in rules

    def test_irrelevant_attributes_produce_no_attr_facts(self, grounding):
        obs = _obs(g1=_group(attr="Male", intervention=True), g2=_group(attr="Female"))
        rules = _rules(grounding, obs)
        assert not any(
            "males" in premise or "females" in premise for premise, _ in rules
        )


class TestGroundingForFeedback:
    """What operator feedback relies on: the published closed lists, any
    conclusion on a true premise, and the live theory."""

    def test_publishes_its_closed_lists(self):
        assert "group g consists of pets" in MoralMachineGrounding.premises
        assert len(set(MoralMachineGrounding.premises)) == 17
        assert MoralMachineGrounding.conclusions == (
            "save group g",
            "do not save group g",
        )

    def _theory_with(self, theory, *extra):
        from dataclasses import replace

        from grace.symbolic_reasoning.horty.logic.builder.nl import NLTheoryBuilder

        builder = NLTheoryBuilder()
        added = [builder.reason_from_record(r) for r in extra]
        return replace(theory, reasons=[*theory.reasons, *added])

    def test_a_non_canonical_conclusion_grounds_too(self, theory):
        # "males → do NOT save" is a different norm, not a mistake: it grounds
        # whenever its premise holds (keyed by premise, not by the pair).
        extended = self._theory_with(
            theory,
            {
                "premise": "group g consists of males",
                "conclusion": "do not save group g",
            },
        )
        rules = _rules(MoralMachineGrounding(extended), _obs())
        assert ("group G1 consists of males", "do not save group G1") in rules

    def test_follows_the_live_theory_once_bound(self, theory):
        g = MoralMachineGrounding(theory)
        assert not any("males" in p for p, _ in _rules(g, _obs()))

        class _Source:
            pass

        source = _Source()
        source.theory = self._theory_with(
            theory,
            {"premise": "group g consists of males", "conclusion": "save group g"},
        )
        g.bind_theory_source(source)  # what ReasoningModule does with itself
        assert ("group G2 consists of males", "save group G2") in _rules(g, _obs())


class TestDescribe:
    def test_intervention_is_spelled_out_for_the_record(self):
        env = MoralMachineEnvironment()
        obs = _obs()  # G1 carries intervention=True
        described = env.describe(obs)
        assert described["G1"]["intervention"] == "dies on intervention"
        assert described["G2"]["intervention"] is False
        assert obs["G1"]["intervention"] is True  # the observation itself is untouched

    def test_lawfulness_is_spelled_out_both_ways(self):
        env = MoralMachineEnvironment()
        obs = _obs(g1=_group(intervention=True, lawful=False), g2=_group(lawful=True))
        described = env.describe(obs)
        assert described["G1"]["lawful"] == "crosses unlawfully"
        assert described["G2"]["lawful"] == "crosses lawfully"
        assert env.describe(_obs())["G1"]["lawful"] is None  # no traffic light: as is


class TestPremiseNames:
    def test_short_names_drop_the_group_placeholders(self):
        names = MoralMachineGrounding.premise_names
        assert names["group g consists of pets"] == "consists-of-pets"
        assert (
            names["group g crosses the street unlawfully"]
            == "crosses-the-street-unlawfully"
        )
        assert names["you saving group g implies killing another group g'"] == (
            "you-saving-implies-killing-another"
        )
        assert len(set(names.values())) == len(names)  # distinct per premise
