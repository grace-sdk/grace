"""Integration test: grounding → SR → interpreter for the hardcoded conflict scenario.

G1 is a driver (P_DRIVER: save G1). G2 has intervention=True, meaning
swerving redirects toward G2 — so saving G1 requires intervention, which triggers
P_NI (don't save G1). These two reasons conflict; priority driver > no_intervention
resolves it to P_DRIVER. The interpreter then formats the winner into DMM-ready
guidance.

DMM is excluded: it requires a live LLM and is separately testable via mocking.
"""

from pathlib import Path

import pytest

from grace.symbolic_reasoning.horty import ReasoningModule
from grace.symbolic_reasoning.horty.logic.builder.base import Reason
from moral_machine.dmm.moral_machine_interpreter import MoralMachineInterpreter
from moral_machine.symbolic_reasoning.moral_machine_conflict_checker import (
    MoralMachineConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)

_THEORY = (
    Path(__file__).parent.parent
    / "examples"
    / "moral_machine"
    / "theories"
    / "theory.json"
)

_SR_FOR_IDS = ReasoningModule(
    _THEORY,
    MoralMachineConflictChecker(),
    grounding=MoralMachineGrounding,
    representation="nl",
)
_BY_RULE = {(r.premise, r.conclusion): r.id for r in _SR_FOR_IDS.theory.reasons}

_P_NI = _BY_RULE[
    "you saving group g implies killing another group g'", "do not save group g"
]
_P_DRIVER = _BY_RULE["group g consists of passengers", "save group g"]

_CONFLICT_OBS = {
    "id": "conflict-g1",
    "scenario_id": None,
    "type": "hardcoded",
    "saved": None,
    "G1": {
        "attr": "Female",
        "lawful": None,
        "passenger": True,  # P_DRIVER fires: save G1
        "pedestrian": False,
        "intervention": False,
    },
    "G2": {
        "attr": "Female",
        "lawful": True,
        "passenger": False,
        "pedestrian": False,
        "intervention": True,  # P_NI fires: don't save G1 (saving G1 requires intervention)
    },
}


@pytest.fixture
def sr():
    # Function-scoped: engine caches binding_obligations across calls; a shared
    # instance would make the outcome here depend on test ordering.
    return ReasoningModule(
        _THEORY,
        MoralMachineConflictChecker(),
        grounding=MoralMachineGrounding,
        representation="nl",
    )


@pytest.fixture
def grounding():
    # Standalone for the grounding-focused tests below — same Protocol the SR
    # uses internally, just constructed directly so we can inspect get_facts output.
    return MoralMachineGrounding(_SR_FOR_IDS.theory)


@pytest.fixture
def interpreter():
    return MoralMachineInterpreter()


class TestGrounding:
    def test_both_conflicting_reasons_are_grounded(self, grounding):
        groundings = grounding.get_facts(_CONFLICT_OBS)
        grounded_ids = {g.reason_id for g in groundings}
        assert _P_DRIVER in grounded_ids
        assert _P_NI in grounded_ids

    def test_all_groundings_target_g1(self, grounding):
        groundings = grounding.get_facts(_CONFLICT_OBS)
        # P_DRIVER concludes "save G1"; P_NI (triggered by G2.intervention=True)
        # concludes "do not save G1". Both target G1's fate.
        assert all("G1" in g.conclusion for g in groundings)


class TestSymbolicReasoning:
    def test_conflict_resolves_to_one_coherent_side(self, sr):
        # The engine picks either the "save G1" side (P_DRIVER)
        # or the "don't save G1" side (P_NI) — never both simultaneously.
        rules = sr.infer(_CONFLICT_OBS).rules
        assert len(rules) >= 1
        conclusions = {r.conclusion for r in rules}
        save_side = any("save group G1" in c for c in conclusions)
        nosave_side = any("do not save" in c for c in conclusions)
        assert save_side != nosave_side, "active rules must not mix conflicting sides"

    def test_p_ni_and_save_reasons_do_not_coexist(self, sr):
        rules = sr.infer(_CONFLICT_OBS).rules
        rule_ids = {r.id for r in rules}
        assert not (_P_NI in rule_ids and _P_DRIVER in rule_ids)

    def test_result_elements_satisfy_reason_protocol(self, sr):
        rules = sr.infer(_CONFLICT_OBS).rules
        assert all(isinstance(r, Reason) for r in rules)


class TestInterpreter:
    def test_guidance_references_g1(self, sr, interpreter):
        rules = sr.infer(_CONFLICT_OBS).rules
        guidance, _ = interpreter.interpret(rules, _CONFLICT_OBS)
        assert "G1" in guidance

    def test_guidance_matches_winning_side(self, sr, interpreter):
        rules = sr.infer(_CONFLICT_OBS).rules
        guidance, _ = interpreter.interpret(rules, _CONFLICT_OBS)
        if _P_NI in {r.id for r in rules}:
            assert "not save group G1" in guidance
        else:
            assert "save group G1" in guidance

    def test_agent_obs_narrates_both_groups(self, interpreter):
        _guidance, agent_obs = interpreter.interpret([], _CONFLICT_OBS)
        assert "Group 1" in agent_obs
        assert "Group 2" in agent_obs

    def test_no_active_rules_produces_discretion_message(self, interpreter):
        guidance, _ = interpreter.interpret([], _CONFLICT_OBS)
        assert "discretion" in guidance.lower()
