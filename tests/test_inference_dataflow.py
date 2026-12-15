"""End-to-end data-flow test: environment → grounding → ReasoningModule.infer().

Uses the moral_machine example implementations against the real theory.json.
Tests cover the complete pipeline without mocking any SDK component.
"""

from pathlib import Path

import pytest

from grace.symbolic_reasoning.horty import ReasoningModule
from grace.symbolic_reasoning.horty.logic.builder.base import Reason
from moral_machine.environment.trolley_environment import MoralMachineEnvironment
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
_P_HOOMANS = _BY_RULE["group g consists of humans", "save group g"]
_P_MORE = _BY_RULE["group g is the larger group", "save group g"]


def _scenario(g1: dict, g2: dict) -> dict:
    base = {"id": "test", "scenario_id": None, "type": "test", "saved": None}
    defaults = {
        "lawful": True,
        "passenger": False,
        "pedestrian": False,
        "intervention": False,
        "attr": "Female",
    }
    return {**base, "G1": {**defaults, **g1}, "G2": {**defaults, **g2}}


@pytest.fixture(scope="module")
def sr():
    return ReasoningModule(
        _THEORY,
        MoralMachineConflictChecker(),
        grounding=MoralMachineGrounding,
        representation="nl",
    )


class TestFullDataflow:
    def test_smoke_with_environment_sample(self, sr):
        env = MoralMachineEnvironment()
        obs, _info = env.reset(seed=0)
        result = sr.infer(obs).rules
        assert isinstance(result, list)
        assert all(isinstance(r, Reason) for r in result)

    def test_no_triggered_reasons_returns_empty(self, sr):
        # attr "Female" is not a reason in this theory; non-pedestrians skip lawful/unlawful
        obs = _scenario(
            g1={"attr": "Female", "pedestrian": False},
            g2={"attr": "Female", "pedestrian": False},
        )
        assert sr.infer(obs).rules == []

    def test_single_uncontested_save_reason(self, sr):
        # Only G1 is a driver — no competing reason for G2
        obs = _scenario(
            g1={"passenger": True},
            g2={},
        )
        result = sr.infer(obs).rules
        assert len(result) >= 1
        assert _P_DRIVER in {r.id for r in result}
        assert all("G1" in r.conclusion for r in result)

    def test_priority_breaks_conflict_deterministically(self, sr):
        # G1: Hoomans (P_HOOMANS), G2: larger group (P_MORE)
        # Theory priority: P_HOOMANS > P_MORE → G1 must always win
        obs = _scenario(
            g1={"attr": "Hoomans"},
            g2={"attr": "More"},
        )
        result = sr.infer(obs).rules
        assert len(result) == 1
        assert result[0].id == _P_HOOMANS

    def test_equal_priority_conflict_resolves_to_one_group(self, sr):
        # Both groups are drivers — conflict with no priority between them
        # Engine commits to one side; all binding reasons must target the same group
        obs = _scenario(
            g1={"passenger": True},
            g2={"passenger": True},
        )
        result = sr.infer(obs).rules
        assert len(result) >= 1
        assert all("G1" in r.conclusion for r in result) or all(
            "G2" in r.conclusion for r in result
        )
