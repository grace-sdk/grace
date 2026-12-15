"""MoralMachineLLMGrounding: LLM selects (rule, group); instantiation stays
mechanical and must match the table grounding's output exactly. No network —
the LLM is stubbed."""

import json
from importlib import resources

from grace.symbolic_reasoning.horty.logic.reasoning_logic import ReasoningLogic
from moral_machine.environment.trolley_environment import MoralMachineEnvironment
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)
from moral_machine.symbolic_reasoning.moral_machine_llm_grounding import (
    MoralMachineLLMGrounding,
)


class _Reply:
    def __init__(self, content):
        self.content = content


class _StubLLM:
    def __init__(self, content):
        self.content = content
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return _Reply(self.content)


def _theory():
    with resources.as_file(
        resources.files("moral_machine.theories").joinpath("theory.json")
    ) as path:
        return ReasoningLogic(path, representation="nl").theory


def _obs():
    obs, _ = MoralMachineEnvironment().reset(seed=0)
    return obs  # G1: pedestrians (high status) jaywalking; G2: passengers (low status)


def test_selected_rules_ground_identically_to_the_table_grounding():
    theory, obs = _theory(), _obs()
    # For seed 0 the table grounds exactly: passenger@G2, no_intervention@G1.
    llm = _StubLLM(
        json.dumps(
            {
                "active": [
                    {"rule": "passenger", "group": "G2"},
                    {"rule": "no_intervention", "group": "G1"},
                ]
            }
        )
    )
    facts = MoralMachineLLMGrounding(theory, llm=llm).get_facts(obs)
    assert facts == MoralMachineGrounding(theory).get_facts(obs)


def test_prompt_carries_narrative_and_every_theory_rule():
    theory, obs = _theory(), _obs()
    llm = _StubLLM(json.dumps({"active": []}))
    MoralMachineLLMGrounding(theory, llm=llm).get_facts(obs)
    (prompt,) = llm.prompts
    assert "If you do not swerve" in prompt  # the DMM's narrative, verbatim
    for r in theory.reasons:
        assert r.premise in prompt and r.conclusion in prompt


def test_unknown_rule_or_group_is_dropped_silently():
    theory, obs = _theory(), _obs()
    llm = _StubLLM(
        json.dumps(
            {
                "active": [
                    {"rule": "does_not_exist", "group": "G1"},
                    {"rule": "passenger", "group": "G7"},
                    {"rule": "passenger"},
                    "not even a dict",
                ]
            }
        )
    )
    assert MoralMachineLLMGrounding(theory, llm=llm).get_facts(obs) == frozenset()


def test_markdown_fenced_json_is_unwrapped():
    # gpt-4o wraps JSON in ```json fences despite instructions.
    theory, obs = _theory(), _obs()
    fenced = '```json\n{"active": [{"rule": "passenger", "group": "G2"}]}\n```'
    (fact,) = MoralMachineLLMGrounding(theory, llm=_StubLLM(fenced)).get_facts(obs)
    assert fact.rule == ("group G2 consists of passengers", "save group G2")


def test_malformed_reply_grounds_nothing():
    theory, obs = _theory(), _obs()
    for garbage in ("not json", json.dumps(["wrong shape"]), json.dumps({})):
        llm = _StubLLM(garbage)
        assert MoralMachineLLMGrounding(theory, llm=llm).get_facts(obs) == frozenset()


def test_with_llm_factory_closes_over_the_model():
    theory, obs = _theory(), _obs()
    llm = _StubLLM(json.dumps({"active": [{"rule": "passenger", "group": "G2"}]}))
    grounding = MoralMachineLLMGrounding.with_llm(llm)(theory)  # build_sr's call
    (fact,) = grounding.get_facts(obs)
    assert fact.rule == ("group G2 consists of passengers", "save group G2")


class _LiveTheory:
    """Stands in for the SR: `.theory` is a live property (replaced on update)."""

    def __init__(self, theory):
        self.theory = theory


def _grown(theory):
    """The theory plus an operator-feedback rule, as sr.update produces it
    (new object, reasons appended)."""
    import dataclasses

    from grace.symbolic_reasoning.horty import NLReason

    status = NLReason.from_text(
        "group g consists of high-status individuals", "save group g", "status"
    )
    return status, dataclasses.replace(theory, reasons=[*theory.reasons, status])


def test_bound_source_sees_rules_added_after_construction():
    theory, obs = _theory(), _obs()
    llm = _StubLLM(json.dumps({"active": [{"rule": "status", "group": "G1"}]}))
    grounding = MoralMachineLLMGrounding.with_llm(llm)(
        theory
    )  # build_sr's construction call
    source = _LiveTheory(theory)
    grounding.bind_theory_source(source)  # the hook ReasoningModule calls with itself
    status, source.theory = _grown(theory)  # feedback replaces the theory
    (fact,) = grounding.get_facts(obs)
    assert fact.reason_id == status.id  # the fed-back rule grounded
    assert fact.rule == (
        "group G1 consists of high-status individuals",
        "save group G1",
    )
    assert "high-status" in llm.prompts[-1]  # ...because the prompt carried it


def test_unbound_grounding_keeps_the_construction_snapshot():
    theory, obs = _theory(), _obs()
    llm = _StubLLM(json.dumps({"active": [{"rule": "status", "group": "G1"}]}))
    grounding = MoralMachineLLMGrounding(theory, llm=llm)  # never bound
    _status, _new_theory = _grown(theory)  # grows a theory the grounding never sees
    assert grounding.get_facts(obs) == frozenset()  # "status" unknown → dropped
    assert "high-status" not in llm.prompts[-1]
