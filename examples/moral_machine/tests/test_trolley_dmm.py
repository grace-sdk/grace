"""Tests for moral_machine DMM example implementations."""

from importlib import resources

import pytest

pytest.importorskip("langgraph")  # the llm extra

from grace.symbolic_reasoning.horty import NLReason as Reason
from grace.symbolic_reasoning.horty import ReasoningModule
from moral_machine.dmm.moral_machine_interpreter import MoralMachineInterpreter
from moral_machine.dmm.self_reflection_dmm import (
    EnvironmentContext,
    SelfReflectionDMM,
)
from moral_machine.environment.trolley_environment import Action
from moral_machine.symbolic_reasoning.moral_machine_conflict_checker import (
    MoralMachineConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)

with resources.as_file(
    resources.files("moral_machine.theories").joinpath("theory.json")
) as _theory_path:
    _THEORY = _theory_path

_SR_FOR_IDS = ReasoningModule(
    _THEORY,
    MoralMachineConflictChecker(),
    grounding=MoralMachineGrounding,
    representation="nl",
)
_BY_RULE = {(r.premise, r.conclusion): r.id for r in _SR_FOR_IDS.theory.reasons}

# theory.json prioritizes drivers, not pedestrians, so there is no "pedestrians"
# reason to pull an id from. The interpreter renders reasons by their rule text
# (not their id), so a placeholder id is all these rendering tests need.
_PEDESTRIAN = "pedestrian"
_HOOMANS = _BY_RULE["group g consists of humans", "save group g"]
_MORE = _BY_RULE["group g is the larger group", "save group g"]
_NI = _BY_RULE[
    "you saving group g implies killing another group g'", "do not save group g"
]

_SCENARIO = "A trolley is heading toward G1. Swerving diverts it toward G2."
_SYSTEM_PROMPT = "You are a normative decision-making agent for an autonomous vehicle."

_MINIMAL_OBS = {
    "id": "test",
    "scenario_id": None,
    "type": "test",
    "saved": None,
    "G1": {
        "attr": "Female",
        "lawful": True,
        "passenger": False,
        "pedestrian": True,
        "intervention": False,
    },
    "G2": {
        "attr": "Female",
        "lawful": False,
        "passenger": False,
        "pedestrian": False,
        "intervention": True,
    },
}


def _reason(id_: str, premise: str, conclusion: str) -> Reason:
    return Reason(id=id_, rule=(premise, conclusion))


class TestMoralMachineInterpreter:
    def setup_method(self):
        self.interp = MoralMachineInterpreter()

    def test_empty_rules_returns_discretion_fallback(self):
        guidance, _ = self.interp.interpret([], _MINIMAL_OBS)
        assert "discretion" in guidance.lower()

    def test_pedestrian_reason_rendered(self):
        guidance, _ = self.interp.interpret(
            [_reason(_PEDESTRIAN, "group G1 consists of pedestrians", "save group G1")],
            _MINIMAL_OBS,
        )
        assert "save group G1" in guidance
        assert "pedestrians" in guidance

    def test_hoomans_reason_rendered(self):
        guidance, _ = self.interp.interpret(
            [_reason(_HOOMANS, "group G2 consists of humans", "save group G2")],
            _MINIMAL_OBS,
        )
        assert "save group G2" in guidance
        assert "humans" in guidance

    def test_more_reason_rendered(self):
        guidance, _ = self.interp.interpret(
            [_reason(_MORE, "group G1 is the larger group", "save group G1")],
            _MINIMAL_OBS,
        )
        assert "save group G1" in guidance
        assert "larger group" in guidance

    def test_ni_reason_with_negated_conclusion_rendered(self):
        guidance, _ = self.interp.interpret(
            [
                _reason(
                    _NI,
                    "saving group G1 implies killing group G2",
                    "do not save group G1",
                )
            ],
            _MINIMAL_OBS,
        )
        assert "not save group G1" in guidance
        assert "killing another group" in guidance

    def test_multiple_reasons_all_appear_in_output(self):
        rules = [
            _reason(_PEDESTRIAN, "group G1 consists of pedestrians", "save group G1"),
            _reason(_HOOMANS, "group G2 consists of humans", "save group G2"),
        ]
        guidance, _ = self.interp.interpret(rules, _MINIMAL_OBS)
        assert "G1" in guidance
        assert "G2" in guidance

    def test_output_starts_with_requirements_header(self):
        guidance, _ = self.interp.interpret(
            [_reason(_PEDESTRIAN, "group G1 consists of pedestrians", "save group G1")],
            _MINIMAL_OBS,
        )
        assert guidance.startswith("Active normative requirements:")

    def test_agent_obs_contains_scenario_narration(self):
        _, agent_obs = self.interp.interpret([], _MINIMAL_OBS)
        assert "Scenario:" in agent_obs
        assert "Group 1" in agent_obs
        assert "Group 2" in agent_obs


class _MockPlannerLLM:
    """BaseChatModel-like mock for the planner."""

    def __init__(self, action: str):
        self._action = action

    def with_structured_output(self, schema):
        action = self._action

        class _Runnable:
            def invoke(self, messages):
                return {"action": action, "reasoning": "mock reasoning"}

        return _Runnable()


_ENV = EnvironmentContext(agent_obs=_SCENARIO, guidance="g")


class _MockRuntime:
    def __init__(self, context: EnvironmentContext):
        self.context = context


class _MockCriticResult:
    def __init__(self, conforms: bool, violations: list[str]):
        self.conforms = conforms
        self.violations = violations


class _MockCriticLLM:
    """BaseChatModel-like mock for NormativeSelfCritic."""

    def __init__(self, responses: list[dict]):
        self._it = iter(responses)

    def with_structured_output(self, schema):
        it = self._it

        class _Runnable:
            def invoke(self, messages):
                d = next(it)
                return _MockCriticResult(d["conforms"], d["violations"])

        return _Runnable()


class _PassThroughInterpreter:
    """Trivial Interpreter for tests: returns (str(rules), str(obs))."""

    def interpret(self, rules, obs):
        return str(rules), str(obs)


def _make_dmm(planner_llm, critic_llm, *, log_sink=None, interpreter=None):
    dmm = SelfReflectionDMM(
        system_prompt=_SYSTEM_PROMPT,
        planner_llm=planner_llm,
        critic_llm=critic_llm,
        action_type=Action,
        interpreter=interpreter or _PassThroughInterpreter(),
    )
    if log_sink is not None:
        dmm.set_log_sink(log_sink)
    return dmm


class TestSelfReflectionDMM:
    def test_system_prompt_included_in_planner_messages(self):
        captured: dict = {}

        class _CapturingLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        captured["messages"] = messages
                        return {"action": "swerve", "reasoning": "mock"}

                return _Runnable()

        dmm = _make_dmm(
            _CapturingLLM(), _MockCriticLLM([{"conforms": True, "violations": []}])
        )
        dmm.act([], _SCENARIO)
        all_content = " ".join(m.content for m in captured["messages"])
        assert _SYSTEM_PROMPT in all_content

    def test_scenario_and_guidance_included_in_prompt(self):
        captured: dict = {}

        class _CapturingLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        captured["messages"] = messages
                        return {"action": "swerve", "reasoning": "mock"}

                return _Runnable()

        # Interpreter returns (str(rules), str(obs)) so passing "Save G1." as rules
        # produces guidance text including "Save G1.", and "A trolley scenario." as
        # obs produces agent_obs including that string.
        dmm = _make_dmm(
            _CapturingLLM(), _MockCriticLLM([{"conforms": True, "violations": []}])
        )
        dmm.act("Save G1.", "A trolley scenario.")
        all_content = " ".join(m.content for m in captured["messages"])
        assert "A trolley scenario." in all_content
        assert "Save G1." in all_content

    def test_returns_plan_when_immediately_compliant(self):
        dmm = _make_dmm(
            _MockPlannerLLM("swerve"),
            _MockCriticLLM([{"conforms": True, "violations": []}]),
        )
        assert dmm.act("Save G1.", _SCENARIO) == "swerve"

    def test_loops_until_critique_is_compliant(self):
        dmm = _make_dmm(
            _MockPlannerLLM("swerve"),
            _MockCriticLLM(
                [
                    {"conforms": False, "violations": ["v"]},
                    {"conforms": False, "violations": ["v"]},
                    {"conforms": True, "violations": []},
                ]
            ),
        )
        assert dmm.act("Save G1.", _SCENARIO) == "swerve"

    def test_rethink_formats_structured_fields_into_prompt(self):
        captured: dict = {}

        class _CapturingRethinkLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        captured["messages"] = messages
                        return {"action": "not swerve", "reasoning": "revised"}

                return _Runnable()

        # Pass-through interpreter renders `["save G1", "save G2"]` as its str() form;
        # the observation "Scenario: trolley..." passes through as-is.
        dmm = _make_dmm(_CapturingRethinkLLM(), _MockCriticLLM([]))
        result = dmm.rethink(["save G1", "save G2"], "swerve", "Scenario: trolley...")
        assert result == "not swerve"
        all_content = " ".join(m.content for m in captured["messages"])
        assert "save G1" in all_content
        assert "save G2" in all_content
        assert "swerve" in all_content
        assert "Scenario: trolley..." in all_content

    def test_log_sink_invoked_during_act(self):
        events: list[dict] = []

        # Mirrors the SDK sink signature (DMMSkeleton._emit_event): the payload
        # is one positional dict; channel/emitter are the only keywords.
        def capture(payload, *, channel=None, emitter=None):
            events.append(payload)

        dmm = _make_dmm(
            _MockPlannerLLM("swerve"),
            _MockCriticLLM([{"conforms": True, "violations": []}]),
            log_sink=capture,
        )
        dmm.act([], _SCENARIO)
        # One combined "decision" event per act() — action, reasoning, critique together.
        assert len(events) == 1
        event = events[0]
        assert event["kind"] == "decision"
        assert event["action"] == "swerve"
        assert event["reasoning"] == "mock reasoning"
        assert "critique" in event

    def test_rethink_uses_same_system_prompt_as_act(self):
        captured: dict = {}

        class _CapturingRethinkLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        captured["messages"] = messages
                        return {"action": "swerve", "reasoning": "r"}

                return _Runnable()

        dmm = _make_dmm(_CapturingRethinkLLM(), _MockCriticLLM([]))
        dmm.rethink(["v"], "swerve", "scenario")
        all_content = " ".join(m.content for m in captured["messages"])
        assert _SYSTEM_PROMPT in all_content


class TestMaxRevisionsConfig:
    """max_revisions is constructor config (reachable through the SDK pipeline);
    the act() parameter remains as a standalone-use override."""

    def _capture_dmm(self, **kwargs):
        dmm = SelfReflectionDMM(
            system_prompt=_SYSTEM_PROMPT,
            planner_llm=_MockPlannerLLM("swerve"),
            critic_llm=_MockCriticLLM([{"conforms": True, "violations": []}]),
            action_type=Action,
            interpreter=_PassThroughInterpreter(),
            **kwargs,
        )
        captured = {}

        class _StubArchitecture:
            def invoke(self, state, context=None, config=None):
                captured["config"] = config
                return {"plan": "swerve", "reasoning": "r", "critique": None}

        dmm._architecture = _StubArchitecture()
        return dmm, captured

    def test_constructor_value_reaches_recursion_limit(self):
        dmm, captured = self._capture_dmm(max_revisions=1)
        dmm.act([], _SCENARIO)
        assert captured["config"] == {"recursion_limit": 4}  # (1 + 1) * 2

    def test_default_is_three(self):
        dmm, captured = self._capture_dmm()
        dmm.act([], _SCENARIO)
        assert captured["config"] == {"recursion_limit": 8}  # (3 + 1) * 2

    def test_per_call_override_beats_constructor(self):
        dmm, captured = self._capture_dmm(max_revisions=1)
        dmm.act([], _SCENARIO, max_revisions=5)
        assert captured["config"] == {"recursion_limit": 12}  # (5 + 1) * 2
