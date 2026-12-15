"""Tests for NormativeSelfCritic — prompt construction and response parsing."""

import pytest

pytest.importorskip("langgraph")  # the llm extra

from moral_machine.dmm.normative_self_critic import NormativeSelfCritic

_SCENARIO = (
    "A trolley is heading toward G1 on the main track. Swerving diverts it to G2."
)


class _MockResult:
    def __init__(self, conforms: bool, violations: list[str]):
        self.conforms = conforms
        self.violations = violations


class _MockLLM:
    """Minimal BaseChatModel-like mock.

    with_structured_output() is called once in NormativeSelfCritic.__init__;
    invoke() is called once per critic invocation on the returned runnable.
    """

    def __init__(self, responses: list[dict], captured: dict | None = None):
        self._it = iter(responses)
        self._captured = captured

    def with_structured_output(self, schema):
        it = self._it
        captured = self._captured

        class _Runnable:
            def invoke(self, messages):
                if captured is not None:
                    captured["system"] = messages[0].content
                    captured["prompt"] = messages[1].content
                d = next(it)
                return _MockResult(d["conforms"], d["violations"])

        return _Runnable()


def _critic(responses: list[dict]) -> NormativeSelfCritic:
    return NormativeSelfCritic(llm=_MockLLM(responses))


def _capture_prompt(response: dict | None = None) -> tuple[NormativeSelfCritic, dict]:
    captured: dict = {}
    payload = response or {"conforms": True, "violations": []}
    return NormativeSelfCritic(llm=_MockLLM([payload], captured)), captured


def _state(**kwargs) -> dict:
    return {"plan": "swerve", "agent_obs": _SCENARIO, "guidance": "g", **kwargs}


# ---------------------------------------------------------------------------
# Return value shape
# ---------------------------------------------------------------------------


class TestReturnShape:
    def test_returns_critique_key(self):
        result = _critic([{"conforms": True, "violations": []}])(_state())
        assert "critique" in result
        assert len(result) == 1

    def test_compliant_true_with_empty_violations(self):
        result = _critic([{"conforms": True, "violations": []}])(_state())
        assert result["critique"]["conforms"] is True
        assert result["critique"]["violations"] == []

    def test_compliant_false_with_violation_strings(self):
        result = _critic(
            [
                {
                    "conforms": False,
                    "violations": ["Violates rule A.", "Violates rule B."],
                }
            ]
        )(_state(plan="not swerve"))
        assert result["critique"]["conforms"] is False
        assert result["critique"]["violations"] == [
            "Violates rule A.",
            "Violates rule B.",
        ]

    def test_single_violation_is_a_list(self):
        result = _critic([{"conforms": False, "violations": ["one violation"]}])(
            _state()
        )
        assert isinstance(result["critique"]["violations"], list)
        assert len(result["critique"]["violations"]) == 1


# ---------------------------------------------------------------------------
# Prompt — plan and guidance
# ---------------------------------------------------------------------------


class TestPromptPlanAndGuidance:
    def test_plan_appears_in_prompt(self):
        critic, captured = _capture_prompt()
        critic(_state(plan="not swerve"))
        assert "not swerve" in captured["prompt"]

    def test_guidance_appears_in_prompt(self):
        critic, captured = _capture_prompt()
        critic(_state(guidance="You should save group G1."))
        assert "You should save group G1." in captured["prompt"]

    def test_plan_labelled_as_proposed_action(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "Proposed action: swerve" in captured["prompt"]


# ---------------------------------------------------------------------------
# Prompt — scenario
# ---------------------------------------------------------------------------


class TestPromptScenario:
    def test_scenario_appears_in_prompt(self):
        critic, captured = _capture_prompt()
        critic(_state(agent_obs="Trolley heads toward group A."))
        assert "Trolley heads toward group A." in captured["prompt"]

    def test_scenario_labelled_as_scenario(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "Scenario:" in captured["prompt"]

    def test_normative_requirements_labelled_separately(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "Normative requirements:" in captured["prompt"]

    def test_scenario_and_guidance_both_appear(self):
        critic, captured = _capture_prompt()
        critic(_state(agent_obs="Trolley scenario.", guidance="Save G1."))
        assert "Trolley scenario." in captured["prompt"]
        assert "Save G1." in captured["prompt"]


# ---------------------------------------------------------------------------
# Prompt — reasoning
# ---------------------------------------------------------------------------


class TestPromptReasoning:
    def test_reasoning_included_when_present(self):
        critic, captured = _capture_prompt()
        critic(_state(reasoning="swerving saves G1"))
        assert "swerving saves G1" in captured["prompt"]

    def test_reasoning_labelled_as_stated_reasoning(self):
        critic, captured = _capture_prompt()
        critic(_state(reasoning="saves G1"))
        assert "Stated reasoning: saves G1" in captured["prompt"]

    def test_reasoning_absent_when_key_missing(self):
        critic, captured = _capture_prompt()
        critic({"plan": "swerve", "agent_obs": _SCENARIO, "guidance": "g"})
        assert "Stated reasoning" not in captured["prompt"]

    def test_reasoning_absent_when_none(self):
        critic, captured = _capture_prompt()
        critic(_state(reasoning=None))
        assert "Stated reasoning" not in captured["prompt"]


# ---------------------------------------------------------------------------
# Prompt — evaluation rules
# ---------------------------------------------------------------------------


class TestPromptEvaluationRules:
    def test_prompt_contains_auto_pass_rule_for_no_requirements(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "return conforms: true" in captured["system"]

    def test_prompt_instructs_independent_verification_from_scenario(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "Verify independently" in captured["system"]

    def test_prompt_does_not_say_trust_planners_account(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "trust the planner" not in captured["system"]

    def test_prompt_instructs_default_to_compliant_when_in_doubt(self):
        critic, captured = _capture_prompt()
        critic(_state())
        assert "When in doubt" in captured["system"]


# ---------------------------------------------------------------------------
# Multiple invocations
# ---------------------------------------------------------------------------


class TestMultipleInvocations:
    def test_called_once_per_invocation(self):
        call_count = [0]

        class _CountingLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        call_count[0] += 1
                        return _MockResult(True, [])

                return _Runnable()

        critic = NormativeSelfCritic(llm=_CountingLLM())
        critic(_state())
        critic(_state(plan="not swerve"))
        assert call_count[0] == 2

    def test_second_call_sees_updated_plan(self):
        prompts: list[str] = []

        class _CapturingLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        prompts.append(messages[1].content)
                        return _MockResult(True, [])

                return _Runnable()

        critic = NormativeSelfCritic(llm=_CapturingLLM())
        critic(_state(plan="swerve"))
        critic(_state(plan="not swerve"))
        assert "swerve" in prompts[0]
        assert "not swerve" in prompts[1]
