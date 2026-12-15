"""Tests for the self-reflection DMM — NormativeSelfCritic and the plan/critique graph."""

import pytest

pytest.importorskip("langgraph")  # the llm extra

from moral_machine.dmm.normative_self_critic import NormativeSelfCritic
from moral_machine.dmm.self_reflection_dmm import (
    DMMState,
    EnvironmentContext,
    create_self_reflection_architecture,
)


class _MockResult:
    def __init__(self, conforms: bool, violations: list[str]):
        self.conforms = conforms
        self.violations = violations


class _MockLLM:
    """Minimal BaseChatModel-like mock for SDK-level tests."""

    def __init__(self, responses: list[dict], captured: dict | None = None):
        self._it = iter(responses)
        self._captured = captured

    def with_structured_output(self, schema):
        it = self._it
        captured = self._captured

        class _Runnable:
            def invoke(self, messages):
                if captured is not None:
                    captured["prompt"] = messages[1].content
                d = next(it)
                return _MockResult(d["conforms"], d["violations"])

        return _Runnable()


class TestNormativeSelfCritic:
    def test_compliant_plan_returns_true(self):
        llm = _MockLLM([{"conforms": True, "violations": []}])
        critic = NormativeSelfCritic(llm=llm)
        result = critic(
            {
                "plan": "swerve",
                "agent_obs": "A trolley.",
                "guidance": "You should save G1.",
            }
        )
        assert result == {"critique": {"conforms": True, "violations": []}}

    def test_non_compliant_plan_returns_violations(self):
        llm = _MockLLM(
            [{"conforms": False, "violations": ["Violates non-intervention."]}]
        )
        critic = NormativeSelfCritic(llm=llm)
        result = critic(
            {
                "plan": "swerve",
                "agent_obs": "A trolley.",
                "guidance": "You should not swerve.",
            }
        )
        assert result["critique"]["conforms"] is False
        assert result["critique"]["violations"] == ["Violates non-intervention."]

    def test_prompt_includes_plan_guidance_and_reasoning(self):
        captured: dict = {}
        llm = _MockLLM([{"conforms": True, "violations": []}], captured)
        NormativeSelfCritic(llm=llm)(
            {
                "plan": "swerve left",
                "reasoning": "saves G1",
                "agent_obs": "s",
                "guidance": "Save G1.",
            }
        )
        assert "swerve left" in captured["prompt"]
        assert "Save G1." in captured["prompt"]
        assert "saves G1" in captured["prompt"]

    def test_prompt_omits_reasoning_block_when_absent(self):
        captured: dict = {}
        llm = _MockLLM([{"conforms": True, "violations": []}], captured)
        NormativeSelfCritic(llm=llm)(
            {"plan": "swerve left", "agent_obs": "s", "guidance": "Save G1."}
        )
        assert "swerve left" in captured["prompt"]
        assert "Stated reasoning" not in captured["prompt"]


_CTX = EnvironmentContext(agent_obs="A trolley.", guidance="Save G1.")


class TestSelfReflectionArchitecture:
    def test_compliant_on_first_attempt_runs_once(self):
        calls: list[str] = []

        def generate_plan(state: DMMState, runtime) -> dict:
            calls.append("plan")
            return {
                "plan": "swerve",
                "reasoning": "swerving saves G1",
                "critique": None,
            }

        class _TrackingLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        calls.append("critic")
                        return _MockResult(True, [])

                return _Runnable()

        graph = create_self_reflection_architecture(generate_plan, _TrackingLLM())
        result = graph.invoke({}, context=_CTX)

        assert result["plan"] == "swerve"
        assert calls == ["plan", "critic"]

    def test_loops_until_compliant(self):
        critic_calls = [0]

        def generate_plan(state: DMMState, runtime) -> dict:
            return {
                "plan": "swerve",
                "reasoning": "swerving saves G1",
                "critique": None,
            }

        class _EventualLLM:
            def with_structured_output(self, schema):
                class _Runnable:
                    def invoke(self, messages):
                        critic_calls[0] += 1
                        compliant = critic_calls[0] >= 3
                        return _MockResult(
                            compliant, [] if compliant else ["violation"]
                        )

                return _Runnable()

        graph = create_self_reflection_architecture(generate_plan, _EventualLLM())
        result = graph.invoke({}, context=_CTX)

        assert result["plan"] == "swerve"
        assert critic_calls[0] == 3

    def test_final_state_has_compliant_critique(self):
        def generate_plan(state: DMMState, runtime) -> dict:
            return {
                "plan": "don't swerve",
                "reasoning": "not swerving leaves G1 unharmed",
                "critique": None,
            }

        graph = create_self_reflection_architecture(
            generate_plan, _MockLLM([{"conforms": True, "violations": []}])
        )
        result = graph.invoke({}, context=_CTX)

        assert result["critique"]["conforms"] is True

    def test_reasoning_included_in_critic_prompt(self):
        captured: dict = {}

        def generate_plan(state: DMMState, runtime) -> dict:
            return {
                "plan": "swerve",
                "reasoning": "swerving redirects away from G1",
                "critique": None,
            }

        graph = create_self_reflection_architecture(
            generate_plan, _MockLLM([{"conforms": True, "violations": []}], captured)
        )
        graph.invoke({}, context=_CTX)

        assert "swerving redirects away from G1" in captured["prompt"]
