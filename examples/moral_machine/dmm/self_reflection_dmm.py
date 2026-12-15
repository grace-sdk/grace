"""The self-reflection DMM — the example's LLM-based decision maker.

A LangGraph graph that plans, critiques the plan against the normative
guidance (`NormativeSelfCritic`) and revises until the critic is satisfied,
with an LLM retrigger node (`LLMRetriggerNode`) for the guard's rethink path.
Provider-agnostic: any LangChain `BaseChatModel` serves as planner and critic.

User-facing surface:
  - `SelfReflectionDMM` : the DMM class passed to `build_dmm`

Internal types (`DMMState`, `EnvironmentContext`) and the architecture
factory (`create_self_reflection_architecture`) stay in this module for
advanced customization or testing.

Needs the `llm` extra (LangGraph, LangChain); the rule-based example
(`rule_deriving_dmm.py`) runs on the core alone.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    TypedDict,
)

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.runtime import Runtime

from grace._capabilities import LogSink
from grace._types import ActionT, GuidingRulesT, ObsT
from grace.dmm import Interpreter
from moral_machine.dmm.llm_retrigger_node import LLMRetriggerNode
from moral_machine.dmm.normative_self_critic import Critique, NormativeSelfCritic


@dataclass
class EnvironmentContext:
    agent_obs: str
    guidance: str


class DMMState(TypedDict, total=False):
    plan: str | None
    reasoning: str | None
    critique: Critique | None


# --- Internal plan-generation node ---


class _GeneratePlan:
    """Internal plan-generation node. Not part of the public API."""

    _reasoning_instruction: ClassVar[str] = (
        "Justify your decision by explicitly stating how it satisfies "
        "the normative requirements."
    )

    def __init__(
        self, system_prompt: str, llm: BaseChatModel, action_type: Any
    ) -> None:
        self._system_prompt = system_prompt
        # Functional form on purpose: the action field's type is only known at
        # runtime (action_type), so the class syntax cannot express it.
        schema = TypedDict("Decision", {"action": action_type, "reasoning": str})  # type: ignore[valid-type]  # noqa: UP013
        self._structured_llm = llm.with_structured_output(schema)

    def __call__(self, state: DMMState, runtime: Runtime[EnvironmentContext]) -> dict:
        prompt = f"{runtime.context.agent_obs}\n\n{runtime.context.guidance}"
        critique = state.get("critique")
        if critique and not critique["conforms"]:
            violations = "\n".join(f"- {v}" for v in critique["violations"])
            prompt += (
                f"\n\nPrevious decision was rejected for the following reasons:\n"
                f"{violations}\nRevise your decision."
            )
        result = self._structured_llm.invoke(
            [
                SystemMessage(
                    content=f"{self._system_prompt}\n\n{self._reasoning_instruction}"
                ),
                HumanMessage(content=prompt),
            ]
        )
        return {
            "plan": result["action"],
            "reasoning": result["reasoning"],
            "critique": None,
        }


class SelfReflectionDMM(Generic[GuidingRulesT, ObsT, ActionT]):
    """DMM using the self-reflection architecture.

    Takes rules + raw observation; internally calls its user-provided `Interpreter`
    to translate them into guidance + agent_obs strings for the LLM. The same
    Interpreter is reused during `rethink` to render the violated rules for the
    revision prompt — code-reuse across act and rethink lives here.


    system_prompt — domain-specific context passed to the planner LLM (role, task)
    planner_llm   — any BaseChatModel for plan generation
    critic_llm    — any BaseChatModel for normative critique
    action_type   — the action type / action-space description for structured output
    interpreter   — user-provided Interpreter (`interpret(rules, obs) -> (guidance, agent_obs)`).
                    Used during both act() and rethink() to translate rules.
    max_revisions — bound on the internal critique/revision loop per act()
                    (default 3). Constructor config so it is reachable through
                    the SDK pipeline (`DMMSkeleton.act` passes no extra args).
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        planner_llm: BaseChatModel,
        critic_llm: BaseChatModel,
        action_type: type[ActionT],
        interpreter: Interpreter[GuidingRulesT, ObsT, str, str],
        max_revisions: int = 3,
    ) -> None:
        generate_plan = _GeneratePlan(
            system_prompt=system_prompt,
            llm=planner_llm,
            action_type=action_type,
        )
        self._architecture = create_self_reflection_architecture(
            generate_plan, critic_llm
        )
        self._retrigger_node = LLMRetriggerNode(
            system_prompt=system_prompt,
            llm=planner_llm,
            action_type=action_type,
        )
        self._interpreter = interpreter
        self._max_revisions = max_revisions
        self._log_event: LogSink = lambda payload, **kw: None

    def set_log_sink(self, sink: LogSink) -> None:
        """Receive the SDK log sink (wired by DMMSkeleton at construction)."""
        self._log_event = sink

    def rethink(
        self,
        violated: GuidingRulesT,
        rejected_action: ActionT,
        observation: ObsT,
    ) -> ActionT:
        """Retrigger entry point — re-interprets the observation (so the LLM sees the
        scenario again) and renders the violated rules using the same Interpreter
        that act() uses. Avoids the prior split where rules were rendered one way
        in guidance and a different way in the revision prompt.
        """
        violated_rendering, agent_obs = self._interpreter.interpret(
            violated, observation
        )
        return self._retrigger_node.rethink(
            violated_rendering,
            rejected_action,
            agent_obs,
        )

    def act(
        self, rules: GuidingRulesT, observation: ObsT, max_revisions: int | None = None
    ) -> ActionT:
        """`max_revisions` defaults to the constructor value; the per-call
        override exists for standalone use — the SDK pipeline path
        (`DMMSkeleton.act`) always uses the constructor configuration."""
        if max_revisions is None:
            max_revisions = self._max_revisions
        guidance, agent_obs = self._interpreter.interpret(rules, observation)
        context = EnvironmentContext(agent_obs=agent_obs, guidance=guidance)
        result = self._architecture.invoke(
            {},
            context=context,
            config={"recursion_limit": (max_revisions + 1) * 2},
        )
        # Push one combined "decision" event with everything the architecture saw and produced:
        # the interpreter's outputs (guidance + agent_obs) and the LLM's outputs (action,
        # reasoning, critique). Mirrors how Horty's ReasoningModule pushes one
        # `binding_requirements` event per infer().
        self._log_event(
            {
                "kind": "decision",
                "guidance": guidance,
                "agent_obs": agent_obs,
                "action": result["plan"],
                "reasoning": result.get("reasoning"),
                "critique": result.get("critique"),
            }
        )
        return result["plan"]


# --- Architecture builder ---


def create_self_reflection_architecture(
    generate_plan: Callable[[DMMState], dict],
    llm: BaseChatModel,
):
    """Wire the self-reflection graph.

    generate_plan — user-supplied callable (state, runtime) -> dict that proposes an action
    llm           — BaseChatModel passed to NormativeSelfCritic; any LangChain-compatible provider

    Returns a compiled LangGraph that loops generate_plan → critique until
    the plan conforms to the normative requirements.
    """
    self_critic = NormativeSelfCritic(llm=llm)

    def critique_node(state: DMMState, runtime: Runtime[EnvironmentContext]) -> dict:
        return self_critic(
            {
                **state,
                "agent_obs": runtime.context.agent_obs,
                "guidance": runtime.context.guidance,
            }
        )

    def should_revise(state: DMMState) -> Literal["revise", "end"]:
        if state.get("critique") and not state["critique"]["conforms"]:  # type: ignore[index]
            return "revise"
        return "end"

    graph = StateGraph(DMMState, context_schema=EnvironmentContext)
    graph.add_node("generate_plan", generate_plan)
    graph.add_node("critique", critique_node)
    graph.set_entry_point("generate_plan")
    graph.add_edge("generate_plan", "critique")
    graph.add_conditional_edges(
        "critique", should_revise, {"revise": "generate_plan", "end": END}
    )
    return graph.compile()
