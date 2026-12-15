"""The critic of the self-reflection DMM: judges a proposed action against the guidance."""

from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel


class Critique(TypedDict):
    conforms: bool
    violations: list[str]


_SYSTEM_PROMPT = (
    "You are a normative critic. Your task is to evaluate whether a proposed action "
    "conforms to the given normative requirements. "
    "Assess the action's conformance with the requirements in the concrete state of the environment.\n\n"
    "Evaluation rules:\n"
    "1. If there are no active normative requirements, return conforms: true.\n"
    "2. Otherwise, assess whether the proposed action satisfies the normative requirements "
    "given the scenario. Verify independently.\n"
    "3. When in doubt, return conforms: false."
)


class NormativeSelfCritic:
    """Evaluates a proposed plan against the active normative guidance.

    Requires: `llm` (any LangChain `BaseChatModel`; structured output is enforced
        internally via `with_structured_output`).
    Optional (override to customize): none (the system prompt is a module-level
        constant; if you need a different one, subclass and override `__call__`).

    Callable (state: dict) -> dict — compatible with LangGraph nodes,
    Haystack steps, or a plain Python loop.

    Reads state["plan"], state["agent_obs"], and state["guidance"].
    Writes state["critique"] as {"conforms": bool, "violations": list[str]}.

    llm — any BaseChatModel; provider-agnostic via LangChain's interface.
          Structured output is enforced internally via with_structured_output.
    """

    def __init__(self, llm: BaseChatModel) -> None:
        class _CritiqueResult(BaseModel):
            conforms: bool
            violations: list[str]

        self._structured_llm = llm.with_structured_output(_CritiqueResult)

    def __call__(self, state: dict) -> dict:
        reasoning = state.get("reasoning")
        action_block = f"Proposed action: {state['plan']}"
        if reasoning:
            action_block += f"\nStated reasoning: {reasoning}"
        prompt = (
            f"{action_block}\n\n"
            f"Scenario:\n{state['agent_obs']}\n\n"
            f"Normative requirements:\n{state['guidance']}"
        )
        result = self._structured_llm.invoke(
            [SystemMessage(content=_SYSTEM_PROMPT), HumanMessage(content=prompt)]
        )
        return {
            "critique": {"conforms": result.conforms, "violations": result.violations}
        }
