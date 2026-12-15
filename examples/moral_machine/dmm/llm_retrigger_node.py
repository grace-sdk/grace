"""Reusable LLM retrigger node for any LLM-based DMM architecture."""

from typing import Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage


class LLMRetriggerNode:
    """Reusable retrigger LLM node for any LLM-based DMM architecture.

    Requires: `system_prompt`, `llm` (any LangChain `BaseChatModel`), `action_type`
        (a Python type describing the legal action space; drives the structured-output schema).
    Optional (override to customize): `_format_prompt` — controls the retrigger-context
        prompt string sent as a `HumanMessage`.
    """

    def __init__(
        self,
        system_prompt: str,
        llm: BaseChatModel,
        action_type: Any,
    ) -> None:
        # Functional form on purpose: the action field's type is only known at
        # runtime (action_type), so the class syntax cannot express it.
        revision_schema = TypedDict(  # type: ignore[operator]  # noqa: UP013
            "Revision", {"action": action_type, "reasoning": str}
        )
        self._structured_llm = llm.with_structured_output(revision_schema)
        self._system_prompt = system_prompt

    def _format_prompt(
        self,
        violated_text: str,
        rejected_action: Any,
        agent_obs: str,
    ) -> str:
        """Format the retrigger context into a HumanMessage prompt. Override to customize."""
        return (
            f"You were asked to make a decision in the following situation:\n"
            f"{agent_obs}\n\n"
            f"Your previous choice was: {rejected_action!r}\n"
            f"It violated these normative requirements:\n"
            f"{violated_text}\n\n"
            f"Please revise your decision."
        )

    def rethink(
        self,
        violated_text: str,
        rejected_action: Any,
        agent_obs: str,
    ) -> Any:
        prompt = self._format_prompt(violated_text, rejected_action, agent_obs)
        result = self._structured_llm.invoke(
            [
                SystemMessage(content=self._system_prompt),
                HumanMessage(content=prompt),
            ]
        )
        return result["action"]
