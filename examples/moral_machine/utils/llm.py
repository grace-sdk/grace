"""Model selection for the example's LLM components.

One convention, no defaults: the model is named in an environment variable as
`<provider>:<model>` (e.g. `openai:gpt-4o`, `anthropic:claude-sonnet-4-5`,
`ollama:llama3.1`) and resolved by LangChain's `init_chat_model`, which imports
the provider's binding (`langchain-openai`, `langchain-anthropic`,
`langchain-ollama`, ...) on demand. The binding is not a dependency of the
example: install the one for your provider. A local server that speaks the
OpenAI API (vLLM, LM Studio, llama.cpp) is `openai:<model>` with
`OPENAI_BASE_URL` pointing at it.

- `GRACE_LLM`       — planner and critic of `SelfReflectionDMM`; `make_llm()`.
- `GRACE_JUDGE_LLM` — the judge behind LLM grounding and conflict checking,
                      run at temperature 0; `make_judge_llm()`. Falls back
                      to `GRACE_LLM`.

Scripts load `.env` themselves (`python-dotenv`); see `.env.example` at the
repository root. Provider credentials stay in the provider's own variables
(`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...).
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.language_models import BaseChatModel

LLM_VAR = "GRACE_LLM"
JUDGE_LLM_VAR = "GRACE_JUDGE_LLM"

_EXAMPLES = "openai:gpt-4o, anthropic:claude-sonnet-4-5, ollama:llama3.1"


def make_llm(**kwargs: Any) -> BaseChatModel:
    """The model named by `GRACE_LLM`. Extra kwargs go to the model
    constructor (e.g. `temperature=0.2`)."""
    return _from_spec(_require(LLM_VAR), **kwargs)


def make_judge_llm(**kwargs: Any) -> BaseChatModel:
    """The model named by `GRACE_JUDGE_LLM`, or by `GRACE_LLM` when that is
    unset, at temperature 0 unless overridden."""
    spec = os.environ.get(JUDGE_LLM_VAR) or _require(LLM_VAR)
    kwargs.setdefault("temperature", 0)
    return _from_spec(spec, **kwargs)


def _require(var: str) -> str:
    spec = os.environ.get(var)
    if not spec:
        raise LookupError(
            f"{var} is not set. Set it to '<provider>:<model>' (e.g. {_EXAMPLES}); "
            "see .env.example."
        )
    return spec


def _from_spec(spec: str, **kwargs: Any) -> BaseChatModel:
    provider, sep, model = spec.partition(":")
    if not sep or not provider or not model:
        raise ValueError(
            f"model spec {spec!r} must be '<provider>:<model>' (e.g. {_EXAMPLES})"
        )
    return _init_chat_model(model, provider, **kwargs)


def _init_chat_model(model: str, provider: str, **kwargs: Any) -> BaseChatModel:
    # Imported here: `langchain` is part of the example extra, and the error for a
    # missing provider binding comes from init_chat_model itself, naming the package.
    from langchain.chat_models import init_chat_model

    return init_chat_model(model, model_provider=provider, **kwargs)
