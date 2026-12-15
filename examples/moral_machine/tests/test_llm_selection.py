"""Tests for `moral_machine.utils.llm`: model selection from the environment.

No provider binding is needed: `_init_chat_model` is replaced by a recorder.
"""

import pytest

pytest.importorskip("langchain_core")

from moral_machine.utils import llm as llm_mod


@pytest.fixture
def init_calls(monkeypatch):
    calls: list[tuple[str, str, dict]] = []

    def record(model, provider, **kwargs):
        calls.append((model, provider, kwargs))
        return object()

    monkeypatch.setattr(llm_mod, "_init_chat_model", record)
    return calls


def test_make_llm_splits_provider_and_model(monkeypatch, init_calls):
    monkeypatch.setenv(llm_mod.LLM_VAR, "anthropic:claude-sonnet-4-5")
    llm_mod.make_llm(temperature=0.2)
    assert init_calls == [("claude-sonnet-4-5", "anthropic", {"temperature": 0.2})]


def test_make_llm_requires_the_variable(monkeypatch, init_calls):
    monkeypatch.delenv(llm_mod.LLM_VAR, raising=False)
    with pytest.raises(LookupError, match=llm_mod.LLM_VAR):
        llm_mod.make_llm()
    assert init_calls == []


def test_make_llm_requires_an_explicit_provider(monkeypatch, init_calls):
    monkeypatch.setenv(llm_mod.LLM_VAR, "gpt-4o")
    with pytest.raises(ValueError, match="<provider>:<model>"):
        llm_mod.make_llm()
    assert init_calls == []


def test_judge_uses_its_own_variable_at_temperature_zero(monkeypatch, init_calls):
    monkeypatch.setenv(llm_mod.LLM_VAR, "openai:gpt-4o")
    monkeypatch.setenv(llm_mod.JUDGE_LLM_VAR, "ollama:llama3.1")
    llm_mod.make_judge_llm()
    assert init_calls == [("llama3.1", "ollama", {"temperature": 0})]


def test_judge_falls_back_to_the_main_model(monkeypatch, init_calls):
    monkeypatch.setenv(llm_mod.LLM_VAR, "openai:gpt-4o")
    monkeypatch.delenv(llm_mod.JUDGE_LLM_VAR, raising=False)
    llm_mod.make_judge_llm()
    assert init_calls == [("gpt-4o", "openai", {"temperature": 0})]


def test_judge_temperature_can_be_overridden(monkeypatch, init_calls):
    monkeypatch.setenv(llm_mod.LLM_VAR, "openai:gpt-4o")
    monkeypatch.delenv(llm_mod.JUDGE_LLM_VAR, raising=False)
    llm_mod.make_judge_llm(temperature=0.5)
    assert init_calls[0][2] == {"temperature": 0.5}


def test_judge_without_any_variable_names_the_main_one(monkeypatch, init_calls):
    monkeypatch.delenv(llm_mod.LLM_VAR, raising=False)
    monkeypatch.delenv(llm_mod.JUDGE_LLM_VAR, raising=False)
    with pytest.raises(LookupError, match=llm_mod.LLM_VAR):
        llm_mod.make_judge_llm()
