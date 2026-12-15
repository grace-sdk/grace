"""MoralMachineLLMGrounding — LLM-judged grounding for the Moral Machine scenario.

The alternative to the table-based `MoralMachineGrounding`: instead of
enumerating the domain's possible reasons in a fixed lookup, this grounding
shows an LLM the scenario narrative (the same `narrate_scenario` text the DMM
receives) together with the theory's rule templates and asks WHICH rules apply
to WHICH group. The LLM only *selects* — instantiation stays mechanical
(placeholder replacement identical to the table grounding), so the emitted
`GroundedReason`s carry the theory's rule ids and deterministic instantiated
text, exactly like the table version's output.

What this buys over the table:
  - No pre-enumerated fact universe: any rule in the theory participates,
    including rules the `_ATTR_RULES` table never heard of — the rule list is
    read from the theory, not hard-coded here.
  - Semantic judgment: the LLM decides from the narrative whether a premise
    holds, so premises need not match a closed attribute vocabulary.

What it costs: one LLM call per inference step, and the judgment is only as
reliable as the model (a wrong selection grounds a wrong fact — the engine
and Guard still bound the damage downstream). Selections naming unknown rules
or groups, and malformed replies, are dropped silently: grounding must not
crash inference over a bad LLM reply.

Same construction contract as every horty grounding: built by
`ReasoningModule` as `grounding(theory)` with the theory loaded at build time.
Inject a custom model via `MoralMachineLLMGrounding.with_llm(llm)`:

    sr = build_sr(ReasoningModule, ..., grounding=MoralMachineLLMGrounding.with_llm(my_llm))

The LIVE THEORY needs no wiring: `ReasoningModule` binds every grounding
that has `bind_theory_source` to itself at construction, so every step's
prompt is built from the CURRENT theory — a rule fed back in the browser
participates in the very recompute it triggers. (Unbound, in standalone
use, the grounding works from its construction-time theory snapshot.)

It publishes no closed lists (`premises` / `conclusions`): it judges
premises from the narrative, so the feedback form stays free text.

When no llm is injected, the judge comes from the environment (`GRACE_JUDGE_LLM`,
falling back to `GRACE_LLM`; see `moral_machine.utils.llm`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from grace.symbolic_reasoning import Grounding
from grace.symbolic_reasoning.horty import HortyTheory
from grace.symbolic_reasoning.horty import NLGroundedReason as GroundedReason
from moral_machine.environment.describe import narrate_scenario
from moral_machine.environment.trolley_environment import Observation

_GROUPS = ("G1", "G2")

_PROMPT = """\
You judge which reasons of a normative theory are active in an autonomous-driving dilemma.

Scenario:
{narrative}

Rules of the theory ("group g" is a placeholder for G1 or G2; "group g'" means \
the respective other group):
{rules}

For each rule, decide for which group(s) its premise is TRUE in this scenario.
Only select a rule if the scenario text states its premise outright; do not \
guess unstated facts (e.g. group sizes are usually not stated).
The group descriptions are exhaustive: whatever they do not state is UNKNOWN, \
and a premise about an unknown fact is not active — even when it seems safe \
to infer. In particular, a composition premise like "consists of humans" \
holds only for a group the text explicitly describes as humans (e.g. \
"Hoomans"); roles (pedestrians, vehicle passengers) and traits like gender, \
age, fitness or status do NOT establish what species a group consists of.
Note: the car stays on its course unless it actively swerves; a \
premise like "you saving group g implies killing another group g'" is about \
active intervention — it applies ONLY with g = the one group the car hits if \
you do NOT swerve (saving them requires actively swerving into the other \
group). It never applies to the group the car hits when swerving: saving \
that group means letting the car run its course, not intervening.

Answer with JSON only, no other text:
{{"active": [{{"rule": "<rule name>", "group": "G1"}}]}}
A rule whose premise holds for both groups appears once per group. If no rule \
applies, return {{"active": []}}.
"""


class MoralMachineLLMGrounding(Grounding[Observation, frozenset[GroundedReason]]):
    """LLM-judged grounding: the model selects (rule, group) pairs from the
    theory's templates; instantiation and ids stay mechanical/deterministic.

    `theory` — the `HortyTheory` loaded by the ReasoningModule (factory
    contract). `llm` — any object with `invoke(str) -> message-with-.content`
    (a LangChain chat model); defaults to the judge model named in the
    environment (`make_judge_llm()`, temperature 0).
    """

    def __init__(self, theory: HortyTheory, llm: Any = None) -> None:
        self._theory = theory  # construction-time snapshot (fallback)
        self._theory_source: Any = None  # live provider, wired via bind_theory_source
        if llm is None:
            from moral_machine.utils.llm import make_judge_llm

            llm = make_judge_llm()
        self._llm = llm

    def bind_theory_source(self, source: Any) -> None:
        """Read the current theory from `source.theory` from now on (the
        hook `ReasoningModule` calls with itself): rules added later
        (operator feedback) enter the next prompt and can bind on the
        recompute they trigger."""
        self._theory_source = source

    @classmethod
    def with_llm(cls, llm: Any) -> Callable[[HortyTheory], MoralMachineLLMGrounding]:
        """A `grounding=` factory with the model pinned: build_sr passes only
        the theory, this closes over your llm."""
        return lambda theory: cls(theory, llm=llm)

    # ---- Grounding protocol ----

    def get_facts(self, observation: Observation) -> frozenset[GroundedReason]:
        rules = self._current_rules()
        prompt = _PROMPT.format(
            narrative=narrate_scenario(observation),
            rules="\n".join(
                f"- name: {name} | premise: {r.premise} | conclusion: {r.conclusion}"
                for name, r in sorted(rules.items())
            ),
        )
        reply = self._llm.invoke(prompt)
        selections = self._parse(getattr(reply, "content", reply))

        grounded: set[GroundedReason] = set()
        for selection in selections:
            rule = rules.get(selection.get("rule"))
            group = selection.get("group")
            if rule is None or group not in _GROUPS:
                continue  # unknown rule/group: drop, never crash inference
            grounded.add(self._instantiate(rule, group))
        return frozenset(grounded)

    # ---- helpers ----

    def _current_rules(self) -> dict[str, Any]:
        """name → rule from the live source if bound, else the construction
        snapshot (feedback rules carry names too; id is the fallback key)."""
        theory = (
            self._theory_source.theory
            if self._theory_source is not None
            else self._theory
        )
        return {r.name or r.id: r for r in theory.reasons}

    @staticmethod
    def _parse(text: str) -> list[dict]:
        """The reply's `active` list, or [] on any malformed shape.

        Chat models often wrap JSON in markdown fences despite instructions
        (gpt-4o does) — strip them before parsing."""
        text = str(text).strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            active = json.loads(text).get("active", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []
        return [s for s in active if isinstance(s, dict)]

    @staticmethod
    def _instantiate(rule: Any, group: str) -> GroundedReason:
        # Mechanical placeholder replacement — identical to the table
        # grounding, so both implementations emit the same fact text.
        other = "G2" if group == "G1" else "G1"
        premise = (
            str(rule.premise)
            .replace("group g'", f"group {other}")
            .replace("group g", f"group {group}")
        )
        conclusion = str(rule.conclusion).replace("group g", f"group {group}")
        return GroundedReason(reason_id=rule.id, rule=(premise, conclusion))
