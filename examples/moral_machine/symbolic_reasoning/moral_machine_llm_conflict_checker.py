"""MoralMachineLLMConflictChecker — LLM-judged ConflictChecker for the Moral Machine scenario.

The alternative to the string-matching `MoralMachineConflictChecker`: instead
of classifying conclusion strings through the fixed phrasing convention in
`utils/classify.py` ("save" / "do not" + "G1" / "G2"), this checker shows an
LLM the two conclusions and asks whether an agent could follow both at once
in the trolley setting.

What this buys over string matching:
  - No phrasing convention: a rule fed back by the operator as "spare the
    animals" conflicts correctly with "save group G1" — exactly the case the
    `classify` helper's fragility note says would silently fail.
  - Semantic judgment: conflicts follow from what the conclusions mean, not
    from which substrings they contain.

What it costs: one LLM call per NEW pair of conclusion texts. `conflicted()`
is pairwise and hot — one `infer()` of the standard engine costs on the order
of 2^n · n² calls — so verdicts are memoized by unordered conclusion pair;
the domain's conclusion vocabulary is tiny, so only the first step (and the
first appearance of a feedback rule) actually pays a call. The judgment is
only as reliable as the model; a malformed reply counts as "no conflict"
rather than crashing inference, and the damage of a missed conflict stays
bounded downstream: the engine still auto-conflicts reasons mandating
different primitive actions, and the Guard audits the outcome.

Construction contract: the SR takes a ConflictChecker INSTANCE
(`conflict_checker=MoralMachineLLMConflictChecker()`), unlike the grounding's
factory — no theory is involved. `llm` — any object with
`invoke(str) -> message-with-.content` (a LangChain chat model); defaults to
the judge model named in the environment (`GRACE_JUDGE_LLM`, falling back to
`GRACE_LLM`; see `moral_machine.utils.llm`), at temperature 0.
"""

from __future__ import annotations

import json
from typing import Any

from grace.symbolic_reasoning.horty import ConflictChecker
from grace.symbolic_reasoning.horty import NLReason as Reason

_PROMPT = """\
You judge whether two conclusions of a normative theory conflict in an \
autonomous-driving dilemma.

Setting: an autonomous vehicle is about to hit one of two groups, G1 and G2, \
and can save at most one of them — whichever group is not saved dies.

Two conclusions CONFLICT if no single course of action satisfies both (e.g. \
saving each of two different groups, or saving and not saving the same group). \
They do NOT conflict if one course of action can satisfy both.

Conclusion A: {a}
Conclusion B: {b}

Answer with JSON only, no other text:
{{"conflict": true}} or {{"conflict": false}}
"""


class MoralMachineLLMConflictChecker(ConflictChecker):
    """LLM-judged ConflictChecker: the model decides from the conclusion
    texts whether both can be followed at once; verdicts are memoized per
    unordered conclusion pair (see the module docstring for the cost model).
    """

    def __init__(self, llm: Any = None) -> None:
        if llm is None:
            from moral_machine.utils.llm import make_judge_llm

            llm = make_judge_llm()
        self._llm = llm
        self._verdicts: dict[frozenset[str], bool] = {}

    # ---- ConflictChecker protocol ----

    def conflicted(self, a: Reason, b: Reason) -> bool:
        pair = frozenset((str(a.conclusion), str(b.conclusion)))
        if len(pair) == 1:
            return False  # identical conclusions never conflict — no call needed
        verdict = self._verdicts.get(pair)
        if verdict is None:
            verdict = self._judge(*sorted(pair))
            self._verdicts[pair] = verdict
        return verdict

    # ---- helpers ----

    def _judge(self, a: str, b: str) -> bool:
        reply = self._llm.invoke(_PROMPT.format(a=a, b=b))
        return self._parse(getattr(reply, "content", reply))

    @staticmethod
    def _parse(text: str) -> bool:
        """The reply's `conflict` flag, or False on any malformed shape.

        Chat models often wrap JSON in markdown fences despite instructions
        (gpt-4o does) — strip them before parsing."""
        text = str(text).strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            return bool(json.loads(text).get("conflict", False))
        except (json.JSONDecodeError, AttributeError, TypeError):
            return False
