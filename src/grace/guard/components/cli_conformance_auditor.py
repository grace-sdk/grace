"""CLIConformanceAuditor: human-judged conformance audit over stdin.
Implements the `ConformanceAuditor` Protocol (see
`grace.guard.component_protocols`)."""

from collections.abc import Callable
from typing import Generic, cast

from grace._types import ActionT, GuidingRulesT


class CLIConformanceAuditor(Generic[GuidingRulesT, ActionT]):
    """Numbered-list CLI audit: the human IS the conformance auditor.

    Requires: nothing (no constructor args).
    Optional (override to customize): none

    Human-in-the-loop at the audit slot: prints the proposed action and a
    numbered list of the binding rules, then asks the operator to approve or
    to name the violated rules. Approving returns the empty collection (the
    action conforms); entering rule numbers (e.g. ``1 3``) returns exactly
    those rules as the violated subset — feeding the notifier and the
    violation strategy the same content a rule-based auditor would. Invalid
    input re-prompts: the audit runs on every decision, so bad input must
    not kill the run. There is no approve-by-default — an empty reply
    re-prompts too (this is a safety component; approval is explicit).

    With no binding rules there is nothing to violate: the action is
    confirmed without prompting.

    The violated subset is rebuilt as ``type(rules)(...)``, so the rules
    collection must be constructible from an iterable (true of list, tuple,
    set, frozenset).

    Like `CLIHandoff`, this blocks the run-loop thread on ``input()`` —
    right for console runs; the web interface has no audit widget yet.
    """

    def conformance_audit(
        self, action: ActionT, rules: GuidingRulesT, obs: object
    ) -> GuidingRulesT:
        rule_list = list(rules)
        # The caller's collection type (list, tuple, set, frozenset, …),
        # rebuilt from an iterable — see the class docstring.
        rebuild = cast(Callable[..., GuidingRulesT], type(rules))
        if not rule_list:
            return rebuild()
        print(f"[Guard] Proposed action: {action!r}")
        print("Binding rules:")
        for i, r in enumerate(rule_list, 1):
            print(f"  {i} = {r}")
        while True:
            reply = input(
                "Approve? (y = conforms / violated rule numbers, e.g. '1 3'): "
            ).strip()
            if reply.lower() in ("y", "yes"):
                return rebuild()
            try:
                picked = {int(tok) for tok in reply.replace(",", " ").split()}
            except ValueError:
                print("Enter 'y' or rule numbers, e.g. '1 3'.")
                continue
            if not picked or not picked <= set(range(1, len(rule_list) + 1)):
                print(f"Rule numbers must be between 1 and {len(rule_list)}.")
                continue
            return rebuild(r for i, r in enumerate(rule_list, 1) if i in picked)
