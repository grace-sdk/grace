"""MoralMachineConformanceAuditor — rule-based conformance check for the Moral Machine scenario."""

from __future__ import annotations

from typing import TYPE_CHECKING

from grace._capabilities import LogSink
from grace.symbolic_reasoning.horty import NLReason
from moral_machine.outcome_prediction import saved_group
from moral_machine.utils.classify import classify

if TYPE_CHECKING:
    from moral_machine.environment.trolley_environment import Action, Observation


class MoralMachineConformanceAuditor:
    """Rule-based conformance check.

    For each rule:
      1. Classify its conclusion via substring matching into (polarity, target_group).
      2. Compare to which group the chosen action saves, as `outcome_prediction`
         predicts it (the one source the DMM and the grounding read too).
      3. Flag the rule as violated if the polarity → target_group preference is not
         honored (save-rule whose target wasn't saved, or do-not-save-rule whose
         target was saved).

    Shares its fragility profile with `MoralMachineConflictChecker` and
    `MoralMachineDefaultSelector` — see `utils/classify.py` for the syntax-assumption
    discussion.

    Satisfies ConformanceAuditor[Observation, list[NLReason], Action]. Declares
    `set_log_sink`, so the Guard wires its audit log in at construction.
    """

    def __init__(self) -> None:
        self._log_event: LogSink = lambda payload, **kw: None

    def set_log_sink(self, sink: LogSink) -> None:
        self._log_event = sink

    def conformance_audit(
        self, action: Action, rules: list[NLReason], obs: Observation
    ) -> list[NLReason]:
        saved = saved_group(action, obs)
        violated: list[NLReason] = []
        for rule in rules:
            is_save, group = classify(rule.conclusion)
            self._log_event(
                {
                    "kind": "classification",
                    "conclusion": rule.conclusion,
                    "polarity": "save" if is_save else "do_not_save",
                    "group": group,
                    "saved_group": saved,
                }
            )
            if group is None:
                continue
            if (is_save and group != saved) or (not is_save and group == saved):
                violated.append(rule)
        return violated
