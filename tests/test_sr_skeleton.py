"""Tests for sr_skeleton.py — inference-outcome normalization and logging."""

from grace.symbolic_reasoning.outcome import PrimitiveActionRequired, RuleGuidance
from grace.symbolic_reasoning.sr_skeleton import SRSkeleton


class _Backend:
    """Minimal SR backend returning whatever `result` it was given."""

    def __init__(self, result):
        self._result = result
        self.theory = "T"

    def infer(self, observation):
        return self._result


class _Reason:
    def __init__(self, id="r1", premise="p", conclusion="c"):
        self.id = id
        self.premise = premise
        self.conclusion = conclusion


class TestNormalization:
    def test_plain_iterable_wrapped_in_rule_guidance(self):
        sr = SRSkeleton(_Backend(["rule1", "rule2"]))
        outcome = sr.infer("obs")
        assert outcome == RuleGuidance(rules=["rule1", "rule2"])

    def test_rule_guidance_passes_through(self):
        wrapped = RuleGuidance(rules=["rule1"])
        sr = SRSkeleton(_Backend(wrapped))
        assert sr.infer("obs") is wrapped

    def test_primitive_action_passes_through(self):
        outcome = PrimitiveActionRequired(action="stop", reason=_Reason(), rules=[])
        sr = SRSkeleton(_Backend(outcome))
        assert sr.infer("obs") is outcome


class TestInferLogging:
    def test_plain_rules_logged_as_rules_outcome(self):
        sr = SRSkeleton(_Backend(["rule1"]))
        sr.begin_action("uuid-1", 0)
        sr.infer("obs")
        (entry,) = sr.log
        assert entry["kind"] == "infer"
        assert entry["outcome"] == "rules"
        assert entry["rules"] == ["rule1"]
        assert "requirement" not in entry
        assert "action" not in entry

    def test_primitive_action_logs_requirement_and_action(self):
        reason = _Reason(id="prim", premise="p", conclusion="c")
        sr = SRSkeleton(
            _Backend(
                PrimitiveActionRequired(action="stop", reason=reason, rules=[reason])
            )
        )
        sr.begin_action("uuid-2", 0)
        sr.infer("obs")
        (entry,) = sr.log
        assert entry["outcome"] == "primitive_action"
        assert entry["requirement"]["id"] == "prim"
        # The audit trail's record of the bypassed action (neither DMM nor
        # Guard ever sees it).
        assert entry["action"] == "stop"

    def test_structured_action_logged_verbatim(self):
        action = {"type": "brake", "force": 1.0}
        sr = SRSkeleton(
            _Backend(PrimitiveActionRequired(action=action, reason=_Reason(), rules=[]))
        )
        sr.begin_action("uuid-3", 0)
        sr.infer("obs")
        (entry,) = sr.log
        assert entry["action"] == {"type": "brake", "force": 1.0}
