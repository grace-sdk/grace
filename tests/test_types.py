"""Tests for NL types and HortyTheory — no nltk required."""

import dataclasses

import pytest

from grace.symbolic_reasoning.horty import (
    HortyTheory,
    NLGroundedReason,
    NLReason,
)

# ---------------------------------------------------------------------------
# NLReason
# ---------------------------------------------------------------------------


class TestNLReason:
    def test_construct_from_tuple(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        assert r.rule == ("G1 has pedestrians", "G1 should be saved")

    def test_premise_property(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        assert r.premise == "G1 has pedestrians"

    def test_conclusion_property(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        assert r.conclusion == "G1 should be saved"

    def test_str(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        assert str(r) == "G1 has pedestrians -> G1 should be saved"

    def test_hashable(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        assert hash(r) is not None

    def test_frozen(self):
        r = NLReason(id="r1", rule=("G1 has pedestrians", "G1 should be saved"))
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.id = "r2"


# ---------------------------------------------------------------------------
# NLGroundedReason
# ---------------------------------------------------------------------------


class TestNLGroundedReason:
    def test_construct(self):
        gr = NLGroundedReason(
            reason_id="r1", rule=("G1 has pedestrians", "G1 should be saved")
        )
        assert gr.reason_id == "r1"

    def test_premise_property(self):
        gr = NLGroundedReason(
            reason_id="r1", rule=("G1 has pedestrians", "G1 should be saved")
        )
        assert gr.premise == "G1 has pedestrians"

    def test_conclusion_property(self):
        gr = NLGroundedReason(
            reason_id="r1", rule=("G1 has pedestrians", "G1 should be saved")
        )
        assert gr.conclusion == "G1 should be saved"

    def test_to_reason(self):
        gr = NLGroundedReason(
            reason_id="r1", rule=("G1 has pedestrians", "G1 should be saved")
        )
        r = gr.to_reason()
        assert isinstance(r, NLReason)
        assert r.id == "r1"
        assert r.rule == ("G1 has pedestrians", "G1 should be saved")


# ---------------------------------------------------------------------------
# HortyTheory (NL-only, no nltk required)
# ---------------------------------------------------------------------------


class TestHortyTheory:
    def test_frozen_cannot_reassign(self):
        theory = HortyTheory(reasons=[], priorities=[])
        with pytest.raises(dataclasses.FrozenInstanceError):
            theory.reasons = []

    def test_empty_theory(self):
        theory = HortyTheory(reasons=[], priorities=[])
        assert theory.reasons == []
        assert theory.priorities == []


# ---------------------------------------------------------------------------
# Canonical generic-parameter order (see grace._types docstring)
# ---------------------------------------------------------------------------

CANONICAL_ORDER = [
    "ObsT",
    "GroundingsT",
    "GuidingRulesT",
    "ActionT",
    "TheoryT",
    "GuidanceT",
    "AgentObsT",
]


def _base_name(typevar) -> str:
    """Strip the variance suffix: ObsT_contra / ObsT_co -> ObsT."""
    return typevar.__name__.removesuffix("_contra").removesuffix("_co")


def _is_subsequence(names: list[str], canonical: list[str]) -> bool:
    it = iter(canonical)
    return all(name in it for name in names)


class TestCanonicalParameterOrder:
    """Every SDK generic class parameterizes over a subsequence of the canonical
    tuple (ObsT, GroundingsT, GuidingRulesT, ActionT, TheoryT, GuidanceT,
    AgentObsT). Guards against per-class parameter orders drifting apart."""

    def _generic_classes(self):
        from grace import GRACE
        from grace.action_stream import ActionStream, Reassessment
        from grace.dmm.dmm_skeleton import (
            DMMSkeleton,
            _DMMInner,
            _RethinkableDMMInner,
            _StreamingDMMInner,
        )
        from grace.dmm.interpreter_protocol import Interpreter
        from grace.guard.component_protocols import (
            ConformanceAuditor,
            DefaultActionSelector,
            HumanHandoff,
            HumanNotifier,
        )
        from grace.guard.components import (
            CLIConformanceAuditor,
            CLIHandoff,
            ConstantDefaultSelector,
            PrintNotifier,
        )
        from grace.guard.guard import Guard
        from grace.guard.outcome import (
            ConfirmedAction,
            DefaultAction,
            GuardOutcome,
            HumanSelectedAction,
            Retrigger,
        )
        from grace.guard.strategies import (
            DefaultOnly,
            RetriggerOrDefault,
            RetriggerOrHuman,
        )
        from grace.guard.violation_strategy_protocol import ViolationStrategy
        from grace.symbolic_reasoning.grounding_protocol import (
            Grounding,
        )
        from grace.symbolic_reasoning.sr_skeleton import SRSkeleton, _SRInner

        return [
            GRACE,
            SRSkeleton,
            _SRInner,
            DMMSkeleton,
            _DMMInner,
            _RethinkableDMMInner,
            _StreamingDMMInner,
            ActionStream,
            Reassessment,
            Interpreter,
            Grounding,
            Guard,
            ViolationStrategy,
            ConformanceAuditor,
            DefaultActionSelector,
            HumanHandoff,
            HumanNotifier,
            ConfirmedAction,
            Retrigger,
            HumanSelectedAction,
            DefaultAction,
            GuardOutcome,
            DefaultOnly,
            RetriggerOrDefault,
            RetriggerOrHuman,
            CLIConformanceAuditor,
            CLIHandoff,
            ConstantDefaultSelector,
            PrintNotifier,
        ]

    def test_all_generic_classes_follow_canonical_order(self):
        violations = []
        for cls in self._generic_classes():
            params = getattr(cls, "__parameters__", ())
            names = [_base_name(p) for p in params]
            if not _is_subsequence(names, CANONICAL_ORDER):
                violations.append(f"{getattr(cls, '__name__', cls)}: {names}")
        assert not violations, (
            "Generic parameter order must be a subsequence of "
            f"{CANONICAL_ORDER}; violations: {violations}"
        )

    def test_canonical_order_is_exercised(self):
        # Sanity: the checked classes actually carry TypeVars (guards against
        # the test silently passing because __parameters__ came back empty).
        parameterized = [
            cls for cls in self._generic_classes() if getattr(cls, "__parameters__", ())
        ]
        assert len(parameterized) >= 15
