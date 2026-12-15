"""Tests for horty/engines/standard.py — StandardInferenceEngine algorithm."""

import pytest
from nltk.sem.logic import LogicParser

from grace.symbolic_reasoning.horty import (
    ConflictChecker,
    HortyTheory,
    PLGroundedReason,
    PLReason,
)
from grace.symbolic_reasoning.horty.engines.base import InferenceEngine
from grace.symbolic_reasoning.horty.engines.registry import get_engine, list_engines
from grace.symbolic_reasoning.horty.engines.resolution import StepResolution
from grace.symbolic_reasoning.horty.engines.standard import StandardInferenceEngine
from grace.symbolic_reasoning.horty.logic.builder.base import Priority
from grace.symbolic_reasoning.horty.logic.exceptions import (
    ConflictCheckerError,
    UnknownReasonIdError,
)

_EMPTY_RESOLUTION = StepResolution(
    verdicts={}, operative_overrides=frozenset(), operative_edges=frozenset()
)

_p = LogicParser()


def _reason(id_, formula):
    return PLReason(id=id_, rule=_p.parse(formula))


def _gr(reason_id, formula):
    return PLGroundedReason(reason_id=reason_id, rule=_p.parse(formula))


def _theory(*reasons, priorities=()):
    return HortyTheory(reasons=list(reasons), priorities=list(priorities))


class AlwaysConflict(ConflictChecker):
    """All pairs of reasons conflict."""

    def conflicted(self, a, b):
        return True


class NeverConflict(ConflictChecker):
    """No reasons ever conflict."""

    def conflicted(self, a, b):
        return False


class TestEngineRegistry:
    def test_standard_engine_registered(self):
        assert "standard" in list_engines()

    def test_get_standard_engine(self):
        cls = get_engine("standard")
        assert cls is StandardInferenceEngine

    def test_get_unknown_engine_raises(self):
        with pytest.raises(KeyError):
            get_engine("nonexistent")


class TestBaseContract:
    """Regression: a custom engine written strictly to the ABC contract must be
    instantiable by the registry caller, which passes exactly (conflict_checker).
    The ABC is now one abstract method (`infer` returning a StepResolution); log
    wiring happens post-construction via set_log_sink (inherited from the base).
    """

    def test_minimal_subclass_instantiates_via_documented_signature(self):
        class MinimalEngine(InferenceEngine):
            def infer(self, groundings, theory):
                return _EMPTY_RESOLUTION

        engine = MinimalEngine(AlwaysConflict())
        assert engine._conflict_checker is not None
        assert engine.infer(frozenset(), _theory()) is _EMPTY_RESOLUTION

    def test_base_provides_set_log_sink(self):
        class MinimalEngine(InferenceEngine):
            def infer(self, groundings, theory):
                self._log_event(kind="probe")
                return _EMPTY_RESOLUTION

        events = []
        engine = MinimalEngine(AlwaysConflict())
        engine.set_log_sink(lambda **kw: events.append(kw))
        engine.infer(frozenset(), _theory())
        assert events == [{"kind": "probe"}]


class TestInferBasicCases:
    """infer() returns a StepResolution; `.binding` is the winning scenario."""

    def test_empty_groundings_returns_empty(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        theory = _theory()
        res = engine.infer(frozenset(), theory)
        assert isinstance(res, StepResolution)
        assert res.binding == frozenset()

    def test_single_reason_no_conflict_returns_it(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        theory = _theory(r1)
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        res = engine.infer(frozenset([gr1]), theory)
        assert {r.id for r in res.binding} == {"r1"}

    def test_two_non_conflicting_reasons_both_returned(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res = engine.infer(frozenset([gr1, gr2]), theory)
        assert {r.id for r in res.binding} == {"r1", "r2"}

    def test_two_conflicting_reasons_higher_priority_wins(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2, priorities=[Priority(higher="r1", lower="r2")])
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res = engine.infer(frozenset([gr1, gr2]), theory)
        assert {r.id for r in res.binding} == {"r1"}

    def test_two_conflicting_reasons_lower_priority_loses(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2, priorities=[Priority(higher="r2", lower="r1")])
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res = engine.infer(frozenset([gr1, gr2]), theory)
        assert {r.id for r in res.binding} == {"r2"}

    def test_two_conflicting_reasons_no_priority_returns_one(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res = engine.infer(frozenset([gr1, gr2]), theory)
        assert len(res.binding) == 1
        assert next(iter(res.binding)).id in {"r1", "r2"}


class TestResolution:
    """The StepResolution the engine returns: per-reason verdicts + operative
    overrides/edges, all from the engine's own reasoning."""

    def _status_by_id(self, res):
        return {r.id: v.status for r, v in res.verdicts.items()}

    def test_verdicts_cover_exactly_the_triggered_reasons(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        theory = _theory(
            r1, _reason("r2", "pedestrian(G2) -> S(G2)")
        )  # r2 not triggered
        res = engine.infer(frozenset([_gr("r1", "pedestrian(G1) -> S(G1)")]), theory)
        assert {r.id for r in res.triggered} == {"r1"}
        assert res.verdict_for(r1).status == "binding"

    def test_defeated_carries_overridden_by(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2, priorities=[Priority(higher="r1", lower="r2")])
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res = engine.infer(frozenset([gr1, gr2]), theory)
        assert self._status_by_id(res) == {"r1": "binding", "r2": "defeated"}
        loser = next(v for r, v in res.verdicts.items() if r.id == "r2")
        assert loser.overridden_by == frozenset({"r1"})
        assert loser.tied_with == frozenset()

    def test_tie_carries_tied_with_not_overridden(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)  # no priority → the loser is a tie
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        engine.set_seed(0)
        res = engine.infer(frozenset([gr1, gr2]), theory)
        statuses = self._status_by_id(res)
        binder = next(rid for rid, s in statuses.items() if s == "binding")
        loser = next(v for r, v in res.verdicts.items() if statuses[r.id] == "tie")
        assert loser.overridden_by == frozenset()
        assert loser.tied_with == frozenset({binder})

    def test_overridden_by_requires_domination_AND_conflict(self):
        """Regression: a binding reason that DOMINATES the loser but does NOT
        conflict with it must not appear in overridden_by — the old visualizer
        credited domination alone."""
        # r1 dominates r2; but r1/r2 don't conflict, while r2/r3 do.
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        r3 = _reason("r3", "pedestrian(G3) -> S(G3)")

        class OnlyR2R3(ConflictChecker):
            def conflicted(self, a, b):
                return {a.id, b.id} == {"r2", "r3"}

        theory = _theory(r1, r2, r3, priorities=[Priority(higher="r1", lower="r2")])
        engine = StandardInferenceEngine(OnlyR2R3())
        engine.set_seed(0)
        res = engine.infer(
            frozenset(
                [
                    _gr("r1", "pedestrian(G1) -> S(G1)"),
                    _gr("r2", "pedestrian(G2) -> S(G2)"),
                    _gr("r3", "pedestrian(G3) -> S(G3)"),
                ]
            ),
            theory,
        )
        # r1 dominates r2 but they don't conflict → r2 is NOT overridden by r1.
        for v in res.verdicts.values():
            assert "r1" not in v.overridden_by

    def test_operative_overrides_and_edges_include_transitive(self):
        # r1 ≻ r2 ≻ r3 declared; r1 transitively outranks r3. r1 and r3 conflict,
        # r2 not triggered → the override is inherited through inactive r2.
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        r3 = _reason("r3", "pedestrian(G3) -> S(G3)")

        class OnlyR1R3(ConflictChecker):
            def conflicted(self, a, b):
                return {a.id, b.id} == {"r1", "r3"}

        theory = _theory(
            r1,
            r2,
            r3,
            priorities=[
                Priority(higher="r1", lower="r2"),
                Priority(higher="r2", lower="r3"),
            ],
        )
        engine = StandardInferenceEngine(OnlyR1R3())
        engine.set_seed(0)
        res = engine.infer(
            frozenset(
                [
                    _gr("r1", "pedestrian(G1) -> S(G1)"),
                    _gr("r3", "pedestrian(G3) -> S(G3)"),  # r2 NOT triggered
                ]
            ),
            theory,
        )
        # transitive override r1→r3 is operative; the declared chain lights up.
        assert ("r1", "r3") in res.operative_overrides
        assert res.operative_edges == frozenset({("r1", "r2"), ("r2", "r3")})


class TestCaching:
    def test_cache_returns_same_result_on_repeated_call(self):
        engine = StandardInferenceEngine(AlwaysConflict())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2, priorities=[Priority(higher="r1", lower="r2")])
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        res1 = engine.infer(frozenset([gr1, gr2]), theory)
        res2 = engine.infer(frozenset([gr1, gr2]), theory)
        assert {r.id for r in res1.binding} == {r.id for r in res2.binding}


class TestDefeated:
    """Direct tests of the _defeated() algorithm, including the counter-defeat case."""

    def _engine(self):
        return StandardInferenceEngine(AlwaysConflict())

    def test_no_attackers_not_defeated(self):
        engine = self._engine()
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        theory = _theory(r1)
        assert engine._defeated(frozenset([r1]), frozenset(), theory) is False

    def test_attacker_with_priority_defeats(self):
        engine = self._engine()
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2, priorities=[Priority(higher="r2", lower="r1")])
        assert engine._defeated(frozenset([r1]), frozenset([r2]), theory) is True

    def test_attacker_without_priority_does_not_defeat(self):
        engine = self._engine()
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        assert engine._defeated(frozenset([r1]), frozenset([r2]), theory) is False

    def test_counter_defeated_attacker_does_not_defeat(self):
        engine = self._engine()
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        r3 = _reason("r3", "pedestrian(G3) -> S(G3)")
        theory = _theory(
            r1,
            r2,
            r3,
            priorities=[
                Priority(higher="r2", lower="r1"),
                Priority(higher="r3", lower="r2"),
            ],
        )
        assert engine._defeated(frozenset([r1, r3]), frozenset([r2]), theory) is False

    def test_one_countered_one_uncountered_attacker_defeats(self):
        engine = self._engine()
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        r3 = _reason("r3", "pedestrian(G3) -> S(G3)")
        r4 = _reason("r4", "pedestrian(G4) -> S(G4)")
        theory = _theory(
            r1,
            r2,
            r3,
            r4,
            priorities=[
                Priority(higher="r2", lower="r1"),
                Priority(higher="r3", lower="r2"),
                Priority(higher="r4", lower="r1"),
            ],
        )
        assert (
            engine._defeated(frozenset([r1, r3]), frozenset([r2, r4]), theory) is True
        )


# ---------------------------------------------------------------------------
# Boundary-error tests — user-extension misuse
# ---------------------------------------------------------------------------


class TestUnknownReasonId:
    """engine.infer rejects groundings whose reason_id is not in the theory."""

    def test_raises_when_grounding_uses_unknown_id(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("known", "pedestrian(G1) -> S(G1)")
        theory = _theory(r1)
        fake = _gr("fake-id", "pedestrian(G1) -> S(G1)")
        with pytest.raises(UnknownReasonIdError, match="fake-id"):
            engine.infer(frozenset([fake]), theory)

    def test_message_mentions_get_facts(self):
        engine = StandardInferenceEngine(NeverConflict())
        theory = _theory(_reason("known", "pedestrian(G1) -> S(G1)"))
        fake = _gr("nope", "pedestrian(G1) -> S(G1)")
        with pytest.raises(UnknownReasonIdError) as exc_info:
            engine.infer(frozenset([fake]), theory)
        assert "get_facts" in str(exc_info.value)

    def test_does_not_raise_for_known_ids(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("ok", "pedestrian(G1) -> S(G1)")
        theory = _theory(r1)
        gr = _gr("ok", "pedestrian(G1) -> S(G1)")
        engine.infer(frozenset([gr]), theory)  # no raise

    def test_raises_when_only_one_of_many_ids_is_unknown(self):
        engine = StandardInferenceEngine(NeverConflict())
        r1 = _reason("ok", "pedestrian(G1) -> S(G1)")
        theory = _theory(r1)
        gr_ok = _gr("ok", "pedestrian(G1) -> S(G1)")
        gr_bad = _gr("bad", "pedestrian(G2) -> S(G2)")
        with pytest.raises(UnknownReasonIdError, match="bad"):
            engine.infer(frozenset([gr_ok, gr_bad]), theory)


class TestConflictCheckerError:
    """engine wraps user ConflictChecker.conflicted() failures with context."""

    def test_raises_when_conflicted_crashes(self):
        class CrashingChecker(ConflictChecker):
            def conflicted(self, a, b):
                raise KeyError("oops")

        engine = StandardInferenceEngine(CrashingChecker())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        with pytest.raises(ConflictCheckerError) as exc_info:
            engine.infer(frozenset([gr1, gr2]), theory)
        msg = str(exc_info.value)
        assert "CrashingChecker" in msg
        assert "KeyError" in msg
        assert isinstance(exc_info.value.__cause__, KeyError)

    def test_raises_when_conflicted_returns_non_bool(self):
        class StringChecker(ConflictChecker):
            def conflicted(self, a, b):
                return "yes"

        engine = StandardInferenceEngine(StringChecker())
        r1 = _reason("r1", "pedestrian(G1) -> S(G1)")
        r2 = _reason("r2", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        gr1 = _gr("r1", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("r2", "pedestrian(G2) -> S(G2)")
        with pytest.raises(ConflictCheckerError, match="must return bool"):
            engine.infer(frozenset([gr1, gr2]), theory)

    def test_message_names_reason_ids_being_compared(self):
        class CrashingChecker(ConflictChecker):
            def conflicted(self, a, b):
                raise RuntimeError("boom")

        engine = StandardInferenceEngine(CrashingChecker())
        r1 = _reason("alpha", "pedestrian(G1) -> S(G1)")
        r2 = _reason("beta", "pedestrian(G2) -> S(G2)")
        theory = _theory(r1, r2)
        gr1 = _gr("alpha", "pedestrian(G1) -> S(G1)")
        gr2 = _gr("beta", "pedestrian(G2) -> S(G2)")
        with pytest.raises(ConflictCheckerError) as exc_info:
            engine.infer(frozenset([gr1, gr2]), theory)
        msg = str(exc_info.value)
        assert "'alpha'" in msg or "'beta'" in msg
