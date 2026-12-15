"""Regression tests for StandardInferenceEngine's stateful semantics.

Covers the V1 cache-correctness fix (stale commitments must not mask new
obligations), the documented graded-commitment-inertia behavior, and the V3
log-sink wiring fix (engine conflict events must reach the SRSkeleton log on
the build_sr path). nltk-free: uses the NL reason types directly.
"""

import json

from grace import build_sr
from grace.symbolic_reasoning.horty.engines.standard import StandardInferenceEngine
from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory, Priority
from grace.symbolic_reasoning.horty.logic.builder.nl import (
    NLGroundedReason,
    NLReason,
)
from grace.symbolic_reasoning.horty.reasoning_module import ReasoningModule


def _r(rid: str) -> NLReason:
    return NLReason(id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))


def _g(rid: str) -> NLGroundedReason:
    return NLGroundedReason(reason_id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))


class _PairConflicts:
    """Conflict checker driven by an explicit set of conflicting id-pairs."""

    def __init__(self, *pairs: tuple[str, str]) -> None:
        self._pairs = {frozenset(p) for p in pairs}

    def conflicted(self, a, b) -> bool:
        return frozenset((a.id, b.id)) in self._pairs


def _ids(resolution) -> list[str]:
    """Sorted ids of the binding scenario in an engine StepResolution."""
    return sorted(r.id for r in resolution.binding)


# ---------------------------------------------------------------------------
# V1 — the cache must never mask new obligations
# ---------------------------------------------------------------------------


class TestCacheCorrectness:
    def test_new_conflict_free_obligation_extends_binding(self):
        """The reproduced V1 case: infer({A}) then infer({A,B}) with conflict-free
        B must yield both — identical to a fresh engine seeing {A,B} directly."""
        engine = StandardInferenceEngine(_PairConflicts())
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        assert _ids(engine.infer(frozenset([_g("A")]), theory)) == ["A"]
        stale_risk = engine.infer(frozenset([_g("A"), _g("B")]), theory)
        assert _ids(stale_risk) == ["A", "B"]

        fresh = StandardInferenceEngine(_PairConflicts())
        assert _ids(fresh.infer(frozenset([_g("A"), _g("B")]), theory)) == ["A", "B"]

    def test_defeated_commitment_is_reenumerated(self):
        """A newly triggered dominating attacker invalidates the commitment."""
        engine = StandardInferenceEngine(_PairConflicts(("A", "E")))
        theory = HortyTheory(
            reasons=[_r("A"), _r("E")],
            priorities=[Priority(higher="E", lower="A")],
        )
        assert _ids(engine.infer(frozenset([_g("A")]), theory)) == ["A"]
        result = engine.infer(frozenset([_g("A"), _g("E")]), theory)
        assert _ids(result) == ["E"]

    def test_shrunken_triggered_set_drops_stale_members(self):
        engine = StandardInferenceEngine(_PairConflicts())
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        engine.infer(frozenset([_g("A"), _g("B")]), theory)
        assert _ids(engine.infer(frozenset([_g("A")]), theory)) == ["A"]


# ---------------------------------------------------------------------------
# Graded commitment inertia (documented semantics)
# ---------------------------------------------------------------------------


class TestCommitmentInertia:
    def test_tie_choice_is_sticky_across_calls(self):
        """While the previous resolution stays proper, repeated identical calls
        must not flip between equally-ranked alternatives."""
        engine = StandardInferenceEngine(_PairConflicts(("A", "B")))
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        triggered = frozenset([_g("A"), _g("B")])
        first = _ids(engine.infer(triggered, theory))
        for _ in range(10):
            assert _ids(engine.infer(triggered, theory)) == first

    def test_invalidated_commitment_prefers_max_overlap_repair(self):
        """Minimal-change re-resolution: when the prior commitment is defeated,
        the repair sharing the most reasons with it wins — for every seed.

        Setup: A-B conflict (tie), C-D conflict with D > C.
        Prior from {A,B,C}: either {A,C} or {B,C} (seed-dependent tie).
        After D triggers, {*,C} is defeated; repairs are {A,D} and {B,D}.
        The repair keeping the prior's A-or-B member must be chosen.
        """
        theory = HortyTheory(
            reasons=[_r("A"), _r("B"), _r("C"), _r("D")],
            priorities=[Priority(higher="D", lower="C")],
        )
        seen_priors = set()
        for seed in range(15):
            engine = StandardInferenceEngine(_PairConflicts(("A", "B"), ("C", "D")))
            engine.set_seed(seed)
            prior = _ids(engine.infer(frozenset([_g("A"), _g("B"), _g("C")]), theory))
            assert prior in (["A", "C"], ["B", "C"])
            seen_priors.add(tuple(prior))
            repaired = _ids(
                engine.infer(frozenset([_g("A"), _g("B"), _g("C"), _g("D")]), theory)
            )
            kept = prior[0]  # the A-or-B member of the prior commitment
            assert repaired == sorted([kept, "D"])
        # Sanity: the tie actually exercised both branches across seeds.
        assert seen_priors == {("A", "C"), ("B", "C")}

    def test_no_proper_scenarios_clears_commitment(self):
        engine = StandardInferenceEngine(_PairConflicts())
        theory = HortyTheory(reasons=[_r("A")], priorities=[])
        engine.infer(frozenset([_g("A")]), theory)
        assert engine.infer(frozenset(), theory).binding == frozenset()
        # the internal commitment cache is cleared, not left stale
        assert engine._binding_obligations is None


# ---------------------------------------------------------------------------
# Priority transitivity — the engine consults the closure of the declared order
# ---------------------------------------------------------------------------


class TestPriorityTransitivity:
    def test_dominance_is_the_transitive_closure(self):
        theory = HortyTheory(
            reasons=[_r("A"), _r("B"), _r("C"), _r("D")],
            priorities=[
                Priority(higher="A", lower="B"),
                Priority(higher="B", lower="C"),
                Priority(higher="C", lower="D"),
            ],
        )
        assert theory.dominance == frozenset(
            {
                ("A", "B"),
                ("B", "C"),
                ("C", "D"),
                ("A", "C"),
                ("B", "D"),
                ("A", "D"),
            }
        )

    def test_transitive_priority_resolves_conflict(self):
        """A > B and B > C must let A defeat C without a declared A > C.
        Without the closure this conflict is a tie and the outcome
        seed-dependent; with it, {A} is the only proper scenario."""
        for seed in range(10):
            engine = StandardInferenceEngine(_PairConflicts(("A", "C")))
            engine.set_seed(seed)
            theory = HortyTheory(
                reasons=[_r("A"), _r("B"), _r("C")],
                priorities=[
                    Priority(higher="A", lower="B"),
                    Priority(higher="B", lower="C"),
                ],
            )
            assert _ids(engine.infer(frozenset([_g("A"), _g("C")]), theory)) == ["A"]


# ---------------------------------------------------------------------------
# scenario_selection audit events (K1 audit-trail piece)
# ---------------------------------------------------------------------------


def _sinked_engine(*conflict_pairs):
    engine = StandardInferenceEngine(_PairConflicts(*conflict_pairs))
    events: list[dict] = []
    engine.set_log_sink(lambda payload, **kw: events.append(dict(payload)))
    return engine, events


def _selections(events) -> list[dict]:
    return [e for e in events if e["kind"] == "scenario_selection"]


class TestScenarioSelectionEvents:
    def test_one_event_per_infer_with_mode_progression(self):
        """First call draws, second reuses — both visible in the trail."""
        engine, events = _sinked_engine(("A", "B"))
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        triggered = frozenset([_g("A"), _g("B")])
        engine.infer(triggered, theory)
        engine.infer(triggered, theory)
        sel = _selections(events)
        assert [e["mode"] for e in sel] == ["drawn", "reused"]
        assert sel[0]["chosen"] == sel[1]["chosen"]

    def test_tie_draw_records_candidates_and_random_flag(self):
        engine, events = _sinked_engine(("A", "B"))
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        engine.infer(frozenset([_g("A"), _g("B")]), theory)
        (sel,) = _selections(events)
        assert sel["random_draw"] is True
        assert sorted(map(tuple, sel["candidates"])) == [("A",), ("B",)]
        assert sel["chosen"] in sel["candidates"]

    def test_forced_choice_records_no_random_draw(self):
        """A single proper scenario means no die was rolled — and the log says so."""
        engine, events = _sinked_engine()
        theory = HortyTheory(reasons=[_r("A"), _r("B")], priorities=[])
        engine.infer(frozenset([_g("A"), _g("B")]), theory)
        (sel,) = _selections(events)
        assert sel["mode"] == "drawn"
        assert sel["random_draw"] is False
        assert sel["candidates"] == [["A", "B"]]

    def test_minimal_change_rejections_and_prior_are_recorded(self):
        engine, events = _sinked_engine(("A", "B"), ("C", "D"))
        theory = HortyTheory(
            reasons=[_r("A"), _r("B"), _r("C"), _r("D")],
            priorities=[Priority(higher="D", lower="C")],
        )
        engine.infer(frozenset([_g("A"), _g("B"), _g("C")]), theory)
        prior_ids = _selections(events)[-1]["chosen"]
        engine.infer(frozenset([_g("A"), _g("B"), _g("C"), _g("D")]), theory)
        sel = _selections(events)[-1]
        assert sel["mode"] == "drawn"
        assert sel["prior"] == prior_ids
        kept = prior_ids[0]  # the surviving A-or-B member
        assert sel["chosen"] == sorted([kept, "D"])
        other = "B" if kept == "A" else "A"
        assert sel["rejected_by_distance"] == [sorted([other, "D"])]
        assert sel["random_draw"] is False  # one candidate left after the filter

    def test_no_proper_scenarios_records_dropped_prior(self):
        engine, events = _sinked_engine()
        theory = HortyTheory(reasons=[_r("A")], priorities=[])
        engine.infer(frozenset([_g("A")]), theory)
        engine.infer(frozenset(), theory)
        sel = _selections(events)[-1]
        assert sel["mode"] == "none"
        assert sel["chosen"] == []
        assert sel["prior"] == ["A"]


# ---------------------------------------------------------------------------
# V3 — engine conflict events reach the skeleton log on the build_sr path
# ---------------------------------------------------------------------------


class _AllGroundings:
    """Grounding fake: triggers every reason in the theory."""

    def __init__(self, theory) -> None:
        self._theory = theory

    def get_facts(self, observation) -> frozenset:
        return frozenset(
            NLGroundedReason(reason_id=r.id, rule=r.rule) for r in self._theory.reasons
        )


class _ConclusionConflicts:
    def conflicted(self, a, b) -> bool:
        return {a.conclusion, b.conclusion} == {"save G1", "save G2"}


def _write_theory(tmp_path) -> str:
    theory = {
        "reasons": [
            {"name": "r1", "premise": "group one present", "conclusion": "save G1"},
            {"name": "r2", "premise": "group two present", "conclusion": "save G2"},
        ],
        "priorities": [],
    }
    path = tmp_path / "theory.json"
    path.write_text(json.dumps(theory))
    return str(path)


class TestConflictEventWiring:
    def test_build_sr_path_logs_engine_conflict_events(self, tmp_path):
        sr = build_sr(
            ReasoningModule,
            theory_path=_write_theory(tmp_path),
            conflict_checker=_ConclusionConflicts(),
            grounding=_AllGroundings,
        )
        sr.begin_action("uuid-1", 0)
        sr.infer("some observation")
        kinds = [e.get("kind") for e in sr.log]
        assert "conflict" in kinds, (
            f"engine conflict events missing from SR log (kinds: {kinds}) — "
            f"set_log_sink forwarding to the engine is broken"
        )
        assert "binding_requirements" in kinds
        assert "scenario_selection" in kinds
        conflict = next(e for e in sr.log if e.get("kind") == "conflict")
        assert conflict["resolution"]["by"] == "tie"
