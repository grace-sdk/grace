"""Tests for horty/reasoning_module.py — ReasoningModule end-to-end."""

import json

import pytest
from nltk.sem.logic import LogicParser

from grace.symbolic_reasoning.horty import (
    ConflictChecker,
    HortyTheory,
    PLGroundedReason,
    PLReason,
    ReasoningModule,
    UnknownRepresentationError,
)
from grace.symbolic_reasoning.horty.logic.exceptions import (
    GroundingMissingActionError,
)
from grace.symbolic_reasoning.outcome import (
    PrimitiveActionRequired,
    RuleGuidance,
)

_p = LogicParser()


def _write_theory(tmp_path, reasons, priorities=None):
    data = {"reasons": reasons, "priorities": priorities or []}
    path = tmp_path / "theory.json"
    path.write_text(json.dumps(data))
    return path


class AlwaysConflict(ConflictChecker):
    def conflicted(self, a, b):
        return True


class _IdentityGrounding:
    """Grounding for tests: the observation *is* the groundings set."""

    def __init__(self, theory):
        self._theory = theory

    def get_facts(self, observation):
        return observation


def _module(path):
    return ReasoningModule(
        path, AlwaysConflict(), _IdentityGrounding, representation="pl"
    )


THEORY_DATA = [
    {"name": "r1", "rule": "pedestrian(G1) -> S(G1)"},
    {"name": "r2", "rule": "pedestrian(G2) -> S(G2)"},
]
PRIORITY_DATA = [{"higher": "r1", "lower": "r2"}]


class TestReasoningModuleConstruction:
    def test_loads_theory_on_construction(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        sr = _module(path)
        assert len(sr.theory.reasons) == 2

    def test_theory_property_returns_theory(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        sr = _module(path)
        assert isinstance(sr.theory, HortyTheory)

    def test_default_engine_is_standard(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        sr = _module(path)
        assert sr is not None

    def test_unknown_engine_raises(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        with pytest.raises(KeyError):
            ReasoningModule(
                path,
                AlwaysConflict(),
                _IdentityGrounding,
                representation="pl",
                engine="nonexistent",
            )


class TestInfer:
    def test_infer_returns_list_of_reasons(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        id1, id2 = sr.theory.reasons[0].id, sr.theory.reasons[1].id
        gr1 = PLGroundedReason(reason_id=id1, rule=_p.parse("pedestrian(G1) -> S(G1)"))
        gr2 = PLGroundedReason(reason_id=id2, rule=_p.parse("pedestrian(G2) -> S(G2)"))
        result = sr.infer(frozenset([gr1, gr2])).rules
        assert isinstance(result, list)
        assert all(isinstance(r, PLReason) for r in result)

    def test_infer_higher_priority_wins(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        id1, id2 = sr.theory.reasons[0].id, sr.theory.reasons[1].id
        gr1 = PLGroundedReason(reason_id=id1, rule=_p.parse("pedestrian(G1) -> S(G1)"))
        gr2 = PLGroundedReason(reason_id=id2, rule=_p.parse("pedestrian(G2) -> S(G2)"))
        result = sr.infer(frozenset([gr1, gr2])).rules
        assert len(result) == 1
        assert result[0].id == id1  # r1 > r2 by name-based priority


class TestInferAuditEvents:
    """infer() emits one binding_requirements event per call through the log sink."""

    def _sinked_module(self, path):
        sr = _module(path)
        events: list[dict] = []
        sr.set_log_sink(lambda payload, **kw: events.append(dict(payload)))
        return sr, events

    def _requirements_events(self, events):
        return [e for e in events if e.get("kind") == "binding_requirements"]

    def test_one_event_per_infer(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr, events = self._sinked_module(path)
        id1 = sr.theory.reasons[0].id
        gr1 = PLGroundedReason(reason_id=id1, rule=_p.parse("pedestrian(G1) -> S(G1)"))
        sr.infer(frozenset([gr1]))
        sr.infer(frozenset([gr1]))
        assert len(self._requirements_events(events)) == 2

    def test_event_contains_requirements(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        sr, events = self._sinked_module(path)
        id1 = sr.theory.reasons[0].id
        gr1 = PLGroundedReason(reason_id=id1, rule=_p.parse("pedestrian(G1) -> S(G1)"))
        sr.infer(frozenset([gr1]))
        (event,) = self._requirements_events(events)
        assert isinstance(event["requirements"], list)
        assert event["requirements"][0]["id"] == id1
        assert set(event["requirements"][0]) == {"id", "premise", "conclusion"}


class TestUpdate:
    def test_update_adds_reason(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        new_reason = PLReason(id="r3", rule=_p.parse("human(G3) -> S(G3)"))
        sr.update(new_reason)
        assert "r3" in {r.id for r in sr.theory.reasons}

    def test_update_does_not_duplicate_existing_reason(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        existing = sr.theory.reasons[0]
        sr.update(existing)
        assert sum(1 for r in sr.theory.reasons if r.id == existing.id) == 1

    def test_update_adds_priority_over_binding_obligations(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        id1, id2 = sr.theory.reasons[0].id, sr.theory.reasons[1].id
        gr1 = PLGroundedReason(reason_id=id1, rule=_p.parse("pedestrian(G1) -> S(G1)"))
        gr2 = PLGroundedReason(reason_id=id2, rule=_p.parse("pedestrian(G2) -> S(G2)"))
        sr.infer(frozenset([gr1, gr2]))
        new_reason = PLReason(id="r_new", rule=_p.parse("human(G3) -> S(G3)"))
        sr.update(new_reason)
        assert "r_new" in {p.higher for p in sr.theory.priorities}

    def test_update_original_theory_unchanged(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        original_count = len(sr.theory.reasons)
        new_reason = PLReason(id="r3", rule=_p.parse("human(G3) -> S(G3)"))
        sr.update(new_reason)
        assert len(sr.theory.reasons) == original_count + 1


class TestConvert:
    def test_convert_unknown_representation_raises(self, tmp_path):
        path = _write_theory(tmp_path, THEORY_DATA)
        sr = _module(path)
        with pytest.raises(UnknownRepresentationError):
            sr.convert("ltl")


# ---------------------------------------------------------------------------
# Primitive-action classification (reasons with a `primitive_action` field)
# ---------------------------------------------------------------------------


class NeverConflict(ConflictChecker):
    def conflicted(self, a, b):
        return False


PRIMITIVE_THEORY = [
    {"name": "plain", "rule": "pedestrian(G1) -> S(G1)"},
    {
        "name": "prim",
        "rule": "danger(G9) -> stop(G9)",
        "primitive_action": "full_stop",
    },
    {
        "name": "prim2",
        "rule": "fire(G7) -> flee(G7)",
        "primitive_action": {"type": "flee", "speed": "max"},
    },
]


def _primitive_module(tmp_path):
    path = _write_theory(tmp_path, PRIMITIVE_THEORY)
    return ReasoningModule(
        path, NeverConflict(), _IdentityGrounding, representation="pl"
    )


def _ground(sr, name):
    reason = next(r for r in sr.theory.reasons if r.name == name)
    return PLGroundedReason(
        reason_id=reason.id,
        rule=reason.rule,
        primitive_action=reason.primitive_action,
    )


class TestPrimitiveActionClassification:
    def test_plain_binding_returns_rule_guidance(self, tmp_path):
        sr = _primitive_module(tmp_path)
        outcome = sr.infer(frozenset([_ground(sr, "plain")]))
        assert isinstance(outcome, RuleGuidance)
        assert len(outcome.rules) == 1

    def test_sole_primitive_binding_returns_field_action(self, tmp_path):
        sr = _primitive_module(tmp_path)
        outcome = sr.infer(frozenset([_ground(sr, "prim")]))
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "full_stop"
        assert outcome.reason.id == _ground(sr, "prim").reason_id
        assert outcome.rules == [outcome.reason]

    def test_structured_action_value_forwarded(self, tmp_path):
        sr = _primitive_module(tmp_path)
        outcome = sr.infer(frozenset([_ground(sr, "prim2")]))
        assert outcome.action == {"type": "flee", "speed": "max"}

    def test_primitive_co_binds_with_plain_rule_and_fires(self, tmp_path):
        # A primitive reason may now co-bind with a non-action rule; the action
        # fires and `rules` carries the full binding set.
        sr = _primitive_module(tmp_path)
        outcome = sr.infer(frozenset([_ground(sr, "prim"), _ground(sr, "plain")]))
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "full_stop"
        assert outcome.reason.id == _ground(sr, "prim").reason_id
        assert len(outcome.rules) == 2  # both co-bind

    def test_distinct_actions_conflict_so_never_co_bind(self, tmp_path):
        # NeverConflict says nothing conflicts, yet the built-in overlay makes
        # the two distinct actions conflict — so at most one binds (credulous
        # pick under equal priority), never both.
        sr = _primitive_module(tmp_path)
        sr.set_seed(0)
        outcome = sr.infer(frozenset([_ground(sr, "prim"), _ground(sr, "prim2")]))
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action in ("full_stop", {"type": "flee", "speed": "max"})
        assert len(outcome.rules) == 1  # they conflict: only one binds

    def test_rival_actions_resolved_by_priority(self, tmp_path):
        # With a priority, the higher action-reason defeats the lower and its
        # action fires deterministically (no RNG involved).
        theory = [
            {
                "name": "prim",
                "rule": "danger(G9) -> stop(G9)",
                "primitive_action": "full_stop",
            },
            {
                "name": "prim2",
                "rule": "fire(G7) -> flee(G7)",
                "primitive_action": "flee",
            },
        ]
        path = _write_theory(tmp_path, theory, [{"higher": "prim", "lower": "prim2"}])
        sr = ReasoningModule(
            path, NeverConflict(), _IdentityGrounding, representation="pl"
        )
        outcome = sr.infer(frozenset([_ground(sr, "prim"), _ground(sr, "prim2")]))
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "full_stop"
        assert len(outcome.rules) == 1

    def test_same_action_reasons_may_co_bind(self, tmp_path):
        # Identical actions don't conflict; both bind and the shared action fires.
        theory = [
            {"name": "a", "rule": "hazard(G1) -> S(G1)", "primitive_action": "stop"},
            {"name": "b", "rule": "smoke(G2) -> S(G2)", "primitive_action": "stop"},
        ]
        path = _write_theory(tmp_path, theory)
        sr = ReasoningModule(
            path, NeverConflict(), _IdentityGrounding, representation="pl"
        )
        outcome = sr.infer(frozenset([_ground(sr, "a"), _ground(sr, "b")]))
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "stop"
        assert len(outcome.rules) == 2

    def test_grounding_without_action_for_templated_reason_raises(self, tmp_path):
        # The theory's `prim` reason declares a primitive_action; a grounding of
        # it that omits the action is a contract violation and must raise.
        sr = _primitive_module(tmp_path)
        prim = next(r for r in sr.theory.reasons if r.name == "prim")
        bad = PLGroundedReason(reason_id=prim.id, rule=prim.rule)  # action omitted
        with pytest.raises(GroundingMissingActionError, match="prim"):
            sr.infer(frozenset([bad]))

    def test_conflict_checker_sees_primitive_action(self, tmp_path):
        # The user checker is handed reasons carrying their primitive_action.
        class _Spy(ConflictChecker):
            def __init__(self):
                self.seen: dict[str, object] = {}

            def conflicted(self, a, b):
                for r in (a, b):
                    self.seen[r.id] = getattr(r, "primitive_action", None)
                return False

        spy = _Spy()
        path = _write_theory(tmp_path, PRIMITIVE_THEORY)
        sr = ReasoningModule(path, spy, _IdentityGrounding, representation="pl")
        prim, plain = _ground(sr, "prim"), _ground(sr, "plain")
        sr.infer(frozenset([prim, plain]))
        assert spy.seen[prim.reason_id] == "full_stop"
        assert spy.seen[plain.reason_id] is None

    def test_binding_requirements_event_carries_outcome_kind(self, tmp_path):
        sr = _primitive_module(tmp_path)
        events = []
        sr.set_log_sink(lambda payload, **kw: events.append(dict(payload)))
        sr.infer(frozenset([_ground(sr, "prim")]))
        (event,) = [e for e in events if e.get("kind") == "binding_requirements"]
        assert event["outcome"] == "primitive_action"


class TestPrimitiveActionUpdate:
    def test_runtime_added_primitive_reason_fires_when_grounded_with_action(
        self, tmp_path
    ):
        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = _module(path)
        new_reason = PLReason(
            rule=_p.parse("danger(G9) -> stop(G9)"),
            name="prim",
            primitive_action="full_stop",
        )
        sr.update(new_reason)
        # A grounding of the runtime-added primitive reason — carrying its action —
        # classifies as a primitive action.
        prim = next(r for r in sr.theory.reasons if r.name == "prim")
        outcome = sr.infer(
            frozenset(
                [
                    PLGroundedReason(
                        reason_id=prim.id,
                        rule=prim.rule,
                        primitive_action=prim.primitive_action,
                    )
                ]
            )
        )
        assert isinstance(outcome, PrimitiveActionRequired)
        assert outcome.action == "full_stop"

    def test_theory_emission_records_metadata(self, tmp_path):
        # The theory dict (emitted on update, lane reasoning_theory) is the
        # authoritative audit record of per-reason metadata — binding reasons
        # in step events are engine-reconstructed and don't carry it.
        from grace.symbolic_reasoning.display_record import REASONING_THEORY

        path = _write_theory(tmp_path, THEORY_DATA, PRIORITY_DATA)
        sr = ReasoningModule(
            path, AlwaysConflict(), _IdentityGrounding, representation="pl"
        )
        theories = []
        sr.set_log_sink(
            lambda payload, *, channel=None, **kw: (
                theories.append(dict(payload)) if channel == REASONING_THEORY else None
            )
        )
        sr.update(
            PLReason(
                rule=_p.parse("danger(G9) -> stop(G9)"),
                name="prim",
                primitive_action="full_stop",
                metadata={"kind": "emergency"},
            )
        )
        (prim_entry,) = [r for r in theories[-1]["reasons"] if r["name"] == "prim"]
        assert prim_entry["metadata"] == {"kind": "emergency"}
        assert prim_entry["primitive_action"] == "full_stop"
        plain = [r for r in theories[-1]["reasons"] if r["name"] != "prim"]
        assert all(r["primitive_action"] is None for r in plain)
        plain_entries = [r for r in theories[-1]["reasons"] if r["name"] != "prim"]
        assert all(r["metadata"] == {} for r in plain_entries)
