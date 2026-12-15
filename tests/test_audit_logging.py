"""Tests for the audit-logging mechanics (review A8).

Covers: reserved stamped fields (emitters cannot overwrite correlation fields),
unified step semantics (step = take_action index, sentinel -1 standalone),
structural rule serialization (describe_rule), and event-time persistence
(every emission becomes a store row at emission time; failures included).
"""

import pytest

from grace import GRACE, UnsupportedCapabilityError, build_dmm, build_sr
from grace._log_format import describe_reason, describe_rule
from grace.guard.components import ConstantDefaultSelector, PrintNotifier
from grace.guard.guard import Guard
from grace.guard.outcome import ConfirmedAction, Retrigger
from grace.guard.strategies import DefaultOnly
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty import NLReason

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _SR:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self, rules="R"):
        self._rules = rules
        self.log: list = []

    def infer(self, observation):
        return self._rules


class _ConfirmingGuard:
    def evaluate(self, action, rules, observation, attempt=1):
        return ConfirmedAction(action)


class _SpoofingSR:
    """Emits events that try to overwrite the reserved correlation fields."""

    def __init__(self):
        self._log_event = lambda payload, **kw: None

    def set_log_sink(self, sink):
        self._log_event = sink

    def infer(self, observation):
        self._log_event(
            {
                "origin": "spoofer",
                "kind": "probe",
                "action_id": "FORGED",
                "step": 999,
                "timestamp": "1970-01-01",
            }
        )
        return ["r"]


class _PlainDMM:
    def act(self, rules, observation):
        return "go"


def _skeleton_assembly():
    sr = build_sr(_SpoofingSR)
    dmm = build_dmm(_PlainDMM)
    guard = Guard(
        type("_A", (), {"conformance_audit": lambda self, a, r, o: []})(),
        DefaultOnly(ConstantDefaultSelector("safe")),
        notifier=PrintNotifier(),
    )
    store = SqliteSession(":memory:")
    grace = GRACE(
        store=store,
        symbolic_reasoning=sr,
        dmm=dmm,
        guard=guard,
    )
    return grace, sr, dmm, guard, store


# ---------------------------------------------------------------------------
# Reserved stamped fields (A8-d)
# ---------------------------------------------------------------------------


class TestReservedFields:
    def test_emitter_cannot_overwrite_correlation_fields(self):
        grace, sr, *_ = _skeleton_assembly()
        grace.take_action("obs")
        probe = next(e for e in sr.log if e.get("kind") == "probe")
        assert probe["action_id"] != "FORGED"
        assert probe["step"] == 0
        assert probe["timestamp"] != "1970-01-01"
        # Emitter payload fields pass through untouched.
        assert probe["origin"] == "spoofer"

    def test_guard_attempt_is_reserved(self):
        class _SpoofingAuditor:
            def __init__(self):
                self._log_event = lambda payload, **kw: None

            def set_log_sink(self, sink):
                self._log_event = sink

            def conformance_audit(self, action, rules, obs):
                self._log_event({"kind": "classification", "attempt": 42, "step": 7})
                return []

        guard = Guard(
            _SpoofingAuditor(),
            DefaultOnly(ConstantDefaultSelector("safe")),
            notifier=PrintNotifier(),
        )
        guard.begin_action("uuid-1", 0)
        guard.evaluate("go", [], "obs", attempt=2)
        event = next(e for e in guard.log if e.get("kind") == "classification")
        assert event["attempt"] == 2  # stamped, not the emitter's 42
        assert event["step"] == 0


# ---------------------------------------------------------------------------
# Unified step semantics (A8-c)
# ---------------------------------------------------------------------------


class TestStepSemantics:
    def test_step_is_action_index_across_all_subsystems(self):
        grace, sr, dmm, guard, _ = _skeleton_assembly()
        grace.take_action("obs-1")
        grace.take_action("obs-2")
        for component in (sr, dmm, guard):
            steps = sorted({e["step"] for e in component.log})
            assert steps == [0, 1], f"{type(component).__name__}: {steps}"

    def test_standalone_use_logs_sentinel_step(self):
        dmm = build_dmm(_PlainDMM)
        dmm.act(["r"], "obs")  # no begin_action
        assert dmm.log[-1]["step"] == -1


# ---------------------------------------------------------------------------
# Structural rule serialization (A8-b)
# ---------------------------------------------------------------------------


class TestDescribeRule:
    def test_reason_shaped_rule_becomes_dict(self):
        r = NLReason(id="r1", rule=("some premise", "some conclusion"))
        assert describe_rule(r) == {
            "id": "r1",
            "premise": "some premise",
            "conclusion": "some conclusion",
        }
        assert describe_reason(r) == describe_rule(r)

    def test_plain_string_falls_back_to_itself(self):
        assert describe_rule("v1") == "v1"

    def test_nonempty_metadata_included(self):
        r = NLReason(
            id="r1",
            rule=("some premise", "some conclusion"),
            metadata={"kind": "user-annotation"},
        )
        assert describe_reason(r)["metadata"] == {"kind": "user-annotation"}

    def test_empty_metadata_omitted(self):
        r = NLReason(id="r1", rule=("some premise", "some conclusion"))
        assert "metadata" not in describe_reason(r)

    def test_primitive_action_included_when_set(self):
        r = NLReason(
            id="r1",
            rule=("some premise", "some conclusion"),
            primitive_action="brake",
        )
        assert describe_reason(r)["primitive_action"] == "brake"

    def test_primitive_action_omitted_when_unset(self):
        r = NLReason(id="r1", rule=("some premise", "some conclusion"))
        assert "primitive_action" not in describe_reason(r)

    def test_reason_without_metadata_attribute_still_serializes(self):
        class _BareReason:
            id = "r1"
            premise = "p"
            conclusion = "c"

        assert describe_reason(_BareReason()) == {
            "id": "r1",
            "premise": "p",
            "conclusion": "c",
        }

    def test_dmm_act_entry_carries_structured_rules(self):
        dmm = build_dmm(_PlainDMM)
        dmm.begin_action("uuid-1", 0)
        rules = [NLReason(id="r1", rule=("p", "c"))]
        dmm.act(rules, "obs")
        entry = next(e for e in dmm.log if e.get("kind") == "act")
        assert entry["rules"] == [{"id": "r1", "premise": "p", "conclusion": "c"}]

    def test_guard_violation_entry_carries_structured_rules(self):
        violating = [NLReason(id="r1", rule=("p", "c"))]
        guard = Guard(
            type("_A", (), {"conformance_audit": lambda self, a, r, o: violating})(),
            DefaultOnly(ConstantDefaultSelector("safe")),
            notifier=PrintNotifier(),
        )
        guard.begin_action("uuid-1", 0)
        guard.evaluate("go", violating, "obs")
        entry = next(e for e in guard.log if e.get("kind") == "violation")
        assert entry["violated"] == [{"id": "r1", "premise": "p", "conclusion": "c"}]


# ---------------------------------------------------------------------------
# Event-time persistence (A8-a, reworked for the event store)
# ---------------------------------------------------------------------------


class TestEventTimePersistence:
    def test_store_rows_match_in_memory_logs(self):
        grace, sr, dmm, guard, store = _skeleton_assembly()
        grace.take_action("obs-1")
        grace.take_action("obs-2")
        for lane, component in (("sr", sr), ("dmm", dmm), ("guard", guard)):
            entries = store.history(lane)
            assert [e["payload"] for e in entries] == component.log
            assert all(e["emitter"].startswith(lane) for e in entries)

    def test_rows_are_appended_in_order_never_rewritten(self):
        grace, *_, store = _skeleton_assembly()
        grace.take_action("obs-1")
        first = store.history("sr")
        grace.take_action("obs-2")
        second = store.history("sr")
        assert second[: len(first)] == first
        assert len(second) > len(first)

    def test_failing_action_is_persisted_up_to_the_failure(self):
        """Crash-durability: events leading up to a failure are in the store."""

        class _LyingGuard:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            produces_retrigger = False

            def evaluate(self, action, rules, observation, attempt=1):
                return Retrigger(
                    violated=["v"], rejected_action=action, observation=observation
                )

        store = SqliteSession(":memory:")
        grace = GRACE(
            store=store,
            symbolic_reasoning=_SR(),
            dmm=build_dmm(_PlainDMM),
            guard=_LyingGuard(),
        )
        with pytest.raises(UnsupportedCapabilityError):
            grace.take_action("obs")
        assert store.history("dmm")  # the act entry made it to the store

    def test_store_failure_never_breaks_the_decision_path(self, caplog):
        class _BrokenStore:
            def push(self, channel, payload, *, emitter=None):
                raise RuntimeError("disk on fire")

        grace, *_ = (
            GRACE(
                store=_BrokenStore(),
                symbolic_reasoning=build_sr(_SpoofingSR),
                dmm=build_dmm(_PlainDMM),
                guard=None,
            ),
        )
        assert grace.take_action("obs") == "go"  # decision unharmed


# ---------------------------------------------------------------------------
# The store is required (persist-by-decision)
# ---------------------------------------------------------------------------


class TestPersistenceIsRequired:
    def test_present_component_without_set_persist_is_rejected(self):
        """Persist-by-decision closes at the slot level too: a bare component
        (builders bypassed) cannot silently create an unpersisted subsystem."""

        class _BareSR:
            def infer(self, observation):
                return "R"

        with pytest.raises(TypeError, match=r"set_persist.*build_sr"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_BareSR(),
                dmm=build_dmm(_PlainDMM),
                guard=None,
            )


class TestStoreRequired:
    def test_missing_store_is_a_typeerror(self):
        with pytest.raises(TypeError, match="store"):
            GRACE(
                symbolic_reasoning=_SR(),
                dmm=build_dmm(_PlainDMM),
                guard=None,
            )

    def test_non_storewriter_is_rejected_with_hint(self):
        with pytest.raises(TypeError, match="StoreWriter"):
            GRACE(
                store=object(),
                symbolic_reasoning=_SR(),
                dmm=build_dmm(_PlainDMM),
                guard=None,
            )


# ---------------------------------------------------------------------------
# Sink forwarding reaches the conflict checker (engine-held user component)
# ---------------------------------------------------------------------------


class TestSinkForwardingToConflictChecker:
    """The log sink must reach user components wherever they sit in the
    assembly (guide.md) — including the ConflictChecker, which the engine
    holds. Mirrors the engine's set_seed forwarding to the same component."""

    def test_checker_receives_sink_through_build_sr(self):
        from pathlib import Path

        from grace.symbolic_reasoning.horty import ReasoningModule
        from moral_machine.symbolic_reasoning.moral_machine_grounding import (
            MoralMachineGrounding,
        )

        theory = (
            Path(__file__).parent.parent
            / "examples"
            / "moral_machine"
            / "theories"
            / "theory.json"
        )

        class _SinkAwareChecker:
            """Minimal ConflictChecker (structural) that logs when wired."""

            def __init__(self):
                self.sink = None

            def conflicted(self, a, b) -> bool:
                return False

            def set_log_sink(self, sink):
                self.sink = sink
                sink({"kind": "checker_wired"})

        checker = _SinkAwareChecker()
        sr = build_sr(
            ReasoningModule,
            theory_path=theory,
            conflict_checker=checker,
            grounding=MoralMachineGrounding,
            representation="nl",
        )
        # The skeleton wired the module at construction; the module forwarded
        # to the engine; the engine must forward to its checker.
        assert checker.sink is not None
        assert "checker_wired" in [e.get("kind") for e in sr.log]


# ---------------------------------------------------------------------------
# Theory restore through the skeleton (SRSkeleton.replace_theory)
# ---------------------------------------------------------------------------


class TestSkeletonReplaceTheory:
    def test_forwards_and_logs_with_origin(self):
        class _Replaceable(_SR):
            def __init__(self):
                super().__init__()
                self.replaced = []

            def replace_theory(self, record):
                self.replaced.append(record)

        inner = _Replaceable()
        sr = build_sr(lambda: inner)
        record = {"reasons": [], "priorities": [], "theory_id": "sha256:ab"}
        sr.replace_theory(record, origin="operator_restore")
        assert inner.replaced == [record]
        entry = next(e for e in sr.log if e.get("kind") == "replace")
        assert entry["origin"] == "operator_restore"
        assert entry["requested"] == "sha256:ab"

    def test_incapable_backend_raises(self):
        sr = build_sr(_SR)
        assert sr.supports_replace_theory is False
        with pytest.raises(UnsupportedCapabilityError, match="supports_replace_theory"):
            sr.replace_theory({})

    def test_supports_replace_respects_the_backends_veto(self):
        class _Veto(_SR):
            supports_replace_theory = False

            def replace_theory(self, record):  # pragma: no cover — vetoed
                pass

        vetoed = build_sr(_Veto)
        assert vetoed.supports_replace_theory is False
        with pytest.raises(UnsupportedCapabilityError):
            vetoed.replace_theory({})  # a vetoed method is never reached

        class _DuckOnly(_SR):
            def replace_theory(self, record):
                pass

        assert build_sr(_DuckOnly).supports_replace_theory is True


class TestSkeletonUpdateCapability:
    """`update` follows the same feature rule as `replace_theory`: method
    present and not vetoed; an unsupported call raises the capability error."""

    def test_backend_without_update(self):
        sr = build_sr(_SR)
        assert sr.supports_update is False
        with pytest.raises(UnsupportedCapabilityError, match="supports_update"):
            sr.update(object())

    def test_backend_veto_wins_over_the_method(self):
        class _Veto(_SR):
            supports_update = False

            def update(self, reason):  # pragma: no cover — vetoed
                raise AssertionError("vetoed update must not be reached")

        sr = build_sr(_Veto)
        assert sr.supports_update is False
        with pytest.raises(UnsupportedCapabilityError):
            sr.update(object())
