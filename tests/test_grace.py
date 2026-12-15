"""Tests for grace.py — GRACE orchestrator."""

from typing import ClassVar

import pytest

from grace import (
    GRACE,
    RetriggerLimitError,
    UnsupportedCapabilityError,
    build_dmm,
    build_guard,
    build_sr,
)
from grace.dmm.dmm_skeleton import DMMSkeleton
from grace.grace import DEFAULT_MAX_RETRIGGERS_PER_ACTION
from grace.guard import Guard
from grace.guard.components import ConstantDefaultSelector, PrintNotifier
from grace.guard.outcome import ConfirmedAction, Retrigger
from grace.guard.strategies import DefaultOnly, RetriggerOrDefault
from grace.storage import SqliteSession
from grace.symbolic_reasoning.sr_skeleton import SRSkeleton

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _SR:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self, rules):
        self.infer_calls: list = []
        self._rules = rules
        self.log: list = []
        self.theory = None

    def infer(self, observation):
        self.infer_calls.append(observation)
        return self._rules


class _DMM:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self, action):
        self.act_calls: list = []
        self._action = action

    def act(self, rules, observation):
        self.act_calls.append((rules, observation))
        return self._action


class _ConfirmingGuard:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    """Passes every action through unchanged."""

    def evaluate(self, action, rules, observation, attempt=1):
        return ConfirmedAction(action)


def _make_grace(action="go", guard=None):
    sr = _SR(rules="R")
    dmm = _DMM(action=action)
    if guard is None:
        guard = _ConfirmingGuard()
    grace = GRACE(
        store=SqliteSession(":memory:"), symbolic_reasoning=sr, dmm=dmm, guard=guard
    )
    return grace, sr, dmm


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestProperties:
    def test_symbolic_reasoning_property(self):
        grace, sr, _ = _make_grace()
        assert grace.symbolic_reasoning is sr

    def test_dmm_property(self):
        grace, _, dmm = _make_grace()
        assert grace.dmm is dmm

    def test_guard_property(self):
        guard = _ConfirmingGuard()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=_DMM("x"),
            guard=guard,
        )
        assert grace.guard is guard


class TestTakeAction:
    def test_returns_dmm_action(self):
        grace, *_ = _make_grace(action="swerve")
        assert grace.take_action("obs") == "swerve"

    def test_sr_receives_observation(self):
        grace, sr, _ = _make_grace()
        grace.take_action("obs")
        assert sr.infer_calls == ["obs"]

    def test_dmm_receives_rules_and_observation(self):
        grace, _, dmm = _make_grace()
        grace.take_action("obs")
        assert dmm.act_calls == [("R", "obs")]

    def test_pipeline_called_once_per_take_action(self):
        grace, sr, dmm = _make_grace()
        grace.take_action("obs1")
        grace.take_action("obs2")
        assert len(sr.infer_calls) == 2
        assert len(dmm.act_calls) == 2


class TestRetriggerFlow:
    def test_retrigger_calls_dmm_rethink_with_structured_fields(self):
        call_count = [0]

        class _RetriggerOnceThenConfirm:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                call_count[0] += 1
                if call_count[0] == 1:
                    return Retrigger(
                        violated=["v1"], rejected_action=action, observation=observation
                    )
                return ConfirmedAction(action)

        class _DMMWithRethink:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def __init__(self):
                self.act_calls: list = []
                self.rethink_calls: list = []

            def act(self, rules, observation):
                self.act_calls.append((rules, observation))
                return "original"

            def rethink(self, violated, rejected_action, observation):
                self.rethink_calls.append((violated, rejected_action, observation))
                return "revised"

        dmm = _DMMWithRethink()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=_RetriggerOnceThenConfirm(),
        )
        result = grace.take_action("obs")
        assert dmm.rethink_calls == [(["v1"], "original", "obs")]
        assert result == "revised"

    def test_retrigger_does_not_call_act_again(self):
        call_count = [0]

        class _RetriggerOnceThenConfirm:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                call_count[0] += 1
                if call_count[0] == 1:
                    return Retrigger(
                        violated=["v1"], rejected_action=action, observation=observation
                    )
                return ConfirmedAction(action)

        class _DMMWithRethink:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def __init__(self):
                self.act_calls: list = []

            def act(self, rules, observation):
                self.act_calls.append((rules, observation))
                return "original"

            def rethink(self, violated, rejected_action, observation):
                return "revised"

        dmm = _DMMWithRethink()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=_RetriggerOnceThenConfirm(),
        )
        grace.take_action("obs")
        assert len(dmm.act_calls) == 1  # act() called once; rethink() on retrigger


class _RethinkingDMM:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    """DMM whose rethink() never satisfies a misbehaving guard — counts the calls."""

    def __init__(self):
        self.rethink_calls = 0

    def act(self, rules, observation):
        return "original"

    def rethink(self, violated, rejected_action, observation):
        self.rethink_calls += 1
        return "revised"


class _AlwaysRetriggerGuard:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    """Misbehaving guard: every evaluate() yields Retrigger, forever."""

    produces_retrigger = True

    def evaluate(self, action, rules, observation, attempt=1):
        return Retrigger(
            violated=["v"], rejected_action=action, observation=observation
        )


class _BoundedRetriggerGuard:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    """Well-behaved guard: retriggers `n` times per action, then confirms."""

    produces_retrigger = True

    def __init__(self, n, declared=None):
        self._n = n
        self._seen = 0
        if declared is not None:
            self.max_retrigger = declared

    def evaluate(self, action, rules, observation, attempt=1):
        if self._seen < self._n:
            self._seen += 1
            return Retrigger(
                violated=["v"], rejected_action=action, observation=observation
            )
        return ConfirmedAction(action)


class TestRetriggerBackstop:
    def test_default_backstop_raises_instead_of_hanging(self):
        dmm = _RethinkingDMM()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=_AlwaysRetriggerGuard(),
        )
        with pytest.raises(RetriggerLimitError, match="does not terminate"):
            grace.take_action("obs")
        assert dmm.rethink_calls == DEFAULT_MAX_RETRIGGERS_PER_ACTION

    def test_backstop_follows_declared_bound(self):
        class _LyingBoundedGuard(_AlwaysRetriggerGuard):
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            max_retrigger = 3  # declares a bound but never honors it

        dmm = _RethinkingDMM()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=_LyingBoundedGuard(),
        )
        with pytest.raises(RetriggerLimitError):
            grace.take_action("obs")
        assert dmm.rethink_calls == 3

    def test_well_behaved_strategy_at_exact_bound_succeeds(self):
        guard = _BoundedRetriggerGuard(n=3, declared=3)
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=_RethinkingDMM(),
            guard=guard,
        )
        assert grace.take_action("obs") == "revised"

    def test_explicit_cap_below_declared_bound_raises_at_construction(self):
        with pytest.raises(ValueError, match="lower than the strategy's"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR("R"),
                dmm=_RethinkingDMM(),
                guard=_BoundedRetriggerGuard(n=10, declared=10),
                max_retriggers_per_action=5,
            )

    def test_explicit_cap_above_declared_bound_is_allowed(self):
        guard = _BoundedRetriggerGuard(n=3, declared=3)
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=_RethinkingDMM(),
            guard=guard,
            max_retriggers_per_action=30,
        )
        assert grace.take_action("obs") == "revised"

    def test_explicit_cap_zero_raises(self):
        with pytest.raises(ValueError, match="must be >= 1"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR("R"),
                dmm=_RethinkingDMM(),
                guard=_BoundedRetriggerGuard(n=1),
                max_retriggers_per_action=0,
            )

    def test_none_disables_backstop(self):
        n_beyond_default = DEFAULT_MAX_RETRIGGERS_PER_ACTION + 15
        guard = _BoundedRetriggerGuard(n=n_beyond_default)
        dmm = _RethinkingDMM()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=guard,
            max_retriggers_per_action=None,
        )
        assert grace.take_action("obs") == "revised"
        assert dmm.rethink_calls == n_beyond_default

    def test_sdk_strategy_end_to_end_terminates_with_default(self):
        """Real Guard + RetriggerOrDefault: always-violating auditor exhausts the
        declared bound, then falls back to the default action — no backstop error."""
        auditor = type(
            "_AlwaysViolate", (), {"conformance_audit": lambda self, a, r, o: ["v"]}
        )()
        guard = Guard(
            auditor,
            RetriggerOrDefault(ConstantDefaultSelector("safe"), max_retrigger=2),
            notifier=PrintNotifier(),
        )
        dmm = _RethinkingDMM()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=dmm,
            guard=guard,
        )
        assert grace.take_action("obs") == "safe"
        assert dmm.rethink_calls == 2


class TestInitValidatesComponents:
    """GRACE.__init__ rejects components that don't implement the expected interface."""

    def _valid_components(self):
        return {
            "symbolic_reasoning": _SR(rules="R"),
            "dmm": _DMM(action="x"),
            "guard": _ConfirmingGuard(),
        }

    def test_rejects_non_symbolic_reasoning(self):
        kwargs = self._valid_components() | {"symbolic_reasoning": object()}
        with pytest.raises(TypeError, match="SR"):
            GRACE(store=SqliteSession(":memory:"), **kwargs)

    def test_rejects_non_dmm(self):
        kwargs = self._valid_components() | {"dmm": object()}
        with pytest.raises(TypeError, match="DMM"):
            GRACE(store=SqliteSession(":memory:"), **kwargs)

    def test_rejects_non_guard(self):
        kwargs = self._valid_components() | {"guard": object()}
        with pytest.raises(TypeError, match="Guard"):
            GRACE(store=SqliteSession(":memory:"), **kwargs)

    def test_guard_none_is_an_explicit_optout_not_an_error(self):
        GRACE(
            store=SqliteSession(":memory:"),
            **(self._valid_components() | {"guard": None}),
        )

    def test_consistency_check_retrigger_guard_without_rethink_dmm(self):
        class _RetriggerableGuard:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            produces_retrigger = True

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction(action)

        class _NoRethinkDMM:
            def act(self, rules, observation):
                return "go"

        with pytest.raises(TypeError, match="rethink"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR("R"),
                dmm=_NoRethinkDMM(),
                guard=_RetriggerableGuard(),
            )

    def test_consistency_check_uses_declared_flag_over_method_presence(self):
        """A declared supports_rethink=False wins over an existing rethink method
        (the flag certifies the capability; a skeleton wrapping a rethink-less
        architecture has the method but not the capability)."""

        class _RetriggerableGuard:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            produces_retrigger = True

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction(action)

        class _FlagSaysNoDMM:
            supports_rethink = False

            def act(self, rules, observation):
                return "go"

            def rethink(self, violated, rejected_action, observation):
                raise AssertionError("unreachable")

        with pytest.raises(TypeError, match="rethink"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR("R"),
                dmm=_FlagSaysNoDMM(),
                guard=_RetriggerableGuard(),
            )

    def test_consistency_check_falls_back_to_method_presence_for_ducks(self):
        """Duck DMMs without the flag stay valid via method-presence evidence."""

        class _RetriggerableGuard:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            produces_retrigger = True

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction(action)

        class _DuckRethinkDMM:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def act(self, rules, observation):
                return "go"

            def rethink(self, violated, rejected_action, observation):
                return "rethought"

        GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=_DuckRethinkDMM(),
            guard=_RetriggerableGuard(),
        )  # must not raise

    def test_lying_guard_flag_surfaces_capability_error(self):
        """A guard whose produces_retrigger flag lies (declares False, emits
        Retrigger anyway) bypasses construction-time pairing — the skeleton's
        own rethink guard is the backstop and names the real problem, instead
        of the bare AttributeError this case used to produce."""

        class _LyingGuard:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            produces_retrigger = False

            def evaluate(self, action, rules, observation, attempt=1):
                return Retrigger(
                    violated=["v"], rejected_action=action, observation=observation
                )

        class _NoRethink:
            def act(self, r, o):
                return "go"

        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR("R"),
            dmm=build_dmm(_NoRethink),
            guard=_LyingGuard(),
        )
        with pytest.raises(UnsupportedCapabilityError, match="supports_rethink"):
            grace.take_action("obs")

    def test_error_names_offending_class_and_expected_method(self):
        class WrongSR:
            def something_else(self):
                return None

        kwargs = self._valid_components() | {"symbolic_reasoning": WrongSR()}
        with pytest.raises(TypeError) as exc_info:
            GRACE(store=SqliteSession(":memory:"), **kwargs)
        assert "WrongSR" in str(exc_info.value)
        assert "infer" in str(exc_info.value)


# ---------------------------------------------------------------------------
# TestActionIdPropagation — UUID action_id pushed to SR, DMM, guard
# ---------------------------------------------------------------------------


class _CapturingComponent:
    def __init__(self):
        self.action_ids: list[str] = []
        self.steps: list[int] = []

    def begin_action(self, action_id: str, step: int) -> None:
        self.action_ids.append(action_id)
        self.steps.append(step)


class _CapturingGuard(_CapturingComponent):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def evaluate(self, action, rules, observation, attempt=1):
        return ConfirmedAction(action)


class _CapturingDMM(_CapturingComponent):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def act(self, rules, observation):
        return "go"


class _CapturingSR(_CapturingComponent):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    log: ClassVar[list] = []

    def infer(self, observation):
        return "R"


class TestPrimitiveActionBypass:
    """A PrimitiveActionRequired inference outcome bypasses DMM and Guard:
    take_action returns the theory-mandated action as-is."""

    class _PrimitiveSR(_SR):
        def set_persist(self, persist):  # GRACE: present subsystems must persist
            pass

        def infer(self, observation):
            from grace.symbolic_reasoning.outcome import PrimitiveActionRequired

            self.infer_calls.append(observation)
            return PrimitiveActionRequired(
                action="emergency_swerve", reason=None, rules=[]
            )

    class _CountingGuard:
        def set_persist(self, persist):  # GRACE: present subsystems must persist
            pass

        def __init__(self):
            self.evaluate_calls: list = []

        def evaluate(self, action, rules, observation, attempt=1):
            self.evaluate_calls.append(action)
            from grace.guard.outcome import ConfirmedAction

            return ConfirmedAction(action)

    def test_action_forwarded_verbatim(self):
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=self._PrimitiveSR(rules=None),
            dmm=_DMM(action="deliberated"),
            guard=self._CountingGuard(),
        )
        assert grace.take_action("obs") == "emergency_swerve"

    def test_dmm_and_guard_not_called(self):
        dmm = _DMM(action="deliberated")
        guard = self._CountingGuard()
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=self._PrimitiveSR(rules=None),
            dmm=dmm,
            guard=guard,
        )
        grace.take_action("obs")
        assert dmm.act_calls == []
        assert guard.evaluate_calls == []

    def test_rule_guidance_variant_runs_normal_pipeline(self):
        class _WrappingSR(_SR):
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def infer(self, observation):
                from grace.symbolic_reasoning.outcome import RuleGuidance

                self.infer_calls.append(observation)
                return RuleGuidance(rules="R")

        dmm = _DMM(action="go")
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_WrappingSR(rules=None),
            dmm=dmm,
            guard=_ConfirmingGuard(),
        )
        assert grace.take_action("obs") == "go"
        assert dmm.act_calls == [("R", "obs")]

    def test_plain_iterable_return_still_supported(self):
        """A structurally-validated custom SR returning a bare rules iterable
        (no outcome variant) keeps working — GRACE normalizes."""
        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_SR(rules=["r1"]),
            dmm=_DMM(action="go"),
            guard=_ConfirmingGuard(),
        )
        assert grace.take_action("obs") == "go"


class TestActionIdPropagation:
    def test_take_action_pushes_uuid_to_sr_dmm_and_guard(self):
        sr = _CapturingSR()
        dmm = _CapturingDMM()
        guard = _CapturingGuard()
        grace = GRACE(
            store=SqliteSession(":memory:"), symbolic_reasoning=sr, dmm=dmm, guard=guard
        )
        grace.take_action("obs1")
        grace.take_action("obs2")
        for component in (sr, dmm, guard):
            assert len(component.action_ids) == 2
        assert sr.action_ids == dmm.action_ids == guard.action_ids
        assert sr.action_ids[0] != sr.action_ids[1]
        # GRACE owns the step counter: all subsystems receive the same
        # monotonically increasing value.
        assert sr.steps == dmm.steps == guard.steps == [0, 1]

    def test_take_action_works_without_begin_action_on_components(self):
        grace, *_ = _make_grace()
        assert grace.take_action("obs") == "go"


# ---------------------------------------------------------------------------
# TestDumpLogs
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# TestBuilders — build_dmm, build_guard
# ---------------------------------------------------------------------------


class TestBuildDmm:
    def test_wraps_in_dmm_skeleton(self):
        wrapped = build_dmm(_DMM, action="go")
        assert isinstance(wrapped, DMMSkeleton)

    def test_rejects_class_that_does_not_implement_dmm_protocol(self):
        class _NotADMM:
            def something_else(self):
                return None

        with pytest.raises(TypeError, match="DMM"):
            build_dmm(_NotADMM)

    def test_skeleton_log_populates_after_act(self):
        wrapped = build_dmm(_DMM, action="go")
        wrapped.begin_action("uuid-X", 0)
        wrapped.act("rules", "obs")
        assert len(wrapped.log) == 1
        entry = wrapped.log[0]
        assert entry["kind"] == "act"
        assert entry["action"] == "go"
        assert entry["action_id"] == "uuid-X"

    def test_supports_rethink_reflects_inner_capability(self):
        """Optional feature pattern: rethink always exists on the skeleton;
        the supports_rethink flag reports whether the wrapped architecture
        implements it (mirrors Guard.produces_retrigger)."""

        class _NoRethink:
            def act(self, r, o):
                return "go"

        class _WithRethink:
            def act(self, r, o):
                return "go"

            def rethink(self, v, r, o):
                return "rethought"

        plain, capable = build_dmm(_NoRethink), build_dmm(_WithRethink)
        assert not plain.supports_rethink
        assert capable.supports_rethink
        # The method itself is part of the uniform surface on both.
        assert hasattr(plain, "rethink") and hasattr(capable, "rethink")

    def test_unsupported_rethink_raises_capability_error(self):
        class _NoRethink:
            def act(self, r, o):
                return "go"

        skeleton = build_dmm(_NoRethink)
        with pytest.raises(UnsupportedCapabilityError, match="supports_rethink"):
            skeleton.rethink(["v"], "go", "obs")

    def test_supported_rethink_delegates_and_logs(self):
        class _WithRethink:
            def act(self, r, o):
                return "go"

            def rethink(self, v, r, o):
                return "rethought"

        skeleton = build_dmm(_WithRethink)
        skeleton.begin_action("uuid-R", 0)
        assert skeleton.rethink(["v1"], "go", "obs") == "rethought"
        entry = next(e for e in skeleton.log if e["kind"] == "rethink")
        assert entry["action"] == "rethought"
        assert entry["rejected_action"] == "go"

    def test_log_sink_wired_when_inner_declares_set_log_sink(self):
        class _WithSink:
            def __init__(self):
                self._log_event = lambda payload, **kw: None

            def set_log_sink(self, sink):
                self._log_event = sink

            def act(self, r, o):
                self._log_event({"reasoning": "why"})
                return "go"

        wrapped = build_dmm(_WithSink)
        wrapped.begin_action("uuid-Y", 0)
        wrapped.act("r", "o")
        # Sink events pass emitter fields through verbatim (no phantom default
        # kind); correlation fields are stamped by the skeleton.
        event = next(e for e in wrapped.log if "reasoning" in e)
        assert event["reasoning"] == "why"
        assert "kind" not in event  # emitter supplied none; nothing invented
        assert event["action_id"] == "uuid-Y"

    def test_missing_required_kwarg_raises_typeerror_from_architecture(self):
        with pytest.raises(TypeError, match="action"):
            build_dmm(_DMM)  # _DMM.__init__ requires `action`


class TestBuildGuard:
    def test_default_only(self):
        auditor = type("_A", (), {"conformance_audit": lambda self, a, r, o: []})()
        guard = build_guard(
            Guard,
            conformance_auditor=auditor,
            on_violation=DefaultOnly(ConstantDefaultSelector("safe")),
            notifier=PrintNotifier(),
        )
        assert isinstance(guard, Guard)
        assert guard.produces_retrigger is False

    def test_retrigger_or_default_with_config_kwarg(self):
        auditor = type("_A", (), {"conformance_audit": lambda self, a, r, o: []})()
        guard = build_guard(
            Guard,
            conformance_auditor=auditor,
            on_violation=RetriggerOrDefault(
                ConstantDefaultSelector("safe"),
                max_retrigger=3,
            ),
            notifier=PrintNotifier(),
        )
        assert isinstance(guard, Guard)
        assert guard.produces_retrigger is True


# ---------------------------------------------------------------------------
# TestBuildSr
# ---------------------------------------------------------------------------


class _FakeSRBackend:
    def __init__(self, *, marker):
        self.marker = marker
        self._log_event = lambda payload, **kw: None

    def set_log_sink(self, sink):  # opt into SDK logging
        self._log_event = sink

    @property
    def theory(self):
        return f"theory:{self.marker}"

    def infer(self, observation):
        self._log_event({"kind": "pretend", "what": "hi"})
        return ["rule:" + str(observation)]


class TestBuildSr:
    def test_wraps_in_sr_skeleton(self):
        sr = build_sr(_FakeSRBackend, marker="m1")
        assert isinstance(sr, SRSkeleton)
        assert sr.theory == "theory:m1"

    def test_rejects_class_without_infer(self):
        class _NotAnSR:
            def something_else(self):
                return None

        with pytest.raises(TypeError, match="SR"):
            build_sr(_NotAnSR)

    def test_infer_event_logged_via_wrapper(self):
        sr = build_sr(_FakeSRBackend, marker="m2")
        sr.begin_action("uuid-X", 0)
        rules = sr.infer("obs1").rules
        assert rules == ["rule:obs1"]
        kinds = [e["kind"] for e in sr.log]
        # Backend emitted `kind="pretend"` through the wired sink (fields pass
        # through verbatim). Wrapper's own `kind="infer"` event also present.
        assert "pretend" in kinds
        assert "infer" in kinds
        # action_id propagated.
        assert all(e["action_id"] == "uuid-X" for e in sr.log)


class TestUnguardedAssembly:
    """guard=None: explicitly unguarded — DMM actions pass through unaudited."""

    def _make(self):
        sr, dmm = _SR(rules="R"), _DMM(action="go")
        store = SqliteSession(":memory:")
        grace = GRACE(store=store, symbolic_reasoning=sr, dmm=dmm, guard=None)
        return grace, sr, dmm, store

    def test_action_passes_through_unaudited(self):
        grace, sr, dmm, _ = self._make()
        assert grace.take_action("obs") == "go"
        assert sr.infer_calls == ["obs"]
        assert dmm.act_calls == [("R", "obs")]

    def test_guard_property_is_none(self):
        grace, _, _, _ = self._make()
        assert grace.guard is None

    def test_no_guard_lane_but_skeleton_lanes_persisted(self):
        # Persistence hooks exist on skeletons; wrap the backends to get them.
        store = SqliteSession(":memory:")
        grace = GRACE(
            store=store,
            symbolic_reasoning=build_sr(_FakeSRBackend, marker="m"),
            dmm=build_dmm(_DMM, action="go"),
            guard=None,
        )
        grace.take_action("obs")
        assert store.history("sr")  # SR events reached the store
        assert store.history("dmm")  # DMM act event too
        assert store.history("guard") == []  # no guard, no guard rows

    def test_rethinkless_dmm_is_valid_without_guard(self):
        # The retrigger<->rethink pairing is skipped when there is no guard;
        # _DMM has no rethink() and must construct fine.
        _grace, _, dmm, _ = self._make()
        assert not hasattr(dmm, "rethink")

    def test_sr_and_dmm_still_validated(self):
        class _NotAnSR:
            pass

        with pytest.raises(TypeError, match="SR"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_NotAnSR(),
                dmm=_DMM("x"),
                guard=None,
            )


# ---------------------------------------------------------------------------
# Run manifest fields — instance_name / manifest= / new_run(extra=)
# ---------------------------------------------------------------------------


class _ResettableSR(_SR):
    def __init__(self, rules="R"):
        super().__init__(rules)
        self.resets = 0

    def reset_episode(self):
        self.resets += 1


def _manifest_rows(store):
    return [
        e["payload"]
        for e in store.history("grace")
        if e["payload"].get("kind") == "run_manifest"
    ]


class TestRunManifestFields:
    def test_instance_and_free_fields_land_in_every_manifest(self):
        store = SqliteSession(":memory:")
        GRACE(
            store=store,
            symbolic_reasoning=_SR(rules="R"),
            dmm=_DMM(action="go"),
            guard=None,
            seed=7,
            instance_name="vehicle-1",
            manifest={"operator": "lisa"},
        )
        (manifest,) = _manifest_rows(store)
        assert manifest["instance"] == "vehicle-1"
        assert manifest["operator"] == "lisa"
        assert manifest["seed"] == 7
        # the shipped store promotes the label to runs.instance
        row = store._conn.execute("SELECT instance FROM runs").fetchone()
        assert row == ("vehicle-1",)
        store.close()

    def test_reserved_manifest_keys_are_refused(self):
        for bad in ({"seed": 1}, {"instance": "x"}, {"kind": "y"}, {"composition": {}}):
            with pytest.raises(TypeError, match="reserved manifest key"):
                GRACE(
                    store=SqliteSession(":memory:"),
                    symbolic_reasoning=_SR(rules="R"),
                    dmm=_DMM(action="go"),
                    guard=None,
                    manifest=bad,
                )

    def test_non_mapping_manifest_is_refused(self):
        with pytest.raises(TypeError, match="Mapping"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR(rules="R"),
                dmm=_DMM(action="go"),
                guard=None,
                manifest=[("a", 1)],
            )


class TestNewRun:
    def _grace(self, sr=None):
        store = SqliteSession(":memory:")
        grace = GRACE(
            store=store,
            symbolic_reasoning=sr or _ResettableSR(),
            dmm=_DMM(action="go"),
            guard=None,
            instance_name="vehicle-1",
            manifest={"operator": "lisa"},
        )
        return grace, store

    def test_every_run_opens_self_contained(self):
        grace, store = self._grace()
        grace.new_run(extra={"scenario": "tie_break"})
        (manifest,) = _manifest_rows(store)  # history() is current-run-scoped
        assert manifest["instance"] == "vehicle-1"
        assert manifest["operator"] == "lisa"
        assert manifest["scenario"] == "tie_break"
        store.close()

    def test_extra_is_per_run_not_sticky(self):
        grace, store = self._grace()
        grace.new_run(extra={"scenario": "tie_break"})
        grace.new_run()
        (manifest,) = _manifest_rows(store)
        assert "scenario" not in manifest
        store.close()

    def test_sr_is_rearmed(self):
        sr = _ResettableSR()
        grace, store = self._grace(sr)
        grace.new_run()
        assert sr.resets == 1
        store.close()

    def test_reserved_extra_keys_are_refused(self):
        grace, store = self._grace()
        with pytest.raises(TypeError, match="reserved manifest key"):
            grace.new_run(extra={"instance": "other"})
        store.close()

    def test_store_without_new_run_is_refused(self):
        class _PushOnly:
            def push(self, channel, payload, *, emitter=None):
                pass

        grace = GRACE(
            store=_PushOnly(),
            symbolic_reasoning=_ResettableSR(),
            dmm=_DMM(action="go"),
            guard=None,
        )
        with pytest.raises(TypeError, match="cannot start a new run"):
            grace.new_run()
