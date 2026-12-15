"""Tests for the Guard module — Protocols, strategies, Guard, and GRACE integration."""

from typing import ClassVar

import pytest

from grace import GRACE
from grace.guard import (
    Guard,
    ViolationStrategy,
)
from grace.guard.components import CLIConformanceAuditor, PrintNotifier
from grace.guard.outcome import (
    ConfirmedAction,
    DefaultAction,
    HumanSelectedAction,
    Retrigger,
)
from grace.guard.strategies import (
    DefaultOnly,
    RetriggerOrDefault,
    RetriggerOrHuman,
)
from grace.storage import SqliteSession

# ---------------------------------------------------------------------------
# Fakes shared across test classes
# ---------------------------------------------------------------------------


class _FakeAuditor:
    """Configurable auditor: returns `violations` on each call (last value is repeated)."""

    def __init__(self, violations_sequence):
        self._sequence = list(violations_sequence)
        self._idx = 0
        self.calls: list = []

    def conformance_audit(self, action, rules, obs):
        self.calls.append((action, rules, obs))
        result = self._sequence[min(self._idx, len(self._sequence) - 1)]
        self._idx += 1
        return result


class _FakeSelector:
    def __init__(self, default="safe"):
        self.calls: list = []
        self._default = default

    def select_default(self, action, violated_rules, obs):
        self.calls.append((action, violated_rules, obs))
        return self._default


class _FakeNotifier:
    def __init__(self):
        self.calls: list = []

    def notify(self, action, violated_rules, obs):
        self.calls.append((action, violated_rules, obs))


class _FakeHandoff:
    def __init__(self, choice="human_choice"):
        self.calls: list = []
        self._choice = choice

    def decide(self, action, violated_rules, obs):
        self.calls.append((action, violated_rules, obs))
        return self._choice


# GRACE pipeline fakes
class _SR:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self):
        self.log: list = []
        self.theory = None

    def infer(self, observation):
        return "R"


class _FakeDMM:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self, action="dmm_action"):
        self.act_calls: list = []
        self.rethink_calls: list = []
        self._action = action

    def act(self, rules, observation):
        self.act_calls.append((rules, observation))
        return self._action

    def rethink(self, violated, rejected_action, observation):
        self.rethink_calls.append((violated, rejected_action, observation))
        return f"rethought_{self._action}"

    @property
    def log(self):
        return []


class _ConfirmingGuard:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    """Always returns ConfirmedAction — used for GRACE pipeline tests that don't test guard."""

    def evaluate(self, action, rules, observation, attempt=1):
        return ConfirmedAction(action)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _guard(auditor, on_violation, notifier=None):
    return Guard(auditor, on_violation, notifier=notifier or _FakeNotifier())


# ---------------------------------------------------------------------------
# Strategy: DefaultOnly
# ---------------------------------------------------------------------------


class TestStrategyDefaultOnly:
    def test_produces_retrigger_is_false(self):
        assert DefaultOnly.produces_retrigger is False

    def test_satisfies_violation_strategy_protocol(self):
        assert isinstance(DefaultOnly(_FakeSelector()), ViolationStrategy)

    def test_on_violation_returns_default_action(self):
        selector = _FakeSelector(default="safe")
        strategy = DefaultOnly(selector)
        result = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        assert result == DefaultAction("safe")
        assert selector.calls == [("go", ["v1"], "obs")]

    def test_rejects_non_selector(self):
        with pytest.raises(TypeError, match="DefaultActionSelector"):
            DefaultOnly(object())


# ---------------------------------------------------------------------------
# Strategy: RetriggerOrDefault
# ---------------------------------------------------------------------------


class TestStrategyRetriggerOrDefault:
    def test_produces_retrigger_is_true(self):
        assert RetriggerOrDefault.produces_retrigger is True

    def test_satisfies_violation_strategy_protocol(self):
        assert isinstance(RetriggerOrDefault(_FakeSelector()), ViolationStrategy)

    def test_first_attempt_returns_retrigger(self):
        strategy = RetriggerOrDefault(_FakeSelector())
        result = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        assert result == Retrigger(
            violated=["v1"], rejected_action="go", observation="obs"
        )

    def test_attempt_past_bound_returns_default(self):
        selector = _FakeSelector(default="safe")
        strategy = RetriggerOrDefault(selector, max_retrigger=1)
        result = strategy.on_violation("rethought", "R", "obs", ["v1"], 2)
        assert result == DefaultAction("safe")

    def test_stateless_same_attempt_gives_same_outcome(self):
        """No hidden counter: the decision depends only on the passed attempt."""
        strategy = RetriggerOrDefault(_FakeSelector(), max_retrigger=1)
        first = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        second = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        assert first == second
        assert isinstance(second, Retrigger)

    def test_rejects_non_selector(self):
        with pytest.raises(TypeError, match="DefaultActionSelector"):
            RetriggerOrDefault(object())


# ---------------------------------------------------------------------------
# Strategy: RetriggerOrHuman
# ---------------------------------------------------------------------------


class TestStrategyRetriggerOrHuman:
    def test_produces_retrigger_is_true(self):
        assert RetriggerOrHuman.produces_retrigger is True

    def test_satisfies_violation_strategy_protocol(self):
        assert isinstance(RetriggerOrHuman(_FakeHandoff()), ViolationStrategy)

    def test_first_attempt_returns_retrigger(self):
        strategy = RetriggerOrHuman(_FakeHandoff())
        result = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        assert result == Retrigger(
            violated=["v1"], rejected_action="go", observation="obs"
        )

    def test_attempt_past_bound_returns_human_selected(self):
        handoff = _FakeHandoff(choice="pick")
        strategy = RetriggerOrHuman(handoff, max_retrigger=1)
        result = strategy.on_violation("rethought", "R", "obs", ["v1"], 2)
        assert result == HumanSelectedAction("pick")
        assert len(handoff.calls) == 1

    def test_stateless_same_attempt_gives_same_outcome(self):
        strategy = RetriggerOrHuman(_FakeHandoff(), max_retrigger=1)
        first = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        second = strategy.on_violation("go", "R", "obs", ["v1"], 1)
        assert first == second
        assert isinstance(second, Retrigger)

    def test_rejects_non_handoff(self):
        with pytest.raises(TypeError, match="HumanHandoff"):
            RetriggerOrHuman(object())


# ---------------------------------------------------------------------------
# Retrigger bound — validation on construction, declared via `max_retrigger`
# ---------------------------------------------------------------------------


class TestRetriggerBound:
    def test_retrigger_or_default_rejects_zero(self):
        with pytest.raises(ValueError, match="max_retrigger must be >= 1"):
            RetriggerOrDefault(_FakeSelector(), max_retrigger=0)

    def test_retrigger_or_default_rejects_negative(self):
        with pytest.raises(ValueError, match="max_retrigger must be >= 1"):
            RetriggerOrDefault(_FakeSelector(), max_retrigger=-1)

    def test_retrigger_or_human_rejects_zero(self):
        with pytest.raises(ValueError, match="max_retrigger must be >= 1"):
            RetriggerOrHuman(_FakeHandoff(), max_retrigger=0)

    def test_strategies_expose_declared_bound(self):
        assert RetriggerOrDefault(_FakeSelector(), max_retrigger=4).max_retrigger == 4
        assert RetriggerOrHuman(_FakeHandoff(), max_retrigger=2).max_retrigger == 2

    def test_guard_forwards_max_retrigger(self):
        guard = _guard(
            _FakeAuditor([[]]),
            RetriggerOrDefault(_FakeSelector(), max_retrigger=7),
        )
        assert guard.max_retrigger == 7

    def test_guard_max_retrigger_is_none_for_non_retrigger_strategy(self):
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        assert guard.max_retrigger is None


# ---------------------------------------------------------------------------
# Guard — audit / notify / delegate flow + structural validation
# ---------------------------------------------------------------------------


class TestGuard:
    def test_conforms_returns_confirmed_action(self):
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        assert guard.evaluate("go", "R", "obs") == ConfirmedAction("go")

    def test_violation_delegates_to_strategy(self):
        # DefaultOnly strategy → guard returns whatever the strategy returns.
        selector = _FakeSelector(default="safe")
        guard = _guard(_FakeAuditor([["v1"]]), DefaultOnly(selector))
        result = guard.evaluate("go", "R", "obs")
        assert result == DefaultAction("safe")
        assert selector.calls == [("go", ["v1"], "obs")]

    def test_notifier_called_on_violation(self):
        notifier = _FakeNotifier()
        guard = _guard(
            _FakeAuditor([["v1"]]), DefaultOnly(_FakeSelector()), notifier=notifier
        )
        guard.evaluate("go", "R", "obs")
        assert notifier.calls == [("go", ["v1"], "obs")]

    def test_notifier_not_called_when_conforms(self):
        notifier = _FakeNotifier()
        guard = _guard(
            _FakeAuditor([[]]), DefaultOnly(_FakeSelector()), notifier=notifier
        )
        guard.evaluate("go", "R", "obs")
        assert notifier.calls == []

    def test_produces_retrigger_forwards_from_strategy_false(self):
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        assert guard.produces_retrigger is False

    def test_produces_retrigger_forwards_from_strategy_true(self):
        guard = _guard(_FakeAuditor([[]]), RetriggerOrDefault(_FakeSelector()))
        assert guard.produces_retrigger is True

    def test_begin_action_resets_stateful_strategy(self):
        strategy = RetriggerOrDefault(_FakeSelector(), max_retrigger=1)
        guard = _guard(_FakeAuditor([["v1"], ["v1"], ["v1"]]), strategy)
        guard.begin_action("a1", 0)
        guard.evaluate("go", "R", "obs")  # Retrigger
        guard.evaluate("rethought", "R", "obs")  # DefaultAction (exhausted)
        guard.begin_action("a2", 1)
        # Counter reset → another Retrigger is possible.
        assert isinstance(guard.evaluate("go2", "R", "obs"), Retrigger)

    def test_begin_action_skips_reset_for_stateless_strategy(self):
        # DefaultOnly has no reset(); Guard must duck-type and not crash.
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        guard.begin_action("a1", 0)  # would crash if Guard called a missing reset()
        assert guard._action_id == "a1"

    def test_rejects_non_auditor(self):
        with pytest.raises(TypeError, match="ConformanceAuditor"):
            Guard(object(), DefaultOnly(_FakeSelector()), notifier=_FakeNotifier())

    def test_rejects_non_strategy(self):
        with pytest.raises(TypeError, match="ViolationStrategy"):
            Guard(_FakeAuditor([[]]), object(), notifier=_FakeNotifier())

    def test_rejects_non_notifier(self):
        with pytest.raises(TypeError, match="HumanNotifier"):
            Guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()), notifier=object())


# ---------------------------------------------------------------------------
# GRACE integration
# ---------------------------------------------------------------------------


def _make_grace(guard, dmm=None):
    if dmm is None:
        dmm = _FakeDMM()
    return GRACE(
        store=SqliteSession(":memory:"), symbolic_reasoning=_SR(), dmm=dmm, guard=guard
    )


class TestGRACEGuardIntegration:
    def test_confirmed_action_returned_directly(self):
        class _AlwaysConfirm:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction("confirmed_" + action)

        grace = _make_grace(_AlwaysConfirm())
        assert grace.take_action("obs") == "confirmed_dmm_action"

    def test_default_action_returned(self):
        class _AlwaysDefault:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                return DefaultAction("fallback")

        grace = _make_grace(_AlwaysDefault())
        assert grace.take_action("obs") == "fallback"

    def test_human_selected_action_returned(self):
        class _AlwaysHuman:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                return HumanSelectedAction("human_pick")

        grace = _make_grace(_AlwaysHuman())
        assert grace.take_action("obs") == "human_pick"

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

        dmm = _FakeDMM()
        grace = _make_grace(_RetriggerOnceThenConfirm(), dmm=dmm)
        result = grace.take_action("obs")
        assert len(dmm.rethink_calls) == 1
        violated, rejected, retr_obs = dmm.rethink_calls[0]
        assert violated == ["v1"]
        assert rejected == "dmm_action"
        assert retr_obs == "obs"
        assert result == "rethought_dmm_action"
        assert call_count[0] == 2

    def test_consistency_check_retrigger_guard_without_rethink_dmm(self):
        class _RetriggerableGuard:
            produces_retrigger = True

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction(action)

        class _NoRethinkDMM:
            def act(self, rules, observation):
                return "go"

            log: ClassVar[list] = []

        with pytest.raises(TypeError, match="rethink"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR(),
                dmm=_NoRethinkDMM(),
                guard=_RetriggerableGuard(),
            )

    def test_guard_property_returns_guard(self):
        guard = _ConfirmingGuard()
        grace = _make_grace(guard)
        assert grace.guard is guard

    def test_rejects_non_guard(self):
        with pytest.raises(TypeError, match="Guard"):
            GRACE(
                store=SqliteSession(":memory:"),
                symbolic_reasoning=_SR(),
                dmm=_FakeDMM(),
                guard=object(),
            )


# ---------------------------------------------------------------------------
# Guard logging — structured event log on self.log
# ---------------------------------------------------------------------------


class TestGuardLogging:
    def test_confirmed_event_logged(self):
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        guard.evaluate("go", "R", "obs")
        assert len(guard.log) == 1
        entry = guard.log[-1]
        assert entry["kind"] == "confirmed"
        assert entry["action"] == "go"
        # The observation is NOT embedded — it lives on the `observations`
        # lane (GRACE's record), joinable via action_id.
        assert "obs" not in entry
        assert "attempt" in entry
        assert "action_id" in entry

    def test_violation_and_outcome_events_logged(self):
        violations = ["v1"]
        guard = _guard(
            _FakeAuditor([violations]), DefaultOnly(_FakeSelector(default="safe"))
        )
        guard.evaluate("go", "R", "obs")
        kinds = [e["kind"] for e in guard.log]
        assert kinds == ["violation", "outcome"]
        viol_entry, outcome_entry = guard.log
        assert viol_entry["action"] == "go"
        assert viol_entry["violated"] == ["v1"]
        assert outcome_entry["outcome"] == "default"
        assert outcome_entry["action"] == "safe"

    def test_retrigger_outcome_logged(self):
        guard = _guard(_FakeAuditor([["v1"]]), RetriggerOrDefault(_FakeSelector()))
        guard.evaluate("go", "R", "obs")
        outcome = guard.log[-1]
        assert outcome["kind"] == "outcome"
        assert outcome["outcome"] == "retrigger"
        assert outcome["action"] == "go"

    def test_human_selected_outcome_logged(self):
        guard = _guard(
            _FakeAuditor([["v1"], ["v1"]]),
            RetriggerOrHuman(_FakeHandoff(choice="pick"), max_retrigger=1),
        )
        guard.evaluate("go", "R", "obs", attempt=1)
        guard.evaluate("rethought", "R", "obs", attempt=2)
        last = guard.log[-1]
        assert last["kind"] == "outcome"
        assert last["outcome"] == "human_selected"
        assert last["action"] == "pick"

    def test_begin_action_sets_action_id(self):
        guard = _guard(_FakeAuditor([[], []]), DefaultOnly(_FakeSelector()))
        guard.begin_action("uuid-A", 0)
        guard.evaluate("go", "R", "obs")
        assert guard.log[0]["action_id"] == "uuid-A"

        guard.begin_action("uuid-B", 1)
        guard.evaluate("go2", "R", "obs")
        assert guard.log[-1]["action_id"] == "uuid-B"

    def test_events_stamped_with_passed_attempt(self):
        """The guard stamps whatever attempt the loop owner passes — it does not
        count on its own. Without an explicit attempt, events default to 1."""
        guard = _guard(_FakeAuditor([[], [], []]), DefaultOnly(_FakeSelector()))
        guard.begin_action("uuid-A", 0)
        guard.evaluate("go", "R", "obs", attempt=1)
        guard.evaluate("go2", "R", "obs", attempt=2)
        guard.evaluate("go3", "R", "obs")  # standalone call, defaults to 1
        assert [e["attempt"] for e in guard.log] == [1, 2, 1]

    def test_classification_and_outcome_share_attempt_number(self):
        """Auditor push-DI event and the guard's own event from the same
        evaluate() share the same attempt number (one increment per evaluate)."""
        auditor = _DiagnosticAuditor([])
        guard = _guard(auditor, DefaultOnly(_FakeSelector()))
        guard.begin_action("uuid-A", 0)
        guard.evaluate("go", "R", "obs")
        classification = next(e for e in guard.log if e["kind"] == "classification")
        confirmed = next(e for e in guard.log if e["kind"] == "confirmed")
        assert classification["attempt"] == 1
        assert confirmed["attempt"] == 1

    def test_events_from_one_evaluate_share_attempt(self):
        """All events emitted within one evaluate() carry that call's attempt.
        Events from evaluate(attempt=1) stamp 1; from evaluate(attempt=2) stamp 2."""
        guard = _guard(
            _FakeAuditor([["v1"], []]),
            RetriggerOrDefault(_FakeSelector(), max_retrigger=1),
        )
        guard.begin_action("uuid-A", 0)
        guard.evaluate("go", "R", "obs", attempt=1)  # violation + outcome
        guard.evaluate("rethought", "R", "obs", attempt=2)  # confirmed
        attempts = [e["attempt"] for e in guard.log]
        assert attempts.count(1) == 2  # violation + retrigger outcome
        assert attempts.count(2) == 1  # confirmed


# ---------------------------------------------------------------------------
# Log-sink wiring — components opt in by declaring `set_log_sink`
# ---------------------------------------------------------------------------


class _DiagnosticAuditor:
    """Opts into SDK logging: declares `set_log_sink`, wired by Guard.__init__."""

    def __init__(self, violations):
        self._violations = violations
        self._log_event = lambda payload, **kw: None

    def set_log_sink(self, sink):
        self._log_event = sink

    def conformance_audit(self, action, rules, obs):
        self._log_event({"kind": "classification", "note": "hello"})
        return self._violations


class TestLogSinkWiring:
    def test_auditor_events_land_in_guard_log(self):
        auditor = _DiagnosticAuditor([])
        guard = _guard(auditor, DefaultOnly(_FakeSelector()))
        guard.evaluate("go", "R", "obs")
        kinds = [e["kind"] for e in guard.log]
        assert "classification" in kinds
        classification = next(e for e in guard.log if e["kind"] == "classification")
        assert classification["note"] == "hello"
        assert "action_id" in classification
        assert "attempt" in classification

    def test_auditor_without_set_log_sink_does_not_crash(self):
        guard = _guard(_FakeAuditor([[]]), DefaultOnly(_FakeSelector()))
        guard.evaluate("go", "R", "obs")
        assert guard.log[-1]["kind"] == "confirmed"


# ---------------------------------------------------------------------------
# PrintNotifier — drops .log attribute
# ---------------------------------------------------------------------------


class TestPrintNotifier:
    def test_no_log_attribute(self):
        assert not hasattr(PrintNotifier(), "log")


class TestCLIConformanceAuditor:
    """Human-in-the-loop audit: stdin is faked; rules use ordered collections
    so the printed numbering is deterministic."""

    RULES: ClassVar[list[str]] = ["rule-a", "rule-b", "rule-c"]

    def _audit(self, monkeypatch, replies, rules=None):
        replies = iter(replies)
        monkeypatch.setattr("builtins.input", lambda _prompt: next(replies))
        rules = self.RULES if rules is None else rules
        return CLIConformanceAuditor().conformance_audit("act", rules, obs=None)

    def test_satisfies_protocol(self):
        from grace.guard import ConformanceAuditor

        assert isinstance(CLIConformanceAuditor(), ConformanceAuditor)

    def test_approve_returns_empty_of_same_type(self, monkeypatch):
        violated = self._audit(monkeypatch, ["y"])
        assert violated == [] and isinstance(violated, list)

    def test_picked_numbers_return_that_subset(self, monkeypatch):
        assert self._audit(monkeypatch, ["1, 3"]) == ["rule-a", "rule-c"]

    def test_invalid_input_reprompts(self, monkeypatch):
        # garbage, out-of-range, empty reply — then a valid pick
        assert self._audit(monkeypatch, ["banana", "9", "", "2"]) == ["rule-b"]

    def test_no_binding_rules_confirms_without_prompting(self, monkeypatch):
        def _fail(_prompt):
            raise AssertionError("must not prompt with no rules to violate")

        monkeypatch.setattr("builtins.input", _fail)
        auditor = CLIConformanceAuditor()
        assert auditor.conformance_audit("act", frozenset(), obs=None) == frozenset()
