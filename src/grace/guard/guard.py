"""The single SDK Guard skeleton — `Guard`.

Composes:
  - a `ConformanceAuditor`         — user-implemented/human in the loop; judges violations.
  - a `ViolationStrategy`          — picked from `grace.guard.strategies` (or user-written);
                                      decides the post-violation outcome.
  - a `HumanNotifier`              — user- or SDK-provided; informs a human of violations.
"""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Generic, Literal

from grace._capabilities import call_hook, seed_components
from grace._log_format import describe_rule
from grace._types import ActionT, GuidingRulesT, ObsT
from grace._validation import check_component
from grace.guard.component_protocols import ConformanceAuditor, HumanNotifier
from grace.guard.outcome import (
    ConfirmedAction,
    DefaultAction,
    GuardOutcome,
    HumanSelectedAction,
    Retrigger,
)
from grace.guard.violation_strategy_protocol import ViolationStrategy


class Guard(Generic[ObsT, GuidingRulesT, ActionT]):
    """SDK guard skeleton. Audit → notify → strategy.

    Args:
        conformance_auditor: judges whether the DMM's action conforms to the rules.
        on_violation: post-violation policy (an SDK strategy or a user-written one).
        notifier: informs a human when a violation is detected.
    """

    def __init__(
        self,
        conformance_auditor: ConformanceAuditor[ObsT, GuidingRulesT, ActionT],
        on_violation: ViolationStrategy[ObsT, GuidingRulesT, ActionT],
        *,
        notifier: HumanNotifier[ObsT, GuidingRulesT, ActionT],
    ) -> None:
        check_component(
            conformance_auditor,
            ConformanceAuditor,
            "conformance_audit",
            hint="implement conformance_audit(action, rules, obs) returning "
            "the violated rules (see grace.guard.ConformanceAuditor).",
        )
        check_component(
            on_violation,
            ViolationStrategy,
            "on_violation",
            hint="pick a strategy from grace.guard.strategies, or implement "
            "on_violation(...) yourself (see grace.guard.ViolationStrategy).",
        )
        check_component(
            notifier,
            HumanNotifier,
            "notify",
            hint="implement notify(action, violated_rules, obs), or use the "
            "ready-made grace.guard.components.PrintNotifier.",
        )
        self._conformance_auditor = conformance_auditor
        self._on_violation = on_violation
        self.notifier = notifier
        self.log: list[dict[str, Any]] = []
        # Persistence hook (see set_persist). Entries appended before GRACE
        # wires it are queued and flushed on wiring — events logged before
        # assembly (standalone component use, construction-time emissions)
        # reach the store too; the trail is complete by design.
        self._persist: (
            Callable[[dict[str, Any], str | None, str | None], None] | None
        ) = None
        self._pending: list[tuple[dict[str, Any], str | None, str | None]] = []
        self._action_id: str | None = None
        # step counts take_action cycles; -1 = "outside any action" (standalone use).
        # GRACE owns the counter and passes the value via begin_action.
        self._step: int = -1
        # Not a counter: parks evaluate()'s `attempt` argument for the duration of
        # the call so the statically wired _emit_log_event can stamp events with it.
        self._current_attempt: int = 1
        # Any composed component that declares set_log_sink emits into this
        # guard's log (auto-tagged with action_id/step/attempt).
        for component in (conformance_auditor, on_violation, notifier):
            call_hook(component, "set_log_sink", self._emit_log_event)

    def set_seed(self, seed: int) -> None:
        """Forward the reproducibility seed to composed components that support it."""
        seed_components(
            seed, self._conformance_auditor, self._on_violation, self.notifier
        )

    @property
    def produces_retrigger(self) -> bool:
        """True if the composed strategy may emit a `Retrigger` outcome.

        Read by `_validate_components` in GRACE to pre-validate the DMM supports
        `rethink()`. A property (not a ClassVar like the strategy's flag) because
        the Guard's capability depends on which strategy was injected — it is
        reported per-instance by delegation. Mirrored on the DMM side by
        `DMMSkeleton.supports_rethink`.
        """
        return self._on_violation.produces_retrigger

    @property
    def max_retrigger(self) -> int | None:
        """The composed strategy's declared retrigger bound, or None if it declares none.

        Read by GRACE.take_action to derive its retrigger-loop backstop. Duck-typed:
        `max_retrigger` is optional on strategies (custom ones may not declare it).
        """
        return getattr(self._on_violation, "max_retrigger", None)

    def begin_action(self, action_id: str, step: int) -> None:
        """Called by GRACE.take_action at the start of each take_action.

        GRACE owns the step counter (like `attempt` and `action_id`) and
        passes the value in; this skeleton only stamps it onto log entries.
        """
        self._action_id = action_id
        self._step = step

    def evaluate(
        self,
        action: ActionT,
        rules: GuidingRulesT,
        observation: ObsT,
        attempt: int = 1,
    ) -> GuardOutcome[ObsT, GuidingRulesT, ActionT]:
        """Audit → notify → strategy.

        `attempt` is the 1-based audit round within the current action; GRACE (the
        retry-loop owner) counts it and passes it on every call. Pass it yourself
        if you drive evaluate() in a loop directly; the default of 1 covers
        standalone single-shot calls.
        """
        self._current_attempt = attempt
        violated = self._conformance_auditor.conformance_audit(
            action, rules, observation
        )
        if not violated:
            self._log_confirmed(action)
            return ConfirmedAction(action)
        self._log_violation(action, violated)
        self.notifier.notify(action, violated, observation)
        outcome = self._on_violation.on_violation(
            action, rules, observation, violated, attempt
        )
        self._log_outcome_from(outcome)
        return outcome

    # ── logging ───────────────────────────────────────────────────────────

    def set_persist(
        self, persist: Callable[[dict[str, Any], str | None, str | None], None]
    ) -> None:
        """Receive GRACE's persistence hook: called once per appended event
        with (stamped entry, channel, emitter-below-this-subsystem). Wired by
        GRACE at assembly; entries appended before wiring are flushed now, in
        order."""
        self._persist = persist
        pending, self._pending = self._pending, []
        for entry, channel, emitter in pending:
            persist(entry, channel, emitter)

    def _emit_log_event(
        self,
        payload: Any,
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None:
        """Log sink handed to composed components (see `set_log_sink`).

        Payload content passes through verbatim; the reserved correlation
        keys (action_id/timestamp/step/attempt) are stamped by `_append`.
        """
        self._append(dict(payload), channel=channel, emitter=emitter)

    def _append(
        self,
        fields: dict[str, Any],
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None:
        # Stamps come AFTER the spread: action_id/timestamp/step/attempt are
        # reserved — an emitter supplying them is overridden by the
        # authoritative values.
        entry = {
            **fields,
            "action_id": self._action_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "step": self._step,
            "attempt": self._current_attempt,
        }
        self.log.append(entry)
        if self._persist is None:
            self._pending.append((entry, channel, emitter))
        else:
            self._persist(entry, channel, emitter)

    # The observation is not embedded in these entries: the decision input
    # lives once on the `observations` lane (GRACE writes it), joinable via
    # action_id. Notifier and strategy still receive it at runtime.

    def _log_confirmed(self, action: ActionT) -> None:
        self._append({"kind": "confirmed", "action": action})

    def _log_violation(self, action: ActionT, violated: GuidingRulesT) -> None:
        self._append(
            {
                "kind": "violation",
                "action": action,
                "violated": [describe_rule(r) for r in violated],
            }
        )

    def _log_outcome(
        self,
        outcome: Literal["retrigger", "default", "human_selected"],
        action: ActionT,
    ) -> None:
        self._append({"kind": "outcome", "outcome": outcome, "action": action})

    def _log_outcome_from(
        self, outcome: GuardOutcome[ObsT, GuidingRulesT, ActionT]
    ) -> None:
        """Inspect the strategy's returned variant and emit the matching outcome event.

        `ConfirmedAction` is never produced by a strategy (audit-pass returns
        directly), so this helper is only called on the violation path.
        """
        match outcome:
            case Retrigger(rejected_action=a):
                self._log_outcome("retrigger", a)
            case DefaultAction(action=a):
                self._log_outcome("default", a)
            case HumanSelectedAction(action=a):
                self._log_outcome("human_selected", a)
            case ConfirmedAction():
                # Strategies don't return ConfirmedAction; the audit-pass returns it
                # before reaching the strategy. Nothing to log here.
                pass
