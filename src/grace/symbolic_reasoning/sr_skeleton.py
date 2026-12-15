"""SDK wrapper class for SR backends. Adds shared SDK-level functionality (logging,
log-sink wiring) by composing a user-chosen SR backend."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Generic, Protocol, cast

from grace._capabilities import call_hook, seed_components, supports
from grace._log_format import describe_rule
from grace._types import (
    GuidingRulesT,
    GuidingRulesT_co,
    ObsT,
    ObsT_contra,
    TheoryT,
    TheoryT_co,
)
from grace.exceptions import UnsupportedCapabilityError
from grace.symbolic_reasoning.outcome import (
    InferenceOutcome,
    PrimitiveActionRequired,
    RuleGuidance,
)


class _SRInner(Protocol[ObsT_contra, GuidingRulesT_co, TheoryT_co]):
    """Module-private structural contract for an SR backend's required surface.

    Not re-exported. Users don't implement this directly — they ship classes that
    structurally satisfy it (e.g. `ReasoningModule`). The hasattr/duck-typed runtime
    checks in `build_sr` and `_validate_components` enforce the same contract at
    runtime.
    """

    @property
    def theory(self) -> TheoryT_co: ...

    def infer(
        self, observation: ObsT_contra
    ) -> GuidingRulesT_co | InferenceOutcome[GuidingRulesT_co]: ...


class SRSkeleton(Generic[ObsT, GuidingRulesT, TheoryT]):
    """Composition wrapper around an SR backend.

    Adds:
      - Structured logging via `self.log` (action_id tagging, per-infer capture).
      - Log-sink wiring: a backend that declares `set_log_sink` receives this
        skeleton's sink at construction, so backend-internal events (conflicts,
        etc.) land in `self.log`.

    Constructed via `build_sr()`. `offers_feedback` is a DECLARATION, not a
    capability: whether an interactive session should offer operator
    feedback for this SR (`build_sr(..., feedback=False)` sets it False).
    `update()` stays callable from code either way.
    """

    def __init__(
        self,
        inner: _SRInner[ObsT, GuidingRulesT, TheoryT],
        *,
        offers_feedback: bool = True,
    ) -> None:
        self._inner = inner
        self.offers_feedback = offers_feedback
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
        call_hook(inner, "set_log_sink", self._emit_event)

    @property
    def theory(self) -> TheoryT:
        return self._inner.theory

    def set_seed(self, seed: int) -> None:
        """Forward the reproducibility seed to the wrapped backend if seedable."""
        seed_components(seed, self._inner)

    def begin_action(self, action_id: str, step: int) -> None:
        """Called by GRACE.take_action at the start of each take_action.

        GRACE owns the step counter (like `attempt` and `action_id`) and
        passes the value in; this skeleton only stamps it onto log entries.
        """
        self._action_id = action_id
        self._step = step

    def infer(self, observation: ObsT) -> InferenceOutcome[GuidingRulesT]:
        """Infer and normalize: a backend returning a plain rules iterable is
        wrapped in `RuleGuidance`; inference-outcome variants pass through.

        The log entry records the outcome kind; for `PrimitiveActionRequired`
        it also records the triggering requirement and the forwarded action —
        the audit trail's only record of that action (neither DMM nor Guard
        ever sees it).
        """
        return self._infer(observation, recheck=False)

    def reinfer(self, observation: ObsT) -> InferenceOutcome[GuidingRulesT]:
        """Infer on a NEWER observation while an action is in progress
        (`ActionStream.observe`). The backend is asked exactly as by `infer`;
        only the log entry differs — it carries ``recheck: True``, so the
        trail tells the inference an action started under from the re-checks
        made during its delivery."""
        return self._infer(observation, recheck=True)

    def _infer(
        self, observation: ObsT, *, recheck: bool
    ) -> InferenceOutcome[GuidingRulesT]:
        result = self._inner.infer(observation)
        outcome: InferenceOutcome[GuidingRulesT]
        if isinstance(result, (RuleGuidance, PrimitiveActionRequired)):
            outcome = result
        else:
            outcome = RuleGuidance(rules=result)
        entry: dict[str, Any] = {
            "kind": "infer",
            "rules": [describe_rule(r) for r in outcome.rules],
        }
        match outcome:
            case PrimitiveActionRequired(action=action, reason=reason):
                entry["outcome"] = "primitive_action"
                entry["requirement"] = describe_rule(reason)
                entry["action"] = action
            case RuleGuidance():
                entry["outcome"] = "rules"
        if recheck:
            entry["recheck"] = True
        self._append(entry)
        return outcome

    def update(self, reason: Any, *, origin: str = "programmatic") -> Any:
        """Apply a theory update through the wrapped backend and log it.

        `reason` is whatever the backend's `update` accepts — for horty a
        reason object or a reason RECORD (the operator form's values).
        Returns the reason the backend integrated (the backend's return
        value; the input itself for backends that return nothing); the log
        entry describes that reason.

        `origin` keeps the audit trail's human-vs-programmatic distinction
        (the steering feedback path passes ``origin="operator_feedback"``). Updates
        happen between actions (the run is paused), so the logged event
        carries the last action's action_id/step; timestamp + kind/origin
        disambiguate.

        Raises:
            UnsupportedCapabilityError: if the wrapped backend cannot apply
                updates — consult `supports_update` first.
        """
        if not self.supports_update:
            raise UnsupportedCapabilityError(
                f"{type(self._inner).__name__} does not support theory updates "
                "(check supports_update)."
            )
        integrated = cast(Any, self._inner).update(reason)  # supported: checked above
        if integrated is None:
            integrated = reason
        self._append(
            {
                "kind": "update",
                "origin": origin,
                "reason_id": getattr(integrated, "id", None),
                "rule": describe_rule(integrated),
                "name": getattr(integrated, "name", None),
            }
        )
        return integrated

    @property
    def supports_update(self) -> bool:
        """Whether the wrapped backend can apply theory updates (has
        `update` and doesn't veto it via its own `supports_update`)."""
        return supports(self._inner, "update")

    @property
    def update_fields(self) -> Any:
        """The backend's operator form for `update()` (horty: the
        representation's fields with the grounding's choices), or None if
        it declares none. Forwarded like `theory`."""
        return getattr(self._inner, "update_fields", None)

    def replace_theory(self, record: Any, *, origin: str = "programmatic") -> None:
        """Swap in a WHOLE theory from a stored record and log it — the
        restore path (see `ReasoningModule.replace_theory`: mandatory
        validation before the swap; a failing record leaves the active
        theory untouched).

        `origin` mirrors `update()`'s audit distinction (the command path
        passes ``origin="operator_restore"``). The logged event carries the
        REQUESTED record's theory_id; the authoritative restored identity is
        on the adjacent re-emitted theory record (same action stamps).

        Raises:
            UnsupportedCapabilityError: if the wrapped backend cannot swap in
                a stored theory — consult `supports_replace_theory` first.
        """
        if not self.supports_replace_theory:
            raise UnsupportedCapabilityError(
                f"{type(self._inner).__name__} does not support theory "
                "restore (check supports_replace_theory)."
            )
        cast(Any, self._inner).replace_theory(record)  # supported: checked above
        requested = record.get("theory_id") if isinstance(record, dict) else None
        self._append({"kind": "replace", "origin": origin, "requested": requested})

    @property
    def supports_replace_theory(self) -> bool:
        """Whether the wrapped backend can swap in a stored theory record:
        it has `replace_theory` and doesn't veto it via its own
        `supports_replace_theory` (the horty module reports False for
        representations whose records don't round-trip; duck backends without
        the attribute just need the method)."""
        return supports(self._inner, "replace_theory")

    @property
    def has_inferred(self) -> bool:
        """Whether any inference has run yet (True for backends that don't
        track it). Read by feedback adapters to reject operator feedback
        before the first decision."""
        return bool(getattr(self._inner, "has_inferred", True))

    def mark_revision(self) -> None:
        """Forward the revision marker to the wrapped backend (a hook).

        Called by the interactive loop when the operator's feedback triggers a
        recompute of the pending decision: the backend's next step emission
        then reuses its episode number. A no-op for backends without the
        capability.
        """
        call_hook(self._inner, "mark_revision")

    def reset_episode(self) -> None:
        """Forward the fresh-run re-arm to the wrapped backend (a hook).

        Called by the window's restart path after it opened a new store run:
        the backend restarts its episode numbering and re-emits its theory so
        the new run carries the scaffold record. A no-op for backends without
        the capability.
        """
        call_hook(self._inner, "reset_episode")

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

    def _emit_event(
        self,
        payload: Any,
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None:
        """Log sink handed to the wrapped backend (see `set_log_sink` in the guide).

        Payload content passes through verbatim — emitters supply `kind`
        plus their domain fields; the reserved correlation keys
        are stamped by `_append`. `channel` routes lane-addressed emissions
        (the SR's reasoning summaries); `emitter` carries hierarchical
        attribution threaded by `wrap_sink`.
        """
        self._append(dict(payload), channel=channel, emitter=emitter)

    def _append(
        self,
        fields: dict[str, Any],
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None:
        # Stamps come AFTER the spread: action_id/timestamp/step are reserved —
        # an emitter supplying them is overridden by the authoritative values.
        entry = {
            **fields,
            "action_id": self._action_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "step": self._step,
        }
        self.log.append(entry)
        if self._persist is None:
            self._pending.append((entry, channel, emitter))
        else:
            self._persist(entry, channel, emitter)
