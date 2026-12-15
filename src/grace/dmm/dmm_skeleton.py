"""SDK wrapper class for DMMs. Adds shared SDK-level functionality (currently logging;
other concerns can be added later) by composing a user-provided DMM architecture."""

from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any, Generic, Literal, Protocol

from grace._capabilities import call_hook, seed_components, supports
from grace._log_format import describe_rule
from grace._types import (
    ActionT,
    ActionT_co,
    GuidingRulesT,
    GuidingRulesT_contra,
    ObsT,
    ObsT_contra,
)
from grace.exceptions import UnsupportedCapabilityError


class _DMMInner(Protocol[ObsT_contra, GuidingRulesT_contra, ActionT_co]):
    """Module-private structural contract for a DMM architecture's required surface."""

    def act(
        self, rules: GuidingRulesT_contra, observation: ObsT_contra
    ) -> ActionT_co: ...


# Not referenced by the skeleton (rethink is checked structurally at run time),
# but it states the contract a rethink-capable architecture satisfies, and
# tests/test_types.py checks its type-parameter order with the others.
class _RethinkableDMMInner(  # noqa: PYI046
    Protocol[ObsT_contra, GuidingRulesT_contra, ActionT]
):
    """Module-private structural contract for a DMM that also supports `rethink`."""

    def act(self, rules: GuidingRulesT_contra, observation: ObsT_contra) -> ActionT: ...

    def rethink(
        self,
        violated: GuidingRulesT_contra,
        rejected_action: ActionT,
        observation: ObsT_contra,
    ) -> ActionT: ...


class _StreamingDMMInner(Protocol[ObsT_contra, GuidingRulesT_contra, ActionT_co]):
    """Module-private structural contract for a STREAMING DMM architecture: its
    action is delivered as a stream of pieces (sentences of a reply, steps of a
    plan). The returned iterator may additionally offer
    `observe(observation) -> bool` — shown each newer observation while the
    action is in progress, it answers whether the rest of the action still
    fits (True) or the DMM wants to decide again (False). Without `observe`
    the action always continues. `observe` may be called from another thread
    than the one waiting for the next piece."""

    def act_stream(
        self, rules: GuidingRulesT_contra, observation: ObsT_contra
    ) -> Iterator[ActionT_co]: ...


DecisionKind = Literal["act", "act_stream"]


def decision_kind(dmm: object) -> DecisionKind:
    """Which of the two decision capabilities a DMM offers — exactly one:
    `act` (one finished action per decision, driven by `GRACE.take_action`) or
    `act_stream` (an action delivered in pieces, driven by
    `GRACE.stream_action`). Works on a bare architecture and on a skeleton
    alike (`supports` honours the `supports_*` flags). Raises TypeError for
    neither or both."""
    can_act, can_stream = supports(dmm, "act"), supports(dmm, "act_stream")
    if can_act and can_stream:
        raise TypeError(
            f"{type(dmm).__name__} implements both `act` and `act_stream` — a "
            f"DMM makes single decisions OR streams its actions, exactly one. "
            f"Split it into two architecture classes (or veto one with "
            f"`supports_act = False` / `supports_act_stream = False`)."
        )
    if can_stream:
        return "act_stream"
    if can_act:
        return "act"
    raise TypeError(
        f"{type(dmm).__name__} does not implement the DMM interface "
        f"(missing `act` method — or `act_stream` for a streaming DMM)"
    )


class DMMSkeleton(Generic[ObsT, GuidingRulesT, ActionT]):
    """Composition wrapper defining the uniform SDK pipeline surface for DMMs.

    Adds structured logging around a user-provided architecture without modifying
    the architecture's class. The pipeline surface is deliberately narrow —
    `act(rules, observation)` — so every architecture is driven identically;
    per-architecture configuration belongs in the architecture's constructor.

    A DMM is one of two kinds, fixed at construction (`decision_kind`): it
    makes single decisions (`act`) or it streams its actions (`act_stream`;
    for it, ActionT is the type of one PIECE). Both methods are always defined
    here; `supports_act` / `supports_act_stream` report which one works.

    Optional capability (optional feature pattern, cf. `io.seekable()`):
    `rethink` is always defined; `supports_rethink` reports whether the wrapped
    architecture actually implements it. GRACE validates at construction that a
    retrigger-capable guard is only paired with a skeleton where
    `supports_rethink` is True, so `rethink` is never reachable unsupported in a
    validated assembly.
    """

    def __init__(
        self,
        inner: (
            _DMMInner[ObsT, GuidingRulesT, ActionT]
            | _StreamingDMMInner[ObsT, GuidingRulesT, ActionT]
        ),
    ) -> None:
        self._inner = inner
        # Exactly one decision capability (TypeError otherwise), captured once.
        kind = decision_kind(inner)
        # `getattr`, not attribute access: `inner` is a union of the two
        # protocols, and which method exists is what `kind` just established
        # at run time — a static narrowing mypy cannot make.
        self._inner_act: Callable[[GuidingRulesT, ObsT], ActionT] | None = (
            getattr(inner, "act")  # noqa: B009
            if kind == "act"
            else None
        )
        self._inner_act_stream: (
            Callable[[GuidingRulesT, ObsT], Iterator[ActionT]] | None
        ) = (
            getattr(inner, "act_stream")  # noqa: B009
            if kind == "act_stream"
            else None
        )
        # Captured once; the capability is immutable after construction. A
        # backend may veto a method it has (`supports_rethink = False`).
        self._inner_rethink: (
            Callable[[GuidingRulesT, ActionT, ObsT], ActionT] | None
        ) = (
            getattr(inner, "rethink")  # noqa: B009
            # rethink revises a finished action — it does not apply to streams.
            if kind == "act" and supports(inner, "rethink")
            else None
        )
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
        # Architectures that declare set_log_sink emit into this skeleton's log.
        call_hook(inner, "set_log_sink", self._emit_event)

    @property
    def supports_act(self) -> bool:
        """True for a single-decision DMM (the wrapped architecture has `act`)."""
        return self._inner_act is not None

    @property
    def supports_act_stream(self) -> bool:
        """True for a streaming DMM (the wrapped architecture has `act_stream`)."""
        return self._inner_act_stream is not None

    @property
    def supports_rethink(self) -> bool:
        """True if the wrapped architecture implements `rethink()` (and does
        not veto it via its own `supports_rethink`).

        Mirrors `Guard.produces_retrigger` — GRACE pairs the two flags at
        construction (a retrigger-capable guard requires a rethink-capable DMM).
        """
        return self._inner_rethink is not None

    def set_seed(self, seed: int) -> None:
        """Forward the reproducibility seed to the wrapped architecture if seedable."""
        seed_components(seed, self._inner)

    def begin_action(self, action_id: str, step: int) -> None:
        """Called by GRACE.take_action at the start of each take_action.

        GRACE owns the step counter (like `attempt` and `action_id`) and
        passes the value in; this skeleton only stamps it onto log entries.
        """
        self._action_id = action_id
        self._step = step

    def act(self, rules: GuidingRulesT, observation: ObsT) -> ActionT:
        # The observation is not embedded: the decision input lives once on
        # the `observations` lane (GRACE writes it), joinable via action_id.
        if self._inner_act is None:
            raise UnsupportedCapabilityError(
                f"{type(self._inner).__name__} is a streaming DMM (it implements "
                f"act_stream(), not act()) — drive it with GRACE.stream_action "
                f"(check supports_act)."
            )
        action = self._inner_act(rules, observation)
        self._append(
            {
                "kind": "act",
                "rules": [describe_rule(r) for r in rules],
                "action": action,
            }
        )
        return action

    def act_stream(self, rules: GuidingRulesT, observation: ObsT) -> Iterator[ActionT]:
        """Start the wrapped architecture's action stream and return its
        iterator as-is. Nothing is logged here: an action in progress is
        recorded piece by piece by its `ActionStream` (see
        `record_action_event`), which owns the action's lifecycle.

        Raises UnsupportedCapabilityError for a single-decision DMM — consult
        `supports_act_stream` first. Unreachable in a GRACE-validated assembly.
        """
        if self._inner_act_stream is None:
            raise UnsupportedCapabilityError(
                f"{type(self._inner).__name__} does not implement act_stream() — "
                f"it makes single decisions; drive it with GRACE.take_action "
                f"(check supports_act_stream)."
            )
        return self._inner_act_stream(rules, observation)

    def record_action_event(
        self, fields: dict[str, Any], *, action_id: str, step: int
    ) -> None:
        """Log one lifecycle event of an action in progress (started, piece,
        observation shown, cancelled, completed), stamped with THAT action's
        id and step — not this skeleton's current ones: a cancelled action's
        last event may arrive after its successor has begun."""
        self._append(dict(fields), stamp=(action_id, step))

    def rethink(
        self,
        violated: GuidingRulesT,
        rejected_action: ActionT,
        observation: ObsT,
    ) -> ActionT:
        """Delegate to the wrapped architecture's `rethink` and log the revision.

        Raises UnsupportedCapabilityError if the architecture doesn't implement
        `rethink` — consult `supports_rethink` first. Unreachable in a
        GRACE-validated assembly (see class docstring).
        """
        if self._inner_rethink is None:
            raise UnsupportedCapabilityError(
                f"{type(self._inner).__name__} does not implement rethink(); "
                f"pair retrigger-capable guards only with architectures that do "
                f"(check supports_rethink)."
            )
        action = self._inner_rethink(violated, rejected_action, observation)
        self._append(
            {
                "kind": "rethink",
                "violated": [describe_rule(r) for r in violated],
                "rejected_action": rejected_action,
                "action": action,
            }
        )
        return action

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
        """Log sink handed to the wrapped architecture (see `set_log_sink`).

        Payload content passes through verbatim — emitters supply `kind`
        plus their domain fields; the reserved correlation keys
        are stamped by `_append`. `channel` routes lane-addressed emissions;
        `emitter` carries hierarchical attribution threaded by `wrap_sink`.
        """
        self._append(dict(payload), channel=channel, emitter=emitter)

    def _append(
        self,
        fields: dict[str, Any],
        *,
        channel: str | None = None,
        emitter: str | None = None,
        stamp: tuple[str, int] | None = None,
    ) -> None:
        # `stamp` names the action an event belongs to explicitly (see
        # record_action_event); by default it is the current one.
        action_id, step = stamp if stamp is not None else (self._action_id, self._step)
        # Stamps come AFTER the spread: action_id/timestamp/step are reserved —
        # an emitter supplying them is overridden by the authoritative values.
        entry = {
            **fields,
            "action_id": action_id,
            "timestamp": datetime.now(UTC).isoformat(),
            "step": step,
        }
        self.log.append(entry)
        if self._persist is None:
            self._pending.append((entry, channel, emitter))
        else:
            self._persist(entry, channel, emitter)
