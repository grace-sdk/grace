import logging
import uuid
from collections.abc import Iterator, Mapping
from typing import Any, Generic, Literal, assert_never, cast

from grace._capabilities import call_hook, require, seed_components, supports
from grace._types import ActionT, GuidingRulesT, ObsT, TheoryT
from grace.action_stream import ActionStream, Reassessment
from grace.dmm.dmm_skeleton import DecisionKind, DMMSkeleton, decision_kind
from grace.exceptions import RetriggerLimitError, UnsupportedCapabilityError
from grace.guard.guard import Guard
from grace.guard.outcome import (
    ConfirmedAction,
    DefaultAction,
    HumanSelectedAction,
    Retrigger,
)
from grace.storage import StoreWriter
from grace.symbolic_reasoning.outcome import (
    InferenceOutcome,
    PrimitiveActionRequired,
    RuleGuidance,
)
from grace.symbolic_reasoning.sr_skeleton import SRSkeleton

# Backstop for guards whose strategy declares no `max_retrigger` bound. Generous on
# purpose: the strategy's own bound is the primary mechanism; this only catches
# strategies that never terminate.
DEFAULT_MAX_RETRIGGERS_PER_ACTION = 50

_UNSET: Any = object()

# Keys of the run-manifest payload that GRACE writes itself. Free fields
# (`manifest=` / `new_run(extra=)`) may not use them — refused loudly rather
# than silently overridden, mirroring the reserved stamped keys on events.
_RESERVED_MANIFEST_KEYS = frozenset({"kind", "seed", "instance", "composition"})

logger = logging.getLogger(__name__)


def _free_fields(mapping: Mapping[str, Any] | None, param: str) -> dict[str, Any]:
    """Validate user-supplied manifest fields: a Mapping without reserved keys."""
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError(
            f"{param} must be a Mapping of free fields, got {type(mapping).__name__}."
        )
    reserved = _RESERVED_MANIFEST_KEYS & set(mapping)
    if reserved:
        raise TypeError(
            f"{param} may not set reserved manifest key(s) "
            f"{sorted(reserved)} — kind/seed/composition are SDK-written, "
            f"and the instance label is the instance_name parameter."
        )
    return dict(mapping)


# Lanes a GRACE assembly writes (plain addresses — nothing is registered):
# one event lane per subsystem ("sr"/"dmm"/"guard"), "grace" (run manifests,
# orchestrator events), and the SR's two summary addresses
# (grace.symbolic_reasoning.display_record). Environment states are not
# GRACE's to record: whoever drives the env does (grace.steering.environment).


def _validate_components(
    symbolic_reasoning: object,
    dmm: object,
    guard: object | None,
) -> DecisionKind:
    """Check that each component exposes its expected method, and that the guard/DMM
    are consistent (a retrigger-capable guard requires a DMM with `rethink`).
    Returns the DMM's decision kind — `act` or `act_stream`, exactly one.

    Validation is structural (`require` / `supports`) — third parties don't need to inherit any
    SDK class to ship a custom component.

    guard may be None (guidance-only mode): the Guard interface check and the
    retrigger↔rethink capability pairing are skipped — there is nothing to pair.
    """
    checks: list[tuple[object, str, str]] = [
        (symbolic_reasoning, "SR", "infer"),
    ]
    if guard is not None:  # None = explicitly unguarded assembly
        checks.append((guard, "Guard", "evaluate"))
    for component, label, method in checks:
        require(
            component,
            method,
            f"{type(component).__name__} does not implement the {label} interface "
            f"(missing {method!r} method)",
        )
    kind = decision_kind(dmm)  # TypeError unless exactly one of act/act_stream
    if guard is None:
        return kind
    if kind == "act_stream":
        raise TypeError(
            f"{type(dmm).__name__} is a streaming DMM (act_stream), and a Guard "
            f"audits finished actions — the two cannot be combined yet. Pass "
            f"guard=None for a streaming assembly."
        )
    # Capability pairing (optional feature pattern): a retrigger-capable guard
    # (its DECLARATION `produces_retrigger`) requires a rethink-capable DMM
    # (the FEATURE `rethink`, vetoable via `supports_rethink`).
    if getattr(guard, "produces_retrigger", False) and not supports(dmm, "rethink"):
        raise TypeError(
            f"{type(guard).__name__} can produce Retrigger outcomes "
            f"(produces_retrigger=True), so the DMM must support rethink(). "
            f"{type(dmm).__name__} does not — implement rethink() on the "
            f"architecture (check supports_rethink on the skeleton)."
        )
    return kind


def _resolve_retrigger_limit(guard: object, requested: int | None) -> int | None:
    """Resolve the per-action retrigger backstop for `GRACE.take_action`.

    The strategy's declared bound (`guard.max_retrigger`) is the single
    source of truth when available. None disables the backstop.
    """
    declared = getattr(guard, "max_retrigger", None)
    if requested is _UNSET:
        return declared if declared is not None else DEFAULT_MAX_RETRIGGERS_PER_ACTION
    if requested is None:
        return None
    if requested < 1:
        raise ValueError(
            f"max_retriggers_per_action must be >= 1, got {requested}. Use None to "
            f"disable the backstop, or a non-retriggering strategy to forbid "
            f"retriggers altogether."
        )
    if declared is not None and requested < declared:
        raise ValueError(
            f"max_retriggers_per_action={requested} is lower than the strategy's "
            f"declared max_retrigger={declared} — the backstop would interrupt a "
            f"well-behaved strategy. Raise max_retriggers_per_action, lower the "
            f"strategy's max_retrigger, or leave max_retriggers_per_action unset "
            f"to follow the strategy's bound."
        )
    return requested


class GRACE(Generic[ObsT, GuidingRulesT, ActionT, TheoryT]):
    """Top-level GRACE orchestrator. Owns three subsystems and sequences them.

    Pipeline: observation → SR (grounds + infers) → DMM (interprets + decides) → Guard
    (the Guard is optional — see `__init__`; unguarded, the pipeline ends at the DMM)

    Two entry points, one per kind of DMM (fixed at construction, see `streams`):
    - `take_action(observation)` — a single-decision DMM (`act`): one finished
      action per call.
    - `stream_action(observation)` — a streaming DMM (`act_stream`): returns the
      action in progress (`grace.action_stream.ActionStream`); newer
      observations are forwarded to it, and changed binding requirements cancel
      it. Unguarded assemblies only.

    Generic in:
    - ObsT          — observation type produced by the environment.
    - GuidingRulesT — inference output of SR; consumed by Guard and (inside) by DMM.
    - ActionT       — output; action produced by DMM, returned to the environment.
    - TheoryT       — the SR backend's theory type.
    """

    def __init__(
        self,
        symbolic_reasoning: SRSkeleton[ObsT, GuidingRulesT, TheoryT],
        dmm: DMMSkeleton[ObsT, GuidingRulesT, ActionT],
        guard: Guard[ObsT, GuidingRulesT, ActionT] | None,
        *,
        store: StoreWriter,
        max_retriggers_per_action: int | None = _UNSET,
        seed: int | None = None,
        instance_name: str | None = None,
        manifest: Mapping[str, Any] | None = None,
    ) -> None:
        """guard is optional, but the opt-out is explicit: pass ``guard=None``
        (still a required argument — omitting it entirely is a TypeError, so
        governance is never lost by accident). Unguarded, every DMM action
        goes to the environment unaudited: no violation handling, no guard
        log, and the web interface shows no guard panel (watching the
        reasoning still works — connect the window with notifier=None). The
        SR and DMM trails still record every decision.

        max_retriggers_per_action bounds consecutive Retrigger outcomes per
        take_action call (backstop against non-terminating strategies). Left unset,
        it follows the strategy's declared `max_retrigger` bound when the guard
        exposes one, else DEFAULT_MAX_RETRIGGERS_PER_ACTION. Pass None to disable
        the backstop entirely. Irrelevant when guard is None.

        store is REQUIRED (this is a governor SDK; the trail is the product,
        and persistence is a decision every composition makes explicitly):
        every emission — subsystem events, the SR's reasoning summaries,
        GRACE's run manifest — is pushed to it at event time, stamped and
        attributed. Pass a `grace.storage.SqliteSession` (a file path for a
        persistent audit database, `":memory:"` for an ephemeral run) — the
        same object the window reads — or any object implementing the
        `StoreWriter` protocol. Store failures are logged and contained;
        they never break the decision path.

        seed makes SDK-internal randomness reproducible: it is forwarded to every
        subsystem that declares `set_seed` (structural, like `begin_action`).
        Pass the same integer you seed your environment with. Re-seed later (e.g.
        per episode) via `set_seed()`. Note: the seed controls SDK randomness
        only — LLM sampling inside a DMM is provider-side and not seedable.

        instance_name labels this agent instance in every run manifest
        (payload field `instance`; the shipped store additionally promotes it
        to `runs.instance` for run listings). The SDK never invents names —
        unnamed agents are identified by run_id alone. Parallel to `seed`:
        a first-class fact GRACE records about the composition.

        manifest holds FREE per-composition fields merged verbatim into every
        run-manifest payload (schema-on-read: experiment labels, operator,
        anything). The SDK-written keys — kind, seed, instance (and the
        future composition record) — are reserved; supplying them here is a
        TypeError, not a silent override. Per-run additions go through
        `new_run(extra=...)`.
        """
        self._decision_kind = _validate_components(symbolic_reasoning, dmm, guard)
        # The action in progress, if any (streaming assemblies only): starting
        # a new one closes it as superseded — no stream is left dangling.
        self._stream: ActionStream[ObsT, GuidingRulesT, ActionT] | None = None
        require(
            store,
            "push",
            f"{type(store).__name__} does not implement the StoreWriter "
            f"protocol (missing 'push'). Pass a grace.storage.SqliteSession "
            f'— SqliteSession("run.db") for a persistent audit database, '
            f'SqliteSession(":memory:") for an ephemeral run.',
        )
        self._symbolic_reasoning = symbolic_reasoning
        self._dmm = dmm
        self._guard = guard
        self._store = store
        self._instance_name = instance_name
        self._manifest = _free_fields(manifest, "manifest")
        self._run_extra: dict[str, Any] = {}  # per-run fields, see new_run()
        # Wire per-event persistence into each subsystem skeleton: every
        # appended event is pushed to the store at emission time, routed to
        # its lane (default: the subsystem's) and attributed hierarchically.
        # Persistence is REQUIRED of every present subsystem (persist-by-
        # decision: an unpersisted subsystem cannot exist by accident) —
        # only an absent guard (None, guidance-only mode) opts out.
        for subsystem, component in (
            ("sr", symbolic_reasoning),
            ("dmm", dmm),
            ("guard", guard),
        ):
            if component is None:
                continue
            require(
                component,
                "set_persist",
                f"the {subsystem} component "
                f"({type(component).__name__}) cannot receive event "
                "persistence (no set_persist) — wrap your implementation "
                "in build_sr/build_dmm/build_guard; every present "
                "subsystem must persist its events.",
            )
            component.set_persist(self._make_persist(subsystem))
        self._retrigger_limit = _resolve_retrigger_limit(
            guard, max_retriggers_per_action
        )
        # The single step counter. GRACE owns the take_action loop, so GRACE
        # counts; subsystems receive the value via begin_action — same
        # discipline as `attempt` and `action_id`. Starts at -1 so the first
        # take_action stamps step 0.
        self._step: int = -1
        self._seed: int | None = None
        if seed is not None:
            self.set_seed(seed)
        else:
            self._write_run_manifest()

    def set_seed(self, seed: int) -> None:
        """Seed all SDK-internal randomness (forwarded to seedable subsystems).

        Seedable components reset to a like-fresh stochastic state, so calling
        this at an episode boundary makes episodes reproducible independently.
        The active seed is recorded in `run_manifest.json` when logging is on.
        """
        self._seed = seed
        seed_components(seed, self._symbolic_reasoning, self._dmm, self._guard)
        self._write_run_manifest()

    def _make_persist(self, subsystem: str) -> Any:
        """One persistence hook per subsystem: lane defaults to the subsystem,
        attribution is prefix-accumulated, failures are contained."""

        def persist(
            entry: dict[str, Any], channel: str | None, emitter: str | None
        ) -> None:
            full_emitter = f"{subsystem}.{emitter}" if emitter else subsystem
            try:
                self._store.push(channel or subsystem, entry, emitter=full_emitter)
            except Exception:
                # Persistence is observability — never break the decision
                # path over it (the in-memory .log keeps the entry).
                logger.warning("event persistence failed", exc_info=True)

        return persist

    def _write_run_manifest(self) -> None:
        # Free fields first, SDK-written facts last: reserved keys cannot be
        # shadowed (free fields are additionally validated at the seams).
        payload: dict[str, Any] = {**self._manifest, **self._run_extra}
        payload["kind"] = "run_manifest"
        payload["seed"] = self._seed
        if self._instance_name is not None:
            payload["instance"] = self._instance_name
        try:
            self._store.push("grace", payload, emitter="grace")
        except Exception:
            logger.warning("event persistence failed", exc_info=True)

    def new_run(self, extra: Mapping[str, Any] | None = None) -> None:
        """End the current run and open the next one SELF-CONTAINED.

        Beyond the store's bare `new_run()` (which deletes nothing), this
        wrapper makes the fresh run carry its own records: the run manifest
        is re-pushed (composition manifest + instance + seed, merged with
        `extra`), and the SR re-arms via `reset_episode` — episode numbering
        restarts and a capable backend re-emits its CURRENT theory, so the
        theory-behind-an-event derivation works inside this run from its
        first decision.

        extra: per-run free fields for THIS run's manifest only (e.g. the
        loop passes the selected scenario preset); replaced wholesale on the
        next call. Reserved keys are refused like in `manifest=`.

        Raises TypeError if the composed store cannot start runs (no
        `new_run` method) or `extra` uses reserved keys.
        """
        require(
            self._store,
            "new_run",
            f"{type(self._store).__name__} cannot start a new run (no new_run method).",
        )
        run_extra = _free_fields(extra, "extra")
        cast(Any, self._store).new_run()  # optional store feature: required above
        self._run_extra = run_extra
        self._write_run_manifest()
        call_hook(self._symbolic_reasoning, "reset_episode")

    @property
    def seed(self) -> int | None:
        """The most recently applied seed, or None if the run is unseeded."""
        return self._seed

    @property
    def store(self) -> StoreWriter:
        """The composition's event store — the same object every subsystem
        persists into. Exposed read-only so run-time composers (the steering
        session wiring status events, a command poller) reach the one store
        without a second reference being threaded through user code."""
        return self._store

    @property
    def symbolic_reasoning(self) -> SRSkeleton[ObsT, GuidingRulesT, TheoryT]:
        return self._symbolic_reasoning

    @property
    def dmm(self) -> DMMSkeleton[ObsT, GuidingRulesT, ActionT]:
        return self._dmm

    @property
    def guard(self) -> Guard[ObsT, GuidingRulesT, ActionT] | None:
        """The Guard subsystem, or None in an unguarded assembly."""
        return self._guard

    @property
    def streams(self) -> bool:
        """True for a streaming assembly (the DMM implements `act_stream`):
        drive it with `stream_action`. False: drive it with `take_action`."""
        return self._decision_kind == "act_stream"

    def _begin_action(self) -> tuple[str, int]:
        """Open the next action: a fresh id and the next step, announced to
        every subsystem."""
        action_id = str(uuid.uuid4())
        self._step += 1
        for component in (self._guard, self._dmm, self._symbolic_reasoning):
            call_hook(component, "begin_action", action_id, self._step)
        return action_id, self._step

    @staticmethod
    def _normalized(inference: Any) -> InferenceOutcome[GuidingRulesT]:
        # SRSkeleton normalizes, but a structurally-validated custom SR
        # may return a plain rules iterable — normalize here too.
        if isinstance(inference, (RuleGuidance, PrimitiveActionRequired)):
            return inference
        return RuleGuidance(rules=inference)

    def take_action(self, observation: ObsT) -> ActionT:
        """Run one decision: observation in, action out (see class docstring).

        GRACE records what its subsystems emit — not the observation: the
        environment's states are recorded by whoever drives the env
        (`grace.steering.RecordingEnv` / `record_observation`; the
        interactive loop does it automatically).
        """
        if self._decision_kind != "act":
            raise UnsupportedCapabilityError(
                f"{type(self._dmm).__name__} wraps a streaming DMM — its "
                f"actions are delivered in pieces: call stream_action() "
                f"(check GRACE.streams)."
            )
        # Events persist at emission time (see _make_persist) — including the
        # ones leading up to a failing action; there is no end-of-action
        # flush to protect with try/finally anymore.
        self._begin_action()
        inference = self._normalized(self._symbolic_reasoning.infer(observation))
        match inference:
            case PrimitiveActionRequired(action=primitive_action):
                # The theory mandated the exact action: forwarded to the
                # environment as-is, DMM and Guard bypassed. The SR log
                # is the audit record of this action. The cast is the
                # documented trust boundary — the value is untyped and
                # must match the environment's action space.
                return cast(ActionT, primitive_action)
            case RuleGuidance(rules=rules):
                return self._deliberate(rules, observation)
            case _ as unreachable:
                assert_never(unreachable)

    def _deliberate(self, rules: GuidingRulesT, observation: ObsT) -> ActionT:
        """The guarded pipeline: DMM act → Guard evaluate, with the retrigger
        loop. Unguarded assemblies (guard=None) return the DMM's action
        directly — no audit, no retrigger."""
        action = self._dmm.act(rules, observation)
        if self._guard is None:
            return action
        # The single retry counter. GRACE owns the loop, so GRACE counts;
        # Guard and strategy receive the value as an argument on every call.
        attempt = 1
        outcome = self._guard.evaluate(action, rules, observation, attempt=attempt)
        while True:
            match outcome:
                case ConfirmedAction(action=a):
                    return a
                case HumanSelectedAction(action=a):
                    return a
                case DefaultAction(action=a):
                    return a
                case Retrigger(violated=v, rejected_action=ra, observation=obs):
                    if (
                        self._retrigger_limit is not None
                        and attempt > self._retrigger_limit
                    ):
                        raise RetriggerLimitError(
                            f"Guard produced more than {self._retrigger_limit} "
                            f"consecutive Retrigger outcome(s) for a single "
                            f"action — the violation strategy composed into "
                            f"{type(self._guard).__name__} does not terminate. "
                            f"It must return a terminal outcome once `attempt` "
                            f"exceeds its declared `max_retrigger`; or adjust "
                            f"GRACE(max_retriggers_per_action=...)."
                        )
                    attempt += 1
                    # _validate_components paired the capability flags at
                    # construction, so this call is supported whenever the
                    # guard can produce a Retrigger outcome.
                    action = self._dmm.rethink(v, ra, obs)
                    outcome = self._guard.evaluate(
                        action, rules, observation, attempt=attempt
                    )
                case _ as unreachable:
                    assert_never(unreachable)

    def stream_action(
        self, observation: ObsT
    ) -> ActionStream[ObsT, GuidingRulesT, ActionT]:
        """Start one action of a streaming DMM: observation in, the action in
        progress out (`grace.action_stream.ActionStream` — see there for how a
        run loop drives it).

        The SR infers; the call returns without waiting for the DMM, whose
        work happens as the pieces are pulled. An action the theory mandates
        exactly (`PrimitiveActionRequired`) is a stream of that one piece —
        the DMM is bypassed, as in `take_action`.

        An action still open from an earlier call is closed as superseded.
        """
        if self._decision_kind != "act_stream":
            raise UnsupportedCapabilityError(
                f"{type(self._dmm).__name__} makes single decisions (it "
                f"implements act(), not act_stream()): call take_action() "
                f"(check GRACE.streams)."
            )
        if self._stream is not None:
            self._stream._cancel("superseded")
        action_id, step = self._begin_action()
        inference = self._normalized(self._symbolic_reasoning.infer(observation))
        return self._open_stream(action_id, step, observation, inference)

    def _open_stream(
        self,
        action_id: str,
        step: int,
        observation: ObsT,
        inference: InferenceOutcome[GuidingRulesT],
        predecessor: str | None = None,
    ) -> ActionStream[ObsT, GuidingRulesT, ActionT]:
        def record(fields: dict[str, Any]) -> None:
            # A hook: a bare DMM in the slot (no skeleton) records nothing.
            call_hook(
                self._dmm, "record_action_event", fields, action_id=action_id, step=step
            )

        source: Literal["dmm", "primitive"]
        match inference:
            case PrimitiveActionRequired(action=primitive_action):
                # Same trust boundary as in take_action: forwarded as-is.
                source = "primitive"

                def open_source(newest: ObsT) -> Iterator[ActionT]:
                    return iter([cast(ActionT, primitive_action)])

            case RuleGuidance(rules=rules):
                source = "dmm"

                def open_source(newest: ObsT) -> Iterator[ActionT]:
                    return self._dmm.act_stream(rules, newest)

            case _ as unreachable:
                assert_never(unreachable)
        stream: ActionStream[ObsT, GuidingRulesT, ActionT] = ActionStream(
            action_id=action_id,
            step=step,
            outcome=inference,
            observation=observation,
            open_source=open_source,
            source=source,
            record=record,
            reassess=self._reassess,
            predecessor=predecessor,
        )
        self._stream = stream
        return stream

    def _reassess(
        self,
        stream: ActionStream[ObsT, GuidingRulesT, ActionT],
        observation: ObsT,
    ) -> Reassessment[ObsT, GuidingRulesT, ActionT]:
        """The coordination behind `ActionStream.observe`: the SR re-checks
        (and overrules), then the DMM is shown the observation (and decides
        for itself)."""
        sr = self._symbolic_reasoning
        # The re-check belongs to the action it is made for.
        call_hook(sr, "begin_action", stream.action_id, stream.step)
        infer = sr.reinfer if supports(sr, "reinfer") else sr.infer
        inference = self._normalized(infer(observation))
        # Changed = not equal. For the horty module: a different set of
        # binding reasons (its rules come sorted). A custom SR must return
        # rules that compare equal when the requirements are the same.
        if inference != stream.outcome:
            stream._cancel("requirements_changed")
            return Reassessment(
                "requirements_changed", self._succeed(stream, observation, inference)
            )
        continued, reacts = stream._show_to_dmm(observation)
        stream._record(
            {"kind": "observation_shown", "continued": continued, "dmm_reacts": reacts}
        )
        if continued:
            return Reassessment("continued")
        stream._cancel("dmm")
        return Reassessment("dmm", self._succeed(stream, observation, inference))

    def _succeed(
        self,
        cancelled: ActionStream[ObsT, GuidingRulesT, ActionT],
        observation: ObsT,
        inference: InferenceOutcome[GuidingRulesT],
    ) -> ActionStream[ObsT, GuidingRulesT, ActionT]:
        """The action after a cancelled one, under the inference just made —
        the SR is not asked twice about the same observation."""
        action_id, step = self._begin_action()
        return self._open_stream(
            action_id, step, observation, inference, predecessor=cancelled.action_id
        )
