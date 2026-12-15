import hashlib
import json
import logging
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from grace._capabilities import (
    LogSink,
    call_hook,
    require,
    seed_components,
    supports,
    wrap_sink,
)
from grace.symbolic_reasoning.display_record import (
    REASONING_STEPS,
    REASONING_THEORY,
)
from grace.symbolic_reasoning.grounding_protocol import Grounding
from grace.symbolic_reasoning.horty.engines.base import InferenceEngine
from grace.symbolic_reasoning.horty.engines.registry import get_engine
from grace.symbolic_reasoning.horty.engines.resolution import StepResolution
from grace.symbolic_reasoning.horty.logic._defaults import (
    DEFAULT_ENGINE,
    DEFAULT_REPRESENTATION,
    DEFAULT_UPDATE_PROCEDURE,
)
from grace.symbolic_reasoning.horty.logic.builder.base import (
    GroundedReason,
    HortyTheory,
    Reason,
    derive_reason_id,
)
from grace.symbolic_reasoning.horty.logic.conflict_checker import ConflictChecker
from grace.symbolic_reasoning.horty.logic.exceptions import (
    GroundingMissingActionError,
)
from grace.symbolic_reasoning.horty.logic.reasoning_logic import ReasoningLogic
from grace.symbolic_reasoning.horty.update.base import UpdateProcedure
from grace.symbolic_reasoning.horty.update.registry import get_update_procedure
from grace.symbolic_reasoning.outcome import (
    InferenceOutcome,
    PrimitiveActionRequired,
    RuleGuidance,
)

logger = logging.getLogger(__name__)

# Which grounding declaration fills which operator field's dropdown: a
# grounding that publishes the closed lists of premises / conclusions it can
# ground (plain attributes) turns those form fields into choices.
_FIELD_OPTIONS = {"premise": "premises", "conclusion": "conclusions"}


def _noop(
    payload: Any, *, channel: str | None = None, emitter: str | None = None
) -> None:
    pass


def _canonical_key(r: Reason) -> tuple[str, str]:
    """Deterministic reason order (mirrors the engine's enumeration order) —
    the stable base for a view's rho/delta tag numbering."""
    return (r.id, str(r))


class ReasoningModule:
    """Horty's prioritized default logic reasoning module.

    Takes raw observations from GRACE and produces binding rules. Internally:
      1. Calls its user-provided `Grounding` (passed as `grounding`)
         to extract groundings from the observation.
      2. Delegates inference to the engine.
      3. Emits its reasoning through the one log-sink seam: the theory dict
         (lane `REASONING_THEORY`) at the change sites — sink wiring and
         `update()` — the step summary dict (lane `REASONING_STEPS`, the
         engine's authoritative verdict) at the end of each `infer()`, and a
         `binding_requirements` event like any other component. Dict shapes:
         `grace.symbolic_reasoning.display_record`.
    """

    def __init__(
        self,
        theory_path: str | Path,
        conflict_checker: ConflictChecker,
        grounding: Callable[[HortyTheory], Grounding[Any, frozenset[GroundedReason]]],
        representation: str = DEFAULT_REPRESENTATION,
        engine: str | None = None,
        update_procedure: str | None = None,
    ) -> None:
        """`grounding` is the *class* (or a factory) of your grounding —
        this backend constructs it with the loaded `HortyTheory`. The Callable
        annotation states that contract statically; it is Horty-specific and not
        part of the shared `Grounding` protocol.
        """
        self._logic = ReasoningLogic(theory_path, representation=representation)
        # Provenance + lineage of the emitted theory records (see
        # display_record): (theory_id, parent, source), recomputed at the two
        # CHANGE sites (load, update) and reused verbatim by re-emissions.
        self._theory_source = f"file:{Path(theory_path).name}"
        self._lineage: tuple[str, str | None, str] | None = None
        if not callable(grounding):
            hint = (
                " You passed a Grounding instance — pass the class "
                "itself; ReasoningModule constructs it with the loaded theory."
                if supports(grounding, "get_facts")
                else ""
            )
            raise TypeError(
                f"grounding must be a class (or factory) taking the "
                f"loaded theory; got {type(grounding).__name__!r}.{hint}"
            )
        self._grounding = grounding(self._logic.theory)
        require(
            self._grounding,
            "get_facts",
            f"grounding produced {type(self._grounding).__name__!r}, "
            f"which does not implement the Grounding protocol "
            f"(missing get_facts).",
        )
        # Hook: a grounding that can follow the LIVE theory reads it through
        # this module from now on — so reasons added by update() or a
        # restored theory ground in the very next decision (unbound, it keeps
        # the construction-time snapshot).
        call_hook(self._grounding, "bind_theory_source", self)
        self._log_event: LogSink = _noop
        # Episode-step bookkeeping for the step-summary emissions: 1-based
        # counter; `mark_revision` makes the next emission REUSE its number
        # (a feedback-triggered recompute revises the pending decision).
        self._episode_step = 0
        self._revise = False
        # Cached result of the last infer() — read by update() to prioritize a
        # new reason over the current binding. None until the first infer().
        self._last_resolution: StepResolution | None = None
        engine_cls = get_engine(engine or DEFAULT_ENGINE)
        # The engine enforces the built-in "distinct primitive actions conflict"
        # rule itself (see StandardInferenceEngine._conflicted), so the user's
        # checker is passed through unwrapped — the seed reaches it natively.
        self._engine: InferenceEngine = engine_cls(conflict_checker)
        procedure_cls = get_update_procedure(
            update_procedure or DEFAULT_UPDATE_PROCEDURE
        )
        self._update_procedure: UpdateProcedure = procedure_cls()

    def set_log_sink(self, sink: LogSink) -> None:
        """Receive the SDK log sink; forward it to subcomponents (wrapped with
        their slot names, so attribution accumulates: `sr.inference_engine`,
        …), then emit the loaded theory — sink wiring is the first of the
        theory's two change sites (the other is `update()`)."""
        self._log_event = sink
        for segment, component in (
            ("inference_engine", self._engine),
            ("grounding", self._grounding),
            ("update_procedure", self._update_procedure),
        ):
            call_hook(component, "set_log_sink", wrap_sink(sink, segment))
        self._emit_theory(change_source=self._theory_source)

    def set_seed(self, seed: int) -> None:
        """Forward the seed to every subcomponent that supports seeding."""
        seed_components(seed, self._engine, self._grounding, self._update_procedure)

    def infer(self, observation: Any) -> InferenceOutcome[list[Reason]]:
        """Ground the observation, delegate to the engine, classify the binding
        requirements, push a binding_requirements event.

        Returns an inference-outcome variant (see `grace.symbolic_reasoning`):
        `RuleGuidance` normally; `PrimitiveActionRequired` when a binding
        requirement is a reason with a `primitive_action` field.
        """
        groundings: frozenset[GroundedReason] = self._grounding.get_facts(observation)
        self._check_actions_grounded(groundings)
        resolution = self._engine.infer(groundings, self._logic.theory)
        # Cache the step result so update() can prioritize over the current
        # binding without re-inferring (see `update`).
        self._last_resolution = resolution
        # Canonical order (matches the engine's prior sorted() return), so the
        # DMM-facing rules list is deterministic.
        requirements = sorted(resolution.binding, key=lambda r: (r.id, str(r)))
        if self._revise:
            self._revise = False  # recompute: the summary reuses its number
        else:
            self._episode_step += 1
        self._log_event(self._step_dict(resolution), channel=REASONING_STEPS)
        outcome = self._classify(requirements)
        self._log_event(
            {
                "kind": "binding_requirements",
                "outcome": (
                    "primitive_action"
                    if isinstance(outcome, PrimitiveActionRequired)
                    else "rules"
                ),
                "requirements": [
                    {
                        "id": r.id,
                        "premise": str(r.premise),
                        "conclusion": str(r.conclusion),
                    }
                    for r in requirements
                ],
            }
        )
        return outcome

    def _check_actions_grounded(self, groundings: frozenset[GroundedReason]) -> None:
        """Guardrail: a reason whose theory template declares a `primitive_action`
        must be grounded WITH one. The grounding owns instantiation, so arriving
        with `primitive_action=None` is a contract violation (the action would
        silently never fire) — raise instead of tolerate."""
        templated = {
            r.id: r
            for r in self._logic.theory.reasons
            if getattr(r, "primitive_action", None) is not None
        }
        for gr in groundings:
            if (
                gr.reason_id in templated
                and getattr(gr, "primitive_action", None) is None
            ):
                label = getattr(templated[gr.reason_id], "name", None) or gr.reason_id
                raise GroundingMissingActionError(
                    f"Grounding of reason {label!r} carries no primitive_action, "
                    f"but its theory reason declares one. The grounding module "
                    f"must instantiate and put the action on the GroundedReason "
                    f"(see Grounding.get_facts)."
                )

    def _classify(self, requirements: list[Reason]) -> InferenceOutcome[list[Reason]]:
        """Surface a mandated action when any binding requirement carries one.

        A primitive-action reason is an ordinary reason to the engine; it may
        co-bind with other reasons. The action is read straight off the binding
        reason (the grounding put it there). The engine's built-in rule makes
        distinct actions conflict, so a conflict-free binding set holds at most
        one *distinct* action — any primitive present agrees on the action.
        """
        primitives = [
            r for r in requirements if getattr(r, "primitive_action", None) is not None
        ]
        if not primitives:
            return RuleGuidance(rules=requirements)
        # Deterministic representative (for `reason`/logging) when several
        # reasons mandate the same action.
        chosen = min(primitives, key=lambda r: r.id)
        action = chosen.primitive_action
        # Guaranteed by the engine's built-in rule: distinct actions conflict, so
        # they cannot share a conflict-free binding scenario. Compared with `==`
        # (not a set) since action values may be unhashable (e.g. dicts).
        # Defensive — a failure here is an internal invariant bug.
        assert all(r.primitive_action == action for r in primitives), (
            "distinct primitive actions co-bound (conflict-rule invariant violated)"
        )
        return PrimitiveActionRequired(action=action, reason=chosen, rules=requirements)

    @property
    def theory(self) -> HortyTheory:
        return self._logic.theory

    def convert(self, representation: str) -> object:
        """Forward to ReasoningLogic — used by Guard to get the theory in a specific form."""
        return self._logic.convert(representation)

    def mark_revision(self) -> None:
        """The next step emission revises the current episode step — same
        number, summary replaces the shown one. Called (via the skeleton) by
        loops that re-decide the same episode step after operator feedback.
        A no-op before the first inference."""
        if self._episode_step > 0:
            self._revise = True

    def reset_episode(self) -> None:
        """Re-arm for a fresh run (called via the skeleton by the window's
        restart path, after the store opened a new run): episode numbering
        restarts at 1 and the theory is re-emitted so the new run carries its
        scaffold record."""
        self._episode_step = 0
        self._revise = False
        self._emit_theory()

    def _emit_theory(self, change_source: str | None = None) -> None:
        """Emit the theory record, stamped with provenance + lineage.

        `change_source` marks a CHANGE site ("file:<name>" at sink wiring,
        "update" after update()): the content hash `theory_id` is recomputed,
        `parent` becomes the previous version's id (None for the first), and
        `source` records what produced this version. A plain re-emission
        (reset_episode re-publishing into a fresh run) reuses the stored
        triple unchanged — same content, same identity, visibly the same
        version. Recorded facts instead of reconstructed ones: without these
        fields, provenance needs a seq-join against update events, and the
        step==-1 shortcut is ambiguous for pre-first-decision updates.
        """
        body = self._theory_dict()
        if change_source is not None or self._lineage is None:
            canonical = json.dumps(body, sort_keys=True)
            theory_id = "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()
            parent = self._lineage[0] if self._lineage is not None else None
            self._lineage = (
                theory_id,
                parent,
                change_source if change_source is not None else self._theory_source,
            )
        body["theory_id"], body["parent"], body["source"] = self._lineage
        self._log_event(body, channel=REASONING_THEORY)

    def _theory_dict(self) -> dict[str, Any]:
        """The theory dict (see `display_record`): all reasons in canonical
        order + the declared priorities. str()/getattr only — representation-
        agnostic."""
        theory = self._logic.theory
        return {
            "reasons": [
                {
                    "id": r.id,
                    "name": getattr(r, "name", None),
                    "premise": str(r.premise),
                    "conclusion": str(r.conclusion),
                    "metadata": dict(getattr(r, "metadata", None) or {}),
                    "primitive_action": getattr(r, "primitive_action", None),
                }
                for r in sorted(theory.reasons, key=_canonical_key)
            ],
            "priorities": sorted(
                ({"higher": p.higher, "lower": p.lower} for p in theory.priorities),
                key=lambda p: (p["higher"], p["lower"]),
            ),
        }

    def _step_dict(self, resolution: StepResolution) -> dict[str, Any]:
        """The step summary dict (see `display_record`): the engine's own
        verdict, serialized — per-instance statuses, operative priorities.
        Consumers never reconstruct conclusions from the fine events."""
        declared = {(p.higher, p.lower) for p in self._logic.theory.priorities}
        instances = []
        for t in sorted(resolution.triggered, key=_canonical_key):
            verdict = resolution.verdict_for(t)
            if verdict is None:  # pragma: no cover — triggered implies verdict
                continue
            instances.append(
                {
                    "reason_id": t.id,
                    "premise": str(t.premise),
                    "conclusion": str(t.conclusion),
                    "status": verdict.status,
                    "overridden_by": sorted(verdict.overridden_by),
                    "tied_with": sorted(verdict.tied_with),
                }
            )
        return {
            "episode_step": self._episode_step,
            "instances": instances,
            "operative_overrides": [
                {
                    "higher": higher,
                    "lower": lower,
                    "declared": (higher, lower) in declared,
                }
                for higher, lower in sorted(resolution.operative_overrides)
            ],
            "operative_edges": [
                list(edge) for edge in sorted(resolution.operative_edges)
            ],
        }

    @property
    def has_inferred(self) -> bool:
        """Whether any inference has run (i.e. a current binding exists).
        Before it, `update()` adds a reason without prioritization."""
        return self._last_resolution is not None

    @property
    def update_fields(self) -> list[dict[str, Any]] | None:
        """The operator form for `update()`: the representation's operator
        fields (premise, conclusion, optional name), each turned into a
        choice where the grounding publishes the closed list for it
        (`premises` / `conclusions`); free text otherwise. None when the
        representation builds no reasons from records — no form to offer."""
        declared = self._logic.operator_fields
        if declared is None:
            return None
        fields = [dict(f) for f in declared]
        for f in fields:
            options = getattr(self._grounding, _FIELD_OPTIONS.get(f["key"], ""), None)
            if options:
                f["options"] = [str(o) for o in options]
        return fields

    def update(self, reason: Reason | Mapping[str, Any]) -> Reason:
        """Add a reason to the theory and prioritize it over the current binding obligations.

        `reason` is a reason object of this representation or a reason
        RECORD — the shape of a theory-file reason entry (`premise`,
        `conclusion`, optional `name` / `primitive_action` / `metadata`),
        validated and built by the representation (`MalformedTheoryError` on
        invalid input). Returns the reason that was integrated.

        Before the first inference there is no binding: the reason is added
        without prioritization (see `update/standard.py`).

        Raises CyclicPriorityError if prioritizing `reason` would invert an
        existing priority (the theory already ranks a binding reason above it) —
        see the known-limitation note in `update/standard.py`; the resolution
        policy for this case is an open design decision.
        """
        built: Reason = (
            self._logic.reason_from_record(self._named(reason))  # validated first
            if isinstance(reason, Mapping)
            else reason
        )
        theory = self._logic.theory
        # The binding scenario from the last infer(); None if none has run yet.
        binding = (
            self._last_resolution.binding if self._last_resolution is not None else None
        )
        new_theory = self._update_procedure.update(theory, built, binding)
        self._logic.update(new_theory)
        self._emit_theory(change_source="update")  # the second change site
        return built

    def _named(self, record: Mapping[str, Any]) -> Mapping[str, Any]:
        """A record without a name gets the grounding's short name for its
        premise (`premise_names`, if published), made unique against the
        live theory's other rules ("-2", "-3", …); without one the
        representation derives a name itself."""
        if str(record.get("name") or "").strip():
            return record
        premise = str(record.get("premise") or "").strip()
        base = (getattr(self._grounding, "premise_names", None) or {}).get(premise)
        if not base:
            return record
        own_id = derive_reason_id(premise, str(record.get("conclusion") or "").strip())
        taken = {
            getattr(r, "name", None)
            for r in self._logic.theory.reasons
            if r.id != own_id
        }
        name, n = base, 2
        while name in taken:
            name, n = f"{base}-{n}", n + 1
        return {**record, "name": name}

    @property
    def supports_replace_theory(self) -> bool:
        """Whether this module can swap in a whole theory from a stored
        record (`replace_theory`) — requires the representation's builder to
        round-trip records (the nl builder does)."""
        return self._logic.supports_from_record

    def replace_theory(self, record: Any) -> None:
        """Validate a stored theory RECORD and swap it in WHOLE — the
        restore path (load an earlier `reasoning_theory` row back into the
        live agent), the third change site after load and `update()`.

        Validation is MANDATORY and runs before the swap — the record is
        data, possibly edited ("was valid when written" is not "is valid
        now"): structural rebuild plus the same validator as a file load
        (duplicates, empty texts, unresolvable priority references, cycles).
        A failing record raises and THE ACTIVE THEORY IS UNTOUCHED.

        On success the engine's cached step result is dropped (the old
        binding is meaningless under the swapped theory; the caller owns the
        revision gesture, exactly as with `update()`), and the theory record
        is re-emitted with `source: "restore"` — its content-hash
        `theory_id` PROVES bit-identical restoration when the record was a
        stored version, and `parent` points at the version it replaced.
        """
        theory = self._logic.from_record(record)  # validated BEFORE the swap
        self._logic.update(theory)
        self._last_resolution = None
        self._emit_theory(change_source="restore")
