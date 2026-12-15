import random
from collections.abc import Iterator
from itertools import combinations
from typing import Any

from grace._log_format import describe_reason
from grace.symbolic_reasoning.horty.engines.base import InferenceEngine
from grace.symbolic_reasoning.horty.engines.registry import register
from grace.symbolic_reasoning.horty.engines.resolution import (
    ReasonVerdict,
    StepResolution,
)
from grace.symbolic_reasoning.horty.logic.builder.base import (
    GroundedReason,
    HortyTheory,
    Reason,
)
from grace.symbolic_reasoning.horty.logic.conflict_checker import ConflictChecker
from grace.symbolic_reasoning.horty.logic.exceptions import (
    ConflictCheckerError,
    UnknownReasonIdError,
)


def _canonical_key(r: Reason) -> tuple[str, str]:
    """Process-independent sort key. Reason ids are unique in well-formed theories;
    str(r) breaks ties defensively if they aren't (the NL path does not validate
    id uniqueness), so ordering never falls back to set-iteration order."""
    return (r.id, str(r))


def _scenario_ids(scenario: frozenset[Reason]) -> list[str]:
    """A scenario as its sorted reason ids — the log representation. The full
    premise/conclusion per id is available from the conflict events in the
    same log."""
    return sorted(r.id for r in scenario)


class StandardInferenceEngine(InferenceEngine):
    """Prioritized default logic inference — Horty's algorithm.

    Scenario selection is stateful (*graded commitment inertia*): the previous
    resolution is kept while it remains a proper scenario of the currently
    triggered reasons. When it is invalidated, the engine re-solves, preferring
    proper scenarios that share the most reasons with the previous commitment;
    only ties between equally close candidates are broken randomly. The RNG is
    engine-local — seed it via `set_seed` (wired through `GRACE(seed=...)`),
    which also resets the commitment so behavior restarts as from a fresh engine.

    Complexity — exponential in the *triggered* set, by design:
    re-resolution enumerates every non-empty subset of the triggered reasons
    (`_powerset`) and tests each with O(n²) pairwise conflict checks, so one
    infer() costs on the order of 2^n · n² `ConflictChecker.conflicted()` calls,
    where n is the number of reasons grounded for *this* observation — not the
    theory size. Theories can be arbitrarily large as long as few reasons
    trigger simultaneously. In most real-world deployments, this will be no problem.
    """

    def __init__(self, conflict_checker: ConflictChecker) -> None:
        super().__init__(conflict_checker)
        self._rng: random.Random = random.Random()
        self._binding_obligations: frozenset[Reason] | None = None
        self._conflicts: frozenset[frozenset[Reason]] | None = None

    # ---- InferenceEngine interface ----

    def set_seed(self, seed: int) -> None:
        """Re-seed the tie-breaking RNG and clear the commitment cache."""
        self._rng = random.Random(seed)
        self._binding_obligations = None
        self._conflicts = None
        super().set_seed(seed)

    def infer(
        self, groundings: frozenset[GroundedReason], theory: HortyTheory
    ) -> StepResolution:
        theory_ids = {r.id for r in theory.reasons}
        unknown = {gr.reason_id for gr in groundings} - theory_ids
        if unknown:
            raise UnknownReasonIdError(
                f"Grounding produced reason_id(s) not present in theory: "
                f"{sorted(unknown)}. Check that get_facts() returns GroundedReasons "
                f"whose reason_id matches an entry in theory.reasons."
            )
        triggered = frozenset(gr.to_reason() for gr in groundings)

        # Push conflict events for each pair of triggered reasons that conflict,
        # along with priority-based resolution info from the theory.
        self._emit_conflicts(triggered, theory)

        # Commitment inertia: reuse the previous resolution iff it is still a
        # proper scenario of the *current* triggered set — the same predicate
        # full enumeration uses, so the cache can never return a scenario that
        # enumeration would reject.
        if (
            self._binding_obligations is not None
            and self._binding_obligations <= triggered
            and self._is_binding(self._binding_obligations, triggered, theory)
        ):
            self._emit_selection(
                mode="reused",
                chosen=_scenario_ids(self._binding_obligations),
                candidates=[],
                rejected_by_distance=[],
                prior=None,
                random_draw=False,
            )
            return self._build_resolution(triggered, theory)

        prior = self._binding_obligations
        proper_scenarios = [
            s
            for s in self._powerset(triggered)
            if self._is_binding(s, triggered, theory)
        ]
        if not proper_scenarios:
            self._binding_obligations = None
            self._emit_selection(
                mode="none",
                chosen=[],
                candidates=[],
                rejected_by_distance=[],
                prior=_scenario_ids(prior) if prior is not None else None,
                random_draw=False,
            )
            return self._build_resolution(triggered, theory)
        # Minimal-change re-resolution: prefer scenarios sharing the most
        # reasons with the invalidated prior commitment.
        rejected: list[frozenset[Reason]] = []
        if prior is not None:
            best = max(len(s & prior) for s in proper_scenarios)
            rejected = [s for s in proper_scenarios if len(s & prior) != best]
            proper_scenarios = [s for s in proper_scenarios if len(s & prior) == best]
        binding = self._rng.choice(proper_scenarios)
        self._binding_obligations = binding
        self._emit_selection(
            mode="drawn",
            chosen=_scenario_ids(binding),
            candidates=[_scenario_ids(s) for s in proper_scenarios],
            rejected_by_distance=[_scenario_ids(s) for s in rejected],
            prior=_scenario_ids(prior) if prior is not None else None,
            random_draw=len(proper_scenarios) > 1,
        )
        return self._build_resolution(triggered, theory)

    def _emit_selection(
        self,
        mode: str,
        chosen: list[str],
        candidates: list[list[str]],
        rejected_by_distance: list[list[str]],
        prior: list[str] | None,
        random_draw: bool,
    ) -> None:
        """Emit one `scenario_selection` audit event per infer() call.

        Fields:
          mode                 — "reused" (prior commitment still proper, no
                                 enumeration), "drawn" (re-resolution), or
                                 "none" (no proper scenario exists).
          chosen               — the resulting scenario, as sorted reason ids.
          candidates           — the final tie-break set the draw was made from
                                 (chosen is always among them; empty on reuse).
          rejected_by_distance — proper scenarios passed over because they
                                 preserved less of the prior commitment.
          prior                — the invalidated prior commitment at
                                 re-resolution, or None if there was none.
          random_draw          — True iff the RNG actually decided (more than
                                 one candidate remained).

        Deliberately uncapped: candidate sets are worst-case exponential, but
        truncating them would undermine the audit claim, and runs producing
        pathological scenario counts fail in enumeration long before log size
        matters.
        """
        self._log_event(
            {
                "kind": "scenario_selection",
                "mode": mode,
                "chosen": chosen,
                "candidates": candidates,
                "rejected_by_distance": rejected_by_distance,
                "prior": prior,
                "random_draw": random_draw,
            }
        )

    def _emit_conflicts(
        self,
        triggered: frozenset[Reason],
        theory: HortyTheory,
    ) -> None:
        """Emit one `conflict` audit event per conflicting triggered pair, and
        record the pairs on `self._conflicts` — private working state that
        `_build_resolution` reads to assemble the returned `StepResolution`."""
        pairs: list[frozenset[Reason]] = []
        for a, b in combinations(sorted(triggered, key=_canonical_key), 2):
            if not self._conflicted(a, b):
                continue
            pairs.append(frozenset((a, b)))
            resolution: dict[str, Any]
            if self._dominates(a, b, theory):
                resolution = {
                    "winner": describe_reason(a),
                    "loser": describe_reason(b),
                    "by": "priority",
                }
            elif self._dominates(b, a, theory):
                resolution = {
                    "winner": describe_reason(b),
                    "loser": describe_reason(a),
                    "by": "priority",
                }
            else:
                resolution = {"winner": None, "loser": None, "by": "tie"}
            self._log_event(
                {
                    "kind": "conflict",
                    "conflicting_set": [describe_reason(a), describe_reason(b)],
                    "resolution": resolution,
                }
            )
        self._conflicts = frozenset(pairs)

    def _build_resolution(
        self, triggered: frozenset[Reason], theory: HortyTheory
    ) -> StepResolution:
        """Assemble the step's `StepResolution` from the engine's own working
        state — `self._binding_obligations`, `self._conflicts`, and
        `self._dominates` — so the domination/defeat rules have a single source
        and nothing is re-derived downstream. Called at each `infer()` return
        (binding is known by then)."""
        binding = self._binding_obligations or frozenset()
        conflicts = self._conflicts or frozenset()

        # Per-instance verdict. A non-binding reason is "defeated" when a binding
        # reason both dominates AND conflicts with it (overridden by priority),
        # else "tie" (it lost the tie-break — a different draw could have bound
        # it). Requiring conflict, not just domination, is the faithful rule the
        # engine's `_defeated` uses.
        verdicts: dict[Reason, ReasonVerdict] = {}
        for t in sorted(triggered, key=_canonical_key):
            if t in binding:
                verdicts[t] = ReasonVerdict(
                    status="binding",
                    overridden_by=frozenset(),
                    tied_with=frozenset(),
                )
                continue
            overridden_by = frozenset(
                b.id
                for b in binding
                if frozenset((t, b)) in conflicts and self._dominates(b, t, theory)
            )
            if overridden_by:
                verdicts[t] = ReasonVerdict(
                    status="defeated",
                    overridden_by=overridden_by,
                    tied_with=frozenset(),
                )
            else:
                tied_with = frozenset(
                    b.id for b in binding if frozenset((t, b)) in conflicts
                )
                verdicts[t] = ReasonVerdict(
                    status="tie", overridden_by=frozenset(), tied_with=tied_with
                )

        # Overrides doing work this step: dominance pairs (over the transitive
        # closure) whose triggered instantiations conflict — so an override
        # inherited through a non-triggered intermediate counts too.
        instances_by_id: dict[str, list[Reason]] = {}
        for t in triggered:
            instances_by_id.setdefault(t.id, []).append(t)

        def _conflict_between(high_id: str, low_id: str) -> bool:
            highs = instances_by_id.get(high_id, [])
            lows = instances_by_id.get(low_id, [])
            return any(frozenset((hi, lo)) in conflicts for hi in highs for lo in lows)

        operative_overrides = frozenset(
            (hi, lo) for (hi, lo) in theory.dominance if _conflict_between(hi, lo)
        )

        # Which DECLARED edges depict those overrides: an edge is lit when it lies
        # on a declared path between an operative override's endpoints (so a
        # transitive override lights the whole chain, through grey intermediates).
        def _reaches(a: str, b: str) -> bool:
            return a == b or (a, b) in theory.dominance

        def _on_working_path(source: str, target: str) -> bool:
            return any(
                _reaches(hi, source) and _reaches(target, lo)
                for (hi, lo) in operative_overrides
            )

        operative_edges = frozenset(
            (p.higher, p.lower)
            for p in theory.priorities
            if _on_working_path(p.higher, p.lower)
        )

        return StepResolution(
            verdicts=verdicts,
            operative_overrides=operative_overrides,
            operative_edges=operative_edges,
        )

    # ---- algorithm internals ----

    def _is_binding(
        self,
        scenario: frozenset[Reason],
        all_reasons: frozenset[Reason],
        theory: HortyTheory,
    ) -> bool:
        outside = all_reasons - scenario
        if any(self._conflicted(a, b) for a in scenario for b in scenario if a != b):
            return False
        for reason in outside:
            if not any(self._conflicted(reason, s) for s in scenario):
                return False
        return not self._defeated(scenario, outside, theory)

    def _defeated(
        self, scenario: frozenset[Reason], other: frozenset[Reason], theory: HortyTheory
    ) -> bool:
        for reason in other:
            for member in scenario:
                if self._dominates(reason, member, theory) and self._conflicted(
                    reason, member
                ):
                    if not any(
                        self._dominates(counter, reason, theory) for counter in scenario
                    ):
                        return True
                    break
        return False

    def _dominates(self, a: Reason, b: Reason, theory: HortyTheory) -> bool:
        # Consults the transitive closure, not the declared pairs: a > b and
        # b > c must let a defeat c without an explicit a > c entry.
        return (a.id, b.id) in theory.dominance

    def _conflicted(self, a: Reason, b: Reason) -> bool:
        # Built-in rule (independent of the user checker): two reasons that both
        # mandate a concrete action whose values differ are conflicting. This is
        # what guarantees the binding set never holds two distinct primitive
        # actions — the user never has to encode it.
        pa = getattr(a, "primitive_action", None)
        pb = getattr(b, "primitive_action", None)
        if pa is not None and pb is not None and pa != pb:
            return True
        checker_name = type(self._conflict_checker).__name__
        try:
            result = self._conflict_checker.conflicted(a, b)
        except Exception as exc:
            raise ConflictCheckerError(
                f"{checker_name}.conflicted() raised {type(exc).__name__} "
                f"while comparing reasons {a.id!r} and {b.id!r}"
            ) from exc
        if not isinstance(result, bool):
            raise ConflictCheckerError(
                f"{checker_name}.conflicted() must return bool; "
                f"got {type(result).__name__} for reasons {a.id!r} and {b.id!r}"
            )
        return result

    def _powerset(self, reasons: frozenset[Reason]) -> Iterator[frozenset[Reason]]:
        """Yield all non-empty subsets of reasons, in a process-independent order.

        The canonical sort matters: frozenset iteration order depends on string
        hashes, which are salted per process (PYTHONHASHSEED) — unsorted, the
        seeded scenario choice would differ between runs despite the same seed.
        """
        rs = sorted(reasons, key=_canonical_key)
        return (
            frozenset(combo)
            for r in range(1, len(rs) + 1)
            for combo in combinations(rs, r)
        )


register("standard", StandardInferenceEngine)
