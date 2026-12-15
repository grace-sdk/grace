import logging

from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory

logger = logging.getLogger(__name__)


class ReasonBasedValidator:
    def validate(self, theory: HortyTheory) -> None:
        self._check_well_formedness(theory)
        self._check_acyclicity(theory)
        self._check_redundancy(theory)

    def _check_well_formedness(self, theory: HortyTheory) -> None:
        from grace.symbolic_reasoning.horty.logic.exceptions import MalformedTheoryError

        reason_ids = {r.id for r in theory.reasons}

        # Duplicate IDs
        seen: set[str] = set()
        for r in theory.reasons:
            if r.id in seen:
                raise MalformedTheoryError(f"Duplicate reason ID: {r.id!r}")
            seen.add(r.id)

        # Empty premise or conclusion
        for r in theory.reasons:
            if not str(r.premise).strip():
                raise MalformedTheoryError(f"Reason {r.id!r} has an empty premise")
            if not str(r.conclusion).strip():
                raise MalformedTheoryError(f"Reason {r.id!r} has an empty conclusion")

        # Unknown reason IDs in priorities
        for p in theory.priorities:
            if p.higher not in reason_ids:
                raise MalformedTheoryError(
                    f"Priority references unknown reason ID: {p.higher!r}"
                )
            if p.lower not in reason_ids:
                raise MalformedTheoryError(
                    f"Priority references unknown reason ID: {p.lower!r}"
                )

    def _check_acyclicity(self, theory: HortyTheory) -> None:
        from grace.symbolic_reasoning.horty.logic.exceptions import CyclicPriorityError

        for p in theory.priorities:
            if p.higher == p.lower:
                raise CyclicPriorityError(
                    f"Self-referential priority: {p.higher!r} is prioritized over itself"
                )

        graph: dict[str, list[str]] = {r.id: [] for r in theory.reasons}
        for p in theory.priorities:
            if p.higher in graph:
                graph[p.higher].append(p.lower)

        # Report loops by reason name where the builder provides one; ids are
        # uuid5 hashes and useless for locating the offending declarations.
        label = {r.id: getattr(r, "name", None) or r.id for r in theory.reasons}

        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {node: WHITE for node in graph}
        path: list[str] = []

        def dfs(node: str) -> list[str] | None:
            """Return the loop as a node path (entry node repeated at the end),
            or None if no cycle is reachable from `node`."""
            color[node] = GRAY
            path.append(node)
            for neighbor in graph.get(node, []):
                if color.get(neighbor) == GRAY:
                    return [*path[path.index(neighbor) :], neighbor]
                if color.get(neighbor) == WHITE:
                    cycle = dfs(neighbor)
                    if cycle is not None:
                        return cycle
            path.pop()
            color[node] = BLACK
            return None

        for node in list(graph):
            if color[node] == WHITE:
                cycle = dfs(node)
                if cycle is not None:
                    loop = " > ".join(label.get(n, n) for n in cycle)
                    raise CyclicPriorityError(
                        f"Priority relation contains a cycle: {loop}. "
                        f"Priorities chain transitively, so this loop makes "
                        f"every reason in it outrank itself."
                    )

    def _check_redundancy(self, theory: HortyTheory) -> None:
        seen: dict[tuple[str, str], str] = {}
        for r in theory.reasons:
            key = (str(r.premise), str(r.conclusion))
            if key in seen:
                logger.warning(
                    "Redundant reasons: %r and %r share the same premise and conclusion",
                    seen[key],
                    r.id,
                )
            else:
                seen[key] = r.id
