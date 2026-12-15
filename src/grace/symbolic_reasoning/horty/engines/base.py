from abc import ABC, abstractmethod
from typing import Any

from grace._capabilities import LogSink, call_hook, seed_components, wrap_sink
from grace.symbolic_reasoning.horty.engines.resolution import StepResolution
from grace.symbolic_reasoning.horty.logic.builder.base import (
    GroundedReason,
    HortyTheory,
)
from grace.symbolic_reasoning.horty.logic.conflict_checker import ConflictChecker


def _noop(
    payload: Any, *, channel: str | None = None, emitter: str | None = None
) -> None:
    pass


class InferenceEngine(ABC):
    """Inference engines receive a user-provided `ConflictChecker` at construction.

    Subclasses must call `super().__init__(conflict_checker)`. The base stores it
    as `self._conflict_checker`.

    Two structural capabilities are provided by the base (see `grace._capabilities`):
      - `set_log_sink(sink)` — engines emit backend-specific events (conflicts
        detected, resolution choices, etc.) through `self._log_event`, which starts
        as a no-op and is wired by `ReasoningModule.set_log_sink` when the module
        is assembled into an `SRSkeleton`.
      - `set_seed(seed)` — forwards the seed to the conflict checker if it is
        seedable. Engines with internal randomness should override this, seed
        their own RNG, and call `super().set_seed(seed)`.
    """

    def __init__(self, conflict_checker: ConflictChecker) -> None:
        self._conflict_checker = conflict_checker
        self._log_event: LogSink = _noop

    def set_log_sink(self, sink: LogSink) -> None:
        """Receive the SDK log sink; engine events are emitted through it.

        Forwarded to the conflict checker if it declares `set_log_sink`
        (mirroring `set_seed` below — the checker is a user-provided component
        and guide.md promises the sink reaches components wherever they sit in
        the assembly; e.g. a checker logging its construction-time
        classification, NOT per-`conflicted()` events, which must stay
        side-effect-free).
        """
        self._log_event = sink
        call_hook(
            self._conflict_checker, "set_log_sink", wrap_sink(sink, "conflict_checker")
        )

    def set_seed(self, seed: int) -> None:
        """Forward the seed to the conflict checker if it is seedable.

        Engines with internal randomness should override, seed their own RNG,
        and call `super().set_seed(seed)`.
        """
        seed_components(seed, self._conflict_checker)

    @abstractmethod
    def infer(
        self, groundings: frozenset[GroundedReason], theory: HortyTheory
    ) -> StepResolution:
        """Run inference over the grounded reasons and return the step's result.

        The returned `StepResolution` object is defined in `resolution.py`.
        """
        ...
