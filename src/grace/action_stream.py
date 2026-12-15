"""An action in progress — what `GRACE.stream_action` returns for a streaming DMM.

A streaming DMM delivers its action in pieces (the sentences of a reply, the
steps of a plan). `ActionStream` is the run loop's handle on such an action:

    stream = grace.stream_action(observation)
    for piece in stream:                 # the next piece, as the DMM has it
        ...deliver it...
    stream.complete()                    # once the LAST piece is delivered

While the action is open, every newer observation is forwarded to it:

    result = stream.observe(newer_observation)
    if result.cancelled:                 # the requirements changed, or the
        ...stop the delivery...          # DMM wants to decide again
        stream = result.successor

An action ends in exactly one of two ways: `complete()` — the run loop reports
that everything was delivered — or a cancellation. Running out of pieces does
NOT end it: pieces are handed over ahead of their delivery, and until the
delivery is over the reasoning must still be able to cancel the rest.

GRACE's account ends at the pieces handed over. Whether a piece reached the
world (was spoken, was executed) is the run loop's knowledge: it belongs on
the `observations` lane, like every other state of the environment.

Threading: the SDK starts no threads. One thread may wait in `next(stream)`
while another calls `observe` / `cancel` / `complete`; a piece that arrives
after the action has ended is discarded, never handed over. There is one
consumer of the pieces — do not iterate one stream from two threads.
"""

import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, Literal

from grace._capabilities import call_hook
from grace._log_format import describe_rule
from grace._types import ActionT, GuidingRulesT, ObsT
from grace.exceptions import StreamStateError
from grace.symbolic_reasoning.outcome import InferenceOutcome

# Why an action ended early. `requirements_changed`: the SR's re-check on a
# newer observation (GRACE's decision — the DMM is not asked). `dmm`: the DMM
# was shown a newer observation and wants to decide again. `caller`: the run
# loop called `cancel()`. `superseded`: a new action was started while this
# one was still open. `error`: the DMM raised while producing a piece.
CancelReason = Literal["requirements_changed", "dmm", "caller", "superseded", "error"]

# What forwarding a newer observation led to (see `Reassessment`).
Verdict = Literal["continued", "requirements_changed", "dmm"]


class ActionStream(Generic[ObsT, GuidingRulesT, ActionT]):
    """One action in progress (see the module docstring). Created by GRACE
    only — `GRACE.stream_action`, or as the `successor` of a cancelled action.

    ActionT is the type of one PIECE.
    """

    def __init__(
        self,
        *,
        action_id: str,
        step: int,
        outcome: InferenceOutcome[GuidingRulesT],
        observation: ObsT,
        open_source: Callable[[ObsT], Iterator[ActionT]],
        source: Literal["dmm", "primitive"],
        record: Callable[[dict[str, Any]], None],
        reassess: Callable[
            ["ActionStream[ObsT, GuidingRulesT, ActionT]", ObsT],
            "Reassessment[ObsT, GuidingRulesT, ActionT]",
        ],
        predecessor: str | None = None,
    ) -> None:
        self._action_id = action_id
        self._step = step
        self._outcome = outcome
        # The DMM is not called here: its work happens as pieces are pulled.
        self._open_source = open_source
        # What the DMM will start from: the newest observation forwarded
        # before its first piece is requested (see `_show_to_dmm`).
        self._observation = observation
        self._started = False
        self._source: Iterator[ActionT] | None = None
        self._record = record
        self._reassess = reassess
        self._lock = threading.Lock()
        self._state: Literal["open", "completed", "cancelled"] = "open"
        self._cancel_reason: CancelReason | None = None
        self._exhausted = False
        self._pulling = False
        self._pieces: list[ActionT] = []
        started: dict[str, Any] = {
            "kind": "action_started",
            "rules": [describe_rule(r) for r in outcome.rules],
            # "primitive": the theory mandated the action — the DMM is bypassed.
            "source": source,
        }
        if predecessor is not None:
            # This action continues from the re-check that cancelled
            # `predecessor`: the inference it runs under is logged there.
            started["predecessor"] = predecessor
        self._record(started)

    # ---- what the action is ----

    @property
    def action_id(self) -> str:
        return self._action_id

    @property
    def step(self) -> int:
        return self._step

    @property
    def outcome(self) -> InferenceOutcome[GuidingRulesT]:
        """The inference this action runs under — what a re-check is compared with."""
        return self._outcome

    @property
    def rules(self) -> GuidingRulesT:
        """The binding requirements this action runs under."""
        return self._outcome.rules

    @property
    def pieces(self) -> tuple[ActionT, ...]:
        """The pieces handed over so far."""
        with self._lock:
            return tuple(self._pieces)

    # ---- where it stands ----

    @property
    def is_open(self) -> bool:
        """Neither completed nor cancelled: newer observations still apply."""
        return self._state == "open"

    @property
    def exhausted(self) -> bool:
        """The DMM has no more pieces. The action is still open until the run
        loop calls `complete()`."""
        return self._exhausted

    @property
    def completed(self) -> bool:
        return self._state == "completed"

    @property
    def cancelled(self) -> bool:
        return self._state == "cancelled"

    @property
    def cancel_reason(self) -> CancelReason | None:
        return self._cancel_reason

    # ---- the pieces ----

    def __iter__(self) -> "ActionStream[ObsT, GuidingRulesT, ActionT]":
        return self

    def __next__(self) -> ActionT:
        """The next piece; blocks until the DMM has it. Ends (StopIteration)
        when the DMM has no more pieces or the action has ended."""
        with self._lock:
            if self._state != "open" or self._exhausted:
                raise StopIteration
            self._pulling = True
            self._started = True
            observation = self._observation
        try:
            if self._source is None:
                self._source = self._open_source(observation)
            piece = next(self._source)
        except StopIteration:
            with self._lock:
                self._pulling = False
                self._exhausted = True
                if self._state != "open":
                    self._close_source()
            raise
        except BaseException:
            with self._lock:
                self._pulling = False
            self._cancel("error")
            raise
        with self._lock:
            self._pulling = False
            if self._state != "open":
                # Ended while the DMM was still working on this piece: it is
                # discarded, and the source is released now that it is idle.
                self._close_source()
                raise StopIteration
            self._record({"kind": "piece", "index": len(self._pieces), "piece": piece})
            self._pieces.append(piece)
        return piece

    # ---- newer observations ----

    def observe(
        self, observation: ObsT
    ) -> "Reassessment[ObsT, GuidingRulesT, ActionT]":
        """Forward a newer observation to this action.

        The SR infers again. If the binding requirements differ from the ones
        this action runs under, the action is cancelled — the DMM has no say.
        Otherwise the DMM is shown the observation and decides itself whether
        the rest of its action still fits; a DMM that does not react to
        observations simply continues.

        After a cancellation the result carries the `successor`: the next
        action, already started under the inference just made.
        """
        if self._state != "open":
            raise StreamStateError(
                f"observe() on an action that has ended ({self._state}) — a "
                f"newer observation now starts a new action: call "
                f"GRACE.stream_action(observation)."
            )
        return self._reassess(self, observation)

    # ---- the two endings ----

    def complete(self) -> None:
        """The run loop's report that the last piece has been DELIVERED — only
        now is the action over. A no-op on an action that has already ended
        (e.g. cancelled a moment before the delivery finished)."""
        with self._lock:
            if self._state != "open":
                return
            if not self._exhausted:
                raise StreamStateError(
                    "complete() while the DMM still has pieces — an action is "
                    "complete when its last piece is delivered. To stop early, "
                    "call cancel()."
                )
            self._state = "completed"
            self._record({"kind": "action_completed", "pieces": len(self._pieces)})
            self._close_source()

    def cancel(self) -> None:
        """Stop this action from the run loop: no further pieces are handed
        over. A no-op on an action that has already ended."""
        self._cancel("caller")

    # ---- used by GRACE ----

    def _cancel(self, reason: CancelReason) -> bool:
        """End the action early; False if it had already ended."""
        with self._lock:
            if self._state != "open":
                return False
            self._state = "cancelled"
            self._cancel_reason = reason
            self._record(
                {
                    "kind": "action_cancelled",
                    "reason": reason,
                    "pieces": len(self._pieces),
                }
            )
            if not self._pulling:
                self._close_source()
            # else: a thread is inside the DMM right now — `__next__` releases
            # the source when that call returns.
        return True

    def _show_to_dmm(self, observation: ObsT) -> tuple[bool, bool]:
        """Show a newer observation to the DMM's action. Returns (continue?,
        whether the DMM reacts to observations at all).

        An action whose first piece has not been requested yet has not
        started in the DMM: the newer observation simply replaces the one it
        will start from — a decision always begins on the newest state."""
        with self._lock:
            if not self._started:
                self._observation = observation
                return True, False
        observe = getattr(self._source, "observe", None)
        if not callable(observe):
            return True, False
        return bool(observe(observation)), True

    def _close_source(self) -> None:
        # Generators (and anything else with close()) release what they hold —
        # e.g. an LLM response still streaming in.
        call_hook(self._source, "close")


@dataclass(frozen=True)
class Reassessment(Generic[ObsT, GuidingRulesT, ActionT]):
    """What forwarding a newer observation to an action in progress led to.

    - ``continued``: same requirements, and the DMM carries on.
    - ``requirements_changed``: the SR's re-check differed — action cancelled.
    - ``dmm``: same requirements, but the DMM wants to decide again — cancelled.
    """

    verdict: Verdict
    # The next action after a cancellation, already started under the
    # inference just made; None when the action continued.
    successor: ActionStream[ObsT, GuidingRulesT, ActionT] | None = None

    @property
    def cancelled(self) -> bool:
        return self.verdict != "continued"
