"""Actions in progress: streaming DMMs driven through `GRACE.stream_action`.

Covers the contract of `grace.action_stream.ActionStream` — pieces, newer
observations (the SR overrules, the DMM decides for itself), the two endings —
the construction-time rules (a DMM has exactly one decision capability; no
guard on a streaming assembly), and the audit records of an action.
"""

import threading

import pytest

from grace import (
    GRACE,
    StreamStateError,
    UnsupportedCapabilityError,
    build_dmm,
    build_sr,
)
from grace.action_stream import ActionStream
from grace.guard.outcome import ConfirmedAction
from grace.storage import SqliteSession
from grace.symbolic_reasoning.outcome import PrimitiveActionRequired

# ---------------------------------------------------------------------------
# Fakes — observations are dicts: {"facts": [...], "say": [...], ...}
# ---------------------------------------------------------------------------


class _FactsSR:
    """The binding requirements are the observation's facts (sorted); a
    `mandate` in the observation makes the theory dictate that exact action."""

    def __init__(self):
        self.observations: list = []

    @property
    def theory(self):
        return None

    def infer(self, observation):
        self.observations.append(observation)
        rules = sorted(observation.get("facts", []))
        if "mandate" in observation:
            return PrimitiveActionRequired(
                action=observation["mandate"], reason="mandate", rules=rules
            )
        return rules


class _SentenceDMM:
    """Streams the observation's `say` list, one piece per sentence."""

    def __init__(self):
        self.calls: list = []
        self.closed = 0

    def act_stream(self, rules, observation):
        self.calls.append((rules, observation))
        try:
            yield from observation.get("say", [])
        finally:
            self.closed += 1


class _ReactiveAction:
    """An action that is shown newer observations: it wants to decide again
    as soon as one carries `news`."""

    def __init__(self, pieces):
        self._pieces = iter(pieces)
        self.shown: list = []
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._pieces)

    def observe(self, observation):
        self.shown.append(observation)
        return "news" not in observation

    def close(self):
        self.closed = True


class _ReactiveDMM:
    def __init__(self):
        self.actions: list[_ReactiveAction] = []

    def act_stream(self, rules, observation):
        action = _ReactiveAction(observation.get("say", []))
        self.actions.append(action)
        return action


class _SingleDecisionDMM:
    def act(self, rules, observation):
        return "go"


def _assembly(dmm_class=_SentenceDMM):
    store = SqliteSession(":memory:")
    grace = GRACE(
        symbolic_reasoning=build_sr(_FactsSR, feedback=False),
        dmm=build_dmm(dmm_class),
        guard=None,
        store=store,
    )
    return grace, store


def _records(store, lane="dmm"):
    return [row["payload"] for row in store.history(lane)]


def _kinds(store, lane="dmm"):
    return [payload["kind"] for payload in _records(store, lane)]


OBS = {"facts": ["be polite"], "say": ["Hello.", "How are you?", "Goodbye."]}

# ---------------------------------------------------------------------------
# Pieces and completion
# ---------------------------------------------------------------------------


class TestPieces:
    def test_pieces_arrive_in_order(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        assert isinstance(stream, ActionStream)
        assert list(stream) == ["Hello.", "How are you?", "Goodbye."]
        assert stream.pieces == ("Hello.", "How are you?", "Goodbye.")

    def test_starting_does_not_call_the_dmm(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        assert grace.dmm._inner.calls == []  # its work happens on the first pull
        next(stream)
        assert grace.dmm._inner.calls == [(["be polite"], OBS)]

    def test_stream_runs_under_the_inferred_requirements(self):
        grace, _ = _assembly()
        assert grace.stream_action(OBS).rules == ["be polite"]

    def test_running_out_of_pieces_does_not_end_the_action(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        list(stream)
        assert stream.exhausted and stream.is_open and not stream.completed

    def test_complete_ends_the_action(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        list(stream)
        stream.complete()
        assert stream.completed and not stream.is_open
        assert _kinds(store) == [
            "action_started",
            "piece",
            "piece",
            "piece",
            "action_completed",
        ]
        assert _records(store)[-1]["pieces"] == 3

    def test_complete_before_the_last_piece_is_an_error(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        next(stream)
        with pytest.raises(StreamStateError, match="cancel"):
            stream.complete()
        assert stream.is_open

    def test_complete_twice_is_harmless(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        list(stream)
        stream.complete()
        stream.complete()
        assert _kinds(store).count("action_completed") == 1


# ---------------------------------------------------------------------------
# Newer observations
# ---------------------------------------------------------------------------


class TestObserve:
    def test_unchanged_requirements_continue(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        next(stream)
        result = stream.observe({**OBS, "heard": "mm-hm"})
        assert result.verdict == "continued" and not result.cancelled
        assert result.successor is None
        assert list(stream) == ["How are you?", "Goodbye."]
        shown = [r for r in _records(store) if r["kind"] == "observation_shown"]
        assert shown == [
            {**shown[0], "continued": True, "dmm_reacts": False},
        ]

    def test_changed_requirements_cancel_without_asking_the_dmm(self):
        grace, store = _assembly(_ReactiveDMM)
        stream = grace.stream_action(OBS)
        next(stream)
        newer = {"facts": ["be polite", "say goodbye"], "say": ["Thank you, goodbye."]}
        result = stream.observe(newer)

        assert result.verdict == "requirements_changed" and result.cancelled
        assert stream.cancelled and stream.cancel_reason == "requirements_changed"
        assert list(stream) == []  # no further pieces
        assert grace.dmm._inner.actions[0].shown == []  # the DMM had no say
        assert grace.dmm._inner.actions[0].closed
        cancelled = next(r for r in _records(store) if r["kind"] == "action_cancelled")
        assert cancelled["reason"] == "requirements_changed"
        assert cancelled["pieces"] == 1

    def test_successor_runs_under_the_new_requirements(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        next(stream)
        newer = {"facts": ["be polite", "say goodbye"], "say": ["Thank you, goodbye."]}
        successor = stream.observe(newer).successor

        assert successor is not None and successor.is_open
        assert successor.rules == ["be polite", "say goodbye"]
        assert list(successor) == ["Thank you, goodbye."]
        assert (successor.step, successor.action_id) != (stream.step, stream.action_id)
        assert successor.step == stream.step + 1
        started = [r for r in _records(store) if r["kind"] == "action_started"]
        assert started[1]["predecessor"] == stream.action_id
        assert "predecessor" not in started[0]

    def test_successor_does_not_ask_the_sr_again(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        stream.observe({"facts": ["say goodbye"], "say": ["Goodbye."]})
        # one inference to start, one re-check — none for the successor
        assert len(grace.symbolic_reasoning._inner.observations) == 2

    def test_dmm_may_decide_again_under_the_same_requirements(self):
        grace, store = _assembly(_ReactiveDMM)
        stream = grace.stream_action(OBS)
        next(stream)
        newer = {**OBS, "news": "the candidate spoke", "say": ["Sorry, go ahead."]}
        result = stream.observe(newer)

        assert result.verdict == "dmm" and result.cancelled
        assert stream.cancel_reason == "dmm"
        assert result.successor is not None
        assert result.successor.rules == stream.rules
        assert list(result.successor) == ["Sorry, go ahead."]
        shown = next(r for r in _records(store) if r["kind"] == "observation_shown")
        assert shown["continued"] is False and shown["dmm_reacts"] is True

    def test_dmm_may_ignore_an_observation(self):
        grace, store = _assembly(_ReactiveDMM)
        stream = grace.stream_action(OBS)
        next(stream)
        newer = {**OBS, "heard": "mm-hm"}
        assert stream.observe(newer).verdict == "continued"
        assert grace.dmm._inner.actions[0].shown == [newer]
        shown = next(r for r in _records(store) if r["kind"] == "observation_shown")
        assert shown["continued"] is True and shown["dmm_reacts"] is True

    def test_dmm_starts_from_the_newest_observation(self):
        # A newer observation arrives before the first piece was requested:
        # the DMM has not started, so it starts from the newer one.
        grace, _store = _assembly()
        stream = grace.stream_action(OBS)
        newer = {**OBS, "say": ["Sorry, you were saying?"]}
        assert stream.observe(newer).verdict == "continued"
        assert list(stream) == ["Sorry, you were saying?"]
        assert grace.dmm._inner.calls == [(["be polite"], newer)]

    def test_observations_still_apply_after_the_last_piece(self):
        # Handed over is not delivered: the rest can still be cancelled.
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        list(stream)
        result = stream.observe({"facts": ["say goodbye"], "say": ["Goodbye."]})
        assert result.verdict == "requirements_changed"
        assert stream.cancelled

    def test_observe_on_an_ended_action_is_an_error(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        list(stream)
        stream.complete()
        with pytest.raises(StreamStateError, match="stream_action"):
            stream.observe(OBS)

    def test_recheck_is_marked_in_the_sr_trail(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        stream.observe({**OBS, "heard": "mm-hm"})
        infers = [r for r in _records(store, "sr") if r["kind"] == "infer"]
        assert [r.get("recheck", False) for r in infers] == [False, True]
        assert {r["action_id"] for r in infers} == {stream.action_id}


# ---------------------------------------------------------------------------
# Cancellation by the run loop, superseding
# ---------------------------------------------------------------------------


class TestCancel:
    def test_cancel_stops_the_pieces(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        next(stream)
        stream.cancel()
        assert stream.cancelled and stream.cancel_reason == "caller"
        assert list(stream) == []
        assert grace.dmm._inner.closed == 1  # the DMM's generator was released
        assert _records(store)[-1] == {
            **_records(store)[-1],
            "kind": "action_cancelled",
            "reason": "caller",
        }

    def test_cancel_and_complete_after_the_end_are_harmless(self):
        grace, store = _assembly()
        stream = grace.stream_action(OBS)
        stream.cancel()
        stream.cancel()
        stream.complete()
        assert _kinds(store) == ["action_started", "action_cancelled"]

    def test_a_new_action_supersedes_an_open_one(self):
        grace, _store = _assembly()
        first = grace.stream_action(OBS)
        next(first)
        second = grace.stream_action(OBS)
        assert first.cancelled and first.cancel_reason == "superseded"
        assert second.is_open
        assert list(second) == OBS["say"]

    def test_a_completed_action_is_not_superseded(self):
        grace, store = _assembly()
        first = grace.stream_action(OBS)
        list(first)
        first.complete()
        grace.stream_action(OBS)
        assert first.completed
        assert "action_cancelled" not in _kinds(store)

    def test_piece_arriving_after_the_end_is_discarded(self):
        """A thread waits inside the DMM for the next piece while the action
        is cancelled from another thread: that piece is never handed over."""
        inside, release = threading.Event(), threading.Event()

        class _SlowDMM:
            closed = False

            def act_stream(self, rules, observation):
                try:
                    yield "first"
                    inside.set()
                    release.wait(timeout=5)
                    yield "late"
                finally:
                    _SlowDMM.closed = True

        grace, store = _assembly(_SlowDMM)
        stream = grace.stream_action(OBS)
        got: list = []
        consumer = threading.Thread(target=lambda: got.extend(stream))
        consumer.start()
        assert inside.wait(timeout=5)
        stream.cancel()  # the consumer is blocked inside the DMM right now
        release.set()
        consumer.join(timeout=5)

        assert got == ["first"]
        assert stream.pieces == ("first",)
        assert _SlowDMM.closed
        assert _kinds(store) == ["action_started", "piece", "action_cancelled"]

    def test_a_failing_dmm_ends_the_action_as_error(self):
        class _FailingDMM:
            def act_stream(self, rules, observation):
                yield "first"
                raise RuntimeError("model unavailable")

        grace, store = _assembly(_FailingDMM)
        stream = grace.stream_action(OBS)
        assert next(stream) == "first"
        with pytest.raises(RuntimeError, match="model unavailable"):
            next(stream)
        assert stream.cancelled and stream.cancel_reason == "error"
        assert _records(store)[-1]["reason"] == "error"


# ---------------------------------------------------------------------------
# Actions the theory mandates exactly
# ---------------------------------------------------------------------------


class TestPrimitiveAction:
    def test_mandated_action_is_a_stream_of_that_one_piece(self):
        grace, store = _assembly()
        stream = grace.stream_action({"facts": ["end"], "mandate": "Goodbye."})
        assert list(stream) == ["Goodbye."]
        assert grace.dmm._inner.calls == []  # DMM bypassed
        assert _records(store)[0]["source"] == "primitive"

    def test_mandate_at_a_recheck_cancels_and_succeeds(self):
        grace, _ = _assembly()
        stream = grace.stream_action(OBS)
        next(stream)
        result = stream.observe({"facts": ["be polite"], "mandate": "Goodbye."})
        assert result.verdict == "requirements_changed"
        assert list(result.successor) == ["Goodbye."]
        assert len(grace.dmm._inner.calls) == 1  # only the first action


# ---------------------------------------------------------------------------
# Audit stamps
# ---------------------------------------------------------------------------


class TestStamps:
    def test_every_record_carries_its_own_actions_stamps(self):
        grace, store = _assembly()
        first = grace.stream_action(OBS)
        next(first)
        second = first.observe(
            {"facts": ["say goodbye"], "say": ["Goodbye."]}
        ).successor
        list(second)
        second.complete()

        by_action: dict = {}
        for record in _records(store):
            by_action.setdefault(record["action_id"], []).append(record)
        assert set(by_action) == {first.action_id, second.action_id}
        assert [r["kind"] for r in by_action[first.action_id]] == [
            "action_started",
            "piece",
            "action_cancelled",
        ]
        assert [r["kind"] for r in by_action[second.action_id]] == [
            "action_started",
            "piece",
            "action_completed",
        ]
        assert {r["step"] for r in by_action[first.action_id]} == {0}
        assert {r["step"] for r in by_action[second.action_id]} == {1}
        assert all(r["timestamp"] for r in _records(store))

    def test_late_record_of_a_cancelled_action_keeps_its_stamps(self):
        dmm = build_dmm(_SentenceDMM)
        dmm.begin_action("current", 7)
        dmm.record_action_event({"kind": "piece"}, action_id="earlier", step=3)
        assert (dmm.log[-1]["action_id"], dmm.log[-1]["step"]) == ("earlier", 3)


# ---------------------------------------------------------------------------
# One decision capability per DMM, fixed at construction
# ---------------------------------------------------------------------------


class TestDecisionKind:
    def test_skeleton_reports_its_kind(self):
        streaming, single = build_dmm(_SentenceDMM), build_dmm(_SingleDecisionDMM)
        assert streaming.supports_act_stream and not streaming.supports_act
        assert single.supports_act and not single.supports_act_stream

    def test_grace_reports_its_kind(self):
        grace, _ = _assembly()
        assert grace.streams
        single = GRACE(
            symbolic_reasoning=build_sr(_FactsSR, feedback=False),
            dmm=build_dmm(_SingleDecisionDMM),
            guard=None,
            store=SqliteSession(":memory:"),
        )
        assert not single.streams

    def test_dmm_with_both_capabilities_is_rejected(self):
        class _Both:
            def act(self, rules, observation):
                return "go"

            def act_stream(self, rules, observation):
                yield "go"

        with pytest.raises(TypeError, match="exactly one"):
            build_dmm(_Both)

    def test_dmm_with_neither_capability_is_rejected(self):
        class _Neither:
            pass

        with pytest.raises(TypeError, match="DMM interface"):
            build_dmm(_Neither)

    def test_a_veto_leaves_one_capability(self):
        class _Vetoed:
            supports_act = False

            def act(self, rules, observation):
                return "go"

            def act_stream(self, rules, observation):
                yield "go"

        assert build_dmm(_Vetoed).supports_act_stream

    def test_streaming_dmm_with_a_guard_is_rejected(self):
        class _Guard:
            def set_persist(self, persist):
                pass

            def evaluate(self, action, rules, observation, attempt=1):
                return ConfirmedAction(action)

        with pytest.raises(TypeError, match="guard=None"):
            GRACE(
                symbolic_reasoning=build_sr(_FactsSR, feedback=False),
                dmm=build_dmm(_SentenceDMM),
                guard=_Guard(),
                store=SqliteSession(":memory:"),
            )

    def test_take_action_on_a_streaming_assembly_is_refused(self):
        grace, _ = _assembly()
        with pytest.raises(UnsupportedCapabilityError, match="stream_action"):
            grace.take_action(OBS)

    def test_stream_action_on_a_single_decision_assembly_is_refused(self):
        grace = GRACE(
            symbolic_reasoning=build_sr(_FactsSR, feedback=False),
            dmm=build_dmm(_SingleDecisionDMM),
            guard=None,
            store=SqliteSession(":memory:"),
        )
        with pytest.raises(UnsupportedCapabilityError, match="take_action"):
            grace.stream_action(OBS)
        assert grace.take_action(OBS) == "go"  # the existing path is untouched

    def test_skeleton_refuses_the_method_it_does_not_support(self):
        with pytest.raises(UnsupportedCapabilityError):
            build_dmm(_SentenceDMM).act([], OBS)
        with pytest.raises(UnsupportedCapabilityError):
            build_dmm(_SingleDecisionDMM).act_stream([], OBS)

    def test_rethink_does_not_apply_to_streams(self):
        class _StreamWithRethink(_SentenceDMM):
            def rethink(self, violated, rejected_action, observation):
                return "again"

        assert not build_dmm(_StreamWithRethink).supports_rethink
