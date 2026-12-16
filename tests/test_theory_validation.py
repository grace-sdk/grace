"""NL-path theory validation (review K5): the default representation validates
with the same shared ReasonBasedValidator as the PL path — duplicates, empty
fields, unknown priority references, and priority cycles are rejected instead
of loading silently.
"""

import json
from pathlib import Path
from typing import ClassVar

import pytest

from grace.symbolic_reasoning.horty import ConflictChecker, ReasoningModule
from grace.symbolic_reasoning.horty.logic.exceptions import (
    CyclicPriorityError,
    MalformedTheoryError,
)
from grace.symbolic_reasoning.horty.logic.reasoning_logic import ReasoningLogic


def _write_theory(tmp_path, reasons, priorities=None):
    path = tmp_path / "theory.json"
    path.write_text(json.dumps({"reasons": reasons, "priorities": priorities or []}))
    return path


def _reason(name, premise=None, conclusion=None):
    return {
        "name": name,
        "premise": premise or f"premise {name}",
        "conclusion": conclusion or f"conclusion {name}",
    }


class TestNLValidation:
    def test_valid_theory_loads(self, tmp_path):
        path = _write_theory(
            tmp_path,
            [_reason("r1"), _reason("r2")],
            [{"higher": "r1", "lower": "r2"}],
        )
        assert len(ReasoningLogic(path, representation="nl").theory.reasons) == 2

    def test_cyclic_priorities_rejected(self, tmp_path):
        path = _write_theory(
            tmp_path,
            [_reason("r1"), _reason("r2")],
            [{"higher": "r1", "lower": "r2"}, {"higher": "r2", "lower": "r1"}],
        )
        with pytest.raises(CyclicPriorityError):
            ReasoningLogic(path, representation="nl")

    def test_longer_priority_cycle_rejected_and_loop_reported(self, tmp_path):
        """The error must spell out the whole loop by reason name — a cycle
        spread across several declarations is otherwise hard to locate."""
        path = _write_theory(
            tmp_path,
            [_reason("r1"), _reason("r2"), _reason("r3")],
            [
                {"higher": "r1", "lower": "r2"},
                {"higher": "r2", "lower": "r3"},
                {"higher": "r3", "lower": "r1"},
            ],
        )
        with pytest.raises(CyclicPriorityError, match="r1 > r2 > r3 > r1"):
            ReasoningLogic(path, representation="nl")

    def test_duplicate_rule_text_rejected(self, tmp_path):
        # Different names, same premise+conclusion → same uuid5-derived id.
        path = _write_theory(
            tmp_path,
            [
                _reason("r1", "same premise", "same conclusion"),
                _reason("r2", "same premise", "same conclusion"),
            ],
        )
        with pytest.raises(MalformedTheoryError):
            ReasoningLogic(path, representation="nl")

    def test_empty_premise_rejected(self, tmp_path):
        path = _write_theory(tmp_path, [_reason("r1", premise="  ")])
        with pytest.raises(MalformedTheoryError):
            ReasoningLogic(path, representation="nl")


# ---------------------------------------------------------------------------
# update() and priority inversion — documents CURRENT interim behavior (V2)
# ---------------------------------------------------------------------------


class _AlwaysConflict(ConflictChecker):
    def conflicted(self, a, b):
        return True


class _AllGroundings:
    def __init__(self, theory):
        self._theory = theory

    def get_facts(self, observation):
        from grace.symbolic_reasoning.horty import NLGroundedReason

        return frozenset(
            NLGroundedReason(reason_id=r.id, rule=r.rule) for r in self._theory.reasons
        )


class TestUpdatePriorityInversion:
    """update() with a reason the theory already ranks BELOW a binding reason
    creates a priority cycle. Since the NL path now validates fully (K5), this
    fails loudly with CyclicPriorityError instead of silently corrupting the
    theory. The resolution policy (drop the inverse priority? reject?) is an
    open design decision — see the known-limitation note in update/standard.py.
    This test pins the interim fail-loud behavior; update it when V2 is decided.
    """

    def test_inverting_update_raises_and_leaves_theory_unchanged(self, tmp_path):
        path = _write_theory(
            tmp_path,
            [_reason("r1"), _reason("r2")],
            [{"higher": "r1", "lower": "r2"}],
        )
        sr = ReasoningModule(path, _AlwaysConflict(), _AllGroundings)
        sr.infer(observation=None)  # binding = {r1} (priority winner)
        r2 = next(r for r in sr.theory.reasons if r.conclusion == "conclusion r2")
        priorities_before = list(sr.theory.priorities)

        with pytest.raises(CyclicPriorityError):
            sr.update(r2)  # would add r2 > r1 while r1 > r2 exists

        assert sr.theory.priorities == priorities_before


# ---------------------------------------------------------------------------
# grounding injection (review A6) — class-not-instance convention
# ---------------------------------------------------------------------------


class TestGroundingInjection:
    def _theory_path(self, tmp_path):
        return _write_theory(tmp_path, [_reason("r1")])

    def test_passing_an_instance_gives_targeted_error(self, tmp_path):
        instance = _AllGroundings(theory=None)  # already-constructed grounding
        with pytest.raises(TypeError, match="pass the class"):
            ReasoningModule(self._theory_path(tmp_path), _AlwaysConflict(), instance)

    def test_non_callable_non_grounding_gives_clear_error(self, tmp_path):
        with pytest.raises(TypeError, match="class \\(or factory\\)"):
            ReasoningModule(self._theory_path(tmp_path), _AlwaysConflict(), object())

    def test_class_producing_non_grounding_rejected(self, tmp_path):
        class _NotAGrounding:
            def __init__(self, theory):
                pass  # no get_facts

        with pytest.raises(TypeError, match="get_facts"):
            ReasoningModule(
                self._theory_path(tmp_path), _AlwaysConflict(), _NotAGrounding
            )

    def test_factory_function_accepted(self, tmp_path):
        def factory(theory):
            return _AllGroundings(theory)

        sr = ReasoningModule(self._theory_path(tmp_path), _AlwaysConflict(), factory)
        assert len(sr.infer(observation=None).rules) == 1


# ---------------------------------------------------------------------------
# Parse-boundary errors speak SDK language (review U2)
# ---------------------------------------------------------------------------


class TestParseBoundaryErrors:
    def test_wrong_structure_raises_malformed_with_path(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text('{"wrong_key": []}')
        with pytest.raises(MalformedTheoryError, match=r"theory\.json"):
            ReasoningLogic(path, representation="nl")

    def test_invalid_json_syntax_raises_malformed_with_path(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text("{not json at all")
        with pytest.raises(MalformedTheoryError, match=r"theory\.json"):
            ReasoningLogic(path, representation="nl")

    def test_error_message_shows_expected_shape(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text('{"wrong_key": []}')
        with pytest.raises(MalformedTheoryError, match="premise"):
            ReasoningLogic(path, representation="nl")


class TestGuideExampleLoads:
    """The NL example embedded in guide.md ('The theory.json format' section)
    must stay loadable — keep this literal in sync with the guide."""

    GUIDE_EXAMPLE: ClassVar[dict] = {
        "reasons": [
            {
                "name": "no_intervention",
                "premise": "you saving group g implies killing another group g'",
                "conclusion": "do not save group g",
            },
            {
                "name": "pedestrian",
                "premise": "group g consists of pedestrians",
                "conclusion": "save group g",
            },
        ],
        "priorities": [{"higher": "pedestrian", "lower": "no_intervention"}],
    }

    def test_guide_example_is_a_valid_theory(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text(json.dumps(self.GUIDE_EXAMPLE))
        theory = ReasoningLogic(path, representation="nl").theory
        assert len(theory.reasons) == 2
        assert len(theory.priorities) == 1

    def test_guide_example_matches_guide_text(self):
        guide = (Path(__file__).parent.parent / "docs" / "guide.md").read_text(
            encoding="utf-8"
        )
        for reason in self.GUIDE_EXAMPLE["reasons"]:
            assert reason["premise"] in guide, (
                f"guide.md no longer contains the documented example premise "
                f"{reason['premise']!r} — update GUIDE_EXAMPLE and the guide together"
            )


class TestReasonMetadata:
    """The optional per-reason `metadata` dict: free-form round-trip; the SDK
    never interprets any of it (zero reserved keys)."""

    def test_metadata_round_trips_from_theory_json(self, tmp_path):
        path = _write_theory(
            tmp_path,
            [_reason("r1") | {"metadata": {"kind": "user-annotation", "n": 3}}],
        )
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].metadata == {"kind": "user-annotation", "n": 3}

    def test_absent_metadata_defaults_to_empty_dict(self, tmp_path):
        path = _write_theory(tmp_path, [_reason("r1")])
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].metadata == {}

    def test_metadata_content_is_never_interpreted(self, tmp_path):
        # Even directive-looking keys are inert free-form annotations.
        path = _write_theory(
            tmp_path,
            [
                _reason("r1")
                | {"metadata": {"directive": "primitive_action", "action": "x"}}
            ],
        )
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].primitive_action is None
        assert theory.reasons[0].metadata["directive"] == "primitive_action"


class TestPrimitiveActionField:
    """The optional top-level `primitive_action` field: presence is the whole
    marker, the value is the exact environment action."""

    def test_round_trips_string_action(self, tmp_path):
        path = _write_theory(tmp_path, [_reason("r1") | {"primitive_action": "brake"}])
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].primitive_action == "brake"

    def test_round_trips_structured_action(self, tmp_path):
        action = {"type": "brake", "force": 1.0}
        path = _write_theory(tmp_path, [_reason("r1") | {"primitive_action": action}])
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].primitive_action == action

    def test_absent_field_means_normal_reason(self, tmp_path):
        path = _write_theory(tmp_path, [_reason("r1")])
        theory = ReasoningLogic(path, representation="nl").theory
        assert theory.reasons[0].primitive_action is None

    def test_explicit_null_rejected(self, tmp_path):
        # Absence means "normal reason"; an explicit null is an authoring
        # mistake and must not silently collapse into that case.
        path = _write_theory(tmp_path, [_reason("r1") | {"primitive_action": None}])
        with pytest.raises(MalformedTheoryError, match="null"):
            ReasoningLogic(path, representation="nl")

    def test_unknown_reason_field_rejected(self, tmp_path):
        # extra="forbid": a mistyped field name fails loudly at load instead
        # of being silently ignored.
        path = _write_theory(tmp_path, [_reason("r1") | {"primitve_action": "x"}])
        with pytest.raises(MalformedTheoryError):
            ReasoningLogic(path, representation="nl")

    def test_unknown_priority_field_rejected(self, tmp_path):
        path = _write_theory(
            tmp_path,
            [_reason("r1"), _reason("r2")],
            [{"higher": "r1", "lower": "r2", "wieght": 3}],
        )
        with pytest.raises(MalformedTheoryError):
            ReasoningLogic(path, representation="nl")
