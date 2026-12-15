"""`update()` takes a reason RECORD: the representation validates and builds
the reason (the operator form's values need no adapter), the SR declares the
form (`update_fields`, with the grounding's choices), and a grounding that
can follow the live theory is bound to it.

The unit half exercises the nl builder directly; the integration half runs a
real nl `ReasoningModule` in `SRSkeleton` (what the session wires).
"""

import json
from typing import ClassVar

import pytest

from grace import build_sr
from grace.symbolic_reasoning.horty import ReasoningModule
from grace.symbolic_reasoning.horty.logic.builder.base import derive_reason_id
from grace.symbolic_reasoning.horty.logic.builder.nl import (
    NLGroundedReason,
    NLReason,
    NLTheoryBuilder,
)
from grace.symbolic_reasoning.horty.logic.exceptions import (
    CyclicPriorityError,
    MalformedTheoryError,
)
from grace.symbolic_reasoning.sr_skeleton import SRSkeleton


class TestReasonFromRecord:
    def _build(self, record):
        return NLTheoryBuilder().reason_from_record(record)

    def test_builds_the_loader_identical_reason(self):
        r = self._build(
            {"premise": " pets in G1 ", "conclusion": "save G1", "name": "pets"}
        )
        assert isinstance(r, NLReason)
        assert r.rule == ("pets in G1", "save G1")  # texts stripped
        assert r.name == "pets"
        assert r.id == derive_reason_id("pets in G1", "save G1")
        assert r.primitive_action is None

    def test_empty_name_becomes_a_premise_slug(self):
        r = self._build(
            {"premise": "group g consists of pets", "conclusion": "c", "name": ""}
        )
        assert r.name == "group-g-consists-of-pets"

    def test_full_format_is_accepted(self):
        r = self._build(
            {
                "premise": "p",
                "conclusion": "c",
                "name": "n",
                "primitive_action": "swerve",
                "metadata": {"src": "x"},
            }
        )
        assert r.primitive_action == "swerve" and dict(r.metadata) == {"src": "x"}

    @pytest.mark.parametrize(
        "record",
        [
            {"conclusion": "c"},  # premise missing
            {"premise": "  ", "conclusion": "c"},  # premise empty
            {"premise": "p", "conclusion": ""},  # conclusion empty
            {"premise": "p", "conclusion": "c", "colour": "red"},  # unknown field
            {
                "premise": "p",
                "conclusion": "c",
                "primitive_action": None,
            },  # explicit null
        ],
    )
    def test_invalid_records_are_rejected(self, record):
        with pytest.raises(MalformedTheoryError):
            self._build(record)

    def test_non_mapping_is_rejected(self):
        with pytest.raises(MalformedTheoryError, match="mapping"):
            self._build(["p", "c"])

    def test_operator_form_is_plain_rules(self):
        keys = [f["key"] for f in NLTheoryBuilder.OPERATOR_FIELDS]
        assert keys == ["premise", "conclusion", "name"]
        assert (
            next(f for f in NLTheoryBuilder.OPERATOR_FIELDS if f["key"] == "name")[
                "required"
            ]
            is False
        )


THEORY = {
    "reasons": [
        {"name": "r1", "premise": "pedestrians in G1", "conclusion": "save G1"},
        {"name": "r2", "premise": "pedestrians in G2", "conclusion": "save G2"},
    ],
    "priorities": [{"higher": "r1", "lower": "r2"}],
}


class _AlwaysConflict:
    def conflicted(self, a, b):
        return True


class _Grounding:
    def __init__(self, theory):
        self._theory = theory

    def get_facts(self, observation):
        return frozenset(
            NLGroundedReason(reason_id=r.id, rule=r.rule) for r in self._theory.reasons
        )


class _ChoiceGrounding(_Grounding):
    """Publishes the closed lists the form turns into choices."""

    premises = ("pedestrians in G1", "pedestrians in G2")
    conclusions = ("save G1", "save G2")


class _LiveGrounding(_Grounding):
    """Follows the live theory once the module binds it (the hook)."""

    def bind_theory_source(self, source):
        self.source = source

    def get_facts(self, observation):
        return frozenset(
            NLGroundedReason(reason_id=r.id, rule=r.rule)
            for r in self.source.theory.reasons
        )


def _sr(tmp_path, grounding=_Grounding, **kw):
    path = tmp_path / "theory.json"
    path.write_text(json.dumps(THEORY))
    return build_sr(
        ReasoningModule,
        theory_path=path,
        conflict_checker=_AlwaysConflict(),
        grounding=grounding,
        representation="nl",
        **kw,
    )


class TestUpdateWithRecords:
    RECORD: ClassVar[dict[str, str]] = {
        "premise": "children are present",
        "conclusion": "protect the children",
        "name": "protect_kids",
    }

    def test_record_outranks_the_current_binding_and_logs(self, tmp_path):
        sr = _sr(tmp_path)
        sr.infer("obs")
        integrated = sr.update(dict(self.RECORD), origin="operator_feedback")
        new_id = derive_reason_id(self.RECORD["premise"], self.RECORD["conclusion"])
        assert integrated.id == new_id
        assert new_id in {r.id for r in sr.theory.reasons}
        assert {p.lower for p in sr.theory.priorities if p.higher == new_id}
        entry = [e for e in sr.log if e.get("kind") == "update"][-1]
        assert entry["origin"] == "operator_feedback"
        assert entry["reason_id"] == new_id and entry["name"] == "protect_kids"

    def test_before_the_first_decision_the_reason_is_added_unranked(self, tmp_path):
        sr = _sr(tmp_path)
        sr.update(dict(self.RECORD))
        new_id = derive_reason_id(self.RECORD["premise"], self.RECORD["conclusion"])
        assert new_id in {r.id for r in sr.theory.reasons}
        assert not [p for p in sr.theory.priorities if p.higher == new_id]

    def test_identical_resubmission_dedups(self, tmp_path):
        sr = _sr(tmp_path)
        sr.infer("obs")
        sr.update(dict(self.RECORD))
        n = len(sr.theory.reasons)
        sr.update(dict(self.RECORD))  # same text → same id → no duplicate
        assert len(sr.theory.reasons) == n

    def test_invalid_record_leaves_the_theory_untouched(self, tmp_path):
        sr = _sr(tmp_path)
        before = sr.theory
        with pytest.raises(MalformedTheoryError):
            sr.update({"premise": "", "conclusion": "c"})
        assert sr.theory is before

    def test_cyclic_priority_leaves_the_theory_untouched(self, tmp_path):
        sr = _sr(tmp_path)
        sr.infer("obs")
        before = sr.theory
        # the DOMINATED reason r2's text would rank r2 above r1 — a cycle
        with pytest.raises(CyclicPriorityError):
            sr.update({"premise": "pedestrians in G2", "conclusion": "save G2"})
        assert sr.theory is before

    def test_reason_objects_still_work(self, tmp_path):
        sr = _sr(tmp_path)
        reason = NLReason.from_text("x", "y", "xy")
        assert sr.update(reason) is reason


class TestUpdateFields:
    def test_free_text_without_grounding_lists(self, tmp_path):
        fields = _sr(tmp_path).update_fields
        assert [f["key"] for f in fields] == ["premise", "conclusion", "name"]
        assert not any("options" in f for f in fields)

    def test_grounding_lists_become_choices(self, tmp_path):
        fields = {f["key"]: f for f in _sr(tmp_path, _ChoiceGrounding).update_fields}
        assert fields["premise"]["options"] == list(_ChoiceGrounding.premises)
        assert fields["conclusion"]["options"] == list(_ChoiceGrounding.conclusions)
        assert "options" not in fields["name"]

    def test_representation_without_records_offers_no_form(self, tmp_path):
        sr = _sr(tmp_path)
        sr._inner._logic._builder = object()  # a builder with no reason_from_record
        assert sr.update_fields is None


class TestFeedbackOptOut:
    def test_build_sr_declares_it_and_keeps_update(self, tmp_path):
        sr = _sr(tmp_path, feedback=False)
        assert isinstance(sr, SRSkeleton)
        assert sr.offers_feedback is False
        assert sr.supports_update  # code may still update
        assert _sr(tmp_path).offers_feedback is True


class TestLiveGrounding:
    def test_module_binds_the_grounding_to_its_live_theory(self, tmp_path):
        sr = _sr(tmp_path, _LiveGrounding)
        sr.infer("obs")
        sr.update({"premise": "children are present", "conclusion": "protect them"})
        new_id = derive_reason_id("children are present", "protect them")
        grounded = sr._inner._grounding.get_facts("obs")
        assert new_id in {g.reason_id for g in grounded}  # the update grounds at once


class _NamingGrounding(_Grounding):
    premise_names: ClassVar[dict[str, str]] = {"children are present": "children"}


class TestDefaultNames:
    def test_grounding_short_name_is_used_and_kept_unique(self, tmp_path):
        sr = _sr(tmp_path, _NamingGrounding)
        a = sr.update({"premise": "children are present", "conclusion": "protect them"})
        b = sr.update({"premise": "children are present", "conclusion": "leave them"})
        assert (a.name, b.name) == ("children", "children-2")
        again = sr.update(
            {"premise": "children are present", "conclusion": "protect them"}
        )
        assert again.name == "children"  # the same rule keeps its name

    def test_an_explicit_name_wins(self, tmp_path):
        sr = _sr(tmp_path, _NamingGrounding)
        r = sr.update(
            {"premise": "children are present", "conclusion": "c", "name": "mine"}
        )
        assert r.name == "mine"

    def test_without_grounding_names_the_premise_slug(self, tmp_path):
        r = _sr(tmp_path).update({"premise": "children are present", "conclusion": "c"})
        assert r.name == "children-are-present"
