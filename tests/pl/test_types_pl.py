"""Tests for PL (predicate logic) types — requires grace-sdk[pl]."""

import dataclasses

import pytest
from nltk.sem.logic import LogicParser

from grace.symbolic_reasoning.horty import (
    HortyTheory,
    PLGroundedReason,
    PLReason,
)

_parser = LogicParser()


# ---------------------------------------------------------------------------
# PLReason
# ---------------------------------------------------------------------------


class TestPLReason:
    def test_construct_from_expression(self):
        expr = _parser.parse("pedestrian(G1) -> S(G1)")
        r = PLReason(id="r1", rule=expr)
        assert r.rule == expr

    def test_frozen_cannot_reassign(self):
        r = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        with pytest.raises(dataclasses.FrozenInstanceError):
            r.id = "r2"

    def test_hashable(self):
        r = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        assert hash(r) is not None

    def test_usable_in_frozenset(self):
        r1 = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        r2 = PLReason(id="r2", rule=_parser.parse("Hoomans(G2) -> S(G2)"))
        assert len(frozenset({r1, r2})) == 2

    def test_equal_reasons_deduplicated_in_frozenset(self):
        expr = _parser.parse("pedestrian(G1) -> S(G1)")
        assert (
            len(frozenset({PLReason(id="r1", rule=expr), PLReason(id="r1", rule=expr)}))
            == 1
        )

    def test_premise_property(self):
        r = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        assert str(r.premise) == "pedestrian(G1)"

    def test_conclusion_property(self):
        r = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        assert str(r.conclusion) == "S(G1)"

    def test_str(self):
        r = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        assert "pedestrian" in str(r)


# ---------------------------------------------------------------------------
# PLGroundedReason
# ---------------------------------------------------------------------------


class TestPLGroundedReason:
    def test_construct(self):
        expr = _parser.parse("pedestrian(G1) -> S(G1)")
        gr = PLGroundedReason(reason_id="r1", rule=expr)
        assert gr.reason_id == "r1"
        assert gr.rule == expr

    def test_hashable(self):
        gr = PLGroundedReason(
            reason_id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)")
        )
        assert hash(gr) is not None

    def test_usable_in_frozenset(self):
        gr1 = PLGroundedReason(
            reason_id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)")
        )
        gr2 = PLGroundedReason(
            reason_id="r2", rule=_parser.parse("Hoomans(G2) -> S(G2)")
        )
        assert len(frozenset({gr1, gr2})) == 2

    def test_premise_property(self):
        gr = PLGroundedReason(
            reason_id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)")
        )
        assert str(gr.premise) == "pedestrian(G1)"

    def test_conclusion_property(self):
        gr = PLGroundedReason(
            reason_id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)")
        )
        assert str(gr.conclusion) == "S(G1)"

    def test_to_reason(self):
        expr = _parser.parse("pedestrian(G1) -> S(G1)")
        gr = PLGroundedReason(reason_id="r1", rule=expr)
        r = gr.to_reason()
        assert isinstance(r, PLReason)
        assert r.id == "r1"
        assert r.rule == expr


# ---------------------------------------------------------------------------
# HortyTheory (uses PLReason, so requires nltk)
# ---------------------------------------------------------------------------


class TestHortyTheory:
    def test_replace_produces_new_instance(self):
        r1 = PLReason(id="r1", rule=_parser.parse("pedestrian(G1) -> S(G1)"))
        theory = HortyTheory(reasons=[r1], priorities=[])
        r2 = PLReason(id="r2", rule=_parser.parse("Hoomans(G2) -> S(G2)"))
        updated = dataclasses.replace(theory, reasons=[r1, r2])
        assert len(updated.reasons) == 2
        assert len(theory.reasons) == 1

    def test_frozen_cannot_reassign(self):
        theory = HortyTheory(reasons=[], priorities=[])
        with pytest.raises(dataclasses.FrozenInstanceError):
            theory.reasons = []
