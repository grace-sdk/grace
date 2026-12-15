"""Tests for ReasonBasedValidator."""

import logging

import pytest

from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory, Priority
from grace.symbolic_reasoning.horty.logic.builder.nl import NLReason
from grace.symbolic_reasoning.horty.logic.exceptions import (
    CyclicPriorityError,
    MalformedTheoryError,
)
from grace.symbolic_reasoning.horty.logic.validation import ReasonBasedValidator

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _reason(premise: str = "p", conclusion: str = "q", id: str = "r1") -> NLReason:
    return NLReason(rule=(premise, conclusion), id=id)


def _theory(
    *reasons: NLReason, priorities: list[Priority] | None = None
) -> HortyTheory:
    return HortyTheory(reasons=list(reasons), priorities=priorities or [])


# ---------------------------------------------------------------------------
# _check_well_formedness
# ---------------------------------------------------------------------------


class TestCheckWellFormedness:
    def setup_method(self):
        self.v = ReasonBasedValidator()

    def test_valid_theory_passes(self):
        r1 = _reason("humans", "save G1", "r1")
        r2 = _reason("pedestrians", "save G2", "r2")
        theory = _theory(r1, r2, priorities=[Priority(higher="r1", lower="r2")])
        self.v._check_well_formedness(theory)  # no exception

    def test_unknown_priority_higher(self):
        r1 = _reason(id="r1")
        theory = _theory(r1, priorities=[Priority(higher="unknown", lower="r1")])
        with pytest.raises(MalformedTheoryError, match="unknown"):
            self.v._check_well_formedness(theory)

    def test_unknown_priority_lower(self):
        r1 = _reason(id="r1")
        theory = _theory(r1, priorities=[Priority(higher="r1", lower="unknown")])
        with pytest.raises(MalformedTheoryError, match="unknown"):
            self.v._check_well_formedness(theory)

    def test_duplicate_reason_ids(self):
        r1a = _reason("p1", "q1", "r1")
        r1b = _reason("p2", "q2", "r1")
        theory = _theory(r1a, r1b)
        with pytest.raises(MalformedTheoryError, match="Duplicate"):
            self.v._check_well_formedness(theory)

    def test_empty_premise(self):
        r = _reason(premise="", conclusion="q", id="r1")
        theory = _theory(r)
        with pytest.raises(MalformedTheoryError, match="empty premise"):
            self.v._check_well_formedness(theory)

    def test_whitespace_only_premise(self):
        r = _reason(premise="   ", conclusion="q", id="r1")
        theory = _theory(r)
        with pytest.raises(MalformedTheoryError, match="empty premise"):
            self.v._check_well_formedness(theory)

    def test_empty_conclusion(self):
        r = _reason(premise="p", conclusion="", id="r1")
        theory = _theory(r)
        with pytest.raises(MalformedTheoryError, match="empty conclusion"):
            self.v._check_well_formedness(theory)

    def test_self_referential_priority_not_caught_by_well_formedness(self):
        r1 = _reason(id="r1")
        theory = _theory(r1, priorities=[Priority(higher="r1", lower="r1")])
        self.v._check_well_formedness(theory)  # not a well-formedness violation


# ---------------------------------------------------------------------------
# _check_acyclicity
# ---------------------------------------------------------------------------


class TestCheckAcyclicity:
    def setup_method(self):
        self.v = ReasonBasedValidator()

    def test_self_referential_priority(self):
        r1 = _reason(id="r1")
        theory = _theory(r1, priorities=[Priority(higher="r1", lower="r1")])
        with pytest.raises(CyclicPriorityError, match="Self-referential"):
            self.v._check_acyclicity(theory)

    def test_no_priorities_passes(self):
        theory = _theory(_reason(id="r1"))
        self.v._check_acyclicity(theory)

    def test_acyclic_chain_passes(self):
        r1, r2, r3 = _reason(id="r1"), _reason(id="r2"), _reason(id="r3")
        theory = _theory(
            r1,
            r2,
            r3,
            priorities=[
                Priority(higher="r1", lower="r2"),
                Priority(higher="r2", lower="r3"),
            ],
        )
        self.v._check_acyclicity(theory)

    def test_direct_cycle(self):
        r1, r2 = _reason(id="r1"), _reason(id="r2")
        theory = _theory(
            r1,
            r2,
            priorities=[
                Priority(higher="r1", lower="r2"),
                Priority(higher="r2", lower="r1"),
            ],
        )
        with pytest.raises(CyclicPriorityError):
            self.v._check_acyclicity(theory)

    def test_indirect_cycle(self):
        r1, r2, r3 = _reason(id="r1"), _reason(id="r2"), _reason(id="r3")
        theory = _theory(
            r1,
            r2,
            r3,
            priorities=[
                Priority(higher="r1", lower="r2"),
                Priority(higher="r2", lower="r3"),
                Priority(higher="r3", lower="r1"),
            ],
        )
        with pytest.raises(CyclicPriorityError):
            self.v._check_acyclicity(theory)

    def test_diamond_acyclic_passes(self):
        r1, r2, r3, r4 = (
            _reason(id="r1"),
            _reason(id="r2"),
            _reason(id="r3"),
            _reason(id="r4"),
        )
        theory = _theory(
            r1,
            r2,
            r3,
            r4,
            priorities=[
                Priority(higher="r1", lower="r2"),
                Priority(higher="r1", lower="r3"),
                Priority(higher="r2", lower="r4"),
                Priority(higher="r3", lower="r4"),
            ],
        )
        self.v._check_acyclicity(theory)


# ---------------------------------------------------------------------------
# _check_redundancy
# ---------------------------------------------------------------------------


class TestCheckRedundancy:
    def setup_method(self):
        self.v = ReasonBasedValidator()

    def test_no_redundancy_no_warning(self, caplog):
        r1 = _reason("p", "q", "r1")
        r2 = _reason("p", "r", "r2")
        theory = _theory(r1, r2)
        with caplog.at_level(logging.WARNING):
            self.v._check_redundancy(theory)
        assert not caplog.records

    def test_redundant_reasons_warns(self, caplog):
        r1 = _reason("humans", "save G1", "r1")
        r2 = _reason("humans", "save G1", "r2")
        theory = _theory(r1, r2)
        with caplog.at_level(logging.WARNING):
            self.v._check_redundancy(theory)
        assert len(caplog.records) == 1
        assert "r1" in caplog.records[0].message
        assert "r2" in caplog.records[0].message

    def test_same_premise_different_conclusion_no_warning(self, caplog):
        r1 = _reason("p", "q", "r1")
        r2 = _reason("p", "r", "r2")
        theory = _theory(r1, r2)
        with caplog.at_level(logging.WARNING):
            self.v._check_redundancy(theory)
        assert not caplog.records
