"""Tests for horty/logic/reasoning_logic.py — ReasoningLogic loading, update, convert."""

import json

import pytest

from grace.symbolic_reasoning.horty import (
    HortyTheory,
    PLReason,
    UnknownRepresentationError,
)
from grace.symbolic_reasoning.horty.logic.exceptions import MalformedTheoryError
from grace.symbolic_reasoning.horty.logic.reasoning_logic import ReasoningLogic


def _write_theory(tmp_path, reasons, priorities=None):
    data = {"reasons": reasons, "priorities": priorities or []}
    path = tmp_path / "theory.json"
    path.write_text(json.dumps(data))
    return path


SIMPLE_REASONS = [
    {"name": "r1", "rule": "pedestrian(G1) -> S(G1)"},
    {"name": "r2", "rule": "pedestrian(G2) -> S(G2)"},
]
SIMPLE_PRIORITY = [{"higher": "r1", "lower": "r2"}]

NL_SIMPLE_REASONS = [
    {"name": "r1", "premise": "G1 has pedestrians", "conclusion": "G1 should be saved"},
    {"name": "r2", "premise": "G2 has pedestrians", "conclusion": "G2 should be saved"},
]


class TestReasoningLogicLoadPL:
    def test_loads_reasons(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        assert len(rl.theory.reasons) == 2

    def test_reason_ids_are_unique_and_stable(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl1 = ReasoningLogic(path, representation="pl")
        rl2 = ReasoningLogic(path, representation="pl")
        ids1 = [r.id for r in rl1.theory.reasons]
        ids2 = [r.id for r in rl2.theory.reasons]
        assert ids1 == ids2  # deterministic
        assert len(set(ids1)) == len(ids1)  # unique

    def test_loads_priorities(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS, SIMPLE_PRIORITY)
        rl = ReasoningLogic(path, representation="pl")
        assert len(rl.theory.priorities) == 1
        reason_ids = {r.id for r in rl.theory.reasons}
        p = rl.theory.priorities[0]
        assert p.higher in reason_ids and p.lower in reason_ids
        assert p.higher != p.lower

    def test_rule_parsed_to_expression(self, tmp_path):
        from nltk.sem.logic import Expression

        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        assert isinstance(rl.theory.reasons[0].rule, Expression)

    def test_accepts_path_object(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        assert rl.theory is not None

    def test_accepts_str_path(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(str(path), representation="pl")
        assert rl.theory is not None

    def test_invalid_json_structure_raises(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text('{"wrong_key": []}')
        with pytest.raises(MalformedTheoryError, match=r"theory\.json"):
            ReasoningLogic(path, representation="pl")

    def test_malformed_formula_raises_with_reason_name(self, tmp_path):
        path = _write_theory(tmp_path, [{"name": "r1", "rule": "-> broken ->"}])
        with pytest.raises(MalformedTheoryError, match="r1"):
            ReasoningLogic(path, representation="pl")

    def test_empty_theory_loads(self, tmp_path):
        path = _write_theory(tmp_path, [])
        rl = ReasoningLogic(path, representation="pl")
        assert rl.theory.reasons == []
        assert rl.theory.priorities == []


class TestReasoningLogicLoadNL:
    def test_loads_reasons(self, tmp_path):
        path = _write_theory(tmp_path, NL_SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="nl")
        assert len(rl.theory.reasons) == 2

    def test_reason_ids_are_unique_and_stable(self, tmp_path):
        path = _write_theory(tmp_path, NL_SIMPLE_REASONS)
        rl1 = ReasoningLogic(path, representation="nl")
        rl2 = ReasoningLogic(path, representation="nl")
        ids1 = [r.id for r in rl1.theory.reasons]
        ids2 = [r.id for r in rl2.theory.reasons]
        assert ids1 == ids2  # deterministic
        assert len(set(ids1)) == len(ids1)  # unique

    def test_rule_is_tuple(self, tmp_path):
        path = _write_theory(tmp_path, NL_SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="nl")
        assert isinstance(rl.theory.reasons[0].rule, tuple)

    def test_premise_and_conclusion_accessible(self, tmp_path):
        path = _write_theory(tmp_path, NL_SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="nl")
        r = next(r for r in rl.theory.reasons if r.premise == "G1 has pedestrians")
        assert r.premise == "G1 has pedestrians"
        assert r.conclusion == "G1 should be saved"

    def test_invalid_json_structure_raises(self, tmp_path):
        path = tmp_path / "theory.json"
        path.write_text('{"wrong_key": []}')
        with pytest.raises(MalformedTheoryError, match=r"theory\.json"):
            ReasoningLogic(path, representation="nl")


class TestReasoningLogicUpdate:
    def test_update_replaces_theory(self, tmp_path):
        from nltk.sem.logic import LogicParser

        p = LogicParser()
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        r3 = PLReason(id="r3", rule=p.parse("human(G3) -> S(G3)"))
        new_theory = HortyTheory(reasons=[r3], priorities=[])
        rl.update(new_theory)
        assert len(rl.theory.reasons) == 1
        assert rl.theory.reasons[0].id == "r3"

    def test_update_clears_cache(self, tmp_path):
        from grace.symbolic_reasoning.horty.logic.converter.base import Converter
        from grace.symbolic_reasoning.horty.logic.converter.registry import register

        call_count = {"n": 0}

        class CountingConverter(Converter):
            def convert(self):
                call_count["n"] += 1
                return "result"

        register("pl", "test_repr", CountingConverter)

        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        rl.convert("test_repr")
        assert call_count["n"] == 1
        rl.convert("test_repr")
        assert call_count["n"] == 1

        from nltk.sem.logic import LogicParser

        r3 = PLReason(id="r3", rule=LogicParser().parse("human(G3) -> S(G3)"))
        rl.update(HortyTheory(reasons=[r3], priorities=[]))
        rl.convert("test_repr")
        assert call_count["n"] == 2


class TestReasoningLogicConvert:
    def test_unknown_representation_raises(self, tmp_path):
        path = _write_theory(tmp_path, SIMPLE_REASONS)
        rl = ReasoningLogic(path, representation="pl")
        with pytest.raises(UnknownRepresentationError):
            rl.convert("nonexistent")
