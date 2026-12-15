"""Tests for horty/logic/parser/ — StandardParser and registry."""

import pytest

pytest.importorskip("nltk")

from nltk.sem.logic import Expression, LogicalExpressionException

from grace.symbolic_reasoning.horty.logic.builder.parser.registry import (
    get_parser,
    list_parsers,
)
from grace.symbolic_reasoning.horty.logic.builder.parser.standard import StandardParser
from grace.symbolic_reasoning.horty.logic.exceptions import UnknownParserError


class TestStandardParser:
    def test_parse_implication_returns_expression(self):
        p = StandardParser()
        expr = p.parse("pedestrian(G1) -> S(G1)")
        assert isinstance(expr, Expression)

    def test_parse_negation(self):
        p = StandardParser()
        expr = p.parse("-S(G1)")
        assert isinstance(expr, Expression)

    def test_parse_conjunction(self):
        p = StandardParser()
        expr = p.parse("pedestrian(G1) & human(G1)")
        assert isinstance(expr, Expression)

    def test_parse_implication_premise_and_conclusion(self):
        p = StandardParser()
        expr = p.parse("pedestrian(G1) -> S(G1)")
        assert str(expr.first) == "pedestrian(G1)"
        assert str(expr.second) == "S(G1)"

    def test_parse_invalid_formula_raises(self):
        p = StandardParser()
        with pytest.raises(LogicalExpressionException):
            p.parse("-> -> broken")


class TestParserRegistry:
    def test_standard_parser_registered(self):
        assert "standard" in list_parsers()

    def test_get_standard_parser_returns_class(self):
        cls = get_parser("standard")
        assert cls is StandardParser

    def test_get_unknown_parser_raises(self):
        with pytest.raises(UnknownParserError):
            get_parser("nonexistent")
