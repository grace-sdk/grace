from __future__ import annotations

from typing import TYPE_CHECKING

from grace.symbolic_reasoning.horty.logic.builder.parser.base import Parser
from grace.symbolic_reasoning.horty.logic.builder.parser.registry import register

if TYPE_CHECKING:
    from nltk.sem.logic import Expression


_INSTALL_MSG = "pip install 'grace-sdk[pl]'"


def _require_nltk() -> None:
    try:
        import nltk  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"The PL representation requires nltk. Install with: {_INSTALL_MSG}"
        ) from exc


class StandardParser(Parser):
    def __init__(self) -> None:
        _require_nltk()
        from nltk.sem.logic import LogicParser

        self._parser = LogicParser()

    def parse(self, formula: str) -> Expression:
        """Parse a formula string into an NLTK Expression.

        Formula strings must use NLTK syntax:
          - negation:    -S(G)
          - conjunction: P(x) & Q(y)
          - implication: S(G) -> K(G)
        """
        return self._parser.parse(formula)


register("standard", StandardParser)
