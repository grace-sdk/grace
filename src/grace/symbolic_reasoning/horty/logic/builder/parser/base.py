from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nltk.sem.logic import Expression


class Parser(ABC):
    @abstractmethod
    def parse(self, formula: str) -> Expression:
        """Parse a raw formula string into an NLTK Expression. Raises if formula is invalid."""
