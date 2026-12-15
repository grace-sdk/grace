from abc import ABC, abstractmethod

from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory


class Converter(ABC):
    def __init__(self, theory: HortyTheory) -> None:
        self._theory = theory

    @abstractmethod
    def convert(self) -> object:
        """Convert HortyTheory to a specific representation."""
