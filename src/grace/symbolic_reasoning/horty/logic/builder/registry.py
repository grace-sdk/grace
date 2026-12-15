from grace.symbolic_reasoning.horty.logic._defaults import DEFAULT_REPRESENTATION
from grace.symbolic_reasoning.horty.logic.builder.base import TheoryBuilder

_REGISTRY: dict[str, type[TheoryBuilder]] = {}


def register(name: str, cls: type[TheoryBuilder]) -> None:
    _REGISTRY[name] = cls


def list_builders() -> list[str]:
    return list(_REGISTRY.keys())


def get_builder(name: str = DEFAULT_REPRESENTATION) -> type[TheoryBuilder]:
    if name not in _REGISTRY:
        from grace.symbolic_reasoning.horty.logic.exceptions import (
            UnknownRepresentationError,
        )

        raise UnknownRepresentationError(
            f"Unknown representation {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]
