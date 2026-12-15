from grace.symbolic_reasoning.horty.logic.converter.base import Converter

_REGISTRY: dict[tuple[str, str], type[Converter]] = {}


def register(source: str, target: str, cls: type[Converter]) -> None:
    if not issubclass(cls, Converter):
        raise TypeError(f"{cls.__name__} must subclass Converter")
    if (source, target) in _REGISTRY:
        raise ValueError(f"Converter already registered for ({source!r}, {target!r})")
    _REGISTRY[(source, target)] = cls


def list_converters() -> list[tuple[str, str]]:
    return list(_REGISTRY.keys())


def get_converter(source: str, target: str) -> type[Converter]:
    key = (source, target)
    if key not in _REGISTRY:
        from grace.symbolic_reasoning.horty.logic.exceptions import (
            UnknownRepresentationError,
        )

        raise UnknownRepresentationError(
            f"No converter from {source!r} to {target!r}. "
            f"Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[key]
