from grace.symbolic_reasoning.horty.engines.base import InferenceEngine
from grace.symbolic_reasoning.horty.logic._defaults import DEFAULT_ENGINE

_REGISTRY: dict[str, type[InferenceEngine]] = {}


def register(name: str, cls: type[InferenceEngine]) -> None:
    _REGISTRY[name] = cls


def list_engines() -> list[str]:
    return list(_REGISTRY.keys())


def get_engine(name: str = DEFAULT_ENGINE) -> type[InferenceEngine]:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown engine {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]
