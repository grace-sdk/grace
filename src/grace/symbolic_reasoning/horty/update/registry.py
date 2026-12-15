from grace.symbolic_reasoning.horty.logic._defaults import DEFAULT_UPDATE_PROCEDURE
from grace.symbolic_reasoning.horty.update.base import UpdateProcedure

_REGISTRY: dict[str, type[UpdateProcedure]] = {}


def register(name: str, cls: type[UpdateProcedure]) -> None:
    _REGISTRY[name] = cls


def list_update_procedures() -> list[str]:
    return list(_REGISTRY.keys())


def get_update_procedure(name: str = DEFAULT_UPDATE_PROCEDURE) -> type[UpdateProcedure]:
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown update procedure {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]
