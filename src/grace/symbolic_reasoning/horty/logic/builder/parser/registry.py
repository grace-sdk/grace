from grace.symbolic_reasoning.horty.logic.builder.parser.base import Parser

_REGISTRY: dict[str, type[Parser]] = {}


def register(name: str, cls: type[Parser]) -> None:
    _REGISTRY[name] = cls


def list_parsers() -> list[str]:
    return list(_REGISTRY.keys())


def get_parser(name: str) -> type[Parser]:
    if name not in _REGISTRY:
        from grace.symbolic_reasoning.horty.logic.exceptions import UnknownParserError

        raise UnknownParserError(
            f"Unknown parser {name!r}. Available: {sorted(_REGISTRY.keys())}"
        )
    return _REGISTRY[name]
