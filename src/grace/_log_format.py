"""Log-entry representations of domain objects.

The audit trail serializes rule/reason objects structurally.
"""

from typing import Any


def describe_reason(r: Any) -> dict[str, Any]:
    """Structural log form of a Reason-shaped object (typed contract).

    Requires `id`, `premise`, and `conclusion` attributes; premise/conclusion
    are stringified (they may be nltk Expressions, plain strings, …).
    `metadata` (when non-empty) and `primitive_action` (when set) are included
    reason classes without the attributes still serialize
    """
    out: dict[str, Any] = {
        "id": r.id,
        "premise": str(r.premise),
        "conclusion": str(r.conclusion),
    }
    primitive_action = getattr(r, "primitive_action", None)
    if primitive_action is not None:
        out["primitive_action"] = primitive_action
    metadata = getattr(r, "metadata", None)
    if metadata:
        out["metadata"] = dict(metadata)
    return out


def describe_rule(rule: object) -> dict[str, Any] | str:
    """Structural log form of *any* rule object (duck contract).

    Reason-shaped rules get the full `describe_reason` dict; anything else
    (plain strings, custom SR-backend rule types) falls back to `str(rule)`.
    """
    if hasattr(rule, "id") and hasattr(rule, "premise") and hasattr(rule, "conclusion"):
        return describe_reason(rule)
    return str(rule)
