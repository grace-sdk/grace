"""Construction-time structural validation shared by SDK composition points.

The whole-protocol form of `grace._capabilities.require`: a composition point
that ALWAYS needs a component role (a required contract) checks it here —
absence must surface at construction time, with a message that names the
fix, rather than as an AttributeError later, mid-run. The method check is the
same `supports` every other capability check uses.

Out of scope, deliberately: coherence checks between components (e.g. "a
renderer was given but the view has no environment panel"). Those have
per-site conditions and prose and stay inline at their composition points.
"""

from __future__ import annotations

from grace._capabilities import supports


def check_component(obj: object, protocol: type, method: str, *, hint: str) -> None:
    """Raise TypeError unless `obj` structurally provides `protocol`.

    Verifies `isinstance(obj, protocol)` (`protocol` must be
    `runtime_checkable`) AND `supports(obj, method)` — the explicit method
    check matters on Python 3.11, where a protocol isinstance only tests
    attribute presence.

    `hint` is required: the remedial tail appended to the standard message —
    what the caller should do about the failure (which method to implement,
    which builder flag or ready-made component to use). Every check teaches
    the fix, not just the failure.
    """
    if isinstance(obj, protocol) and supports(obj, method):
        return
    raise TypeError(
        f"{type(obj).__name__} does not implement {protocol.__name__} "
        f"(expected method {method!r}) — {hint}"
    )
