"""User-facing builders. Each constructs the chosen backend/architecture/skeleton
and applies whatever SDK-side wrapping that component type needs.

A clear TypeError at construction s raised if a required parameter is missing or an unexpected one
is passed.
"""

from typing import Any

from grace._capabilities import require
from grace._types import (
    ActionT,
    GuidingRulesT,
    ObsT,
    TheoryT,
)
from grace.dmm.dmm_skeleton import DMMSkeleton, _DMMInner, _StreamingDMMInner
from grace.guard.guard import Guard
from grace.symbolic_reasoning.sr_skeleton import SRSkeleton, _SRInner


def build_dmm(
    architecture_class: (
        type[_DMMInner[ObsT, GuidingRulesT, ActionT]]
        | type[_StreamingDMMInner[ObsT, GuidingRulesT, ActionT]]
    ),
    **kwargs: Any,
) -> DMMSkeleton[ObsT, GuidingRulesT, ActionT]:
    """Construct a DMM architecture and wrap it in `DMMSkeleton` (logging + push-DI).

    Args:
        architecture_class: A class whose instances have EXACTLY ONE of the
            two decision methods: `act` (one finished action per decision;
            optionally `rethink`) or `act_stream` (the action delivered as a
            stream of pieces). The architecture stays SDK-independent — no
            inheritance from SDK base classes required.
        **kwargs: Forwarded to `architecture_class(**kwargs)`.

    Returns:
        A `DMMSkeleton` wrapping the constructed architecture — ready to pass to
        GRACE. The skeleton always exposes `act()`, `act_stream()` and
        `rethink()`; which of them the wrapped architecture supports is
        reported by `supports_act` / `supports_act_stream` / `supports_rethink`.

    Raises:
        TypeError: if the constructed instance has neither `act` nor
            `act_stream`, or both.
    """
    return DMMSkeleton(architecture_class(**kwargs))


def build_guard(
    guard_class: type[Guard[ObsT, GuidingRulesT, ActionT]],
    **kwargs: Any,
) -> Guard[ObsT, GuidingRulesT, ActionT]:
    """Construct the SDK Guard.

    Guard's `__init__` validates each injected component (auditor,
    on_violation strategy, notifier) via `check_component`, so misconfiguration
    surfaces here with a clear error rather than later as an AttributeError.

    Args:
        guard_class: The `Guard` class (or a subclass / third-party variant).
        **kwargs: Forwarded to `guard_class(**kwargs)` — typically
            `conformance_auditor=`, `on_violation=`, `notifier=`.

    Returns:
        An instance of the requested guard class — ready to pass to GRACE.
    """
    return guard_class(**kwargs)


def build_sr(
    sr_class: type[_SRInner[ObsT, GuidingRulesT, TheoryT]],
    *,
    feedback: bool = True,
    **kwargs: Any,
) -> SRSkeleton[ObsT, GuidingRulesT, TheoryT]:
    """Construct an SR backend and wrap it in `SRSkeleton` (logging + push-DI).

    Args:
        sr_class: A class whose instances have an `infer` method (and typically a
            `theory` property). The backend stays SDK-independent — no inheritance
            from SDK base classes required.
        feedback: whether an interactive session offers operator feedback
            for this SR (default True — offered whenever the SR can update
            and declares an operator form). False switches only that offer
            off; `update()` from code keeps working. Not forwarded.
        **kwargs: Forwarded to `sr_class(**kwargs)` (e.g. `theory_path`,
            `conflict_checker`, `representation`).

    Returns:
        An `SRSkeleton` wrapping the constructed backend — ready to pass to GRACE.

    Raises:
        TypeError: if the constructed instance lacks an `infer` method.
    """
    inner = sr_class(**kwargs)
    require(
        inner,
        "infer",
        f"{sr_class.__name__} does not implement the SR interface "
        f"(missing `infer` method)",
    )
    return SRSkeleton(inner, offers_feedback=feedback)
