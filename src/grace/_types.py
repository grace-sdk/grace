"""Centralized TypeVar declarations for the GRACE SDK.

Parameter-order convention: every generic class in the SDK parameterizes over
the subset of the canonical tuple

    (ObsT, GroundingsT, GuidingRulesT, ActionT, TheoryT, GuidanceT, AgentObsT)

in that fixed order, omitting what it doesn't use. Variance-suffixed variants
(`*_contra`, `*_co`) occupy their base name's position. The order follows the
pipeline's dataflow: observation in → groundings → rules inferred → action out;
backend/architecture internals (theory, guidance) last. Enforced by a test in
tests/test_types.py.

Invariant TypeVars (used by Generic classes, dataclasses, public method signatures):
- `ActionT`, `ObsT`            : user-fixed (env); unbounded.
- `TheoryT`                    : SR-engine-fixed; unbounded (no shared interface yet).
- `GuidingRulesT`              : SR-engine-fixed; bound=Iterable (engine output contract).
- `GroundingsT`                : SR-engine-input-fixed; bound=Iterable (engine input contract).
- `GuidanceT`, `AgentObsT`     : DMM-architecture-fixed; unbounded.

Variant TypeVars (used by Protocols):
- `*_contra`                   : contravariant — TypeVar appears only as a method *input*.
- `*_co`                       : covariant     — TypeVar appears only as a method *output*.
TypeVars appearing in BOTH input and output positions in the same Protocol stay
invariant (e.g. `GuidingRulesT` in `ConformanceAuditor.conformance_audit`).
"""

from collections.abc import Iterable
from typing import Any, TypeVar

# --- Invariant ---
ActionT = TypeVar("ActionT")
ObsT = TypeVar("ObsT")
GuidingRulesT = TypeVar("GuidingRulesT", bound=Iterable[Any])
GuidanceT = TypeVar("GuidanceT")
AgentObsT = TypeVar("AgentObsT")
GroundingsT = TypeVar("GroundingsT", bound=Iterable[Any])
TheoryT = TypeVar("TheoryT")

# --- Contravariant (Protocol-input position) ---
ActionT_contra = TypeVar("ActionT_contra", contravariant=True)
ObsT_contra = TypeVar("ObsT_contra", contravariant=True)
GuidingRulesT_contra = TypeVar(
    "GuidingRulesT_contra", contravariant=True, bound=Iterable[Any]
)

# --- Covariant (Protocol-output position) ---
ActionT_co = TypeVar("ActionT_co", covariant=True)
GroundingsT_co = TypeVar("GroundingsT_co", covariant=True, bound=Iterable[Any])
GuidingRulesT_co = TypeVar("GuidingRulesT_co", covariant=True, bound=Iterable[Any])
GuidanceT_co = TypeVar("GuidanceT_co", covariant=True)
AgentObsT_co = TypeVar("AgentObsT_co", covariant=True)
TheoryT_co = TypeVar("TheoryT_co", covariant=True)
