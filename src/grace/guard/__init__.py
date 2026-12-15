"""Guard subsystem — Level 2 surface.

Exposes:
  - The abstract contracts: the four component Protocols + `ViolationStrategy`.
  - The fixed SDK `Guard` class users pass to `build_guard`.

Pluggable components (`PrintNotifier`, `CLIHandoff`, `ConstantDefaultSelector`) live
at `grace.guard.components` — concrete impls of the leaf component Protocols.

SDK-provided violation strategies (`DefaultOnly`, `RetriggerOrDefault`,
`RetriggerOrHuman`) live at `grace.guard.strategies` — concrete impls of
`ViolationStrategy` that compose components.

The outcome sum type (`GuardOutcome`, `ConfirmedAction`, `Retrigger`,
`HumanSelectedAction`, `DefaultAction`) is GRACE's internal protocol with the
guard — users never construct or pattern-match on them in adapter code.
Available at `grace.guard.outcome` for the rare audience that needs them
(custom-strategy authors, tests).

TypeVars (`ActionT`, `ObsT`, `GuidingRulesT`) live at `grace._types` and are
imported directly from there by anyone writing generic guard implementations.
"""

from grace.guard.component_protocols import (
    ConformanceAuditor as ConformanceAuditor,
)
from grace.guard.component_protocols import (
    DefaultActionSelector as DefaultActionSelector,
)
from grace.guard.component_protocols import (
    HumanHandoff as HumanHandoff,
)
from grace.guard.component_protocols import (
    HumanNotifier as HumanNotifier,
)
from grace.guard.component_protocols import (
    NoticeSink as NoticeSink,
)
from grace.guard.component_protocols import (
    NotificationFeedReceiver as NotificationFeedReceiver,
)
from grace.guard.guard import Guard as Guard
from grace.guard.violation_strategy_protocol import (
    ViolationStrategy as ViolationStrategy,
)

__all__ = [
    # Component Protocols (users implement)
    "ConformanceAuditor",
    "DefaultActionSelector",
    "HumanNotifier",
    "NoticeSink",
    "NotificationFeedReceiver",
    "HumanHandoff",
    # Violation-strategy Protocol (users may implement; SDK provides 3 impls)
    "ViolationStrategy",
    # The SDK Guard skeleton (fixed class — pass to build_guard)
    "Guard",
]
