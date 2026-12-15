"""Component Protocols for the guard subsystem.

User-implemented strategies that guard skeletons compose:
  - `ConformanceAuditor`     — judges whether an action conforms to the rules.
  - `DefaultActionSelector`  — picks a safe fallback action on violation.
  - `HumanNotifier`          — informs a human of a rule violation.
  - `HumanHandoff`           — asks a human to choose a replacement action.

Plus the two halves of the notification wiring:
  - `NoticeSink`                 — anything a notifier can push a structured
                                   notice to (e.g. a viewer's notification feed).
  - `NotificationFeedReceiver`   — the notifier-side capability of accepting
                                   such a sink (`set_notification_feed`);
                                   composers validate against it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from grace._types import (
    ActionT,
    ActionT_contra,
    GuidingRulesT,
    GuidingRulesT_contra,
    ObsT_contra,
)


@runtime_checkable
class NoticeSink(Protocol):
    """Anything a notifier can push a structured notice to (e.g. a viewer's
    NotificationFeed, whose widget renders it in the web interface). A notice
    is information, not markup: a mapping of display-ready primitives — the
    frontend owns all presentation.

    Declared guard-side (the notifier is the pushing party) so notifiers can
    type their sink without importing any viewer.
    """

    def push(self, notice: Mapping[str, Any]) -> None:
        """Accept one structured notice (display-ready primitives)."""
        ...


@runtime_checkable
class NotificationFeedReceiver(Protocol):
    """The notifier-side capability: accept the `NoticeSink` to push notices
    into. A setter-injection capability in the style of
    ``set_seed``/``set_log_sink`` (`grace._capabilities`), but declared here —
    only guard notifiers implement it, and this file is where both halves of
    the notification wiring live. Composers (`WebInterface.connect`) validate
    a notifier against this protocol before wiring the feed in.
    """

    def set_notification_feed(self, feed: NoticeSink) -> None:
        """Hold the sink; subsequent ``notify`` calls push notices into it."""
        ...


@runtime_checkable
class ConformanceAuditor(Protocol[ObsT_contra, GuidingRulesT, ActionT_contra]):
    """User-implemented strategy: checks whether an action conforms to the binding rules.

    Returns the violated rules (same collection type as the full rules list).
    An empty collection means the action conforms.

    `GuidingRulesT` stays invariant: `conformance_audit` takes rules as input AND
    returns rules (the violated subset) of the same type.
    """

    def conformance_audit(
        self, action: ActionT_contra, rules: GuidingRulesT, obs: ObsT_contra
    ) -> GuidingRulesT:
        """Return the subset of rules violated by action; empty = conforms."""
        ...


@runtime_checkable
class DefaultActionSelector(Protocol[ObsT_contra, GuidingRulesT_contra, ActionT]):
    """User-provided or SDK-provided strategy: selects a safe fallback action.

    `ActionT` stays invariant: `select_default` takes an action as input AND returns
    an action of the same type.
    """

    def select_default(
        self,
        action: ActionT,
        violated_rules: GuidingRulesT_contra,
        obs: ObsT_contra,
    ) -> ActionT:
        """Return a safe fallback action given the violated rules and observation."""
        ...


@runtime_checkable
class HumanNotifier(Protocol[ObsT_contra, GuidingRulesT_contra, ActionT_contra]):
    """SDK-provided or user-provided strategy: informs a human of a rule violation.

    Convention for surfacing notices in a web interface: implement the
    capability method ``set_notification_feed(feed)`` (receiving a
    `NoticeSink`; the `NotificationFeedReceiver` protocol above) and, in
    ``notify``,
    push a structured notice — extracted primitives, not markup — to the held
    feed. Composers (`WebInterface.connect`, called by a viewer's session, or a
    hand-written script) wire the feed in; `PrintNotifier` ships with the
    capability.
    """

    def notify(
        self,
        action: ActionT_contra,
        violated_rules: GuidingRulesT_contra,
        obs: ObsT_contra,
    ) -> None:
        """Notify a human that action violated the given rules."""
        ...


@runtime_checkable
class HumanHandoff(Protocol[ObsT_contra, GuidingRulesT_contra, ActionT]):
    """User-provided or SDK-provided strategy: asks a human to choose a replacement action.

    Only required by RetriggerOrHumanGuard.

    `ActionT` stays invariant: `decide` takes an action as input AND returns one of
    the same type.
    """

    def decide(
        self,
        action: ActionT,
        violated_rules: GuidingRulesT_contra,
        obs: ObsT_contra,
    ) -> ActionT:
        """Ask a human to choose a replacement action; return their choice."""
        ...
