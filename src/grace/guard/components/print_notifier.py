"""PrintNotifier: prints violation info to stdout. No internal log.

Implements the `HumanNotifier` Protocol (see `grace.guard.component_protocols`),
including the optional `set_notification_feed` capability for surfacing
notices in the viewer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Generic

from grace._types import ActionT, GuidingRulesT
from grace.guard.component_protocols import NoticeSink


class PrintNotifier(Generic[GuidingRulesT, ActionT]):
    """Notifier that prints violation info to stdout. Implements `HumanNotifier`.

    Requires: nothing
    Optional capability: `set_notification_feed` — composers (a viewer's
    session's `window.connect`, or a hand-written script) hand it a
    `NoticeSink`; `notify` then also pushes a structured notice there, so the
    violation appears in the viewer's notifications area. Without a
    feed, behavior is print-to-terminal.

    Record-keeping lives on the guard's `log` (the structured event log built
    directly into `Guard`). Implement a custom notifier for other side-effects
    (alarm, Slack, MQTT, file write, etc.).
    """

    def __init__(self) -> None:
        self._notification_feed: NoticeSink | None = None

    def set_notification_feed(self, feed: NoticeSink) -> None:
        """Capability method (convention of `set_seed`/`set_log_sink`): hold a
        sink and push each notice to it in addition to printing."""
        self._notification_feed = feed

    def notify(
        self, action: ActionT, violated_rules: GuidingRulesT, obs: object
    ) -> None:
        notice: Mapping[str, Any] = {
            "action": repr(action),
            "violated_rules": [str(r) for r in violated_rules],
        }
        print(f"[Guard] Action {notice['action']} violates: {notice['violated_rules']}")
        if self._notification_feed is not None:
            self._notification_feed.push(notice)
