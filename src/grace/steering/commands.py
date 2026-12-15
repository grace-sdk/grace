"""The commands lane: steering as rows (the frontend split's write-back path).

Both directions of the process split meet in the store file — events flow
agent → file → viewer, commands flow viewer → file → agent. A command is an
ordinary event row on the `commands` lane, written by WHOEVER steers into
their OWN run and addressed via the payload's `target` (the steered agent's
run_id). Append-only like everything else: "applied" is visible as the
agent's own subsequent events, a rejection as a `command_failed` row.

The message shapes, their preconditions and the obligations of both sides
are SPECIFIED in docs/store-protocol.md (§4.1 commands, §4.2 status, §5 roles);
this module implements them and is not their definition.

Two halves:

`CommandWriter` — the steering side's sliver: compose a store (its own
instance over the shared file) and `send(kind, target, **fields)`.

`CommandPoller` — the agent side's translator: tails the `commands` lane
(the store's generic cross-run `tail`) and dispatches rows addressed to THIS
agent's current run into `RunControls` calls. Consumes only rows NEWER THAN
ITS START — orphaned commands from a previous life never fire.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from grace._capabilities import require

if TYPE_CHECKING:
    from grace.steering.run_control import RunControls

logger = logging.getLogger(__name__)

COMMANDS_CHANNEL = "commands"
STATUS_CHANNEL = "status"

_POLL_INTERVAL_S = 0.5


class CommandWriter:
    """The steering side's write sliver: target-addressed command rows.

    `store` is this PROCESS's own writer instance over the shared file
    (never the agent's — command rows land in the writer's own run). The
    emitter labels who steers (shows in the audit trail)."""

    def __init__(self, store: Any, *, emitter: str = "viewer") -> None:
        require(
            store,
            "push",
            f"{type(store).__name__} cannot push — pass a StoreWriter "
            f"(e.g. your own SqliteSession over the shared file).",
        )
        self._store = store
        self._emitter = emitter

    def send(self, kind: str, target: str, **fields: Any) -> None:
        """One command row: `{"kind": kind, "target": target, **fields}`."""
        self._store.push(
            COMMANDS_CHANNEL,
            {"kind": kind, "target": target, **fields},
            emitter=self._emitter,
        )


class CommandPoller:
    """The agent side: translate command rows into control calls.

    Composed IN the agent process next to the session:

        poller = CommandPoller(grace.store, session.controls).start()

    Dispatch targets the thread-safe `RunControls` surface only — every
    command, `load_theory` included, passes the controls' provably-parked
    checks. Dispatch failures (a rejected feedback, an invalid theory
    record) are logged and contained: a bad command must not kill the
    poller, and the trail shows the command row without the effects it
    failed to cause.

    The poller ANNOUNCES itself: for every run of the agent it pushes one
    steering descriptor on the `status` lane (emitter `commands`)::

        {"kind": "steering", "commands": [...], "feedback_fields": [...] | None}

    `commands` lists exactly the kinds this composition can serve (step and
    replay always; feedback iff a handler is wired; load_theory iff a theory
    restorer is wired). A viewer renders steering only for runs carrying
    this row — no poller, no descriptor, no buttons — and builds the
    feedback form from the declared fields (the handler itself never leaves
    the agent process).
    """

    def __init__(
        self,
        store: Any,
        controls: RunControls,
        *,
        interval: float = _POLL_INTERVAL_S,
    ) -> None:
        for method in ("tail", "push"):
            require(
                store,
                method,
                f"{type(store).__name__} has no {method} — the poller "
                f"needs the agent's own session (generic lane tail + push).",
            )
        if not hasattr(store, "run_id"):
            raise TypeError(
                f"{type(store).__name__} has no run_id — the poller addresses "
                f"its descriptor and filters command targets by the agent's run."
            )
        self._store = store
        self._controls = controls
        self._interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._announced_run: str | None = None
        # Only rows newer than our start: initialize the cursor to the
        # lane's current end so a previous life's rows never fire.
        self._after_rowid = max(
            (row["rowid"] for row in store.tail(COMMANDS_CHANNEL, 0)),
            default=0,
        )

    # ── lifecycle ────────────────────────────────────────────────────────

    def start(self) -> CommandPoller:
        """Start the daemon polling thread (idempotent)."""
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._run, name="grace-command-poller", daemon=True
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Stop polling (idempotent); the thread ends within one interval."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval * 4)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.drain()
            except Exception:  # pragma: no cover — the loop must survive
                logger.warning("command poll failed", exc_info=True)

    # ── the steering descriptor ──────────────────────────────────────────

    def descriptor(self) -> dict[str, Any]:
        """What this composition can serve, as announced per run."""
        commands = ["step", "replay"]
        fields = None
        if self._controls.feedback_available:
            commands.append("feedback")
            declared = self._controls.feedback_fields
            fields = [dict(f) for f in declared] if declared else None
        if self._controls.restore_available:
            commands.append("load_theory")
        return {"kind": "steering", "commands": commands, "feedback_fields": fields}

    def _announce_if_new_run(self) -> None:
        run_id = self._store.run_id
        if run_id is None or run_id == self._announced_run:
            return  # no run minted yet, or this run already carries it
        self._store.push(STATUS_CHANNEL, self.descriptor(), emitter="commands")
        self._announced_run = run_id

    # ── one poll (public for tests and manual driving) ──────────────────

    def drain(self) -> int:
        """Announce the descriptor into a fresh run if needed, then fetch and
        dispatch all new commands addressed to this agent's CURRENT run;
        returns how many were dispatched. Rows for other targets advance the
        cursor but are ignored (they are some other agent's mail)."""
        try:
            self._announce_if_new_run()
        except Exception:
            logger.warning("steering descriptor push failed", exc_info=True)
        rows = self._store.tail(COMMANDS_CHANNEL, self._after_rowid)
        dispatched = 0
        for row in rows:
            self._after_rowid = row["rowid"]
            payload = row["payload"]
            if payload.get("target") != self._store.run_id:
                continue
            try:
                if self._dispatch(payload):
                    dispatched += 1
            except Exception as exc:
                logger.warning("command dispatch failed: %r", payload, exc_info=True)
                self._report_failure(payload, exc)
        return dispatched

    def _report_failure(self, payload: Mapping[str, Any], exc: Exception) -> None:
        """A rejected command (invalid feedback, invalid theory record, run
        not parked) becomes a row in the agent's run, so the steering side
        sees WHY nothing happened — the trail's answer to the command."""
        try:
            self._store.push(
                STATUS_CHANNEL,
                {
                    "kind": "command_failed",
                    "command": payload.get("kind"),
                    "error": str(exc),
                },
                emitter="commands",
            )
        except Exception:
            logger.warning("command failure report failed", exc_info=True)

    def _dispatch(self, payload: Mapping[str, Any]) -> bool:
        kind = payload.get("kind")
        if kind == "step":
            self._controls.step_once()
        elif kind == "replay":
            self._controls.request_restart()
        elif kind == "feedback":
            self._controls.submit_feedback(payload.get("values") or {})
        elif kind == "load_theory":
            self._controls.restore_theory(payload.get("record") or {})
        else:
            logger.warning("unknown command kind %r — skipped", kind)
            return False
        return True
