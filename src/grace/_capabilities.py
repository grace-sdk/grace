"""Structural capability protocols and the two capability helpers.

A capability is a method a component MAY have. Every capability check in the
SDK goes through exactly one of two helpers, chosen by one question — if the
method is missing, does anything else have to behave differently?

  - No → a HOOK: `call_hook(component, name, *args)` calls the method if the
    component has it and otherwise does nothing. The component itself is the
    beneficiary — it receives something (a seed, a log sink, the action id)
    or is notified (a new run starts, the next step is a revision); nobody
    notices its absence.
  - Yes → a FEATURE: `supports(component, name)` answers "can it do this?"
    BEFORE use — the method exists and the component does not veto it via a
    `supports_<name>` attribute (a skeleton always defines the method and
    reports its wrapped backend's ability through that attribute). Someone
    else depends on the effect, and what follows from a "no" is that
    consumer's policy: degrade (the viewer hides a button), refuse an
    assembly conditionally (a retrigger guard needs `rethink`), or refuse
    always (a required contract — `require`, or `_validation.check_component`
    for a whole protocol). Calling an unsupported feature anyway raises
    `grace.exceptions.UnsupportedCapabilityError`.

Not capability checks (plain attribute reads): DECLARATIONS a component makes
about itself (`produces_retrigger`, `max_retrigger` — inputs to a pairing
check), STATE (`has_inferred`, `run_id`), and data fields of records.

SDK-wide hooks (ANY component of ANY subsystem may declare them; their call
shapes are the Protocols below):
  - `set_seed(seed: int)` — receive the reproducibility seed (see `GRACE(seed=...)`).
  - `set_log_sink(sink)`  — receive the SDK log sink to emit structured events into.
A hook implemented by one subsystem's components only is declared in that
subsystem's `component_protocols` instead (e.g. `guard.NotificationFeedReceiver`).
"""

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


def call_hook(component: object, name: str, *args: Any, **kwargs: Any) -> None:
    """HOOK: call ``component.<name>(*args, **kwargs)`` if the component has
    that method; otherwise do nothing. `component` may be None (an absent
    optional subsystem) — nothing to call then either."""
    method = getattr(component, name, None)
    if callable(method):
        method(*args, **kwargs)


def supports(component: object, name: str) -> bool:
    """FEATURE: whether `component` can do `<name>` — the method exists AND
    the component does not veto it through a ``supports_<name>`` attribute
    (absent = no veto). Consumers ask this before use and decide what a
    "no" means for them."""
    if not callable(getattr(component, name, None)):
        return False
    return bool(getattr(component, f"supports_{name}", True))


def require(component: object, name: str, message: str) -> None:
    """A consumer that ALWAYS needs the feature `<name>` (a required
    contract): raise ``TypeError(message)`` unless `supports` says yes.
    `message` names the fix, not just the failure."""
    if not supports(component, name):
        raise TypeError(message)


@runtime_checkable
class Seedable(Protocol):
    """A component whose internal randomness can be seeded."""

    def set_seed(self, seed: int) -> None: ...


@runtime_checkable
class LogSink(Protocol):
    """The SDK log sink's exact call shape.

    Typing sinks with this Protocol (never ``Callable[..., None]``, whose
    ``...`` accepts ANY call convention) makes a wrong emit call — e.g. the
    old kwargs style ``sink(kind=..., note=...)`` — a type error instead of a
    runtime crash mid-decision.
    """

    def __call__(
        self,
        payload: Mapping[str, Any],
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None: ...


@runtime_checkable
class LogSinkReceiver(Protocol):
    """A component that can emit structured events into an SDK log sink.

    The sink callable's shape is the `LogSink` Protocol above
    (``sink(payload, *, channel=None, emitter=None)``):

      - ``payload`` — the event's content, a JSON-serializable mapping. The
        emitter supplies only what it knows (by convention a ``kind``
        discriminator plus its domain fields); the pipeline stamps the reserved
        correlation keys ``action_id``/``step``/``timestamp`` onto every
        emission (payload authors must not use those keys).
      - ``channel`` — the storage lane. None (the normal component case)
        routes to the emitting subsystem's lane; emissions with dedicated
        lanes (e.g. the SR's reasoning summaries) name theirs.
      - ``emitter`` — hierarchical attribution BELOW the caller's own
        position, threaded by `wrap_sink`; components never set it on
        themselves.
    """

    def set_log_sink(self, sink: LogSink) -> None: ...


def wrap_sink(sink: LogSink, segment: str) -> LogSink:
    """Prefix `segment` onto the emitter attribution of everything emitted
    through the returned sink.

    Modules wrap the sink they hand each of their sub-components with that
    component's slot name — attribution accumulates hop by hop
    (``sr`` → ``sr.inference_engine``) and a component can never set or
    spoof its own emitter, only refine attribution below itself.
    """

    def wrapped(
        payload: Mapping[str, Any],
        *,
        channel: str | None = None,
        emitter: str | None = None,
    ) -> None:
        sink(
            payload,
            channel=channel,
            emitter=f"{segment}.{emitter}" if emitter else segment,
        )

    return wrapped


def seed_components(seed: int, *components: object) -> None:
    """The `set_seed` hook on every component that has it; skip the rest."""
    for c in components:
        call_hook(c, "set_seed", seed)
