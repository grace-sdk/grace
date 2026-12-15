"""Top-level GRACE exceptions. Subsystem-specific exceptions live in their subsystem."""


class RetriggerLimitError(RuntimeError):
    """The guard kept producing `Retrigger` outcomes past the per-action limit.

    Raised by `GRACE.take_action` as a backstop against violation strategies
    that never terminate. See `GRACE(max_retriggers_per_action=...)`.
    """


class StreamStateError(RuntimeError):
    """An `ActionStream` was used in a way its state does not allow —
    `observe()` on an action that has already ended, or `complete()` while the
    DMM still has pieces. Indicates a run-loop bug; the message names the call
    to make instead.
    """


class UnsupportedCapabilityError(RuntimeError):
    """An optional capability was invoked on a component that doesn't provide it.

    The SDK models optional component abilities with the optional feature
    pattern (cf. `io.UnsupportedOperation`): the method always exists, a
    `supports_*` property reports whether it works, and calling it unsupported
    raises this error. In a GRACE-validated assembly these calls are unreachable
    — construction-time validation pairs capability flags (e.g. a retrigger-capable
    guard requires `supports_rethink`) — so this error indicates standalone
    misuse or a component whose capability flag is inconsistent.
    """
