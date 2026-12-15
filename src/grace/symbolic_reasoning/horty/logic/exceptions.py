class UnknownParserError(ValueError): ...


class UnknownRepresentationError(ValueError): ...


class InconsistentTheoryError(ValueError): ...


class MalformedTheoryError(ValueError): ...


class CyclicPriorityError(ValueError): ...


class UnknownReasonIdError(ValueError): ...


class ConflictCheckerError(RuntimeError): ...


class GroundingMissingActionError(RuntimeError):
    """A reason whose theory template declares a `primitive_action` was grounded
    without one.

    The grounding module owns action instantiation, so a grounding of an
    action-mandating reason must carry the concrete action on the grounded
    instance. Arriving with `primitive_action=None` is a grounding-contract
    violation (the action would silently never fire), so it is raised rather
    than tolerated.
    """
