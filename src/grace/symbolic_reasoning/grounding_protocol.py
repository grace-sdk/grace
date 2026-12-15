from typing import Protocol, runtime_checkable

from grace._types import GroundingsT_co, ObsT_contra


@runtime_checkable
class Grounding(Protocol[ObsT_contra, GroundingsT_co]):
    """Translation helper consumed by the SR subsystem.

    User-provided — bridges the environment observation to the symbolic-reasoning
    backend's grounding format. The implementation depends on the environment and
    the SR logic.

    Construction is deliberately **not** part of this Protocol: the SR backend
    constructs your grounding class with its loaded theory, and the theory type
    is fixed by the backend, not by this shared contract. Each backend states
    that contract statically in its own constructor annotation (e.g. Horty's
    `ReasoningModule` takes `Callable[[HortyTheory], Grounding[...]]`).

    Generic in:
    - ObsT        — input; observation type produced by the environment.
                    Import from your environment implementation.
    - GroundingsT — output; grounding type consumed by the SR backend.
                    For Horty: frozenset[GroundedReason] from grace.symbolic_reasoning.horty
    """

    def get_facts(self, observation: ObsT_contra) -> GroundingsT_co:
        """Extract the groundings from the observation.

        For a reason that mandates a `primitive_action`, produce it on the
        grounded instance — instantiated against the observation when the action
        is a template (concrete actions pass through unchanged). This is the only
        place per-observation action instantiation happens; the action then rides
        with the grounded reason to the conflict checker and to execution.
        """
        ...
