from typing import Protocol, runtime_checkable

from grace._types import AgentObsT_co, GuidanceT_co, GuidingRulesT_contra, ObsT_contra


@runtime_checkable
class Interpreter(
    Protocol[ObsT_contra, GuidingRulesT_contra, GuidanceT_co, AgentObsT_co]
):
    """Translation helper consumed by the DMM subsystem.

    User-provided — transforms SR outputs (guiding rules) and the raw observation
    into the types the DMM architecture expects: a guidance value (e.g. a
    natural-language prompt for an LLM) and an agent-ready observation.

    DMM architectures call `interpret(rules, observation)` internally during both
    `act` and `rethink` (the latter re-uses the same Interpreter to render violated
    rules during retrigger). The user wires this Protocol via the DMM architecture's
    `interpreter` kwarg (e.g. `build_dmm(SelfReflectionDMM, interpreter=...)`),
    not directly through GRACE.

    Generic in:
    - ObsT           — input; observation type produced by the environment.
                       Import from your environment implementation.
    - GuidingRulesT  — input; guiding rules produced by the SR module.
                       Import from your SR module. For Horty: use the reason type
                       matching the configured standard representation, e.g.
                       list[NLReason] from grace.symbolic_reasoning.horty for the
                       default NL representation.
    - GuidanceT      — output; guidance type consumed by the DMM architecture.
                       For SelfReflectionDMM: str (LLM prompt text).
    - AgentObsT      — output; agent-observation type consumed by the DMM.
                       For SelfReflectionDMM: str (LLM prompt text).
    """

    def interpret(
        self, rules: GuidingRulesT_contra, obs: ObsT_contra
    ) -> tuple[GuidanceT_co, AgentObsT_co]:
        """Transform rules and observation into the DMM's input types."""
        ...
