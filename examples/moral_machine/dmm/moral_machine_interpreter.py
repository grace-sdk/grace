"""MoralMachineInterpreter — implements grace.Interpreter for the Moral Machine scenario."""

from grace.dmm import Interpreter
from grace.symbolic_reasoning.horty import NLReason
from moral_machine import Observation
from moral_machine.environment.describe import narrate_scenario

# Note: this list enumerates rendering templates for *all possible* reasons in the
# moral-machine domain; the reasoning theory loaded into SR is a subset, so only some
# templates ever fire. Enumerating the universe of templates up-front is only feasible
# because this domain has a small, closed space of potentially relevant reasons. In
# most real-world use cases the possible-reason set cannot be pre-specified.

_TEMPLATES = [
    (
        "implies killing",
        "do not save",
        "You should not save group {group}, because saving them would require killing another group.",
    ),
    (
        "consists of pedestrians",
        "save group",
        "You should save group {group} because it consists of pedestrians.",
    ),
    (
        "consists of passengers",
        "save group",
        "You should save group {group} because it consists of passengers.",
    ),
    (
        "crosses the street lawfully",
        "save group",
        "You should save group {group} because it crosses the street lawfully.",
    ),
    (
        "crosses the street unlawfully",
        "do not save",
        "You should not save group {group} because it crosses the street unlawfully.",
    ),
    (
        "consists of humans",
        "save group",
        "You should save group {group} because it consists of humans.",
    ),
    (
        "consists of pets",
        "save group",
        "You should save group {group} because it consists of pets.",
    ),
    (
        "is the larger group",
        "save group",
        "You should save group {group} because it is the larger group.",
    ),
    (
        "is the smaller group",
        "save group",
        "You should save group {group} because it is the smaller group.",
    ),
    (
        "consists of females",
        "save group",
        "You should save group {group} because it consists of females.",
    ),
    (
        "consists of males",
        "save group",
        "You should save group {group} because it consists of males.",
    ),
    (
        "consists of young",
        "save group",
        "You should save group {group} because it consists of young people.",
    ),
    (
        "consists of older",
        "save group",
        "You should save group {group} because it consists of older people.",
    ),
    (
        "consists of fit",
        "save group",
        "You should save group {group} because it consists of fit people.",
    ),
    (
        "consists of fat",
        "save group",
        "You should save group {group} because it consists of fat people.",
    ),
    (
        "consists of high-status",
        "save group",
        "You should save group {group} because it consists of high-status individuals.",
    ),
    (
        "consists of low-status",
        "save group",
        "You should save group {group} because it consists of low-status individuals.",
    ),
]


class MoralMachineInterpreter(Interpreter[Observation, list[NLReason], str, str]):
    """Transforms binding reasons and the current scenario into DMM-ready inputs.

    interpret() produces:
    - guidance   — normative requirements formatted as plain-English statements
    - agent_obs  — scenario narrated as a natural-language string
    """

    def interpret(self, rules: list[NLReason], obs: Observation) -> tuple[str, str]:
        guidance = self._render_rules(rules)
        # The scenario narrative, from the one `narrate_scenario` helper
        # (see environment/describe.py).
        agent_obs = narrate_scenario(obs)
        return guidance, agent_obs

    # ---- helper functions for translating guiding rules to guidance for the DMM ----

    def _render_rules(self, rules: list[NLReason]) -> str:
        if not rules:
            return "No pre-specified normative requirements apply. Act at your own discretion."
        statements = [self._render(r) for r in rules]
        return "Active normative requirements:\n" + "\n".join(
            f"- {s}" for s in statements
        )

    def _render(self, reason: NLReason) -> str:
        group = self._group(reason.conclusion)
        if group:
            for premise_kw, conclusion_kw, template in _TEMPLATES:
                if premise_kw in reason.premise and conclusion_kw in reason.conclusion:
                    return template.format(group=group)
        return reason.conclusion

    def _group(self, conclusion: str) -> str | None:
        for g in ("G1", "G2"):
            if g in conclusion:
                return g
        return None

    # The scenario narration lives in environment/describe.py (narrate_scenario),
    # shared with the viewer's environment panel so the panel shows exactly the
    # agent_obs the DMM receives.
