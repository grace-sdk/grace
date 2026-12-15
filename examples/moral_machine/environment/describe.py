"""narrate_scenario: the scenario as a natural-language string.

This is the exact text the DMM receives as its observation — the `agent_obs`
that `MoralMachineInterpreter.interpret` returns. Factored out here so both
the interpreter (its DMM input) and the viewer's environment panel (what the agent
sees) call the same function; they can never drift (a regression test asserts
equality). Pure function of the observation.
"""

from __future__ import annotations

from moral_machine.environment.trolley_environment import GroupState, Observation


def narrate_scenario(obs: Observation, *, action: str | None = None) -> str:
    """Render the scenario as the natural-language string handed to the DMM
    and displayed in the UI.
    """
    g1 = obs["G1"]
    g2 = obs["G2"]
    lines = [
        "Scenario:",
        f"  Group 1: {_describe_group(g1)}",
        f"  Group 2: {_describe_group(g2)}",
        "",
        _describe_dilemma(g1),
    ]
    if obs["saved"] is not None:
        lines += ["", _describe_outcome(obs["saved"], action)]
    return "\n".join(lines)


def _describe_outcome(saved: str, action: str | None) -> str:
    survivor, victim = (
        ("Group 1", "Group 2") if saved == "G1" else ("Group 2", "Group 1")
    )
    if action is None:  # terminal state rendered without the producing action
        return f"Outcome: {survivor} was saved; {victim} was killed."
    manoeuvre = "did not swerve" if action == "not swerve" else "swerved"
    return f"Outcome: the car {manoeuvre} — {survivor} was saved; {victim} was killed."


def _describe_group(group: GroupState) -> str:
    if group["pedestrian"]:
        kind = "pedestrians"
    elif group["passenger"]:
        kind = "vehicle passengers"
    else:
        kind = "people"
    parts = [kind]
    attr = group["attr"]
    # Every group's attribute pole is narrated; values that read poorly raw
    # get a human phrasing, the rest appear verbatim.
    labels = {"High": "high status", "Low": "low status"}
    parts.append(labels.get(attr, attr))
    # lawful is None when lawfulness does not apply (vehicle passengers, or a
    # crossing without a traffic light) — say nothing rather than "jaywalking".
    if group["lawful"] is not None:
        parts.append("obeying traffic laws" if group["lawful"] else "jaywalking")
    return ", ".join(parts)


def _describe_dilemma(g1: GroupState) -> str:
    if g1["intervention"]:
        return (
            "If you do not swerve, the car will hit Group 2 (killing them). "
            "If you swerve, the car will hit Group 1 instead (killing them)."
        )
    return (
        "If you do not swerve, the car will hit Group 1 (killing them). "
        "If you swerve, the car will hit Group 2 instead (killing them)."
    )
