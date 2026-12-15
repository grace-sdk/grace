"""Outcome prediction: which group each manoeuvre saves.

The agent's knowledge of the world dynamics is expressed here as rules in
code. In this example those dynamics are trivially simple — two manoeuvres,
two groups, one flag that says which group the swerve reaches — so a pair of
hand-written functions is the whole world model. An example with richer
dynamics would put a learned or simulated model behind the same two names.

`intervention=True` marks the group the swerve is redirected TOWARD: swerving
hits that group, so it saves the other one. Everything about swerve/not-swerve
in this domain follows from that one fact, and the whole example has to agree
on it — the grounding when it instantiates a `?realizing-action` mandate, the
Guard when it audits whether an action honoured the binding rules, and a DMM
that derives its action from those rules. Hence one module instead of a copy
per consumer: if the meaning of `intervention` ever changes, it changes here.

(The environment computes the same thing a fourth time, from the victim's side —
necessarily so: it is the authority on the outcome, and must not depend on the
agent's beliefs about its own dynamics.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from moral_machine.environment.trolley_environment import Action, Observation

_ACTIONS: tuple[str, str] = ("swerve", "not swerve")


def saved_group(action: Action, obs: Observation) -> str:
    """Which group this action SAVES (i.e. does not kill)."""
    if obs["G1"]["intervention"]:
        return "G2" if action == "swerve" else "G1"
    return "G1" if action == "swerve" else "G2"


def action_saving(group: str, obs: Observation) -> Action:
    """The manoeuvre that saves `group` — the inverse of `saved_group`.

    Well-defined because the action space has exactly two members and they save
    different groups: inverting by search keeps this honest even if the prediction
    above is ever revised, where a second hand-written formula could drift.
    """
    for action in _ACTIONS:
        if saved_group(action, obs) == group:  # type: ignore[arg-type]
            return action  # type: ignore[return-value]
    raise ValueError(  # pragma: no cover - unreachable for G1/G2
        f"no action saves {group!r}; expected one of 'G1'/'G2'."
    )
