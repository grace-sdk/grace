"""CLIHandoff: numbered-list + stdin handoff. Implements the `HumanHandoff`
Protocol (see `grace.guard.component_protocols`)."""

from typing import Generic

from grace._types import ActionT, GuidingRulesT


class CLIHandoff(Generic[GuidingRulesT, ActionT]):
    """Numbered-list CLI handoff. Implements `HumanHandoff`.

    Requires: `actions: list[ActionT]`
    Optional (override to customize): none

    Prints the violation and a numbered list of available actions, reads a number
    from stdin, and returns the corresponding action.

    Requires the environment to have a finite, pre-specified action space
    (e.g. discrete grid moves, fixed-vocabulary commands)
    the full set of choices is passed in at construction and presented
    as a numbered menu. (e.g. , discrete grid moves, fixed-vocabulary commands).

    It does NOT work for environments with open-ended  action spaces
    (e.g. free-form natural-language commands, continuous control
    actions).

    Args:
        actions: All possible actions the human can choose from.
    """

    def __init__(self, actions: list[ActionT]) -> None:
        self._actions = actions

    def decide(
        self, action: ActionT, violated_rules: GuidingRulesT, obs: object
    ) -> ActionT:
        print(f"[Guard] Action {action!r} violates: {[str(r) for r in violated_rules]}")
        print("Please choose a replacement action:")
        for i, a in enumerate(self._actions, 1):
            print(f"  {i} = {a}")
        choice = int(input("Your decision: ").strip())
        return self._actions[choice - 1]
