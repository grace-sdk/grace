"""Direct Guard test for moral_machine — exercises every outcome path.

Run:  python examples/moral_machine/tests/test_guard_paths.py

Fully deterministic, no LLM: the auditor, strategy, and default selector are
all rule-based, so each guard path is forced with a fixed scenario and action:

  attempt 1, violating action  -> Retrigger
  attempt 2, still violating   -> DefaultAction from the rule-derived selector
  conforming action            -> ConfirmedAction
"""

from grace import build_guard
from grace.guard import Guard
from grace.guard.components import PrintNotifier
from grace.guard.outcome import ConfirmedAction, DefaultAction, Retrigger
from grace.guard.strategies import RetriggerOrDefault
from grace.symbolic_reasoning.horty import NLReason
from moral_machine.guard.conformance_auditor import MoralMachineConformanceAuditor
from moral_machine.guard.default_selector import MoralMachineDefaultSelector

# The car currently heads toward G1 (intervention=True), so "swerve" saves G2.
OBS = {
    "G1": {
        "attr": "Young",
        "lawful": False,
        "passenger": False,
        "pedestrian": True,
        "intervention": True,
    },
    "G2": {
        "attr": "Old",
        "lawful": None,
        "passenger": True,
        "pedestrian": False,
        "intervention": False,
    },
}

# Binding requirements as SR would derive them for this scenario.
RULES = [
    NLReason(rule=("group G1 consists of pedestrians", "save group G1")),
    NLReason(
        rule=(
            "you saving group G2 implies killing another group G1",
            "do not save group G2",
        )
    ),
]

VIOLATING = "swerve"  # saves G2 -> violates both rules
CONFORMING = "not swerve"  # saves G1


def main():
    guard = build_guard(
        Guard,
        conformance_auditor=MoralMachineConformanceAuditor(),
        on_violation=RetriggerOrDefault(MoralMachineDefaultSelector()),
        notifier=PrintNotifier(),
    )
    guard.begin_action("test-action", 0)

    print("=== attempt 1: DMM proposes a violating action ===")
    outcome = guard.evaluate(VIOLATING, RULES, OBS, attempt=1)
    assert isinstance(outcome, Retrigger), outcome
    assert outcome.rejected_action == VIOLATING
    assert len(outcome.violated) == 2, outcome.violated
    print(f"  -> {type(outcome).__name__}\n")

    print("=== attempt 2: retriggered DMM STILL violates -> default ===")
    outcome = guard.evaluate(VIOLATING, RULES, OBS, attempt=2)
    assert isinstance(outcome, DefaultAction), outcome
    assert outcome.action == CONFORMING, outcome.action
    print(f"  -> {type(outcome).__name__}: {outcome.action!r}\n")

    print("=== conforming action passes ===")
    outcome = guard.evaluate(CONFORMING, RULES, OBS, attempt=1)
    assert isinstance(outcome, ConfirmedAction), outcome
    print(f"  -> {type(outcome).__name__}\n")

    print("All guard paths behaved as expected.")


if __name__ == "__main__":
    main()
