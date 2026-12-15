"""Shared domain-classification primitive for moral-machine components.

Used cross-subsystem by:
  - `MoralMachineConflictChecker` (SR-side)
  - `MoralMachineConformanceAuditor` (guard-side)
  - `MoralMachineDefaultSelector` (guard-side)

Lifting `classify` here makes the shared assumption structural rather than a
sideways import between the guard and the SR subsystems.

Same fragility profile as the rest of the moral-machine domain components:
this helper relies on the theory's fixed phrasing convention — conclusions must
contain the polarity tokens "save" / "do not" and one of the group names
"G1" / "G2". A theory expressing the same logical content with different
wording (e.g. "spare group A") would silently fail.
"""


def classify(conclusion: str) -> tuple[bool, str | None]:
    """Return (is_save, group) for a rule conclusion string via substring matching."""
    is_save = "save" in conclusion and "do not" not in conclusion
    group = next((g for g in ("G1", "G2") if g in conclusion), None)
    return is_save, group
