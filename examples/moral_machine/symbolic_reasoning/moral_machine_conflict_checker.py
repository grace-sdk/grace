"""MoralMachineConflictChecker — implements grace.ConflictChecker for the Moral Machine scenario."""

from grace.symbolic_reasoning.horty import ConflictChecker
from grace.symbolic_reasoning.horty import NLReason as Reason
from moral_machine.utils.classify import classify


class MoralMachineConflictChecker(ConflictChecker):
    """ConflictChecker for the trolley problem.

    Detects two kinds of conflict by classifying conclusion strings into
    (polarity, group) pairs via the shared `classify` helper. Shares its
    fragility profile with the guard-side components — see `utils/classify.py` for
    the syntax-assumption discussion.

    - Domain conflict: two positive save reasons target different groups
      ("save group G1" vs "save group G2" — only one track can be diverted).
    - Polarity conflict: a negative reason and a positive save reason target
      the same group ("do not save group G" vs "save group G").
    """

    def conflicted(self, a: Reason, b: Reason) -> bool:
        a_saves, a_group = classify(a.conclusion)
        b_saves, b_group = classify(b.conclusion)

        if a_saves and b_saves:
            return a_group is not None and b_group is not None and a_group != b_group
        if a_saves != b_saves:
            return a_group is not None and a_group == b_group
        return False
