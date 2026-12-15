"""StandardUpdateProcedure: reason insertion + MINIMAL priority creation.

The engine resolves against the transitive closure (`HortyTheory.dominance`),
so the procedure adds `reason > r` only for the binding set's maximal
elements — dominated members follow transitively, mirroring how hand-authored
theories economize edges (a > b > c needs no a > c).
"""

from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory, Priority
from grace.symbolic_reasoning.horty.logic.builder.nl import NLReason
from grace.symbolic_reasoning.horty.update.standard import StandardUpdateProcedure


def _reason(name):
    return NLReason(id=name, name=name, rule=(f"premise {name}", f"conclude {name}"))


A, B, C, NEW = (_reason(n) for n in ("a", "b", "c", "new"))


def _added(theory, updated):
    return [p for p in updated.priorities if p not in theory.priorities]


class TestMinimalPriorities:
    def test_chained_binding_gets_one_edge_to_the_maximal_member(self):
        # a > b in the theory; both bind. new > a suffices — new > b follows
        # through the closure, like hoomans > more > no_intervention needs no
        # direct hoomans > no_intervention.
        theory = HortyTheory(reasons=[A, B], priorities=[Priority("a", "b")])
        updated = StandardUpdateProcedure().update(theory, NEW, frozenset({A, B}))
        assert _added(theory, updated) == [Priority("new", "a")]
        # the closure still ranks new above BOTH binding members
        assert {("new", "a"), ("new", "b")} <= set(updated.dominance)

    def test_unrelated_binding_members_each_get_an_edge(self):
        theory = HortyTheory(reasons=[A, B], priorities=[])
        updated = StandardUpdateProcedure().update(theory, NEW, frozenset({A, B}))
        assert set(_added(theory, updated)) == {
            Priority("new", "a"),
            Priority("new", "b"),
        }

    def test_three_level_chain_still_one_edge(self):
        theory = HortyTheory(
            reasons=[A, B, C],
            priorities=[Priority("a", "b"), Priority("b", "c")],
        )
        updated = StandardUpdateProcedure().update(theory, NEW, frozenset({A, B, C}))
        assert _added(theory, updated) == [Priority("new", "a")]
        assert {("new", "a"), ("new", "b"), ("new", "c")} <= set(updated.dominance)

    def test_already_dominated_binding_adds_nothing(self):
        # An earlier update ranked new > a; a > b chains to b. Re-feedback with
        # binding {a, b} has nothing left to say.
        theory = HortyTheory(
            reasons=[A, B, NEW],
            priorities=[Priority("new", "a"), Priority("a", "b")],
        )
        updated = StandardUpdateProcedure().update(theory, NEW, frozenset({A, B}))
        assert _added(theory, updated) == []

    def test_reason_itself_in_binding_is_skipped(self):
        theory = HortyTheory(reasons=[A, NEW], priorities=[])
        updated = StandardUpdateProcedure().update(theory, NEW, frozenset({A, NEW}))
        assert _added(theory, updated) == [Priority("new", "a")]


class TestReasonInsertion:
    def test_new_reason_appended_once(self):
        theory = HortyTheory(reasons=[A], priorities=[])
        updated = StandardUpdateProcedure().update(theory, NEW, None)
        assert [r.id for r in updated.reasons] == ["a", "new"]
        again = StandardUpdateProcedure().update(updated, NEW, None)
        assert [r.id for r in again.reasons] == ["a", "new"]

    def test_no_binding_means_no_priorities(self):
        theory = HortyTheory(reasons=[A], priorities=[])
        updated = StandardUpdateProcedure().update(theory, NEW, None)
        assert list(updated.priorities) == []
