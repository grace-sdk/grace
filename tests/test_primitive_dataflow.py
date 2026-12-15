"""Full-stack primitive-action data flow: theory.json → real ReasoningModule
(via build_sr) → GRACE dispatch → audit trail.

Complements the unit coverage (classification in tests/pl, dispatch in
test_grace, logging in test_sr_skeleton) with one end-to-end path over a real
NL theory, including the persisted .jsonl trail.
"""

import json

import pytest

from grace import GRACE, build_sr
from grace.guard.outcome import ConfirmedAction
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty import NLGroundedReason, ReasoningModule

THEORY = {
    "reasons": [
        {
            "name": "plain",
            "premise": "the road is clear",
            "conclusion": "drive on",
            "metadata": {"kind": "traffic-norm", "source": "handbook §3"},
        },
        {
            "name": "obstacle",
            "premise": "an obstacle blocks the lane",
            "conclusion": "perform an emergency brake",
            "primitive_action": {"type": "brake", "force": 1.0},
        },
    ],
    "priorities": [{"higher": "obstacle", "lower": "plain"}],
}


class _MarkerGrounding:
    """Grounds exactly one reason, chosen by the observation's marker key."""

    def __init__(self, theory):
        self._by_name = {r.name: r for r in theory.reasons}

    def get_facts(self, observation):
        reason = self._by_name["obstacle" if observation.get("obstacle") else "plain"]
        return frozenset(
            {
                NLGroundedReason(
                    reason_id=reason.id,
                    rule=reason.rule,
                    primitive_action=reason.primitive_action,
                )
            }
        )


class _AlwaysConflict:
    def conflicted(self, a, b):
        return True


class _ScriptedDMM:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self):
        self.act_calls = 0

    def act(self, rules, observation):
        self.act_calls += 1
        return "cruise"


class _ConfirmingGuard:
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def __init__(self):
        self.evaluate_calls = 0

    def evaluate(self, action, rules, observation, attempt=1):
        self.evaluate_calls += 1
        return ConfirmedAction(action)


@pytest.fixture
def assembly(tmp_path):
    theory_path = tmp_path / "theory.json"
    theory_path.write_text(json.dumps(THEORY))
    sr = build_sr(
        ReasoningModule,
        theory_path=theory_path,
        conflict_checker=_AlwaysConflict(),
        grounding=_MarkerGrounding,
        representation="nl",
    )
    dmm = _ScriptedDMM()
    guard = _ConfirmingGuard()
    grace = GRACE(
        store=SqliteSession(":memory:"), symbolic_reasoning=sr, dmm=dmm, guard=guard
    )
    return grace, sr, dmm, guard


def test_normal_path_runs_dmm_and_guard(assembly):
    grace, _sr, dmm, guard = assembly
    assert grace.take_action({"obstacle": False}) == "cruise"
    assert dmm.act_calls == 1
    assert guard.evaluate_calls == 1


def test_primitive_path_forwards_field_value_verbatim(assembly):
    grace, _sr, dmm, guard = assembly
    action = grace.take_action({"obstacle": True})
    assert action == {"type": "brake", "force": 1.0}
    assert dmm.act_calls == 0
    assert guard.evaluate_calls == 0


def test_primitive_path_audit_trail(assembly):
    grace, _sr, _dmm, _guard = assembly
    store = grace._store
    grace.take_action({"obstacle": True})
    events = [e["payload"] for e in store.history("sr")]
    (infer_evt,) = [e for e in events if e.get("kind") == "infer"]
    assert infer_evt["outcome"] == "primitive_action"
    assert infer_evt["action"] == {"type": "brake", "force": 1.0}
    assert infer_evt["requirement"]["conclusion"] == "perform an emergency brake"
    # DMM and Guard never acted — their lanes stay empty.
    assert store.history("dmm") == []
    assert store.history("guard") == []


def test_metadata_is_inert_and_bypass_is_per_step(assembly):
    grace, _sr, dmm, _guard = assembly
    # The plain reason's free-form metadata changes nothing about the pipeline.
    grace.take_action({"obstacle": True})
    assert grace.take_action({"obstacle": False}) == "cruise"
    assert dmm.act_calls == 1  # bypass has no memory: next step deliberates


class _NeverConflict:
    def conflicted(self, a, b):
        return False


class _GroundBoth:
    """Grounds every reason in the theory — forces a co-binding step."""

    def __init__(self, theory):
        self._reasons = list(theory.reasons)

    def get_facts(self, observation):
        return frozenset(
            NLGroundedReason(
                reason_id=r.id,
                rule=r.rule,
                primitive_action=r.primitive_action,
            )
            for r in self._reasons
        )


def test_primitive_co_binding_with_normal_rule_bypasses_dmm_and_guard(tmp_path):
    # A primitive reason that co-binds with a (non-conflicting) normal rule
    # still fires its action and bypasses the DMM + Guard.
    theory = {
        "reasons": [
            {"name": "note", "premise": "obstacle present", "conclusion": "stay alert"},
            {
                "name": "obstacle",
                "premise": "obstacle present",
                "conclusion": "brake",
                "primitive_action": {"type": "brake", "force": 1.0},
            },
        ],
        "priorities": [],
    }
    theory_path = tmp_path / "theory.json"
    theory_path.write_text(json.dumps(theory))
    sr = build_sr(
        ReasoningModule,
        theory_path=theory_path,
        conflict_checker=_NeverConflict(),
        grounding=_GroundBoth,
        representation="nl",
    )
    dmm, guard = _ScriptedDMM(), _ConfirmingGuard()
    grace = GRACE(
        store=SqliteSession(":memory:"), symbolic_reasoning=sr, dmm=dmm, guard=guard
    )
    assert grace.take_action({}) == {"type": "brake", "force": 1.0}
    assert dmm.act_calls == 0
    assert guard.evaluate_calls == 0


class _InstantiatingGrounding:
    """Grounds the obstacle reason, binding the templated action's `?target`
    from the observation — the capability the old id-lookup could not express."""

    def __init__(self, theory):
        self._obstacle = next(r for r in theory.reasons if r.name == "obstacle")

    def get_facts(self, observation):
        template = (
            self._obstacle.primitive_action
        )  # {"type": "brake", "target": "?target"}
        action = {**template, "target": observation["obstacle_id"]}
        return frozenset(
            {
                NLGroundedReason(
                    reason_id=self._obstacle.id,
                    rule=self._obstacle.rule,
                    primitive_action=action,
                )
            }
        )


def test_grounding_instantiates_templated_action_and_forwards_it(tmp_path):
    # The grounding binds the action template per observation; the *instantiated*
    # value is forwarded (not the static theory template), DMM+Guard bypassed.
    theory = {
        "reasons": [
            {
                "name": "obstacle",
                "premise": "obstacle present",
                "conclusion": "brake",
                "primitive_action": {"type": "brake", "target": "?target"},
            },
        ],
        "priorities": [],
    }
    theory_path = tmp_path / "theory.json"
    theory_path.write_text(json.dumps(theory))
    sr = build_sr(
        ReasoningModule,
        theory_path=theory_path,
        conflict_checker=_NeverConflict(),
        grounding=_InstantiatingGrounding,
        representation="nl",
    )
    dmm, guard = _ScriptedDMM(), _ConfirmingGuard()
    grace = GRACE(
        store=SqliteSession(":memory:"), symbolic_reasoning=sr, dmm=dmm, guard=guard
    )
    assert grace.take_action({"obstacle_id": "car_47"}) == {
        "type": "brake",
        "target": "car_47",
    }
    # Per-observation: a different observation instantiates a different action.
    assert grace.take_action({"obstacle_id": "truck_9"}) == {
        "type": "brake",
        "target": "truck_9",
    }
    assert dmm.act_calls == 0
    assert guard.evaluate_calls == 0
