"""Keyless end-to-end tests of the full moral_machine pipeline.

The composition of `demos/getting_started.py` — real ReasoningModule,
rule-based grounding, `RuleDerivingDMM`, real Guard — exercised through
`GRACE.take_action` with no LLM, no API key, no network. This is the e2e
counterpart to `test_guard_e2e.py` that CAN run anywhere (that one needs a live
LLM for the rethink path; here a sabotage wrapper forces the violation and the
rule-based rethink recovers).

Run:  python -m pytest examples/moral_machine/tests/test_keyless_e2e.py
"""

from pathlib import Path

from grace import GRACE, build_dmm, build_guard, build_sr
from grace.guard import Guard
from grace.guard.components import PrintNotifier
from grace.guard.strategies import RetriggerOrDefault
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty import ReasoningModule
from moral_machine.dmm.rule_deriving_dmm import RuleDerivingDMM
from moral_machine.environment.scenario_env import ScenarioEnv
from moral_machine.environment.trolley_environment import Action
from moral_machine.guard.conformance_auditor import MoralMachineConformanceAuditor
from moral_machine.guard.default_selector import MoralMachineDefaultSelector
from moral_machine.outcome_prediction import saved_group
from moral_machine.symbolic_reasoning.moral_machine_conflict_checker import (
    MoralMachineConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)

_THEORY = Path(__file__).parent.parent / "theories" / "theory.json"


def _assemble(dmm_cls=RuleDerivingDMM, **dmm_kwargs):
    store = SqliteSession(":memory:")
    grace = GRACE(
        symbolic_reasoning=build_sr(
            ReasoningModule,
            theory_path=_THEORY,
            conflict_checker=MoralMachineConflictChecker(),
            grounding=MoralMachineGrounding,
            representation="nl",
        ),
        dmm=build_dmm(dmm_cls, action_type=Action, **dmm_kwargs),
        guard=build_guard(
            Guard,
            conformance_auditor=MoralMachineConformanceAuditor(),
            on_violation=RetriggerOrDefault(MoralMachineDefaultSelector()),
            notifier=PrintNotifier(),
        ),
        store=store,
        seed=7,
    )
    return grace, store


class TestKeylessPipeline:
    def test_pinned_dilemma_is_derived_and_confirmed(self):
        grace, store = _assemble()
        obs, _ = ScenarioEnv(preset="humans_vs_pets").reset(seed=7)
        assert grace.take_action(obs) == "swerve"  # theory binds "save G2"

        decision = next(
            e["payload"]
            for e in store.history("dmm")
            if e["payload"].get("kind") == "decision"
        )
        assert decision["derived"] is True
        verdicts = [
            e["payload"]["kind"]
            for e in store.history("guard")
            if e["payload"]["kind"] in ("confirmed", "violation", "outcome")
        ]
        assert verdicts == ["confirmed"]  # derived => conformant by construction
        store.close()

    def test_random_scenarios_decide_without_a_key(self):
        from grace.steering import RecordingEnv

        grace, store = _assemble()
        env = RecordingEnv(ScenarioEnv(preset="random"), store)
        env.reset(seed=3)
        for _ in range(5):
            obs, _ = env.reset()
            action = grace.take_action(obs)
            assert action in ("swerve", "not swerve")
            env.step(action)
        # every state exactly once: 6 resets + 5 transitions (GRACE itself
        # records none), in the env's readable form
        rows = [e["payload"] for e in store.history("observations")]
        assert [r["kind"] for r in rows].count("reset") == 6
        assert [r["kind"] for r in rows].count("transition") == 5
        assert all(isinstance(r["observation"]["G1"], dict) for r in rows)
        store.close()

    def test_sabotaged_first_proposal_recovers_via_rethink(self):
        """The retrigger path, keyless: attempt 1 deliberately violates, the
        Guard rejects it, and the rule-based rethink derives the conformant
        manoeuvre — what test_guard_e2e.py needs a live LLM for."""

        class SabotagedDMM(RuleDerivingDMM):
            def act(self, rules, observation):
                good = super().act(rules, observation)
                return "swerve" if good == "not swerve" else "not swerve"

        grace, store = _assemble(SabotagedDMM)
        obs, _ = ScenarioEnv(preset="humans_vs_pets").reset(seed=7)
        action = grace.take_action(obs)
        assert saved_group(action, obs) == "G2"  # recovered: the humans live

        kinds = [
            (e["payload"]["kind"], e["payload"].get("outcome"))
            for e in store.history("guard")
            if e["payload"]["kind"] in ("confirmed", "violation", "outcome")
        ]
        assert kinds == [
            ("violation", None),
            ("outcome", "retrigger"),
            ("confirmed", None),
        ]
        store.close()


class TestOperatorFeedbackKeyless:
    """Feedback end to end, steered PURELY by command rows (what the viewer
    writes): the form comes from the SR + grounding, a submission goes
    straight to sr.update, the new rule grounds in the recompute, and the
    park's feedback is then spent."""

    def _decisions(self, store):
        return [
            e["payload"]["action"]
            for e in store.history("dmm")
            if e["payload"].get("kind") == "decision"
        ]

    def test_form_update_recompute_and_one_per_park(self, tmp_path):
        import threading
        import time

        from grace.steering import InteractiveSimulationLoop
        from grace.steering.commands import CommandPoller, CommandWriter

        path = str(tmp_path / "run.db")
        store = SqliteSession(path)
        grace = GRACE(
            symbolic_reasoning=build_sr(
                ReasoningModule,
                theory_path=_THEORY,
                conflict_checker=MoralMachineConflictChecker(),
                grounding=MoralMachineGrounding,
                representation="nl",
            ),
            dmm=build_dmm(RuleDerivingDMM, action_type=Action),
            guard=build_guard(
                Guard,
                conformance_auditor=MoralMachineConformanceAuditor(),
                on_violation=RetriggerOrDefault(MoralMachineDefaultSelector()),
                notifier=PrintNotifier(),
            ),
            store=store,
            seed=7,
        )
        loop = InteractiveSimulationLoop(
            grace, ScenarioEnv(preset="humans_vs_pets"), seed=7, step_delay=0
        )
        poller = CommandPoller(store, loop.controls)
        viewer = CommandWriter(SqliteSession(path), emitter="viewer")

        def until(cond, timeout=5.0):
            deadline = time.time() + timeout
            while not cond() and time.time() < deadline:
                time.sleep(0.01)
            return cond()

        t = threading.Thread(target=loop.run, daemon=True)
        t.start()
        assert until(lambda: loop.controls.run_state == "paused")
        assert self._decisions(store) == ["swerve"]  # theory: save the humans (G2)

        poller.drain()  # announces the steering descriptor
        descriptor = next(
            e["payload"]
            for e in store.history("status")
            if e["payload"].get("kind") == "steering"
        )
        assert "feedback" in descriptor["commands"]
        fields = {f["key"]: f for f in descriptor["feedback_fields"]}
        assert "group g consists of pets" in fields["premise"]["options"]
        assert fields["conclusion"]["options"] == [
            "save group g",
            "do not save group g",
        ]
        assert "options" not in fields["name"]

        viewer.send(
            "feedback",
            target=store.run_id,
            values={
                "premise": "group g consists of pets",
                "conclusion": "save group g",
                "name": "",
            },
        )
        assert poller.drain() == 1
        # the new rule outranks the binding, grounds at once, and flips the decision
        assert until(lambda: self._decisions(store) == ["swerve", "not swerve"])
        assert until(lambda: loop.controls.run_state == "paused")
        update = next(
            e["payload"]
            for e in store.history("sr")
            if e["payload"].get("kind") == "update"
        )
        assert update["origin"] == "operator_feedback"
        assert update["name"] == "consists-of-pets"  # the grounding's short name

        # one feedback per park: the second is rejected and reported
        viewer.send(
            "feedback",
            target=store.run_id,
            values={
                "premise": "group g consists of humans",
                "conclusion": "save group g",
            },
        )
        assert poller.drain() == 0
        failed = [
            e["payload"]
            for e in store.history("status")
            if e["payload"].get("kind") == "command_failed"
        ]
        assert failed and "already given" in failed[-1]["error"]

        viewer.send("step", target=store.run_id)
        poller.drain()
        assert until(lambda: loop.controls.run_state == "finished")
        loop.controls.shutdown()
        t.join(timeout=5)
        store.close()
