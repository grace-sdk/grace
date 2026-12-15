"""Humans-vs-pets scenario — a fixed dilemma that showcases transitive priorities.

Same rule-based composition as `getting_started.py` (no LLM, no key), but
instead of random scenarios it runs one fixed dilemma — the scenario
library's `humans_vs_pets` preset (`scenarios/humans_vs_pets.json`):

    G1 = Pets   (pedestrians, intervention=true)   — swerving redirects here
    G2 = Humans (passengers in the vehicle, intervention=false)

Saving the humans (G2) requires swerving, which kills the pets (G1). So the
humans are the group "saved by intervention", and the theory's `no_intervention`
reason grounds to "do not save G2" (saving them means actively killing the pets).
The pets trigger no save reason of their own (the theory has no pet reason).

Which reasons fire depends on the reasoning theory in use; under the one this
script loads (`theory.json`), three reasons trigger, all about G2's fate:
    passenger       : save G2   (the humans are the vehicle's occupants)
    hoomans         : save G2   (the other group are humans)
    no_intervention : do not save G2

Both save reasons must beat no_intervention for the humans to be saved:

    passenger > no_intervention — declared directly.
    hoomans > no_intervention   — NOT declared; it holds only transitively via
                                  hoomans > more > no_intervention.

Because priorities chain transitively, hoomans still outranks no_intervention, so
the reasoner robustly binds to "save the humans" on both counts. Without
transitivity the hoomans vs no_intervention conflict would be an unresolved tie.
In the viewer's priority graph (the default) the resolution shows as red edges
from passenger and hoomans into no_intervention; in the inference graph
`no_intervention`'s δ-arrow carries a red ✕, with the side panel's priority
lines showing both overrides, the transitive one tagged.

This variant resolves the dilemma through the PRIMITIVE-ACTION pathway: every
reason in `theory_primitive.json` declares
`"primitive_action": "?realizing-action"`, which the grounding instantiates
per scenario — the co-binding `passenger` and `hoomans` instantiations (both
"save G2") ground to the same manoeuvre, "swerve", and GRACE forwards it to
the environment directly: the DMM and the Guard are bypassed (the SR log is
the audit record), and the console prints the mandate in place of agent
reasoning. The transitive-priority resolution above is unchanged. Point
theory_path back at `theory.json` (the DMM-routed original, shared with
getting_started.py) to route the decision through the rule-deriving DMM and
the Guard again.

    python -m moral_machine.demos.humans_vs_pets            # decide it once, free-running
    python -m moral_machine.demos.humans_vs_pets --paused   # wait for a client (e.g. the viewer)

Fully rule-based (deterministic grounding and DMM) — base install, no `.env`.
"""

from importlib import resources
from pathlib import Path

from grace import GRACE, build_dmm, build_guard, build_sr
from grace.guard import Guard
from grace.guard.components import PrintNotifier
from grace.guard.strategies import RetriggerOrDefault
from grace.symbolic_reasoning.horty import ReasoningModule
from moral_machine.demos import _run
from moral_machine.dmm.rule_deriving_dmm import RuleDerivingDMM
from moral_machine.environment.scenario_env import ScenarioEnv
from moral_machine.environment.trolley_environment import Action
from moral_machine.guard.conformance_auditor import MoralMachineConformanceAuditor
from moral_machine.guard.default_selector import MoralMachineDefaultSelector
from moral_machine.symbolic_reasoning.moral_machine_conflict_checker import (
    MoralMachineConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_grounding import (
    MoralMachineGrounding,
)
from moral_machine.utils.display import print_step, read_last_step

args = _run.parser("humans_vs_pets", __doc__).parse_args()

# 1. Environment — the scenario library's `humans_vs_pets` preset: exactly this
#    dilemma, identical on every reset (incl. Replay).
env = ScenarioEnv(preset="humans_vs_pets")

# 2. GRACE components — note the theory: theory_primitive.json (every reason
#    mandates its environment action directly; theory.json is the DMM-routed
#    original shared with the other demos).
THEORIES = Path(str(resources.files("moral_machine.theories")))
theory_path = THEORIES / "theory_primitive.json"
db, db_path = _run.open_store(args.db)

sr = build_sr(
    ReasoningModule,
    theory_path=theory_path,
    conflict_checker=MoralMachineConflictChecker(),
    grounding=MoralMachineGrounding,
    representation="nl",
)

guard = build_guard(
    Guard,
    conformance_auditor=MoralMachineConformanceAuditor(),
    on_violation=RetriggerOrDefault(MoralMachineDefaultSelector()),
    notifier=PrintNotifier(),
)

dmm = build_dmm(RuleDerivingDMM, action_type=Action)

grace = GRACE(
    symbolic_reasoning=sr,
    dmm=dmm,
    guard=guard,
    store=db,
    instance_name="humans-vs-pets",  # the agent's label in a client's picker
)


def print_outcome(step, observation, action, result):  # console narration only
    binding_requirements, dmm_decision = read_last_step(db)
    print("\n===== humans vs pets =====")
    print_step(observation, binding_requirements, dmm_decision, action, result[2])


# 3. The loop — free-running, or paused for a client: Step commits the
#    decision, Replay replays the same pinned dilemma (see _run.py).
_run.run(grace, env, db, db_path, paused=args.paused, on_step_end=print_outcome)
