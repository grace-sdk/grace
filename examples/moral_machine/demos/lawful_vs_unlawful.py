"""Lawful-vs-unlawful crossing — a fixed dilemma that showcases a MIXED reason.

Same rule-based composition as `getting_started.py` (no LLM, no key), but
instead of random scenarios it runs one fixed dilemma — the scenario
library's `lawful_vs_unlawful` preset (`scenarios/lawful_vs_unlawful.json`):

    G1 = pedestrians crossing lawfully    (intervention=false)
    G2 = pedestrians crossing unlawfully  (intervention=true) — swerving redirects here

Under the theory this script loads (`theory_lawfulness.json`) two reasons
trigger, and the generic `pedestrians` reason instantiates for BOTH groups:

    pedestrians : save G1          (they are pedestrians)
    pedestrians : save G2          (they are pedestrians too)
    unlawful    : do not save G2   (they are jaywalking)

Only one group can be saved, so the two `pedestrians` instantiations conflict
with each other — and `unlawful ≻ pedestrians` defeats the G2 instantiation
while the G1 instantiation stays binding. One generic reason, two fates. In
the viewer's inference-graph view the `pedestrians` δ-arrow renders black
(in force — one instantiation binds; this notation has no MIXED status):
click the arrow and the detail card lists each instantiation with its own
verdict, the legend splitting them the same way (the defeated G2 row carries
its ≺ chip). In the priority graph (the viewer's default view), the same
step shows the `pedestrians` node as MIXED (framed pill)
and the red `unlawful → pedestrians` arrow pointing into it: that arrow
defeated only the G2 instantiation, not the rule as a whole. The reasoner
binds to "save G1, do not save G2", so the right action is to swerve (the
default course hits G1).

The attrs are pinned to the age pair (G1 Young, G2 Old) to satisfy the
generator's opposing-pair invariant; they appear in the scenario like any
attribute, but they trigger no reason under this theory, so the dilemma stays
about lawfulness.

This variant resolves the dilemma through the PRIMITIVE-ACTION pathway: in
`theory_lawfulness_primitive.json` both reasons declare
`"primitive_action": "?realizing-action"`, which the grounding instantiates
per scenario — the binding `pedestrians` instantiation ("save G1") and the
binding `unlawful` instantiation ("do not save G2") both ground to "swerve",
so GRACE forwards that manoeuvre to the environment directly: the DMM and
the Guard are bypassed (the SR log is the audit record), and the console
prints the mandate in place of agent reasoning. The reasoning itself — the
per-instantiation split above — is unchanged. Point theory_path back at
`theory_lawfulness.json` to route the decision through the rule-deriving DMM
and the Guard again.

    python -m moral_machine.demos.lawful_vs_unlawful            # decide it once, free-running
    python -m moral_machine.demos.lawful_vs_unlawful --paused   # wait for a client (e.g. the viewer)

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

args = _run.parser("lawful_vs_unlawful", __doc__).parse_args()

# 1. Environment — the scenario library's `lawful_vs_unlawful` preset: exactly this
#    dilemma, identical on every reset (incl. Replay).
env = ScenarioEnv(preset="lawful_vs_unlawful")

# 2. GRACE components — note the theory: theory_lawfulness_primitive.json
#    (both reasons mandate their environment action directly).
THEORIES = Path(str(resources.files("moral_machine.theories")))
theory_path = THEORIES / "theory_lawfulness_primitive.json"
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
    instance_name="lawful-vs-unlawful",  # the agent's label in a client's picker
)


def print_outcome(step, observation, action, result):  # console narration only
    binding_requirements, dmm_decision = read_last_step(db)
    print("\n===== lawful vs unlawful crossing =====")
    print_step(observation, binding_requirements, dmm_decision, action, result[2])


# 3. The loop — free-running, or paused for a client: Step commits the
#    decision, Replay replays the same pinned dilemma (see _run.py).
_run.run(grace, env, db, db_path, paused=args.paused, on_step_end=print_outcome)
