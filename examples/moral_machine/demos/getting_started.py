"""Getting started — the moral-machine agent end to end, on a series of dilemmas.

The whole SDK pipeline on trolley dilemmas, fully rule-based — no LLM, no API
key, no network, deterministic under a seed:

  - SR: horty's `ReasoningModule` over the example's `theory.json`, with the
    rule-based `MoralMachineGrounding` and `MoralMachineConflictChecker`;
  - DMM: `RuleDerivingDMM` — derives the manoeuvre from the binding rules
    (a seeded coin decides only where the theory leaves it open);
  - Guard: audits every decision against the binding rules
    (`RetriggerOrDefault`). Not needed for safety here — a rule-derived
    action conforms by construction — but included so every component and
    its record are on show; see the note at its assembly below.

One run is a SERIES of dilemmas, freshly drawn (or one preset, repeated).
Free-running, the script decides them all at full speed, prints each
decision with its reasoning and ends; everything lands in the audit
database. With `--paused` the run opens on the first dilemma with its
reasoning already recorded and waits for a client of the store: Step
commits the pending decision and moves on to the next dilemma, Replay starts
a new series (seeded runs replay the identical series), Feedback adds a rule
ranked above the binding reasons and the agent re-decides on the spot, Load
theory restores any stored theory version.

    python -m moral_machine.demos.getting_started               # 10 random dilemmas
    python -m moral_machine.demos.getting_started 25 7          # 25 of them, seeded (repeatable)
    python -m moral_machine.demos.getting_started 20 --preset tie_break   # one fixed dilemma, 20 times
    python -m moral_machine.demos.getting_started --paused      # wait for a client (e.g. the viewer)

Requires only the base install — no viewer, no `.env`.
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
from moral_machine.environment.scenario_env import DilemmaSeries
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

parser = _run.parser("getting_started", __doc__)
parser.add_argument(
    "count", nargs="?", type=int, default=10, help="dilemmas per series (default 10)"
)
parser.add_argument(
    "seed", nargs="?", type=int, default=None, help="seed, for a repeatable series"
)
parser.add_argument(
    "--preset",
    default="random",
    help="a scenario-library preset instead of random dilemmas "
    "(humans_vs_pets, lawful_vs_unlawful, tie_break; default random)",
)
args = parser.parse_args()


# 1. Environment — a series of dilemmas.
env = DilemmaSeries(args.count, args.preset)
print(
    f"{args.preset} series: {args.count} dilemmas"
    + (f", seed {args.seed}" if args.seed is not None else "")
)

# 2. GRACE components — no LLM anywhere in the assembly.
# The example's theories, from the installed `moral_machine` package.
THEORIES = Path(str(resources.files("moral_machine.theories")))
theory_path = THEORIES / "theory.json"
# ONE store per composition: GRACE writes every emission into it; a client
# (the viewer, a script) reads the very same file in its own process.
db, db_path = _run.open_store(args.db)

sr = build_sr(
    ReasoningModule,
    theory_path=theory_path,
    conflict_checker=MoralMachineConflictChecker(),
    grounding=MoralMachineGrounding,
    representation="nl",
)
# The guard is here to be seen, not because this agent needs it: a rule-derived
# action cannot violate the rules it was derived from, so the guard only fires
# where the binding rules disagree and a coin decided — a gap in the theory,
# not a mistake of the DMM. It earns its place once the DMM is something the
# rules do not determine (an LLM, say: `live_reason_update.py`); here it shows
# the component and fills the guard verdicts in the record.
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
    seed=args.seed,
    instance_name="getting-started",  # labels the run manifest (a client's picker shows it)
)


def print_outcome(step, observation, action, result):  # console narration only
    binding_requirements, dmm_decision = read_last_step(db)
    print(f"\n===== {args.preset} series · dilemma {step + 1}/{args.count} =====")
    # result is the (obs, terminated, info) 3-tuple; the outcome is in the info slot.
    print_step(observation, binding_requirements, dmm_decision, action, result[2])


# 3. The loop — free-running, or paused for a client (see _run.py).
_run.run(
    grace,
    env,
    db,
    db_path,
    paused=args.paused,
    seed=args.seed,
    on_step_end=print_outcome,
    step_delay=0,
)
