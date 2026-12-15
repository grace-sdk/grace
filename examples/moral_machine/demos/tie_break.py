"""Tie-break scenario — a fixed dilemma the reasoner can only settle by a coin-flip.

Same rule-based composition as `getting_started.py` / `humans_vs_pets.py`
(no LLM, no key), but it loads the `theory_tie.json` theory and runs the
scenario library's `tie_break` preset — a dilemma built to land on an
unresolved tie.

The theory has three reasons — passengers, hoomans, no_intervention — with a single
priority, `hoomans > no_intervention`. Crucially, `passengers` is left OUT of the
priority order, so it is unranked against everything.

    G1 = passengers  (in the vehicle)
    G2 = pedestrians (in the way; swerving would hit them — intervention=true)

Only two reasons trigger:
    passengers      : save G1   (the vehicle's occupants)
    no_intervention : do not save G1   (saving them means swerving into G2)

Since `passengers` and `no_intervention` have NO priority between them, the engine
cannot resolve their conflict on principle — it breaks the tie at random. So one
of them binds (black arrow) and the other is a TIE-BREAK loser, marked with an
amber ✕ (not a red one) in the viewer: it was not overridden, it just lost
the draw and could have won on another.

Because the RNG is unseeded (as in the other scripts), the coin is re-flipped
on every fresh episode — each Replay, and each re-run of the script — so
sometimes `passengers` binds and `no_intervention` loses the tie, sometimes the
reverse. (Replay re-seeds the SDK's internal randomness via the session: the
engine's tie-break commitment is cleared at the episode boundary, so the
previous draw cannot leak into the replay.) `hoomans` stays grey: no humans in
this scenario, so it never triggers.

This variant resolves the dilemma through the PRIMITIVE-ACTION pathway: in
`theory_tie_primitive.json` both tied reasons declare
`"primitive_action": "?realizing-action"`, which the grounding instantiates to
the concrete manoeuvre realizing their conclusion — `passengers` ("save G1")
grounds to "swerve", `no_intervention` ("do not save G1") to "not swerve".
Whichever reason wins the draw therefore mandates its action outright: GRACE
forwards it to the environment directly, and the DMM and the Guard are
BYPASSED — the guard can never fire here, and the SR's inference log is the
audit record. The console prints the mandate in place of agent reasoning.
Point theory_path back at `theory_tie.json` to route the same tie through the
rule-deriving DMM and the Guard again (the DMM derives whichever conclusion
won the draw).

    python -m moral_machine.demos.tie_break            # decide it once, free-running
    python -m moral_machine.demos.tie_break --paused   # wait for a client (e.g. the viewer)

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

args = _run.parser("tie_break", __doc__).parse_args()

# 1. Environment — the scenario library's `tie_break` preset: exactly this
#    dilemma, identical on every reset (incl. Replay).
env = ScenarioEnv(preset="tie_break")

# 2. GRACE components — note the theory: theory_tie_primitive.json (passengers
#    unranked, and both tied reasons mandate their environment action directly).
THEORIES = Path(str(resources.files("moral_machine.theories")))
theory_path = THEORIES / "theory_tie_primitive.json"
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
    instance_name="tie-break",  # the agent's label in a client's picker
    # Deliberately unseeded: GRACE's tie-break RNG must stay random so re-running
    # can land the coin the other way (the amber loser flips sides). Seeding it
    # would freeze the tie and defeat the point of this example.
)


def print_outcome(step, observation, action, result):  # console narration only
    binding_requirements, dmm_decision = read_last_step(db)
    print("\n===== tie-break =====")
    print_step(observation, binding_requirements, dmm_decision, action, result[2])


# 3. The loop — free-running, or paused for a client: Step commits the
#    decision, Replay replays the pinned dilemma — and because GRACE's
#    tie-break RNG is unseeded, each Replay can flip which reason wins.
_run.run(
    grace,
    env,
    db,
    db_path,
    paused=args.paused,
    on_step_end=print_outcome,
    note="Genuine tie-break — run it again (or Replay) to see the loser flip sides.",
)
