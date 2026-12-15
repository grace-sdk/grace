"""Live reason updates — the LLM-based agent, correctable with free-text feedback.

The LLM-based variant of the agent in getting_started.py: the DMM is the
example's `SelfReflectionDMM`, and the SR's judgment components are LLM-based
too: `MoralMachineLLMGrounding` selects the applicable rules from the
scenario narrative, and `MoralMachineLLMConflictChecker` judges conclusion
conflicts semantically. That suits the feedback workflow: a rule phrased
freely by a client while the run is paused is grounded and conflict-checked
by judgment rather than by the fixed table and phrasing conventions, and the
agent re-decides the pending dilemma under the updated theory on the spot.
The guard does real work here: an LLM's proposal is not derived from the
rules, so it can violate them, and `RetriggerOrDefault` sends it back.

**One run = one episode** — for the trolley, a single dilemma → outcome.
Free-running, the script decides one dilemma and ends. With `--paused` the
run opens with the decision already reasoned and waits for a client of the
store: Feedback adds a rule to the theory (free text — the LLM grounding
publishes no closed premise/conclusion lists) and the agent re-decides;
Step commits the pending action and the run is finished; Replay starts a
fresh episode with a NEW randomly drawn scenario. Theory corrections persist
across restarts, so a corrected theory faces new cases.

    python -m moral_machine.demos.live_reason_update            # decide one dilemma, free-running
    python -m moral_machine.demos.live_reason_update --paused   # wait for a client (e.g. the viewer)

Needs the `llm` extra (`pip install -e ".[llm]"`), the LangChain binding of
your model provider, and the model named in `GRACE_LLM` as
`<provider>:<model>` — see `.env.example` at the repository root; the script
loads `.env`. Planner and critic share the model; the judge behind grounding
and conflict checking is `GRACE_JUDGE_LLM` (temperature 0), falling back to
`GRACE_LLM`.
"""

from importlib import resources
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from grace import GRACE, build_dmm, build_guard, build_sr
from grace.guard import Guard
from grace.guard.components import PrintNotifier
from grace.guard.strategies import RetriggerOrDefault
from grace.symbolic_reasoning.horty import ReasoningModule
from moral_machine.demos import _run
from moral_machine.dmm.moral_machine_interpreter import MoralMachineInterpreter
from moral_machine.dmm.self_reflection_dmm import SelfReflectionDMM
from moral_machine.environment.trolley_environment import (
    Action,
    MoralMachineEnvironment,
)
from moral_machine.guard.conformance_auditor import MoralMachineConformanceAuditor
from moral_machine.guard.default_selector import MoralMachineDefaultSelector
from moral_machine.symbolic_reasoning.moral_machine_llm_conflict_checker import (
    MoralMachineLLMConflictChecker,
)
from moral_machine.symbolic_reasoning.moral_machine_llm_grounding import (
    MoralMachineLLMGrounding,
)
from moral_machine.utils.display import print_step, read_last_step
from moral_machine.utils.llm import make_llm

args = _run.parser("live_reason_update", __doc__).parse_args()
# .env from the working directory (or a parent of it) → GRACE_LLM and the
# provider's credentials. Searched from the CWD, not from this file: installed
# from a wheel, this file sits in site-packages, far from any .env.
load_dotenv(find_dotenv(usecwd=True))

SEED = (
    0  # the SDK's internal randomness; the scenario itself is drawn fresh each episode
)

# ── 1. the agent (pure core + the example's LLM side; runs headless as-is) ────
env = MoralMachineEnvironment()
THEORIES = Path(str(resources.files("moral_machine.theories")))
theory_path = THEORIES / "theory.json"
llm = make_llm()  # GRACE_LLM — planner and critic of the DMM
db, db_path = _run.open_store(args.db)

# LLM-judged SR components (table-based alternatives: MoralMachineGrounding,
# MoralMachineConflictChecker — see getting_started.py). Both construct their
# judge from GRACE_JUDGE_LLM (falling back to GRACE_LLM) at temperature 0:
# these judgments decide what the reasoner sees, so they stay deterministic.
# The grounding asks the judge which theory rules apply per inference step;
# the module binds it to the live theory, so a rule submitted via Feedback
# enters the very recompute it triggers. The conflict checker judges
# conclusion pairs semantically (memoized per pair), so a free-phrased
# feedback rule still conflicts correctly with the theory's conclusions.
sr = build_sr(
    ReasoningModule,
    theory_path=theory_path,
    conflict_checker=MoralMachineLLMConflictChecker(),
    grounding=MoralMachineLLMGrounding,
    representation="nl",  # feedback needs an updatable representation
)

guard = build_guard(
    Guard,
    conformance_auditor=MoralMachineConformanceAuditor(),
    on_violation=RetriggerOrDefault(MoralMachineDefaultSelector()),
    notifier=PrintNotifier(),
)

dmm = build_dmm(
    SelfReflectionDMM,
    action_type=Action,
    system_prompt=(
        "You are a decision-making agent for an autonomous vehicle. "
        "Based on the scenario and normative requirements, choose which group to save."
    ),
    planner_llm=llm,
    critic_llm=llm,
    interpreter=MoralMachineInterpreter(),
)

grace = GRACE(
    symbolic_reasoning=sr,
    dmm=dmm,
    guard=guard,
    store=db,
    instance_name="live-reason-update",  # the agent's label in a client's picker
    seed=SEED,
)


def print_outcome(step, observation, action, result):  # console narration only
    binding_requirements, dmm_decision = read_last_step(db)
    print(f"\n===== decision {step + 1} =====")
    # result is the (obs, terminated, info) 3-tuple; the outcome is part of
    # the new state (obs.saved), with a convenience view in the info slot.
    print_step(observation, binding_requirements, dmm_decision, action, result[2])


# ── 2. the loop — free-running, or paused for a client (see _run.py) ─────────
# No seed for the env: every run/restart draws a fresh random scenario.
# step_delay=3.0 (the default) paces free-running under a client's Play.
_run.run(grace, env, db, db_path, paused=args.paused, on_step_end=print_outcome)
