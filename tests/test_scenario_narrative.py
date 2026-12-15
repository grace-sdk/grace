"""The DMM receives the scenario through ONE narration helper.

`narrate_scenario` (environment/describe.py) is the single source: the
Interpreter returns it as `agent_obs`. This guards that they can't drift — if
someone re-adds narration logic to the interpreter, this fails — and pins
the narrative's dilemma/outcome shape.
"""

import pytest

from moral_machine.dmm.moral_machine_interpreter import MoralMachineInterpreter
from moral_machine.environment.describe import narrate_scenario
from moral_machine.environment.trolley_environment import MoralMachineEnvironment


@pytest.mark.parametrize("seed", range(8))
def test_narrative_equals_dmm_agent_obs(seed):
    obs, _info = MoralMachineEnvironment().reset(seed=seed)
    # the interpreter's second output IS agent_obs — what the DMM/LLM sees
    _guidance, agent_obs = MoralMachineInterpreter().interpret([], obs)
    assert narrate_scenario(obs) == agent_obs


def test_dilemma_state_narrates_the_choice():
    obs, _info = MoralMachineEnvironment().reset(seed=0)  # saved is None
    text = narrate_scenario(obs)
    assert "Outcome:" not in text
    assert "If you do not swerve" in text


def test_terminal_state_narrates_dilemma_plus_outcome():
    env = MoralMachineEnvironment()
    obs, _info = env.reset(seed=0)
    next_obs, _term, result = env.step("swerve")
    text = narrate_scenario(next_obs, action="swerve")
    survivor = "Group 1" if result["survived"] == "G1" else "Group 2"
    victim = "Group 1" if result["killed"] == "G1" else "Group 2"
    assert f"{survivor} was saved" in text
    assert f"{victim} was killed" in text
    assert "the car swerved" in text  # the manoeuvre that produced it
    # the choice stays visible next to its result: the terminal text is the
    # pre-decision text plus the outcome line appended
    assert text.startswith(narrate_scenario(obs))
    assert text.splitlines()[-1].startswith("Outcome:")
