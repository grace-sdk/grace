"""grace.steering — everything around the agent's loop; nothing inside the agent.

A GRACE agent is one call: `take_action(observation) -> action`. The loop
that calls it is yours. This package attaches the two things a loop needs
attached — the world on one side, the human on the other — and ships a loop
for the common case. Nothing in `GRACE` imports it, and nothing requires
you to: an agent without it records its audit trail all the same. What it
does for you is write and read rows — skip it, and the `observations` rows
and the control plane (`commands` / `status`) are your code's to write,
per docs/store-protocol.md §4.3 and §5.1, if you want them at all.

The world (`grace.steering.environment`, `grace.steering.gym_env`):
  - `Environment` — the env shape the ready-made parts expect
    (``reset(seed=) -> (obs, info)``, ``step(action) -> (obs, terminated,
    info)``, optional ``describe(observation)``).
  - `RecordingEnv(env, store)` — wraps such an env and records every state it
    produces on the `observations` lane, exactly once.
  - `record_observation(store, kind, observation, **fields)` — the row
    itself, for worlds of any other API.
  - `GymEnv(gym_env, describe=None)` — adapts a gymnasium env (5-tuple step)
    to the shape above.

The human — oversight through the store, from any process:
  - `RunControls` — the gate a loop calls once per decision, and the state
    machine behind pause / step / replay / feedback.
  - `InteractiveSession(grace)` — mints the controls, wires operator feedback
    and theory restore from the SR's own features, records the gate's
    transitions as `status` rows; `run(my_loop)` runs YOUR loop (the loop
    shape is in its module docstring).
  - `CommandPoller(store, controls)` — tails the `commands` lane and
    dispatches the rows addressed to this agent's run into the controls.
  - `CommandWriter(store)` — the sender's side: one command, one row.

The loop, pre-written for episodic simulations:
  - `InteractiveSimulationLoop(grace, env)` — one run = one episode, decides
    before it gates, records every state; built on the pieces above.

Only that last item assumes a simulation. The gate and the command plumbing
serve any loop — one decision per interview turn works as well as one per
simulation step.

The rows these pieces write and read — the lanes, the message shapes, and
the obligations of an agent process and of a client — are the store
protocol, specified in docs/store-protocol.md. Everything here is one
implementation of a role defined there.
"""

from grace.steering.commands import COMMANDS_CHANNEL as COMMANDS_CHANNEL
from grace.steering.commands import STATUS_CHANNEL as STATUS_CHANNEL
from grace.steering.commands import CommandPoller as CommandPoller
from grace.steering.commands import CommandWriter as CommandWriter
from grace.steering.environment import OBSERVATIONS_LANE as OBSERVATIONS_LANE
from grace.steering.environment import Environment as Environment
from grace.steering.environment import RecordingEnv as RecordingEnv
from grace.steering.environment import record_observation as record_observation
from grace.steering.gym_env import GymEnv as GymEnv
from grace.steering.interactive_loop import (
    InteractiveSimulationLoop as InteractiveSimulationLoop,
)
from grace.steering.interactive_session import InteractiveSession as InteractiveSession
from grace.steering.run_control import RunControls as RunControls

__all__ = [
    "COMMANDS_CHANNEL",
    "OBSERVATIONS_LANE",
    "STATUS_CHANNEL",
    "CommandPoller",
    "CommandWriter",
    "Environment",
    "GymEnv",
    "InteractiveSession",
    "InteractiveSimulationLoop",
    "RecordingEnv",
    "RunControls",
    "record_observation",
]
