"""What the demos share: the command line, the store, and the two ways to run.

A demo composes its agent and hands it here. Two modes, chosen on the
command line:

- **free-running** (default): a plain loop — reset, decide, step until the
  episode ends — with the env wrapped in `RecordingEnv` so every state lands
  in the store next to the decisions. Nothing can pause it; the script ends
  on its own. The base install suffices.
- **`--paused`**: the SDK's `InteractiveSimulationLoop` behind a
  `CommandPoller`. The run opens paused on the first decision, its reasoning
  already in the store, and waits for a client to step, replay, or correct
  the theory by writing command rows into the same file (store-protocol.md). The
  demo knows no client; attach one in a second process — the viewer, say:
  `python -m grace_hai <db>`. Ctrl-C ends the session.

Either way the result is one audit database, `--db PATH`
(default `./db/<demo>_run.db`, in the working directory — never next to the
installed module).
"""

from __future__ import annotations

import argparse
import contextlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from grace.steering import CommandPoller, InteractiveSimulationLoop, RecordingEnv
from grace.storage import SqliteSession
from moral_machine.utils.display import print_epilogue

StepHook = Callable[[int, Any, Any, Any], None]


def parser(name: str, description: str) -> argparse.ArgumentParser:
    """The demo's command line: `--paused` and `--db`, plus whatever the demo adds."""
    p = argparse.ArgumentParser(
        prog=f"python -m moral_machine.demos.{name}",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--paused",
        action="store_true",
        help="open paused on the first decision and wait for a client of the store "
        "(e.g. the viewer) to step, replay or correct; without it the run "
        "free-runs and ends on its own",
    )
    p.add_argument(
        "--db",
        type=Path,
        default=Path("db") / f"{name}_run.db",
        help="the audit database (default: %(default)s, in the working directory)",
    )
    return p


def open_store(db: Path) -> tuple[SqliteSession, Path]:
    """The composition's one store, on an absolute path (the hint printed at
    the end must work from any directory). Parent folders are created."""
    path = db.expanduser().resolve()
    return SqliteSession(str(path)), path


def run(
    grace: Any,
    env: Any,
    db: SqliteSession,
    db_path: Path,
    *,
    paused: bool,
    seed: int | None = None,
    on_step_end: StepHook | None = None,
    step_delay: float = 3.0,
    note: str | None = None,
) -> None:
    """Run the composed agent in the mode the command line chose, then seal
    the database and print where it went."""
    if paused:
        _steered(grace, env, db, db_path, seed, on_step_end, step_delay)
    else:
        _free_running(grace, env, db, seed, on_step_end)
    print_epilogue(db_path, note)
    db.close()  # seal the artifact: fold the WAL into the single .db file


def _free_running(
    grace: Any,
    env: Any,
    db: SqliteSession,
    seed: int | None,
    on_step_end: StepHook | None,
) -> None:
    # Same anatomy as the SDK's loop, minus the gate: one episode, every
    # state recorded before it is decided on (store-protocol.md §5.1 rule 2).
    if not isinstance(env, RecordingEnv):
        env = RecordingEnv(env, db)
    observation, _info = env.reset(seed=seed) if seed is not None else env.reset()
    step = 0
    while True:
        action = grace.take_action(observation)
        result = env.step(action)
        if on_step_end:
            on_step_end(step, observation, action, result)
        observation, terminated, _info = result
        step += 1
        if terminated:
            return


def _steered(
    grace: Any,
    env: Any,
    db: SqliteSession,
    db_path: Path,
    seed: int | None,
    on_step_end: StepHook | None,
    step_delay: float,
) -> None:
    # The pre-written loop decides BEFORE it gates, so a client pauses looking
    # at the reasoning; the poller turns the client's command rows into gate
    # calls (and announces which commands this composition can serve).
    loop = InteractiveSimulationLoop(
        grace, env, seed=seed, on_step_end=on_step_end, step_delay=step_delay
    )
    CommandPoller(db, loop.controls).start()
    print(
        f"\nPaused on the first decision, waiting for a client of the store:\n"
        f"    {db_path}\n"
        f"Attach one in a second terminal — the viewer, for instance (see the README).\n"
        f"Ctrl-C ends the session."
    )
    with contextlib.suppress(KeyboardInterrupt):
        loop.run()  # serves the client (finished → Replay) until Ctrl-C
