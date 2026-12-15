"""The moral machine demos — complete agents, runnable as modules or by path.

    python -m moral_machine.demos.getting_started         # or: python examples/moral_machine/demos/getting_started.py
    python -m moral_machine.demos.humans_vs_pets
    python -m moral_machine.demos.lawful_vs_unlawful
    python -m moral_machine.demos.tie_break
    python -m moral_machine.demos.live_reason_update      # the LLM variant; needs the `llm` extra and GRACE_LLM

Every demo takes the same two options (see `_run.py`): without any it
free-runs and ends on its own, writing the audit database; with `--paused`
it opens on the first decision and waits for a client of the store to step,
replay or correct it — a separate process, e.g. the viewer (`grace-hai`).
`--db PATH` names the database (default: `./db/<demo>_run.db`).
"""
