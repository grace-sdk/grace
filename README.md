# GRACE SDK

GRACE is a neuro-symbolic wrapper architecture for AI agents that governs an agent's behaviour at decision time. It extends the agent's reasoning process with a dedicated symbolic — and therefore interpretable — sub-reasoning process that determines which normative and safety-related requirements are active in the given situation, thereby deriving concrete, situation-specific constraints that the agent's behaviour must satisfy. These considerations are grounded in normative, logical theories that the user specifies, giving the user explicit control over the normative basis of the agent's behaviour. Beyond this, the architecture allows a guard to be attached — an additional safety layer that verifies the conformance of the agent's actions with what is specified in the theory. Every decision is recorded in an audit trail, which is the technical basis for human oversight: a running agent can be paused, stepped and corrected through it, and a browser viewer shows the reasoning behind every decision. Below is a concise view of the architecture. For the details needed to write your own implementation, consult the [implementation guide](docs/guide.md).

<p align="center">
  <img src="docs/assets/grace_sdk_overview_wide.svg" alt="GRACE SDK architecture overview" width="100%">
</p>

---

## Overview of main components

| Component | What it does |
|-----------|-------------|
| `SymbolicReasoning (SR)` | Infers which normative rules are binding in the current situation. Your `Grounding` implementation, plugged into the SR, extracts the normatively relevant facts from each observation. |
| `Decision Making Module (DMM)` | Wrapped core agent selects an action under the binding requirements. Your `Interpreter`, plugged into the DMM, translates rules + observation into the DMM's input format. |
| `Guard` | Audits the DMM's action against the binding rules; on violation runs the configured strategy (default, retrigger, or human handoff). |
| `Store` | The audit trail. GRACE writes the audit-relevant records of every component — the theory, each decision's reasoning, the DMM's decisions, the guard's verdicts — through one method, `push`; a client (a human's UI, a supervising agent) reads it there and writes its commands into the same store. The store is the database itself — shipped: one SQLite file per experiment — and `push` is how a process writes into it: `SqliteSession` for the shipped file, your own `push` (the `StoreWriter` protocol) for a Postgres or a log of your choosing. |

**Extension: the client.** The SDK core ends at the store. Whoever reviews the agent, or steers the agent process where it is steerable (a simulation, say) — following the reasoning, pausing, stepping, correcting, or only reading a finished run — does so as an *extension* built on top of it: a separate process that reads the audit trail and, if it steers, writes command rows into the same store. Those rows reach the symbolic reasoning itself: a `feedback` row calls the theory's update function (`sr.update`), adding a rule mid-run so the agent re-decides under it, and a `load_theory` row restores a stored theory version. That client need not be a human interface: a supervising agent that reads the trail and issues the same commands is one just as well, and so is a script. One such extension ships, the browser **viewer** [`grace-hai`](https://github.com/grace-sdk/grace-hai), in its own repository and package. It is optional and installed separately; nothing in the SDK imports it. The [protocol](docs/store-protocol.md) is the contract any client has to follow. In the diagram above, the dashed box marks this boundary.

## The GRACE SDK family

| Repository | What it is |
|---|---|
| [`grace`](https://github.com/grace-sdk/grace) (this one) | The SDK core (`pip install grace-sdk`, `import grace`) and the moral machine example: every component of a trolley-problem agent, with a rule-based and an LLM-based DMM (`SelfReflectionDMM`), and the demos that run it — free-running, or paused for a client such as the viewer |
| [`grace-hai`](https://github.com/grace-sdk/grace-hai) | The viewer extension: implements the client of the store protocol as a browser UI for human oversight — monitoring the agent's reasoning live, decision by decision; refining the theory mid-run (feedback adds a rule, an earlier theory version can be restored); and reviewing the behaviour of finished runs. Depends on the SDK; nothing in the SDK depends on it. |
| [`grace-ai-interviewer`](https://github.com/grace-sdk/grace-ai-interviewer) | An application example beyond simulations: a spoken AI job interviewer in a voice pipeline, with GRACE in the place of the LLM stage and the interviewer LLM in the DMM slot. One decision per conversational turn, the theory governing what the interviewer may ask; the viewer shows the reasoning behind every reply while you talk to it, and every call is a reviewable run. |

---

## Install

The packages are not on PyPI yet; they install from GitHub by tag:

```bash
pip install "grace-sdk @ git+https://github.com/grace-sdk/grace@v0.1.0"
```

For development, from a clone (an editable install, with the dev tools):

```bash
git clone https://github.com/grace-sdk/grace
cd grace
pip install -e ".[dev]"
```

Or pick the Makefile target matching your use-case:

```bash
make dev            # Core SDK + dev tools (pytest, ruff, mypy)
make dev-pl         # + the PL representation (nltk)
make dev-example    # + the example's LLM side (self-reflection DMM, LLM grounding and conflict checking)
make dev-all        # Everything in this repository
```

The core depends on `pydantic` only. For the full list of extras and install combinations, see [docs/packages.md](docs/packages.md).

## Getting started: the moral machine

![GRACE SDK moral-machine example implementation](docs/assets/grace_sdk_implementation.svg)

The moral machine example is a complete implementation of every component for a trolley-problem agent: grounding, conflict checker, a rule-based DMM, guard with auditor and default selector, and the environment. It is fully rule-based and needs no API key. Run it on ten random dilemmas:

```bash
python -m moral_machine.demos.getting_started
```

Every decision, guard verdict and environment state is written to an audit database (`./db/getting_started_run.db`; the path is printed at the end), queryable by SQL. `python -m moral_machine.demos.getting_started 20 --preset tie_break` runs a fixed dilemma with an unresolved tie in its theory twenty times. [`getting_started.py`](examples/moral_machine/demos/getting_started.py) is the starting point for reading the code: it assembles all components in forty lines — including the guard, which a rule-derived decision does not need for safety (it conforms by construction) but which is assembled so that every component and its record are on show; the guard earns its place once the DMM is an LLM. See the [example walkthrough](examples/moral_machine/README.md) for the other demos and each component, or the [implementation guide](docs/guide.md) for building an agent from scratch.

## Watch it in the browser

The same agent, paused on each decision with its reasoning drawn, steered from the browser: that is the viewer, [`grace-hai`](https://github.com/grace-sdk/grace-hai), a separate package installed on top of the SDK. Every demo takes `--paused`: it then opens on its first decision and waits for a client of the store, and the viewer is one.

```bash
pip install "grace-hai @ git+https://github.com/grace-sdk/grace-hai@v0.1.0"
python -m moral_machine.demos.getting_started --paused      # terminal 1: the agent, parked on its first decision
python -m grace_hai db/getting_started_run.db               # terminal 2: the viewer on its database
```

Or both in one command: `python -m grace_hai.attach db/getting_started_run.db -- python -m moral_machine.demos.getting_started --paused` starts the agent command and attaches the viewer to the file it writes, and ends both together.

![Monitoring: the reasoning graph of the paused decision, the binding status of every reason, the scenario, the pending action and the steering controls](https://raw.githubusercontent.com/grace-sdk/grace-hai/main/docs/assets/viewer-monitoring.png)

**Step** commits the pending decision, **Replay** starts over, **Feedback** adds a rule to the theory and the agent re-decides on the spot, **Load theory** restores any stored version; **Runs & Review** replays any finished run decision by decision. The viewer's README explains the pages and the oversight modes they support.

## Human oversight

The audit trail is the basis for oversight, and the architecture supports several modes of it: a **human in the loop**, consulted on decisions in which certain requirements are active; a human consulted on decisions the system flags as likely violating a requirement; a **human on the loop**, who decides when to intervene and correct a concrete action; and a human who updates the underlying theory when they suspect a structural misspecification. The monitoring task is made substantially more meaningful by the dedicated reasoning sub-process: interpretable by design, it yields truthful explanations of this part of the agent's reasoning. How this looks in a UI — live monitoring, review, and readable per-step decision logs — is shown in the [viewer's README](https://github.com/grace-sdk/grace-hai#readme).

## Documentation

- [Implementation guide](docs/guide.md) — wrapping an agent step by step: SR, DMM, guard, assembly, the store, steering.
- [Components](docs/components.md) — the protocols you implement, the shipped implementations, the value types between them, the steering API, and the logging and store classes.
- [Store protocol](docs/store-protocol.md) — the store as a wire contract: every lane of the audit trail and of the control plane, the row shapes, and what an agent process and a client (the viewer, a script) must do with them.
- [Packages](docs/packages.md) — what is in which package, extras, install combinations.
- [Moral machine example](examples/moral_machine/README.md) — the worked example, component by component.
- [Viewer](https://github.com/grace-sdk/grace-hai#readme) — the browser UI for oversight: its pages, the demos, and the oversight modes they support.
- [AI interviewer](https://github.com/grace-sdk/grace-ai-interviewer#readme) — GRACE in a live voice conversation, outside a simulation.
- [Changelog](CHANGELOG.md)

## Development

```bash
make test           # the SDK's tests
make test-pl        # the PL representation
make test-example   # the moral machine example (the LLM DMM's tests skip without the llm extra)
make lint           # ruff
make typecheck      # mypy, strict, against Python 3.11
```

Releases are Git tags (`vX.Y.Z`); the version is derived from the tag at build time (hatch-vcs). `make release VERSION=X.Y.Z` tags and pushes. Work from a Git clone with its tags: a tree without them (a ZIP download) builds and installs as version `0.0.0`, which does not satisfy the version range `grace-hai` declares on the SDK.

## Contact and licence

Questions and bug reports: [GitHub issues](https://github.com/grace-sdk/grace/issues). The licence is still to be decided; see [LICENSE](LICENSE).
