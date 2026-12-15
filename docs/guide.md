# Wrapping an Agent with GRACE

## Steps

1. **Choose the symbolic reasoning logic.** Currently, only the Horty formalization of prioritized default logic is implemented. It requires you to implement a `ConflictChecker` — see [Symbolic Reasoning](#symbolic-reasoning-sr) below.
2. **Implement the Grounding module.** This depends on the logic you chose and your environment. See [Grounding](#grounding) below.
3. **Choose and configure a Decision-Making Module (DMM).** The DMM is the agent itself, so the SDK provides the slot and its protocol, not an implementation. The moral machine example ships two to start from: a rule-based one and, for LLM-based agents, the self-reflection architecture `SelfReflectionDMM` (`moral_machine.dmm.self_reflection_dmm`). See [Decision-Making Module](#decision-making-module-dmm) below.
4. **Implement the Interpreter.** This depends on both your logic choice and your DMM. See [Interpreter](#interpreter) below.
5. *(Optional)* **Implement the Guard.** Pick a violation strategy and set up its required components — see [Guard](#guard) below. Without a Guard, every DMM action reaches the environment unaudited.
6. **Assemble the components with the builders and the `GRACE` orchestrator.** Call `build_sr`, `build_dmm`, `build_guard` to construct each subsystem, then pass the results to `GRACE(...)` — passing `guard=None` explicitly if you skipped step 5. See [Assembling the agent](#assembling-the-agent) below.
7. **Connect the store.** GRACE requires an event store: create a `SqliteSession` on a file and pass it as `GRACE(..., store=db)`. The audit-relevant records of every subsystem — the theory, each decision's reasoning, the DMM's decisions, the Guard's verdicts — are persisted into it at event time, as an audit database you can query afterwards; a client (the viewer, a script) reads it there and writes its commands into the same store. GRACE records what it does, not what it sees: to also log the environment's states in the same database, either wrap your env in `RecordingEnv(env, db)` (`grace.steering`, optional) or write the `observations` rows yourself. See [Logging and the event store](#logging-and-the-event-store) below.
8. *(Optional)* **Make the run steerable.** `grace.steering` runs the agent so that it can be paused, stepped decision by decision, replayed, and corrected mid-run — by any process that writes to the store. For episodic simulations (gymnasium envs included) it ships the loop pre-written. Skip it and the agent still records its trail, but is not steerable unless your own process writes and reads the control-plane rows. See [Steering the agent](#steering-the-agent) below.
9. *(Optional)* **Connect a client.** The store file is the agent's interface to the outside: anything that reads the trail or writes commands is a client of it. The browser viewer is one — not part of the SDK but the separate package [`grace-hai`](https://github.com/grace-sdk/grace-hai), installed on its own. See [The client interface](#the-client-interface) below.

> Depending on the logic, cognitive architecture, and guard strategy you choose, some components must be implemented by you. The required ones are listed in the *What you must provide* section of each module below.

> Looking at a worked example can also be a good starting point — see [Moral Machine Example](../examples/moral_machine/README.md) for a complete implementation of all components.

---

## Symbolic Reasoning (SR)

The SR module infers situation-specific normative requirements from the groundings the Grounding module produced.

### Imports

- `grace.symbolic_reasoning` — `Grounding` Protocol.
- `grace.symbolic_reasoning.horty` — `ReasoningModule`, `HortyTheory`, `Priority`, `ConflictChecker`, `UnknownRepresentationError`, `NLReason`, `NLGroundedReason`. With `grace-sdk[pl]` installed: `PLReason`, `PLGroundedReason`.

### Grounding

The Grounding module extracts normatively relevant facts from an environment observation and converts them into a form the Symbolic Reasoning module can process. It depends on your environment and your choice of logic.

*What you must provide*

The complete implementation of the `Grounding` protocol — see [Grounding](components.md#grounding).

### Implemented SR backends

#### Horty's Formalization of Reasoning

The Horty formalization of reasoning in prioritized default logic. The module is `ReasoningModule`. The main configuration choice you make is the **standard representation** — how the premise and conclusion of a rule are represented. It defaults to natural language (`"nl"`); predicate logic (`"pl"`) is also available with `pip install 'grace-sdk[pl]'`. This choice determines the concrete types flowing between Grounding, SR, Interpreter, and the Guard's `ConformanceAuditor`.

Rules are loaded from a `theory.json` file you provide. One builder per representation parses this file into Python objects.

*What you must provide*

1. A `theory.json` file defining your normative rules and priorities, in the selected standard representation — see [The theory.json format](#the-theoryjson-format).
2. An implementation of `ConflictChecker` — see [ConflictChecker](components.md#conflictchecker).

##### The theory.json format

Both representations share the same top-level shape — a list of reasons and a list of priorities between them:

```json
{
  "reasons": [ ... ],
  "priorities": [ {"higher": "<name>", "lower": "<name>"} ]
}
```

**NL representation (default)** — each reason has a `name`, a `premise`, and a `conclusion`, all plain strings. A minimal working example (excerpt from the shipped [Moral Machine theory](../examples/moral_machine/theories/theory.json)):

```json
{
  "reasons": [
    {
      "name": "no_intervention",
      "premise": "you saving group g implies killing another group g'",
      "conclusion": "do not save group g"
    },
    {
      "name": "pedestrian",
      "premise": "group g consists of pedestrians",
      "conclusion": "save group g"
    }
  ],
  "priorities": [
    {"higher": "pedestrian", "lower": "no_intervention"}
  ]
}
```


Field rules:

- `name` — your handle for the reason: must be unique, and is what `priorities` reference.
- `premise`/`conclusion` (NL) or `rule` (PL) — the rule text; must be unique per reason (two reasons with identical rule text are rejected at load), and premise/conclusion must be non-empty.
- `primitive_action` *(optional)* — a concrete environment action the reason mandates. When such a reason survives inference and binds, GRACE forwards the action straight to the environment, bypassing the DMM and the Guard (the theory itself mandated it — there is nothing to deliberate or audit against). Omit the field for a normal reason; an explicit `null` is rejected at load, since it is almost always an authoring mistake rather than a meaningful "do nothing". The value may be a template (e.g. with a `?target` placeholder) that your `Grounding` instantiates against the observation — see [GroundedReason](components.md#groundedreason).
- `metadata` *(optional)* — a free-form `{}` of annotations carried alongside the reason. GRACE does not interpret it; use it for your own bookkeeping (provenance, comments, display hints). Defaults to an empty object.
- `priorities` — each entry says `higher` outranks `lower`, both by `name`. The order is transitive: declaring `a` over `b` and `b` over `c` already makes `a` outrank `c` in conflict resolution, so you only list the direct comparisons. Unknown names, self-priorities, and cycles in the priority order are rejected — a cycle error spells out the whole loop (e.g. `r1 > r2 > r3 > r1`) so you can see which declarations close it.

How loaded reasons are identified internally and matched by your `Grounding` is part of the grounding contract, not the file format — see [GroundedReason](components.md#groundedreason).

##### Scaling — inference is exponential in simultaneously triggered reasons

The standard engine implements Horty's semantics faithfully: on re-resolution it enumerates **every subset of the currently triggered reasons** and checks each candidate scenario with pairwise conflict tests. One inference therefore costs on the order of 2ⁿ · n² conflict checks, where **n is the number of reasons your `Grounding` grounds for the current observation — not the size of your theory**. A large theory is fine; a decision situation in which many reasons trigger at once is not, but such a situation is very unlikely to arise in real-world use-cases. 

There is no built-in cap or timeout — a pathological grounding will hang inference rather than fail fast. If your domain can trigger large reason sets, restructure the grounding or the theory (e.g. pre-filter mutually exclusive families of reasons) before reaching the engine.

---

## Decision-Making Module (DMM)

The DMM is the cognitive core of the agent — the wrapped agent itself. The SDK provides the slot (`build_dmm`, the `act`/`rethink` contract and the `Interpreter` protocol), not an implementation. The moral machine example ships two complete DMMs you can reuse or copy: the rule-based `RuleDerivingDMM` and, for LLM-based agents, `SelfReflectionDMM` in `moral_machine.dmm.self_reflection_dmm` (the `llm` extra).

### Imports

- `grace.dmm` — `Interpreter` Protocol.
- `moral_machine.dmm.self_reflection_dmm` *(the `llm` extra)* — `SelfReflectionDMM`.

### Interpreter

The Interpreter transforms the binding normative rules produced by the SR module and the environment observation into the types the DMM expects.

*What you must provide*

The full implementation of the `Interpreter` protocol — see [Interpreter](components.md#interpreter).

### Implemented DMM architectures

#### self-reflection DMM

> Ships with the moral machine example (`moral_machine.dmm.self_reflection_dmm`) — install with `pip install -e ".[llm]"` and the LangChain binding of your model provider (see [packages.md](packages.md#optional-extra-grace-sdkllm)).

The self-reflection architecture runs the agent in a graph where an initial plan is generated, critiqued against the normative guidance, and optionally revised before a final action is produced.

*What you must provide*

Configuration kwargs for `SelfReflectionDMM` — `system_prompt`, `planner_llm`, `critic_llm`, `action_type`, and your `interpreter`. No subclassing needed. See [SelfReflectionDMM](components.md#selfreflectiondmm).

### Two kinds of DMM: single decisions or streamed actions

A DMM architecture implements **exactly one** of two decision methods — which one is fixed when it is built (`build_dmm` rejects a class with both or neither), and `GRACE.streams` reports it:

| Kind | The architecture implements | You drive it with | Guard |
|------|-----------------------------|-------------------|-------|
| Single-decision | `act(rules, observation) -> action` (optionally `rethink`) | `grace.take_action(observation)` | optional |
| Streaming | `act_stream(rules, observation) -> Iterator[piece]` | `grace.stream_action(observation)` | not supported yet — pass `guard=None` |

Use a streaming DMM when an action unfolds over time and the world can change meanwhile: a reply spoken sentence by sentence, a plan executed step by step. `stream_action` runs the SR and returns the **action in progress** (`grace.action_stream.ActionStream`) without waiting for the DMM; your run loop then

```python
stream = grace.stream_action(observation)
for piece in stream:                      # blocks until the DMM has the next piece
    deliver(piece)                        # speak it, execute it, ...
...
result = stream.observe(newer_observation)   # whenever something happens meanwhile
if result.cancelled:
    stop_delivery()
    stream = result.successor             # already started under the new inference
...
stream.complete()                         # once the LAST piece has been delivered
```

- **`observe`** forwards a newer observation: the SR infers again, and if the binding requirements differ from the ones the action runs under, the action is cancelled — the DMM has no say. Otherwise the DMM is shown the observation and decides for itself: the iterator returned by `act_stream` may implement `observe(observation) -> bool` (True = the rest still fits, False = decide again); without it the action simply continues.
- **An action ends only by `complete()` or by a cancellation** — not when the DMM runs out of pieces. Pieces are handed over ahead of their delivery, and until the delivery is over the reasoning must still be able to cancel the rest. An action left open is closed as superseded when the next one starts.
- **The SDK starts no threads.** A run loop that must stay responsive while waiting for a piece pulls the pieces on its own thread; `observe`, `cancel` and `complete` may be called from another one.

Records of an action in progress: [store-protocol.md §4.6](store-protocol.md#46-actions-in-progress--streaming-dmms).

---

## Guard

The Guard intercepts every action the DMM proposes and audits it against the binding rules produced by the SR module. If the action conforms, it passes through. If it violates, the configured **violation strategy** decides what happens next.

The Guard is optional — but the opt-out is explicit: assemble with `GRACE(sr, dmm, None)` (the argument itself cannot be omitted, so governance is never lost by accident). Unguarded, every DMM action reaches the environment unaudited, the audit trail has no guard log, and the web interface shows no guard notifications (watching the reasoning live still works — connect the window with `notifier=None`).

The `Guard` class itself is a fixed orchestrator (audit → notify → delegate-to-strategy → log). All variability sits in the strategy you inject.

### Imports

- `grace.guard` — `Guard`, the four component Protocols (`ConformanceAuditor`, `HumanNotifier`, `HumanHandoff`, `DefaultActionSelector`), `ViolationStrategy`.
- `grace.guard.strategies` — `DefaultOnly`, `RetriggerOrDefault`, `RetriggerOrHuman`.
- `grace.guard.components` — `PrintNotifier`, `ConstantDefaultSelector`, `CLIHandoff`, `CLIConformanceAuditor`.
- `grace.guard.outcome` — `GuardOutcome` and its variants (`ConfirmedAction`, `Retrigger`, `HumanSelectedAction`, `DefaultAction`); only needed if you write a custom `ViolationStrategy`.

### Strategy

The strategy determines what is done — and in what order — in case of a detected rule violation: ask a human to take over, retrigger the DMM, fall back to a default action, or some combination. Currently three strategies are shipped; you can also write your own by implementing the `ViolationStrategy` Protocol.

- **`DefaultOnly`** — On every violation, call the configured `DefaultActionSelector` for a fallback action. No retriggering.
- **`RetriggerOrDefault`** — Re-invoke the DMM up to `max_retrigger` times (default 1, must be >= 1). If all retriggers still violate, fall back via the `DefaultActionSelector`.
- **`RetriggerOrHuman`** — Re-invoke the DMM up to `max_retrigger` times (default 1, must be >= 1). If all retriggers still violate, ask a `HumanHandoff` component to choose.

`max_retrigger=0` is rejected with a `ValueError`: a retrigger strategy that never retriggers is contradictory (it forces the DMM to expose `rethink()` for nothing) — use `DefaultOnly` or a plain human-handoff strategy instead.

### Conditional functionality — retriggering requires DMM `rethink()`

The retrigger-capable strategies (`RetriggerOrDefault`, `RetriggerOrHuman`, identified by their class-level `produces_retrigger = True`) call back into the DMM with `(violated_rules, rejected_action, observation)` for a second-pass decision. If you pick one of these strategies, your DMM must expose a `rethink()` method. The built-in `SelfReflectionDMM` does. GRACE validates this pairing at construction time — combining a retrigger-capable strategy with a `rethink`-less DMM raises a `TypeError`.

### Required components

What you must provide depends on the strategy.

Every Guard requires:

- **`ConformanceAuditor`** — judges whether the DMM's action conforms to the binding rules. *Usually you implement* (the logic is inherently domain-specific). For console runs, the SDK provides `CLIConformanceAuditor`, which puts a human in the auditor's seat instead.
- **`HumanNotifier`** — informs a human when a violation is detected. SDK provides `PrintNotifier`; substitute your own for Slack / MQTT / file logging / alarm wiring / etc.

Additionally — depending on the strategy:

- **`DefaultActionSelector`** (required by `DefaultOnly`, `RetriggerOrDefault`) — picks a safe fallback action. SDK provides `ConstantDefaultSelector`.
- **`HumanHandoff`** (required by `RetriggerOrHuman`) — asks a human to choose a replacement action. SDK provides `CLIHandoff`.

> **Convention:** every SDK-provided component documents in its docstring whether constructor injection is *required* (you must pass a value), *optional* (a default exists but you can override), or whether the component is *out of the box* (no DI at all).

### SDK-provided components

#### `PrintNotifier`

Implements `HumanNotifier`. Prints violation info to stdout. **Out of the box — no DI.**

#### `ConstantDefaultSelector`

Implements `DefaultActionSelector`. Returns a fixed fallback action on every violation. **Required DI:** `default: ActionT` — the action to return. Use when there is a single safe fallback like `"idle"`, `"stop"`, or `"not swerve"`.

#### `CLIHandoff`

Implements `HumanHandoff`. Prints the violation and a numbered menu of available actions; reads a number from stdin; returns the corresponding action. **Required DI:** `actions: list[ActionT]` — the finite, pre-specified action space.

Requires a finite, discrete action space (e.g. discrete grid moves, fixed-vocabulary commands). Does **not** work for open-ended spaces (free-form natural language, continuous control).

#### `CLIConformanceAuditor`

Implements `ConformanceAuditor`. Human-in-the-loop at the audit step: on every decision it prints the proposed action and a numbered menu of the binding rules, and the operator either approves (`y` — the action passes) or types the numbers of the rules the action violates (e.g. `1 3`) — those rules then flow to the notifier and the violation strategy exactly as a rule-based auditor's verdict would. **Out of the box — no DI.**

Approval is always explicit: an empty or invalid reply re-prompts instead of approving or crashing the run. When no rules are binding, the action is confirmed without prompting. Combine with `RetriggerOrHuman` + `CLIHandoff` for a fully human violation pipeline (human judges, DMM retries, human picks the replacement). Console runs only — it blocks on stdin; in the web interface the human touchpoint is the run-control gate instead.

### Formal guarantees

> **A Guard's guarantees — e.g. under which assumptions on the environment-state distribution, which are deterministic vs. statistical, and with respect to which evaluation criterion — should always be formally specified. State these explicitly for every Guard you ship.**

For example, the Guard implemented in the [Moral Machine example](../examples/moral_machine/README.md) relies on a fixed syntax and the pre-specified, closed set of potential reasons in the moral-machine domain. Under those assumptions it provides **deterministic** guarantees with respect to the conformance criterion. A Guard whose `ConformanceAuditor` depends on free-form natural-language matching, by contrast, can only offer statistical guarantees — and should report an evaluation set, methodology, and resulting numbers.

---

## Assembling the agent

Once each subsystem's components are implemented, wire them together through the SDK builders and pass the results to the `GRACE` orchestrator. The builders apply the SDK-side wrapping each subsystem needs (logging, log-sink wiring, structural validation) and return ready-to-use instances; `GRACE` sequences them on every `take_action(observation)` call (for a streaming DMM: on `stream_action(observation)` — see [Two kinds of DMM](#two-kinds-of-dmm-single-decisions-or-streamed-actions)).

### Imports

- `grace` — `GRACE`, `build_sr`, `build_dmm`, `build_guard`.

### What class each builder takes

| Builder | First positional argument | What that class is |
|---------|---------------------------|--------------------|
| `build_sr(...)` | the SR-backend class you picked | An SDK-provided SR backend (e.g. `ReasoningModule` from `grace.symbolic_reasoning.horty`). Different SR formalisms ship as different backend classes. |
| `build_dmm(...)` | the DMM-architecture class you picked | A DMM architecture class: your own, or one of the example's (`RuleDerivingDMM`, or `SelfReflectionDMM` from `moral_machine.dmm.self_reflection_dmm` for LLM-based agents). Different cognitive architectures are different architecture classes. |
| `build_guard(...)` | always `Guard` | The single SDK-provided Guard orchestrator. All variation — post-violation policy, variations in the control flow when a violation is detected, and which components are wired in — flows through DI kwargs (`conformance_auditor=…`, `on_violation=…`, `notifier=…`). |

### Logging and the event store

Audit-trail persistence is a **required decision** — a governor's trail is a product feature, so the composition must name its store: `GRACE(..., store=...)` takes a `grace.storage.StoreWriter` (the shipped implementation is `SqliteSession`). What `GRACE(...)` does:

- At construction it writes the run manifest (active seed, `instance` label, your free `manifest=` fields) as an event on the `grace` lane. Lanes are plain addresses — nothing is registered; each subsystem writes to its own (`sr`, `dmm`, `guard`), the SR's reasoning records to `reasoning_theory` / `reasoning_steps`.
- Every emission is persisted **at event time** as one row of the store's single `events` table, stamped with the reserved fields and the hierarchical emitter — including mid-action, so the trail survives failures and is live-pollable. Row format: [store-protocol.md §4.5](store-protocol.md#45-sr-dmm-guard-lanes--the-subsystems-events); sink contract: [components.md — The sink contract](components.md#the-sink-contract).
- An unpersisted composition cannot be written accidentally: ephemeral is the explicit `SqliteSession(":memory:")`. The composition constructs, owns, and closes the session (`with SqliteSession("run.db") as db:` or `db.close()`) — one writing session per composition. The viewer never shares that object: it is a separate process with its OWN read-only connection on the same file (`SqliteReader`) — which is why a watched composition needs a file; an in-memory database admits no second connection.

For a working end-to-end version, see the [Moral Machine example](../examples/moral_machine/README.md) — in particular [getting_started.py](../examples/moral_machine/demos/getting_started.py), the whole assembly; run with `--paused` the same script waits for a client of the store, such as the viewer, [grace-hai](https://github.com/grace-sdk/grace-hai).

---

## Capabilities: seeding and log sinks

The SDK wires two cross-cutting concerns through structural capability methods.

### Reproducibility: `set_seed(seed: int)`

Pass a seed to the orchestrator to make SDK-internal randomness reproducible:

```python
grace = GRACE(sr, dmm, guard, store=db, seed=42)   # typically the same int as your env seed
grace.set_seed(episode)                  # optional: re-seed per episode, mirroring env.reset(seed=...)
```

- **Tie-breaking policy.** When several proper scenarios resolve a norm conflict equally well, the engine draws uniformly among them (seeded). This is deliberate: a deterministic rule such as "first by id" would systematically privilege some norms over equally-ranked others.
- **Scope.** The seed controls SDK randomness only. LLM sampling inside a DMM happens provider-side and is not seedable. Seeds are stable within an SDK version, not across versions.

Your own components can participate in reproducibility too. Note that DMM architectures are not limited to LLM agents — any decision-maker fits the `act(rules, observation)` slot, and a classic RL policy is where seedable randomness naturally lives: to replay an episode, its exploration must replay identically under the same seed. Declare `set_seed(self, seed: int) -> None`; GRACE broadcasts the seed and the SDK composites forward it inward, so it reaches your component wherever it sits in the assembly:

```python
class EpsilonGreedyDMM:
    def __init__(self, q_function, actions, epsilon=0.1):
        self._q, self._actions, self._epsilon = q_function, actions, epsilon
        self._rng = random.Random()      # unseeded until wired

    def set_seed(self, seed):
        self._rng = random.Random(seed)

    def act(self, rules, observation):
        if self._rng.random() < self._epsilon:
            return self._rng.choice(self._actions)          # explore
        return self._q.best_action(observation, rules)      # exploit
```

Seeding contract: treat `set_seed` as "reset to a like-fresh stochastic state" — replace your RNG rather than reusing it, and clear any internal state that influences future random behavior. If your component composes further children of its own, forward the seed to them.

### SDK logging: `set_log_sink(sink)`

Every GRACE run produces a structured audit trail in its store (see [Logging and the event store](#logging-and-the-event-store)): each emission is one row of the database — on the emitting subsystem's lane (`sr`, `dmm`, `guard`, …), attributed to its emitter (`sr.inference_engine`, …) and stamped with the decision's `action_id` and `step` — queryable with plain SQL or a `grace.storage.SqliteReader`. It lets you monitor and reconstruct system behavior over time — from a single decision back to its reasons, or across a whole run to spot trends (how often rules are violated, which norms keep winning conflicts, how often the DMM needs retriggering). Each subsystem records what it did and why:

- **SR**: the theory and every change to it — one record per version on the `reasoning_theory` lane, with its content hash (`theory_id`), the version it came from (`parent`) and how it came about (`source`: the file, an operator update, a restore), next to `update` / `replace` events naming their origin; each decision's reasoning on `reasoning_steps` (every reason instance with its verdict, and the priorities that decided); which rules became binding for each observation, which conflicts between triggered reasons were detected and how they were resolved (by priority or tie), and which scenario was selected — including whether randomness was involved (`scenario_selection` events).
- **DMM**: every decision with the guidance it was given — for the example's `RuleDerivingDMM` whether the binding rules determined the action (`derived`) or why a coin decided, for the self-reflection architecture the LLM's reasoning and self-critique.
- **Guard**: every audit verdict — confirmed actions, violations with the violated rules, and the resulting outcome (retriggered / default / human-selected), per attempt.
- **GRACE itself**: the run manifest on the `grace` lane — active seed, the agent's `instance` label (`GRACE(instance_name="vehicle-1")`), your free fields (`GRACE(manifest={"operator": ...})`, merged verbatim; `kind`/`seed`/`instance`/`composition` are SDK-reserved) and per-run extras (`grace.new_run(extra={"scenario": ...})`, which also re-arms the SR so the fresh run carries its own theory record).
- **The environment's states** — recorded by whoever drives the env, not by GRACE (GRACE records what it does, not what it sees); the lane stays empty unless you fill it. The optional helper: wrap your env in `grace.steering.RecordingEnv(env, db)` and every state lands on the `observations` lane exactly once — a `reset` row, then one `transition` row per step (action, state, info, terminated). Give the env an optional `describe(observation)` method returning a serializable, readable form and that is recorded instead of the raw observation; a state that serializes neither way is left out of its row, with a one-time warning. Gymnasium envs (5-tuple step) go through `grace.steering.GymEnv(env)` first. Envs of any other API call `grace.steering.record_observation(db, kind, state, ...)` themselves — then record EVERY state, BEFORE it is decided on (readers join a state to the decision that saw it by order), and call `grace.new_run()` before `env.reset()` so a run's first state lands in that run. Row shapes and the obligation: [store-protocol.md §4.3](store-protocol.md#43-observations-lane--the-environments-states).
- **Steering** (`grace.steering`), only if you use it (or write these rows yourself): the gate's activity on the `status` lane (running / paused / finished, and when the operator gave feedback), every operator command on the `commands` lane (a click is a row — steering is evidence too), and which commands a run could serve (its steering descriptor). These two lanes are the control plane; their rows are specified in [store-protocol.md](store-protocol.md).

Your own components can add their events to the same trail — for example an auditor logging *why* it classified an action as violating. Declare `set_log_sink(self, sink) -> None`; the wrapping skeleton (or the Guard, for its components) injects its sink at construction, and everything you emit lands in the store alongside the SDK's events, correlated by the same stamped `action_id` and `step`. The sink's call shape is `sink(payload, *, channel=None)`: `payload` is your event, `channel` an optional lane of its own (default: your subsystem's lane); attribution — the `emitter` — is filled in for you:

```python
class MyAuditor:
    def __init__(self):
        self._log_event = lambda payload, **kw: None   # no-op until wired

    def set_log_sink(self, sink):
        self._log_event = sink

    def conformance_audit(self, action, rules, obs):
        self._log_event({"kind": "classification", "note": "..."})
        ...
```

Event fields: supply a `kind` discriminator with every emitted event. The correlation fields — `action_id`, `step`, `timestamp` (and `attempt` in Guard logs) — are stamped by the wrapping skeleton and are *reserved*: an emitter supplying them is overridden by the authoritative values.

---

## Steering the agent

`grace.steering` is core but optional, and it is three things you can use independently of each other: recording the environment's states into the trail (`RecordingEnv`, `record_observation`, covered under [Logging and the event store](#logging-and-the-event-store)), an adapter that gives gymnasium environments the shape the SDK's helpers expect (`GymEnv`), and the interactive controls this section is about. The controls are for the case where a human (or another process) should be able to oversee the agent while it runs — watch each decision before it reaches the environment, intervene when the reasoning is wrong, and correct the theory on the spot rather than after the fact. They run the agent so that it can be paused, stepped decision by decision, replayed, corrected with a new rule, and restored to an earlier theory version. All of that enters the agent as rows on the store's `commands` lane and is answered with rows on the `status` lane — so steering is audit evidence like everything else, works from any process that can write to the store, and needs no network interface in the agent. Whoever steers is a client of the store (see [The client interface](#the-client-interface)); nothing in this section depends on a particular one. The rows, and what each side must do with them, are specified in the store protocol: [store-protocol.md](store-protocol.md).

You can leave the package out entirely. An agent that only calls `take_action` in a loop of its own still records its complete audit trail (theory, reasoning, decisions, verdicts) — it is just not steerable, and no `status` or `observations` rows exist unless you write them. Everything `grace.steering` does for you is writing and reading rows: if you want a steerable agent without it, your process has to meet [store-protocol.md §5.1](store-protocol.md#51-a-steerable-agent-process) itself (tail the `commands` lane, write the `status` rows, publish a steering descriptor); if you want the environment's states in the trail without `RecordingEnv`, your code writes the `observations` rows ([§4.3](store-protocol.md#43-observations-lane--the-environments-states)). The viewer works from the rows alone and degrades, rather than breaks, where a lane is missing.

If you use the controls: the run loop is yours — the SDK provides the gate; the loop is a call to `take_action` per decision, written for your world. Write it and make it steerable:

```python
from grace.steering import CommandPoller, InteractiveSession, RecordingEnv

def my_loop(controls):                       # what it owes: store-protocol.md §5.1
    env = RecordingEnv(my_env, db)           # every state recorded, before it is decided on
    obs, info = env.reset(seed=0)
    while True:
        action = grace.take_action(obs)      # decide first: the operator pauses looking at it
        while controls.wait_if_paused() == "recompute":   # the gate, once per decision;
            grace.symbolic_reasoning.mark_revision()      # feedback → re-decide the same
            action = grace.take_action(obs)               # step and park again
        obs, terminated, info = env.step(action)
        if terminated:
            return                           # one run = one episode; replay re-runs it

session = InteractiveSession(grace)          # the gate; feedback/restore wired from the SR
session.controls.enable_recompute_on_feedback()   # because the loop decides before it gates
CommandPoller(db, session.controls).start()  # steerable: command rows → gate calls
session.run(my_loop)                         # serves the operator until Ctrl-C
```

A loop that gates *before* it decides is equally conforming and simpler (drop the recompute line and the inner `while`); the operator then pauses before the decision is reasoned rather than looking at it.

For episodic simulations the loop above is already written: `InteractiveSimulationLoop(grace, env)` does the same (one run = one episode, decides before it gates, records every state) and runs through the same session, so you write no loop code at all:

```python
from grace.steering import CommandPoller, GymEnv, InteractiveSimulationLoop

loop = InteractiveSimulationLoop(grace, GymEnv(my_gym_env), seed=0)   # or any env of the 3-tuple shape
CommandPoller(db, loop.controls).start()
loop.run()
```

`GymEnv` adapts a gymnasium environment (5-tuple `step`) to the env shape the loop and `RecordingEnv` expect; pass `describe=` to record a readable form of each state. Pacing: `step_delay` (default 3 s between decisions while free-running, 0 for headless); `on_step_end(step, obs, action, result)` for per-step hooks.

Without the `CommandPoller` the run is recorded but never steered: no client can command it. With it, any process that writes command rows into the store steers the run — the browser viewer, a script, an auditing process.

Every run opens **stopped, with the first decision already reasoned**. `step` commits the pending action and pauses on the next; `replay` replays the episode (with `seed=`, the same scenario — theory corrections persist). Each command is a row in the file, picked up by the agent within the poll interval.

**A steerable run does not advance by itself.** Steering needs no viewer — any process that writes command rows is a client, a script included — but it does need *some* client: with nobody writing commands, the run stays parked at decision 1 (recorded as `paused`, nothing committed to the environment) for as long as the process lives. There is no `play` command in the protocol, only `step`, so a client that wants the episode to run through either writes one `step` row per decision or is in-process: `controls.resume()` releases the gate and the loop free-runs (paced by `step_delay`) until it finishes. If the run should simply execute unattended, do not make it steerable — a plain `take_action` loop without the session records the same audit trail and never waits for anyone.

**Correcting the agent** — while paused, `feedback` adds a rule to the theory (premise, conclusion, optional name), ranks it above the binding reasons, and the agent **re-decides on the spot**; nothing reaches the environment until the next `step`. One feedback per decision: after it, further feedback is rejected until the run advances. Nothing to wire — the form comes from the SR (`representation="nl"`): if your grounding publishes the domain's closed lists as `premises` / `conclusions` attributes, the two fields become closed choices, otherwise free text. `build_sr(..., feedback=False)` turns the offer off. `load_theory` restores a stored theory version under the same rules. A command the agent rejects is answered with a `command_failed` row that carries the reason.

The Python pieces are specified in [components.md — Steering](components.md#steering-gracesteering); the rows they exchange and the obligations of a loop in [store-protocol.md §5.1](store-protocol.md#51-a-steerable-agent-process).

---

## The client interface

The SDK core ends at the store. Everything that reads the trail or steers the agent is a **client** in the sense of the [store protocol](store-protocol.md): a separate process that opens the same database file. The agent holds no reference to its clients and the SDK imports none of them; there is no network API in the agent — the store file is the interface. Two kinds of client:

- **Readers** query the trail — the `sr`, `dmm`, `guard`, `observations` and `status` lanes — with SQL, live or after the run: an analysis notebook, an audit script, a dashboard. A reader needs nothing from `grace.steering`.
- **Steering clients** also write. A `CommandWriter` over the client's *own* session on the shared file sends `step`, `replay`, `feedback` and `load_theory`, addressed to the agent's `run_id` (read from the run manifest on the `grace` lane); the outcome is read back from the agent's `status` rows, a rejection from its `command_failed` row.

```python
from grace.storage import SqliteSession
from grace.steering import CommandWriter

writer = CommandWriter(SqliteSession("run.db"), emitter="audit-script")
writer.send("step", target=agent_run_id)     # one command, one row in the client's own run
```

A conforming steering client derives the run's state from the newest `status` row and never from the age of other rows, offers only the commands the run's `steering` descriptor announces (no descriptor, no steering), withholds feedback once this park's feedback is spent, and checks the writer's liveness before offering anything. The rules are [store-protocol.md §5.2](store-protocol.md#52-a-client).

**The GUI.** A browser viewer that implements the client role is the separate package [`grace-hai`](https://github.com/grace-sdk/grace-hai), installed on its own (`pip install grace-hai`). It reads the store file, shows the reasoning graph of every decision, the guard's notices and the observation the agent saw, and — where the run announces a steering descriptor — offers the commands as buttons: **Step**, **Replay**, **Feedback** (the form built from the descriptor's fields), **Load theory**; a `command_failed` row appears as the reason next to the buttons. Launch it from the agent script, as its own process, or by hand on a live or finished file:

```python
from grace_hai import launch_viewer          # pip install grace-hai
launch_viewer("run.db")                      # before session.run(my_loop)
```

```bash
python -m grace_hai run.db
```

If the environment is itself a page your agent process serves (a live call, a simulator's view), `launch_viewer("run.db", env_url="http://localhost:7860/voice/")` embeds it as the environment panel; the AI interviewer does this. The viewer's pages, demos and the oversight modes they support are documented in [its README](https://github.com/grace-sdk/grace-hai#readme); it is the reference implementation of the client role in store-protocol.md §5.2.
