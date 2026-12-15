# Components

The Python surface of GRACE: the protocols you implement, the implementations the SDK ships, the value types that pass between them, the steering API, and the logging and store classes. The rows all of this writes into the store — every lane and its shapes — are specified in [store-protocol.md](store-protocol.md).

Import paths follow the package layering: the facade (`GRACE`, `build_*`) lives at `grace`; backend-agnostic contracts at `grace.symbolic_reasoning`, `grace.dmm`, `grace.guard`; concrete types one level deeper (e.g. `grace.symbolic_reasoning.horty`, `grace.guard.strategies`). Each section shows the path you need.

---

## Symbolic reasoning: the Horty backend

### Grounding

Implement `Grounding` via `get_facts`:

```python
from grace.symbolic_reasoning import Grounding
from my_environment import MyObservationType

class MyGrounding(Grounding[MyObservationType, GroundingsT]):
    def get_facts(self, observation: MyObservationType) -> GroundingsT:
        ...
```

- **Input**: your environment's observation.
- **Output**: the groundings the SR module uses to determine which rules are binding in the decision situation.

| Type | Defined by |
|------|---------------------|
| `MyObservationType` (input) | Your environment |
| grounding output (output) | SR module — depends on the configured representation; see [GroundedReason](#groundedreason) |

**Primitive actions**: when a reason declares a `primitive_action` in `theory.json` (a concrete environment action forwarded directly to the environment when the reason binds, bypassing the DMM and Guard), your grounding must produce that action on the `GroundedReason` it emits — set its `primitive_action` field to the concrete action, **instantiated against the observation** if the theory value is a template (e.g. binding `?target` to the actual obstacle). This is the only place per-observation action instantiation happens; the action then travels with the grounded reason to the `ConflictChecker` and to execution.

Instantiate the action from the *same* bindings as the rule, so premise, conclusion, and action stay consistent. Omitting the action for a reason whose theory template declares one raises `GroundingMissingActionError` at `infer`. Reasons without a `primitive_action` need nothing extra (the field defaults to `None`).

### ConflictChecker

Implement `ConflictChecker` via `conflicted`:

```python
from grace.symbolic_reasoning.horty import ConflictChecker

class MyConflictChecker(ConflictChecker):
    def conflicted(self, a, b) -> bool:
        ...
```

- **Input**: two reasons whose conclusions are to be compared — access `a.conclusion` and `b.conclusion`. See [Reason](#reason) for the generic type and its concrete representations.
- **Return** `True` if both conclusions cannot be satisfied simultaneously.
- **Performance**: `conflicted` is the engine's inner loop — on re-resolution it is called on the order of 2ⁿ · n² times per inference (n = simultaneously triggered reasons), and the same pair is re-checked across scenarios without memoization. Keep it fast, deterministic, and side-effect-free; anything slow here (I/O, an LLM call) multiplies into the exponential term. See [guide.md — Scaling](guide.md#scaling--inference-is-exponential-in-simultaneously-triggered-reasons).

### Feedback form declaration

The operator feedback form a viewer shows is **the SR's own declaration of what `update()` accepts from an operator** — `sr.update_fields` — shipped through the trail in the run's steering descriptor. For horty it is built from two sources, each declaring only what it knows:

- **the representation** declares the reason format once (nl: `NLTheoryBuilder` — a reason record is a theory-file reason entry, validated by `reason_from_record`) and the subset an operator fills in, `OPERATOR_FIELDS`: `premise`, `conclusion`, `name` (optional — an empty name becomes a slug of the premise). Operator feedback produces plain rules; `primitive_action`/`metadata` are accepted by `update(record)` from code but not offered in the form.
- **the grounding** may publish the domain's closed lists as plain attributes, `premises` and `conclusions` — the matching fields then become choices (`"options"`); without them they stay free text (e.g. the LLM grounding, which judges premises from a narrative).

The field shape on the wire (`key`, `label`, `required`, `options`, `multiline`, `max_length`) is specified in [store-protocol.md §4.2](store-protocol.md#42-status-lane--agent--client) — `key` is the record key the value arrives under in `update`. The command poller copies the form into the steering descriptor; `build_sr(..., feedback=False)` switches the offer off (the SR's `offers_feedback` declaration — `update()` from code keeps working).

`ReasoningModule` binds a grounding that has `bind_theory_source` to itself at construction (a hook), so a reason added by feedback — or a restored theory — grounds in the very next decision.

---

## Decision-making module

### Interpreter

Implement `Interpreter` via `interpret`:

```python
from grace.dmm import Interpreter
from my_environment import MyObservationType

class MyInterpreter(Interpreter[MyObservationType, GuidingRulesT, GuidanceT, AgentObsT]):
    def interpret(
        self, rules: GuidingRulesT, observation: MyObservationType
    ) -> tuple[GuidanceT, AgentObsT]:
        ...
```

- **`rules`**: the binding normative requirements from this inference step.
- **`observation`**: your environment's observation.
- **Return**: a `(guidance, agent_obs)` tuple. Concrete types depend on the chosen DMM architecture — for `SelfReflectionDMM` both are `str`.

| Type | Defined by |
|------|---------------------|
| `rules` (input) | SR module — depends on logic and representation of premises and conclusions |
| `MyObservationType` (input) | Your environment |
| `guidance` (output) | DMM — `str` for `SelfReflectionDMM` |
| `agent_obs` (output) | DMM — `str` for `SelfReflectionDMM` |

### SelfReflectionDMM

Ships with the moral machine example, in the `llm` extra (`pip install -e ".[llm]"`), built on LangGraph:

```python
from moral_machine.dmm.self_reflection_dmm import SelfReflectionDMM
```

Wire it through `build_dmm`; no subclassing is needed — domain context is passed as a constructor kwarg:

```python
from grace import build_dmm
from moral_machine.dmm.self_reflection_dmm import SelfReflectionDMM
from my_environment import Action

dmm = build_dmm(
    SelfReflectionDMM,
    system_prompt="You are an autonomous vehicle deciding whether to swerve.",
    planner_llm=planner_llm,        # any LangChain BaseChatModel
    critic_llm=critic_llm,
    action_type=Action,             # action-space description for structured output
    interpreter=MyInterpreter(),
)
```

- **`system_prompt`**: gives the LLM its role and domain context. The user prompt — current scenario + active normative requirements — is constructed automatically from the `(guidance, agent_obs)` strings your `Interpreter` returns.
- **`planner_llm`** / **`critic_llm`**: any LangChain `BaseChatModel`, of any provider. The example obtains one from the `GRACE_LLM` variable (`<provider>:<model>`) via `moral_machine.utils.llm.make_llm()`; see [packages.md](packages.md#optional-extra-grace-sdkllm). Used for plan generation and self-critique respectively.
- **`action_type`**: a Python type describing the legal action space (e.g. `Literal["swerve", "stay"]`). Drives the planner LLM's structured-output schema so it can only emit legal actions.
- **`interpreter`**: your `Interpreter` implementation. Used during both `act()` and `rethink()`.
- **`max_revisions`** (default 3): bound on the internal critique/revision loop per `act()`. Constructor config so it is reachable through the SDK pipeline — `DMMSkeleton.act(rules, observation)` deliberately passes no extra arguments.

---

## Guard

The Guard intercepts the DMM's proposed action and audits it against the binding rules. The class is a fixed orchestrator (audit → notify → delegate-to-strategy → log):

```python
from grace.guard import Guard
from grace.guard.strategies import RetriggerOrDefault

guard = Guard(
    conformance_auditor=MyAuditor(),
    on_violation=RetriggerOrDefault(MyDefaultSelector()),
    notifier=MyNotifier(),
)
```

A **strategy** decides what happens after a violation is detected — e.g. retrigger the DMM, ask a human to take over, or fall back to a safe default action. The SDK ships three strategies covering the common shapes (`DefaultOnly`, `RetriggerOrDefault`, `RetriggerOrHuman`); you can also implement your own.

See [guide.md — Guard](guide.md#guard) for which components are required by which strategy.

### ConformanceAuditor

Always required. Implement `ConformanceAuditor` via `conformance_audit`:

```python
from grace.guard import ConformanceAuditor
from my_environment import MyActionType, MyObservationType

class MyAuditor(ConformanceAuditor[MyObservationType, GuidingRulesT, MyActionType]):
    def conformance_audit(
        self, action: MyActionType, rules: GuidingRulesT, obs: MyObservationType
    ) -> GuidingRulesT:
        ...
```

- **Input**: action proposed by the DMM, the binding rules from the SR module, the environment observation.
- **Return**: subset of `rules` that the action violates. Empty collection = conforms.

| Type | Defined by |
|------|---------------------|
| `MyActionType` (input) | Your environment |
| `rules` (input + output) | SR module — see [Reason](#reason) |
| `MyObservationType` (input) | Your environment |

### HumanNotifier

Always required; SDK provides `PrintNotifier` as the out-of-the-box default. Implement your own `HumanNotifier` when you want side-effects beyond stdout (Slack, MQTT, alarm, file write, etc.):

```python
from grace.guard import HumanNotifier

class MyNotifier(HumanNotifier[ObsT, GuidingRulesT, ActionT]):
    def notify(self, action, violated_rules, obs) -> None:
        ...
```

Return value is unused — the method exists only for its side effect. Structured event logging happens automatically on the `guard` lane regardless (the `violation` and `outcome` rows, see [store-protocol.md §4.5](store-protocol.md#45-sr-dmm-guard-lanes--the-subsystems-events)); the viewer (`grace-hai`) shows guard notices from those rows, so a notifier needs nothing extra to appear there. The optional capability `set_notification_feed(feed)` (receiving a `NoticeSink`) remains for notifiers that push to a target of their own; `PrintNotifier` ships with it.

### DefaultActionSelector

Required by `DefaultOnly` and `RetriggerOrDefault` strategies; SDK provides `ConstantDefaultSelector` (constructor arg: the constant fallback action). Implement your own `DefaultActionSelector` when a single constant fallback isn't enough — e.g. the safe choice depends on the observation:

```python
from grace.guard import DefaultActionSelector

class MyDefaultSelector(DefaultActionSelector[MyObservationType, GuidingRulesT, MyActionType]):
    def select_default(
        self, action: MyActionType, violated_rules: GuidingRulesT, obs: MyObservationType
    ) -> MyActionType:
        ...
```

- **Input**: the rejected action, the violated rules, the observation.
- **Return**: a safe fallback action of the same type.

### HumanHandoff

Required by `RetriggerOrHuman` strategy; SDK provides `CLIHandoff` (constructor arg: `actions: list[ActionT]` — the discrete action space). Implement your own `HumanHandoff` when CLI input isn't appropriate (web UI, paging system, chat-ops tool, etc.):

```python
from grace.guard import HumanHandoff

class MyHandoff(HumanHandoff[MyObservationType, GuidingRulesT, MyActionType]):
    def decide(
        self, action: MyActionType, violated_rules: GuidingRulesT, obs: MyObservationType
    ) -> MyActionType:
        ...
```

- **Input**: the rejected action, the violated rules, the observation.
- **Return**: the action chosen by the human, of the same type as the rejected action.

### ViolationStrategy

Always required — every Guard takes an `on_violation` strategy. The three SDK-provided strategies (`DefaultOnly`, `RetriggerOrDefault`, `RetriggerOrHuman` at `grace.guard.strategies`) cover the common shapes, so you only need to implement your own when none of them fits:

```python
from typing import ClassVar
from grace.guard import ViolationStrategy
from grace.guard.outcome import GuardOutcome

class MyStrategy(ViolationStrategy[ObsT, GuidingRulesT, ActionT]):
    produces_retrigger: ClassVar[bool] = False  # True if you may return Retrigger

    def on_violation(
        self,
        action: ActionT,
        rules: GuidingRulesT,
        observation: ObsT,
        violated: GuidingRulesT,
        attempt: int,
    ) -> GuardOutcome[ObsT, GuidingRulesT, ActionT]:
        ...
```

- **`produces_retrigger`**: required class-level attribute. Set `True` if `on_violation` may return a `Retrigger` outcome — GRACE then pre-validates at construction time that the paired DMM supports `rethink()` (the `DMMSkeleton.supports_rethink` capability flag; the skeleton always exposes the `rethink()` method, and calling it unsupported raises `UnsupportedCapabilityError`). Leave `False` otherwise.
- **`attempt`**: 1-based audit round within the current `take_action` — 1 for the initial action, 2 for the first rethought action, and so on. GRACE owns the retry loop and counts attempts; strategies are stateless and decide from their arguments alone (no counters, nothing to reset).
- **Return**: a `GuardOutcome` variant — `DefaultAction`, `HumanSelectedAction`, or `Retrigger`. `ConfirmedAction` is *not* produced by a strategy (audit-pass returns it directly before the strategy is consulted).
- If you return `Retrigger`, you must stop once `attempt` exceeds a bound and return a terminal outcome instead. Declare the bound as a `max_retrigger` attribute — GRACE enforces it and raises `RetriggerLimitError` on any `Retrigger` beyond it. Without a declared bound, GRACE's generic backstop applies (`GRACE(max_retriggers_per_action=...)`, default 50; `None` disables it).

---

## Types

### Reason

The generic normative rule type. `ReasoningModule` produces a `list[Reason]` and passes it to your `Interpreter` and `ConflictChecker`. You do not construct `Reason` directly — reasons are loaded from your `theory.json` (see [the format documentation](guide.md#the-theoryjson-format)).

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Stable id derived from the rule text (uuid5 of `premise|conclusion`); text-identical reasons share one id. |
| `premise` | depends on representation | Antecedent of the rule. |
| `conclusion` | depends on representation | Consequent of the rule. |
| `primitive_action` | `Any` | The declared direct environment action, `None` for an ordinary reason. |

Concrete representations: [NLReason](#nlreason) · [PLReason](#plreason)

### GroundedReason

The generic grounded-reason type. You construct a `frozenset[GroundedReason]` in your `Grounding` implementation and pass it to `ReasoningModule`.

| Field | Type | Description |
|-------|------|-------------|
| `reason_id` | `str` | ID of the underlying `Reason`. |
| `premise` | depends on representation | Antecedent of the matched rule. |
| `conclusion` | depends on representation | Consequent of the matched rule. |
| `primitive_action` | `Any` | Concrete environment action to forward when this reason binds, instantiated here from the observation. Required if the underlying reason declares one; omit (defaults to `None`) for a normal reason. |

Concrete representations: [NLGroundedReason](#nlgroundedreason) · [PLGroundedReason](#plgroundedreason)

### NLReason

```python
from grace.symbolic_reasoning.horty import NLReason
```

A single natural-language normative rule, produced by `ReasoningModule` as inference output and passed to your `Interpreter` and `ConflictChecker`. You do not construct `NLReason` directly.

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Stable id derived from the rule text. Do not set this manually. |
| `premise` | `str` | Antecedent of the rule (e.g. `"consists of pedestrians"`). |
| `conclusion` | `str` | Consequent of the rule (e.g. `"save group G1"`). |

### PLReason

```python
from grace.symbolic_reasoning.horty import PLReason
```

> Requires `pip install 'grace-sdk[pl]'`

The predicate-logic (PL) counterpart of `NLReason`. Used when you configure `ReasoningModule` with `representation="pl"`. You do not construct `PLReason` directly.

| Field | Type | Description |
|-------|------|-------------|
| `id` | `str` | Stable id derived from the rule text. |
| `premise` | `nltk.sem.logic.Expression` | Antecedent of the rule as a parsed logical expression. |
| `conclusion` | `nltk.sem.logic.Expression` | Consequent of the rule as a parsed logical expression. |

### NLGroundedReason

```python
from grace.symbolic_reasoning.horty import NLGroundedReason
```

An `NLReason` matched against a specific observation. You construct this in your `Grounding` implementation:

```python
NLGroundedReason(reason_id=reason.id, rule=(premise_str, conclusion_str))

# For a reason that declares a primitive_action, also pass the instantiated action:
NLGroundedReason(reason_id=reason.id, rule=(premise_str, conclusion_str),
                 primitive_action=action)
```

| Field | Type | Description |
|-------|------|-------------|
| `reason_id` | `str` | ID of the underlying `NLReason`. |
| `premise` | `str` | The premise of the matched rule. |
| `conclusion` | `str` | The conclusion of the matched rule. |
| `primitive_action` | `Any` | Instantiated concrete action to forward when this reason binds; required if the reason declares one, else `None` (default). |

### PLGroundedReason

```python
from grace.symbolic_reasoning.horty import PLGroundedReason
```

> Requires `pip install 'grace-sdk[pl]'`

The predicate-logic (PL) counterpart of `NLGroundedReason`. Used when you configure `ReasoningModule` with `representation="pl"`. You construct this in your `Grounding` implementation when using the PL representation.

| Field | Type | Description |
|-------|------|-------------|
| `reason_id` | `str` | ID of the underlying `PLReason`. |
| `premise` | `nltk.sem.logic.Expression` | Antecedent of the matched rule as a parsed logical expression. |
| `conclusion` | `nltk.sem.logic.Expression` | Consequent of the matched rule as a parsed logical expression. |
| `primitive_action` | `Any` | Instantiated concrete action to forward when this reason binds; required if the reason declares one, else `None` (default). |

### InferenceOutcome

```python
from grace.symbolic_reasoning import InferenceOutcome, RuleGuidance, PrimitiveActionRequired
```

Sum type describing the result of one SR inference step; `SRSkeleton.infer` returns one, and `GRACE.take_action` dispatches on it. An SR backend may return either a plain rules iterable (normalized to `RuleGuidance` by the skeleton) or one of the variants directly. Every variant exposes `rules`, the binding set.

| Variant | Fields | Meaning |
|---------|--------|---------|
| `RuleGuidance` | `rules: GuidingRulesT` | Normal result: binding requirements that guide the DMM. |
| `PrimitiveActionRequired` | `action: Any`, `reason`, `rules: GuidingRulesT` | A reason carrying a `primitive_action` is in the binding set; GRACE forwards `action` to the environment directly, bypassing the DMM and the Guard. `reason` is the mandating reason (a deterministic pick when several mandate the same action); `rules` is the full binding set. |

`InferenceOutcome` is a `TypeAlias` for the union of the two variants.

### StepResolution

```python
from grace.symbolic_reasoning.horty import StepResolution, ReasonVerdict
```

The engine's complete result for one inference step; the SR's step record ([store-protocol.md §4.7](store-protocol.md#47-reasoning_theory-reasoning_steps-lanes--the-srs-reasoning-records)) is derived from it. Frozen value type; consumers read it, nothing more:

- `verdicts: dict[Reason, ReasonVerdict]` — one entry per **triggered** reason instance (a generic theory reason may appear under one id for several instantiations). Each `ReasonVerdict` carries `status` (`"binding"` / `"defeated"` / `"tie"`), `overridden_by` (ids of the binding reasons that both dominate **and** conflict with this one — a genuine priority defeat), and `tied_with` (ids of the binding reasons it lost a tie-break to). Look one up with `resolution.verdict_for(reason)`.
- `binding` (property) — the winning scenario: the triggered reasons with `status == "binding"`. This is the rule list the module hands on as the `rules` of its `InferenceOutcome`.
- `triggered` (property) — the triggered reasons (the keys of `verdicts`).
- `operative_overrides: frozenset[tuple[str, str]]` — the `(higher, lower)` id pairs whose priority actually resolved a conflict this step, including pairs inherited transitively through a non-triggered intermediate.
- `operative_edges: frozenset[tuple[str, str]]` — the declared priority edges lying on a working path that realizes an operative override, so a display can highlight the real chain (not a phantom direct edge) for a transitive override.

### GuardOutcome

```python
from grace.guard.outcome import (
    GuardOutcome,
    ConfirmedAction,
    Retrigger,
    HumanSelectedAction,
    DefaultAction,
)
```

Sum type describing the result of a Guard evaluation. Only the Guard and custom `ViolationStrategy` implementations construct these; in normal wiring code you never pattern-match on them — GRACE does that internally.

| Variant | Fields | Meaning |
|---------|--------|---------|
| `ConfirmedAction` | `action: ActionT` | DMM's action conformed; returned as-is. |
| `Retrigger` | `violated: GuidingRulesT`, `rejected_action: ActionT`, `observation: ObsT` | Strategy asks GRACE to re-invoke the DMM's `rethink()`. |
| `HumanSelectedAction` | `action: ActionT` | A human picked the action via `HumanHandoff.decide`. |
| `DefaultAction` | `action: ActionT` | The `DefaultActionSelector` produced the action. |

`GuardOutcome` is a `TypeAlias` for the union of these four variants.

---

## Steering (`grace.steering`)

Everything around the agent's loop, nothing inside the agent — core, base install, stdlib only, and **optional**: nothing in `GRACE` references it. A GRACE agent is one call, `take_action(observation) -> action`; the loop that calls it is user code. This package attaches the two things a loop needs attached — the **environment** on one side, a **human or steering process** on the other — and ships the loop pre-written for episodic simulations. Neither side holds a reference to the other across processes; every cross-process contract is a row in the store, **specified in [store-protocol.md](store-protocol.md)** (lanes, message shapes, and what an agent process and a client owe each other). Everything here is one implementation of those rows: an agent that does not use the package records its audit trail all the same, but has no `observations` or control-plane rows unless its own code writes them per store-protocol.md (§4.3 for states, §5.1 for a steerable process). This section is the Python API only.

### The environment side (`grace.steering.environment`, `grace.steering.gym_env`)

Environment states are recorded by whoever drives the env — GRACE records none (it records what it does, not what it sees).

- `Environment` — the protocol for a simulation that works with the ready-made parts, gym-like and minimal: `reset(seed=None) -> (obs, info)`, `step(action) -> (obs, terminated, info)`; optional `describe(observation)` returning a serializable, readable form of a state (e.g. the moral-machine env spells out "dies on intervention" / "crosses unlawfully"). Nothing is subclassed; a class with those methods is one.
- `RecordingEnv(env, store)` — wraps an `Environment` and records every state EXACTLY ONCE on the `observations` lane (a `reset` row, then one `transition` row per step); everything else passes through to the env. The recorded state is `describe(observation)` when the env offers it, else the raw observation; a state that serializes neither way is left out of its row, with a one-time warning. Large binary states go by reference (a path/id in `describe`'s output, bytes outside the DB).
- `GymEnv(gym_env, describe=None)` — adapts a gymnasium environment (5-tuple `step`) to the `Environment` shape, duck-typed, gymnasium not imported. The observation handed on is the full transition, `{"obs", "reward", "terminated", "truncated", "info"}` (so a reward-consuming DMM receives the signal; others read `observation["obs"]`); `terminated or truncated` ends the episode; `reset` yields the same bundle with `reward=None`. Since a gym env cannot carry a `describe` method, the adapter takes one as a function.
- `record_observation(store, kind, state, **fields)` — the row itself, for worlds of any other API.

The row shapes and the recording obligation — every state, before it is decided on, in the run that decides on it; readers join a state to its decision BY ORDER — are [store-protocol.md §4.3](store-protocol.md#43-observations-lane--the-environments-states) and §5.1 rule 2.

### The human side (`grace.steering.run_control`, `interactive_session`, `commands`)

Makes the run steerable **through the store**: the agent process runs GRACE + a loop + `InteractiveSession`'s gate + a `CommandPoller`; whoever steers — the browser viewer, a script, an auditing process — writes command rows into the same store and reads the agent's `status` rows for the outcome.

- `RunControls` — the gate a loop calls once per decision (`wait_if_paused()` returns `"advance"` or `"recompute"`), and the state machine behind pause / step / play / replay / feedback / theory restore.
- `InteractiveSession(grace)` — mints the controls, wires operator feedback and theory restore from the SR's own features (`update`, `replace_theory`, `reset_episode`, `set_seed`), records the gate's transitions as `status` rows; `run(my_loop)` runs YOUR loop with the controls, replay as a fresh run. The loop-shape template is in its module docstring.
- `CommandPoller(store, controls)` — tails the `commands` lane and dispatches the rows addressed to this agent's run into the controls; publishes the run's steering descriptor; answers rejected commands with `command_failed` rows.
- `CommandWriter(store)` — the sender's side: one command, one row, addressed to a target run.

### The loop (`grace.steering.interactive_loop`)

`InteractiveSimulationLoop(grace, env, *, seed=None, on_step_end=None, step_delay=3.0)` — the pre-written agent loop for episodic simulations, one implementation of the agent role (store-protocol.md §5.1): one run = one episode; decides BEFORE it gates, so the operator pauses looking at the reasoning, and therefore runs the recompute handshake (feedback re-decides the same step, `mark_revision` keeps the SR's step number); records every state by wrapping the env in `RecordingEnv` unless it already is one. `step_delay` paces free-running only (stepping and Stop stay instant; 0 for headless). `.controls` is what a `CommandPoller` takes; `.session` the underlying `InteractiveSession`; `.run()` serves until Ctrl-C. Only this piece assumes a simulation; the gate and the command plumbing serve any loop — one decision per interview turn works as well as one per simulation step.

---

## Logging and storage

Every subsystem event is one row in the store; the lanes and row shapes are [store-protocol.md §4](store-protocol.md#4-messages). This section is the Python side: how a component emits, what the in-memory logs hold, and the two classes over the SQLite file.

### The `.log` lists

Each subsystem exposes a `.log` attribute, a `list[dict[str, Any]]` of the rows it has emitted this run, stamped like the stored rows (`action_id`, `timestamp`, `step`; the Guard also `attempt`):

| Subsystem | `.log` location | Rows (store-protocol.md §4.5) |
|-----------|-----------------|-------------------------------|
| SR | `SRSkeleton.log` | `infer`, `update`, `replace`, and the backend's own kinds (`binding_requirements`, `conflict`, `scenario_selection` for horty) |
| DMM | `DMMSkeleton.log` | `act`, `rethink`, the streaming lifecycle (§4.6), and any architecture-specific kinds |
| Guard | `Guard.log` | `confirmed`, `violation`, `outcome`, and the kinds of components that declare `set_log_sink` |

The lists keep the full history of a run (linear growth) for interactive inspection; the store is the only persistence. Rows a component emits outside any action (standalone use) carry `step = -1`.

### The sink contract

Components opt into the pipeline by declaring the capability `set_log_sink(sink)` — see the [Capabilities section of the guide](guide.md#capabilities-seeding-and-log-sinks). The sink callable is

`sink(payload: Mapping, *, channel: str | None = None, emitter: str | None = None)`

- **`payload`**: one plain JSON-serializable dict per event, carrying a `kind` discriminator. This is the SDK's one producer seam — no producer ever holds a store reference. The reserved stamps `action_id`, `step`, `timestamp` are overwritten on ingestion, so a payload must not use those keys for its own fields (which is why the SR's step record says `episode_step`).
- **`channel`**: `None` (the normal case) routes to the emitting subsystem's lane (`sr` / `dmm` / `guard`); an emission with a dedicated lane names it via a constant (the SR's `REASONING_THEORY` / `REASONING_STEPS` in `grace.symbolic_reasoning.display_record`). Use constants at every emit site; nothing validates a lane name.
- **`emitter`** is not set by components. It is a hierarchical attribution baked into each sink closure by the wiring: GRACE stamps the subsystem segment, and each module wraps the sinks it hands its components with their slot names (`wrap_sink(sink, "segment")` from `grace._capabilities`), so the engine's events arrive as e.g. `sr.inference_engine` automatically — including for user-written components in standard slots. Components can never set or spoof it.

### The store (`grace.storage`)

`GRACE(store=...)` is required: a `StoreWriter` (the protocol, `push`), in practice `SqliteSession(path)`; `":memory:"` is the explicit ephemeral run. The two shipped classes split by role on the file, not by direction:

- `SqliteSession(path)` — the writer: the handle with an identity, which authors its own runs and holds their liveness locks (store-protocol.md §2). Its one read surface is the cross-run `tail(channel, after_rowid)` that feeds the command poller; conveniences `history(channel)` and `close()`, with context-manager support. The composition that constructs the session owns its lifecycle: one writing session per composition.
- `SqliteReader(path, run=<run_id | "newest">)` — all spectating. Read-only by construction (`mode=ro` + `query_only`), no identity; `"newest"` follows the newest manifest-carrying run per call. `snapshot(channel) -> (version, payload)` is the one-row read a poller needs; `alive(run_id)` probes the writer's lock, and a probe that *acquires* the lock found a dead writer's leftover and deletes it; `runs()`, `history()` and `events()` are the conveniences. A reader never ends or starts runs; every other reader is SQL on the file.

A viewer reads through its own `SqliteReader` even when it runs in the agent's process, which is why a watched composition needs a file: an in-memory database admits no second connection.

### Runs

`grace.new_run(extra=None)` is the run-boundary wrapper: it ends the current run via the store, re-pushes the manifest (store-protocol.md §4.4; `extra` adds per-run free fields), and re-arms the SR (`reset_episode` — episode numbering restarts and a capable backend re-publishes its current theory), so every run is self-contained: manifest and theory scaffold inside it, from its first decision. The manifest's content comes from the constructor: `GRACE(seed=...)`, `GRACE(instance_name=...)`, and free fields from `GRACE(manifest={...})`, which refuses the reserved keys.
