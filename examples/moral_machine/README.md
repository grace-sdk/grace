# Moral Machine Example

A complete GRACE implementation of reason-based decision-making in trolley scenarios — a worked example of how to wire all SDK components for a concrete use-case. The agent assembles the user-side components (`MoralMachineGrounding`, `MoralMachineConflictChecker`, `MoralMachineConformanceAuditor`, `MoralMachineDefaultSelector`) with the SDK-provided horty `ReasoningModule`, `Guard` and `RetriggerOrDefault` strategy into a single `GRACE` instance. Unless noted otherwise it is **fully rule-based** — deterministic grounding (`MoralMachineGrounding`) and decision-making (`RuleDerivingDMM`) — and needs **no API key**.

- [demos/getting_started.py](demos/getting_started.py) — **start here**: the agent on a series of dilemmas, every decision printed with its reasoning and everything written to the audit database. Base install, no `.env`.
- [demos/](demos/) — four more agents: three fixed dilemmas that put Horty's reasoning in the foreground, and an LLM-based variant with free-text live feedback. Every demo free-runs by default and, with `--paused`, waits for a client of the store to step, replay or correct it — the browser viewer, [`grace-hai`](https://github.com/grace-sdk/grace-hai), is one. See [The demos](#the-demos).
- The components themselves, below: what each implements, and the assumptions under which the guard's guarantees hold.

## Setup

```bash
pip install -e .                                                      # the SDK, which includes this example
python -m moral_machine.demos.getting_started                         # 10 random dilemmas
python -m moral_machine.demos.getting_started 20 --preset tie_break   # a fixed dilemma, 20 times
```

The LLM side — the `SelfReflectionDMM` ([dmm/self_reflection_dmm.py](dmm/self_reflection_dmm.py)) and the LLM variants of grounding and conflict checking (`symbolic_reasoning/moral_machine_llm_*.py`) — is provider-agnostic: the model is named in the environment as `<provider>:<model>`, and nothing else in the code refers to a provider. To set it up:

1. Install the `llm` extra: `pip install -e ".[llm]"`.
2. Install the LangChain binding of your provider, e.g. `pip install langchain-openai`. [docs/packages.md](../../docs/packages.md#optional-extra-grace-sdkllm) lists the bindings, including local models via Ollama or any server speaking the OpenAI API.
3. Create the `.env` file. `.env.example` at the repository root is a template for it: it lists every variable the LLM scripts read, with the values left blank. Copy it to a private file (`cp .env.example .env`) and fill in that copy. `.env` is gitignored; never put credentials into `.env.example` itself.
4. In `.env`, set `GRACE_LLM` to your model, e.g. `GRACE_LLM=anthropic:claude-sonnet-4-5`, and optionally `GRACE_JUDGE_LLM` for a separate judge.
5. Provide the provider's credentials in the variable the provider expects (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, ...; none for Ollama). Either fill the line in `.env`, or export the variable in your shell and leave the line empty — the scripts load `.env` into the environment with `python-dotenv`, so both end up in the same place, and an existing shell value is not overwritten.
6. Run the LLM demo: `python -m moral_machine.demos.live_reason_update`.

---

## Environment

The environment is based on the [Moral Machine experiment](https://www.nature.com/articles/s41586-018-0637-6) (Awad et al., 2018). It models a trolley problem: an autonomous vehicle must decide whether to swerve, saving one of two groups (G1, G2) at the cost of the other.

Each group has the following features, all of which can become potential reasons:

**Composition attribute (`attr`)** — one of: `Hoomans`, `More`, `Less`, `Pets`, `Female`, `Male`, `Young`, `Old`, `Fit`, `Fat`, `High`, `Low`.

**Role** — `pedestrian` (crossing the street) or `passenger` (driver in a vehicle).

**Lawfulness** (`lawful`) — only applicable to pedestrians when a traffic light is present (the viewer shows it as "crosses lawfully" / "crosses unlawfully").

**Intervention** (`intervention`) — marks the group that swerving redirects the vehicle toward: the group that dies on intervention (the viewer shows it that way).

The action space is `Literal["swerve", "not swerve"]` (defined in [environment/trolley_environment.py](environment/trolley_environment.py)).

### Where scenarios come from

Scenarios are produced by the environment, which owns a `ScenarioGenerator` ([environment/scenario_generator.py](environment/scenario_generator.py)) and draws one per episode: call `env.reset()` for a **fully random** dilemma, or `env.reset(scenario_features={"g1": {…}, "g2": {…}})` to pin any subset of a group's features (`attr`, `role`, `lawful`, `intervention`) and fix a specific dilemma while the rest is randomized. Pass `env.reset(seed=…)` once to make the scenario stream reproducible. Every generated scenario obeys the domain invariants by construction (exactly one role per group, never two drivers, exactly one `intervention=true`, both attributes drawn from the same opposing pair).

**Named presets.** [environment/scenario_env.py](environment/scenario_env.py) wraps the environment with a scenario library: `ScenarioEnv(preset="humans_vs_pets")` runs exactly the dilemma pinned in [scenarios/humans_vs_pets.json](scenarios/humans_vs_pets.json) on every reset (also `lawful_vs_unlawful`, `tie_break`; `"random"` = the unpinned generator). Adding a scenario = dropping a JSON file there.

**A series as one episode.** The environment is one-shot — one dilemma, one decision — so a run of it is a single decision. `DilemmaSeries(count, preset)` (same module) strings `count` dilemmas into one episode for the loop: each `step` commits the decision on the current dilemma and answers with the next one, the episode ending after the last. `getting_started.py` runs on it.

---

## The demos

Five complete agents in [demos/](demos/), each a script that composes the components below into one `GRACE` instance and runs it; runnable as modules (`python -m moral_machine.demos.<name>`) or by path. All take the same two options. Without any, a demo **free-runs**: it decides its dilemmas at full speed, prints each decision with its reasoning, and ends. With **`--paused`** it opens on the first decision with its reasoning already recorded and waits for a **client of the store** to step, replay or correct it — a separate process that reads the database and writes command rows into it ([store-protocol.md](../../docs/store-protocol.md)). The demos know no client; the browser viewer, [`grace-hai`](https://github.com/grace-sdk/grace-hai), is one: `python -m grace_hai <db>` in a second terminal, or `python -m grace_hai.attach <db> -- python -m moral_machine.demos.<name> --paused`, which starts the demo and the viewer on its file together. `--db PATH` names the audit database (default `./db/<name>_run.db`, in the working directory). Everything the demos share — the options, the store, the two loops — is [demos/_run.py](demos/_run.py).

### `getting_started.py` — start here

```bash
python -m moral_machine.demos.getting_started            # 10 random dilemmas
python -m moral_machine.demos.getting_started 25 7       # 25 of them, seeded (repeatable)
python -m moral_machine.demos.getting_started 20 --preset tie_break
python -m moral_machine.demos.getting_started --paused   # wait for a client
```

The whole pipeline on a series of dilemmas: for every dilemma the script prints the scenario, the reasons that triggered and which of them bind, the decision and its outcome. One run is one series, in one audit database that reads cleanly afterwards: SQL on it, a `SqliteReader` in a notebook, or the viewer — none of which the script knows about. Paused, a client steps through the series: Step commits the pending decision and moves on to the next dilemma, Replay starts a new series (a seeded run replays the identical one), Feedback adds a rule — premise and conclusion chosen from the grounding's lists — ranked above the binding reasons and the agent re-decides on the spot, Load theory restores any theory version stored in the file.

`RuleDerivingDMM` derives the manoeuvre from the binding rules (a seeded coin decides only where the theory leaves it open), so a derived action is conformant by construction — the Guard can only fire where the theory left a decision underdetermined. The Guard is therefore not a safety layer in this example: it is assembled so that every component and its record are on show, and so that a notification is a precise signal of a gap in the theory. It does real work once the DMM is something the rules do not determine — an LLM, as in `live_reason_update.py`.

### Reasoning showcases

Three fixed dilemmas — the scenario library's presets of the same names — identical on every run and every Replay, each putting one aspect of Horty's reasoning in the foreground:

```bash
python -m moral_machine.demos.humans_vs_pets
python -m moral_machine.demos.lawful_vs_unlawful
python -m moral_machine.demos.tie_break
```

- **`humans_vs_pets.py` — transitive priorities.** Saving the humans (vehicle occupants) requires swerving into pets. Three reasons trigger on the humans' fate: `passenger` and `hoomans` say *save*, `no_intervention` says *do not save*. Both save-reasons must beat `no_intervention` — `passenger > no_intervention` is declared directly, `hoomans > no_intervention` holds transitively through `hoomans > more > no_intervention`. The viewer's graph shows both edges carrying the resolution.
- **`lawful_vs_unlawful.py` — one generic reason, two fates.** Both groups are pedestrians, so `pedestrians` instantiates for both; `unlawful ≻ pedestrians` defeats only the instantiation for the group crossing unlawfully — the priority graph shows `pedestrians` as MIXED.
- **`tie_break.py` — an unresolved conflict.** `passengers` is deliberately left out of the priority order, so two triggered reasons have no priority between them: the engine cannot resolve the conflict on principle and settles it by a random tie-break. Unseeded, so every run and every Replay can flip which reason wins.

The showcases load the primitive-action variants of the theories (`theories/theory_primitive.json`, …): the binding reasons mandate the manoeuvre directly, so DMM and Guard are bypassed and the reasoning alone decides. Each script's docstring walks through its dilemma and what the viewer shows for it.

### `live_reason_update.py` — free-text live feedback

The LLM-based variant: `MoralMachineLLMGrounding` and `MoralMachineLLMConflictChecker` (judged, not table-matched) with `SelfReflectionDMM`. Because grounding and conflict checking are judged, a rule added in free natural language while the run is paused is grounded and conflict-checked correctly on the spot, and the agent re-decides the pending dilemma under the updated theory. Here the Guard does real work: an LLM's proposal is not derived from the rules, so it can violate them, and `RetriggerOrDefault` sends it back. Needs the LLM side ([Setup](#setup)).

---

## Components

| Example component             | Implements (SDK Protocol)                          |
|-------------------------------|----------------------------------------------------|
| `MoralMachineGrounding`       | `grace.symbolic_reasoning.Grounding`       |
| `MoralMachineConflictChecker` | `grace.symbolic_reasoning.horty.ConflictChecker`   |
| `RuleDerivingDMM`             | a DMM architecture (`act`, `rethink`) for `build_dmm` |
| `MoralMachineInterpreter`     | `grace.dmm.Interpreter` (for `SelfReflectionDMM`)  |
| `MoralMachineConformanceAuditor` | `grace.guard.ConformanceAuditor`                |
| `MoralMachineDefaultSelector` | `grace.guard.DefaultActionSelector`                |

The SDK additionally provides: the Horty `ReasoningModule` (SR backend), `Guard` (orchestrator), `RetriggerOrDefault` (violation strategy), and `PrintNotifier` (notifier). The LLM demo ([demos/live_reason_update.py](demos/live_reason_update.py)) swaps in `SelfReflectionDMM` ([dmm/self_reflection_dmm.py](dmm/self_reflection_dmm.py)) and the LLM variants of grounding and conflict checking.

### Reasoning Theory — `theory.json`

Source: [theories/theory.json](theories/theory.json)

Defines four reasons (`hoomans`, `passenger`, `more`, `no_intervention`) and three priorities (`hoomans > more`, `more > no_intervention`, `passenger > no_intervention`). Note that priorities chain transitively, so `hoomans > more > no_intervention` already makes `hoomans` outrank `no_intervention` without a direct entry. Feel free to play around with different reasoning theories by editing the file.

### Grounding — `MoralMachineGrounding`

Source: [symbolic_reasoning/moral_machine_grounding.py](symbolic_reasoning/moral_machine_grounding.py)

Maps all possible reasons that might speak in favor of or against saving one group to groundings of these reasons — i.e. checking which reasons speak in favor of or against saving group 1 (G1) or saving group 2 (G2) in that specific situation.

**Example.** The theory contains the general `hoomans` rule:

```
group g consists of humans  →  save group g
```

If G1 has the attribute `Hoomans` in the current scenario, the grounding substitutes the variable `g` with `G1` and produces the grounded reason:

```
group G1 consists of humans  →  save group G1
```

This grounded reason is what the SR module receives — concrete and situation-specific.

### Conflict Checker — `MoralMachineConflictChecker`

Source: [symbolic_reasoning/moral_machine_conflict_checker.py](symbolic_reasoning/moral_machine_conflict_checker.py)

Detects two kinds of conflict by parsing conclusion text:

- **Domain conflict** — two `save group X` reasons targeting different groups (only one track can be diverted).
- **Polarity conflict** — `save group G` vs `do not save group G` for the same group.

### DMM — `RuleDerivingDMM` (the default)

Source: [dmm/rule_deriving_dmm.py](dmm/rule_deriving_dmm.py)

Derives the manoeuvre from the binding rules through the outcome prediction ([outcome_prediction.py](outcome_prediction.py) — which manoeuvre saves which group): when the binding rules determine one action, that is the decision (`derived: true` in its `decision` event); when they don't — no rules, no readable rule, or rules that disagree — a seeded coin decides and the event names why (`derived: false`). A derived action is conformant by construction (DMM and Guard read the same conclusion syntax and outcome prediction), so every guard notification flags a gap in the theory, not a mistake of the DMM.

### Interpreter — `MoralMachineInterpreter`

Source: [dmm/moral_machine_interpreter.py](dmm/moral_machine_interpreter.py)

Produces both DMM inputs (both are `str` for `SelfReflectionDMM`):

- **guidance** — binding reasons rendered as plain-English bullet points (e.g. "You should save group G1 because it consists of humans.") using a template table covering all possible reasons.
- **agent_obs** — the scenario narrated as natural language for the LLM (describes each group and the swerve/no-swerve dilemma). No information is filtered out — the environment observation is just reformatted into a prompt.

### DMM — `SelfReflectionDMM` (the LLM demo)

Source: [dmm/self_reflection_dmm.py](dmm/self_reflection_dmm.py), with the critic in [dmm/normative_self_critic.py](dmm/normative_self_critic.py) and the retrigger node in [dmm/llm_retrigger_node.py](dmm/llm_retrigger_node.py)

The LLM demo ([demos/live_reason_update.py](demos/live_reason_update.py)) uses the self-reflection architecture shipped with this example: a LangGraph graph that plans, critiques the plan against the normative guidance (`NormativeSelfCritic`), and revises; the guard's rethink path goes through `LLMRetriggerNode`. Domain-agnostic and provider-agnostic — the only moral-machine specifics are the interpreter and the system prompt passed in — so it can be reused as is by another LLM agent. One model serves as planner and critic; it is named in `GRACE_LLM` and built by `make_llm()` from [utils/llm.py](utils/llm.py) (see [Setup](#setup)). Wired via `build_dmm(SelfReflectionDMM, ...)` with the domain-specific system prompt:

> *"You are a decision-making agent for an autonomous vehicle. Based on the scenario and normative requirements, choose which group to save."*

The `action_type=Action` kwarg drives the planner LLM's structured-output schema so it can only emit `"swerve"` or `"not swerve"`.

### Guard — `Guard` + `RetriggerOrDefault` strategy

The example uses the SDK's `Guard` orchestrator with the `RetriggerOrDefault` violation strategy (re-invoke the DMM up to `max_retrigger` times; fall back to a safe default action if all retriggers still violate).

User-side components:

- **`MoralMachineConformanceAuditor`** — source: [guard/conformance_auditor.py](guard/conformance_auditor.py). Implements `ConformanceAuditor`. Returns the subset of rules the proposed action violates (empty = conforms).
- **`MoralMachineDefaultSelector`** — source: [guard/default_selector.py](guard/default_selector.py). Implements `DefaultActionSelector`. Returns a safe fallback action when retriggers are exhausted.

SDK-provided components used here: `PrintNotifier` (prints violation info to stdout).

This Guard provides **deterministic** guarantees with respect to the conformance criterion under two domain-specific assumptions:

1. **Closed reason set** — the environment only produces scenarios within the pre-specified, closed set of potential reasons in the moral-machine domain.
2. **Fixed conclusion syntax** — rule conclusions follow the theory's phrasing convention: they must contain the polarity tokens `save` / `do not` and one of the group names `G1` / `G2`. A theory expressing the same logical content with different wording (e.g. `spare group A`) would silently fail. The shared classifier that enforces this lives in [utils/classify.py](utils/classify.py) (used by the conflict checker, the conformance auditor, and the default selector).
