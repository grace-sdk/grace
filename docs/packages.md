# Packages and Optional Dependencies

GRACE is distributed as a small family of packages. The core package is lean by design —
optional extras and separate distributions exist so that users only install what their
use-case actually requires.

None of the packages is on PyPI yet; they install from GitHub by tag. The lines below
use the current tags; once the packages are published, `pip install grace-sdk` and the
usual version ranges replace them.

---

## Core: `grace-sdk` (this repository)

```bash
pip install "grace-sdk @ git+https://github.com/grace-sdk/grace@v0.1.0"
# or, for development, from a clone:
pip install -e .
```

Includes:
- The GRACE orchestrator (`GRACE`) and the builders (`build_sr`, `build_dmm`, `build_guard`)
- All base protocols (`Grounding`, `Interpreter`, the four guard component protocols, `ViolationStrategy`, `StoreWriter`)
- The Horty SR backend with NL (natural language) representation (`ReasoningModule`, `NLReason`, `NLGroundedReason`, `HortyTheory`)
- The fixed `Guard` orchestrator + three SDK-provided violation strategies (`DefaultOnly`, `RetriggerOrDefault`, `RetriggerOrHuman`) at `grace.guard.strategies`
- SDK-provided guard components at `grace.guard.components` (`PrintNotifier`, `ConstantDefaultSelector`, `CLIHandoff`)
- The event store seam (`grace.storage`): the `StoreWriter` protocol and, at `grace.storage.sqlite`, the shipped stdlib-only `SqliteSession` / `SqliteReader` — `GRACE(store=...)` is required
- Steering (`grace.steering`, optional to use — the agent runs without it; then the `observations` and control-plane rows are yours to write): everything around the agent's loop — the environment side (`Environment`, `RecordingEnv`, `record_observation`, the gymnasium adapter `GymEnv`), the human side (`InteractiveSession`, `RunControls`, `CommandPoller`, `CommandWriter`) and the pre-written loop for episodic simulations (`InteractiveSimulationLoop`); the rows exchanged are specified in the store protocol, [store-protocol.md](store-protocol.md)
- The moral machine example (`moral_machine`): components, theories, scenarios, and the demos (`python -m moral_machine.demos.<name>`, free-running or `--paused` for a client); its LLM side (below) needs the `llm` extra

Hard dependencies: `pydantic`

---

## Optional extra: `grace-sdk[pl]`

```bash
pip install -e ".[pl]"
```

Adds the PL (predicate logic) representation for the Horty SR backend.

| Adds | When you need it |
|------|-----------------|
| `PLReason`, `PLGroundedReason`, `PLFact` | You want to express normative rules as formal first-order logic expressions instead of natural language strings |
| `PLTheoryBuilder`, `StandardParser` | Loaded automatically when you pass `representation="pl"` to `ReasoningModule` |

Additional dependency: `nltk`

---

## Optional extra: `grace-sdk[llm]`

```bash
pip install -e ".[llm]"
```

The moral machine example's LLM side; the rule-based agent and its demos run on the core
alone.

| Adds | When you need it |
|------|-----------------|
| `SelfReflectionDMM` (`moral_machine.dmm.self_reflection_dmm`, with `NormativeSelfCritic` and `LLMRetriggerNode` in the neighbouring modules) | Your agent is LLM-based and you want to start from the example's self-reflection architecture: plan, critique against the guidance, revise — on LangGraph |
| `MoralMachineLLMGrounding`, `MoralMachineLLMConflictChecker` | Grounding and conflict checking judged by a model instead of table-matched, so free-text rules work |
| `moral_machine.utils.llm` — `make_llm()`, `make_judge_llm()` | Model selection from the environment, provider-agnostic |

Additional dependencies: `langchain`, `langchain-core`, `langgraph`, `python-dotenv`.

**Choosing the model.** The extra is provider-agnostic and installs no provider binding.
Name the model in the environment as `<provider>:<model>` and install that provider's
LangChain binding:

| Variable | Used by |
|----------|---------|
| `GRACE_LLM` | planner and critic of `SelfReflectionDMM` (`make_llm()`) |
| `GRACE_JUDGE_LLM` | the judge of LLM grounding and conflict checking, at temperature 0 (`make_judge_llm()`); falls back to `GRACE_LLM` |

| `GRACE_LLM=` | Binding to install | Credentials |
|--------------|--------------------|-------------|
| `openai:gpt-4o` | `pip install langchain-openai` | `OPENAI_API_KEY` |
| `anthropic:claude-sonnet-4-5` | `pip install langchain-anthropic` | `ANTHROPIC_API_KEY` |
| `ollama:llama3.1` | `pip install langchain-ollama` | none (local Ollama) |
| `openai:<model>` + `OPENAI_BASE_URL=http://localhost:8000/v1` | `pip install langchain-openai` | any value in `OPENAI_API_KEY` — a local server speaking the OpenAI API (vLLM, LM Studio, llama.cpp) |

There is no default model: an unset `GRACE_LLM` raises. `.env.example` at the repository
root is the template; the scripts load `.env`. `SelfReflectionDMM` relies on the provider's
structured-output support (`with_structured_output`), which small local models honour
unreliably; a malformed reply surfaces as an error from the planner, not as a wrong
action. Tested end to end with `openai:gpt-4o`; the other rows are exercised by unit tests
with a stand-in model.

---

## Separate distribution: `grace-hai` — the viewer

```bash
pip install "grace-hai @ git+https://github.com/grace-sdk/grace-hai@v0.1.0"
```

The browser viewer: a live view of the agent's reasoning, with the steering controls
(step, replay, feedback, theory restore) where the agent allows them, review of past runs,
and guard statistics. A client of the trail: it reads the store file and writes command
rows; nothing in the SDK imports it. Repository: <https://github.com/grace-sdk/grace-hai>.

| Adds | When you need it |
|------|-----------------|
| `WebInterface`, `launch_viewer`, `python -m grace_hai run.db` (`grace_hai`) | You want to watch every decision's reasoning graph live, steer the run, or review a finished file |
| `python -m grace_hai.attach <db> -- <agent command>` | You want an agent process (one of the SDK's demos with `--paused`, or your own script) and the viewer on its file started and ended together, in one command |
| The built-in reasoning views (`grace_hai.views`: `PriorityGraphView`, `InferenceGraphView`) and the `ReasoningView` protocol | You want to switch the reasoning notation or write your own view over the reasoning records |

Additional dependencies: `dash`, `dash-cytoscape`, `dash-ag-grid` (and `grace-sdk`)

---

## Install combinations by use-case

| Use-case | Install command | Make shortcut (also installs dev tools) |
|----------|----------------|-----------------------------------------|
| RL agent or custom DMM (NL representation) | `pip install -e .` | `make dev` |
| RL agent or custom DMM with PL representation | `pip install -e ".[pl]"` | `make dev-pl` |
| Watch/steer the agent in the browser | `pip install -e . "grace-hai @ git+https://github.com/grace-sdk/grace-hai@v0.1.0"` | — |
| LLM agent with NL representation | `pip install -e ".[llm]"` + your provider's binding | `make dev-example` |
| LLM agent with PL representation | `pip install -e ".[pl,llm]"` + your provider's binding | — |
| Everything in this repository | `pip install -e ".[pl,llm]"` | `make dev-all` |

---

## Design rationale

- **Optional extras** are used for opt-in features authored and released together with
  `grace-sdk`: the Horty-backend representation variant (`pl`, dep `nltk`) and the example's
  LLM side (`llm`, deps LangChain/LangGraph; the provider binding is the user's). Pattern:
  same distribution, opt-in dep.

- **Separate distributions** are used for components that are clients of the SDK rather than
  parts of it, or that have heavy, fast-moving deps: the viewer (`grace-hai`, deps
  `dash`/`dash-cytoscape`/`dash-ag-grid`). Pattern: independent `pip install`, imported
  directly; they depend on `grace-sdk`, never the other way round.
