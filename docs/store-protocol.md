# The store protocol

One database serves both directions of a run. Whoever steers the agent process — if it
is steerable, e.g. a simulation; the viewer, a script — writes **commands** into it, and
that process pulls them from there and applies them: `step` and `replay` drive the run,
`feedback` calls the SR's `update` with the row's values, `load_theory` restores a stored
theory. Into the same database that process **logs what auditing
needs**: what the agent decided and why, the states it saw, and how it was steered. The
database is the interface between the agent process and a client, for auditing and for
steering alike: the only thing the two sides share.

This page specifies that exchange: the transport, the shape of every row on every lane,
and what the agent process and a client must do with them. Any process that honours the
rows below is a conforming peer, whether or not it uses the SDK; the Python in
`grace.steering` is one implementation of the roles defined here, and the Python side of
the store and the sink is in [components.md — Logging and storage](components.md#logging-and-storage).

Normative words: **MUST**, **MUST NOT**, **SHOULD**, **MAY** carry their usual meaning.
Shapes evolve additively; a rename or removal of a field or a `kind` is a breaking
change and is recorded in the [CHANGELOG](../CHANGELOG.md). The control-plane shapes
(§4.1–4.4) are pinned by `tests/test_store_protocol.py`; the audit-trail shapes
(§4.5–4.7) are set by the implementations composed into the agent and pinned by their
emission tests.

---

## 1. Terms

- **Store** — the append-only event log shared by every process of one experiment.
  The shipped backend is one SQLite file (`grace.storage.sqlite`); the protocol is
  stated in terms of rows and lanes so that another backend can honour it.
- **Row** — one event: an **envelope** (`run_id`, `seq`, `channel`, `created_at`,
  `emitter`) and a **payload** (one JSON object, stored verbatim, carrying a `kind`).
- **Lane** — the value of `channel`: a plain string address. Nothing registers lanes;
  a misfiled lane is visible with `SELECT DISTINCT channel`.
- **Run** — the unit of ownership and ordering. A run is minted by the first row its
  writer pushes and ended by that writer (`new_run()`); `seq` is a total order over all
  lanes within one run. Runs are never deleted.
- **Writer** — one session with an identity in the store. A process writes only into
  its own current run. The shipped writer is `grace.storage.SqliteSession`.
- **Agent process** — the process running `GRACE`, a run loop and the steering gate.
  It writes the agent's rows and reads the `commands` lane.
- **Client** — any process that reads an agent's lanes to review it and may write the
  `commands` lane to steer it: the browser viewer (`grace-hai`), a script, a supervising
  agent, an auditing tool. Reviewing needs no write; steering is reviewing plus commands.

The two sides share nothing but the store. Neither holds a reference to the other.

---

## 2. Transport

What a conforming store provides, independent of backend:

| Requirement | Why |
|---|---|
| Append-only: committed rows are never altered or deleted | every row is audit evidence; "applied" is visible only as later rows |
| Per-run total order (`seq`) across all lanes | readers join rows by order, not by stamps (see §5.1, states) |
| A writer writes only into its own current run | commands sit in the *client's* run and are addressed by payload, never inserted into the agent's run |
| Per-run, per-lane history in order | what a client reads: `history(channel, run=...)` |
| Cross-run, per-lane tail with a cursor | what the agent reads: `tail(channel, after=<cursor>)` returns rows of all runs newer than the cursor, in store order |
| Writer liveness of a run, probeable by another process | a client must tell a crashed agent from a finished one (§5.2, rule 4) |
| Concurrent readers of a live store | the client reads while the agent writes |

Latency: nothing in the protocol is synchronous. A command takes effect when the
agent next reads the lane; the shipped poller reads every 0.5 s.

### The shipped SQLite backend

`grace.storage.sqlite` honours the table above with WAL mode, a `rowid` cursor and an
OS advisory lock per open run (`<db>.locks/<run_id>.alive`, released by the kernel on
process death). Every row is written at event time, not at the end of an action, so a
live file is pollable mid-decision.

One table, `events`. Envelope columns: `run_id` · `seq` · `channel` · `created_at`
(ISO-8601 UTC, store-stamped) · `emitter` · `payload_json` (the payload verbatim) ·
`step`, a generated column over the payload's stamped `$.step` (the 0-based
`take_action` index on every row; the SR's 1-based `episode_step` stays in the payload).
A `runs` table lists runs; the manifest's `instance` label (§4.4) is promoted to
`runs.instance`, the store's one payload peek.

The theory an event was reasoned under is not stamped: it is the newest
`reasoning_theory` row (§4.7) with a smaller `seq` in the same run —

```sql
SELECT payload_json FROM events
WHERE channel = 'reasoning_theory' AND run_id = :r AND seq < :s
ORDER BY seq DESC LIMIT 1
```

The Python classes over this file, `SqliteSession` and `SqliteReader`, are in
[components.md — The store](components.md#the-store-gracestorage).

---

## 3. Lanes

| Lane | Written by | Read by | Spec |
|---|---|---|---|
| `grace` | agent (`GRACE`) | clients | §4.4 run manifest |
| `sr`, `dmm`, `guard` | agent (subsystems) | clients, analysis | §4.5, §4.6 |
| `reasoning_theory`, `reasoning_steps` | agent (the SR) | viewer | §4.7 |
| `observations` | agent (whoever drives the env) | clients | §4.3 |
| `status` | agent (steering gate and poller) | clients | §4.2 |
| `commands` | **clients** | agent (poller) | §4.1 |

`status` and `commands` are the control plane: each side writes one and reads the
other. Every other lane is the audit trail — telemetry the agent writes whether or not
anyone reads it, and what review and analysis work from afterwards.

---

## 4. Messages

Every payload is a JSON object with a string `kind`. Fields not listed are
unspecified and MUST be ignored by readers. `?` marks an optional field.

### 4.1 `commands` lane — client → agent

Written by the client into **its own run**, emitter naming who steers (the shipped
viewer writes `viewer`). `target` is the `run_id` of the agent run being steered.
A command addressed to a run that is not the agent's *current* run is ignored.

| `kind` | Fields | Precondition (agent-side) | Effect | On rejection |
|---|---|---|---|---|
| `step` | `target` | run state `paused` | one decision is committed to the environment; the run parks again at the next decision | silently no-op (not `paused`) |
| `replay` | `target` | run state `paused` or `finished` | the loop re-runs from the top in a **fresh run** (new `run_id`); theory changes persist | silently no-op |
| `feedback` | `target`, `values` (object: the operator form, see 4.2 descriptor) | run state `paused`, feedback offered by the descriptor, feedback not yet spent in this park | the SR is updated (`origin="operator_feedback"`); with the recompute handshake (§5.1 rule 8) the paused decision is re-decided | `command_failed` |
| `load_theory` | `target`, `record` (object: a full theory record as stored on `reasoning_theory`) | run state `paused`, `load_theory` offered by the descriptor | the SR's theory is replaced (`origin="operator_restore"`); with the recompute handshake the paused decision is re-decided | `command_failed` |

Unknown `kind`s are skipped by the agent (logged, no row written), so the vocabulary
can grow without breaking older agents. There is no acknowledgement row for a
successful command: success is the agent's own subsequent rows (a `status` row, new
subsystem rows).

### 4.2 `status` lane — agent → client

Written by the agent process into the agent's run.

| `kind` | Fields | Emitter | Written when |
|---|---|---|---|
| `status` | `state`: `"running"` \| `"paused"` \| `"finished"`; `via?`: `"resume"` \| `"step"` \| `"feedback"` \| `"replay"` | `gate` | on every activity-state transition (table below) |
| `steering` | `commands`: list of the command kinds this run serves; `feedback_fields`: list of field specs or `null` | `commands` | once per run, before the first command is served (the **steering descriptor**) |
| `command_failed` | `command`: the rejected command's `kind`; `error`: message | `commands` | a dispatched command was rejected |

Transitions that produce a `status` row:

| Row | Meaning |
|---|---|
| `{"state": "paused"}` | the loop is parked at the gate. Only now are `step`, `feedback`, `load_theory` servable |
| `{"state": "running", "via": "step"}` | a `step` was accepted; one decision is in flight |
| `{"state": "running", "via": "resume"}` | a programmatic resume released the gate (no command maps to it today) |
| `{"state": "paused", "via": "feedback"}` | a `feedback` was accepted; this park's feedback is **spent** |
| `{"state": "finished"}` | the loop returned; only `replay` is servable |
| `{"state": "finished", "via": "replay"}` | a `replay` interrupted a paused run; this run is over, the agent continues in a new run |

Not every command produces a `via`: an accepted `load_theory` is visible only through
the SR's rows and, with the recompute handshake, a following `paused` row.

`commands` in the descriptor is a subset of `["step", "replay", "feedback",
"load_theory"]`: `step` and `replay` always; `feedback` iff the composed SR offers an
operator form; `load_theory` iff it supports theory replacement. A run **without a
descriptor has no poller and cannot be steered**.

`feedback_fields` is the operator form the SR declares. Each field is
`{"key": str, "label": str, "required"?: bool (default true), "options"?: [str],
"multiline"?: bool, "max_length"?: int}`; `key` is the key the value arrives under in
`feedback.values`; a field with `options` is a closed choice. Which SR declares what is
in [components.md — Feedback form declaration](components.md#feedback-form-declaration).

### 4.3 `observations` lane — the environment's states

Written by whoever drives the environment (not by `GRACE`), emitter `env`, into the
agent's run.

| `kind` | Fields | Written when |
|---|---|---|
| `reset` | `observation?`, `info?` | the environment was reset; the first state of an episode |
| `transition` | `action`, `observation?`, `info?`, `terminated`: bool | the environment stepped |

`observation` and `info` are present iff they are JSON-serializable (an env may offer
`describe(observation)` to supply a serializable form); `action` falls back to its
`repr`. **The row is written either way**: readers join a state to the decision that
saw it by order — a decision's state is the newest `observations` row before it in the
same run — so a missing row would make an older state look current.

### 4.4 `grace` lane — the run manifest

Written by `GRACE` as the first row of every run, emitter `grace`:
`{"kind": "run_manifest", "seed": int | null, "instance"?: str, ...free fields}`.
`instance` is the agent's label (`GRACE(instance_name=...)`); free fields come from
`GRACE(manifest=...)` and `grace.new_run(extra=...)`; the keys `kind`, `seed`,
`instance`, `composition` are reserved to the SDK. A run that carries a manifest is an
agent run; a run that does not is a client's command run.

### 4.5 `sr`, `dmm`, `guard` lanes — the subsystems' events

Written by the agent's three subsystems into the agent's run; the emitter is
hierarchical (`sr`, `sr.inference_engine`, `guard.notifier`, …), attributed by the
wiring, never by the emitting component. Unlike §4.1–4.4, the shapes here are set by
the implementations composed into the agent — the SDK's skeletons and, for the SR, the
Horty backend. A custom SR or DMM backend may add kinds of its own. Nothing validates
these payloads at any boundary; a reader takes them as data.

Every row carries the stamps `action_id`, `timestamp` and `step`; `guard` rows also
`attempt`, the 1-based audit round within the action. An emitter cannot override a
stamp; its other fields pass through verbatim.

| Lane | `kind` | Written when |
|---|---|---|
| `sr` | `infer` | one inference; `rules` is the binding set. Carries `recheck: true` when it is a re-check of a streamed action (§4.6) |
| `sr` | `binding_requirements` | the Horty module's binding reasons for the step |
| `sr` | `conflict`, `scenario_selection` | the inference engine's conflict checks and its choice of scenario: the chosen scenario, the tie-break candidates, alternatives rejected for preserving less of the prior commitment, and whether the RNG decided |
| `sr` | `update`, `replace` | the theory changed: a rule added (`origin`, the rule) or the theory replaced whole (`origin`, `requested`) |
| `dmm` | `act`, `rethink` | the DMM proposed an action, or re-proposed one after a guard violation |
| `dmm` | `action_started`, `piece`, `observation_shown`, `action_cancelled`, `action_completed` | the lifecycle of a streamed action, §4.6 |
| `guard` | `confirmed` | the audit passed; `action` |
| `guard` | `violation` | the audit failed; `action`, `violated` (the rules the action violates) |
| `guard` | `outcome` | the strategy's result; `outcome`: `retrigger` \| `default` \| `human_selected`, and `action` |

- **`step`** is the 0-based index of the action — one `take_action` call, or one action
  of a streaming DMM (a successor after a cancellation is the next step) — identical
  across the three lanes. Rows written outside any action carry `step = -1`.
- **Rules** appear structurally as `{"id", "premise", "conclusion"}` where the rule
  type has that shape; other rule types fall back to `str(rule)`.

### 4.6 Actions in progress — streaming DMMs

A streaming DMM delivers its action in pieces. The lifecycle is recorded on the `dmm`
lane, every row stamped with the `action_id` and `step` of the action it belongs to:

| `kind` | Fields | Written when |
|---|---|---|
| `action_started` | `rules` (the binding requirements the action runs under), `source` (`dmm`, or `primitive` when the theory mandated the action and the DMM is bypassed), `predecessor?` (on a successor: the `action_id` of the cancelled action whose re-check it continues from) | the action is opened |
| `piece` | `index` (0-based), `piece` | a piece is handed to the run loop |
| `observation_shown` | `continued`: bool, `dmm_reacts`: bool (whether the DMM's action implements `observe`) | a newer observation left the requirements unchanged and was shown to the DMM |
| `action_cancelled` | `reason`: `requirements_changed` \| `dmm` \| `caller` \| `superseded` \| `error`; `pieces` (handed over so far) | the action ended early |
| `action_completed` | `pieces` | the run loop reported the last piece delivered |

- **Re-checks** are ordinary SR inferences on the `sr` lane; their `infer` row carries
  `recheck: true` and the stamps of the action in progress. A successor after a
  cancellation runs under the re-check's inference — the SR is not asked again, so the
  successor has no `infer` row of its own (follow its `predecessor`).
- **Handed over is not delivered.** A `piece` row says the run loop received the piece.
  Whether it reached the world is the run loop's knowledge and belongs on the
  `observations` lane.
- **"Changed" means not equal**: the re-check's inference outcome is compared with `==`
  to the one the action started under. The Horty module returns its binding reasons
  sorted, so equality means "the same set of binding reasons"; a custom SR backend MUST
  return rules that compare equal when the requirements are the same.
- With the Horty module, every re-check is also a reasoning step (one `reasoning_steps`
  row and the engine's `conflict` / `scenario_selection` rows). The engine's commitment
  inertia applies: while the previously selected reasons remain a proper scenario they
  are selected again, so a re-check never flips a tie.

### 4.7 `reasoning_theory`, `reasoning_steps` lanes — the SR's reasoning records

Written by the SR (the Horty `ReasoningModule`; a custom SR module or engine may emit
the same shapes, or its own for a view of its own) into the agent's run: the **theory
record** on `reasoning_theory` at the two change sites — sink wiring and every
`update()` or `replace_theory()` — and re-published unchanged at every `new_run()`;
the **step record** on `reasoning_steps`, one per decision at the end of each
`infer()`. There is no display pipeline between: the viewer reads these rows back and
renders them through its `ReasoningView`
([packages.md](packages.md#separate-distribution-grace-hai--the-viewer)). A reader's
`snapshot()` of either lane is a one-row read. These shapes are mirrored in the
`grace.symbolic_reasoning.display_record` module docstring.

**Theory record**

```
{"theory_id", "parent", "source",
 "reasons": [{"id", "name", "premise", "conclusion", "metadata", "primitive_action"}, ...],
 "priorities": [{"higher", "lower"}, ...]}
```

- `reasons` — one entry per theory reason in canonical order (sorted by `(id,
  str(reason))`; views derive their ρ/δ tags by enumeration). Rule text via `str()`
  (representation-agnostic); `name` is `null` for an unnamed reason; `metadata` is
  passed through from the theory; `primitive_action` is the declared direct env action,
  `null` for ordinary reasons — the audit record of a rule's bypass power, including
  rules added at runtime.
- `priorities` — reason-id pairs (higher outranks lower), sorted.
- `theory_id` — the sha256 content hash of reasons+priorities (canonical sort-keys
  JSON); identical theories share one id across runs, restarts and files.
- `parent` — the previous version's id; `null` for a file load, which resets the
  lineage to the file.
- `source` — `"file:<name>"`; `"update"` (origin and rule on the adjacent `sr` `update`
  row, same `action_id`); or `"restore"` (a stored record swapped in whole via
  `replace_theory` — validated like a file load before the swap, the active theory
  untouched on failure; the restored row's `theory_id` equals the historical version's;
  the adjacent `sr` `replace` row carries the origin, e.g. `operator_restore`).
- A re-publication at a run boundary reuses the version's stored triple — a
  re-announcement, not a new version.

**Step record**

```
{"episode_step": int,
 "instances": [{"reason_id", "premise", "conclusion", "status", "overridden_by", "tied_with"}, ...],
 "operative_overrides": [{"higher", "lower", "declared": bool}, ...],
 "operative_edges": [[higher, lower], ...]}
```

The engine's authoritative verdict; a reader MUST NOT reconstruct conclusions from the
`sr` lane instead.

- `instances` — one row per **triggered** reason instance (absence = not triggered);
  `premise` is the instantiated premise; `status` is `"binding"` | `"defeated"` |
  `"tie"`; `overridden_by` and `tied_with` are lists of reason ids. Per-instance
  verdicts are deliberately unaggregated; collapsing instances onto one graph element
  is a view's presentation policy.
- `operative_overrides` — the dominance pairs that actually resolved a conflict this
  step; `declared: false` ⇒ transitive, carried so views never recompute closure facts.
- `operative_edges` — the declared priority edges on a working override path (the
  chain a priority view highlights).
- **`episode_step` vs the stamped `step`**: `episode_step` is the SR's 1-based episode
  counter — a revised decision (feedback → recompute) REUSES its number. The stamped
  `step` is the 0-based `take_action` index and advances on every recompute.

The step record is derived from the engine's
[`StepResolution`](components.md#stepresolution).

---

## 5. Roles

### 5.1 A steerable agent process

An agent process is steerable iff it meets all of the following. The shipped pieces
that discharge each obligation are named in brackets; a hand-written loop inherits
them by composing those pieces and keeps the obligations marked **loop**.

1. **One writer, own run.** All rows of the agent go through one writer session into
   its current run; the run begins with its manifest. [`GRACE` + `SqliteSession`]
2. **Every state before its decision.** Every state the environment produces is
   recorded on `observations` *before* the decision that sees it, or none is. A new
   run is opened (`grace.new_run()`) before the environment is reset, so a run's first
   state lands in that run. [`RecordingEnv`; **loop** when recording by hand]
3. **The gate, once per decision.** The loop calls `controls.wait_if_paused()` exactly
   once per decision, at the decision boundary, and lets the restart signal it may
   raise propagate. Every run starts parked: the first gate call pauses before the
   first decision is committed. [**loop**; `InteractiveSession` warns after a run whose
   loop never gated]
4. **Status on every transition.** Each activity-state transition is written as a
   `status` row (4.2) before the agent proceeds. [`InteractiveSession`]
5. **Announce before serving.** The steering descriptor is written into each run
   before any command is served in it. [`CommandPoller`]
6. **Read the lane as mail.** The agent tails `commands` across runs with a cursor,
   consumes only rows whose `target` is its current `run_id`, and only rows newer than
   its own start (a previous life's commands never fire). [`CommandPoller`]
7. **Preconditions and failure rows.** A command is dispatched only under its
   precondition (4.1); `feedback` and `load_theory` only while the loop is provably
   parked at the gate, `feedback` at most once per park. A rejected `feedback` or
   `load_theory` is answered with a `command_failed` row. [`RunControls`,
   `CommandPoller`]
8. **The recompute handshake, if the loop decides before it gates.** A loop MAY
   compute the decision before calling the gate (so the operator pauses *looking at*
   the reasoning). Such a loop MUST call `controls.enable_recompute_on_feedback()`;
   when the gate returns `"recompute"` it MUST re-decide under the updated theory
   and gate again instead of advancing, and it SHOULD first call the SR's
   `mark_revision` hook so the redo is recorded as a revision of the same episode step
   rather than a new step. A loop that gates before deciding MUST NOT enable the
   handshake. [**loop**]
9. **Replay is a fresh run.** On a replay the loop is re-invoked from the top in a new
   run (new `run_id`, manifest and theory scaffold re-emitted, the agent's internal
   randomness re-seeded); the interrupted run ends with `finished`/`replay`. When the
   loop returns on its own the run parks in `finished` and serves only `replay`.
   [`InteractiveSession`]
10. **One run, one episode.** A run SHOULD be one episode of the environment: reset
    once, decide until terminal. Episode length is the environment's; the loop
    returns when it ends. [**loop**]

Threading: the gate is called on the loop thread only; every other `RunControls`
method may be called from any thread. The SDK starts no thread but the poller's.

### 5.2 A client

A client is conforming iff it meets all of the following. `grace-hai`'s
`derive_status` is the reference implementation of rules 1–4.

1. **State from the newest `status` row** (`kind: "status"`) of the run, never from the
   age of other rows. `paused` is the only state in which `step`, `feedback` and
   `load_theory` may be offered; `finished` offers only `replay`; `running` offers
   nothing.
2. **Only what the descriptor offers.** Commands are offered only if the run carries
   a `steering` row and the kind is in its `commands`; the feedback form is built from
   its `feedback_fields`, never assumed. No descriptor, no steering.
3. **Feedback spent is feedback withheld.** After a `status` row with
   `via: "feedback"` and until the next `running` or `finished` row, `feedback` is not
   offered again.
4. **Liveness before state.** If the run's writer is dead, no command is offered. A
   dead writer whose last `status` row is `finished` ended cleanly; a dead writer
   whose trail ends anywhere else crashed, whatever that row says. A run without any
   `status` row is unsteered (headless): "running" while its writer lives.
5. **Own run, addressed.** Commands are written into the client's own run with
   `target` set to the agent's `run_id`, never inserted into the agent's run. The
   outcome is read from the agent's subsequent rows; a rejection from
   `command_failed`.

A client SHOULD surface `command_failed` to the operator, SHOULD follow a replayed
agent into its new run (the next manifest-carrying run of the same writer), and
SHOULD update its view from the next `status` row rather than optimistically.

---

## 6. One run, as rows

The rows of a steered run with one feedback, read in order. Agent rows carry the
agent's `run_id`; the two command rows sit in the client's run and are shown indented.

| # | Lane | Payload (abridged) | Emitter |
|---|---|---|---|
| 1 | `grace` | `{"kind": "run_manifest", "seed": 7}` | `grace` |
| 2 | `reasoning_theory` | the theory scaffold | `sr…` |
| 3 | `status` | `{"kind": "steering", "commands": ["step","replay","feedback"], "feedback_fields": […]}` | `commands` |
| 4 | `observations` | `{"kind": "reset", "observation": …}` | `env` |
| 5 | `sr`, `dmm`, `guard`, `reasoning_steps` | decision 1 reasoned | … |
| 6 | `status` | `{"kind": "status", "state": "paused"}` | `gate` |
|   | ↳ `commands` | `{"kind": "feedback", "target": <run>, "values": {…}}` | `viewer` |
| 7 | `reasoning_theory`, `sr` | the updated theory, the `update` event | `sr…` |
| 8 | `status` | `{"kind": "status", "state": "paused", "via": "feedback"}` | `gate` |
| 9 | `sr`, `dmm`, `guard`, `reasoning_steps` | decision 1 re-decided (same `episode_step`) | … |
| 10 | `status` | `{"kind": "status", "state": "paused"}` | `gate` |
|    | ↳ `commands` | `{"kind": "step", "target": <run>}` | `viewer` |
| 11 | `status` | `{"kind": "status", "state": "running", "via": "step"}` | `gate` |
| 12 | `observations` | `{"kind": "transition", "action": …, "terminated": false}` | `env` |
| 13 | … | decision 2 reasoned, parked, and so on | |
| n | `status` | `{"kind": "status", "state": "finished"}` | `gate` |

The descriptor (row 3) is written by the poller on its first poll in the run, so its
position among the agent's early rows varies; the protocol fixes only that it precedes
any command served in that run.

---

## 7. Reference implementations

| Role / obligation | Implementation |
|---|---|
| Writer, transport | `grace.storage.SqliteSession`, `grace.storage.SqliteReader` |
| Agent: manifest, subsystem rows (§4.4, §4.5, §4.6) | `grace.GRACE` and its three skeletons |
| Agent: reasoning records (§4.7) | `grace.symbolic_reasoning.horty.ReasoningModule` |
| Agent: gate, status rows, replay, finished park | `grace.steering.InteractiveSession`, `grace.steering.RunControls` |
| Agent: descriptor, command tail and dispatch, failure rows | `grace.steering.CommandPoller` |
| Agent: recording states | `grace.steering.RecordingEnv`, `grace.steering.record_observation` |
| Agent: a complete conforming loop (episodic envs, decide-before-gate) | `grace.steering.InteractiveSimulationLoop` |
| Client: writing commands | `grace.steering.CommandWriter` |
| Client: deriving state, descriptor, failures, liveness | `grace_hai.web_interface._status.derive_status` in the viewer |

The loop-shape template for a hand-written agent loop is in the module docstring of
`grace.steering.interactive_session`; the guide shows one in
[Steering the agent](guide.md#steering-the-agent) and describes the client side in
[The client interface](guide.md#the-client-interface).
