"""Reasoning dict schemas and channel constants — the SR's summary emissions.

The SR states its reasoning on two dedicated lanes of the event store, as
plain JSON-serializable dicts. The lane names below are pure ADDRESSES (so a
frontend's `snapshot()` is a one-row read); the emissions travel the same
seam, get the same stamps, and land in the same table as every other event.

This module is the canonical schema documentation (mirrored in
docs/store-protocol.md §4.7). Shapes are documented, not enforced: there is no runtime
validation on this pipeline — the reader's knowledge of a payload's shape
comes from the composition ("which implementations did I choose?"), the
emission tests pin the exact dicts, and the window renders a friendly error
on anything it cannot interpret.

THEORY channel — ``REASONING_THEORY``. Emitted at the two change sites —
sink wiring and ``update()`` — so the theory an event was reasoned under is
always derivable from the store's total order (the newest row on this lane
with a smaller ``seq`` in the same run); re-published unchanged by
``reset_episode`` so every fresh run carries its scaffold record::

    {
      "theory_id": str,            # "sha256:<hex>" — content hash of reasons+
                                   #   priorities (canonical sort_keys JSON);
                                   #   identical theories share one id across
                                   #   runs, restarts and files
      "parent": str | None,        # the previous version's theory_id (the
                                   #   temporal chain); None for a file load —
                                   #   a post-restart load visibly RESETS the
                                   #   lineage to the file
      "source": str,               # provenance: "file:<name>" (loaded),
                                   #   "update" (changed via update(); its
                                   #   origin/rule sit on the adjacent update
                                   #   event) or "restore" (a stored record
                                   #   swapped in whole via replace_theory —
                                   #   its theory_id then EQUALS the restored
                                   #   version's, proving identity; the
                                   #   adjacent replace event carries the
                                   #   origin). Re-publications reuse the
                                   #   version's stored triple.
      "reasons": [                 # canonical order: sorted by (id, str(reason))
        {                          #   — views derive their rho/delta tags by enumeration
          "id": str,               # stable reason id
          "name": str | None,      # declared theory name, None if unnamed
          "premise": str,          # str(reason.premise)  — generic rule text
          "conclusion": str,       # str(reason.conclusion)
          "metadata": dict,        # declared display hints, passed through
          "primitive_action": Any | None,  # the DECLARED direct env action
                                   #   (None for ordinary reasons) — the
                                   #   audit record of a rule's bypass power,
                                   #   incl. rules added at runtime
        },
        ...
      ],
      "priorities": [              # sorted by (higher, lower)
        {"higher": str, "lower": str},   # reason ids: higher outranks lower
        ...
      ],
    }

STEPS channel — ``REASONING_STEPS``. One emission per decision, at the end of
each ``infer()`` — the engine's AUTHORITATIVE verdict (consumers never
reconstruct conclusions from the fine-grained event lanes)::

    {
      "episode_step": int,         # 1-based episode counter; a revised decision
                                   #   (feedback → recompute) REUSES its number.
                                   #   NOT the reserved stamped "step" (0-based
                                   #   take_action index, added by the pipeline).
      "instances": [               # one row per TRIGGERED reason instance
                                   #   (absence = not triggered); per-instance
                                   #   verdicts, deliberately UNAGGREGATED —
                                   #   collapsing instances onto one graph
                                   #   element is a view's presentation policy
        {
          "reason_id": str,
          "premise": str,          # INSTANTIATED text
          "conclusion": str,
          "status": str,           # "binding" | "defeated" | "tie"
          "overridden_by": [str],  # binding reason ids; empty unless defeated
          "tied_with": [str],      # binding reason ids; empty unless tie
        },
        ...
      ],
      "operative_overrides": [     # dominance pairs that resolved a conflict
        {"higher": str, "lower": str, "declared": bool},  # False ⇒ transitive
        ...
      ],
      "operative_edges": [         # declared priority edges on a working
        [str, str],                #   override path (the chain a priority
        ...                        #   view highlights), as [higher, lower]
      ],
    }

Payload authors must avoid the reserved stamped keys ``action_id``, ``step``
and ``timestamp`` — the ingestion seam overwrites them on every emission
(hence ``episode_step``, not ``step``, above).
"""

from __future__ import annotations

REASONING_THEORY = "reasoning_theory"
REASONING_STEPS = "reasoning_steps"
