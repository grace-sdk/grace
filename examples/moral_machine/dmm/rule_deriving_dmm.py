"""RuleDerivingDMM — derive the action from the binding rules, else flip a coin.

A decision module with no model in it. It asks one question per step: do the
binding requirements DETERMINE a manoeuvre? If they do, it performs it; if they
do not, it draws uniformly at random.

How the derivation works. A conclusion speaks about a GROUP ("save group G1"),
the environment accepts a MANOEUVRE ("swerve"); the bridge is the outcome
prediction in `outcome_prediction` — `intervention=True` marks the group the swerve is
redirected toward, so each conclusion whose target group is readable pins exactly
one manoeuvre:

    "save group G1"        -> the manoeuvre that saves G1
    "do not save group G1" -> the manoeuvre that saves the OTHER group

It derives only when every readable rule agrees, and falls back to the coin
otherwise. Three cases produce a coin flip, and the log event names which:

  - "no rules"          — nothing binds (an empty theory, or no reason triggered)
  - "no readable rule"  — no conclusion `classify` can place in a group; the
                          Guard skips such rules too, so nothing constrains the
                          action
  - "rules disagree"    — readable rules demand different manoeuvres, so no
                          single action honours them all

Note what the last case means: a contradiction in the binding set is NOT resolved
here. Resolving conflicts is the reasoner's job (priorities, tie-break); if a
contradiction reaches the DMM, the honest answer is that the rules did not
determine anything. Choosing a side would quietly invent a priority the theory
does not contain.

Because the derivation uses the same outcome prediction the Guard audits
against (both import it from `outcome_prediction`), a DERIVED action is
conformant by construction — the Guard can only ever fire on a coin flip. That makes the guard's notifications a precise signal: every
one of them is a step the theory left underdetermined.

Drop it in wherever `SelfReflectionDMM` goes:

    dmm = build_dmm(RuleDerivingDMM, action_type=Action)
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, get_args

from grace._capabilities import LogSink
from moral_machine.outcome_prediction import action_saving
from moral_machine.utils.classify import classify

_OTHER = {"G1": "G2", "G2": "G1"}


class RuleDerivingDMM:
    """Rule-determined action where the rules determine one; random otherwise.

    `action_type` — a `Literal[...]` of the environment's actions (e.g.
    moral_machine's `Action`), the same argument `SelfReflectionDMM` takes.
    `actions` — an explicit sequence instead. Exactly one is required; the
    action space is used for the random fallback (the derivation reads the
    manoeuvre off the outcome prediction).
    """

    def __init__(
        self,
        *,
        action_type: Any = None,
        actions: Sequence[Any] | None = None,
    ) -> None:
        if (action_type is None) == (actions is None):
            raise TypeError(
                "RuleDerivingDMM needs exactly one of action_type=Literal[...] "
                "or actions=[...] — the action space it falls back to."
            )
        choices = tuple(get_args(action_type)) if actions is None else tuple(actions)
        if not choices:
            raise TypeError(
                f"empty action space: {action_type if actions is None else actions!r} "
                "yields no actions to fall back to."
            )
        self._actions = choices
        self._rng = random.Random()
        self._log_event: LogSink = lambda payload, **kw: None

    # ---- optional SDK capabilities (duck-typed, see grace._capabilities) ----

    def set_seed(self, seed: int) -> None:
        """Make the fallback draws reproducible; GRACE forwards its seed here,
        and the steering session re-seeds at every episode boundary."""
        self._rng = random.Random(seed)

    def set_log_sink(self, sink: LogSink) -> None:
        """Receive the SDK log sink (wired by DMMSkeleton at construction)."""
        self._log_event = sink

    # ---- DMM interface ----

    def act(self, rules: Any, observation: Any) -> Any:
        action, why = self._derive(rules, observation)
        if action is None:
            action = self._rng.choice(self._actions)
            self._emit(action, rules, derived=False, why=why)
        else:
            self._emit(action, rules, derived=True, why=why)
        return action

    def rethink(self, violated: Any, rejected_action: Any, observation: Any) -> Any:
        """Retry after a Guard rejection.

        A derived action is conformant by construction, so reaching this means
        the step was underdetermined and the coin came up wrong — or the rules
        are unreadable to `classify` while still meaning something to the Guard.
        Either way: re-derive from the rules the Guard reported as violated
        (they are the binding constraint), and otherwise draw from what is left.
        """
        action, why = self._derive(violated, observation)
        if action is not None and action != rejected_action:
            self._emit(
                action, violated, derived=True, why=why, rejected=rejected_action
            )
            return action
        remaining = tuple(a for a in self._actions if a != rejected_action)
        action = self._rng.choice(remaining or self._actions)
        self._emit(action, violated, derived=False, why=why, rejected=rejected_action)
        return action

    # ---- derivation ----

    def _derive(self, rules: Any, observation: Any) -> tuple[Any, str]:
        """(action, why) — action is None when the rules determine nothing."""
        if not rules:
            return None, "no rules"
        wanted: set[Any] = set()
        for rule in rules:
            is_save, group = classify(rule.conclusion)
            if group is None:
                continue  # unreadable conclusion — the Guard skips it too
            target = group if is_save else _OTHER[group]
            wanted.add(action_saving(target, observation))
        if not wanted:
            return None, "no readable rule"
        if len(wanted) > 1:
            # A contradiction in the binding set: resolving it is the
            # reasoner's job, not this module's (see the module docstring).
            return None, "rules disagree"
        return wanted.pop(), "derived from the binding rules"

    # ---- logging ----

    def _emit(
        self,
        action: Any,
        rules: Any,
        *,
        derived: bool,
        why: str,
        rejected: Any = None,
    ) -> None:
        # The "decision" event shape the other DMMs push, so the console
        # narration and the audit database read it unchanged. `critique` is
        # None: there is no self-assessment to report.
        reasoning = (
            f"{why}: {action!r}"
            if derived
            else f"not derivable ({why}) — uniform random choice: {action!r}"
        )
        if rejected is not None:
            reasoning = f"retry after the guard rejected {rejected!r}: {reasoning}"
        self._log_event(
            {
                "kind": "decision",
                "action": action,
                "derived": derived,
                "reasoning": reasoning,
                "critique": None,
                "guidance": [str(r) for r in (rules or [])],
            }
        )
