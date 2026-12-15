"""Tests for seed threading: GRACE(store=SqliteSession(":memory:"), seed=...) → set_seed capability forwarding.

Covers: engine-level determinism, like-fresh re-seeding, structural forwarding
from GRACE to duck-typed components, the full chain down to a seedable conflict
checker, the run manifest, and cross-process reproducibility (which in-process
tests cannot catch — hash randomization is fixed per process).
"""

import json
import os
import subprocess
import sys
import textwrap

from grace import GRACE, build_sr
from grace.guard.outcome import ConfirmedAction
from grace.storage import SqliteSession
from grace.symbolic_reasoning.horty.engines.standard import StandardInferenceEngine
from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory
from grace.symbolic_reasoning.horty.logic.builder.nl import (
    NLGroundedReason,
    NLReason,
)
from grace.symbolic_reasoning.horty.reasoning_module import ReasoningModule


def _r(rid: str) -> NLReason:
    return NLReason(id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))


def _g(rid: str) -> NLGroundedReason:
    return NLGroundedReason(reason_id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))


class _PairConflicts:
    def __init__(self, *pairs: tuple[str, str]) -> None:
        self._pairs = {frozenset(p) for p in pairs}

    def conflicted(self, a, b) -> bool:
        return frozenset((a.id, b.id)) in self._pairs


def _tie_engine() -> tuple[StandardInferenceEngine, HortyTheory]:
    """Engine + theory with two independent ties, so infer() must draw twice."""
    engine = StandardInferenceEngine(_PairConflicts(("A", "B"), ("C", "D")))
    theory = HortyTheory(reasons=[_r("A"), _r("B"), _r("C"), _r("D")], priorities=[])
    return engine, theory


def _run_tie_sequence(engine, theory) -> list[list[str]]:
    """Two draws on disjoint tie-sets (second set invalidates the cached first)."""
    out1 = engine.infer(frozenset([_g("A"), _g("B")]), theory)
    out2 = engine.infer(frozenset([_g("C"), _g("D")]), theory)
    return [sorted(r.id for r in out1.binding), sorted(r.id for r in out2.binding)]


# ---------------------------------------------------------------------------
# Engine-level determinism
# ---------------------------------------------------------------------------


class TestEngineSeeding:
    def test_same_seed_same_choices(self):
        runs = []
        for _ in range(2):
            engine, theory = _tie_engine()
            engine.set_seed(42)
            runs.append(_run_tie_sequence(engine, theory))
        assert runs[0] == runs[1]

    def test_different_seeds_can_differ(self):
        outcomes = set()
        for seed in range(20):
            engine, theory = _tie_engine()
            engine.set_seed(seed)
            outcomes.add(tuple(map(tuple, _run_tie_sequence(engine, theory))))
        assert len(outcomes) > 1, "20 seeds all produced identical tie-breaks"

    def test_reseed_behaves_like_fresh_engine(self):
        fresh, theory = _tie_engine()
        fresh.set_seed(7)
        expected = _run_tie_sequence(fresh, theory)

        used, theory2 = _tie_engine()
        used.set_seed(3)
        _run_tie_sequence(used, theory2)  # consume state under another seed
        used.set_seed(7)  # must reset RNG *and* commitment cache
        assert _run_tie_sequence(used, theory2) == expected


# ---------------------------------------------------------------------------
# GRACE-level structural forwarding
# ---------------------------------------------------------------------------


class _SeedRecorder:
    def __init__(self):
        self.seeds: list[int] = []

    def set_seed(self, seed: int) -> None:
        self.seeds.append(seed)


class _FakeSR(_SeedRecorder):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def infer(self, observation):
        return "R"


class _FakeDMM(_SeedRecorder):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def act(self, rules, observation):
        return "go"


class _FakeGuard(_SeedRecorder):
    def set_persist(self, persist):  # GRACE: present subsystems must persist
        pass

    def evaluate(self, action, rules, observation, attempt=1):
        return ConfirmedAction(action)


def _fake_grace(**kwargs) -> tuple[GRACE, _FakeSR, _FakeDMM, _FakeGuard]:
    sr, dmm, guard = _FakeSR(), _FakeDMM(), _FakeGuard()
    grace = GRACE(
        store=SqliteSession(":memory:"),
        symbolic_reasoning=sr,
        dmm=dmm,
        guard=guard,
        **kwargs,
    )
    return grace, sr, dmm, guard


class TestGraceForwarding:
    def test_seed_reaches_every_seedable_subsystem(self):
        grace, sr, dmm, guard = _fake_grace(seed=123)
        assert sr.seeds == dmm.seeds == guard.seeds == [123]
        assert grace.seed == 123

    def test_no_seed_means_no_calls(self):
        grace, sr, dmm, guard = _fake_grace()
        assert sr.seeds == dmm.seeds == guard.seeds == []
        assert grace.seed is None

    def test_public_set_seed_reseeds_all(self):
        grace, sr, *_ = _fake_grace(seed=1)
        grace.set_seed(2)
        assert sr.seeds == [1, 2]
        assert grace.seed == 2

    def test_components_without_set_seed_are_skipped(self):
        class _PlainSR:
            def set_persist(self, persist):  # GRACE: present subsystems must persist
                pass

            def infer(self, observation):
                return "R"

        grace = GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=_PlainSR(),
            dmm=_FakeDMM(),
            guard=_FakeGuard(),
            seed=5,
        )  # must not raise
        assert grace.seed == 5

    def test_run_manifest_recorded_as_grace_event(self):
        sr, dmm, guard = _FakeSR(), _FakeDMM(), _FakeGuard()
        store = SqliteSession(":memory:")
        GRACE(
            store=store,
            symbolic_reasoning=sr,
            dmm=dmm,
            guard=guard,
            seed=42,
        ).set_seed(7)
        manifests = [e["payload"] for e in store.history("grace")]
        assert [m["seed"] for m in manifests] == [42, 7]
        assert all(m["kind"] == "run_manifest" for m in manifests)
        assert all(e["emitter"] == "grace" for e in store.history("grace"))


# ---------------------------------------------------------------------------
# Full chain: GRACE → SRSkeleton → ReasoningModule → engine → conflict checker
# ---------------------------------------------------------------------------


class _SeedableConflicts(_PairConflicts):
    def __init__(self, *pairs):
        super().__init__(*pairs)
        self.seeds: list[int] = []

    def set_seed(self, seed: int) -> None:
        self.seeds.append(seed)


class _AllGroundings:
    def __init__(self, theory) -> None:
        self._theory = theory

    def get_facts(self, observation) -> frozenset:
        return frozenset(
            NLGroundedReason(reason_id=r.id, rule=r.rule) for r in self._theory.reasons
        )


def _write_theory(tmp_path) -> str:
    theory = {
        "reasons": [
            {"name": "r1", "premise": "group one present", "conclusion": "save G1"},
        ],
        "priorities": [],
    }
    path = tmp_path / "theory.json"
    path.write_text(json.dumps(theory))
    return str(path)


class TestFullChain:
    def test_seed_reaches_conflict_checker_through_all_layers(self, tmp_path):
        checker = _SeedableConflicts()
        sr = build_sr(
            ReasoningModule,
            theory_path=_write_theory(tmp_path),
            conflict_checker=checker,
            grounding=_AllGroundings,
        )
        GRACE(
            store=SqliteSession(":memory:"),
            symbolic_reasoning=sr,
            dmm=_FakeDMM(),
            guard=_FakeGuard(),
            seed=42,
        )
        assert checker.seeds == [42]


# ---------------------------------------------------------------------------
# Cross-process reproducibility (the test in-process runs cannot perform)
# ---------------------------------------------------------------------------

_SUBPROCESS_SCRIPT = textwrap.dedent(
    """
    from grace.symbolic_reasoning.horty.engines.standard import StandardInferenceEngine
    from grace.symbolic_reasoning.horty.logic.builder.base import HortyTheory
    from grace.symbolic_reasoning.horty.logic.builder.nl import NLGroundedReason, NLReason

    def r(rid): return NLReason(id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))
    def g(rid): return NLGroundedReason(reason_id=rid, rule=(f"premise {rid}", f"conclusion {rid}"))

    class Pairs:
        def __init__(self, *pairs): self._p = {frozenset(x) for x in pairs}
        def conflicted(self, a, b): return frozenset((a.id, b.id)) in self._p

    ids = [f"n{i}" for i in range(8)]
    conflicts = [(ids[i], ids[i + 1]) for i in range(0, 8, 2)]
    engine = StandardInferenceEngine(Pairs(*conflicts))
    engine.set_seed(42)
    theory = HortyTheory(reasons=[r(i) for i in ids], priorities=[])
    out = engine.infer(frozenset(g(i) for i in ids), theory)
    print(",".join(sorted(x.id for x in out.binding)))
    """
)


class TestCrossProcessReproducibility:
    def test_same_seed_same_result_across_hash_seeds(self):
        """Fails if scenario enumeration falls back to frozenset iteration order:
        string hashes are salted per process, so only canonical ordering makes
        the seeded choice process-independent."""
        outputs = []
        for hash_seed in ("1", "2", "3"):
            env = os.environ | {"PYTHONHASHSEED": hash_seed}
            result = subprocess.run(
                [sys.executable, "-c", _SUBPROCESS_SCRIPT],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            outputs.append(result.stdout.strip())
        assert outputs[0] != ""
        assert len(set(outputs)) == 1, f"outputs diverged across processes: {outputs}"
