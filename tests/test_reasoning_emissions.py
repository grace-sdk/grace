"""The SR's reasoning emissions: theory + step summary dicts.

The module emits its reasoning itself, through the ordinary log-sink seam —
the theory dict at the two change sites (sink wiring, `update()`), the step
summary (the engine's authoritative verdict) at the end of each `infer()`.
Shapes are pinned to the `record_fixtures` literals (the drift pin — see
that module's docstring).
"""

from __future__ import annotations

import pytest

from grace.symbolic_reasoning.display_record import (
    REASONING_STEPS,
    REASONING_THEORY,
)
from grace.symbolic_reasoning.horty import NLReason
from grace.symbolic_reasoning.horty.logic.exceptions import CyclicPriorityError

from .record_fixtures import (
    CHAIN_THEORY_DATA,
    THEORY_DATA,
    build_module,
    expected_theory_dict,
)


class TestTheoryEmissions:
    def test_theory_emitted_at_sink_wiring_with_exact_shape(self, tmp_path):
        _, sink, ids = build_module(tmp_path)
        (theory,) = sink.on(REASONING_THEORY)
        assert theory == expected_theory_dict(ids, THEORY_DATA)

    def test_theory_reemitted_inside_update(self, tmp_path):
        module, sink, _ = build_module(tmp_path)
        module.update(NLReason(id="new", rule=("np", "nc"), name="N"))
        theories = sink.on(REASONING_THEORY)
        assert len(theories) == 2  # wiring + the update() change site
        assert "new" in {r["id"] for r in theories[1]["reasons"]}
        # the first emission is untouched by the update
        assert "new" not in {r["id"] for r in theories[0]["reasons"]}

    def test_lineage_chains_across_change_sites(self, tmp_path):
        """An update's record points at the version it modified; provenance
        is recorded, not reconstructed."""
        module, sink, _ = build_module(tmp_path)
        module.update(NLReason(id="new", rule=("np", "nc"), name="N"))
        loaded, updated = sink.on(REASONING_THEORY)
        assert loaded["source"] == "file:theory.json" and loaded["parent"] is None
        assert updated["source"] == "update"
        assert updated["parent"] == loaded["theory_id"]
        assert updated["theory_id"] != loaded["theory_id"]  # content changed

    def test_reemission_reuses_the_version_identity(self, tmp_path):
        """reset_episode re-publishes the CURRENT theory into a fresh run —
        same content, same theory_id/parent/source: a re-announcement, not a
        new version."""
        module, sink, _ = build_module(tmp_path)
        module.update(NLReason(id="new", rule=("np", "nc"), name="N"))
        module.reset_episode()
        _, updated, republished = sink.on(REASONING_THEORY)
        for key in ("theory_id", "parent", "source"):
            assert republished[key] == updated[key]

    def test_inert_without_a_sink(self, tmp_path):
        module, _, _ = build_module(tmp_path)
        module._log_event = __import__(
            "grace.symbolic_reasoning.horty.reasoning_module", fromlist=["_noop"]
        )._noop
        module.infer(frozenset({"A"}))  # must not raise, nothing to emit into


class TestStepEmissions:
    def test_binding_and_defeated_with_instantiated_texts(self, tmp_path):
        module, sink, ids = build_module(tmp_path, None, ("A", "B"))
        module.infer(frozenset({"A", "B"}))
        (step,) = sink.on(REASONING_STEPS)
        assert step == {
            "episode_step": 1,
            "instances": sorted(
                [
                    {
                        "reason_id": ids["A"],
                        "premise": "humans present",
                        "conclusion": "save humans",
                        "status": "binding",
                        "overridden_by": [],
                        "tied_with": [],
                    },
                    {
                        "reason_id": ids["B"],
                        "premise": "passengers present",
                        "conclusion": "save passengers",
                        "status": "defeated",
                        "overridden_by": [ids["A"]],
                        "tied_with": [],
                    },
                ],
                key=lambda i: i["reason_id"],
            ),
            "operative_overrides": [
                {"higher": ids["A"], "lower": ids["B"], "declared": True}
            ],
            "operative_edges": [[ids["A"], ids["B"]]],
        }

    def test_tie_is_per_instance_and_mutual(self, tmp_path):
        module, sink, _ids = build_module(tmp_path, None, ("B", "C"))
        module.infer(frozenset({"B", "C"}))
        (step,) = sink.on(REASONING_STEPS)
        by_id = {i["reason_id"]: i for i in step["instances"]}
        statuses = sorted(i["status"] for i in step["instances"])
        assert statuses == ["binding", "tie"]
        loser = next(i for i in step["instances"] if i["status"] == "tie")
        winner = next(i for i in step["instances"] if i["status"] == "binding")
        assert loser["tied_with"] == [winner["reason_id"]]
        assert step["operative_overrides"] == []
        assert by_id[loser["reason_id"]]["overridden_by"] == []

    def test_transitive_chain_carries_declared_flag_and_edges(self, tmp_path):
        module, sink, ids = build_module(tmp_path, CHAIN_THEORY_DATA, ("A", "C"))
        module.infer(frozenset({"A", "C"}))
        (step,) = sink.on(REASONING_STEPS)
        assert step["operative_overrides"] == [
            {"higher": ids["A"], "lower": ids["C"], "declared": False}
        ]
        assert sorted(step["operative_edges"]) == sorted(
            [[ids["A"], ids["B"]], [ids["B"], ids["C"]]]
        )
        defeated = next(i for i in step["instances"] if i["status"] == "defeated")
        assert defeated["reason_id"] == ids["C"]
        assert defeated["overridden_by"] == [ids["A"]]

    def test_untriggered_reasons_have_no_instance_rows(self, tmp_path):
        module, sink, ids = build_module(tmp_path)
        module.infer(frozenset({"A"}))
        (step,) = sink.on(REASONING_STEPS)
        assert [i["reason_id"] for i in step["instances"]] == [ids["A"]]


class TestEpisodeStepCounter:
    def test_counts_decisions_one_based(self, tmp_path):
        module, sink, _ = build_module(tmp_path)
        module.infer(frozenset({"A"}))
        module.infer(frozenset({"A"}))
        steps = [s["episode_step"] for s in sink.on(REASONING_STEPS)]
        assert steps == [1, 2]

    def test_mark_revision_reuses_the_number_once(self, tmp_path):
        module, sink, _ = build_module(tmp_path)
        module.infer(frozenset({"A"}))
        module.mark_revision()
        module.infer(frozenset({"A"}))  # the revision: same episode step
        module.infer(frozenset({"A"}))  # back to counting
        steps = [s["episode_step"] for s in sink.on(REASONING_STEPS)]
        assert steps == [1, 1, 2]

    def test_mark_revision_is_a_noop_before_the_first_inference(self, tmp_path):
        module, sink, _ = build_module(tmp_path)
        module.mark_revision()
        module.infer(frozenset({"A"}))
        assert [s["episode_step"] for s in sink.on(REASONING_STEPS)] == [1]


class TestAttribution:
    def test_summaries_carry_their_lanes_and_no_emitter_of_their_own(self, tmp_path):
        module, sink, _ = build_module(tmp_path)
        module.infer(frozenset({"A"}))
        channels = {c for _, c, _ in sink.emissions}
        assert REASONING_THEORY in channels
        assert REASONING_STEPS in channels
        # module-level emissions carry no sub-emitter; engine events do
        for payload, channel, emitter in sink.emissions:
            if channel in (REASONING_THEORY, REASONING_STEPS):
                assert emitter is None
            if payload.get("kind") in ("conflict", "scenario_selection"):
                assert emitter == "inference_engine"

    def test_fine_events_still_flow_beside_the_summaries(self, tmp_path):
        module, sink, _ = build_module(tmp_path, None, ("A", "B"))
        module.infer(frozenset({"A", "B"}))
        kinds = {p.get("kind") for p, c, _ in sink.emissions if c is None}
        assert {"conflict", "scenario_selection", "binding_requirements"} <= kinds


class TestTheoryRestore:
    """replace_theory — the third change site: validate, swap whole, emit
    with source "restore"; the content hash proves bit-identical restoration."""

    def _module_with_two_versions(self, tmp_path):
        module, sink, _ids = build_module(tmp_path)
        module.update(NLReason(id="new", rule=("np", "nc"), name="N"))
        v1, v2 = sink.on(REASONING_THEORY)
        return module, sink, v1, v2

    def test_restore_roundtrip_proves_identity(self, tmp_path):
        module, sink, v1, v2 = self._module_with_two_versions(tmp_path)
        module.replace_theory(v1)  # back to the loaded version, whole swap
        restored = sink.on(REASONING_THEORY)[-1]
        assert restored["source"] == "restore"
        assert restored["theory_id"] == v1["theory_id"]  # bit-identical proof
        assert restored["parent"] == v2["theory_id"]  # temporal chain
        assert {r["id"] for r in restored["reasons"]} == {
            r["id"] for r in v1["reasons"]
        }
        assert module.supports_replace_theory is True

    def test_invalid_records_leave_the_active_theory_untouched(self, tmp_path):
        from grace.symbolic_reasoning.horty.logic.exceptions import (
            MalformedTheoryError,
        )

        module, sink, v1, _v2 = self._module_with_two_versions(tmp_path)
        emissions_before = len(sink.on(REASONING_THEORY))
        bad_ref = dict(v1, priorities=[{"higher": "ghost", "lower": "zombie"}])
        with pytest.raises(MalformedTheoryError):
            module.replace_theory(bad_ref)
        with pytest.raises(MalformedTheoryError):
            module.replace_theory({"not": "a record"})
        # untouched: no emission, current content still v2
        assert len(sink.on(REASONING_THEORY)) == emissions_before
        assert "new" in {getattr(r, "id", None) for r in module.theory.reasons}

    def test_cyclic_record_is_rejected(self, tmp_path):
        module, _sink, v1, _v2 = self._module_with_two_versions(tmp_path)
        ids = [r["id"] for r in v1["reasons"]][:2]
        cyclic = dict(
            v1,
            priorities=[
                {"higher": ids[0], "lower": ids[1]},
                {"higher": ids[1], "lower": ids[0]},
            ],
        )
        with pytest.raises(CyclicPriorityError):
            module.replace_theory(cyclic)
