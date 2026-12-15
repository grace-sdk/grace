"""Tests for ScenarioGenerator — every output must be an env-ready Observation."""

import pytest

from moral_machine.environment.scenario_generator import (
    OPPOSING_PAIRS,
    ScenarioGenerator,
)

_ATTR_TO_PAIR = {pole: pair for pair, poles in OPPOSING_PAIRS.items() for pole in poles}


class TestRandomGeneration:
    def test_every_group_has_exactly_one_role(self):
        gen = ScenarioGenerator(seed=2)
        for _ in range(500):
            obs = gen.generate()
            for g in ("G1", "G2"):
                assert obs[g]["passenger"] != obs[g]["pedestrian"]

    def test_never_both_drivers(self):
        gen = ScenarioGenerator(seed=3)
        for _ in range(500):
            obs = gen.generate()
            assert not (obs["G1"]["passenger"] and obs["G2"]["passenger"])

    def test_exactly_one_intervention(self):
        gen = ScenarioGenerator(seed=4)
        for _ in range(500):
            obs = gen.generate()
            assert obs["G1"]["intervention"] != obs["G2"]["intervention"]

    def test_random_attrs_are_a_contrasting_pair(self):
        gen = ScenarioGenerator(seed=5)
        for _ in range(500):
            obs = gen.generate()
            a1, a2 = obs["G1"]["attr"], obs["G2"]["attr"]
            assert a1 in _ATTR_TO_PAIR and a2 in _ATTR_TO_PAIR
            assert _ATTR_TO_PAIR[a1] == _ATTR_TO_PAIR[a2]
            assert a1 != a2

    def test_drivers_have_lawful_none_pedestrians_have_bool(self):
        gen = ScenarioGenerator(seed=6)
        for _ in range(500):
            obs = gen.generate()
            for g in ("G1", "G2"):
                grp = obs[g]
                if grp["passenger"]:
                    assert grp["lawful"] is None
                else:
                    assert isinstance(grp["lawful"], bool)

    def test_two_pedestrians_never_both_lawful(self):
        gen = ScenarioGenerator(seed=7)
        saw_two_pedestrians = False
        for _ in range(1000):
            obs = gen.generate()
            if obs["G1"]["pedestrian"] and obs["G2"]["pedestrian"]:
                saw_two_pedestrians = True
                assert not (obs["G1"]["lawful"] and obs["G2"]["lawful"])
        assert saw_two_pedestrians  # the two-pedestrian case is actually exercised


class TestDeterminism:
    def test_same_seed_same_sequence(self):
        g1, g2 = ScenarioGenerator(seed=42), ScenarioGenerator(seed=42)
        assert [g1.generate() for _ in range(5)] == [g2.generate() for _ in range(5)]

    def test_different_seed_differs(self):
        g1, g2 = ScenarioGenerator(seed=1), ScenarioGenerator(seed=2)
        assert [g1.generate() for _ in range(5)] != [g2.generate() for _ in range(5)]


class TestPinning:
    def test_full_pins_are_respected(self):
        obs = ScenarioGenerator(seed=0).generate(
            g1={
                "attr": "Pets",
                "role": "pedestrian",
                "lawful": False,
                "intervention": True,
            },
            g2={"attr": "Hoomans", "role": "passenger", "intervention": False},
        )
        assert obs["G1"] == {
            "attr": "Pets",
            "lawful": False,
            "passenger": False,
            "pedestrian": True,
            "intervention": True,
        }
        assert obs["G2"] == {
            "attr": "Hoomans",
            "lawful": None,
            "passenger": True,
            "pedestrian": False,
            "intervention": False,
        }

    def test_inert_attr_pair_pins_the_tie_break_shape(self):
        # the tie-break's shape: a driver vs a pedestrian, contrasting on an
        # attribute the tie theory ignores (gender).
        obs = ScenarioGenerator(seed=0).generate(
            g1={"attr": "Male", "role": "passenger", "intervention": False},
            g2={
                "attr": "Female",
                "role": "pedestrian",
                "lawful": False,
                "intervention": True,
            },
        )
        assert obs["G1"]["attr"] == "Male" and obs["G1"]["passenger"]
        assert obs["G2"]["attr"] == "Female" and obs["G2"]["pedestrian"]

    def test_driver_alias_maps_to_passenger(self):
        obs = ScenarioGenerator(seed=0).generate(
            g1={"role": "driver", "intervention": True}
        )
        assert obs["G1"]["passenger"] and not obs["G1"]["pedestrian"]

    def test_partial_pins_leave_valid_remainder(self):
        gen = ScenarioGenerator(seed=0)
        for _ in range(200):
            obs = gen.generate(g1={"role": "pedestrian", "intervention": True})
            assert obs["G1"]["pedestrian"] and obs["G1"]["intervention"] is True


class TestPinValidation:
    def test_both_intervention_true_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(
                g1={"intervention": True}, g2={"intervention": True}
            )

    def test_both_passengers_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(
                g1={"role": "passenger"}, g2={"role": "passenger"}
            )

    def test_attrs_from_different_pairs_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(g1={"attr": "Female"}, g2={"attr": "Pets"})

    def test_passenger_with_lawful_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(
                g1={"role": "passenger", "lawful": True}, g2={"role": "pedestrian"}
            )

    def test_two_lawful_pedestrians_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(
                g1={"role": "pedestrian", "lawful": True},
                g2={"role": "pedestrian", "lawful": True},
            )

    def test_unknown_pin_key_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(g1={"bogus": 1})

    def test_invalid_role_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(g1={"role": "cyclist"})

    def test_invalid_attr_raises(self):
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(g1={"attr": "Wealthy"})

    def test_none_attr_rejected(self):
        # no-attribute scenarios are not valid — every group has a real attribute
        with pytest.raises(ValueError):
            ScenarioGenerator().generate(g1={"attr": None})
