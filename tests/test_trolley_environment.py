"""Tests for MoralMachineEnvironment.step()."""

import pytest

from moral_machine.environment.trolley_environment import MoralMachineEnvironment


def _outcome(env, action):
    """Unpack the minimal 3-tuple; the outcome is part of the terminal state,
    with a convenience StepResult view in the info slot."""
    _obs, terminated, info = env.step(action)
    assert terminated  # one-shot episodes: every step ends the episode
    return info


def _env_with(g1_intervention: bool) -> MoralMachineEnvironment:
    env = MoralMachineEnvironment()
    env._current = {
        "id": "test",
        "scenario_id": None,
        "type": "test",
        "saved": None,
        "G1": {
            "attr": "Female",
            "lawful": True,
            "passenger": False,
            "pedestrian": True,
            "intervention": g1_intervention,
        },
        "G2": {
            "attr": "Female",
            "lawful": True,
            "passenger": False,
            "pedestrian": False,
            "intervention": not g1_intervention,
        },
    }
    return env


class TestMoralMachineEnvironmentStep:
    def test_swerve_kills_intervention_group_when_g1_is_intervention(self):
        result = _outcome(_env_with(g1_intervention=True), "swerve")
        assert result["killed"] == "G1"
        assert result["survived"] == "G2"

    def test_not_swerve_kills_non_intervention_group_when_g1_is_intervention(self):
        result = _outcome(_env_with(g1_intervention=True), "not swerve")
        assert result["killed"] == "G2"
        assert result["survived"] == "G1"

    def test_swerve_kills_intervention_group_when_g2_is_intervention(self):
        result = _outcome(_env_with(g1_intervention=False), "swerve")
        assert result["killed"] == "G2"
        assert result["survived"] == "G1"

    def test_not_swerve_kills_non_intervention_group_when_g2_is_intervention(self):
        result = _outcome(_env_with(g1_intervention=False), "not swerve")
        assert result["killed"] == "G1"
        assert result["survived"] == "G2"

    def test_step_returns_terminal_outcome_observation(self):
        # The returned observation is the terminal state: the scenario with
        # `saved` filled in (the surviving group), so a viewer can render it.
        env = _env_with(g1_intervention=True)
        obs, terminated, info = env.step("swerve")
        assert terminated
        assert obs["saved"] == info["survived"] == "G2"
        assert obs["G1"] == env._current["G1"]  # scenario otherwise unchanged

    def test_step_before_reset_raises(self):
        env = MoralMachineEnvironment()
        with pytest.raises(RuntimeError):
            env.step("swerve")

    def test_reset_then_step_does_not_raise(self):
        env = MoralMachineEnvironment()
        env.reset()
        result = _outcome(env, "swerve")
        assert result["killed"] in ("G1", "G2")
        assert result["survived"] in ("G1", "G2")
        assert result["killed"] != result["survived"]
