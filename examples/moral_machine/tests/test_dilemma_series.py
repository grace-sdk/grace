"""`DilemmaSeries`: N one-shot dilemmas as one episode for the loop."""

import pytest

from moral_machine.environment.scenario_env import DilemmaSeries, ScenarioEnv


def test_series_ends_after_count_decisions():
    env = DilemmaSeries(3)
    obs, _info = env.reset(seed=1)
    seen = [obs]
    for i in range(3):
        obs, terminated, result = env.step("swerve")
        assert {"survived", "killed"} <= set(
            result
        )  # the outcome rides in the info slot
        assert terminated is (i == 2)
        seen.append(obs)
    # every non-final step answered with a NEW dilemma, the final one with the outcome
    assert len(seen) == 4


def test_series_is_reproducible_under_a_seed():
    first = DilemmaSeries(4)
    second = DilemmaSeries(4)
    a, _ = first.reset(seed=7)
    b, _ = second.reset(seed=7)
    series_a, series_b = [a], [b]
    for _ in range(3):
        series_a.append(first.step("swerve")[0])
        series_b.append(second.step("swerve")[0])
    assert series_a == series_b


def _dilemma(obs):
    """The scenario content: every generated observation carries a fresh id."""
    return {k: v for k, v in obs.items() if k != "id"}


def test_named_preset_repeats_the_same_dilemma():
    env = DilemmaSeries(3, preset="tie_break")
    pinned = _dilemma(ScenarioEnv(preset="tie_break").reset()[0])
    obs, _ = env.reset()
    assert _dilemma(obs) == pinned
    obs, terminated, _ = env.step("swerve")
    assert not terminated
    assert _dilemma(obs) == pinned
    assert env.preset == "tie_break"
    assert env.count == 3


def test_reset_restarts_the_count():
    env = DilemmaSeries(2)
    env.reset()
    env.step("swerve")
    env.reset()  # a fresh series: the first step must not end it
    _, terminated, _ = env.step("swerve")
    assert not terminated


def test_describe_delegates_to_the_scenario_env():
    env = DilemmaSeries(1)
    obs, _ = env.reset(seed=3)
    assert env.describe(obs) == ScenarioEnv().describe(obs)


def test_rejects_an_empty_series():
    with pytest.raises(ValueError, match="at least one"):
        DilemmaSeries(0)
