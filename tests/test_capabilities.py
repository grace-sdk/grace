"""The two capability helpers every capability check goes through:
`call_hook` (missing is harmless — skip) and `supports` (someone depends on
it — ask first; `require` = a consumer that always needs it)."""

from __future__ import annotations

import pytest

from grace import UnsupportedCapabilityError, build_dmm
from grace._capabilities import call_hook, require, seed_components, supports


class _Hooked:
    def __init__(self) -> None:
        self.calls: list = []

    def set_seed(self, seed: int) -> None:
        self.calls.append(("seed", seed))

    def begin_action(self, action_id: str, step: int) -> None:
        self.calls.append(("begin", action_id, step))


class TestCallHook:
    def test_calls_when_present(self):
        c = _Hooked()
        call_hook(c, "begin_action", "a1", 3)
        assert c.calls == [("begin", "a1", 3)]

    def test_skips_silently_when_absent(self):
        call_hook(object(), "begin_action", "a1", 3)  # no error, nothing to do

    def test_skips_none_components(self):
        call_hook(None, "begin_action", "a1", 3)  # an absent optional subsystem

    def test_skips_non_callable_attributes(self):
        class _Opted:
            set_seed = None

        call_hook(_Opted(), "set_seed", 1)

    def test_seed_components_is_the_set_seed_hook(self):
        a, b = _Hooked(), object()
        seed_components(7, a, b)
        assert a.calls == [("seed", 7)]


class TestSupports:
    def test_method_present_no_veto(self):
        class _C:
            def update(self, r):
                pass

        assert supports(_C(), "update") is True

    def test_method_absent(self):
        assert supports(object(), "update") is False

    def test_veto_wins_over_the_method(self):
        class _C:
            supports_update = False

            def update(self, r):  # pragma: no cover — vetoed
                pass

        assert supports(_C(), "update") is False

    def test_flag_without_method_is_not_enough(self):
        class _C:
            supports_update = True

        assert supports(_C(), "update") is False

    def test_none_supports_nothing(self):
        assert supports(None, "push") is False


class TestRequire:
    def test_passes_when_supported(self):
        class _C:
            def push(self, *a, **k):
                pass

        require(_C(), "push", "never raised")

    def test_raises_the_given_message(self):
        with pytest.raises(TypeError, match="pass a SqliteSession"):
            require(object(), "push", "no push — pass a SqliteSession")


class TestSkeletonsFollowTheRule:
    def test_dmm_skeleton_honours_a_backend_veto(self):
        class _Vetoing:
            supports_rethink = False

            def act(self, rules, observation):
                return "a"

            def rethink(self, violated, rejected, observation):  # pragma: no cover
                raise AssertionError("vetoed rethink must not be reached")

        dmm = build_dmm(_Vetoing)
        assert dmm.supports_rethink is False
        assert supports(dmm, "rethink") is False  # skeleton method + its flag
        with pytest.raises(UnsupportedCapabilityError):
            dmm.rethink([], "a", None)

    def test_dmm_skeleton_reports_a_real_rethink(self):
        class _Capable:
            def act(self, rules, observation):
                return "a"

            def rethink(self, violated, rejected, observation):
                return "b"

        dmm = build_dmm(_Capable)
        assert supports(dmm, "rethink") is True
