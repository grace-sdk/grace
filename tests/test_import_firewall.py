"""The import boundary, enforced.

The core — including `grace.steering` — must import and run without any
viewer: no `grace_hai`, no dash, ever in `sys.modules`. The viewer is a
separate package and a client of the trail; nothing in the SDK may reach for
it. The rule is discipline, not mechanics; this test keeps it from rotting.
"""

import subprocess
import sys


def _run(code: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_core_import_chain_is_viewer_free():
    _run("""
import sys
import grace
import grace.guard
import grace.guard.components
import grace.dmm
import grace.symbolic_reasoning
import grace.symbolic_reasoning.horty
import grace.steering.environment
import grace.steering
viewer = [m for m in sys.modules if m.startswith("grace_hai") or m.startswith("dash")]
assert not viewer, f"core import chain pulled in the viewer: {viewer}"
print("ok")
""")


def test_steering_imports_no_core_backends_at_module_import():
    """Steering is generic over the agent: its import must not pull in horty
    or the guard's components."""
    _run("""
import sys
import grace.steering
banned = [
    m for m in sys.modules
    if m.startswith("grace.symbolic_reasoning.horty")
    or m.startswith("grace.guard.components")
]
assert not banned, f"steering import pulled in backend modules: {banned}"
print("ok")
""")
