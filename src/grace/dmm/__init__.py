"""DMM subsystem. Architectures are user/library-provided classes with an `act`
method; the SDK wraps them in `DMMSkeleton` via `build_dmm()`.

"""

from grace.dmm.interpreter_protocol import Interpreter as Interpreter

__all__: list[str] = [
    "Interpreter",
]
