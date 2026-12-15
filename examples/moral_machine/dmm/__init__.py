"""The example's decision makers and their interpreter.

- `rule_deriving_dmm`    — `RuleDerivingDMM`, rule-based; runs on the core alone.
- `self_reflection_dmm`  — `SelfReflectionDMM`, LLM-based (plan, critique, revise
                           on LangGraph), with `normative_self_critic` and
                           `llm_retrigger_node`; needs the `llm` extra.
- `moral_machine_interpreter` — `MoralMachineInterpreter`, the `Interpreter`
                           that renders rules and scenario for the LLM DMM.

Nothing is imported here on purpose: importing the package must not pull in
LangGraph, so the rule-based path stays dependency-free. Import from the
modules.
"""
