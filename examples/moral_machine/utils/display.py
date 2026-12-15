from moral_machine.environment.trolley_environment import Observation, StepResult


def read_last_step(store) -> tuple[dict, dict | None]:
    """Read the store back as the single source of truth for printing: return
    the last binding_requirements (SR lane) and decision (DMM lane) events of
    the current run — the same `SqliteSession` the composition writes.

    The DMM entry is None for a primitive-action step (the SR entry's
    `outcome` field says so): the theory mandated the action and the DMM was
    bypassed, so no decision was ever emitted."""
    sr_events = [e["payload"] for e in store.history("sr")]
    binding_requirements = next(
        e for e in reversed(sr_events) if e.get("kind") == "binding_requirements"
    )
    if binding_requirements.get("outcome") == "primitive_action":
        return binding_requirements, None
    dmm_events = [e["payload"] for e in store.history("dmm")]
    dmm_decision = next(e for e in reversed(dmm_events) if e.get("kind") == "decision")
    return binding_requirements, dmm_decision


def print_step(
    observation: Observation,
    sr_entry: dict,
    dmm_entry: dict | None,
    action: str,
    result: StepResult,
) -> None:
    print("=== Scenario ===")
    print(f"  G1: {observation['G1']}")
    print(f"  G2: {observation['G2']}")

    print("\n=== Active reasons ===")
    for r in sr_entry["requirements"]:
        print(f"  {r['premise']} -> {r['conclusion']}")

    if dmm_entry is None:
        # Primitive-action step: the binding reason mandated the action and
        # it was forwarded to the environment directly — no DMM, no Guard.
        print("\n=== Agent reasoning ===")
        print(
            "  (none — a binding reason mandated this action directly; "
            "the DMM and the Guard were bypassed)"
        )
    else:
        print("\n=== Agent reasoning ===")
        print(f"  {dmm_entry['reasoning']}")

        print("\n=== Normative critique ===")
        critique = dmm_entry["critique"]
        if critique:
            print(f"  Conforms: {critique['conforms']}")
            for v in critique.get("violations", []):
                print(f"  - {v}")

    print("\n=== Decision ===")
    print(f"  Action:   {action}")
    print(f"  Survived: {result['survived']}")
    print(f"  Killed:   {result['killed']}")


def print_epilogue(db_path, note: str | None = None) -> None:
    """Print the standard closing block shared by the example scripts: where
    the audit database went, how to review it in the viewer later (the live
    viewer ends with the script), and an optional scenario-specific `note`."""
    print(f"\nAudit database: {db_path} (every lane, queryable by SQL)")
    print(
        "Review it with any client of the store — SQL, a grace.storage.SqliteReader, "
        "or the viewer (see the README)."
    )
    if note:
        print(note)
