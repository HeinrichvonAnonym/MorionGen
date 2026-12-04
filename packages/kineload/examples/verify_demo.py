"""Append a reproducible delivery receipt for the fixed, completed Han Dev demo.

Only the three named reference artifacts are read. References embedded in
historical manifests are never recursively expanded. Scientific gate failure
does not invalidate execution or provenance checks.
"""

import argparse
from pathlib import Path

from kineload.audit import audit_run
from kineload.io import asset, read_json, read_ref, verify, write_json
from kineload.ledger import aggregate_ledgers
from kineload.security import checked_path


REFERENCE = Path(
    "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/"
    "outputs/20261202_protocol_d_v2/phase1_JlUWVZtJ/han__s001"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    out = checked_path(args.run)
    destination = out / "delivery_verification.json"
    if destination.exists():
        raise FileExistsError(destination)
    ledger_ref = asset(out / "run_ledger.json")
    ledger = read_ref(ledger_ref)
    assert ledger["actor"]["actor_id"] == "han/s001"
    assert ledger["motion"]["motion_id"] == "s001_20220513_walk_1"
    k = ledger["stages"]["kinematics"]["data"]
    assert k["model_mode"] == "calibrate_protocol_d_v2"
    assert k["frames"] == 1078 and k["mass_kg"] == 69.86
    freeze = read_ref(k["freeze"])
    mx = read_ref(k["mx"])
    assert len(freeze["calibration_motions"]) == 3
    assert freeze["validation_frames_used"] == 0

    # Recheck the exact inputs/code recorded by the completed run. Do not
    # discover nearby files or follow any additional references they contain.
    provenance = ledger["provenance"]
    refs = (
        provenance["input_assets"]
        + provenance["frozen_assets"]
        + provenance["wrapper_build"]["source_assets"]
    )
    unique = {(r["path"], r["sha256"]) for r in refs}
    for path, sha in sorted(unique):
        verify({"path": path, "sha256": sha})

    old_record = asset(REFERENCE / "native/record_0054/result.json")
    record = read_ref(old_record)
    assert record["motion_id"] == ledger["motion"]["motion_id"]
    pairs = {
        "K_all_1078_frames": (k["k"], record["new_K"]["arrays"]),
        "M_K_actor": (freeze["model"], asset(REFERENCE / "target/M_K_actor.osim")),
        "M_X": (mx["model"], asset(REFERENCE / "model_x/M_X.osim")),
    }
    comparisons = {}
    for name, (actual, reference) in pairs.items():
        verify(actual)
        verify(reference)
        comparisons[name] = {
            "actual": actual,
            "reference": reference,
            "byte_identical": actual["sha256"] == reference["sha256"],
        }

    audit = audit_run(out)
    assert audit == read_ref(ledger["access_audit"])
    runtime = ledger["runtime"]
    cgroup = runtime["final_cgroup"]
    events = dict(line.split() for line in cgroup["memory_events"].splitlines())
    checks = {
        "all_stages_completed": all(
            stage["status"] == "ok" for stage in ledger["stages"].values()
        ),
        "all_modules_completed": all(
            module["status"] == "ok" for module in ledger["modules"].values()
        ),
        "all_recorded_asset_hashes_reverified": True,
        "frozen_reference_bytes_equal": all(
            row["byte_identical"] for row in comparisons.values()
        ),
        "access_audit_passed": audit["passed"],
        "peak_within_limit": runtime["memory_peak_bytes"]
        <= int(cgroup["memory_max"])
        <= 6_000_000_000,
        "swap_zero": int(cgroup["memory_swap_current"])
        == int(cgroup["memory_swap_max"])
        == 0,
        "no_oom": all(int(events.get(key, 0)) == 0 for key in ("oom", "oom_kill")),
    }
    aggregate = write_json(
        out / "aggregate.json", aggregate_ledgers([ledger_ref["path"]])
    )
    # Hash only artifacts under this new run. Do not follow symbolic links.
    artifacts = [
        asset(path)
        for path in sorted(out.rglob("*"))
        if not path.is_symlink() and path.is_file()
    ]
    receipt = {
        "schema": "kineload-dev-delivery-verification-v1",
        "run_ledger": ledger_ref,
        "checks": checks,
        "passed": all(checks.values()),
        "reverified_asset_count": len(unique),
        "calibration_motions": freeze["calibration_motions"],
        "frozen_reference_comparisons": comparisons,
        "reference_record": old_record,
        "access_audit": audit,
        "runtime": runtime,
        "scientific_gates": {
            key: module["gate"] for key, module in ledger["modules"].items()
        },
        "aggregate": aggregate,
        "generated_artifacts": artifacts,
        "note": "Execution checks and scientific gates are reported independently.",
    }
    write_json(destination, receipt)
    print(destination)
    if not receipt["passed"]:
        raise SystemExit("Delivery verification failed; inspect the receipt.")


if __name__ == "__main__":
    main()
