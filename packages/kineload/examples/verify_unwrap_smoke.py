"""Prove zero numerical change against the signed, non-sealed rot6 Dev smoke."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from kineload.audit import audit_run
from kineload.backends.pelvis import PELVIS_ANGLES
from kineload.io import asset, read_json, read_ref, verify, write_json


def compare_arrays(before, after):
    verify(before)
    verify(after)
    rows = {}
    with np.load(before["path"], allow_pickle=False) as a, np.load(after["path"], allow_pickle=False) as b:
        assert set(a.files) == set(b.files), "array member mismatch"
        for name in a.files:
            old, new = a[name], b[name]
            same = old.shape == new.shape and old.dtype == new.dtype
            same = same and old.tobytes() == new.tobytes()
            delta = None
            if old.shape == new.shape and old.dtype.kind == new.dtype.kind == "f":
                finite = np.isfinite(old) & np.isfinite(new)
                delta = float(np.max(np.abs(old[finite] - new[finite]))) if finite.any() else 0.0
            rows[name] = {"bit_identical": same, "max_abs_diff": delta}
    return {"before": before, "after": after, "arrays": rows,
            "passed": all(v["bit_identical"] for v in rows.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    old = read_json(args.before / "run_ledger.json")
    new = read_json(args.after / "run_ledger.json")
    before_config = read_json(args.before / "run_config.json")
    after_config = read_json(args.after / "run_config.json")
    for cfg in (before_config, after_config):
        cfg["extensions"].pop("kineload_build", None)
    arrays = {
        "K": compare_arrays(old["stages"]["kinematics"]["data"]["k"], new["stages"]["kinematics"]["data"]["k"]),
        "X_J": compare_arrays(old["stages"]["x"]["data"]["arrays"], new["stages"]["x"]["data"]["arrays"]),
    }
    metrics = {"K": old["stages"]["kinematics"]["data"]["metrics"] == new["stages"]["kinematics"]["data"]["metrics"]}
    xkeys = ("constraints", "native_failures", "eligible_frames", "frames", "total_frames",
             "edge_trim_seconds", "eligibility", "x_tip", "injected", "kernel_ref")
    metrics["X_J"] = all(old["stages"]["x"]["data"][k] == new["stages"]["x"]["data"][k] for k in xkeys)
    gates = {}
    for name, result in new["modules"].items():
        previous = old["modules"][name]
        arrays[name] = compare_arrays(previous["artifacts"]["series"], result["artifacts"]["series"])
        metrics[name] = previous["metrics"] == result["metrics"]
        gates[name] = result["status"] == "ok" and result["gate"]["passed"] and result["gate"] == previous["gate"]
    ergo = "ergo_rula_reba_v1"
    metrics["ERGO_per_frame"] = read_ref(old["modules"][ergo]["artifacts"]["frames"]) == read_ref(new["modules"][ergo]["artifacts"]["frames"])

    unwrap = {key: new["stages"][key]["data"] for key in ("x", "m1_lower80_v1.prepare")}
    model_checks = {}
    for key, data in unwrap.items():
        receipt = data["pelvis_runtime_model"]
        verify(receipt["source_model"])
        verify(receipt["model"])
        target = Path(receipt["model"]["path"])
        assert target.is_relative_to(args.after)
        if key == "m1_lower80_v1.prepare":
            # Approved no-wrap policy must select an exact frozen-range copy.
            model_checks[key] = (
                receipt["policy"] == "unwrap_or_out_of_range_v1"
                and receipt["relaxation_applied"] is False
                and receipt["unwrap_trigger"] is False
                and not any(c for axes in receipt["outside_original_range_count"].values() for c in axes.values())
                and receipt["model"]["sha256"] == receipt["source_model"]["sha256"]
            )
            continue
        source_tree = ET.parse(receipt["source_model"]["path"])
        target_tree = ET.parse(target)
        checks = []
        for name in PELVIS_ANGLES:
            source = source_tree.find(f".//Coordinate[@name='{name}']")
            patched = target_tree.find(f".//Coordinate[@name='{name}']")
            checks.append(patched.findtext("range") == "-1000 1000" and patched.findtext("clamped") == "false")
            for field in ("range", "clamped"):
                patched.find(field).text = source.findtext(field)
        model_checks[key] = all(checks) and ET.tostring(source_tree.getroot()) == ET.tostring(target_tree.getroot())

    audit = audit_run(args.after)
    assert audit == read_ref(new["access_audit"])
    for ref in new["provenance"]["frozen_assets"] + new["provenance"]["wrapper_build"]["source_assets"]:
        verify(ref)
    before_pins = {(r["path"], r["sha256"]) for r in old["provenance"]["frozen_assets"]}
    after_pins = {(r["path"], r["sha256"]) for r in new["provenance"]["frozen_assets"]}
    # The AKX compatibility process now also imports its pinned M1 filter for
    # the range probe. All baseline pins remain; this one extra frozen import
    # must match the unchanged package lock, rather than widening the allowlist.
    from kineload.provenance import lock

    relative = "utils/motiogen/evalkit/alignment/m1_opencap_metrics.py"
    filter_pin = next(r for r in lock()["sources"]["akx"] if r["relative_path"] == relative)
    allowed_extra = {(str(Path(after_config["runtime"]["akx_root"]) / relative), filter_pin["sha256"])}
    m1_relative = Path("m1_lower80_v1/_work/coordinates.mot")
    mot_equal = (args.before / m1_relative).read_bytes() == (args.after / m1_relative).read_bytes()
    plugin = new["modules"]["m1_lower80_v1"]["extensions"]["plugin"]
    checks = {
        "identical_fixed_config_except_build_provenance": before_config == after_config,
        "frozen_dependency_hashes_unchanged": before_pins <= after_pins and after_pins - before_pins <= allowed_extra,
        "K_npz_sha256_identical": arrays["K"]["before"]["sha256"] == arrays["K"]["after"]["sha256"],
        "all_core_arrays_bit_identical": all(v["passed"] for v in arrays.values()),
        "all_core_metrics_identical": all(metrics.values()),
        "four_gates_green_and_identical": len(gates) == 4 and all(gates.values()),
        "M1_coordinates_mot_bytes_identical": mot_equal,
        "X_M1_unwrap_disclosed_zero_jumps": all(d["pelvis_euler_unwrap_applied"] is True and d["pelvis_unwrap_jump_count"] == dict.fromkeys(PELVIS_ANGLES, 0) for d in unwrap.values()),
        "M1_module_metadata_disclosed": plugin["pelvis_euler_unwrap_applied"] is True and plugin["pelvis_unwrap_jump_count"] == dict.fromkeys(PELVIS_ANGLES, 0),
        "runtime_model_policy_and_no_other_changes": all(model_checks.values()),
        "strace_access_audit_passed": audit["passed"],
        "peak_memory_below_500_MB": new["runtime"]["memory_peak_bytes"] < 500_000_000,
    }
    report = {
        "schema": "kineload-pelvis-unwrap-smoke-v1",
        "before": asset(args.before / "run_ledger.json"),
        "after": asset(args.after / "run_ledger.json"),
        "verification_code": asset(__file__),
        "checks": checks, "passed": all(checks.values()), "arrays": arrays,
        "metrics_equal": metrics, "gates": gates, "access_audit": audit,
        "runtime": new["runtime"],
        "unwrap": {k: {n: v for n, v in d.items() if n.startswith("pelvis_")} for k, d in unwrap.items()},
        "frozen_assets_reverified": len(after_pins),
        "additional_pinned_filter_imports": [{"path": p, "sha256": h} for p, h in sorted(after_pins - before_pins)],
    }
    write_json(args.out, report)
    print(args.out)
    if not report["passed"]:
        raise SystemExit("Smoke comparison failed: " + str([k for k, v in checks.items() if not v]))


if __name__ == "__main__":
    main()
