"""Compare fixed Dev runs and append scoring-window regression evidence."""

import argparse
import os
from pathlib import Path

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from kineload.io import asset, read_json, write_json


def native_force_file(path):
    with path.open() as stream:
        for line in stream:
            if line.strip() == "endheader":
                break
        columns = stream.readline().split()
        values = np.loadtxt(stream)
    indices = [
        columns.index(f"{side}_{kind}{axis}")
        for side in "lr"
        for kind in "FM"
        for axis in "xyz"
    ]
    return values[:, 0], values[:, indices].reshape(-1, 2, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    old = read_json(args.before / "run_ledger.json")
    new = read_json(args.after / "run_ledger.json")
    with np.load(
        args.before / "x/external_loads.npz", allow_pickle=False
    ) as original, np.load(
        args.after / "x/external_loads.npz", allow_pickle=False
    ) as fixed:
        mask = fixed["eligible"]
        expected = np.zeros(1078, bool)
        expected[50:1028] = True
        arrays_equal = {
            key: (
                bool(np.array_equal(original[key], fixed[key], equal_nan=True))
                if fixed[key].dtype.kind == "f"
                else bool(np.array_equal(original[key], fixed[key]))
            )
            for key in fixed.files
            if key not in ("eligible", "outside")
        }
        native_holds = {}
        scored = {}
        for module, filename, clock in (
            ("m1_lower80_v1", "series_50hz.npz", "t50"),
            ("m2_lumbar324_v1", "scored_series.npz", "time_scored"),
        ):
            time, wrench = native_force_file(
                args.after / module / "_work/forces_250hz.sto"
            )
            held = fixed["wrench_6d"][np.clip(np.arange(len(mask)), 50, 1027)]
            native_holds[module] = bool(
                np.allclose(time, fixed["time"], rtol=0, atol=1e-8)
                and np.allclose(wrench, held, rtol=1e-8, atol=1e-7)
            )
            with np.load(args.after / module / filename, allow_pickle=False) as series:
                stamps = series[clock]
                if "elig50" in series:
                    stamps = stamps[series["elig50"]]
                indices = np.rint((stamps - fixed["time"][0]) * 250).astype(int)
                scored[module] = {
                    "scored_frames": len(stamps),
                    "first_time": float(stamps[0]),
                    "last_time": float(stamps[-1]),
                    "all_within_eligible_window": bool(mask[indices].all()),
                }
        bw = new["actor"]["effective_mass_kg"] * 9.80665
        force_max = float(
            np.linalg.norm(fixed["required"][mask, :3], axis=1).max() / bw
        )
        mask_matches = bool(np.array_equal(mask, expected))
    stages = new["stages"]["x"]["data"]
    checks = {
        "same_motion_and_input": old["motion"]["motion_id"]
        == new["motion"]["motion_id"]
        and old["motion"]["input_sha256"] == new["motion"]["input_sha256"],
        "raw_X_numerical_arrays_unchanged": all(arrays_equal.values()),
        "exact_50_frame_margins": mask_matches,
        "ledger_discloses_effective_window": new["x"]["edge_trim_seconds"] == 0.20
        and stages["total_frames"] == 1078
        and stages["eligible_frames"] == 978,
        "native_force_files_match_frozen_hold": all(native_holds.values()),
        "M1_M2_scoring_excludes_edges": all(
            row["all_within_eligible_window"] for row in scored.values()
        ),
        "all_three_gates_passed": all(
            m["status"] == "ok" and m["gate"]["passed"] for m in new["modules"].values()
        ),
        "M3_metrics_unchanged": old["modules"]["m3_cervical72_v1"]["metrics"]
        == new["modules"]["m3_cervical72_v1"]["metrics"],
    }

    def metrics(ledger):
        modules = ledger["modules"]
        return {
            "M1_lower_dof10": modules["m1_lower80_v1"]["metrics"]["all_eligible"][
                "consistency"
            ]["lower_dof10"],
            "M2_pelvis_residual_force_rms_bw": modules["m2_lumbar324_v1"]["metrics"][
                "all_eligible"
            ]["numerical_self_consistency"]["pelvis_residual_force_rms_bw"],
            "gates": {key: m["gate"] for key, m in modules.items()},
        }

    report = {
        "schema": "kineload-edge-trim-regression-v1",
        "before": asset(args.before / "run_ledger.json"),
        "after": asset(args.after / "run_ledger.json"),
        "checks": checks,
        "passed": all(checks.values()),
        "raw_array_equality": arrays_equal,
        "native_force_hold": native_holds,
        "scored_windows": scored,
        "before_metrics": metrics(old),
        "after_metrics": metrics(new),
        "eligible_required_force_max_bw": force_max,
        "X_Tip": stages["x_tip"],
    }
    destination = args.after / "edge_trim_verification.json"
    write_json(destination, report)
    print(destination)
    if not report["passed"]:
        raise SystemExit("Regression check failed; inspect the receipt.")


if __name__ == "__main__":
    main()
