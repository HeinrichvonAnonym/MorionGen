"""Project resource ranges from internal Dev timing and filesystem metadata."""

import json
from pathlib import Path

import numpy as np


def estimate(rows, base):
    history = Path(base) / "outputs"
    actor = history / "20261202_protocol_d_v2/phase1_JlUWVZtJ/han__s001"
    muscle = history / "20261202_m2_m3_upper_validation"
    refs = {}

    def size(folder):
        return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())

    def route_cost(key, folder):
        results = sorted(folder.glob("*/result.json"))
        stamps = sorted(f.stat().st_mtime for f in results)
        time = float(np.median(np.diff(stamps)))
        refs[key] = dict(
            source=str(folder),
            routes=len(results),
            median_completion_spacing_s=time,
            total_bytes=size(folder),
        )
        return time, refs[key]["total_bytes"] / len(results)

    def solver_cost(key, files, seconds, denom):
        total_s = total_bytes = frames = 0
        files = sorted(files)
        for f in files:
            doc = json.loads(f.read_text())
            total_s += doc[seconds]
            frames += denom(doc)
            total_bytes += size(f.parent)
        refs[key] = dict(
            files=[str(f) for f in files],
            seconds=total_s,
            frames=frames,
            bytes=total_bytes,
        )
        return total_s / frames, total_bytes / frames

    k = route_cost("paired_native", actor / "native")
    stress = route_cost("single_stress_arm", actor / "stress/C_new")
    tip = route_cost("nine_defects", actor / "X_Tip/new")
    m1 = solver_cost(
        "M1",
        (history / "20261202_m1_opencap_pilot/runs_14dof/subject3").glob(
            "*/J_PhysON/result.json"
        ),
        "elapsed_seconds",
        lambda d: d["grid_50hz"]["n_run_50hz"],
    )
    m2 = solver_cost(
        "M2",
        (muscle / "m2_fbls/dev_full/exp1/PhysON_J/han__s001").glob("*/result.json"),
        "wall_seconds",
        lambda d: d["scored_frames"],
    )
    m3 = solver_cost(
        "M3",
        [(muscle / "m3_hyoid/dev_full/exp1/PhysON_lp6/h000/result.json")],
        "wall_seconds",
        lambda d: d["scored_frames"],
    )

    def duration(rule):
        return sum(r["frames"] / r["hz"] for r in rows if rule(r))

    kn = sum(r["K"] for r in rows)
    eligible = sum(r["X_truth"] == "primary_candidate" for r in rows)
    f1 = duration(lambda r: r["M1"]) * 50
    f2 = duration(lambda r: r["M2"]) * 10
    f3 = duration(lambda r: r["M3"]) * 25
    trace_ref = history / "20261202_m1_opencap_pilot/logs/phase2_03_dev_shard_0.trace"
    trace_size = trace_ref.stat().st_size
    refs["trace"] = {"file": str(trace_ref), "bytes": trace_size}
    estimates = []
    for coverage, overhead, parallel in [(0.25, 1.25, 1.6), (1.0, 2.0, 1.0)]:
        loads = [
            (k, kn),
            (stress, kn * 16),
            (tip, eligible),
            (m1, f1),
            (m2, f2 * 2 * coverage),
            (m3, f3),
        ]
        # Full AKX stage includes calibrated native K, force, propagation and Tip.
        actor_run = next((actor.parent / "execution").glob("full_han__s001_*.json"))
        sec = json.loads(actor_run.read_text())["seconds"]
        refs["actor_full"] = {"file": str(actor_run), "wall_s": sec}
        hours = (
            (sum(cost[0] * n for cost, n in loads) + 14 * sec)
            / parallel
            * overhead
            / 3600
        )
        # One Dev shard-sized trace per K-capable trial, with an explicit 2x upper
        # allowance. Include actor outputs, temporary storage and unmodeled files.
        disk = (
            sum(cost[1] * n for cost, n in loads)
            + 14 * size(actor / "target")
            + kn * trace_size
        )
        estimates.append(
            {
                "wall_hours": round(hours, 1),
                "peak_GiB": round(
                    disk * overhead / 2**30 + (8 if coverage < 1 else 32), 1
                ),
            }
        )
    return dict(
        range=estimates,
        evidence=refs,
        n_K=kn,
        stress_routes=kn * 16,
        M1_50Hz_budget=f1,
        M2_10Hz_per_arm_budget=f2,
        M3_25Hz_budget=f3,
        assumptions="Scenarios, not runtime limits. 2 workers, single BLAS thread; effective concurrency 1.6/1, 25–100% measured stance support, working slack 25–100%, 8–32 GiB temporary/QA. Budget every eligible K trial at 16 full stress arms even for short/partial observations; full internal actor AKX allowance for forces, calibration and propagation. Native and stress timings are adjacent single-actor filesystem completion spacings. No external numerical pilot.",
    )
