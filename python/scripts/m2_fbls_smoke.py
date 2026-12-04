"""M2 (FBLS) 3-trial Dev smoke test (supports 8-shard parallel execution): IK geometry/knee-sign, 10 vs 25 Hz, 6 vs 10 Hz, pelvis conditioning."""
from __future__ import annotations

import argparse
import json
import numpy as np

from motiogen.evalkit.alignment.m2_fbls_solver import (
    build_fbls_models,
    ensure_actor_scaled_fbls,
    get_han_full_record,
    run_m2_exp1_trial,
    solve_or_load_fbls_ik,
)
from motiogen.evalkit.alignment.m2_m3_access import OUT_M2, install_m2_m3_guard
from pathlib import Path

SMOKE_TRIALS = (
    ("han/s001", "s001_20220513_walk_1"),
    ("han/s004", "s004_20220524_squat_1"),
    ("han/s001", "s001_20220513_ballethighleg_1"),
)

VARIANTS = (
    ("base_10hz_lp10_p1000_physON_gold", "X_gold", True, 10.0, 10.0, "uniform_1000"),
    ("rate_25hz_lp10_p1000_physON_gold", "X_gold", True, 25.0, 10.0, "uniform_1000"),
    ("filt_10hz_lp6_p1000_physON_gold", "X_gold", True, 10.0, 6.0, "uniform_1000"),
    ("pelv_10hz_lp10_raabe_physON_gold", "X_gold", True, 10.0, 10.0, "raabe_100_200_80"),
    ("physOFF_10hz_lp10_p1000_gold", "X_gold", False, 10.0, 10.0, "uniform_1000"),
    ("zerofoot_10hz_lp10_p1000_physON", "ZeroFoot", True, 10.0, 10.0, "uniform_1000"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep", "shard", "finalize"), default="all")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    install_m2_m3_guard(allow_notes_write=False)
    smoke_root = OUT_M2 / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    ik_cache_smoke = smoke_root / "ik_cache"

    if args.stage in ("prep", "all"):
        for aid, mid in SMOKE_TRIALS:
            rec = ensure_actor_scaled_fbls(aid)
            for pmode in ("uniform_1000", "raabe_100_200_80"):
                build_fbls_models(Path(rec["scaled_fbls_osim"]), smoke_root, pelvis_mode=pmode)
            full_rec = get_han_full_record(aid, mid)
            with np.load(full_rec["states"]["path"], allow_pickle=False) as sz:
                t_250 = sz["time"].astype(float)
                q_250 = sz["q"].astype(float)
                cnames = [str(x) for x in sz["coordinate_names"]]
            solve_or_load_fbls_ik(rec, t_250, cnames, q_250, ik_cache_smoke / aid.replace("/", "__") / mid)
        print("[M2-SMOKE] Prep complete (actor models + 3 trial IKs cached).", flush=True)
        if args.stage == "prep":
            return

    if args.stage in ("shard", "all"):
        jobs = [(aid, mid, v) for (aid, mid) in SMOKE_TRIALS for v in VARIANTS]
        my_jobs = [jb for i, jb in enumerate(jobs) if i % args.num_shards == args.shard_id]
        for aid, mid, (vtag, load_name, phys_on, so_hz, lp_hz, pmode) in my_jobs:
            odir = smoke_root / "runs" / mid / vtag
            if not (odir / "result.json").exists():
                run_m2_exp1_trial(
                    actor_id=aid,
                    motion_id=mid,
                    load_name=load_name,
                    use_muscle_physiology=phys_on,
                    out_dir=odir,
                    ik_cache_root=ik_cache_smoke,
                    so_hz=so_hz,
                    coord_cutoff_hz=lp_hz,
                    pelvis_mode=pmode,
                )
            print(f"[M2-SMOKE shard={args.shard_id}] Done {mid} | {vtag}", flush=True)
        if args.stage == "shard":
            return

    records: dict[str, dict[str, dict]] = {}
    for aid, mid in SMOKE_TRIALS:
        tkey = f"{aid}:{mid}"
        records[tkey] = {}
        for vtag, *_ in VARIANTS:
            res = json.loads((smoke_root / "runs" / mid / vtag / "result.json").read_text(encoding="utf-8"))
            records[tkey][vtag] = {
                "scored_frames": res["scored_frames"],
                "ik_rms_mm": round(1000.0 * res["ik"]["ik_marker_rms_mean_m"], 2),
                "calcn_rms_mm": round(1000.0 * res["ik"]["calcn_pos_err_rms_m"], 2),
                "so_fail_frac": round(res["numerical_self_consistency"]["so_failure_fraction"], 4),
                "lumbar_res_ratio": round(res["numerical_self_consistency"]["lumbar_3dof_reserve_to_id_ratio"], 5),
                "lower_res_ratio": round(res["numerical_self_consistency"]["lower_10dof_reserve_to_id_ratio"], 5),
                "pelv_f_rms_bw": round(res["numerical_self_consistency"]["pelvis_residual_force_rms_bw"], 4),
                "pelv_m_rms_nm": round(res["numerical_self_consistency"]["pelvis_residual_moment_rms_nm"], 2),
                "lumbar_limit_frac": round(res["numerical_self_consistency"]["lumbar_limit_fraction"], 4),
                "lumbar_flex_max_deg": round(res["numerical_self_consistency"]["lumbar_flexion_max_deg"], 2),
                "l5s1_comp_p95_bw": round(res["ivd_loads"]["L5_S1"]["compression_p95_bw"], 4),
                "l5s1_shear_p95_n": round(res["ivd_loads"]["L5_S1"]["total_shear_p95_n"], 2),
                "psoas_act_mean": round(res["trunk_muscles"]["psoas"]["act_mean"], 4),
                "es_act_mean": round(res["trunk_muscles"]["erector_spinae"]["act_mean"], 4),
                "wall_s": round(res["wall_seconds"], 2),
            }

    sq_ik = ik_cache_smoke / "han__s004/s004_20220524_squat_1/fbls_ik_50hz.npz"
    with np.load(sq_ik, allow_pickle=False) as z:
        corder = [str(x) for x in z["coord_order"]]
        q_rad = z["q_ik_rad"]
        kr_deg = np.rad2deg(q_rad[:, corder.index("knee_angle_r")])
        kl_deg = np.rad2deg(q_rad[:, corder.index("knee_angle_l")])
        knee_sign_check = {
            "squat_knee_r_min_deg": float(np.min(kr_deg)),
            "squat_knee_r_max_deg": float(np.max(kr_deg)),
            "squat_knee_l_min_deg": float(np.min(kl_deg)),
            "squat_knee_l_max_deg": float(np.max(kl_deg)),
            "negative_flexion_verified": bool(np.min(kr_deg) < -45.0 and np.min(kl_deg) < -45.0),
        }

    summary = {
        "smoke_trials": [f"{a}:{m}" for a, m in SMOKE_TRIALS],
        "knee_sign_check": knee_sign_check,
        "results": records,
    }
    out_json = smoke_root / "m2_smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[M2-SMOKE] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
