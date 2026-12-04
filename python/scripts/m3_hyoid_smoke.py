"""M3 (HYOID) 4-window Dev smoke test (supports 8-shard parallel execution): Contract L4, w024 guard, rhythm + reserve lock, 50 vs 25 Hz, 6 vs 10 Hz, PhysON/OFF, +30 deg perturbation."""
from __future__ import annotations

import argparse
import json

from motiogen.evalkit.alignment.m2_m3_access import OUT_M3, install_m2_m3_guard
from motiogen.evalkit.alignment.m3_hyoid_solver import (
    build_hyoid_models,
    get_m3_actor_attachment_and_mass,
    get_m3_window_record,
    run_m3_window_route,
)

SMOKE_WINDOWS_CLEAN = ("h003", "h010", "w011")
SMOKE_OCCLUDED = "w024"

SOLVER_VARIANTS = (
    ("50hz_lp6_res0p1_physON", True, 50.0, 6.0, 0.1),
    ("25hz_lp6_res0p1_physON", True, 25.0, 6.0, 0.1),
    ("25hz_lp10_res0p1_physON", True, 25.0, 10.0, 0.1),
    ("25hz_lp6_res1p0_physON", True, 25.0, 6.0, 1.0),
    ("25hz_lp6_res0p1_physOFF", False, 25.0, 6.0, 0.1),
    ("50hz_lp6_res0p1_physOFF", False, 50.0, 6.0, 0.1),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep", "shard", "finalize"), default="all")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    install_m2_m3_guard(allow_notes_write=False)
    smoke_root = OUT_M3 / "smoke"
    smoke_root.mkdir(parents=True, exist_ok=True)
    pose_cache_smoke = smoke_root / "pose_cache"

    if args.stage in ("prep", "all"):
        # Pre-warm cached HYOID models for smoke actors so shards never race on model_cache XML files
        for wid in SMOKE_WINDOWS_CLEAN:
            w_rec, _ = get_m3_window_record(wid)
            ainfo = get_m3_actor_attachment_and_mass(w_rec["actor_id"])
            for phys_on in (True, False):
                for res_nm in (0.1, 1.0):
                    build_hyoid_models(
                        smoke_root,
                        mass_kg=float(ainfo["mass_kg"]),
                        use_muscle_physiology=phys_on,
                        neck_reserve_nm=res_nm,
                    )
        print("[M3-SMOKE] Prep complete (cached HYOID models ready).", flush=True)
        if args.stage == "prep":
            return

    # Build deterministic job list
    jobs: list[tuple[str, tuple]] = []
    for w_rhy in (0.0, 0.02, 0.05):
        for wid in SMOKE_WINDOWS_CLEAN:
            jobs.append(("rhythm", (w_rhy, wid)))
    for wid in SMOKE_WINDOWS_CLEAN:
        for v in SOLVER_VARIANTS:
            jobs.append(("variant", (wid, v)))
    for wid in ("h003", "h010"):
        for ang in (0.0, 10.0, 20.0, 30.0):
            jobs.append(("pert", (wid, ang)))

    if args.stage in ("shard", "all"):
        # Note: pose_cache is keyed by (w_rhythm, delta_flex_deg, wid, R_K).
        # Group jobs by (wid, w_rhythm, delta_flex_deg) so one shard owns each pose_cache entry!
        pose_groups: dict[tuple[str, float, float], list[tuple[str, tuple]]] = {}
        for kind, payload in jobs:
            if kind == "rhythm":
                w_rhy, wid = payload
                gkey = (wid, float(w_rhy), 0.0)
            elif kind == "variant":
                wid, v = payload
                gkey = (wid, 0.05, 0.0)
            else:
                wid, ang = payload
                gkey = (wid, 0.05, float(ang))
            pose_groups.setdefault(gkey, []).append((kind, payload))

        ordered_keys = sorted(pose_groups.keys())
        my_keys = [k for i, k in enumerate(ordered_keys) if i % args.num_shards == args.shard_id]
        for gkey in my_keys:
            for kind, payload in pose_groups[gkey]:
                if kind == "rhythm":
                    w_rhy, wid = payload
                    odir = smoke_root / "rhythm" / f"w_rhythm_{w_rhy:g}" / wid
                    if not (odir / "result.json").exists():
                        run_m3_window_route(
                            wid,
                            "R_K",
                            odir,
                            pose_cache_root=pose_cache_smoke,
                            use_muscle_physiology=True,
                            so_hz=25.0,
                            coord_cutoff_hz=6.0,
                            w_rhythm=w_rhy,
                            neck_reserve_nm=0.1,
                        )
                elif kind == "variant":
                    wid, (vtag, phys_on, so_hz, lp_hz, res_nm) = payload
                    odir = smoke_root / "variants" / wid / vtag
                    if not (odir / "result.json").exists():
                        run_m3_window_route(
                            wid,
                            "R_K",
                            odir,
                            pose_cache_root=pose_cache_smoke,
                            use_muscle_physiology=phys_on,
                            so_hz=so_hz,
                            coord_cutoff_hz=lp_hz,
                            w_rhythm=0.05,
                            neck_reserve_nm=res_nm,
                        )
                else:
                    wid, ang = payload
                    odir = smoke_root / "pert" / wid / f"deg_{int(ang)}"
                    if not (odir / "result.json").exists():
                        run_m3_window_route(
                            wid,
                            "R_K",
                            odir,
                            pose_cache_root=pose_cache_smoke,
                            use_muscle_physiology=True,
                            so_hz=25.0,
                            coord_cutoff_hz=6.0,
                            w_rhythm=0.05,
                            neck_reserve_nm=0.1,
                            delta_flex_deg=ang,
                        )
            print(f"[M3-SMOKE shard={args.shard_id}] Completed group {gkey}", flush=True)
        if args.stage == "shard":
            return

    na_checks = {}
    for m in ("motionlcm", "omnicontrol"):
        res = run_m3_window_route("h003", m, smoke_root / f"l4_{m}", pose_cache_root=pose_cache_smoke)
        na_checks[m] = {"status": res["status"], "files_opened": res["files_opened"]}

    w024_rk = run_m3_window_route(SMOKE_OCCLUDED, "R_K", smoke_root / "w024_rk", pose_cache_root=pose_cache_smoke)

    rhythm_sweep: dict[str, dict] = {}
    for w_rhy in (0.0, 0.02, 0.05):
        rkey = f"w_rhythm_{w_rhy:g}"
        rhythm_sweep[rkey] = {}
        for wid in SMOKE_WINDOWS_CLEAN:
            res = json.loads((smoke_root / "rhythm" / rkey / wid / "result.json").read_text(encoding="utf-8"))
            rhythm_sweep[rkey][wid] = {
                "skull_err_deg": round(res["pose_fit"]["skull_fit_err_mean_deg"], 4),
                "skull_err_max_deg": round(res["pose_fit"]["skull_fit_err_max_deg"], 4),
                "neck_limit_frac": round(res["pose_fit"]["neck_limit_fraction"], 4),
                "roll1_limit_frac": round(res["pose_fit"]["neck_limit_per_dof"]["roll1"], 4),
                "so_fail_frac": round(res["numerical_self_consistency"]["so_failure_fraction"], 4),
                "res_rms_nm": round(res["numerical_self_consistency"]["neck_6dof_reserve_rms_nm"], 5),
                "res_to_net_id": round(res["numerical_self_consistency"]["neck_6dof_reserve_to_net_id_ratio"], 5),
                "bushing_share": round(res["numerical_self_consistency"]["bushing_to_total_id_ratio"], 4),
                "c7t1_comp_p95_bw": round(res["cervical_loads"]["C7_T1"]["compression_p95_bw"], 4),
                "ext_act_mean": round(res["neck_muscles"]["extensors"]["act_mean"], 4),
                "ext_muscle_cnt": res["neck_muscles"]["extensors"]["muscle_count"],
                "flex_muscle_cnt": res["neck_muscles"]["flexors"]["muscle_count"],
                "hyoid_muscle_cnt": res["neck_muscles"]["hyoid"]["muscle_count"],
            }

    solver_sweep: dict[str, dict] = {}
    for wid in SMOKE_WINDOWS_CLEAN:
        solver_sweep[wid] = {}
        for vtag, *_ in SOLVER_VARIANTS:
            res = json.loads((smoke_root / "variants" / wid / vtag / "result.json").read_text(encoding="utf-8"))
            solver_sweep[wid][vtag] = {
                "scored_frames": res["scored_frames"],
                "so_fail_frac": round(res["numerical_self_consistency"]["so_failure_fraction"], 4),
                "res_rms_nm": round(res["numerical_self_consistency"]["neck_6dof_reserve_rms_nm"], 5),
                "res_to_net_id": round(res["numerical_self_consistency"]["neck_6dof_reserve_to_net_id_ratio"], 5),
                "bushing_rms_nm": round(res["numerical_self_consistency"]["neck_6dof_bushing_rms_nm"], 3),
                "muscle_rms_nm": round(res["numerical_self_consistency"]["neck_6dof_muscle_rms_nm"], 3),
                "c7t1_comp_p95_bw": round(res["cervical_loads"]["C7_T1"]["compression_p95_bw"], 4),
                "c7t1_shear_p95_n": round(res["cervical_loads"]["C7_T1"]["total_shear_p95_n"], 2),
                "ext_act_mean": round(res["neck_muscles"]["extensors"]["act_mean"], 4),
                "wall_s": round(res["wall_seconds"], 2),
            }

    pert_check: dict[str, dict] = {}
    for wid in ("h003", "h010"):
        pert_check[wid] = {}
        for ang in (0.0, 10.0, 20.0, 30.0):
            res = json.loads((smoke_root / "pert" / wid / f"deg_{int(ang)}" / "result.json").read_text(encoding="utf-8"))
            pert_check[wid][f"+{int(ang)}deg"] = {
                "pitch_flex_mean_deg": round(res["numerical_self_consistency"]["pitch_sum_flex_mean_deg"], 2),
                "c7t1_comp_p95_bw": round(res["cervical_loads"]["C7_T1"]["compression_p95_bw"], 4),
                "c7t1_shear_p95_n": round(res["cervical_loads"]["C7_T1"]["total_shear_p95_n"], 2),
                "ext_act_mean": round(res["neck_muscles"]["extensors"]["act_mean"], 4),
                "neck_limit_frac": round(res["pose_fit"]["neck_limit_fraction"], 4),
            }

    summary = {
        "contract_l4_pos2": na_checks,
        "w024_occlusion_guard": {
            "status": w024_rk["status"],
            "both_rot_valid_frac": w024_rk["observation"]["both_rot_valid_frac"],
            "m3_gate_passed": w024_rk["m3_valid_gate"]["passed"],
        },
        "rhythm_sweep": rhythm_sweep,
        "solver_sweep": solver_sweep,
        "perturbation_check": pert_check,
    }
    out_json = smoke_root / "m3_smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[M3-SMOKE] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
