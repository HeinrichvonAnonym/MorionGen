"""8-shard worker for M3 (HYOID) Phase 2 Full Dev experiments (Exp1 + Exp2 + Exp3)."""
from __future__ import annotations

import argparse
import json
import time

from motiogen.evalkit.alignment.m2_m3_access import (
    ALL_8_METHODS,
    OUT_M3,
    install_m2_m3_guard,
    load_m3_split,
)
from motiogen.evalkit.alignment.m3_hyoid_solver import (
    build_hyoid_models,
    get_m3_actor_attachment_and_mass,
    get_m3_window_record,
    run_m3_window_route,
)


def build_ordered_dev_48_windows() -> list[str]:
    split = load_m3_split()
    c = split["dev_cohorts"]
    return list(c["han_optical"]["window_ids"]) + list(c["industrial_bvh"]["window_ids"]) + list(
        c["andy_optical"]["window_ids"]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep_models", "shard"), default="shard")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--so-hz", type=float, default=25.0)
    parser.add_argument("--primary-cutoff-hz", type=float, default=6.0)
    parser.add_argument("--alt-cutoff-hz", type=float, default=10.0)
    parser.add_argument("--w-rhythm", type=float, default=0.05)
    parser.add_argument("--neck-reserve-nm", type=float, default=0.1)
    parser.add_argument("--primary-phys-on", type=int, default=1)
    parser.add_argument("--jrf-mode", type=str, default="controls")
    parser.add_argument("--phys-off-jrf-mode", type=str, default="controls")
    args = parser.parse_args()

    install_m2_m3_guard(allow_notes_write=False)
    t0 = time.monotonic()

    all_48 = build_ordered_dev_48_windows()
    if args.stage == "prep_models":
        seen_masses = set()
        for wid in all_48:
            w_rec, _ = get_m3_window_record(wid)
            ainfo = get_m3_actor_attachment_and_mass(w_rec["actor_id"])
            seen_masses.add(round(float(ainfo["mass_kg"]), 4))
        for mkg in sorted(seen_masses):
            for phys_on in (True, False):
                build_hyoid_models(
                    OUT_M3 / "dev_full",
                    mass_kg=mkg,
                    use_muscle_physiology=phys_on,
                    neck_reserve_nm=args.neck_reserve_nm,
                )
        print(f"[M3-PREP] Prebuilt HYOID models for {len(seen_masses)} distinct actor masses.", flush=True)
        return
    my_windows = [w for i, w in enumerate(all_48) if i % args.num_shards == args.shard_id]
    split = load_m3_split()
    exp3_set = set(split["exp3_perturbation_windows_16"])

    dev_root = OUT_M3 / "dev_full"
    pose_cache = dev_root / "pose_cache"
    primary_phys = bool(args.primary_phys_on)

    counts = {"exp1": 0, "exp2": 0, "exp3": 0}

    for wid in my_windows:
        # 1. M3-Exp1 on R_K:
        #    (a) Primary (PhysON, primary_cutoff_hz)
        #    (b) Cutoff comparison (PhysON, alt_cutoff_hz)
        #    (c) Physiology comparison (PhysOFF, primary_cutoff_hz)
        exp1_cells = [
            ("PhysON_lp6" if args.primary_cutoff_hz == 6.0 else f"PhysON_lp{args.primary_cutoff_hz:g}", True, args.primary_cutoff_hz, args.jrf_mode),
            (f"PhysON_lp{args.alt_cutoff_hz:g}", True, args.alt_cutoff_hz, args.jrf_mode),
            (f"PhysOFF_lp{args.primary_cutoff_hz:g}", False, args.primary_cutoff_hz, args.phys_off_jrf_mode),
        ]
        for cell_tag, phys_on, lp_hz, jmode in exp1_cells:
            out_dir = dev_root / "exp1" / cell_tag / wid
            if not (out_dir / "result.json").exists():
                run_m3_window_route(
                    window_id=wid,
                    method="R_K",
                    out_dir=out_dir,
                    pose_cache_root=pose_cache,
                    use_muscle_physiology=phys_on,
                    so_hz=args.so_hz,
                    coord_cutoff_hz=lp_hz,
                    w_rhythm=args.w_rhythm,
                    neck_reserve_nm=args.neck_reserve_nm,
                    delta_flex_deg=0.0,
                    jrf_mode=jmode,
                )
            counts["exp1"] += 1

        # 2. M3-Exp2 on all 8 baselines (rot6 solved under primary config; pos2 deterministically N/A)
        #    Reuse the exact primary R_K result already solved in Exp1 above to avoid redundant work.
        primary_cell_tag = (
            ("PhysON_lp6" if args.primary_cutoff_hz == 6.0 else f"PhysON_lp{args.primary_cutoff_hz:g}")
            if primary_phys
            else f"PhysOFF_lp{args.primary_cutoff_hz:g}"
        )
        primary_rk_json = dev_root / "exp1" / primary_cell_tag / wid / "result.json"
        rk_exp2_dir = dev_root / "exp2" / wid / "R_K"
        if not (rk_exp2_dir / "result.json").exists():
            if primary_rk_json.exists():
                rk_exp2_dir.mkdir(parents=True, exist_ok=True)
                (rk_exp2_dir / "result.json").write_text(primary_rk_json.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                run_m3_window_route(
                    window_id=wid,
                    method="R_K",
                    out_dir=rk_exp2_dir,
                    pose_cache_root=pose_cache,
                    use_muscle_physiology=primary_phys,
                    so_hz=args.so_hz,
                    coord_cutoff_hz=args.primary_cutoff_hz,
                    w_rhythm=args.w_rhythm,
                    neck_reserve_nm=args.neck_reserve_nm,
                    delta_flex_deg=0.0,
                    jrf_mode=args.jrf_mode if primary_phys else args.phys_off_jrf_mode,
                )
        counts["exp2"] += 1

        for method in ALL_8_METHODS:
            m_dir = dev_root / "exp2" / wid / method
            if not (m_dir / "result.json").exists():
                run_m3_window_route(
                    window_id=wid,
                    method=method,
                    out_dir=m_dir,
                    pose_cache_root=pose_cache,
                    use_muscle_physiology=primary_phys,
                    so_hz=args.so_hz,
                    coord_cutoff_hz=args.primary_cutoff_hz,
                    w_rhythm=args.w_rhythm,
                    neck_reserve_nm=args.neck_reserve_nm,
                    delta_flex_deg=0.0,
                    jrf_mode=args.jrf_mode if primary_phys else args.phys_off_jrf_mode,
                )
            counts["exp2"] += 1

        # 3. M3-Exp3 controlled sagittal neck-flexion perturbation (+0, +10, +20, +30 deg) on clean Han 16w
        if wid in exp3_set:
            for ang in split["exp3_perturbation_sagittal_flexion_deg"]:
                p_dir = dev_root / "exp3" / wid / f"deg_{int(round(ang)):02d}"
                if not (p_dir / "result.json").exists():
                    if abs(float(ang)) < 1e-12 and primary_rk_json.exists():
                        p_dir.mkdir(parents=True, exist_ok=True)
                        (p_dir / "result.json").write_text(
                            primary_rk_json.read_text(encoding="utf-8"), encoding="utf-8"
                        )
                    else:
                        run_m3_window_route(
                            window_id=wid,
                            method="R_K",
                            out_dir=p_dir,
                            pose_cache_root=pose_cache,
                            use_muscle_physiology=primary_phys,
                            so_hz=args.so_hz,
                            coord_cutoff_hz=args.primary_cutoff_hz,
                            w_rhythm=args.w_rhythm,
                            neck_reserve_nm=args.neck_reserve_nm,
                            delta_flex_deg=float(ang),
                            jrf_mode=args.jrf_mode if primary_phys else args.phys_off_jrf_mode,
                        )
                counts["exp3"] += 1

        print(f"[M3-DEV shard={args.shard_id}] Completed window {wid} ({counts})", flush=True)

    receipt = {
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "windows": my_windows,
        "counts": counts,
        "wall_seconds": float(time.monotonic() - t0),
    }
    rec_dir = dev_root / "shard_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / f"shard_{args.shard_id:02d}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[M3-DEV shard={args.shard_id}] ALL DONE in {receipt['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
