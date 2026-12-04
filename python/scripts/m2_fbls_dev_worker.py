"""8-shard worker for M2 (FBLS) Phase 2 Full Dev experiments (actor prep, IK pre-solve, Exp1 162 solves + Exp2 144 solves)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from motiogen.evalkit.alignment.m2_fbls_solver import (
    build_fbls_models,
    ensure_actor_scaled_fbls,
    get_han_full_record,
    load_han_stress_panel,
    run_m2_exp1_trial,
    run_m2_exp2_window_route,
    solve_or_load_fbls_ik,
)
from motiogen.evalkit.alignment.m2_m3_access import (
    ALL_8_METHODS,
    DISK,
    M2_DEV_SUBJECTS,
    OUT_M2,
    install_m2_m3_guard,
    load_m2_split,
)


def _copy_bytes(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(src.read_bytes())


def prep_all_actors(so_hz: float = 10.0, coord_cutoff_hz: float = 10.0, pelvis_mode: str = "uniform_1000") -> None:
    for aid in M2_DEV_SUBJECTS:
        rec = ensure_actor_scaled_fbls(aid)
        build_fbls_models(Path(rec["scaled_fbls_osim"]), OUT_M2 / "dev_full", pelvis_mode=pelvis_mode)
        print(f"[M2-PREP] Scaled FBLS + solver models ready for {aid} ({rec['mass_kg']} kg)", flush=True)

    # Reuse identical 50 Hz smoke IK caches & exact matching 10 Hz / lp10 / uniform_1000 smoke solves
    smoke_root = OUT_M2 / "smoke"
    smoke_ik = smoke_root / "ik_cache"
    if smoke_ik.exists():
        for aid_dir in sorted(smoke_ik.iterdir()):
            if not aid_dir.is_dir():
                continue
            for mid_dir in sorted(aid_dir.iterdir()):
                src_npz = mid_dir / "fbls_ik_50hz.npz"
                src_meta = mid_dir / "fbls_ik_meta.json"
                dst_dir = OUT_M2 / "ik_cache/exp1" / aid_dir.name / mid_dir.name
                if src_npz.exists() and src_meta.exists() and not (dst_dir / "fbls_ik_50hz.npz").exists():
                    _copy_bytes(src_npz, dst_dir / "fbls_ik_50hz.npz")
                    _copy_bytes(src_meta, dst_dir / "fbls_ik_meta.json")

    if abs(so_hz - 10.0) < 1e-6 and abs(coord_cutoff_hz - 10.0) < 1e-6 and pelvis_mode == "uniform_1000":
        smoke_map = {
            "base_10hz_lp10_p1000_physON_gold": "PhysON_X_gold",
            "physOFF_10hz_lp10_p1000_gold": "PhysOFF_X_gold",
            "zerofoot_10hz_lp10_p1000_physON": "PhysON_ZeroFoot",
        }
        split = load_m2_split()
        aid_by_mid = {r["motion_id"]: r["actor_id"].replace("/", "__") for r in split["dev_exp1_xpred_27_trials"]}
        seeded = 0
        runs_dir = smoke_root / "runs"
        if runs_dir.exists():
            for mid_dir in sorted(runs_dir.iterdir()):
                mid = mid_dir.name
                if mid not in aid_by_mid:
                    continue
                for s_vtag, dev_ctag in smoke_map.items():
                    s_res = mid_dir / s_vtag / "result.json"
                    s_ser = mid_dir / s_vtag / "scored_series.npz"
                    dst_dir = OUT_M2 / "dev_full/exp1" / dev_ctag / aid_by_mid[mid] / mid
                    if s_res.exists() and s_ser.exists() and not (dst_dir / "result.json").exists():
                        _copy_bytes(s_ser, dst_dir / "scored_series.npz")
                        obj = json.loads(s_res.read_text(encoding="utf-8"))
                        obj["series_npz"] = str((dst_dir / "scored_series.npz").resolve())
                        (dst_dir / "result.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
                        seeded += 1
        if seeded:
            print(f"[M2-PREP] Seeded {seeded} exact-matching smoke solves into dev_full/exp1.", flush=True)


def run_ik_shard(shard_id: int, num_shards: int) -> dict:
    split = load_m2_split()
    sp = load_han_stress_panel()
    sp_by_wid = {w["window_id"]: w for w in sp["windows"]}

    ik_jobs: list[tuple[str, tuple]] = []
    for row in split["dev_exp1_xpred_27_trials"]:
        ik_jobs.append(("exp1", (row["actor_id"], row["motion_id"])))
    for wrow in split["dev_exp2_k2_16_windows"]:
        wid = wrow["window_id"]
        for route in ("R_K",) + ALL_8_METHODS:
            ik_jobs.append(("exp2", (wid, wrow["actor_id"], route)))

    my_jobs = [jb for i, jb in enumerate(ik_jobs) if i % num_shards == shard_id]
    done = 0
    for kind, payload in my_jobs:
        if kind == "exp1":
            aid, mid = payload
            actor_rec = ensure_actor_scaled_fbls(aid)
            full_rec = get_han_full_record(aid, mid)
            with np.load(full_rec["states"]["path"], allow_pickle=False) as sz:
                t_250 = sz["time"].astype(float)
                q_250 = sz["q"].astype(float)
                cnames = [str(x) for x in sz["coordinate_names"]]
            ik_dir = OUT_M2 / "ik_cache/exp1" / aid.replace("/", "__") / mid
            solve_or_load_fbls_ik(actor_rec, t_250, cnames, q_250, ik_dir)
        else:
            wid, aid, route = payload
            actor_rec = ensure_actor_scaled_fbls(aid)
            w_rec = sp_by_wid[wid]
            prop_npz = (
                DISK
                / "outputs/20261129_s8_core2a_v2_han_xpred_and_propagation"
                / aid.replace("/", "__")
                / "propagation"
                / wid
                / route
                / "propagation.npz"
            )
            with np.load(prop_npz, allow_pickle=False) as pz:
                t_prop = pz["time"].astype(float)
            if route == "R_K":
                with np.load(w_rec["reference_k"]["path"], allow_pickle=False) as rz:
                    t_all = rz["time"].astype(float)
                    q_all = rz["q"].astype(float)
                    cnames = [str(x) for x in rz["coordinate_names"]]
                idx = np.clip(np.searchsorted(t_all, t_prop), 0, len(t_all) - 1)
                for ki in range(len(idx)):
                    jc = idx[ki]
                    if jc > 0 and abs(t_all[jc - 1] - t_prop[ki]) < abs(t_all[jc] - t_prop[ki]):
                        idx[ki] = jc - 1
                q_250 = q_all[idx]
            else:
                eval_npz = (
                    DISK
                    / "outputs/20261129_s8_prep_part2_han_k2_stress/evaluations/C"
                    / aid.replace("/", "__")
                    / f"{wid}_{route}"
                    / "evaluation_trajectory.npz"
                )
                with np.load(eval_npz, allow_pickle=False) as ez:
                    t_ev = ez["time"].astype(float)
                    q_ev = ez["q"].astype(float)
                    cnames = [str(x) for x in ez["coordinate_names"]]
                idx_ev = np.clip(np.searchsorted(t_ev, t_prop), 0, len(t_ev) - 1)
                for ki in range(len(idx_ev)):
                    jc = idx_ev[ki]
                    if jc > 0 and abs(t_ev[jc - 1] - t_prop[ki]) < abs(t_ev[jc] - t_prop[ki]):
                        idx_ev[ki] = jc - 1
                keep = np.abs(t_ev[idx_ev] - t_prop) <= 1e-5
                t_prop = t_prop[keep]
                q_250 = q_ev[idx_ev[keep]]
            ik_dir = OUT_M2 / "ik_cache/exp2" / wid / route
            solve_or_load_fbls_ik(actor_rec, t_prop, cnames, q_250, ik_dir)
        done += 1
        if done % 5 == 0 or done == len(my_jobs):
            print(f"[M2-IK shard={shard_id}] {done}/{len(my_jobs)} IK trajectories ready", flush=True)
    return {"ik_jobs_done": done}


def run_solve_shard(
    shard_id: int,
    num_shards: int,
    so_hz: float,
    coord_cutoff_hz: float,
    pelvis_mode: str,
    exp2_phys_on: bool,
) -> dict:
    split = load_m2_split()
    dev_root = OUT_M2 / "dev_full"

    # Build full 162 Exp1 + 144 Exp2 solve list and balance across shards via deterministic LPT bin-packing
    exp1_cells = [
        ("PhysON_X_gold", "X_gold", True),
        ("PhysON_J", "J", True),
        ("PhysON_L", "L", True),
        ("PhysON_ZeroFoot", "ZeroFoot", True),
        ("PhysOFF_X_gold", "X_gold", False),
        ("PhysOFF_J", "J", False),
    ]
    sec_per_frame_family = {"other": 4.8, "squat": 4.8, "jump": 3.5, "static": 1.3, "walk": 2.2}
    weighted_jobs: list[tuple[float, str, str, tuple]] = []

    for row in split["dev_exp1_xpred_27_trials"]:
        aid = row["actor_id"]
        mid = row["motion_id"]
        pred_p = (
            DISK
            / "outputs/20261129_s8_core2a_v2_han_xpred_and_propagation"
            / aid.replace("/", "__")
            / "prediction"
            / mid
            / "predictions.npz"
        )
        with np.load(pred_p, allow_pickle=False) as pz:
            elig_cnt = int(np.sum(pz["eligible"][::25]))
        spf = sec_per_frame_family.get(row["family"], 3.0)
        for ctag, load_name, phys_on in exp1_cells:
            odir = dev_root / "exp1" / ctag / aid.replace("/", "__") / mid
            cost = 0.1 if (odir / "result.json").exists() else (12.0 + spf * elig_cnt)
            weighted_jobs.append((cost, f"exp1:{mid}:{ctag}", "exp1", (aid, mid, ctag, load_name, phys_on)))

    for wrow in split["dev_exp2_k2_16_windows"]:
        wid = wrow["window_id"]
        aid = wrow["actor_id"]
        prop_p = (
            DISK
            / "outputs/20261129_s8_core2a_v2_han_xpred_and_propagation"
            / aid.replace("/", "__")
            / "propagation"
            / wid
            / "R_K"
            / "propagation.npz"
        )
        with np.load(prop_p, allow_pickle=False) as pz:
            sup = pz["support"][::25]
            w_cnt = int(np.sum(sup)) if np.any(sup) else max(4, len(sup) - 4)
        for route in ("R_K",) + ALL_8_METHODS:
            odir = dev_root / "exp2" / wid / route
            cost = 0.1 if (odir / "result.json").exists() else (12.0 + 2.8 * w_cnt)
            weighted_jobs.append((cost, f"exp2:{wid}:{route}", "exp2", (wid, route)))

    weighted_jobs.sort(key=lambda t: (-t[0], t[1]))
    shard_bins: list[list[tuple[str, tuple]]] = [[] for _ in range(num_shards)]
    shard_loads = [0.0] * num_shards
    for cost, _, kind, payload in weighted_jobs:
        best_s = min(range(num_shards), key=lambda s: (shard_loads[s], s))
        shard_bins[best_s].append((kind, payload))
        shard_loads[best_s] += cost

    my_jobs = shard_bins[shard_id]
    print(
        f"[M2-SOLVE shard={shard_id}] Assigned {len(my_jobs)} jobs (est load={shard_loads[shard_id]:.0f}s)",
        flush=True,
    )
    c_exp1, c_exp2 = 0, 0
    for idx, (kind, payload) in enumerate(my_jobs, 1):
        if kind == "exp1":
            aid, mid, ctag, load_name, phys_on = payload
            odir = dev_root / "exp1" / ctag / aid.replace("/", "__") / mid
            if not (odir / "result.json").exists():
                run_m2_exp1_trial(
                    actor_id=aid,
                    motion_id=mid,
                    load_name=load_name,
                    use_muscle_physiology=phys_on,
                    out_dir=odir,
                    so_hz=so_hz,
                    coord_cutoff_hz=coord_cutoff_hz,
                    pelvis_mode=pelvis_mode,
                )
            c_exp1 += 1
        else:
            wid, route = payload
            odir = dev_root / "exp2" / wid / route
            if not (odir / "result.json").exists():
                run_m2_exp2_window_route(
                    window_id=wid,
                    route=route,
                    use_muscle_physiology=exp2_phys_on,
                    out_dir=odir,
                    so_hz=so_hz,
                    coord_cutoff_hz=coord_cutoff_hz,
                    pelvis_mode=pelvis_mode,
                )
            c_exp2 += 1
        if idx % 5 == 0 or idx == len(my_jobs):
            print(
                f"[M2-SOLVE shard={shard_id}] {idx}/{len(my_jobs)} done (exp1={c_exp1}, exp2={c_exp2})",
                flush=True,
            )
    return {"exp1_done": c_exp1, "exp2_done": c_exp2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep_actors", "ik_all", "solve_all"), required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--so-hz", type=float, default=10.0)
    parser.add_argument("--coord-cutoff-hz", type=float, default=10.0)
    parser.add_argument("--pelvis-mode", type=str, default="uniform_1000")
    parser.add_argument("--exp2-phys-on", type=int, default=1)
    args = parser.parse_args()

    install_m2_m3_guard(allow_notes_write=False)
    t0 = time.monotonic()

    if args.stage == "prep_actors":
        prep_all_actors(so_hz=args.so_hz, coord_cutoff_hz=args.coord_cutoff_hz, pelvis_mode=args.pelvis_mode)
        return

    rec_dir = OUT_M2 / "dev_full/shard_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "ik_all":
        stats = run_ik_shard(args.shard_id, args.num_shards)
    else:
        stats = run_solve_shard(
            args.shard_id,
            args.num_shards,
            so_hz=args.so_hz,
            coord_cutoff_hz=args.coord_cutoff_hz,
            pelvis_mode=args.pelvis_mode,
            exp2_phys_on=bool(args.exp2_phys_on),
        )
    receipt = {
        "stage": args.stage,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "stats": stats,
        "wall_seconds": float(time.monotonic() - t0),
    }
    (rec_dir / f"{args.stage}_shard_{args.shard_id:02d}.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M2-{args.stage} shard={args.shard_id}] ALL DONE in {receipt['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
