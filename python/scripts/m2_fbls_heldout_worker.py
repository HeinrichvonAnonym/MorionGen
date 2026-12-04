"""Zero-tuning <=4-shard worker for M2 (FBLS) Phase 3 Held-out validation on Han KX2-B (s005, s007 primary + s003 separately tabulated)."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import opensim as osim
osim.Logger.setLevelString("error")

from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
from motiogen.evalkit.alignment.core.s8_core2a_propagation import shoe_geometry
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays
from motiogen.evalkit.alignment.m2_fbls_solver import (
    FBLS_SEGMENTS,
    LOAD_KEY_MAP_V2,
    PELVIS_6,
    VIRTUAL_MARKER_WEIGHTS,
    _compute_neutral_marker_locals,
    _neutral_segment_lengths,
    build_fbls_models,
    execute_fbls_dynamics_and_so,
    solve_or_load_fbls_ik,
)
from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    ALL_8_METHODS,
    FBLS_MODEL_PATH,
    KX2B_OUT,
    M2_HELDOUT_ALL_SUBJECTS,
    M2_HELDOUT_PRIMARY_CLEAN_SUBJECTS,
    OUT_HELDOUT_M2,
    ROOT,
    install_m2_m3_heldout_guard,
    load_m2_frozen_config,
    require_m2_heldout_subject,
    sha256_file,
)

_KX2B_CACHE: dict[str, Any] = {}


def load_kx2b_manifests() -> dict[str, Any]:
    if _KX2B_CACHE:
        return _KX2B_CACHE

    dyn_reg = json.loads((KX2B_OUT / "dynamics/registration.json").read_text(encoding="utf-8"))
    exec_plan = json.loads((KX2B_OUT / "dynamics/execution_plan.json").read_text(encoding="utf-8"))
    panel = json.loads((KX2B_OUT / "panel.json").read_text(encoding="utf-8"))
    sel_panel = json.loads((KX2B_OUT / "selected_panel.json").read_text(encoding="utf-8"))
    shoe_att = json.loads((KX2B_OUT / "dynamics/rigid_shoe_attachments.json").read_text(encoding="utf-8"))
    win_exc = json.loads(
        (ROOT / "config/evalkit_osim_alignment_v1/kx2b_window_exception_authorization_v1.json").read_text(
            encoding="utf-8"
        )
    )

    models_by_actor = {m["actor_id"]: m for m in dyn_reg["models"]}
    records_by_key = {(r["actor_id"], r["motion_id"]): r for r in dyn_reg["records"]}

    pred_set = set(exec_plan["prediction_motions"])
    candidates = sorted(
        [r for r in dyn_reg["records"] if r["motion_id"] in pred_set],
        key=lambda r: (r["actor_id"], r["motion_id"]),
    )

    # 1. Exact Dev-matched `s8_core2a` deterministic panel rule (17 trials)
    s8_names: set[str] = set()
    for actor in M2_HELDOUT_ALL_SUBJECTS:
        for family in ("static", "walk", "squat", "jump", "other"):
            grp = [r for r in candidates if r["actor_id"] == actor and r["family"] == family]
            if grp:
                s8_names.add(grp[0]["motion_id"])
    s8_names.update(r["motion_id"] for r in candidates if r["family"] == "walk")
    s8_names.update(w["motion_id"] for w in sel_panel["windows"])

    # 2. Exact `kx2b_predict.py` deterministic_panel rule (42 trials: s8_names + all jump candidates)
    kx2b_panel_names = set(s8_names)
    kx2b_panel_names.update(r["motion_id"] for r in candidates if r["family"] in ("walk", "jump"))

    exp1_trials: list[dict[str, Any]] = []
    for r in candidates:
        mid = r["motion_id"]
        if mid not in kx2b_panel_names:
            continue
        aid = require_m2_heldout_subject(r["actor_id"])
        exp1_trials.append(
            {
                "actor_id": aid,
                "motion_id": mid,
                "action": r["action"],
                "family": r["family"],
                "stratum": "jump" if r["family"] == "jump" else "non_jump",
                "is_full_alias": bool(mid.endswith("_full")),
                "in_dev_matched_s8_panel_17": bool(mid in s8_names),
                "subject_stratum": "primary_clean" if aid in M2_HELDOUT_PRIMARY_CLEAN_SUBJECTS else "s003_separate",
                "eligible_optical_frames_250hz": int(r["eligible_optical_frames"]),
            }
        )

    not_selected_92 = [
        {
            "actor_id": r["actor_id"],
            "motion_id": r["motion_id"],
            "action": r["action"],
            "family": r["family"],
            "is_full_alias": bool(r["motion_id"].endswith("_full")),
            "eligible_optical_frames_250hz": int(r["eligible_optical_frames"]),
        }
        for r in candidates
        if r["motion_id"] not in kx2b_panel_names
    ]

    exp2_windows: list[dict[str, Any]] = []
    for w in panel["windows"]:
        aid = require_m2_heldout_subject(w["actor_id"])
        is_chair = w.get("action") == "chair"
        exp2_windows.append(
            {
                **w,
                "actor_id": aid,
                "support_stratum": "unmeasured_chair" if is_chair else "force_supported",
                "subject_stratum": "primary_clean" if aid in M2_HELDOUT_PRIMARY_CLEAN_SUBJECTS else "s003_separate",
            }
        )

    shoe_local_by_actor = {
        a["actor_id"]: {k: np.asarray(v, dtype=float) for k, v in a["local_vertices_calcn"].items()}
        for a in shoe_att["actors"]
    }

    _KX2B_CACHE.update(
        models_by_actor=models_by_actor,
        records_by_key=records_by_key,
        all_134_candidates_count=len(candidates),
        exp1_trials_42=exp1_trials,
        exp1_not_selected_92=not_selected_92,
        exp2_windows_10=exp2_windows,
        exp2_missing_windows_2=win_exc["missing_windows"],
        shoe_local_by_actor=shoe_local_by_actor,
    )
    return _KX2B_CACHE


def ensure_heldout_actor_scaled_fbls(actor_id: str) -> dict[str, Any]:
    """Scale FBLSmodel.osim once per KX2-B Han actor using identical neutral 7-segment homologous logic as Dev."""
    aid = require_m2_heldout_subject(actor_id)
    kx2b = load_kx2b_manifests()
    m_meta = kx2b["models_by_actor"][aid]

    actor_dir = OUT_HELDOUT_M2 / "actor_models" / aid.replace("/", "__")
    scaled_osim = actor_dir / "scaled_fbls.osim"
    receipt_json = actor_dir / "scaling_receipt.json"
    if scaled_osim.exists() and receipt_json.exists():
        return json.loads(receipt_json.read_text(encoding="utf-8"))

    mk_ref = m_meta["parent"]
    if sha256_file(mk_ref["path"]) != mk_ref["sha256"]:
        raise ValueError(f"Held-out M_K_actor.osim SHA-256 mismatch for {aid}")
    if sha256_file(m_meta["model"]["path"]) != m_meta["model"]["sha256"]:
        raise ValueError(f"Held-out M_X.osim SHA-256 mismatch for {aid}")

    mass_kg = float(m_meta["target_mass_kg"])
    height_m = float(m_meta["height_m"])

    actor_dir.mkdir(parents=True, exist_ok=True)
    m_raj = osim.Model(str(mk_ref["path"]))
    target_len = _neutral_segment_lengths(m_raj, knee_joint_prefix="walker_knee")

    m_fbls = osim.Model(str(FBLS_MODEL_PATH))
    base_len = _neutral_segment_lengths(m_fbls, knee_joint_prefix="knee")
    factors = {k: float(target_len[k] / base_len[k]) for k in target_len}

    state = m_fbls.initSystem()
    scales = osim.ScaleSet()
    for seg_name, bodies in FBLS_SEGMENTS.items():
        fac = factors[seg_name]
        for bname in bodies:
            s = osim.Scale()
            s.setSegmentName(bname)
            s.setScaleFactors(osim.Vec3(fac, fac, fac))
            s.setApply(True)
            scales.cloneAndAppend(s)
    m_fbls.scale(state, scales, True, mass_kg)

    for cname in PELVIS_6:
        c = m_fbls.updCoordinateSet().get(cname)
        c.setRangeMin(-1000.0)
        c.setRangeMax(1000.0)
        c.setDefaultClamped(False)

    fbls_stations = _compute_neutral_marker_locals(m_fbls, knee_joint_prefix="knee")
    for mname in VIRTUAL_MARKER_WEIGHTS:
        bname, loc = fbls_stations[mname]
        m_fbls.addMarker(
            osim.Marker(
                mname,
                m_fbls.getBodySet().get(bname),
                osim.Vec3(float(loc[0]), float(loc[1]), float(loc[2])),
            )
        )
    m_fbls.finalizeConnections()
    m_fbls.printToXML(str(scaled_osim))

    raj_stations = _compute_neutral_marker_locals(m_raj, knee_joint_prefix="walker_knee")
    receipt = {
        "actor_id": aid,
        "mass_kg": mass_kg,
        "height_m": height_m,
        "m_k_actor_osim": mk_ref,
        "scaled_fbls_osim": str(scaled_osim),
        "scaled_fbls_sha256": sha256_file(scaled_osim),
        "segment_factors": factors,
        "target_lengths_m": target_len,
        "base_lengths_m": base_len,
        "raj_marker_locals": {k: [v[0], v[1].tolist()] for k, v in raj_stations.items()},
    }
    receipt_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def get_or_build_rk_window_j_wrench(w_meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute or load R_K's J control wrench on the exact common window support using frozen kx2b_propagation math."""
    wid = w_meta["window_id"]
    aid = w_meta["actor_id"]
    mid = w_meta["motion_id"]
    cache_dir = OUT_HELDOUT_M2 / "rk_prop_cache"
    cache_npz = cache_dir / f"{wid}_rk_j.npz"
    if cache_npz.exists():
        with np.load(cache_npz, allow_pickle=False) as cz:
            return cz["time"].astype(float), cz["support"].astype(bool), cz["wrench_j"].astype(float)

    # Read common window time & support mask from ardy's propagation.npz (identical across all 8 baselines in kx2b_propagation.py)
    ardy_prop = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "propagation" / wid / "ardy/propagation.npz"
    with np.load(ardy_prop, allow_pickle=False) as pz:
        t_prop = pz["time"].astype(float)
        sup_prop = pz["support"].astype(bool)

    if not np.any(sup_prop):
        wrench_j = np.zeros((len(t_prop), 2, 6), dtype=float)
    else:
        kx2b = load_kx2b_manifests()
        m_meta = kx2b["models_by_actor"][aid]
        mass_kg = float(m_meta["target_mass_kg"])
        height_m = float(m_meta["height_m"])
        local = kx2b["shoe_local_by_actor"][aid]

        nat_res_p = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "native" / mid / "result.json"
        nat_res = json.loads(nat_res_p.read_text(encoding="utf-8"))
        nat_arr_p = Path(nat_res["arrays"]["path"])
        if sha256_file(nat_arr_p) != nat_res["arrays"]["sha256"]:
            raise ValueError(f"Native arrays SHA mismatch on {aid}/{mid}")
        with np.load(nat_arr_p, allow_pickle=False) as wz:
            t_whole = wz["time"].astype(float)
            sel = (t_whole >= float(w_meta["bounds_s"][0]) - 1e-9) & (t_whole <= float(w_meta["bounds_s"][1]) + 1e-9)
            if int(np.sum(sel)) != len(t_prop) or float(np.max(np.abs(t_whole[sel] - t_prop))) > 1e-6:
                raise RuntimeError(f"R_K native window slice mismatch on {wid}")
            req_lp10 = lowpass(wz["required"][sel], sup_prop, 10)[0]
            jnt_lp10 = lowpass(wz["joint_moments"][sel], sup_prop, 10)[0]
            com_w = wz["COM"][sel]
            jpts_w = wz["joint_points"][sel]
            f_orig = wz["foot_origin"][sel]
            f_rot = wz["foot_rotation"][sel]
            f_sub = wz["foot_subtree"]

        poly, _, heights = shoe_geometry(f_orig, f_rot, local)
        business = {
            "time": t_prop,
            "required": req_lp10,
            "COM": com_w,
            "joint_moments": jnt_lp10,
            "joint_points": jpts_w,
            "foot_subtree": f_sub,
            "optical_valid": sup_prop,
            "evaluation_support": sup_prop,
            "polygons": poly,
            "optical_contact": heights <= 0.02,
        }
        outputs, _ = predict_arrays(business, mass_kg, height_m, [("minimum_joint_moment_temporal", 0.0001)])
        wrench_j = outputs["minimum_joint_moment_temporal_0.0001"].astype(float)

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, time=t_prop, support=sup_prop, wrench_j=wrench_j)
    return t_prop, sup_prop, wrench_j


def prep_actors_and_ledger(pelvis_mode: str) -> None:
    kx2b = load_kx2b_manifests()
    for aid in M2_HELDOUT_ALL_SUBJECTS:
        rec = ensure_heldout_actor_scaled_fbls(aid)
        build_fbls_models(Path(rec["scaled_fbls_osim"]), OUT_HELDOUT_M2, pelvis_mode=pelvis_mode)
        print(f"[M2-HELDOUT-PREP] Scaled FBLS + solver models ready for {aid} ({rec['mass_kg']} kg)", flush=True)

    for w_meta in kx2b["exp2_windows_10"]:
        get_or_build_rk_window_j_wrench(w_meta)

    ledger = {
        "schema": "m2-kx2b-heldout-denominator-ledger-v1",
        "source_xpred_total_records": kx2b["all_134_candidates_count"],
        "kx2b_deterministic_panel_evaluated_count": len(kx2b["exp1_trials_42"]),
        "dev_matched_s8_panel_subset_count": sum(
            1 for r in kx2b["exp1_trials_42"] if r["in_dev_matched_s8_panel_17"]
        ),
        "non_selected_repetitive_records_count": len(kx2b["exp1_not_selected_92"]),
        "exp1_evaluated_trials_42": kx2b["exp1_trials_42"],
        "exp1_not_selected_records_92": kx2b["exp1_not_selected_92"],
        "exp2_planned_windows": 12,
        "exp2_executable_windows_10": [
            {
                "window_id": w["window_id"],
                "actor_id": w["actor_id"],
                "motion_id": w["motion_id"],
                "action": w.get("action"),
                "support_stratum": w["support_stratum"],
                "subject_stratum": w["subject_stratum"],
            }
            for w in kx2b["exp2_windows_10"]
        ],
        "exp2_authorized_missing_windows_2": kx2b["exp2_missing_windows_2"],
    }
    (OUT_HELDOUT_M2 / "heldout_denominator_ledger.json").write_text(
        json.dumps(ledger, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[M2-HELDOUT-PREP] Wrote heldout_denominator_ledger.json (42 Exp1 panel trials + 10 Exp2 windows + 2 missing windows).",
        flush=True,
    )


def run_ik_shard(shard_id: int, num_shards: int) -> dict[str, Any]:
    kx2b = load_kx2b_manifests()
    ik_jobs: list[tuple[str, Any]] = []
    for trow in kx2b["exp1_trials_42"]:
        ik_jobs.append(("exp1", trow))
    for wrow in kx2b["exp2_windows_10"]:
        for route in ("R_K",) + ALL_8_METHODS:
            ik_jobs.append(("exp2", (wrow, route)))

    my_jobs = [jb for i, jb in enumerate(ik_jobs) if i % num_shards == shard_id]
    done = 0
    for kind, payload in my_jobs:
        if kind == "exp1":
            aid, mid = payload["actor_id"], payload["motion_id"]
            actor_rec = ensure_heldout_actor_scaled_fbls(aid)
            full_rec = kx2b["records_by_key"][(aid, mid)]
            if sha256_file(full_rec["states"]["path"]) != full_rec["states"]["sha256"]:
                raise ValueError(f"States SHA mismatch on {aid}/{mid}")
            with np.load(full_rec["states"]["path"], allow_pickle=False) as sz:
                t_250 = sz["time"].astype(float)
                q_250 = sz["q"].astype(float)
                cnames = [str(x) for x in sz["coordinate_names"]]
            ik_dir = OUT_HELDOUT_M2 / "ik_cache/exp1" / aid.replace("/", "__") / mid
            solve_or_load_fbls_ik(actor_rec, t_250, cnames, q_250, ik_dir)
        else:
            wrow, route = payload
            wid, aid = wrow["window_id"], wrow["actor_id"]
            actor_rec = ensure_heldout_actor_scaled_fbls(aid)
            if route == "R_K":
                t_prop, _, _ = get_or_build_rk_window_j_wrench(wrow)
                rk_p = Path(wrow["reference_k"]["path"])
                if sha256_file(rk_p) != wrow["reference_k"]["sha256"]:
                    raise ValueError(f"reference_k SHA mismatch on {wid}")
                with np.load(rk_p, allow_pickle=False) as rz:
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
                prop_p = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "propagation" / wid / route / "propagation.npz"
                with np.load(prop_p, allow_pickle=False) as pz:
                    t_prop = pz["time"].astype(float)
                eval_p = KX2B_OUT / "evaluations/C" / aid.replace("/", "__") / f"{wid}_{route}/evaluation_trajectory.npz"
                with np.load(eval_p, allow_pickle=False) as ez:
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
            ik_dir = OUT_HELDOUT_M2 / "ik_cache/exp2" / wid / route
            solve_or_load_fbls_ik(actor_rec, t_prop, cnames, q_250, ik_dir)
        done += 1
        if done % 5 == 0 or done == len(my_jobs):
            print(f"[M2-HELDOUT-IK shard={shard_id}] {done}/{len(my_jobs)} IK trajectories ready", flush=True)
    return {"ik_jobs_done": done}


def _solve_one_exp1_cell(
    trow: dict[str, Any],
    load_name: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    so_hz: float,
    coord_cutoff_hz: float,
    pelvis_mode: str,
) -> dict[str, Any]:
    kx2b = load_kx2b_manifests()
    aid, mid = trow["actor_id"], trow["motion_id"]
    actor_rec = ensure_heldout_actor_scaled_fbls(aid)
    full_rec = kx2b["records_by_key"][(aid, mid)]

    pred_dir = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "prediction" / mid
    pred_res = json.loads((pred_dir / "result.json").read_text(encoding="utf-8"))
    src_res_p = Path(pred_res["source"]["path"])
    if sha256_file(src_res_p) != pred_res["source"]["sha256"]:
        raise ValueError(f"Native source result SHA mismatch on {aid}/{mid}")
    src_res = json.loads(src_res_p.read_text(encoding="utf-8"))
    nat_arr_p = Path(src_res["arrays"]["path"])
    if sha256_file(nat_arr_p) != src_res["arrays"]["sha256"]:
        raise ValueError(f"Native arrays SHA mismatch on {aid}/{mid}")

    with np.load(full_rec["states"]["path"], allow_pickle=False) as sz:
        t_states = sz["time"].astype(float)
        q_states = sz["q"].astype(float)
        cnames_raj = [str(x) for x in sz["coordinate_names"]]

    with np.load(pred_dir / "predictions.npz", allow_pickle=False) as pz, np.load(
        nat_arr_p, allow_pickle=False
    ) as nz:
        time_250 = pz["time"].astype(float)
        elig_250 = pz["eligible"].astype(bool)
        if load_name == "X_gold":
            wrench_250 = nz["gold_lp10"].astype(float)
        elif load_name in LOAD_KEY_MAP_V2:
            wrench_250 = pz[LOAD_KEY_MAP_V2[load_name]].astype(float)
        elif load_name == "ZeroFoot":
            wrench_250 = np.zeros_like(nz["gold_lp10"], dtype=float)
        else:
            raise ValueError(f"Unknown M2 load_name: {load_name}")

    if len(t_states) != len(time_250) or float(np.max(np.abs(t_states - time_250))) > 1e-5:
        raise RuntimeError(f"States vs predictions 250 Hz time mismatch on {aid}/{mid}")

    ik_dir = OUT_HELDOUT_M2 / "ik_cache/exp1" / aid.replace("/", "__") / mid
    ik_bundle = solve_or_load_fbls_ik(actor_rec, time_250, cnames_raj, q_states, ik_dir)

    res = execute_fbls_dynamics_and_so(
        actor_receipt=actor_rec,
        ik_bundle=ik_bundle,
        time_250=time_250,
        eligible_250=elig_250,
        wrench_250_raw=wrench_250,
        load_name=load_name,
        use_muscle_physiology=use_muscle_physiology,
        out_dir=out_dir,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        pelvis_mode=pelvis_mode,
        score_all_frames_when_unmeasured=False,
    )
    res["motion_id"] = mid
    res["action"] = trow["action"]
    res["family"] = trow["family"]
    res["stratum"] = trow["stratum"]
    res["is_full_alias"] = trow["is_full_alias"]
    res["in_dev_matched_s8_panel_17"] = trow["in_dev_matched_s8_panel_17"]
    res["subject_stratum"] = trow["subject_stratum"]
    (Path(out_dir) / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def _solve_one_exp2_cell(
    wrow: dict[str, Any],
    route: str,
    use_muscle_physiology: bool,
    out_dir: Path,
    so_hz: float,
    coord_cutoff_hz: float,
    pelvis_mode: str,
) -> dict[str, Any]:
    wid, aid = wrow["window_id"], wrow["actor_id"]
    actor_rec = ensure_heldout_actor_scaled_fbls(aid)

    if route == "R_K":
        t_prop, sup_prop, wrench_j = get_or_build_rk_window_j_wrench(wrow)
        rk_p = Path(wrow["reference_k"]["path"])
        with np.load(rk_p, allow_pickle=False) as rz:
            t_all = rz["time"].astype(float)
            q_all = rz["q"].astype(float)
            cnames_raj = [str(x) for x in rz["coordinate_names"]]
        idx = np.clip(np.searchsorted(t_all, t_prop), 0, len(t_all) - 1)
        for ki in range(len(idx)):
            jc = idx[ki]
            if jc > 0 and abs(t_all[jc - 1] - t_prop[ki]) < abs(t_all[jc] - t_prop[ki]):
                idx[ki] = jc - 1
        if float(np.max(np.abs(t_all[idx] - t_prop))) > 1e-5:
            raise RuntimeError(f"R_K window time mismatch on {wid}")
        q_250 = q_all[idx]
    else:
        prop_p = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "propagation" / wid / route / "propagation.npz"
        with np.load(prop_p, allow_pickle=False) as pz:
            t_prop = pz["time"].astype(float)
            sup_prop = pz["support"].astype(bool)
            j_key = "minimum_joint_moment_temporal_0.0001__control_prediction"
            wrench_j = (
                pz[j_key].astype(float)
                if j_key in pz.files
                else np.zeros((len(t_prop), 2, 6), dtype=float)
            )
        eval_p = KX2B_OUT / "evaluations/C" / aid.replace("/", "__") / f"{wid}_{route}/evaluation_trajectory.npz"
        with np.load(eval_p, allow_pickle=False) as ez:
            t_ev = ez["time"].astype(float)
            q_ev = ez["q"].astype(float)
            cnames_raj = [str(x) for x in ez["coordinate_names"]]
        idx_ev = np.clip(np.searchsorted(t_ev, t_prop), 0, len(t_ev) - 1)
        for ki in range(len(idx_ev)):
            jc = idx_ev[ki]
            if jc > 0 and abs(t_ev[jc - 1] - t_prop[ki]) < abs(t_ev[jc] - t_prop[ki]):
                idx_ev[ki] = jc - 1
        keep_prop = np.abs(t_ev[idx_ev] - t_prop) <= 1e-5
        t_prop = t_prop[keep_prop]
        sup_prop = sup_prop[keep_prop]
        wrench_j = wrench_j[keep_prop]
        q_250 = q_ev[idx_ev[keep_prop]]

    ik_dir = OUT_HELDOUT_M2 / "ik_cache/exp2" / wid / route
    ik_bundle = solve_or_load_fbls_ik(actor_rec, t_prop, cnames_raj, q_250, ik_dir)

    res = execute_fbls_dynamics_and_so(
        actor_receipt=actor_rec,
        ik_bundle=ik_bundle,
        time_250=t_prop,
        eligible_250=sup_prop,
        wrench_250_raw=wrench_j,
        load_name="J_route",
        use_muscle_physiology=use_muscle_physiology,
        out_dir=out_dir,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        pelvis_mode=pelvis_mode,
        score_all_frames_when_unmeasured=(wrow["support_stratum"] == "unmeasured_chair"),
    )
    res["window_id"] = wid
    res["route"] = route
    res["motion_id"] = wrow["motion_id"]
    res["action"] = wrow.get("action")
    res["support_stratum"] = wrow["support_stratum"]
    res["subject_stratum"] = wrow["subject_stratum"]
    (Path(out_dir) / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_solve_shard(
    stage: str,
    shard_id: int,
    num_shards: int,
    max_new_frames: int = 0,
    batch_tag: str = "",
) -> dict[str, Any]:
    kx2b = load_kx2b_manifests()
    cfg = load_m2_frozen_config()
    fp = cfg["frozen_solver_parameters"]
    so_hz = float(fp["so_evaluation_grid_hz"])
    cutoff_hz = float(fp["coord_lowpass_hz"])
    pelvis_mode = str(fp["pelvis_mode"])
    phys_on = bool(fp["use_muscle_physiology"])

    if num_shards < 1 or num_shards > 6:
        raise ValueError(f"M2 FBLS num_shards={num_shards} exceeds hard memory-safety cap (max 6, mandated 4)")

    try:
        _libc = ctypes.CDLL("libc.so.6")
    except Exception:
        _libc = None

    sec_per_frame_family = {"other": 4.5, "squat": 4.5, "jump": 3.4, "static": 1.3, "walk": 2.2}
    weighted_jobs: list[tuple[float, str, str, int, Any]] = []

    if stage == "solve_exp1":
        for trow in kx2b["exp1_trials_42"]:
            aid, mid = trow["actor_id"], trow["motion_id"]
            pred_p = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "prediction" / mid / "predictions.npz"
            with np.load(pred_p, allow_pickle=False) as pz:
                elig_cnt = int(np.sum(pz["eligible"][::25]))
            spf = sec_per_frame_family.get(trow["family"], 3.0)
            for load_name in fp["heldout_exp1_load_chains"]:
                ctag = f"PhysON_{load_name}"
                odir = OUT_HELDOUT_M2 / "exp1" / ctag / aid.replace("/", "__") / mid
                cost = 0.0 if (odir / "result.json").exists() else (10.0 + spf * elig_cnt)
                weighted_jobs.append((cost, f"exp1:{mid}:{ctag}", "exp1", elig_cnt, (trow, ctag, load_name)))
    elif stage == "solve_exp2":
        for wrow in kx2b["exp2_windows_10"]:
            wid, aid = wrow["window_id"], wrow["actor_id"]
            prop_p = KX2B_OUT / "dynamics" / aid.replace("/", "__") / "propagation" / wid / "ardy/propagation.npz"
            with np.load(prop_p, allow_pickle=False) as pz:
                sup = pz["support"][::25]
                w_cnt = int(np.sum(sup)) if np.any(sup) else max(4, len(sup) - 4)
            for route in ("R_K",) + ALL_8_METHODS:
                odir = OUT_HELDOUT_M2 / "exp2" / wid / route
                cost = 0.0 if (odir / "result.json").exists() else (10.0 + 2.8 * w_cnt)
                weighted_jobs.append((cost, f"exp2:{wid}:{route}", "exp2", w_cnt, (wrow, route)))
    else:
        raise ValueError(f"Unexpected solve stage: {stage}")

    weighted_jobs.sort(key=lambda t: (-t[0], t[1]))
    shard_bins: list[list[tuple[str, int, Any]]] = [[] for _ in range(num_shards)]
    shard_loads = [0.0] * num_shards
    for cost, _, kind, fcnt, payload in weighted_jobs:
        best_s = min(range(num_shards), key=lambda s: (shard_loads[s], s))
        shard_bins[best_s].append((kind, fcnt, payload))
        shard_loads[best_s] += cost

    my_jobs = shard_bins[shard_id]
    btag_label = f" batch={batch_tag}" if batch_tag else ""
    print(
        f"[M2-HELDOUT {stage}{btag_label} shard={shard_id}] Assigned {len(my_jobs)} total shard jobs "
        f"(remaining est load={shard_loads[shard_id]:.0f}s, max_new_frames={max_new_frames})",
        flush=True,
    )
    def _run_isolated_cell(fn, **kwargs) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            try:
                fn(**kwargs)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)
        _, wstatus = os.waitpid(pid, 0)
        if not os.WIFEXITED(wstatus) or os.WEXITSTATUS(wstatus) != 0:
            raise RuntimeError(f"Isolated OpenSim cell subprocess failed (wstatus={wstatus}) for {kwargs.get('out_dir')}")

    new_jobs_solved = 0
    new_frames_solved = 0
    already_done = 0
    deferred = 0
    for idx, (kind, fcnt, payload) in enumerate(my_jobs, 1):
        if kind == "exp1":
            trow, ctag, load_name = payload
            odir = OUT_HELDOUT_M2 / "exp1" / ctag / trow["actor_id"].replace("/", "__") / trow["motion_id"]
            if (odir / "result.json").exists():
                already_done += 1
                continue
            if max_new_frames > 0 and new_jobs_solved > 0 and new_frames_solved >= max_new_frames:
                deferred += 1
                continue
            _run_isolated_cell(
                _solve_one_exp1_cell,
                trow=trow,
                load_name=load_name,
                use_muscle_physiology=phys_on,
                out_dir=odir,
                so_hz=so_hz,
                coord_cutoff_hz=cutoff_hz,
                pelvis_mode=pelvis_mode,
            )
        else:
            wrow, route = payload
            odir = OUT_HELDOUT_M2 / "exp2" / wrow["window_id"] / route
            if (odir / "result.json").exists():
                already_done += 1
                continue
            if max_new_frames > 0 and new_jobs_solved > 0 and new_frames_solved >= max_new_frames:
                deferred += 1
                continue
            _run_isolated_cell(
                _solve_one_exp2_cell,
                wrow=wrow,
                route=route,
                use_muscle_physiology=phys_on,
                out_dir=odir,
                so_hz=so_hz,
                coord_cutoff_hz=cutoff_hz,
                pelvis_mode=pelvis_mode,
            )
        gc.collect()
        if _libc is not None:
            try:
                _libc.malloc_trim(0)
            except Exception:
                pass
        new_jobs_solved += 1
        new_frames_solved += fcnt
        print(
            f"[M2-HELDOUT {stage}{btag_label} shard={shard_id}] "
            f"new_solved={new_jobs_solved} ({new_frames_solved}f), cached={already_done}, pos={idx}/{len(my_jobs)}",
            flush=True,
        )
    return {
        "stage": stage,
        "batch_tag": batch_tag,
        "total_shard_jobs": len(my_jobs),
        "already_done": already_done,
        "new_jobs_solved": new_jobs_solved,
        "new_frames_solved": new_frames_solved,
        "deferred_jobs": deferred,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("prep_actors", "ik_all", "solve_exp1", "solve_exp2"), required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--max-new-frames", type=int, default=0)
    parser.add_argument("--batch-tag", type=str, default="")
    args = parser.parse_args()

    install_m2_m3_heldout_guard(allow_notes_write=False)
    t0 = time.monotonic()

    cfg = load_m2_frozen_config()
    pelvis_mode = str(cfg["frozen_solver_parameters"]["pelvis_mode"])

    if args.stage == "prep_actors":
        prep_actors_and_ledger(pelvis_mode=pelvis_mode)
        return

    rec_dir = OUT_HELDOUT_M2 / "shard_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "ik_all":
        stats = run_ik_shard(args.shard_id, args.num_shards)
    else:
        stats = run_solve_shard(
            args.stage,
            args.shard_id,
            args.num_shards,
            max_new_frames=args.max_new_frames,
            batch_tag=args.batch_tag,
        )

    receipt = {
        "stage": args.stage,
        "batch_tag": args.batch_tag,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "stats": stats,
        "wall_seconds": float(time.monotonic() - t0),
    }
    rec_stem = f"{args.stage}_{args.batch_tag}" if args.batch_tag else args.stage
    (rec_dir / f"{rec_stem}_shard_{args.shard_id:02d}.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[M2-HELDOUT {rec_stem} shard={args.shard_id}] ALL DONE in {receipt['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
