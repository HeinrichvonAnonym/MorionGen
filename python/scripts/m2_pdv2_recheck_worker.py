"""4-shard fork-isolated worker for M2 (FBLS) x Protocol D v2 single-column `PhysON + J` replacement recheck."""
from __future__ import annotations

import os

for _tvar in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_tvar, "1")

import argparse
import ctypes
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import opensim as osim

osim.Logger.setLevelString("error")

from motiogen.evalkit.alignment.m2_fbls_solver import (
    _remove_tree_abs,
    execute_fbls_dynamics_and_so,
)
from motiogen.evalkit.alignment.m2_m3_access import (
    OUT_M2,
    load_m2_split,
    sha256_file,
)
from motiogen.evalkit.alignment.m2_m3_heldout_access import (
    OUT_HELDOUT_M2,
    load_m2_frozen_config,
)
from motiogen.evalkit.alignment.m2_pdv2_recheck_access import (
    OUT_RECHECK,
    PDV2_FORCES_RESULT_SHA256,
    install_m2_pdv2_recheck_guard,
    require_m2_pdv2_subject,
    validate_num_shards,
)

_PDV2_INDEX_CACHE: dict[tuple[str, str], dict[str, Any]] = {}


def load_pdv2_record_index() -> dict[tuple[str, str], dict[str, Any]]:
    """Build verified `(actor_id, motion_id) -> record metadata` index from the 7 Protocol D v2 `forces_result.json` files."""
    if _PDV2_INDEX_CACHE:
        return _PDV2_INDEX_CACHE

    for aid, (fr_path, expected_sha) in PDV2_FORCES_RESULT_SHA256.items():
        actual_sha = sha256_file(fr_path)
        if actual_sha != expected_sha:
            raise ValueError(f"Protocol D v2 forces_result.json SHA mismatch for {aid}: {actual_sha} != {expected_sha}")
        fr = json.loads(fr_path.read_text(encoding="utf-8"))
        for rec_ref in fr["records"]:
            rec_path = Path(rec_ref["path"])
            rec_sha = str(rec_ref["sha256"])
            if sha256_file(rec_path) != rec_sha:
                raise ValueError(f"Protocol D v2 record SHA mismatch: {rec_path}")
            rec_doc = json.loads(rec_path.read_text(encoding="utf-8"))
            rec_aid = str(rec_doc["actor_id"])
            rec_mid = str(rec_doc["motion_id"])
            if rec_aid != aid:
                raise ValueError(f"Actor mismatch inside {rec_path}: {rec_aid} != {aid}")
            _PDV2_INDEX_CACHE[(rec_aid, rec_mid)] = {
                "actor_id": rec_aid,
                "motion_id": rec_mid,
                "forces_result_path": str(fr_path),
                "forces_result_sha256": actual_sha,
                "record_path": str(rec_path),
                "record_sha256": rec_sha,
                "new_x4_1_ref": dict(rec_doc["branches"]["new"]["X4_1"]),
            }
    return _PDV2_INDEX_CACHE


def build_trial_roster(cohort: str) -> list[dict[str, Any]]:
    """Return exact frozen trial roster (`27` Dev trials, `42` Held-out trials, or `69` all)."""
    rows: list[dict[str, Any]] = []
    if cohort in ("dev", "all"):
        split = load_m2_split()
        for trow in split["dev_exp1_xpred_27_trials"]:
            aid = require_m2_pdv2_subject(trow["actor_id"], "dev")
            mid = str(trow["motion_id"])
            parts = mid.split("_")
            action = parts[2] if len(parts) >= 3 else trow["family"]
            rows.append(
                {
                    "cohort": "dev",
                    "actor_id": aid,
                    "motion_id": mid,
                    "action": action,
                    "family": str(trow["family"]),
                    "stratum": str(trow["stratum"]),
                    "subject_stratum": "dev_4_subjects",
                    "in_dev_matched_s8_panel_17": False,
                    "is_full_alias": False,
                }
            )
    if cohort in ("heldout", "all"):
        ledger_path = OUT_HELDOUT_M2 / "heldout_denominator_ledger.json"
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        for trow in ledger["exp1_evaluated_trials_42"]:
            aid = require_m2_pdv2_subject(trow["actor_id"], "heldout")
            rows.append(
                {
                    "cohort": "heldout",
                    "actor_id": aid,
                    "motion_id": str(trow["motion_id"]),
                    "action": str(trow["action"]),
                    "family": str(trow["family"]),
                    "stratum": str(trow["stratum"]),
                    "subject_stratum": str(trow["subject_stratum"]),
                    "in_dev_matched_s8_panel_17": bool(trow["in_dev_matched_s8_panel_17"]),
                    "is_full_alias": bool(trow["is_full_alias"]),
                }
            )
    if not rows:
        raise ValueError(f"Empty trial roster for cohort={cohort}")
    return rows


def _frozen_paths_for_trial(cohort: str, aid: str, mid: str) -> dict[str, Path]:
    aid_dir = aid.replace("/", "__")
    if cohort == "dev":
        return {
            "scaling_receipt": OUT_M2 / "actor_models" / aid_dir / "scaling_receipt.json",
            "ik_dir": OUT_M2 / "ik_cache/exp1" / aid_dir / mid,
            "frozen_x_gold_result": OUT_M2 / "dev_full/exp1/PhysON_X_gold" / aid_dir / mid / "result.json",
            "frozen_x_gold_series": OUT_M2 / "dev_full/exp1/PhysON_X_gold" / aid_dir / mid / "scored_series.npz",
            "frozen_v1_j_result": OUT_M2 / "dev_full/exp1/PhysON_J" / aid_dir / mid / "result.json",
        }
    if cohort == "heldout":
        return {
            "scaling_receipt": OUT_HELDOUT_M2 / "actor_models" / aid_dir / "scaling_receipt.json",
            "ik_dir": OUT_HELDOUT_M2 / "ik_cache/exp1" / aid_dir / mid,
            "frozen_x_gold_result": OUT_HELDOUT_M2 / "exp1/PhysON_X_gold" / aid_dir / mid / "result.json",
            "frozen_x_gold_series": OUT_HELDOUT_M2 / "exp1/PhysON_X_gold" / aid_dir / mid / "scored_series.npz",
            "frozen_v1_j_result": OUT_HELDOUT_M2 / "exp1/PhysON_J" / aid_dir / mid / "result.json",
        }
    raise ValueError(f"Unexpected cohort: {cohort}")


def load_frozen_actor_and_ik_readonly(
    cohort: str,
    aid: str,
    mid: str,
    time_250: np.ndarray,
    ik_step_250: int = 5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Path]]:
    """Read-only load of frozen `scaled_fbls.osim` receipt + frozen 50 Hz `FBLS IK` cache with strict hash & grid checks."""
    fpaths = _frozen_paths_for_trial(cohort, aid, mid)
    rec_json = fpaths["scaling_receipt"]
    if not rec_json.exists():
        raise FileNotFoundError(f"Missing frozen scaling_receipt.json: {rec_json}")
    actor_rec = json.loads(rec_json.read_text(encoding="utf-8"))
    if sha256_file(actor_rec["scaled_fbls_osim"]) != actor_rec["scaled_fbls_sha256"]:
        raise ValueError(f"Frozen scaled_fbls.osim SHA-256 mismatch for {aid}")

    ik_npz = fpaths["ik_dir"] / "fbls_ik_50hz.npz"
    ik_meta_json = fpaths["ik_dir"] / "fbls_ik_meta.json"
    if not ik_npz.exists() or not ik_meta_json.exists():
        raise FileNotFoundError(f"Missing frozen FBLS IK cache for {cohort}:{aid}/{mid} in {fpaths['ik_dir']}")

    meta = json.loads(ik_meta_json.read_text(encoding="utf-8"))
    with np.load(ik_npz, allow_pickle=False) as z:
        time_ik = z["time_ik"].astype(float)
        q_ik_rad = z["q_ik_rad"].astype(float)
        coord_order = [str(x) for x in z["coord_order"]]

    idx_50 = np.arange(0, len(time_250), ik_step_250, dtype=int)
    if idx_50[-1] != len(time_250) - 1 and (len(time_250) - 1 - idx_50[-1]) >= ik_step_250:
        idx_50 = np.append(idx_50, len(time_250) - 1)
    t_50_expected = time_250[idx_50]
    if len(time_ik) != len(t_50_expected) or float(np.max(np.abs(time_ik - t_50_expected))) > 1e-5:
        raise RuntimeError(f"Frozen FBLS IK 50 Hz timestamp grid mismatch vs Protocol D v2 on {aid}/{mid}")

    ik_bundle = {
        "meta": meta,
        "time_ik": time_ik,
        "q_ik_rad": q_ik_rad,
        "coord_order": coord_order,
    }
    return actor_rec, ik_bundle, fpaths


def _solve_one_pdv2_j_cell(
    trow: dict[str, Any],
    out_dir: Path,
    so_hz: float,
    coord_cutoff_hz: float,
    pelvis_mode: str,
    use_muscle_physiology: bool,
) -> dict[str, Any]:
    cohort = trow["cohort"]
    aid = trow["actor_id"]
    mid = trow["motion_id"]

    pdv2_idx = load_pdv2_record_index()
    if (aid, mid) not in pdv2_idx:
        raise KeyError(f"Trial {aid}/{mid} missing from Protocol D v2 forces_result.json")
    rec_entry = pdv2_idx[(aid, mid)]

    # Strictly read ONLY the `new` branch `X4_1` frozen kernel J
    x4_ref = rec_entry["new_x4_1_ref"]
    x4_path = Path(x4_ref["path"])
    x4_sha = str(x4_ref["sha256"])
    if sha256_file(x4_path) != x4_sha:
        raise ValueError(f"Protocol D v2 new/X4_1/result.json SHA mismatch on {aid}/{mid}")
    x4_doc = json.loads(x4_path.read_text(encoding="utf-8"))

    pred_ref = x4_doc["predictions"]
    pred_path = Path(pred_ref["path"])
    pred_sha = str(pred_ref["sha256"])
    if sha256_file(pred_path) != pred_sha:
        raise ValueError(f"Protocol D v2 new/X4_1/prediction.npz SHA mismatch on {aid}/{mid}")

    dem_ref = x4_doc["arrays"]
    dem_path = Path(dem_ref["path"])
    dem_sha = str(dem_ref["sha256"])
    if sha256_file(dem_path) != dem_sha:
        raise ValueError(f"Protocol D v2 new/X4_1/demand.npz SHA mismatch on {aid}/{mid}")

    with np.load(pred_path, allow_pickle=False) as pz, np.load(dem_path, allow_pickle=False) as dz:
        time_250 = pz["time"].astype(float)
        elig_250 = pz["eligible"].astype(bool)
        wrench_j_v2 = pz["J"].astype(float)
        gold_lp10 = dz["gold_lp10"].astype(float)

    if not np.all(np.isfinite(wrench_j_v2[elig_250])):
        raise ValueError(f"Non-finite values on eligible support in Protocol D v2 new/X4_1 J for {aid}/{mid}")

    actor_rec, ik_bundle, fpaths = load_frozen_actor_and_ik_readonly(cohort, aid, mid, time_250)
    frozen_gold_doc = json.loads(fpaths["frozen_x_gold_result"].read_text(encoding="utf-8"))

    bw = float(actor_rec["mass_kg"]) * 9.80665
    bh_bw = float(actor_rec["height_m"]) * bw
    diff_j_gold_elig = wrench_j_v2[elig_250] - gold_lp10[elig_250]
    j_vs_gold_force_rms_bw = float(
        np.sqrt(np.mean(np.sum(np.square(diff_j_gold_elig[:, :, 3:6]), axis=(1, 2)) / 2.0)) / bw
    )
    j_vs_gold_moment_rms_bhbw = float(
        np.sqrt(np.mean(np.sum(np.square(diff_j_gold_elig[:, :, 0:3]), axis=(1, 2)) / 2.0)) / bh_bw
    )

    res = execute_fbls_dynamics_and_so(
        actor_receipt=actor_rec,
        ik_bundle=ik_bundle,
        time_250=time_250,
        eligible_250=elig_250,
        wrench_250_raw=wrench_j_v2,
        load_name="J",
        use_muscle_physiology=use_muscle_physiology,
        out_dir=out_dir,
        so_hz=so_hz,
        coord_cutoff_hz=coord_cutoff_hz,
        pelvis_mode=pelvis_mode,
        score_all_frames_when_unmeasured=False,
    )

    # Verify exact frame-for-frame ceteris-paribus alignment with frozen PhysON_X_gold reference
    if int(res["scored_frames"]) != int(frozen_gold_doc["scored_frames"]):
        raise RuntimeError(
            f"Scored frame count mismatch vs frozen PhysON_X_gold on {aid}/{mid}: "
            f"{res['scored_frames']} != {frozen_gold_doc['scored_frames']}"
        )
    if abs(float(res["ik"]["ik_marker_rms_mean_m"]) - float(frozen_gold_doc["ik"]["ik_marker_rms_mean_m"])) > 1e-12:
        raise RuntimeError(f"Frozen IK marker RMS drifted on {aid}/{mid}")

    with np.load(Path(res["series_npz"]), allow_pickle=False) as v2z, np.load(
        fpaths["frozen_x_gold_series"], allow_pickle=False
    ) as gz:
        if len(v2z["time_scored"]) != len(gz["time_scored"]) or float(
            np.max(np.abs(v2z["time_scored"] - gz["time_scored"]))
        ) > 1e-6:
            raise RuntimeError(f"Scored 10 Hz timestamps mismatch vs frozen PhysON_X_gold on {aid}/{mid}")

    res["cohort"] = cohort
    res["motion_id"] = mid
    res["action"] = trow["action"]
    res["family"] = trow["family"]
    res["stratum"] = trow["stratum"]
    res["subject_stratum"] = trow["subject_stratum"]
    res["in_dev_matched_s8_panel_17"] = trow["in_dev_matched_s8_panel_17"]
    res["is_full_alias"] = trow["is_full_alias"]
    res["protocol_d_version"] = "v2"
    res["protocol_d_branch"] = "new"
    res["protocol_d_kernel"] = "X4_1:J"
    res["input_wrench_diagnostics"] = {
        "eligible_frames_250hz": int(np.sum(elig_250)),
        "j_pdv2_vs_x_gold_force_rms_bw": j_vs_gold_force_rms_bw,
        "j_pdv2_vs_x_gold_moment_rms_bhbw": j_vs_gold_moment_rms_bhbw,
    }
    res["provenance"] = {
        "reused_frozen_fbls_ik": True,
        "reused_frozen_x_gold_reference": True,
        "reran_x_gold_l_zerofoot_exp2_m3": False,
        "forces_result_json": rec_entry["forces_result_path"],
        "forces_result_sha256": rec_entry["forces_result_sha256"],
        "record_result_json": rec_entry["record_path"],
        "record_result_sha256": rec_entry["record_sha256"],
        "new_x4_1_result_json": str(x4_path),
        "new_x4_1_result_sha256": x4_sha,
        "new_x4_1_prediction_npz": str(pred_path),
        "new_x4_1_prediction_sha256": pred_sha,
        "new_x4_1_demand_npz": str(dem_path),
        "new_x4_1_demand_sha256": dem_sha,
        "reused_scaled_fbls_osim": str(actor_rec["scaled_fbls_osim"]),
        "reused_scaled_fbls_sha256": str(actor_rec["scaled_fbls_sha256"]),
        "reused_fbls_ik_npz": str(fpaths["ik_dir"] / "fbls_ik_50hz.npz"),
        "reused_fbls_ik_npz_sha256": sha256_file(fpaths["ik_dir"] / "fbls_ik_50hz.npz"),
        "frozen_x_gold_result_json": str(fpaths["frozen_x_gold_result"]),
        "frozen_x_gold_result_sha256": sha256_file(fpaths["frozen_x_gold_result"]),
        "frozen_v1_j_result_json": str(fpaths["frozen_v1_j_result"]),
        "frozen_v1_j_result_sha256": sha256_file(fpaths["frozen_v1_j_result"]),
    }
    (Path(out_dir) / "result.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def run_recheck_shard(cohort: str, shard_id: int, num_shards: int) -> dict[str, Any]:
    validate_num_shards(num_shards=num_shards, shard_id=shard_id)

    cfg = load_m2_frozen_config()
    fp = cfg["frozen_solver_parameters"]
    so_hz = float(fp["so_evaluation_grid_hz"])
    cutoff_hz = float(fp["coord_lowpass_hz"])
    pelvis_mode = str(fp["pelvis_mode"])
    phys_on = bool(fp["use_muscle_physiology"])
    if not phys_on:
        raise RuntimeError("Frozen M2 config expected use_muscle_physiology=True")

    try:
        _libc = ctypes.CDLL("libc.so.6")
    except Exception:
        _libc = None

    pdv2_idx = load_pdv2_record_index()
    roster = build_trial_roster(cohort)

    sec_per_frame_family = {"other": 4.5, "squat": 4.5, "jump": 3.4, "static": 1.3, "walk": 2.2}
    weighted_jobs: list[tuple[float, str, int, dict[str, Any], Path]] = []
    for trow in roster:
        c_tag = trow["cohort"]
        aid, mid = trow["actor_id"], trow["motion_id"]
        odir = OUT_RECHECK / c_tag / "PhysON_J" / aid.replace("/", "__") / mid
        fpaths = _frozen_paths_for_trial(c_tag, aid, mid)
        fg = json.loads(fpaths["frozen_x_gold_result"].read_text(encoding="utf-8"))
        elig_10hz = int(fg["scored_frames"])
        if (aid, mid) not in pdv2_idx:
            raise KeyError(f"Missing {aid}/{mid} in Protocol D v2 manifest")
        spf = sec_per_frame_family.get(trow["family"], 3.0)
        cost = 0.0 if (odir / "result.json").exists() else (10.0 + spf * elig_10hz)
        weighted_jobs.append((cost, f"{c_tag}:{aid}:{mid}", elig_10hz, trow, odir))

    weighted_jobs.sort(key=lambda t: (-t[0], t[1]))
    shard_bins: list[list[tuple[int, dict[str, Any], Path]]] = [[] for _ in range(num_shards)]
    shard_loads = [0.0] * num_shards
    for cost, _, fcnt, trow, odir in weighted_jobs:
        best_s = min(range(num_shards), key=lambda s: (shard_loads[s], s))
        shard_bins[best_s].append((fcnt, trow, odir))
        shard_loads[best_s] += cost

    my_jobs = shard_bins[shard_id]
    print(
        f"[M2-PDV2-RECHECK cohort={cohort} shard={shard_id}/{num_shards}] "
        f"Assigned {len(my_jobs)} trials (est remaining={shard_loads[shard_id]:.0f}s)",
        flush=True,
    )

    def _run_isolated_cell(trow_arg: dict[str, Any], odir_arg: Path) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            try:
                _solve_one_pdv2_j_cell(
                    trow=trow_arg,
                    out_dir=odir_arg,
                    so_hz=so_hz,
                    coord_cutoff_hz=cutoff_hz,
                    pelvis_mode=pelvis_mode,
                    use_muscle_physiology=phys_on,
                )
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
            raise RuntimeError(f"Isolated OpenSim cell subprocess failed (wstatus={wstatus}) for {odir_arg}")

    already_done = 0
    new_solved = 0
    new_frames = 0
    for idx, (fcnt, trow, odir) in enumerate(my_jobs, 1):
        if (odir / "result.json").exists():
            already_done += 1
            continue
        if (odir / "_work").exists():
            _remove_tree_abs(odir / "_work")
        t_cell0 = time.monotonic()
        _run_isolated_cell(trow, odir)
        gc.collect()
        if _libc is not None:
            try:
                _libc.malloc_trim(0)
            except Exception:
                pass
        new_solved += 1
        new_frames += fcnt
        dt_cell = time.monotonic() - t_cell0
        print(
            f"[M2-PDV2-RECHECK cohort={cohort} shard={shard_id}] "
            f"done {trow['motion_id']} ({fcnt}f in {dt_cell:.1f}s) | "
            f"new={new_solved} ({new_frames}f), cached={already_done}, pos={idx}/{len(my_jobs)}",
            flush=True,
        )

    return {
        "cohort": cohort,
        "shard_id": shard_id,
        "num_shards": num_shards,
        "assigned_trials": len(my_jobs),
        "already_done": already_done,
        "new_trials_solved": new_solved,
        "new_frames_solved": new_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("dev", "heldout", "all"), required=True)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=4)
    args = parser.parse_args()

    validate_num_shards(num_shards=args.num_shards, shard_id=args.shard_id)
    install_m2_pdv2_recheck_guard(allow_notes_write=False)

    t0 = time.monotonic()
    stats = run_recheck_shard(cohort=args.cohort, shard_id=args.shard_id, num_shards=args.num_shards)

    rec_dir = OUT_RECHECK / "shard_receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "cohort": args.cohort,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "stats": stats,
        "wall_seconds": float(time.monotonic() - t0),
    }
    (rec_dir / f"recheck_{args.cohort}_shard_{args.shard_id:02d}.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[M2-PDV2-RECHECK cohort={args.cohort} shard={args.shard_id}] "
        f"ALL DONE in {receipt['wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
