#!/usr/bin/env python3
"""Extract ONLY the 47 authorized Dev subjects' EMG files from OpenCap ZIP and audit payload hygiene."""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from motiogen.evalkit.alignment.m1_opencap_access import (
    ARCHIVE,
    DEV_SUBJECTS,
    OUT_PILOT,
    X42_OUT,
    install_guard,
    load_dev_roster,
    require_dev_trial,
)
from motiogen.evalkit.alignment.m1_opencap_metrics import (
    EMG_ALL_16_COLS,
    align_emg_to_50hz,
    select_50hz_common_grid,
)
from motiogen.evalkit.alignment.m1_opencap_solver import read_storage_file


def main() -> None:
    install_guard()
    roster = load_dev_roster()
    emg_root = OUT_PILOT / "dev_emg"
    emg_root.mkdir(parents=True, exist_ok=True)

    extracted_receipts: list[dict[str, Any]] = []
    subj_full_samples: dict[str, list[np.ndarray]] = defaultdict(list)
    subj_elig50_samples: dict[str, list[np.ndarray]] = defaultdict(list)
    trial_audits: list[dict[str, Any]] = []

    with zipfile.ZipFile(ARCHIVE, "r") as zf:
        for rec in roster:
            sub, mot = require_dev_trial(rec["subject"], rec["motion"])
            member = f"LabValidation_withoutVideos/{sub}/EMGData/{mot}_EMG.sto"
            with zf.open(member, "r") as fp:
                raw_bytes = fp.read()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            dest = emg_root / sub / f"{mot}_EMG.sto"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Immutable extracted EMG mismatch: {dest}")
            else:
                dest.write_bytes(raw_bytes)

            extracted_receipts.append(
                {"subject": sub, "motion": mot, "member": member, "path": str(dest), "bytes": len(raw_bytes), "sha256": digest}
            )

            te, cols, ve = read_storage_file(dest)
            if tuple(cols) != EMG_ALL_16_COLS:
                raise ValueError(f"Unexpected EMG columns in {sub}/{mot}: {cols}")

            # Align to X4.2 50 Hz common grid to audit strictly within eligible support as well
            with np.load(X42_OUT / sub / mot / "native.npz", allow_pickle=False) as nz:
                grid = select_50hz_common_grid(nz["source_time"], nz["time"], nz["eligible"])
            ve_50_0ms, valid_0ms, err_0ms = align_emg_to_50hz(te, ve, grid["t50"], emd_ms=0.0)
            ve_50_40ms, valid_40ms, err_40ms = align_emg_to_50hz(te, ve, grid["t50"], emd_ms=40.0)
            elig_0 = grid["elig50"] & valid_0ms
            elig_40 = grid["elig50"] & valid_40ms

            subj_full_samples[sub].append(ve)
            if np.any(elig_0):
                subj_elig50_samples[sub].append(ve_50_0ms[elig_0])

            dt = np.diff(te)
            trial_audits.append(
                {
                    "subject": sub,
                    "motion": mot,
                    "condition": rec["condition"],
                    "variant": rec["variant"],
                    "n_rows_100hz": int(len(te)),
                    "t_start": float(te[0]),
                    "t_end": float(te[-1]),
                    "dt_median": float(np.median(dt)),
                    "dt_max_jitter": float(np.ptp(dt)),
                    "any_nan": bool(not np.isfinite(ve).all()),
                    "min_val": float(np.nanmin(ve)),
                    "max_val": float(np.nanmax(ve)),
                    "n_elig_50hz": int(grid["n_elig_50hz"]),
                    "n_elig_valid_0ms": int(elig_0.sum()),
                    "n_elig_valid_40ms": int(elig_40.sum()),
                    "max_clock_err_0ms_s": err_0ms,
                    "max_clock_err_40ms_s": err_40ms,
                }
            )

    # Subject-level channel hygiene, duplicate-sensor check, and unified Dev P95 scales
    subject_summaries: dict[str, Any] = {}
    for sub in DEV_SUBJECTS:
        full_cat = np.concatenate(subj_full_samples[sub], axis=0)
        elig_cat = np.concatenate(subj_elig50_samples[sub], axis=0)

        ch_stats: dict[str, Any] = {}
        flat_or_bad: list[str] = []
        for idx, cname in enumerate(EMG_ALL_16_COLS):
            col_full = full_cat[:, idx]
            col_elig = elig_cat[:, idx]
            sd = float(np.std(col_full))
            if not np.isfinite(col_full).all() or sd < 1e-8:
                flat_or_bad.append(cname)
            ch_stats[cname] = {
                "min_full": float(np.min(col_full)),
                "p50_full": float(np.quantile(col_full, 0.50)),
                "p95_full": float(np.quantile(col_full, 0.95)),
                "p99_full": float(np.quantile(col_full, 0.99)),
                "max_full": float(np.max(col_full)),
                "std_full": sd,
                "p95_elig50": float(np.quantile(col_elig, 0.95)),
                "max_elig50": float(np.max(col_elig)),
            }

        # Check pairwise exact/near-duplicate channels (|r| > 0.999 or max |diff| < 1e-6)
        corr_mat = np.corrcoef(full_cat, rowvar=False)
        near_duplicates = []
        high_corrs = []
        for i in range(len(EMG_ALL_16_COLS)):
            for j in range(i + 1, len(EMG_ALL_16_COLS)):
                r_ij = float(corr_mat[i, j])
                max_diff = float(np.max(np.abs(full_cat[:, i] - full_cat[:, j])))
                if max_diff < 1e-6 or abs(r_ij) > 0.999:
                    near_duplicates.append(
                        {"ch_a": EMG_ALL_16_COLS[i], "ch_b": EMG_ALL_16_COLS[j], "r": r_ij, "max_abs_diff": max_diff}
                    )
                elif abs(r_ij) > 0.90:
                    high_corrs.append(
                        {"ch_a": EMG_ALL_16_COLS[i], "ch_b": EMG_ALL_16_COLS[j], "r": round(r_ij, 6), "max_abs_diff": round(max_diff, 6)}
                    )

        subject_summaries[sub] = {
            "n_trials": len(subj_full_samples[sub]),
            "total_100hz_rows": int(len(full_cat)),
            "total_50hz_elig_rows": int(len(elig_cat)),
            "flat_or_bad_channels": flat_or_bad,
            "near_duplicate_pairs_r_gt_0999": near_duplicates,
            "high_corr_pairs_r_gt_090": high_corrs,
            "channels": ch_stats,
        }

    out_payload = {
        "schema": "m1-dev-emg-audit-v1",
        "dev_subjects": list(DEV_SUBJECTS),
        "n_extracted_trials": len(extracted_receipts),
        "columns_16": list(EMG_ALL_16_COLS),
        "any_nan_across_all_dev": any(t["any_nan"] for t in trial_audits),
        "global_min_val": float(min(t["min_val"] for t in trial_audits)),
        "global_max_val": float(max(t["max_val"] for t in trial_audits)),
        "max_clock_err_0ms_s": float(max(t["max_clock_err_0ms_s"] for t in trial_audits)),
        "max_clock_err_40ms_s": float(max(t["max_clock_err_40ms_s"] for t in trial_audits)),
        "subjects": subject_summaries,
        "trials": trial_audits,
        "receipts": extracted_receipts,
    }
    audit_path = OUT_PILOT / "dev_emg_audit.json"
    audit_path.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Extracted & audited {len(extracted_receipts)} Dev EMG files -> {audit_path}\n"
        f"  global range=[{out_payload['global_min_val']:.6f}, {out_payload['global_max_val']:.6f}], "
        f"any_nan={out_payload['any_nan_across_all_dev']}, "
        f"dups={{s: len(subject_summaries[s]['near_duplicate_pairs_r_gt_0999']) for s in DEV_SUBJECTS}}",
        flush=True,
    )


if __name__ == "__main__":
    main()
