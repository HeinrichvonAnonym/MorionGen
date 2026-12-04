"""Compile complete M2 + M3 Phase 2 Dev Pilot dual-view summaries, psoas coupling, BushingForce share, MDD, and strace audit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from motiogen.evalkit.alignment.m2_fbls_metrics import (
    compute_m2_load_sensitivity_and_psoas_coupling,
    summarize_m2_cell_dual_view,
    summarize_m2_exp2_propagation,
)
from motiogen.evalkit.alignment.m2_m3_access import (
    ALL_8_METHODS,
    OUT_M2,
    OUT_M3,
    OUT_ROOT,
    ROOT,
    audit_closed_strace_logs,
    install_m2_m3_guard,
    load_m2_split,
    load_m3_split,
    verify_frozen_manifests,
)
from motiogen.evalkit.alignment.m3_hyoid_metrics import (
    summarize_m3_by_three_subcohorts,
    summarize_m3_exp2_propagation,
    summarize_m3_exp3_perturbation,
)


def _load_json(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def compile_m2_summary() -> dict[str, Any]:
    split = load_m2_split()
    dev_root = OUT_M2 / "dev_full"
    smoke_summary = _load_json(OUT_M2 / "smoke/m2_smoke_summary.json")

    exp1_cells = (
        "PhysON_X_gold",
        "PhysON_J",
        "PhysON_L",
        "PhysON_ZeroFoot",
        "PhysOFF_X_gold",
        "PhysOFF_J",
    )
    exp1_rows_by_cell: dict[str, list[dict[str, Any]]] = {c: [] for c in exp1_cells}
    for row in split["dev_exp1_xpred_27_trials"]:
        aid_dir = row["actor_id"].replace("/", "__")
        mid = row["motion_id"]
        for c in exp1_cells:
            exp1_rows_by_cell[c].append(_load_json(dev_root / "exp1" / c / aid_dir / mid / "result.json"))

    # Stratified M2-Exp1 summaries: `non_jump` (23), `jump` (4), and `all_27`
    exp1_stratified: dict[str, Any] = {}
    for c, rows in exp1_rows_by_cell.items():
        non_jump = [r for r in rows if r["stratum"] == "non_jump"]
        jump = [r for r in rows if r["stratum"] == "jump"]
        exp1_stratified[c] = {
            "non_jump_23": summarize_m2_cell_dual_view(non_jump),
            "jump_4": summarize_m2_cell_dual_view(jump),
            "all_27": summarize_m2_cell_dual_view(rows),
        }

    # Top-down GRF sensitivity + psoas hip-lumbar coupling across strata
    def _couplings_for_stratum(stratum_filter: str | None) -> dict[str, Any]:
        def _flt(c: str) -> list[dict[str, Any]]:
            rs = exp1_rows_by_cell[c]
            return rs if stratum_filter is None else [r for r in rs if r["stratum"] == stratum_filter]

        return {
            "PhysON_J_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                _flt("PhysON_X_gold"), _flt("PhysON_J"), "PhysON: J vs X_gold"
            ),
            "PhysON_L_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                _flt("PhysON_X_gold"), _flt("PhysON_L"), "PhysON: L vs X_gold"
            ),
            "PhysON_ZeroFoot_vs_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                _flt("PhysON_X_gold"), _flt("PhysON_ZeroFoot"), "PhysON: ZeroFoot vs X_gold"
            ),
            "PhysOFF_vs_PhysON_on_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                _flt("PhysON_X_gold"), _flt("PhysOFF_X_gold"), "X_gold: PhysOFF vs PhysON"
            ),
            "PhysOFF_J_vs_PhysOFF_X_gold": compute_m2_load_sensitivity_and_psoas_coupling(
                _flt("PhysOFF_X_gold"), _flt("PhysOFF_J"), "PhysOFF: J vs X_gold"
            ),
        }

    # High-lumbar-flexion trials ledger (`lumbar_flexion_p95_deg >= 30 deg` or any `lumbar_limit_fraction > 0`)
    high_flex_ledger = []
    for r in exp1_rows_by_cell["PhysON_X_gold"]:
        ns = r["numerical_self_consistency"]
        if ns["lumbar_flexion_max_deg"] >= 25.0 or ns["lumbar_limit_fraction"] > 0.0:
            high_flex_ledger.append(
                {
                    "actor_id": r["actor_id"],
                    "motion_id": r["motion_id"],
                    "family": r["family"],
                    "lumbar_flexion_max_deg": ns["lumbar_flexion_max_deg"],
                    "lumbar_limit_fraction": ns["lumbar_limit_fraction"],
                    "lumbar_limit_per_dof": ns["lumbar_limit_per_dof"],
                    "so_failure_fraction": ns["so_failure_fraction"],
                    "lumbar_3dof_reserve_to_id_ratio": ns["lumbar_3dof_reserve_to_id_ratio"],
                    "l5s1_comp_p95_bw": r["ivd_loads"]["L5_S1"]["compression_p95_bw"],
                }
            )

    # M2-Exp2: 16 K2.0 windows x 9 routes (`12 force_supported` vs `4 unmeasured_chair`)
    exp2_rows = []
    for wrow in split["dev_exp2_k2_16_windows"]:
        wid = wrow["window_id"]
        for route in ("R_K",) + ALL_8_METHODS:
            exp2_rows.append(_load_json(dev_root / "exp2" / wid / route / "result.json"))
    exp2_summary = summarize_m2_exp2_propagation(exp2_rows)

    return {
        "smoke_3trials": smoke_summary,
        "exp1_stratified_cells": exp1_stratified,
        "exp1_load_sensitivity_and_psoas_coupling": {
            "non_jump_23": _couplings_for_stratum("non_jump"),
            "jump_4": _couplings_for_stratum("jump"),
            "all_27": _couplings_for_stratum(None),
        },
        "high_flexion_and_limit_ledger": high_flex_ledger,
        "exp2_k2_propagation": exp2_summary,
    }


def compile_m3_summary() -> dict[str, Any]:
    split = load_m3_split()
    dev_root = OUT_M3 / "dev_full"
    smoke_summary = _load_json(OUT_M3 / "smoke/m3_smoke_summary.json")

    c = split["dev_cohorts"]
    all_48 = (
        list(c["han_optical"]["window_ids"])
        + list(c["industrial_bvh"]["window_ids"])
        + list(c["andy_optical"]["window_ids"])
    )

    exp1_cells = sorted(p.name for p in (dev_root / "exp1").iterdir() if p.is_dir())
    exp1_summary = {}
    for ctag in exp1_cells:
        rows = [_load_json(dev_root / "exp1" / ctag / wid / "result.json") for wid in all_48]
        exp1_summary[ctag] = summarize_m3_by_three_subcohorts(rows)

    # Per-window Andy optical occlusion audit table (`w022..w031`)
    primary_cell = "PhysON_lp6" if "PhysON_lp6" in exp1_cells else exp1_cells[0]
    andy_window_ledger = []
    for wid in c["andy_optical"]["window_ids"]:
        r = _load_json(dev_root / "exp1" / primary_cell / wid / "result.json")
        andy_window_ledger.append(
            {
                "window_id": wid,
                "actor_id": r["actor_id"],
                "motion_id": r["motion_id"],
                "status": r["status"],
                "thorax_rot_valid_frac": r["observation"]["thorax_rot_valid_frac"],
                "head_rot_valid_frac": r["observation"]["head_rot_valid_frac"],
                "both_rot_valid_frac": r["observation"]["both_rot_valid_frac"],
                "m3_gate_passed": r["m3_valid_gate"]["passed"],
                "so_failure_fraction": r["numerical_self_consistency"]["so_failure_fraction"]
                if r.get("status") == "ok"
                else None,
                "c7t1_comp_p95_bw": r["cervical_loads"]["C7_T1"]["compression_p95_bw"]
                if r.get("status") == "ok"
                else None,
            }
        )

    # M3-Exp2: 48 windows x (R_K + 6 rot6 + 2 pos2)
    exp2_rows = []
    for wid in all_48:
        for route in ("R_K",) + ALL_8_METHODS:
            exp2_rows.append(_load_json(dev_root / "exp2" / wid / route / "result.json"))
    exp2_summary = summarize_m3_exp2_propagation(exp2_rows)

    # M3-Exp3: 16 clean Han windows x (+0, +10, +20, +30 deg)
    exp3_rows = []
    for wid in split["exp3_perturbation_windows_16"]:
        for ang in split["exp3_perturbation_sagittal_flexion_deg"]:
            exp3_rows.append(_load_json(dev_root / "exp3" / wid / f"deg_{int(round(ang)):02d}" / "result.json"))
    exp3_summary = summarize_m3_exp3_perturbation(
        exp3_rows,
        rot6_dispersion_han=exp2_summary["han_optical_16w"]["rot6_dispersion"],
    )

    return {
        "smoke_4windows": smoke_summary,
        "exp1_3subcohorts_cells": exp1_summary,
        "andy_optical_10w_occlusion_ledger": andy_window_ledger,
        "exp2_k2_propagation_and_contract_l4": exp2_summary,
        "exp3_sagittal_flexion_perturbation_16w": exp3_summary,
    }


def main() -> None:
    install_m2_m3_guard(allow_notes_write=True)
    verified = verify_frozen_manifests()
    m2_sum = compile_m2_summary()
    m3_sum = compile_m3_summary()
    strace_audit = audit_closed_strace_logs(OUT_ROOT / "logs")

    payload = {
        "schema": "m2-m3-dev-pilot-summary-v1",
        "phase": "Phase_2_Dev_Pilot_Complete_STOP_GATE_2",
        "verified_frozen_assets": verified,
        "strace_zero_violation_audit": strace_audit,
        "m2_fbls_lumbar_324": m2_sum,
        "m3_hyoid_neck_72": m3_sum,
    }

    ext_path = OUT_ROOT / "m2_m3_dev_full_summary.json"
    notes_path = ROOT / "develop_logs/notes/20261202_m2_m3_dev_pilot.summary.json"
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    ext_path.write_text(text, encoding="utf-8")
    notes_path.write_text(text, encoding="utf-8")
    print(
        f"[SUMMARY] Wrote {notes_path} | strace traces={strace_audit['trace_file_count']} "
        f"unclosed={len(strace_audit['unclosed_trace_files'])} violations={strace_audit['total_violations']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
