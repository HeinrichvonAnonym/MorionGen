#!/usr/bin/env python
"""Build the descriptive Han 10x8 K4 parameter-alignment report."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")
AUDIT_LABELS = ("dynamics", "kinematics")
AUDIT_SCHEMA = "kx-model-audit-v1"
GEOMETRY_FIELDS = (
    "R_to_D_link_cm_median",
    "D_to_M_K_link_cm_median",
    "R_to_M_K_link_cm_median",
)
TRANSPORT_FIELDS = (
    "R_to_D_scored_endpoint_p95_cm_median",
    "R_to_D_scored_endpoint_p95_cm_max",
)
GEOMETRY_SUMMARY_FIELDS = GEOMETRY_FIELDS + TRANSPORT_FIELDS
PARAMETER_FIELDS = (
    "total_mass_relative_error",
    "segment_mass_ratio_abs_p95",
    "body_com_distance_m_p95",
    "inertia_principal_relative_p95",
    "joint_frame_translation_m_p95",
    "joint_frame_rotation_deg_p95",
    "marker_location_m_p95",
    "gravity_delta_m_s2",
    "neutral_com_delta_m",
    "fk_response_body_origin_m_p95",
    "fk_response_joint_center_m_p95",
    "fk_response_marker_m_p95",
)
ABSOLUTE_PARAMETER_FIELDS = set(PARAMETER_FIELDS)
LINKS = (
    ("right_femur", ("RightUpLeg", "RightLeg"), ("right_hip", "right_knee"), ("hip_r", "walker_knee_r")),
    ("right_tibia", ("RightLeg", "RightFoot"), ("right_knee", "right_ankle"), ("walker_knee_r", "ankle_r")),
    ("right_foot", ("RightFoot", "RightToeBase"), ("right_ankle", "right_foot"), ("ankle_r", "mtp_r")),
    ("left_femur", ("LeftUpLeg", "LeftLeg"), ("left_hip", "left_knee"), ("hip_l", "walker_knee_l")),
    ("left_tibia", ("LeftLeg", "LeftFoot"), ("left_knee", "left_ankle"), ("walker_knee_l", "ankle_l")),
    ("left_foot", ("LeftFoot", "LeftToeBase"), ("left_ankle", "left_foot"), ("ankle_l", "mtp_l")),
    ("right_upper_arm", ("RightArm", "RightForeArm"), ("right_shoulder", "right_elbow"), ("acromial_r", "elbow_r")),
    ("right_forearm", ("RightForeArm", "RightHand"), ("right_elbow", "right_wrist"), ("elbow_r", "radius_hand_r")),
    ("left_upper_arm", ("LeftArm", "LeftForeArm"), ("left_shoulder", "left_elbow"), ("acromial_l", "elbow_l")),
    ("left_forearm", ("LeftForeArm", "LeftHand"), ("left_elbow", "left_wrist"), ("elbow_l", "radius_hand_l")),
)


def read(path: Path):
    return json.loads(path.read_text())


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def records_from_manifest(manifest: dict) -> list[dict]:
    records = manifest.get("records", manifest.get("sample", []))
    if not isinstance(records, list):
        raise ValueError("Manifest records/sample must be a list")
    return records


def find_subject(value):
    if isinstance(value, dict):
        for key in ("subject", "subject_id", "participant"):
            if key in value and value[key] is not None:
                return str(value[key])
        for nested in value.values():
            found = find_subject(nested)
            if found is not None:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = find_subject(nested)
            if found is not None:
                return found
    return None


def protocol_context(run: Path, completion: dict) -> dict:
    protocol = read(run / "protocol.json")
    manifest_path = Path(protocol["manifest"]).expanduser().resolve()
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    actual_hash = sha256(manifest_path)
    if actual_hash != protocol["manifest_sha256"]:
        raise ValueError(f"Manifest hash changed: {actual_hash}")
    manifest = read(manifest_path)
    manifest_records = records_from_manifest(manifest)
    expected_trials = int(protocol["expected_trials"])
    methods = tuple(protocol["methods"])
    expected_routes = int(protocol["expected_routes"])
    if expected_trials != 10 or len(manifest_records) != expected_trials:
        raise ValueError("Registered report requires exactly 10 manifest trials")
    canonical_records = [json.dumps(record, sort_keys=True, ensure_ascii=False) for record in manifest_records]
    if len(set(canonical_records)) != expected_trials:
        raise ValueError("Manifest contains duplicate trial records")
    if methods != METHODS or expected_routes != expected_trials * len(methods):
        raise ValueError("Protocol methods/route denominator differs from registered 10x8 design")
    results = completion.get("results", [])
    if len(results) != expected_routes:
        raise ValueError(f"Expected {expected_routes} explicit route receipts, found {len(results)}")
    trials = sorted({str(row["trial"]) for row in results})
    if len(trials) != expected_trials:
        raise ValueError(f"Expected {expected_trials} trial IDs, found {len(trials)}")
    keys = [(str(row["trial"]), str(row["method"])) for row in results]
    expected_keys = {(trial, method) for trial in trials for method in methods}
    if len(set(keys)) != expected_routes or set(keys) != expected_keys:
        raise ValueError("Completion is not one unique full trial x method Cartesian product")

    subjects = {}
    mapping_sources = {}
    for index, trial in enumerate(trials):
        sources = []
        for candidate in (run / "prepared" / trial / "receipt.json", run / "prepared" / trial / "provenance.json"):
            if candidate.exists():
                sources.append((candidate.name, read(candidate)))
        subject = next((find_subject(value) for _, value in sources if find_subject(value) is not None), None)
        source = next((name for name, value in sources if find_subject(value) is not None), None)
        if subject is None:
            subject = find_subject(manifest_records[index])
            source = "manifest_order"
        if subject is None:
            raise ValueError(f"Cannot bind subject for trial {trial}")
        subjects[trial] = subject
        mapping_sources[trial] = source
    if not set(subjects.values()) <= {"s001", "s002", "s004", "s006"}:
        raise ValueError(f"KX-test subject leakage in report inputs: {sorted(set(subjects.values()))}")
    seed = manifest.get("seed")
    if seed is None and isinstance(manifest.get("selection"), dict):
        seed = manifest["selection"].get("seed")
    return {
        "protocol": protocol,
        "manifest": manifest,
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_hash,
        "manifest_records": manifest_records,
        "trials": trials,
        "subjects": subjects,
        "subject_mapping_sources": mapping_sources,
        "methods": methods,
        "seed": seed,
    }


def metric(values, percentile=50):
    finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    return float(np.percentile(finite, percentile)) if finite.size else None


def motion_lengths(path: Path, pair_index: int):
    with np.load(path, allow_pickle=False) as data:
        names = [str(x) for x in data["names"]]
        positions = data["positions"]
    lookup = {name: index for index, name in enumerate(names)}
    pair = LINKS[pair_index][1 if "reference" in path.name else 2]
    if not all(name in lookup for name in pair):
        return None
    values = np.linalg.norm(positions[:, lookup[pair[0]]] - positions[:, lookup[pair[1]]], axis=-1)
    return float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else None


def model_length(audit, pair_index: int):
    centers = audit["candidate"]["model_summary"]["neutral_joint_centers"]
    pair = LINKS[pair_index][3]
    if not all(name in centers for name in pair):
        return None
    return float(np.linalg.norm(np.asarray(centers[pair[0]]) - np.asarray(centers[pair[1]])))


def audit_worst_entities(comparison: dict) -> dict:
    """Keep compact entity-level attribution without copying every audit record."""

    buckets = defaultdict(list)
    for name, record in comparison["per_body"].items():
        buckets["segment_mass_ratio_abs_error"].append((record["segment_mass_ratio_abs_error"], name))
        buckets["body_com_distance_m"].append((record["mass_center_distance_m"], name))
        for axis, value in enumerate(record["principal_moment_relative_abs_error"]):
            if value is not None:
                buckets["inertia_principal_relative"].append((value, f"{name}[{axis}]"))
    for name, record in comparison["per_joint"].items():
        buckets["neutral_joint_center_distance_m"].append((record["neutral_center_distance_m"], name))
        for frame in ("parent_frame", "child_frame"):
            buckets["joint_frame_translation_m"].append(
                (record[frame]["translation_error_m"], f"{name}.{frame}")
            )
            buckets["joint_frame_rotation_deg"].append(
                (record[frame]["rotation_error_deg"], f"{name}.{frame}")
            )
    for name, record in comparison["per_marker"].items():
        buckets["marker_location_m"].append((record["location_distance_m"], name))
    for coordinate, record in comparison["fk_response"]["coordinates"].items():
        if record["status"] != "ok":
            continue
        for group in ("body_origins", "joint_centers", "markers"):
            for entity, value in record[group]["error_m_by_entity"].items():
                buckets[f"fk_response_{group}_m"].append((value, f"{coordinate}:{entity}"))
    return {
        key: {"entity": max(values)[1], "value": float(max(values)[0])}
        for key, values in buckets.items()
        if values
    }


def audit_summary(
    audit: dict,
    label: str,
    result: dict,
    expected_reference: Path,
) -> dict:
    if audit.get("schema") != AUDIT_SCHEMA:
        raise ValueError(f"{label} audit schema is {audit.get('schema')!r}")
    if audit.get("reference", {}).get("label") != label:
        raise ValueError(f"{label} audit reference label mismatch")
    reference_source = audit.get("reference", {}).get("source", {})
    audited_reference = Path(reference_source.get("path", "")).expanduser().resolve()
    expected_reference = expected_reference.resolve()
    if audited_reference != expected_reference:
        raise ValueError(
            f"{label} audit reference path mismatch: "
            f"{audited_reference} != {expected_reference}"
        )
    expected_reference_hash = sha256(expected_reference)
    if reference_source.get("sha256") != expected_reference_hash:
        raise ValueError(f"{label} audit reference hash mismatch")
    candidate_hash = audit.get("candidate", {}).get("source", {}).get("sha256")
    if candidate_hash != result.get("model_sha256"):
        raise ValueError(f"{label} audit candidate hash mismatch")
    comparison = audit["comparison"]
    aggregate = comparison["aggregate"]
    missing = sorted(set(PARAMETER_FIELDS) - set(aggregate))
    if missing:
        raise ValueError(f"{label} audit lacks aggregate keys: {missing}")
    if "fk_response" not in comparison:
        raise ValueError(
            f"{label} audit lacks required central-difference FK response; "
            "this pilot does not permit --skip-fk-response"
        )
    inventory = comparison["inventory_alignment"]
    topology_anomalies = {
        key: {
            "missing_from_candidate": value["missing_from_candidate"],
            "extra_in_candidate": value["extra_in_candidate"],
            "order_equal": value["order_equal"],
        }
        for key, value in inventory.items()
        if value["missing_from_candidate"] or value["extra_in_candidate"] or not value["order_equal"]
    }
    marker_parent_mismatches = sorted(
        name for name, value in comparison["per_marker"].items() if not value["parent_path_equal"]
    )
    fk = comparison["fk_response"]
    return {
        "aggregate": aggregate,
        "common_set_counts": {key: len(value) for key, value in comparison["common_sets"].items()},
        "topology_anomalies": topology_anomalies,
        "coordinate_semantics_changed": comparison["coordinate_semantics_changed"],
        "marker_parent_mismatches": marker_parent_mismatches,
        "candidate_physical_validity": audit["candidate"]["physical_validity"],
        "fk_counts": fk["counts"],
        "source": {
            "audit_reference_path": str(audited_reference),
            "audit_reference_sha256": reference_source["sha256"],
            "expected_reference_sha256": expected_reference_hash,
            "candidate_sha256": candidate_hash,
        },
        "neutral_com_delta_vector_m": comparison["neutral_com_delta_vector_m"],
        "worst_entities": audit_worst_entities(comparison),
    }


def route_metrics(run: Path, result: dict, subject: str) -> dict:
    trial, method = str(result["trial"]), str(result["method"])
    row = {
        "route": result["route"],
        "trial": trial,
        "subject": subject,
        "source_trial": None,
        "method": method,
        "fit_status": result["status"],
        "report_status": result["status"] if result["status"] != "completed" else "pending_audit",
        "error": result.get("error"),
        "traceback": result.get("traceback"),
        "selected": result.get("selected"),
        "early_accepted": result.get("early_accepted"),
        "visited_candidates": result.get("visited_candidates"),
        "candidate_failures": result.get("candidate_failures", {}),
        "elapsed_s": result.get("elapsed_s"),
        "model": result.get("model"),
        "model_sha256": result.get("model_sha256"),
        "links": [],
        **{field: None for field in GEOMETRY_FIELDS},
        **{field.replace("_median", "_p95"): None for field in GEOMETRY_FIELDS},
        **{field: None for field in TRANSPORT_FIELDS},
        "R_to_D_scored_endpoint_worst": None,
        "audits": {},
        "audit_failures": {},
    }
    provenance_path = run / "prepared" / trial / "provenance.json"
    if provenance_path.exists():
        row["source_trial"] = read(provenance_path).get("record", {}).get("trial")
    if result["status"] != "completed":
        return row
    route = run / "routes" / trial / method
    audits = {}
    for label in AUDIT_LABELS:
        audit_path = route / "audit" / f"{label}.json"
        try:
            audit = read(audit_path)
            expected_reference = run / "prepared" / trial / "native" / f"{label}.osim"
            row["audits"][label] = audit_summary(
                audit,
                label,
                result,
                expected_reference,
            )
            audits[label] = audit
        except Exception as error:
            row["audit_failures"][label] = {
                "stage": "read_or_validate_audit",
                "audit_path": str(audit_path),
                "error_type": type(error).__name__,
                "error": str(error),
            }
    if row["audit_failures"]:
        row["report_status"] = "audit_failed"
        row["error"] = "; ".join(
            f"{label}: {failure['error']}"
            for label, failure in row["audit_failures"].items()
        )
        return row
    try:
        reference = run / "prepared" / trial / "reference.npz"
        decoded = run / "prepared" / trial / "transport/decoded" / f"{method}.npz"
        transport_record = read(run / "prepared" / trial / "transport/receipt.json")["records"][method]
        if sha256(decoded) != transport_record["decoded_geometry_sha256"]:
            raise ValueError(f"{method} decoded geometry hash mismatch")
        scored_endpoints = {
            "head", "left_shoulder", "right_shoulder", "left_wrist", "right_wrist",
            "left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot",
        }
        endpoint_p95 = []
        for group in transport_record["degradation"]["positions"].values():
            for name, values in group["endpoints_cm"].items():
                value = values["p95"]
                if name in scored_endpoints and value is not None and np.isfinite(value):
                    endpoint_p95.append((float(value), name))
        if not endpoint_p95:
            raise ValueError(f"{method} transport receipt lacks scored endpoint P95 values")
        row["R_to_D_scored_endpoint_p95_cm_median"] = metric(value for value, _ in endpoint_p95)
        worst_endpoint = max(endpoint_p95)
        row["R_to_D_scored_endpoint_p95_cm_max"] = worst_endpoint[0]
        row["R_to_D_scored_endpoint_worst"] = {
            "name": worst_endpoint[1],
            "p95_cm": worst_endpoint[0],
        }
        link_rows = []
        for index, spec in enumerate(LINKS):
            r = motion_lengths(reference, index)
            d = motion_lengths(decoded, index)
            k = model_length(audits["dynamics"], index)
            link_rows.append({
                "name": spec[0],
                "R_m": r,
                "D_m": d,
                "M_K_m": k,
                "R_to_D_cm": abs(d-r)*100 if r is not None and d is not None else None,
                "D_to_M_K_cm": abs(k-d)*100 if d is not None and k is not None else None,
                "R_to_M_K_cm": abs(k-r)*100 if r is not None and k is not None else None,
            })
        row["links"] = link_rows
        for prefix in ("R_to_D", "D_to_M_K", "R_to_M_K"):
            values = [link[f"{prefix}_cm"] for link in link_rows if link[f"{prefix}_cm"] is not None]
            row[f"{prefix}_link_cm_median"] = metric(values)
            row[f"{prefix}_link_cm_p95"] = metric(values, 95)
        row["report_status"] = "completed"
    except Exception as error:
        row["report_status"] = "geometry_metric_failed"
        row["error"] = str(error)
    return row


def plot_link_heatmaps(rows, output: Path):
    trials = sorted({row["trial"] for row in rows})
    fields = ("R_to_D_link_cm_median", "D_to_M_K_link_cm_median", "R_to_M_K_link_cm_median")
    titles = ("R→D format geometry", "D→M_K K4 reconstruction", "R→M_K end to end")
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
    for axis, field, title in zip(axes, fields, titles):
        matrix = np.full((len(trials), len(METHODS)), np.nan)
        for row in rows:
            if row[field] is not None:
                matrix[trials.index(row["trial"]), METHODS.index(row["method"])] = row[field]
        image = axis.imshow(matrix, aspect="auto", cmap="viridis")
        axis.set_title(title + " (cm, median native links)")
        axis.set_xticks(range(len(METHODS)), METHODS, rotation=45, ha="right")
        axis.set_yticks(range(len(trials)), trials)
        for i in range(len(trials)):
            for j in range(len(METHODS)):
                route = next(row for row in rows if row["trial"] == trials[i] and row["method"] == METHODS[j])
                if np.isfinite(matrix[i, j]):
                    axis.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=6,
                              color="white" if matrix[i,j] > np.nanmedian(matrix) else "black")
                elif route["report_status"] != "completed":
                    axis.text(j, i, "FAIL", ha="center", va="center", fontsize=5, color="red")
        fig.colorbar(image, ax=axis, shrink=.72)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_parameter_heatmap(rows, output: Path, audit_label: str):
    fields = (
        ("total_mass_relative_error", 100, "mass |%|"),
        ("segment_mass_ratio_abs_p95", 100, "segment mass ratio p95 pp"),
        ("body_com_distance_m_p95", 100, "body COM p95 cm"),
        ("inertia_principal_relative_p95", 100, "inertia principal p95 %"),
        ("joint_frame_translation_m_p95", 100, "joint frame p95 cm"),
        ("joint_frame_rotation_deg_p95", 1, "joint frame rot p95 deg"),
        ("marker_location_m_p95", 100, "marker local p95 cm"),
        ("gravity_delta_m_s2", 1, "gravity delta m/s2"),
        ("neutral_com_delta_m", 100, "neutral COM cm"),
        ("fk_response_body_origin_m_p95", 100, "FK body response p95 cm"),
        ("fk_response_joint_center_m_p95", 100, "FK joint response p95 cm"),
        ("fk_response_marker_m_p95", 100, "FK marker response p95 cm"),
    )
    matrix = np.full((len(METHODS), len(fields)), np.nan)
    counts = np.zeros((len(METHODS), len(fields)), dtype=int)
    labels = []
    for j, (field, scale, metric_label) in enumerate(fields):
        labels.append(metric_label)
        for i, method in enumerate(METHODS):
            values = [abs(row["audits"][audit_label]["aggregate"].get(field)) * scale for row in rows
                      if row["method"] == method and row["report_status"] == "completed"
                      and row["audits"][audit_label]["aggregate"].get(field) is not None]
            counts[i, j] = len(values)
            matrix[i, j] = metric(values)
    # Robust per-column normalization keeps unlike units visible; labels retain raw values.
    normalized = matrix.copy()
    for j in range(matrix.shape[1]):
        finite = matrix[:, j][np.isfinite(matrix[:, j])]
        scale = np.percentile(finite, 90) if finite.size else 1.0
        normalized[:, j] = matrix[:, j] / max(scale, np.finfo(float).tiny)
    fig, axis = plt.subplots(figsize=(13, 5), constrained_layout=True)
    image = axis.imshow(normalized, aspect="auto", cmap="magma")
    axis.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    axis.set_yticks(range(len(METHODS)), METHODS)
    axis.set_title(f"{audit_label.upper()} OSIM differences (method median; each cell shows n/10)")
    for i in range(len(METHODS)):
        for j in range(len(fields)):
            if np.isfinite(matrix[i, j]):
                axis.text(j, i, f"{matrix[i,j]:.2f}\nn={counts[i,j]}/10", ha="center", va="center", fontsize=6,
                          color="white" if normalized[i,j] > .55 else "black")
            else:
                axis.text(j, i, f"n={counts[i,j]}/10", ha="center", va="center", fontsize=6, color="red")
    fig.colorbar(image, ax=axis, label="column-relative intensity", shrink=.75)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def stats_line(rows, field, scale=1.0):
    values = [row[field] * scale for row in rows if row.get(field) is not None]
    return {"n": len(values), "median": metric(values), "p90": metric(values, 90), "p95": metric(values, 95)}


def describe(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(value)]
    return {
        "n": len(finite),
        "median": metric(finite),
        "p90": metric(finite, 90),
        "p95": metric(finite, 95),
        "max": max(finite) if finite else None,
    }


def value_of(row, field, label=None, absolute=False):
    if label is None:
        value = row.get(field)
    else:
        value = row.get("audits", {}).get(label, {}).get("aggregate", {}).get(field)
    if value is None or not np.isfinite(value):
        return None
    return abs(float(value)) if absolute else float(value)


def trial_blocks(rows, methods):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["trial"]][row["method"]] = row
    complete = {
        trial: block
        for trial, block in grouped.items()
        if set(block) == set(methods)
        and all(block[method]["report_status"] == "completed" for method in methods)
    }
    return grouped, complete


def method_summary(rows, fields, label=None):
    result = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method and row["report_status"] == "completed"]
        result[method] = {
            "completed_n_of_10": len(method_rows),
            "metrics": {
                field: describe(value_of(row, field, label, absolute=field in ABSOLUTE_PARAMETER_FIELDS)
                                for row in method_rows)
                for field in fields
            },
        }
    return result


def strict_trial_first_summary(complete_blocks, fields, label=None):
    per_trial = {}
    for trial, block in complete_blocks.items():
        per_trial[trial] = {}
        for field in fields:
            values = [value_of(block[method], field, label, absolute=field in ABSOLUTE_PARAMETER_FIELDS)
                      for method in METHODS]
            values = [value for value in values if value is not None]
            per_trial[trial][field] = {
                "method_n_of_8": len(values),
                "method_median": metric(values) if len(values) == len(METHODS) else None,
                "method_worst": max(values) if len(values) == len(METHODS) else None,
            }
    return {
        "complete_trial_blocks": len(complete_blocks),
        "eligible_as_registered_10_trial_pair": len(complete_blocks) == 10,
        "per_trial": per_trial,
        "across_trials_of_method_medians": {
            field: describe(values[field]["method_median"] for values in per_trial.values())
            for field in fields
        },
        "across_trials_of_method_worst": {
            field: describe(values[field]["method_worst"] for values in per_trial.values())
            for field in fields
        },
    }


def subject_summary(rows, fields, label=None):
    result = {}
    for subject in sorted({row["subject"] for row in rows}):
        subset = [row for row in rows if row["subject"] == subject]
        grouped, complete = trial_blocks(subset, METHODS)
        strict = strict_trial_first_summary(complete, fields, label)
        result[subject] = {
            "trials": sorted(grouped),
            "trial_count": len(grouped),
            "route_status_counts": dict(Counter(row["report_status"] for row in subset)),
            "complete_trial_blocks": len(complete),
            "trial_first": strict["across_trials_of_method_medians"],
        }
    subject_equal = {
        field: describe(
            block["trial_first"][field]["median"]
            for block in result.values()
            if block["trial_first"][field]["median"] is not None
        )
        for field in fields
    }
    return {"subjects": result, "subject_equal_summary": subject_equal}


def compact_route(row, field=None, label=None):
    result = {
        key: row.get(key)
        for key in (
            "route", "trial", "subject", "method", "fit_status", "report_status", "error",
            "source_trial", "selected", "early_accepted", "visited_candidates", "elapsed_s", "model",
            "R_to_D_scored_endpoint_worst",
        )
    }
    if field is not None:
        result["metric"] = field
        result["audit"] = label
        result["value"] = value_of(row, field, label, absolute=field in ABSOLUTE_PARAMETER_FIELDS)
    return result


def worst_rows(rows, field, label=None, n=5):
    candidates = [row for row in rows if value_of(row, field, label, absolute=field in ABSOLUTE_PARAMETER_FIELDS) is not None]
    candidates.sort(
        key=lambda row: value_of(row, field, label, absolute=field in ABSOLUTE_PARAMETER_FIELDS),
        reverse=True,
    )
    return [compact_route(row, field, label) for row in candidates[:n]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    completion = read(run / "completion.json")
    context = protocol_context(run, completion)
    rows = [route_metrics(run, result, context["subjects"][str(result["trial"])])
            for result in completion["results"]]
    rows.sort(key=lambda row: (context["trials"].index(row["trial"]), METHODS.index(row["method"])))
    save(run / "route_metrics.json", rows)
    plot_link_heatmaps(rows, args.assets / "geometry_attribution.png")
    plot_parameter_heatmap(rows, args.assets / "parameter_heatmap.png", "dynamics")
    plot_parameter_heatmap(rows, args.assets / "parameter_heatmap_kinematics.png", "kinematics")

    grouped, complete_blocks = trial_blocks(rows, context["methods"])
    geometry = {
        "by_method": method_summary(rows, GEOMETRY_SUMMARY_FIELDS),
        "strict_trial_first": strict_trial_first_summary(complete_blocks, GEOMETRY_SUMMARY_FIELDS),
        "by_subject": subject_summary(rows, GEOMETRY_SUMMARY_FIELDS),
    }
    parameters = {}
    mass_signed_bias = {}
    for label in AUDIT_LABELS:
        parameters[label] = {
            "by_method": method_summary(rows, PARAMETER_FIELDS, label),
            "strict_trial_first": strict_trial_first_summary(complete_blocks, PARAMETER_FIELDS, label),
            "by_subject": subject_summary(rows, PARAMETER_FIELDS, label),
        }
        mass_signed_bias[label] = {
            method: describe(
                value_of(row, "total_mass_relative_error", label, absolute=False)
                for row in rows
                if row["method"] == method and row["report_status"] == "completed"
            )
            for method in METHODS
        }

    failures = [compact_route(row) for row in rows if row["report_status"] != "completed"]
    candidate_failure_routes = [
        {**compact_route(row), "candidate_failures": row["candidate_failures"]}
        for row in rows if row["candidate_failures"]
    ]
    anomaly_routes = []
    for row in rows:
        if row["report_status"] != "completed":
            continue
        for label in AUDIT_LABELS:
            audit = row["audits"][label]
            numerical_skips = {
                reason: count for reason, count in audit["fk_counts"]["skipped_by_reason"].items()
                if "numerical_failure" in reason or "motion_type_mismatch" in reason
            }
            if (audit["topology_anomalies"] or audit["coordinate_semantics_changed"]
                    or audit["marker_parent_mismatches"]
                    or not audit["candidate_physical_validity"]["valid"] or numerical_skips):
                anomaly_routes.append({
                    **compact_route(row),
                    "audit": label,
                    "topology_anomalies": audit["topology_anomalies"],
                    "coordinate_semantics_changed": audit["coordinate_semantics_changed"],
                    "marker_parent_mismatches": audit["marker_parent_mismatches"],
                    "candidate_physical_validity": audit["candidate_physical_validity"],
                    "fk_numerical_or_semantic_skips": numerical_skips,
                })
    audit_scope = {}
    for label in AUDIT_LABELS:
        audits = [
            row["audits"][label]
            for row in rows
            if row["report_status"] == "completed"
        ]
        common_count_variants = {
            json.dumps(audit["common_set_counts"], sort_keys=True)
            for audit in audits
        }
        fk_count_variants = {
            json.dumps(audit["fk_counts"], sort_keys=True)
            for audit in audits
        }
        audit_scope[label] = {
            "routes": len(audits),
            "common_set_counts": json.loads(next(iter(common_count_variants))),
            "common_set_counts_invariant": len(common_count_variants) == 1,
            "coordinate_semantics_changed_count_values": sorted({
                len(audit["coordinate_semantics_changed"]) for audit in audits
            }),
            "topology_discrepancy_routes": sum(bool(audit["topology_anomalies"]) for audit in audits),
            "physically_invalid_candidate_routes": sum(
                not audit["candidate_physical_validity"]["valid"] for audit in audits
            ),
            "principal_axes_unidentifiable_bodies": sorted({
                body
                for audit in audits
                for body in audit["candidate_physical_validity"]["principal_axes_unidentifiable_bodies"]
            }),
            "fk_counts": json.loads(next(iter(fk_count_variants))),
            "fk_counts_invariant": len(fk_count_variants) == 1,
        }
    worst = {
        "geometry": {field: worst_rows(rows, field) for field in GEOMETRY_SUMMARY_FIELDS},
        "parameters": {
            label: {field: worst_rows(rows, field, label) for field in PARAMETER_FIELDS}
            for label in AUDIT_LABELS
        },
    }
    summary = {
        "scope": "descriptive 10-trial paired pilot; eight formats are repeated representations, not independent samples",
        "protocol_binding": {
            "protocol": str((run / "protocol.json").resolve()),
            "manifest": context["manifest_path"],
            "manifest_sha256": context["manifest_sha256"],
            "sample_seed": context["seed"],
            "frozen_commit": context["protocol"].get("identity", {}).get("frozen_commit"),
            "expected_trials": 10,
            "expected_routes": 80,
            "methods": list(context["methods"]),
            "trials": [{"trial": trial, "subject": context["subjects"][trial],
                        "subject_mapping_source": context["subject_mapping_sources"][trial]}
                       for trial in context["trials"]],
        },
        "completion": {
            **{k: v for k, v in completion.items() if k != "results"},
            "report_status_counts": dict(Counter(row["report_status"] for row in rows)),
            "complete_trial_blocks": len(complete_blocks),
            "strict_registered_pair_eligible": len(complete_blocks) == 10,
        },
        "geometry_cm": geometry,
        "parameter_absolute_error": parameters,
        "total_mass_signed_bias": mass_signed_bias,
        "failures": failures,
        "candidate_failure_routes": candidate_failure_routes,
        "anomaly_routes": anomaly_routes,
        "audit_scope": audit_scope,
        "worst_cases": worst,
    }
    save(run / "summary.json", summary)

    def fmt(block, suffix="", precision=3):
        return (f"n={block['n']}，中位 {block['median']:.{precision}f}{suffix}，P90 {block['p90']:.{precision}f}{suffix}，P95 {block['p95']:.{precision}f}{suffix}"
                if block["median"] is not None else f"n={block['n']}，无可用值")
    strict_geometry = geometry["strict_trial_first"]["across_trials_of_method_medians"]
    dyn_strict = parameters["dynamics"]["strict_trial_first"]["across_trials_of_method_medians"]
    kin_strict = parameters["kinematics"]["strict_trial_first"]["across_trials_of_method_medians"]
    seed_text = context["seed"] if context["seed"] is not None else "manifest 未登记"
    subject_counts = Counter(context["subjects"].values())
    scope = audit_scope["dynamics"]
    fk_counts = scope["fk_counts"]
    worst_dyn_inertia = worst["parameters"]["dynamics"]["inertia_principal_relative_p95"][0]
    worst_dyn_joint = worst["parameters"]["dynamics"]["joint_frame_translation_m_p95"][0]
    worst_transport = worst["geometry"]["R_to_D_scored_endpoint_p95_cm_max"][0]
    report = f"""# Han KX-dev：冻结 K4 参数对齐 pilot

## 需求与实验设计

本轮严格绑定 protocol `{(run / 'protocol.json').resolve()}` 与 manifest `{context['manifest_path']}`（SHA-256 `{context['manifest_sha256']}`），抽样 seed 为 `{seed_text}`。登记 10 条 trial × 8 种冻结输入表示，共 80 路；受试者 trial 数 `{json.dumps(subject_counts, ensure_ascii=False)}`。K4 使用冻结 commit `{context['protocol'].get('identity', {}).get('frozen_commit')}` 和 D-only 候选选择，运行时不读取 R 或 Han 原生模型。

完成状态：{completion['finished']}/{completion['expected']} 路有明确回执；拟合状态 `{json.dumps(completion['status_counts'], ensure_ascii=False)}`，报告状态 `{json.dumps(summary['completion']['report_status_counts'], ensure_ascii=False)}`。严格八路齐全的 trial block 为 {len(complete_blocks)}/10；只有这部分进入 trial-first paired 汇总，失败路线仍保留在 80 路分母。八格式是同一 trial 的配对重复，不当作独立样本。

## 发现了什么

- R→D 的非 scaffold/marker-observed 端点时序误差（每端点先取时间 P95，再在端点间汇总）：{fmt(strict_geometry['R_to_D_scored_endpoint_p95_cm_median'], ' cm', 4)}；每条路线最差端点对应的 trial-first 汇总为 {fmt(strict_geometry['R_to_D_scored_endpoint_p95_cm_max'], ' cm', 4)}。静态 native 骨段长度中位误差只有 {fmt(strict_geometry['R_to_D_link_cm_median'], ' cm', 6)}。
- 单路最差运输端点为 `{worst_transport['route']}` 的 `{worst_transport['R_to_D_scored_endpoint_worst']['name']}`（{worst_transport['source_trial']}，时间 P95 {worst_transport['value']:.3f} cm）；这说明只看骨长会漏掉格式时序运输损失。
- D→M_K 静态 native 骨段长度误差处于浮点精度（{fmt(strict_geometry['D_to_M_K_link_cm_median'], ' cm', 6)}），端到端 R→M_K 同样如此（{fmt(strict_geometry['R_to_M_K_link_cm_median'], ' cm', 6)}）。这是 K4 按 source geometry 缩放骨长的结果，不代表整段姿态或动力学参数无损。
- 对 DYNAMICS OSIM，trial-first 中位：joint-frame P95 {dyn_strict['joint_frame_translation_m_p95']['median']*100:.2f} cm、body COM P95 {dyn_strict['body_com_distance_m_p95']['median']*100:.2f} cm、惯量主值相对误差 P95 {dyn_strict['inertia_principal_relative_p95']['median']*100:.1f}%、中立全身 COM {dyn_strict['neutral_com_delta_m']['median']*100:.2f} cm；FK joint-response P95 为 {dyn_strict['fk_response_joint_center_m_p95']['median']*1000:.3f} mm。
- 对 KINEMATICS OSIM，对应中位为 joint-frame {kin_strict['joint_frame_translation_m_p95']['median']*100:.2f} cm、body COM {kin_strict['body_com_distance_m_p95']['median']*100:.2f} cm、惯量 {kin_strict['inertia_principal_relative_p95']['median']*100:.1f}%、中立 COM {kin_strict['neutral_com_delta_m']['median']*100:.2f} cm、FK joint-response {kin_strict['fk_response_joint_center_m_p95']['median']*1000:.3f} mm。DYNAMICS 相比 KINEMATICS 的质量差更大（{dyn_strict['total_mass_relative_error']['median']*100:.2f}% vs {kin_strict['total_mass_relative_error']['median']*100:.2f}%），符合 AddBiomechanics 动力学优化质量与 header 输入质量口径不同；它没有解释掉惯量和 joint-frame 的主要差异。
- 最差 DYNAMICS 惯量路线是 `{worst_dyn_inertia['route']}`（{worst_dyn_inertia['source_trial']}，P95 {worst_dyn_inertia['value']*100:.1f}%）；最差 joint-frame 路线是 `{worst_dyn_joint['route']}`（{worst_dyn_joint['source_trial']}，P95 {worst_dyn_joint['value']*100:.2f} cm）。
- 拓扑共有 body/joint/coordinate/muscle/constraint 为 {scope['common_set_counts']['bodies']}/{scope['common_set_counts']['joints']}/{scope['common_set_counts']['coordinates']}/{scope['common_set_counts']['muscles']}/{scope['common_set_counts']['constraints']}；原生与 K4 marker 命名交集为 {scope['common_set_counts']['markers']}，所以 marker-local 和 FK-marker 指标明确为 n=0，而不是零误差。每路有 {scope['coordinate_semantics_changed_count_values']} 个 coordinate 语义/默认值/范围差异；FK 在 {fk_counts['common']} 个公共坐标中比较 {fk_counts['compared']} 个，另 {fk_counts['skipped']} 个按预注册规则单列（{json.dumps(fk_counts['skipped_by_reason'], ensure_ascii=False)}）。
- 非完成路线 {len(failures)} 路；最终成功但中间候选失败的路线 {len(candidate_failure_routes)} 路。`anomaly_routes` 的 {len(anomaly_routes)} 条是 80×2 份审计中预期可见的 topology/coordinate 差异账本，不应解释为 160 次数值失败；candidate 质量/惯量代数有效性失败为 {scope['physically_invalid_candidate_routes']} 路。

![R-D-MK 几何归因]({(args.assets / 'geometry_attribution.png').resolve()})

![OSIM 参数热图]({(args.assets / 'parameter_heatmap.png').resolve()})

![KINEMATICS OSIM 参数热图]({(args.assets / 'parameter_heatmap_kinematics.png').resolve()})

## 验证了什么

- 冻结 K4 可否在 Han hybrid 运输层上完成八格式 D-only 拟合，并为每路保留候选、失败、选择和最终 `model.osim`。
- 原生 DYNAMICS/KINEMATICS OSIM 与 K4 模型在 topology、coordinate semantics、joint frames、marker、gravity、质量比例、COM、惯量及 ±1°/±1 mm FK response 上的逐名参数差异。
- `R→D`、`D→M_K`、`R→M_K` 被分开保存，避免把格式模板损失全部归到 K4。

## 推翻或限制了什么

- 总质量使用 Han header 体重作为 K4 输入，因此总质量接近不能解释为 K4 预测能力。
- hybrid 的 spine/neck/collar 是运输 scaffold，不是 Han 原生解剖真值；这些节点未进入原生参数对齐分母。
- 任意 coordinate 范围扩展或惯性参数差异只描述冻结模型实际状态，不因运动学拟合完成而获得动力学资格。
- 原生与 K4 marker 命名没有交集，因此本轮不能用 marker-local 对齐支持“marker 参数一致”；可比较的是公共 body/joint/coordinate/muscle/constraint 和非 marker FK 响应。

## 不能证明什么

本轮没有运行原生动力学闭合、残余力、逆动力学、关节矩或 `M_KX_gold/M_KX_deploy`；也没有冻结正式参数阈值。因此结果不能宣称 KX 验收通过、K4 可用于受力分析，或 10 条样本代表 Han 总体。

逐路线 80 路账本、失败/异常、按方法 n/10、按受试者与 worst cases 见 `{(run / 'route_metrics.json').resolve()}` 与 `{(run / 'summary.json').resolve()}`。总质量绝对误差与有符号 bias 分开保存，不能互相替代。
"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
