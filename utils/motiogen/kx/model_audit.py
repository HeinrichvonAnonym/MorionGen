"""Deterministic OpenSim model inventory and paired parameter audit.

This module keeps kinematic topology/geometry separate from inertial
properties.  An audit never grants force eligibility to a kinematic model.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import opensim as osim


SCHEMA = "kx-model-audit-v1"
MOTION_TYPES = {0: "undefined", 1: "rotational", 2: "translational", 3: "coupled"}


def _vec(value: Any, size: int = 3) -> list[float]:
    return [float(value.get(i)) for i in range(size)]


def _matrix(value: Any) -> list[list[float]]:
    return [[float(value.get(i, j)) for j in range(3)] for i in range(3)]


def _set_names(values: Any) -> list[str]:
    return [str(values.get(i).getName()) for i in range(values.getSize())]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inertia_matrix(body: Any) -> np.ndarray:
    inertia = body.getInertia()
    moments = _vec(inertia.getMoments())
    products = _vec(inertia.getProducts())
    return np.asarray(
        [
            [moments[0], products[0], products[1]],
            [products[0], moments[1], products[2]],
            [products[1], products[2], moments[2]],
        ],
        dtype=float,
    )


def principal_axis_identifiability(
    eigenvalues: Iterable[float], relative_tolerance: float = 1e-6
) -> dict[str, Any]:
    """Identify repeated principal moments whose axes are not observable."""

    values = np.sort(np.asarray(list(eigenvalues), dtype=float))
    if values.shape != (3,) or not np.isfinite(values).all():
        return {"status": "invalid", "relative_gaps": [None, None]}
    scale = max(float(np.max(np.abs(values))), np.finfo(float).tiny)
    gaps = np.diff(values) / scale
    ambiguous = [int(i) for i, gap in enumerate(gaps) if gap <= relative_tolerance]
    return {
        "status": "unidentifiable" if ambiguous else "identifiable",
        "relative_gaps": [float(x) for x in gaps],
        "ambiguous_adjacent_pairs": ambiguous,
        "relative_tolerance": float(relative_tolerance),
    }


def _physical_validity(
    mass: float,
    com: np.ndarray,
    inertia: np.ndarray,
    relative_tolerance: float,
) -> dict[str, Any]:
    finite = bool(np.isfinite(mass) and np.isfinite(com).all() and np.isfinite(inertia).all())
    symmetric = bool(finite and np.allclose(inertia, inertia.T, rtol=0.0, atol=1e-12))
    eigenvalues = np.linalg.eigvalsh(inertia) if symmetric else np.full(3, np.nan)
    scale = max(float(np.nanmax(np.abs(eigenvalues))) if np.isfinite(eigenvalues).any() else 0.0, 1.0)
    tolerance = 1e-12 * scale
    positive_mass = bool(np.isfinite(mass) and mass > 0.0)
    positive_definite = bool(np.isfinite(eigenvalues).all() and float(eigenvalues[0]) > tolerance)
    triangle = bool(
        np.isfinite(eigenvalues).all()
        and all(eigenvalues[i] <= np.sum(eigenvalues) - eigenvalues[i] + tolerance for i in range(3))
    )
    axes = principal_axis_identifiability(eigenvalues, relative_tolerance)
    return {
        "finite": finite,
        "positive_mass": positive_mass,
        "inertia_symmetric": symmetric,
        "inertia_positive_definite": positive_definite,
        "inertia_triangle_inequalities": triangle,
        "principal_axes": axes,
        "valid": bool(finite and positive_mass and symmetric and positive_definite and triangle),
    }


def _frame_record(frame: Any) -> dict[str, Any]:
    transform = frame.findTransformInBaseFrame()
    base = frame.findBaseFrame()
    return {
        "name": str(frame.getName()),
        "class": str(frame.getConcreteClassName()),
        "base_frame": str(base.getName()),
        "base_path": str(base.getAbsolutePathString()),
        "translation_m": _vec(transform.p()),
        "rotation_matrix": _matrix(transform.R()),
    }


def _coordinate_record(coordinate: Any) -> dict[str, Any]:
    motion_type = int(coordinate.getMotionType())
    return {
        "motion_type": MOTION_TYPES.get(motion_type, f"unknown_{motion_type}"),
        "motion_type_code": motion_type,
        "default_value": float(coordinate.getDefaultValue()),
        "range": [float(coordinate.getRangeMin()), float(coordinate.getRangeMax())],
        "default_locked": bool(coordinate.getDefaultLocked()),
        "default_clamped": bool(coordinate.getDefaultClamped()),
        "default_prescribed": bool(coordinate.getDefaultIsPrescribed()),
    }


def _constraint_record(constraint: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "class": str(constraint.getConcreteClassName()),
        "path": str(constraint.getAbsolutePathString()),
    }
    coupler = osim.CoordinateCouplerConstraint.safeDownCast(constraint)
    if coupler:
        independent = coupler.getIndependentCoordinateNames()
        record["dependent_coordinate"] = str(coupler.getDependentCoordinateName())
        record["independent_coordinates"] = [str(independent.get(i)) for i in range(independent.getSize())]
        function = coupler.getFunction()
        record["function_class"] = str(function.getConcreteClassName())
        record["function_xml"] = str(function.dump()).strip()
    return record


def audit_model(
    model_path: str | Path,
    *,
    principal_axis_relative_tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Load and audit one OpenSim model without modifying it."""

    path = Path(model_path).expanduser().resolve()
    model = osim.Model(str(path))
    state = model.initSystem()
    model.realizePosition(state)

    bodies = model.getBodySet()
    body_records: dict[str, Any] = {}
    invalid_bodies: list[str] = []
    ambiguous_bodies: list[str] = []
    neutral_body_com: dict[str, list[float]] = {}
    for i in range(bodies.getSize()):
        body = bodies.get(i)
        name = str(body.getName())
        mass = float(body.getMass())
        com = np.asarray(_vec(body.getMassCenter()), dtype=float)
        inertia = _inertia_matrix(body)
        eigenvalues, eigenvectors = np.linalg.eigh(inertia)
        validity = _physical_validity(mass, com, inertia, principal_axis_relative_tolerance)
        if not validity["valid"]:
            invalid_bodies.append(name)
        if validity["principal_axes"]["status"] != "identifiable":
            ambiguous_bodies.append(name)
        ground_com = body.findStationLocationInGround(state, body.getMassCenter())
        neutral_body_com[name] = _vec(ground_com)
        body_records[name] = {
            "mass_kg": mass,
            "mass_center_m": com.tolist(),
            "inertia_kg_m2": inertia.tolist(),
            "principal_moments_kg_m2": eigenvalues.tolist(),
            "principal_axes_columns": eigenvectors.tolist(),
            "physical_validity": validity,
        }

    joints = model.getJointSet()
    joint_records: dict[str, Any] = {}
    neutral_joint_centers: dict[str, list[float]] = {}
    for i in range(joints.getSize()):
        joint = joints.get(i)
        name = str(joint.getName())
        child_position = joint.getChildFrame().getPositionInGround(state)
        neutral_joint_centers[name] = _vec(child_position)
        joint_records[name] = {
            "class": str(joint.getConcreteClassName()),
            "parent_frame": _frame_record(joint.getParentFrame()),
            "child_frame": _frame_record(joint.getChildFrame()),
        }

    coordinates = model.getCoordinateSet()
    coordinate_records = {
        str(coordinates.get(i).getName()): _coordinate_record(coordinates.get(i))
        for i in range(coordinates.getSize())
    }

    markers = model.getMarkerSet()
    marker_records: dict[str, Any] = {}
    for i in range(markers.getSize()):
        marker = markers.get(i)
        marker_records[str(marker.getName())] = {
            "parent_frame": str(marker.getParentFrame().getName()),
            "parent_path": str(marker.getParentFrame().getAbsolutePathString()),
            "location_m": _vec(marker.get_location()),
        }

    constraints = model.getConstraintSet()
    constraint_records = {
        str(constraints.get(i).getName()): _constraint_record(constraints.get(i))
        for i in range(constraints.getSize())
    }

    total_mass = float(model.getTotalMass(state))
    neutral_com = _vec(model.calcMassCenterPosition(state))
    gravity = _vec(model.getGravity())
    body_names = _set_names(bodies)
    joint_names = _set_names(joints)
    coordinate_names = _set_names(coordinates)
    marker_names = _set_names(markers)
    muscle_names = _set_names(model.getMuscles())
    constraint_names = _set_names(constraints)
    return {
        "schema": SCHEMA,
        "source": {"path": str(path), "sha256": _sha256(path)},
        "model_summary": {
            "name": str(model.getName()),
            "gravity_m_s2": gravity,
            "total_mass_kg": total_mass,
            "neutral_com_m": neutral_com,
            "neutral_joint_centers": neutral_joint_centers,
            "neutral_body_com_m": neutral_body_com,
        },
        "inventory": {
            "bodies": {"count": len(body_names), "names": body_names},
            "joints": {"count": len(joint_names), "names": joint_names},
            "coordinates": {"count": len(coordinate_names), "names": coordinate_names},
            "markers": {"count": len(marker_names), "names": marker_names},
            "muscles": {"count": len(muscle_names), "names": muscle_names},
            "constraints": {"count": len(constraint_names), "names": constraint_names},
        },
        "per_body": body_records,
        "per_joint": joint_records,
        "per_coordinate": coordinate_records,
        "per_marker": marker_records,
        "constraints": constraint_records,
        "physical_validity": {
            "valid": not invalid_bodies,
            "invalid_bodies": invalid_bodies,
            "principal_axes_unidentifiable_bodies": ambiguous_bodies,
            "scope": "Mass/COM/inertia algebraic checks only; not anatomical or force-eligibility validation.",
        },
    }


def _rotation_angle_deg(reference: np.ndarray, candidate: np.ndarray) -> float:
    if np.array_equal(reference, candidate):
        return 0.0
    relative = reference.T @ candidate
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def _name_alignment(reference: list[str], candidate: list[str]) -> dict[str, Any]:
    reference_set, candidate_set = set(reference), set(candidate)
    return {
        "order_equal": reference == candidate,
        "common": sorted(reference_set & candidate_set),
        "missing_from_candidate": sorted(reference_set - candidate_set),
        "extra_in_candidate": sorted(candidate_set - reference_set),
    }


def _principal_axis_comparison(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    ref_status = reference["physical_validity"]["principal_axes"]["status"]
    cand_status = candidate["physical_validity"]["principal_axes"]["status"]
    if ref_status != "identifiable" or cand_status != "identifiable":
        return {
            "status": "unidentifiable",
            "axis_angles_deg": None,
            "reason": "At least one model has repeated or near-repeated principal moments.",
        }
    ref_axes = np.asarray(reference["principal_axes_columns"], dtype=float)
    cand_axes = np.asarray(candidate["principal_axes_columns"], dtype=float)
    angles = [
        float(
            np.degrees(
                np.arccos(np.clip(abs(np.dot(ref_axes[:, i], cand_axes[:, i])), 0.0, 1.0))
            )
        )
        for i in range(3)
    ]
    return {
        "status": "identifiable",
        "axis_angles_deg": angles,
        "max_axis_angle_deg": max(angles),
    }


def _summary(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return float(np.median(values)), float(np.percentile(values, 95))


def _compare_audits(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    inventory = {
        key: _name_alignment(reference["inventory"][key]["names"], candidate["inventory"][key]["names"])
        for key in reference["inventory"]
    }
    ref_total = float(reference["model_summary"]["total_mass_kg"])
    cand_total = float(candidate["model_summary"]["total_mass_kg"])

    per_body: dict[str, Any] = {}
    segment_mass_ratios: list[float] = []
    body_com_distances: list[float] = []
    inertia_principal_relative: list[float] = []
    for name in inventory["bodies"]["common"]:
        ref = reference["per_body"][name]
        cand = candidate["per_body"][name]
        ref_mass, cand_mass = float(ref["mass_kg"]), float(cand["mass_kg"])
        com_delta = np.asarray(cand["mass_center_m"]) - np.asarray(ref["mass_center_m"])
        inertia_delta = np.asarray(cand["inertia_kg_m2"]) - np.asarray(ref["inertia_kg_m2"])
        ref_principal = np.asarray(ref["principal_moments_kg_m2"])
        cand_principal = np.asarray(cand["principal_moments_kg_m2"])
        principal_relative = np.divide(
            np.abs(cand_principal - ref_principal),
            np.abs(ref_principal),
            out=np.full(3, np.nan),
            where=np.abs(ref_principal) > np.finfo(float).tiny,
        )
        ratio_error = abs(cand_mass / cand_total - ref_mass / ref_total)
        com_distance = float(np.linalg.norm(com_delta))
        segment_mass_ratios.append(float(ratio_error))
        body_com_distances.append(com_distance)
        inertia_principal_relative.extend(float(x) for x in principal_relative if np.isfinite(x))
        per_body[name] = {
            "mass_delta_kg": cand_mass - ref_mass,
            "mass_relative_error": (cand_mass - ref_mass) / ref_mass if ref_mass else None,
            "segment_mass_ratio_abs_error": float(ratio_error),
            "mass_center_delta_m": com_delta.tolist(),
            "mass_center_distance_m": com_distance,
            "inertia_delta_kg_m2": inertia_delta.tolist(),
            "inertia_frobenius_error_kg_m2": float(np.linalg.norm(inertia_delta)),
            "principal_moment_relative_abs_error": [float(x) if np.isfinite(x) else None for x in principal_relative],
            "principal_axes": _principal_axis_comparison(ref, cand),
            "reference_physical_validity": ref["physical_validity"],
            "candidate_physical_validity": cand["physical_validity"],
        }

    ref_centers = reference["model_summary"]["neutral_joint_centers"]
    cand_centers = candidate["model_summary"]["neutral_joint_centers"]
    per_joint: dict[str, Any] = {}
    joint_frame_translation: list[float] = []
    joint_frame_rotation: list[float] = []
    for name in inventory["joints"]["common"]:
        ref, cand = reference["per_joint"][name], candidate["per_joint"][name]
        frames: dict[str, Any] = {}
        for key in ("parent_frame", "child_frame"):
            ref_frame, cand_frame = ref[key], cand[key]
            delta = np.asarray(cand_frame["translation_m"]) - np.asarray(ref_frame["translation_m"])
            translation_error = float(np.linalg.norm(delta))
            rotation_error = _rotation_angle_deg(
                np.asarray(ref_frame["rotation_matrix"]), np.asarray(cand_frame["rotation_matrix"])
            )
            joint_frame_translation.append(translation_error)
            joint_frame_rotation.append(rotation_error)
            frames[key] = {
                "base_frame_equal": ref_frame["base_path"] == cand_frame["base_path"],
                "translation_delta_m": delta.tolist(),
                "translation_error_m": translation_error,
                "rotation_error_deg": rotation_error,
            }
        center_delta = np.asarray(cand_centers[name]) - np.asarray(ref_centers[name])
        per_joint[name] = {
            "class_equal": ref["class"] == cand["class"],
            "neutral_center_reference_m": ref_centers[name],
            "neutral_center_candidate_m": cand_centers[name],
            "neutral_center_delta_m": center_delta.tolist(),
            "neutral_center_distance_m": float(np.linalg.norm(center_delta)),
            **frames,
        }

    per_coordinate: dict[str, Any] = {}
    categorical = ("motion_type", "default_locked", "default_clamped", "default_prescribed")
    for name in inventory["coordinates"]["common"]:
        ref = reference["per_coordinate"][name]
        cand = candidate["per_coordinate"][name]
        per_coordinate[name] = {
            "semantics_equal": all(ref[key] == cand[key] for key in categorical),
            "categorical": {
                key: {"reference": ref[key], "candidate": cand[key], "equal": ref[key] == cand[key]}
                for key in categorical
            },
            "default_delta": float(cand["default_value"] - ref["default_value"]),
            "range_delta": [float(cand["range"][i] - ref["range"][i]) for i in range(2)],
        }

    per_marker: dict[str, Any] = {}
    marker_distances: list[float] = []
    for name in inventory["markers"]["common"]:
        ref = reference["per_marker"][name]
        cand = candidate["per_marker"][name]
        delta = np.asarray(cand["location_m"]) - np.asarray(ref["location_m"])
        distance = float(np.linalg.norm(delta))
        marker_distances.append(distance)
        per_marker[name] = {
            "parent_path_equal": ref["parent_path"] == cand["parent_path"],
            "location_delta_m": delta.tolist(),
            "location_distance_m": distance,
        }

    ref_com = np.asarray(reference["model_summary"]["neutral_com_m"])
    cand_com = np.asarray(candidate["model_summary"]["neutral_com_m"])
    com_delta = cand_com - ref_com
    gravity_delta = np.asarray(candidate["model_summary"]["gravity_m_s2"]) - np.asarray(
        reference["model_summary"]["gravity_m_s2"]
    )
    mass_ratio_median, mass_ratio_p95 = _summary(segment_mass_ratios)
    body_com_median, body_com_p95 = _summary(body_com_distances)
    inertia_median, inertia_p95 = _summary(inertia_principal_relative)
    joint_translation_median, joint_translation_p95 = _summary(joint_frame_translation)
    joint_rotation_median, joint_rotation_p95 = _summary(joint_frame_rotation)
    marker_median, marker_p95 = _summary(marker_distances)
    aggregate = {
        "total_mass_relative_error": (cand_total - ref_total) / ref_total if ref_total else None,
        "segment_mass_ratio_abs_median": mass_ratio_median,
        "segment_mass_ratio_abs_p95": mass_ratio_p95,
        "body_com_distance_m_median": body_com_median,
        "body_com_distance_m_p95": body_com_p95,
        "inertia_principal_relative_median": inertia_median,
        "inertia_principal_relative_p95": inertia_p95,
        "joint_frame_translation_m_median": joint_translation_median,
        "joint_frame_translation_m_p95": joint_translation_p95,
        "joint_frame_rotation_deg_median": joint_rotation_median,
        "joint_frame_rotation_deg_p95": joint_rotation_p95,
        "marker_location_m_median": marker_median,
        "marker_location_m_p95": marker_p95,
        "gravity_delta_m_s2": float(np.linalg.norm(gravity_delta)),
        "neutral_com_delta_m": float(np.linalg.norm(com_delta)),
    }
    return {
        "inventory_alignment": inventory,
        "common_sets": {key: value["common"] for key, value in inventory.items()},
        "per_body": per_body,
        "per_joint": per_joint,
        "per_coordinate": per_coordinate,
        "per_marker": per_marker,
        "gravity_delta_vector_m_s2": gravity_delta.tolist(),
        "neutral_com_delta_vector_m": com_delta.tolist(),
        "aggregate": aggregate,
        "coordinate_semantics_changed": sorted(
            name
            for name, row in per_coordinate.items()
            if not row["semantics_equal"]
            or row["default_delta"] != 0.0
            or any(x != 0.0 for x in row["range_delta"])
        ),
    }


def _dependent_coordinates(audit: dict[str, Any]) -> set[str]:
    return {
        str(record["dependent_coordinate"])
        for record in audit["constraints"].values()
        if "dependent_coordinate" in record
    }


def _positions(model: Any, state: Any) -> dict[str, dict[str, np.ndarray]]:
    bodies = model.getBodySet()
    joints = model.getJointSet()
    markers = model.getMarkerSet()
    return {
        "body_origins": {
            str(bodies.get(i).getName()): np.asarray(
                _vec(bodies.get(i).getTransformInGround(state).p())
            )
            for i in range(bodies.getSize())
        },
        "joint_centers": {
            str(joints.get(i).getName()): np.asarray(
                _vec(joints.get(i).getChildFrame().getPositionInGround(state))
            )
            for i in range(joints.getSize())
        },
        "markers": {
            str(markers.get(i).getName()): np.asarray(
                _vec(markers.get(i).getLocationInGround(state))
            )
            for i in range(markers.getSize())
        },
    }


def _model_fk_responses(
    model_path: str | Path,
    coordinate_names: list[str],
    audit: dict[str, Any],
) -> dict[str, Any]:
    """Return half-difference positions for fixed +/-1 degree or mm probes."""

    model = osim.Model(str(Path(model_path).expanduser().resolve()))
    coordinates = model.getCoordinateSet()
    dependent = _dependent_coordinates(audit)
    responses: dict[str, Any] = {}
    for name in coordinate_names:
        record = audit["per_coordinate"][name]
        if name in dependent or int(record["motion_type_code"]) == 3:
            responses[name] = {"status": "skipped", "reason": "dependent_coordinate"}
            continue
        if record["default_locked"]:
            responses[name] = {"status": "skipped", "reason": "locked_coordinate"}
            continue
        if record["default_prescribed"]:
            responses[name] = {"status": "skipped", "reason": "prescribed_coordinate"}
            continue
        motion_type = int(record["motion_type_code"])
        if motion_type == 1:
            step = float(np.deg2rad(1.0))
            perturbation = {"value": 1.0, "unit": "degree", "internal_value": step}
        elif motion_type == 2:
            step = 0.001
            perturbation = {"value": 1.0, "unit": "millimetre", "internal_value": step}
        else:
            responses[name] = {"status": "skipped", "reason": "unsupported_motion_type"}
            continue
        default = float(record["default_value"])
        lower, upper = (float(x) for x in record["range"])
        if default - step < lower or default + step > upper:
            responses[name] = {
                "status": "skipped",
                "reason": "perturbation_out_of_range",
                "default_value": default,
                "range": [lower, upper],
                "perturbation": perturbation,
            }
            continue
        samples: list[dict[str, dict[str, np.ndarray]]] = []
        actual_values: list[float] = []
        failure: Exception | None = None
        for value in (default - step, default + step):
            try:
                state = model.initSystem()
                coordinate = coordinates.get(name)
                coordinate.setValue(state, value, True)
                model.realizePosition(state)
                actual_values.append(float(coordinate.getValue(state)))
                samples.append(_positions(model, state))
            except Exception as error:  # OpenSim maps multiple C++ exception types here.
                failure = error
                break
        if failure is not None:
            responses[name] = {
                "status": "skipped",
                "reason": "numerical_failure",
                "error": str(failure),
                "perturbation": perturbation,
            }
            continue
        minus, plus = samples
        response = {
            group: {
                entity: ((plus[group][entity] - minus[group][entity]) / 2.0).tolist()
                for entity in minus[group]
            }
            for group in ("body_origins", "joint_centers", "markers")
        }
        responses[name] = {
            "status": "ok",
            "motion_type": record["motion_type"],
            "perturbation": perturbation,
            "requested_values": [default - step, default + step],
            "actual_values": actual_values,
            "response_definition": "(position_plus - position_minus) / 2 in metres",
            **response,
        }
    return responses


def _compare_fk_responses(
    reference_path: str | Path,
    candidate_path: str | Path,
    reference: dict[str, Any],
    candidate: dict[str, Any],
    comparison: dict[str, Any],
) -> dict[str, Any]:
    coordinate_names = comparison["common_sets"]["coordinates"]
    reference_response = _model_fk_responses(reference_path, coordinate_names, reference)
    candidate_response = _model_fk_responses(candidate_path, coordinate_names, candidate)
    entity_sets = {
        "body_origins": comparison["common_sets"]["bodies"],
        "joint_centers": comparison["common_sets"]["joints"],
        "markers": comparison["common_sets"]["markers"],
    }
    errors: dict[str, list[float]] = {key: [] for key in entity_sets}
    per_coordinate: dict[str, Any] = {}
    skip_counts: dict[str, int] = {}
    for name in coordinate_names:
        ref = reference_response[name]
        cand = candidate_response[name]
        if ref["status"] != "ok" or cand["status"] != "ok":
            reasons = sorted(
                {
                    record["reason"]
                    for record in (ref, cand)
                    if record["status"] != "ok"
                }
            )
            reason = "+".join(reasons)
            skip_counts[reason] = skip_counts.get(reason, 0) + 1
            per_coordinate[name] = {
                "status": "skipped",
                "reason": reason,
                "reference": {
                    key: ref.get(key)
                    for key in ("status", "reason", "error")
                    if key in ref
                },
                "candidate": {
                    key: cand.get(key)
                    for key in ("status", "reason", "error")
                    if key in cand
                },
            }
            continue
        if ref["motion_type"] != cand["motion_type"]:
            skip_counts["motion_type_mismatch"] = skip_counts.get("motion_type_mismatch", 0) + 1
            per_coordinate[name] = {"status": "skipped", "reason": "motion_type_mismatch"}
            continue
        groups: dict[str, Any] = {}
        for group, entities in entity_sets.items():
            by_entity = {
                entity: float(
                    np.linalg.norm(
                        np.asarray(cand[group][entity], dtype=float)
                        - np.asarray(ref[group][entity], dtype=float)
                    )
                )
                for entity in entities
            }
            errors[group].extend(by_entity.values())
            median, p95 = _summary(list(by_entity.values()))
            groups[group] = {
                "error_m_by_entity": by_entity,
                "error_m_median": median,
                "error_m_p95": p95,
            }
        per_coordinate[name] = {
            "status": "ok",
            "motion_type": ref["motion_type"],
            "perturbation": ref["perturbation"],
            **groups,
        }
    aggregate: dict[str, Any] = {}
    key_names = {
        "body_origins": "fk_response_body_origin_m",
        "joint_centers": "fk_response_joint_center_m",
        "markers": "fk_response_marker_m",
    }
    all_errors: list[float] = []
    for group, values in errors.items():
        all_errors.extend(values)
        median, p95 = _summary(values)
        aggregate[f"{key_names[group]}_median"] = median
        aggregate[f"{key_names[group]}_p95"] = p95
    median, p95 = _summary(all_errors)
    aggregate["fk_response_median"] = median
    aggregate["fk_response_p95"] = p95
    return {
        "method": {
            "rotational_perturbation_deg": 1.0,
            "translational_perturbation_mm": 1.0,
            "response": "symmetric half difference, (position_plus - position_minus) / 2",
            "eligibility": "common independent unlocked unprescribed coordinates",
        },
        "coordinates": per_coordinate,
        "counts": {
            "common": len(coordinate_names),
            "compared": sum(row["status"] == "ok" for row in per_coordinate.values()),
            "skipped": sum(row["status"] != "ok" for row in per_coordinate.values()),
            "skipped_by_reason": skip_counts,
        },
        "aggregate": aggregate,
    }


def compare_models(
    reference_path: str | Path,
    candidate_path: str | Path,
    *,
    reference_label: str | None = None,
    principal_axis_relative_tolerance: float = 1e-6,
    include_fk_response: bool = True,
) -> dict[str, Any]:
    """Audit and compare two OpenSim models using common named components."""

    reference = audit_model(
        reference_path,
        principal_axis_relative_tolerance=principal_axis_relative_tolerance,
    )
    candidate = audit_model(
        candidate_path,
        principal_axis_relative_tolerance=principal_axis_relative_tolerance,
    )
    if reference_label is not None:
        reference["label"] = reference_label
    comparison = _compare_audits(reference, candidate)
    if include_fk_response:
        fk_response = _compare_fk_responses(
            reference_path,
            candidate_path,
            reference,
            candidate,
            comparison,
        )
        comparison["fk_response"] = fk_response
        comparison["aggregate"].update(fk_response["aggregate"])
    return {
        "schema": SCHEMA,
        "scope": "Model inventory and paired parameter audit; no dynamics or anatomical validity claim.",
        "reference": reference,
        "candidate": candidate,
        "comparison": comparison,
    }
