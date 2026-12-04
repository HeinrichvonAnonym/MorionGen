"""Declared model-family contracts (coordinate range/lock/clamp and couplings).

Parsing and verification use the OSIM XML only, so audits run in any environment.
Applying a contract to a model uses the OpenSim API.  Ranges are stored in the
model's native units (rad or m); degree copies are informative only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

SCHEMA = "k5-model-contract-v1"
ROOT_WORLD = ("pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_rotation")
ROOT_WORLD_LIMIT = 1e3
TOLERANCE = {"rotational_deg": 1e-6, "translational_m": 1e-6}


def _bool(text):
    return (text or "").strip().lower() == "true"


def _floats(text):
    return [float(x) for x in (text or "").split()]


def _first_child(element):
    if element is None:
        return None
    return next((child for child in element if isinstance(child.tag, str)), None)


def _named_function(parent, name):
    """OpenSim 4 writes ``<SimmSpline name="function">``; older files wrap it in ``<function>``."""
    if parent is None:
        return None
    for child in parent:
        if not isinstance(child.tag, str):
            continue
        if child.tag == name:
            return _first_child(child)
        if child.get("name") == name:
            return child
    return None


def _function_structure(element):
    """Function type tree plus abscissae; ordinates are excluded because body
    scaling legitimately rescales them while the coupling domain does not change."""
    if element is None:
        return None
    children = [child for child in element if isinstance(child.tag, str)]
    node = {"type": element.tag}
    if element.tag in ("SimmSpline", "NaturalCubicSpline", "PiecewiseLinearFunction", "PiecewiseConstantFunction"):
        node["x"] = [round(v, 9) for v in _floats(element.findtext("x"))]
        return node
    if element.tag == "LinearFunction":
        node["coefficients"] = [round(v, 12) for v in _floats(element.findtext("coefficients"))]
        return node
    if element.tag == "Constant":
        return node
    if element.tag == "MultiplierFunction":
        # The multiplier is a body-scale factor (geometry), not part of the coupling domain.
        return _function_structure(_named_function(element, "function"))
    if element.tag == "PolynomialFunction":
        node["coefficients"] = [round(v, 12) for v in _floats(element.findtext("coefficients"))]
        return node
    node["children"] = [_function_structure(child) for child in children]
    return node


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def parse_model(path):
    """Coordinates, couplers and joint coordinate-function structure of one OSIM."""
    root = ET.parse(str(path)).getroot()
    model = root.find("Model")
    motion = {}
    joints = {}
    for joint in model.find("JointSet").find("objects"):
        if not isinstance(joint.tag, str):
            continue
        name = joint.get("name")
        axes = []
        transform = joint.find("SpatialTransform")
        if transform is not None:
            for axis in transform.findall("TransformAxis"):
                coordinates = (axis.findtext("coordinates") or "").split()
                function = _named_function(axis, "function")
                axes.append({"axis": axis.get("name"), "coordinates": coordinates,
                             "direction": [round(v, 9) for v in _floats(axis.findtext("axis"))],
                             "function": _function_structure(function)})
                for coordinate in coordinates:
                    kind = "translational" if axis.get("name", "").startswith("translation") else "rotational"
                    motion.setdefault(coordinate, kind)
        joints[name] = {"type": joint.tag, "axes": axes}
        for coordinate in joint.iter("Coordinate"):
            motion.setdefault(coordinate.get("name"), "rotational")
    coordinates = {}
    for coordinate in model.iter("Coordinate"):
        name = coordinate.get("name")
        lower, upper = _floats(coordinate.findtext("range"))
        coordinates[name] = {
            "motion_type": motion.get(name, "rotational"),
            "range": [lower, upper],
            "locked": _bool(coordinate.findtext("locked")),
            "clamped": _bool(coordinate.findtext("clamped")),
            "default_value": float(coordinate.findtext("default_value") or 0.0),
            "prescribed": _bool(coordinate.findtext("prescribed")),
        }
    couplers = {}
    constraints = model.find("ConstraintSet")
    if constraints is not None and constraints.find("objects") is not None:
        for constraint in constraints.find("objects"):
            if not isinstance(constraint.tag, str):
                continue
            record = {"type": constraint.tag, "enforced": _bool(constraint.findtext("isEnforced") or "true")}
            if constraint.tag == "CoordinateCouplerConstraint":
                function = _named_function(constraint, "coupled_coordinates_function")
                record.update(independent=(constraint.findtext("independent_coordinate_names") or "").split(),
                              dependent=(constraint.findtext("dependent_coordinate_name") or "").strip(),
                              function=_function_structure(function),
                              scale_factor=float(constraint.findtext("scale_factor") or 1.0))
            couplers[constraint.get("name")] = record
    return {"coordinates": coordinates, "couplers": couplers,
            "joint_structure": {name: _digest(value) for name, value in joints.items()},
            "joint_structure_detail": joints}


def contract_from_model(path, name, provenance, flags=None, root_policy="world_free"):
    parsed = parse_model(path)
    flags = flags or {}
    coordinates = {}
    for coordinate, value in parsed["coordinates"].items():
        record = dict(value)
        if value["motion_type"] == "rotational":
            record["range_deg"] = [math.degrees(v) for v in value["range"]]
        record["role"] = "root_world" if coordinate in ROOT_WORLD else "joint"
        record["source"] = provenance["model"]
        if coordinate in flags:
            record["flag"] = flags[coordinate]
        if record["role"] == "root_world" and root_policy == "world_free":
            record["declared_source_range"] = record["range"]
            record["range"] = [-ROOT_WORLD_LIMIT, ROOT_WORLD_LIMIT]
            record["clamped"] = False
            record.pop("range_deg", None)
            record["source"] = "K5 root policy: world placement is a scene parameter, not a joint limit"
        coordinates[coordinate] = record
    contract = {
        "schema": SCHEMA,
        "name": name,
        "provenance": provenance,
        "root_policy": {"policy": root_policy, "coordinates": list(ROOT_WORLD),
                        "range": [-ROOT_WORLD_LIMIT, ROOT_WORLD_LIMIT],
                        "scope": "Global position and heading of pelvis; inherited from the K4 build convention"},
        "coordinates": coordinates,
        "couplers": parsed["couplers"],
        "joint_structure": parsed["joint_structure"],
        "tolerance": TOLERANCE,
        "solver_rule": "Read-only; no fit or candidate may change any field",
    }
    contract["contract_sha256"] = contract_digest(contract)
    return contract


def contract_digest(contract):
    body = {k: v for k, v in contract.items() if k != "contract_sha256"}
    return _digest(body)


def load(path):
    contract = json.loads(Path(path).read_text())
    if contract.get("schema") != SCHEMA:
        raise ValueError("Unknown model contract schema")
    if contract_digest(contract) != contract["contract_sha256"]:
        raise ValueError("Model contract content does not match its digest")
    return contract


def verify_model(path, contract):
    """Return every difference between a model's declared domain and the contract."""
    parsed = parse_model(path)
    issues = []
    expected, actual = contract["coordinates"], parsed["coordinates"]
    if set(expected) != set(actual):
        issues.append({"item": "coordinate_set", "missing": sorted(set(expected) - set(actual)),
                       "extra": sorted(set(actual) - set(expected))})
    for name in sorted(set(expected) & set(actual)):
        e, a = expected[name], actual[name]
        tolerance = 1e-9
        if any(abs(x - y) > tolerance * max(1.0, abs(x)) for x, y in zip(e["range"], a["range"])):
            issues.append({"item": "range", "coordinate": name, "contract": e["range"], "model": a["range"]})
        for field in ("locked", "clamped", "prescribed"):
            if bool(e[field]) != bool(a[field]):
                issues.append({"item": field, "coordinate": name, "contract": e[field], "model": a[field]})
        if e["locked"] and abs(e["default_value"] - a["default_value"]) > 1e-12:
            issues.append({"item": "locked_value", "coordinate": name,
                           "contract": e["default_value"], "model": a["default_value"]})
    def coupler_key(record):
        return {k: v for k, v in record.items() if k != "scale_factor"}
    if {k: coupler_key(v) for k, v in contract["couplers"].items()} != {k: coupler_key(v) for k, v in parsed["couplers"].items()}:
        issues.append({"item": "couplers", "contract": sorted(contract["couplers"]), "model": sorted(parsed["couplers"])})
    for joint, digest in contract["joint_structure"].items():
        if parsed["joint_structure"].get(joint) != digest:
            issues.append({"item": "joint_structure", "joint": joint})
    if set(parsed["joint_structure"]) != set(contract["joint_structure"]):
        issues.append({"item": "joint_set"})
    return issues


def apply(model, contract):
    """Set every coordinate's declared domain on an OpenSim model object."""
    coordinates = model.updCoordinateSet()
    names = {coordinates.get(i).getName() for i in range(coordinates.getSize())}
    if names != set(contract["coordinates"]):
        raise ValueError("Model coordinates differ from the contract")
    for name, record in contract["coordinates"].items():
        coordinate = coordinates.get(name)
        coordinate.setRangeMin(record["range"][0])
        coordinate.setRangeMax(record["range"][1])
        coordinate.setDefaultClamped(bool(record["clamped"]))
        coordinate.setDefaultLocked(bool(record["locked"]))
        if record["locked"]:
            coordinate.setDefaultValue(record["default_value"])


def check_trajectory(labels, values, contract, *, degrees=True):
    """Count contract violations in exported coordinates (rows x labels).

    Rotational values are expected in degrees when ``degrees`` is true.  Every
    contract coordinate must be present; missing coordinates are reported.
    """
    import numpy as np

    values = np.asarray(values, dtype=float)
    labels = list(labels)
    report = {"frames": int(len(values)), "missing": [], "out_of_range": {}, "locked_moved": {}, "nonfinite": {}}
    for name, record in contract["coordinates"].items():
        if name not in labels:
            report["missing"].append(name)
            continue
        column = values[:, labels.index(name)]
        rotational = record["motion_type"] == "rotational"
        lower, upper = record["range"]
        tolerance = TOLERANCE["rotational_deg"] if rotational else TOLERANCE["translational_m"]
        if rotational and degrees:
            lower, upper = math.degrees(lower), math.degrees(upper)
        finite = np.isfinite(column)
        if not finite.all():
            report["nonfinite"][name] = int((~finite).sum())
        below = finite & (column < lower - tolerance)
        above = finite & (column > upper + tolerance)
        if below.any() or above.any():
            report["out_of_range"][name] = {
                "frames": int((below | above).sum()), "below": int(below.sum()), "above": int(above.sum()),
                "min": float(np.nanmin(column)), "max": float(np.nanmax(column)),
                "range": [lower, upper], "units": "deg" if rotational and degrees else ("rad" if rotational else "m")}
        if record["locked"]:
            target = math.degrees(record["default_value"]) if rotational and degrees else record["default_value"]
            moved = finite & (np.abs(column - target) > tolerance)
            if moved.any():
                report["locked_moved"][name] = {"frames": int(moved.sum()),
                                                "max_abs_deviation": float(np.nanmax(np.abs(column - target)))}
    report["satisfied"] = not (report["missing"] or report["out_of_range"] or report["locked_moved"] or report["nonfinite"])
    return report
