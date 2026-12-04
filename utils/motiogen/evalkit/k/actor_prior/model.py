"""Frozen actor model, per-format observation mapping and per-route solve model.

The actor model holds body geometry, joint frames, coordinate domain and
couplers.  Markers are an observation mapping, not part of the actor: the solve
model is the actor model plus K joint-frame markers plus the format's axial
markers.  ``body_digest`` must be identical between the two.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

_NUMBER = re.compile(r"^[\s+\-0-9.eEinfINFnaN]+$")


def _canonical_text(text):
    text = (text or "").strip()
    if not text or not _NUMBER.match(text):
        return text
    try:
        values = [float(v) for v in text.split()]
    except ValueError:
        return text
    return " ".join(f"{v:.12g}" for v in values)


def _canonical(element):
    children = [_canonical(child) for child in element if isinstance(child.tag, str)]
    return [element.tag, sorted(element.attrib.items()), _canonical_text(element.text), children]


def body_digest(path):
    """Numeric-canonical digest of the model without markers or free default values."""
    root = ET.parse(str(path)).getroot()
    model = root.find("Model")
    marker_set = model.find("MarkerSet")
    if marker_set is not None:
        model.remove(marker_set)
    for coordinate in model.iter("Coordinate"):
        locked = (coordinate.findtext("locked") or "").strip().lower() == "true"
        value = coordinate.find("default_value")
        if value is not None and not locked:
            coordinate.remove(value)
        speed = coordinate.find("default_speed_value")
        if speed is not None:
            coordinate.remove(speed)
    return hashlib.sha256(json.dumps(_canonical(model)).encode()).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strip_markers(model_path, out):
    import opensim as osim
    model = osim.Model(str(model_path))
    model.updMarkerSet().clearAndDestroy()
    model.finalizeConnections()
    model.initSystem()
    model.printToXML(str(out))
    if body_digest(out) != body_digest(model_path):
        raise ValueError("Removing markers changed the model body")
    return out


def axial_mapping(actor_model, rig):
    """Body-local axial marker locations for one format's declared rest rig."""
    import opensim as osim
    from ..fixed_geometry import axial_markers
    model = osim.Model(str(actor_model))
    return {name: {"body": body, "location": [float(v) for v in local]} for name, body, local in axial_markers(model, rig)}


def solve_model(actor_model, out, mapping=None, marker_registration="owned_joint_frame"):
    """Actor model plus observation markers; refuses any body change."""
    import numpy as np
    import opensim as osim
    import biomech
    from ..fixed_geometry import add_joint_markers
    model = osim.Model(str(actor_model))
    model.updMarkerSet().clearAndDestroy()
    model.initSystem()
    add_joint_markers(model, marker_registration)
    for name, item in sorted((mapping or {}).items()):
        if name not in biomech.AXIAL or biomech.AXIAL[name][0] != item["body"]:
            raise ValueError(f"Undeclared axial mapping marker: {name}")
        model.addMarker(osim.Marker(name, model.getBodySet().get(item["body"]), osim.Vec3(*item["location"])))
    model.finalizeConnections()
    state = model.initSystem()
    model.printToXML(str(out))
    if body_digest(out) != body_digest(actor_model):
        raise ValueError("Solve model body differs from the frozen actor model")
    offsets = {}
    for name, (joint, _, _) in biomech.MARKERS.items():
        marker = model.getMarkerSet().get(name).getLocationInGround(state)
        centre = model.getJointSet().get(joint).getChildFrame().getPositionInGround(state)
        offsets[name] = float(np.linalg.norm([marker.get(j) - centre.get(j) for j in range(3)]))
    if marker_registration == "owned_joint_frame" and max(offsets.values()) > 1e-9:
        raise ValueError("Registered IK marker does not coincide with its declared joint frame")
    return {"body_digest": body_digest(out), "model_sha256": sha256(out),
            "registered_axial_markers": sorted((mapping or {}).keys()),
            "marker_joint_frame_offset_max_m": max(offsets.values()),
            "marker_registration": marker_registration}


def joint_domain(model_path):
    import opensim as osim
    model = osim.Model(str(model_path))
    state = model.initSystem()
    coordinates = model.getCoordinateSet()
    return {coordinates.get(i).getName(): {
        "range_native": [coordinates.get(i).getRangeMin(), coordinates.get(i).getRangeMax()],
        "locked": coordinates.get(i).getDefaultLocked(), "clamped": coordinates.get(i).getDefaultClamped(),
        "dependent": coordinates.get(i).isDependent(state), "motion_type": int(coordinates.get(i).getMotionType())}
        for i in range(coordinates.getSize())}
