"""Run-local root-angle continuity for X/M1; never rewrite published K assets."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from types import FunctionType

import numpy as np

from kineload.io import asset, verify

PELVIS_ANGLES = ("pelvis_tilt", "pelvis_list", "pelvis_rotation")


def unwrap_pelvis_coordinates(q, coordinate_names, source_break, valid=None):
    """Unwrap radians independently inside finite, observed source segments.

    A zero-jump axis is copied without arithmetic, preserving even signed zero.
    Counts describe original adjacent jumps > pi, excluding breaks/missing data.
    """
    q = np.asarray(q)
    names = list(coordinate_names)
    br = np.asarray(source_break, dtype=bool)
    if q.ndim != 2 or len(names) != q.shape[1] or br.shape != (len(q),):
        raise ValueError("pelvis unwrap coordinate/clock shape mismatch")
    if not np.issubdtype(q.dtype, np.floating):
        raise ValueError("pelvis unwrap requires floating-point radians")
    if any(names.count(n) != 1 for n in PELVIS_ANGLES):
        raise ValueError("pelvis unwrap requires each named root angle exactly once")
    observed = np.ones(len(q), bool) if valid is None else np.asarray(valid, bool)
    if observed.shape != br.shape:
        raise ValueError("pelvis unwrap valid-mask shape mismatch")
    good = observed & np.isfinite(q).all(axis=1)
    result = q.copy()
    counts = dict.fromkeys(PELVIS_ANGLES, 0)
    segments = 0
    if len(q):
        starts = np.flatnonzero(good & np.r_[True, ~good[:-1] | br[1:]])
        stops = np.flatnonzero(good & np.r_[~good[1:] | br[1:], True]) + 1
        for lo, hi in zip(starts, stops):
            segments += 1
            for name in PELVIS_ANGLES:
                column = names.index(name)
                values = q[lo:hi, column]
                jumps = int(np.count_nonzero(np.abs(np.diff(values)) > np.pi))
                counts[name] += jumps
                if jumps:
                    result[lo:hi, column] = np.unwrap(values, axis=0)
    return result, {
        "pelvis_euler_unwrap_applied": True,
        "pelvis_unwrap_jump_count": counts,
        "pelvis_unwrap_jump_count_total": sum(counts.values()),
        "pelvis_unwrap_segments": segments,
        "pelvis_unwrap_policy": "radians; source_break and invalid-frame boundaries; np.unwrap(axis=0)",
    }


def runtime_pelvis_model(model_ref, destination):
    """Change only three range/clamped XML fields in an exclusive runtime copy.

    OpenSim serializes Coordinate.setDefaultClamped(False) as <clamped>false</clamped>.
    All other source XML bytes, including geometry/inertia and comments, survive.
    """
    verify(model_ref)
    text = Path(model_ref["path"]).read_bytes().decode("utf-8")
    root = ET.fromstring(text)
    changes = {}
    for name in PELVIS_ANGLES:
        nodes = root.findall(f".//Coordinate[@name='{name}']")
        if len(nodes) != 1:
            raise ValueError("runtime model requires one coordinate: " + name)
        changes[name] = {
            "source_range": nodes[0].findtext("range"),
            "source_clamped": nodes[0].findtext("clamped"),
            "range": [-1000.0, 1000.0],
            "default_clamped": False,
        }

        def replace_coordinate(match):
            body = match[2]
            for tag, value in (("range", "-1000 1000"), ("clamped", "false")):
                body, count = re.subn(
                    rf"(<{tag}>).*?(</{tag}>)",
                    lambda m: m[1] + value + m[2], body, flags=re.S,
                )
                if count > 1:
                    raise ValueError("duplicate runtime coordinate property: " + tag)
                if not count:
                    body += f"<{tag}>{value}</{tag}>"
            return match[1] + body + match[3]

        text, count = re.subn(
            r'(<Coordinate\b[^>]*\bname=["\']' + name
            + r'["\'][^>]*>)(.*?)(</Coordinate>)',
            replace_coordinate, text, flags=re.S,
        )
        if count != 1:
            raise ValueError("ambiguous runtime coordinate XML: " + name)
    with Path(destination).open("x", encoding="utf-8", newline="") as f:
        f.write(text)
    return {"model": asset(destination), "source_model": model_ref,
            "coordinates": changes, "relaxation_applied": True}


def m1_pelvis_model(model_ref, destination, coordinate_names, unwrap, samples):
    """Relax M1 only for an actual wrap or out-of-range root angle.

    Probe native, resampled and frozen-filtered coordinates without changing
    them. Safe no-op inputs use a byte-identical model copy, preserving OpenSim
    assembly conditioning. This conditional policy was explicitly approved.
    """
    verify(model_ref)
    data = Path(model_ref["path"]).read_bytes()
    root = ET.fromstring(data)
    names = list(coordinate_names)
    coordinates = {}
    outside = {stage: {} for stage in samples}
    for name in PELVIS_ANGLES:
        if names.count(name) != 1:
            raise ValueError("M1 requires each named root angle exactly once")
        nodes = root.findall(f".//Coordinate[@name='{name}']")
        if len(nodes) != 1:
            raise ValueError("M1 requires one root coordinate: " + name)
        bounds = np.fromstring(nodes[0].findtext("range") or "", sep=" ")
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("M1 requires explicit finite root ranges: " + name)
        clamped = nodes[0].findtext("clamped")
        coordinates[name] = {
            "source_range": nodes[0].findtext("range"),
            "source_clamped": clamped,
            "range": bounds.tolist(),
            "default_clamped": None if clamped is None else clamped.strip() == "true",
        }
        for stage, q in samples.items():
            q = np.asarray(q)
            if q.ndim != 2 or q.shape[1] != len(names) or not np.isfinite(q).all():
                raise ValueError("M1 model selection requires finite coordinate samples")
            values = q[:, names.index(name)]
            outside[stage][name] = int(np.count_nonzero((values < bounds[0]) | (values > bounds[1])))
    jumped = any(unwrap["pelvis_unwrap_jump_count"][name] for name in PELVIS_ANGLES)
    relax = jumped or any(count for axes in outside.values() for count in axes.values())
    if relax:
        receipt = runtime_pelvis_model(model_ref, destination)
    else:
        with Path(destination).open("xb") as f:
            f.write(data)
        receipt = {"model": asset(destination), "source_model": model_ref,
                   "coordinates": coordinates, "relaxation_applied": False}
    return {
        **receipt,
        "policy": "unwrap_or_out_of_range_v1",
        "unwrap_trigger": jumped,
        "outside_original_range_count": outside,
    }


def m1_runtime_solver(solver, source_model):
    """Keep frozen patella assembly on its original model, ID/SO on the copy.

    Changing root ranges changes OpenSim assembly conditioning even when angles
    never wrap. The frozen beta lookup only moves the knees in a default pose;
    it must retain its original assembly model for exact no-crossing parity.
    Bind that one model input on a private function copy, without modifying the
    frozen solver's code, defaults, module globals or any model on disk.
    """
    verify(source_model)
    couple = solver.__globals__["_couple_patellofemoral_betas"]

    def original_couplers(_runtime_model, *args, **kwargs):
        return couple(Path(source_model["path"]), *args, **kwargs)

    adapted = FunctionType(
        solver.__code__,
        {**solver.__globals__, "_couple_patellofemoral_betas": original_couplers},
        solver.__name__, solver.__defaults__, solver.__closure__,
    )
    adapted.__kwdefaults__ = solver.__kwdefaults__
    return adapted
