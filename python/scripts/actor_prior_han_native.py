#!/usr/bin/env python
"""Han control D: compare an exported K5 fit with the native Han trajectory on the same model.

The actor model of control D is the trial's own native KINEMATICS model, so the
exported coordinates can be compared name by name with the native coordinates
and the joint centres can be compared through the same model.  Runs after the
fit has exited; never feeds the fit.  Descriptive only (no threshold registered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]


def stats(values):
    import numpy as np
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": int(len(a)), "median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def joint_centres(model_path, labels, q, joints):
    import numpy as np
    import opensim as osim
    import biomech
    from motiogen.evalkit.k.constraints import couplers, synchronize
    model = osim.Model(str(model_path))
    state = model.initSystem()
    bindings = couplers(model, state)
    out = np.full((len(q), len(joints), 3), np.nan)
    for i, row in enumerate(q):
        biomech._set(model, state, labels, row)
        synchronize(state, bindings)
        model.realizePosition(state)
        for j, name in enumerate(joints):
            p = model.getJointSet().get(name).getChildFrame().getPositionInGround(state)
            out[i, j] = [p.get(k) for k in range(3)]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True, help="native_motion.npz of the trial")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import opensim as osim
    import biomech
    osim.Logger.setLevelString("error")
    receipt = json.loads((args.fit / "receipt.json").read_text())
    time, labels, q = biomech.read_storage(args.fit / "coordinates.mot")
    time = time + receipt.get("clock_origin_s", 0.0)
    model = osim.Model(str(args.fit / "model.osim"))
    state = model.initSystem()
    coords = model.getCoordinateSet()
    with np.load(args.native) as z:
        nt, names, nq = z["times"], list(z["coordinate_names"]), z["coordinates"]
        joints, centres = list(z["joint_names"]), z["joint_centers"]
    inside = (time >= nt[0] - 1e-9) & (time <= nt[-1] + 1e-9)
    t = time[inside]
    per = {}
    native_deg = {}
    for name in names:
        c = coords.get(name)
        rotational = c.getMotionType() == 1
        value = np.unwrap(nq[:, names.index(name)]) if rotational else nq[:, names.index(name)]
        native = np.interp(t, nt, value)
        fitted = q[inside, labels.index(name)]
        if rotational:
            native = np.degrees(native)
            fitted = np.degrees(np.unwrap(np.radians(fitted)))
            delta = (fitted - native + 180.0) % 360.0 - 180.0
        else:
            delta = (fitted - native) * 100.0
        per[name] = {"unit": "deg" if rotational else "cm", "locked": bool(c.getDefaultLocked()),
                     "dependent": bool(c.isDependent(state)), "abs": stats(np.abs(delta)),
                     "bias": float(np.mean(delta)), "native_span": float(np.ptp(native))}
        native_deg[name] = native
    fitted_centres = joint_centres(args.fit / "model.osim", labels, q[inside], joints)
    native_centres = np.stack([np.stack([np.interp(t, nt, centres[:, j, k]) for k in range(3)], -1)
                               for j in range(len(joints))], 1)
    error = np.linalg.norm(fitted_centres - native_centres, axis=-1) * 100.0
    pelvis = joints.index("ground_pelvis")
    relative = np.linalg.norm((fitted_centres - fitted_centres[:, [pelvis]]) - (native_centres - native_centres[:, [pelvis]]),
                              axis=-1) * 100.0
    free = [n for n, v in per.items() if not v["locked"] and not v["dependent"]]
    rotational = [n for n in free if per[n]["unit"] == "deg" and not n.startswith("pelvis")]
    result = {
        "schema": "k5-han-native-compare-v1", "fit": str(args.fit), "native": str(args.native),
        "frames": int(inside.sum()), "export_frames": int(len(time)),
        "coordinates": per,
        "joint_centre_world_cm": {j: stats(error[:, i]) for i, j in enumerate(joints)},
        "joint_centre_pelvis_relative_cm": {j: stats(relative[:, i]) for i, j in enumerate(joints)},
        "summary": {
            "non_root_free_rotational_coordinates": len(rotational),
            "worst_coordinate_p95_deg": max((per[n]["abs"]["p95"], n) for n in rotational),
            "median_coordinate_p95_deg": float(np.median([per[n]["abs"]["p95"] for n in rotational])),
            "worst_joint_world_p95_cm": max((v["p95"], j) for j, v in
                                            ((j, stats(error[:, i])) for i, j in enumerate(joints))),
            "worst_joint_pelvis_relative_p95_cm": max((v["p95"], j) for j, v in
                                                      ((j, stats(relative[:, i])) for i, j in enumerate(joints))),
        },
        "source_sha256": {n: hashlib.sha256((args.fit / n).read_bytes()).hexdigest() for n in ("coordinates.mot", "model.osim")},
        "native_sha256": hashlib.sha256(args.native.read_bytes()).hexdigest(),
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Exported runtime coordinates (actual export clock) versus native Han coordinates interpolated to that clock; same OSIM body",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps(result["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
