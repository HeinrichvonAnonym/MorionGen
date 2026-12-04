#!/usr/bin/env python
"""S4: declared-body actor priors for the industrial BVH development entries.

One actor per (package, subject, skeleton signature) entry from the S0 audit.
The actor model is built once from the entry's representative declared rig (its
first development window, ardy format) with the K fixed-geometry functions under
the rajagopal_base contract; markers are removed.  Each rig format gets one
declared axial mapping from that window; every other development window of the
entry is checked against it (fits refuse clips whose rig departs by > 1 mm).
Mass is 75 kg, as in the frozen K4 development jobs.  No reference motion is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
INPUTS = DATA / "outputs/degradation_20261117/source_v4/inputs"
METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_input(window, method):
    folder = INPUTS / window / method / "candidate"
    return folder / "factorial/reference.npz" if method == "primal" else folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "develop_logs/test_runs/20261122_actor_prior/s0/bvh_skeleton_audit.json")
    parser.add_argument("--contract", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json")
    parser.add_argument("--output", type=Path, default=DATA / "outputs/evalkit_actor_prior_v1/bvh_actors/declared_body")
    parser.add_argument("--mass", type=float, default=75.0)
    args = parser.parse_args()
    import numpy as np
    import opensim as osim
    osim.Logger.setLevelString("error")
    from motiogen.evalkit.k.config import ROOT as KROOT
    from motiogen.evalkit.k.motion import load
    from motiogen.evalkit.k.actor_prior import receipt as receipts
    from motiogen.evalkit.k.actor_prior.declared import build_declared, format_mapping
    from motiogen.evalkit.k.actor_prior.fitting import MAPPING_TOLERANCE_M

    audit = json.loads(args.audit.read_text())
    config = KROOT / "config/evalkit_k4_20261117/input.json"
    index = {"schema": "k5-bvh-declared-actors-v1", "audit": str(args.audit), "audit_sha256": sha(args.audit),
             "contract": str(args.contract), "contract_sha256": sha(args.contract), "mass_kg": args.mass,
             "generator_sha256": sha(Path(__file__)), "mapping_tolerance_m": MAPPING_TOLERANCE_M, "actors": {}}
    for entry in audit["actor_entries"]:
        windows = sorted(entry["dev_windows"])
        if not windows:
            continue
        actor_id = "bvh/" + entry["entry"]
        folder = args.output / entry["entry"].replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        representative = windows[0]
        rig_motion = load(runtime_input(representative, "ardy"), "ardy", config=config)
        build = build_declared(rig_motion, args.contract, folder / "actor.osim", args.mass)
        mappings, checks = {}, {}
        for method in METHODS:
            mappings[method] = format_mapping(folder / "actor.osim",
                                              load(runtime_input(representative, method), method, config=config))
            for window in windows[1:]:
                other = format_mapping(folder / "actor.osim", load(runtime_input(window, method), method, config=config))
                if mappings[method]["markers"]:
                    delta = max(float(np.linalg.norm(np.subtract(other["markers"][n]["location"], m["location"])))
                                for n, m in mappings[method]["markers"].items())
                else:
                    delta = 0.0
                checks.setdefault(window, {})[method] = delta
        worst = max((d for w in checks.values() for d in w.values()), default=0.0)
        receipt = receipts.create(
            folder / "actor_prior.json", actor_id=actor_id, dataset="industrial_bvh", condition="declared_body",
            model=folder / "actor.osim", contract_path=args.contract, mappings=mappings,
            provenance={"entry": entry["entry"], "family": entry["family"], "signatures": entry["signatures"],
                        "template": entry["template"], "segments_cm": entry["segments_cm"],
                        "representative_window": representative, "representative_format": "ardy",
                        "development_windows": windows, "mass_source": "75 kg as frozen K4 development jobs",
                        "other_window_axial_marker_delta_m": checks, "reference_motion_read": False},
            build=build)
        index["actors"][actor_id] = {"receipt": str(folder / "actor_prior.json"),
                                     "actor_prior_sha256": receipt["actor_prior_sha256"], "windows": windows,
                                     "template": entry["template"], "max_other_window_axial_delta_m": worst,
                                     "within_tolerance": worst <= MAPPING_TOLERANCE_M}
        print(actor_id, windows, f"{worst * 1000:.3f} mm", flush=True)
    (args.output / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
