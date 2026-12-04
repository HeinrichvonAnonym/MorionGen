#!/usr/bin/env python
"""S3/S5: Han native-model actor priors (control D), one per B3D split file.

Each Han B3D split file declares one KINEMATICS model, so trials from the same
file share one actor.  The actor model is that native model with markers removed
and the contract root policy applied (``actor_prior.native``).  Observation
mappings are built once per format from the actor's first registered trial (its
representative transport rig); mappings that other trials of the same actor
would have produced are recorded as a disclosure, not used.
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
METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def runtime_input(prepared, method):
    folder = prepared / "transport/runtime_inputs" / method
    return folder / "factorial/reference.npz" if method == "primal" else folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=DATA / "outputs/kx_han_k4_smoke_20261122")
    parser.add_argument("--keys", nargs="*", help="Prepared trial keys (default: all)")
    parser.add_argument("--contract", type=Path, default=ROOT / "config/evalkit_actor_prior_v1/contracts/han_native.json")
    parser.add_argument("--output", type=Path, default=DATA / "outputs/evalkit_actor_prior_v1/han_actors/native_model")
    args = parser.parse_args()
    import numpy as np
    import opensim as osim
    osim.Logger.setLevelString("error")
    from motiogen.evalkit.k.config import ROOT as KROOT
    from motiogen.evalkit.k.motion import load
    from motiogen.evalkit.k.actor_prior import receipt as receipts
    from motiogen.evalkit.k.actor_prior.declared import format_mapping
    from motiogen.evalkit.k.actor_prior.native import build_native

    keys = args.keys or sorted(p.name for p in (args.pilot / "prepared").iterdir() if (p / "receipt.json").exists())
    groups = {}
    for key in keys:
        prepared = json.loads((args.pilot / "prepared" / key / "receipt.json").read_text())
        provenance = json.loads(Path(prepared["provenance"]).read_text())
        if sha(prepared["provenance"]) != prepared["provenance_sha256"]:
            raise ValueError(f"{key}: provenance changed")
        source = provenance["record"]["source_file"]
        actor_id = f"han/{prepared['subject']}/{Path(source).parent.name}"
        groups.setdefault(actor_id, []).append((key, prepared, provenance))

    config = KROOT / "config/evalkit_k4_20261117/input.json"
    index = {"schema": "k5-han-native-actors-v1", "contract": str(args.contract), "contract_sha256": sha(args.contract),
             "pilot": str(args.pilot), "generator_sha256": sha(Path(__file__)), "actors": {}}
    for actor_id, trials in sorted(groups.items()):
        folder = args.output / actor_id.replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        native = [Path(t[1]["native_osim"]["kinematics"]["path"]) for t in trials]
        for path, (_, prepared, _) in zip(native, trials):
            if sha(path) != prepared["native_osim"]["kinematics"]["sha256"]:
                raise ValueError(f"Native model changed: {path}")
        body = {sha(p) for p in native}
        if len(body) != 1:
            from motiogen.evalkit.k.actor_prior.model import body_digest
            if len({body_digest(p) for p in native}) != 1:
                raise ValueError(f"{actor_id}: trials of one B3D file declare different native models")
        build = build_native(native[0], args.contract, folder / "actor.osim")
        representative = trials[0]
        mappings, disclosure = {}, {}
        for method in METHODS:
            motion = load(runtime_input(args.pilot / "prepared" / representative[0], method), method, config=config)
            first = format_mapping(folder / "actor.osim", motion)
            # Han transport rigs are per trial (thorax frame from a same-trial marker template),
            # so the mapping is the frozen rule applied to each clip's own declared rig.
            mappings[method] = first if not first["markers"] else {
                "source": "clip_input_rig", "source_sha256": None, "markers": {}}
            for key, _, _ in trials[1:]:
                other = format_mapping(folder / "actor.osim", load(runtime_input(args.pilot / "prepared" / key, method),
                                                                    method, config=config))
                if first["markers"]:
                    delta = max(float(np.linalg.norm(np.subtract(other["markers"][n]["location"], m["location"])))
                                for n, m in first["markers"].items())
                else:
                    delta = 0.0
                disclosure.setdefault(key, {})[method] = {"rig_sha256": other["source_sha256"],
                                                          "axial_marker_max_delta_m_vs_representative": delta}
        receipt = receipts.create(
            folder / "actor_prior.json", actor_id=actor_id, dataset="han", condition="native_model",
            model=folder / "actor.osim", contract_path=args.contract, mappings=mappings,
            provenance={"source_file": representative[2]["record"]["source_file"],
                        "b3d": representative[2]["source"], "b3d_sha256": representative[2]["source_sha256"],
                        "kinematics_pass": representative[1]["native_osim"]["kinematics"]["pass_index"],
                        "representative_trial": representative[0], "trials": [t[0] for t in trials],
                        "mapping_source": "clip_input_rig rule for rig formats (per-trial Han transport rig); positions_only otherwise",
                        "other_trial_mapping_disclosure": disclosure,
                        "reference_motion_read": False},
            build=build)
        index["actors"][actor_id] = {"receipt": str(folder / "actor_prior.json"), "actor_prior_sha256": receipt["actor_prior_sha256"],
                                     "trials": [t[0] for t in trials], "subject": trials[0][1]["subject"],
                                     "root_policy_applied_to": build["root_policy_applied_to"]}
        print(actor_id, [t[0] for t in trials], build["root_policy_applied_to"], flush=True)
    (args.output / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
