"""Seal source/actor provenance and map roster metadata to static identities."""
import json
from pathlib import Path

import numpy as np

from freeze_six_methods import checked, ref
from kineload.evaluation import manifest, MANIFEST, PIN, SMOKE_IDS, ROOT
from six_methods_native_rigs import SETUP, SMPL_CHART


def seal(path, value):
    data=(json.dumps(value,indent=1,sort_keys=True,allow_nan=False)+"\n").encode()
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError(f"changed static registry {path}")
    else:
        with path.open("xb") as f:
            f.write(data)
    return ref(path)


def main():
    import sys
    sys.path.insert(0,str(ROOT/"utils"))
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22
    parent=manifest(str(MANIFEST),PIN.read_text().strip())
    roster={r["clip_id"]:r for r in json.loads(Path(checked(parent["roster"])["path"]).read_bytes())["clips"]}
    reg=ROOT/"config/evalkit_osim_alignment_v1/native_assets_v1.json"
    registration=json.loads(reg.read_text())
    disk=Path(registration["data_root"])
    static={}
    for actor in sorted((SETUP/"actors").glob("*/frozen/actor_spec.json")):
        folder=actor.parent
        identity=folder.parent.name
        native=SETUP/"native"/identity
        snapshot=json.loads((folder.parent/"candidates.json").read_text())
        if identity=="humanml":
            joints=np.array([snapshot["native_skeleton_points_m"][n] for n in HUMANML])@SMPL_CHART.T
            seal(native/"input_rig.json",dict(version="source-rest-rig-3",usage="static_anatomy_only_pos2",
                units="m",axes="right-handed Y-up",canonical_basis=SMPL_CHART.tolist(),names=HUMANML,parents=PARENTS22,
                neutral_joints=joints.tolist(),observed_nodes=[False]*22,segment_frame_basis=np.tile(np.eye(3),(22,1,1)).tolist(),
                decoded_native_right_basis=np.eye(3).tolist(),assumption=snapshot["source_pose"],inputs=snapshot["input_sources"]))
        immutable=[reg,actor,folder/"freeze.json",folder/"assets.json",folder/"model_x/receipt.json",folder/"model_x/M_X.osim",
                   folder/"shoe.json",folder/"head_neck_attachment.json",folder/"mapping.json",folder/"anatomy.json",
                   folder/"sources.json",folder.parent/"candidates.json",folder.parent/"scaling_receipt.json",folder.parent/"M_K_actor.osim",
                   native/"input_rig.json",ROOT/"python/scripts/six_methods_actor.py",ROOT/"python/scripts/six_methods_freeze_actor.py"]
        source_files=[checked(r) for r in snapshot["input_sources"]]
        if identity=="humanml":
            r=json.loads((native/"reference.json").read_text())
            source_files.extend(checked(dict(path=p,sha256=h)) for p,h in r["source_files"].items())
            params=dict(reference_sha256=r["sha256"],reference_id="000021",frame=0,
                        reference_member=r["member"],anatomical_directions="neutral SMPL-H",input_representation="pos2")
        else:
            sdk=json.loads((native/"sdk.json").read_text())
            immutable.extend([native/"sdk.json",native/"sdk_probes.npz",native/"verification/independent_fk.json",
                              ROOT/"python/scripts/osim_native_fixture.py",ROOT/"python/scripts/six_methods_native_rigs.py",ROOT/"python/scripts/six_methods_verify_rig.py"])
            method=identity.split("_")[0]
            spec=registration["methods"][method]
            repo=disk/spec["repository"]
            if method=="closd":
                immutable.extend([native/"physics_mass.json",repo/"closd/env/tasks/humanoid.py",ROOT/"utils/motiogen/closd_native.py"])
            elif method=="dart":
                immutable.append(ROOT/"utils/motiogen/dart_native.py")
            elif method=="chois":
                immutable.append(ROOT/"config/evalkit_k_calibration/chois.json")
            else:
                immutable.extend([ROOT/"python/scripts/primal_feedback_smoke.py",repo/"primal/utils/body_models.py",repo/"primal/utils/lbs.py"])
            params=dict(native_reference=sdk["reference"],betas=sdk["model_shape"],gender=sdk["gender"],
                        independent_tolerances=dict(m=sdk["precision_m"],deg=sdk["precision_deg"]),probes=registration["protocol"]["probes"])
        static[identity]=dict(inputs=source_files,parameters=params,artifacts=[ref(p) for p in immutable],
                              footprint=snapshot["shoe_source"],trunk_attachment="shoulder_midpoint",calibration_motion_frames=0)
    if set(static)!={"closd","primal","dart","chois_sub16","chois_sub17","humanml"}:
        raise ValueError("incomplete static identities")
    bindings={}
    for key,old in parent["clips"].items():
        r=roster[old["clip_id"]]
        if r["files"]!=old["files"]:
            raise ValueError("changed original input registration")
        identity=r["method"]
        if identity=="chois":
            identity+="_"+r["task_definition"]["native_sequence"].split("_")[0]
        if identity in ("motionlcm","omnicontrol"):
            identity="humanml"
        if identity not in static:
            raise ValueError("missing identity for "+key)
        bindings[key]=dict(clip_id=r["clip_id"],identity=identity,files=r["files"],method=r["method"],task=r["task"],
            seed=r["seed"],condition=r["condition"],variant=r["variant"],text_level=r["text_level"],paraphrase=r["paraphrase"],
            condition_settings=r["condition_settings"],smoke_authorized=key in SMOKE_IDS)
    if len(bindings)!=840 or sum(r["smoke_authorized"] for r in bindings.values())!=6:
        raise ValueError("incorrect metadata/authorization counts")
    print(seal(SETUP/"static_registry.json",dict(roster=parent["roster"],sources=static,bindings=bindings,
        scope="parent roster metadata; evaluation authorization exclusively from six_methods_v2_smoke.json")))


if __name__=="__main__":
    main()
