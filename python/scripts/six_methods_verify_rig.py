"""Test the public decoder and reconstructed bone FK against independent native SDK probes."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from kineload.backends.inputs import decode
from kineload.io import asset, write_json
from motiogen.evalkit.alignment import s7_formats as s7
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from six_methods_native_rigs import SETUP, PRECISION_DEG, PRECISION_M, SMPL_CHART, Y_TO_Z


def canonical_error(actual, expected):
    return np.rad2deg(Rotation.from_matrix((expected.swapaxes(-1,-2) @ actual).reshape(-1,3,3)).magnitude()).reshape(actual.shape[:-2])


def verify(identity, output=None):
    method = identity.split("_")[0]
    folder = SETUP / "native" / identity
    rigref = asset(folder / "input_rig.json")
    rig = json.loads(Path(rigref["path"]).read_text())
    output = output or folder
    dest = output / "decode_probe"
    dest.mkdir()
    with np.load(folder / "sdk_probes.npz", allow_pickle=False) as z:
        loc, P, R, parents, labels = [z[k] for k in ("local","positions","rotations","parents","labels")]
    names = rig["names"]
    n = len(P)
    w = Y_TO_Z if method in ("dart","chois") else np.eye(3)
    pos_native = w @ P[...,None]
    positions = pos_native[...,0]
    def save(name, **data):
        path = dest / name
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(path, **data)
        return asset(path)
    if method == "primal":
        pose = np.concatenate([P[:,0],Rotation.from_matrix(loc.reshape(-1,3,3)).as_rotvec().reshape(n,-1)],axis=1)
        refs = [save("factorial/reference.npz",joints=P[None],pose=pose[None],fps=30.)]
    else:
        if method == "closd":
            public = s7.public_names(names)
            alias = {"Torso":"spine1","Spine":"spine2","Neck":"neck","L_Thorax":"left_collar","R_Thorax":"right_collar"}
            ids = [([alias.get(k,k) for k in public]).index(k) for k in s7.HUMANML]
            points,cn = positions[:,ids],s7.HUMANML
        elif method == "chois":
            points = np.concatenate((positions, positions[:,[20,21]]),axis=1)
            cn = [s+"_body" if s in ("left_wrist","right_wrist") else s for s in names]+["left_wrist","right_wrist"]
        else:
            points, cn = positions,names
        refs = [save("motion.npz",joints=points,joint_names=np.array(cn),fps=30.)]
        if method == "closd":
            q = Rotation.from_matrix(R.reshape(-1,3,3)).as_quat().reshape(n,len(names),4)
            refs.append(save("native_physics.npz",joints=P,body_names=names,rotations_xyzw=q))
        elif method == "dart":
            refs.append(save("smplx_params.npz",global_orient=w @ loc[:,0],body_pose=loc[:,1:]))
        else:
            refs.append(save("raw/native_prediction.npz",global_rotations=w @ R))
    refs.append(rigref)
    motion = dict(source_path=refs[0]["path"],source_format="rot6",has_head_rotation=True,
                  extensions=dict(input=dict(adapter=method,files=refs)))
    record = decode(motion)
    _, meta = s7.decode(method,refs)
    rest = np.asarray(rig["neutral_joints"])
    # The raw FK must recover each independent SDK point, including auxiliary joints.
    expected = P @ Y_TO_Z if method == "closd" else P
    fk = np.empty_like(expected)
    fk[:,0] = expected[:,0]
    for j,p in enumerate(parents[1:],1):
        fk[:,j] = fk[:,p] + meta["fk_rotations"][:,p] @ (rest[j]-rest[p])
    delta = np.linalg.norm(fk-expected,axis=-1)
    named = s7.public_names(names)
    ids = [named.index(s7.SEGMENTS[body]) for body in CANONICAL_BODIES]
    reference = (Y_TO_Z.T @ R @ Y_TO_Z if method == "closd" else R @ SMPL_CHART)[:,ids]
    A = record["frames"][:,:,:3,:3]
    point_error = np.linalg.norm(record["frames"][:,:,:3,3]-expected[:,ids],axis=-1)
    degrees = canonical_error(A,reference)
    if not record["position_valid"].all() or not record["rotation_valid"].all():
        raise ValueError("missing native SDK segment")
    probe = Rotation.from_rotvec([0,np.pi/2,0]).as_matrix()
    reversed_fk = loc.copy()
    for j,p in enumerate(parents[1:],1):
        reversed_fk[:,j] = loc[:,j] @ reversed_fk[:,p]
    reversed_canonical = Y_TO_Z.T @ reversed_fk @ Y_TO_Z if method=="closd" else reversed_fk @ SMPL_CHART
    faults = {"90deg": A @ probe, "180deg": A @ probe @ probe, "left_right": A[:,[0,1,2,4,3,6,5,8,7,10,9,12,11,14,13]],
              "multiplication_order": reversed_canonical[:,ids]}
    controls = {k:float(canonical_error(b,reference).max()) for k,b in faults.items()}
    segments = {}
    for j,body in enumerate(CANONICAL_BODIES):
        segments[body] = dict(rotation_max_deg=float(degrees[:,j].max()),
                              rotation_worst=str(labels[degrees[:,j].argmax()]),
                              position_max_m=float(max(point_error[:,j].max(),delta[:,ids[j]].max())),
                              position_worst=str(labels[np.maximum(point_error[:,j],delta[:,ids[j]]).argmax()]))
    passed = bool(max(delta.max(),point_error.max())<=PRECISION_M and degrees.max()<=PRECISION_DEG and min(controls.values())>PRECISION_DEG)
    receipt = dict(identity=identity,passed=passed,rig=rigref,sdk_probes=asset(folder/"sdk_probes.npz"),
        segments=segments,poses=n,position_max_m=float(delta.max()),rotation_max_deg=float(degrees.max()),
        tolerance_m=PRECISION_M,tolerance_deg=PRECISION_DEG,negative_controls_max_deg=controls)
    write_json(output/"independent_fk.json",receipt)
    if not passed:
        raise ValueError(f"native FK comparison failed for {identity}")
    print(identity,n,receipt["position_max_m"],receipt["rotation_max_deg"])


if __name__ == "__main__":
    import sys
    verify(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else None)
