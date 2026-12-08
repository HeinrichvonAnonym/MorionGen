#!/usr/bin/env python3
"""Build source-rest-rig-3 input_rig.json and Protocol D v2 frozen actors for Kimodo & ARDY.

100% self-contained in PREP_ROOT on /media/...8391/. Mirrors six_methods_native_rigs.py,
six_methods_actor.py, and six_methods_freeze_actor.py identically so KineLoad v2 ingests
Kimodo (SOMASkeleton77, rot6) and ARDY (CoreSkeleton27, rot6) with zero schema drift.
"""
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

REPO = Path("/home/heinrich/MorionGen")
EVAL_REPO = Path("/home/heinrich/MorionGen-eval-v1")
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
PREP = DATA / "eval_runs/20261207_kimodo_ardy_ablation_prep"
SETUP = PREP / "setup"
OSC = Path("/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator")
BASE = OSC / "models/RajagopalModel/RajagopalLaiUhlrich2023.osim"
DOMAIN = EVAL_REPO / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json"
PROTOCOL = EVAL_REPO / "config/evalkit_osim_alignment_v1/protocol_d_v2.json"
HUMAN = DATA / "outputs/assets/chois/processed_data/smpl_all_models/smplh_amass/neutral/model.npz"
OSIM_PY = Path("/home/heinrich/.local/share/opensim-api/bin/python")
SMPL_CHART = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
PAIRS = [("Pelvis", "Thorax")] + [
    (s + a, s + b)
    for s in "LR"
    for a, b in [("Thigh", "Shank"), ("Shank", "Foot"), ("UpperArm", "Forearm"), ("Forearm", "Hand")]
]


def ref(path):
    p = Path(path)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unit(v):
    return v / np.linalg.norm(v)


def axes(direction, secondary):
    a = unit(direction)
    b = unit(secondary - a * np.dot(a, secondary))
    return np.column_stack((a, b, np.cross(a, b)))


def sole_points(cloud):
    band = cloud[cloud[:, 1] <= cloud[:, 1].min() + 0.02]
    angle = (np.arange(8) + 0.5) * np.pi / 4
    xy = band[:, [0, 2]]
    indices = (xy @ np.stack((np.cos(angle), np.sin(angle)))).argmax(0)
    return band[indices]


def build_native_rig(method: str):
    """Run in the baseline's own conda env to extract exact neutral_joints & parents."""
    sys.path.insert(0, str(REPO / "utils"))
    from motiogen.adapters import joint_aliases

    if method == "kimodo":
        repo = str(DATA / "baselines/kimodo")
        sys.path.insert(0, repo)
        ns = importlib.machinery.ModuleSpec("kimodo", loader=None, is_package=True)
        ns.submodule_search_locations = [repo + "/kimodo"]
        sys.modules["kimodo"] = importlib.util.module_from_spec(ns)
        from kimodo.skeleton.definitions import SOMASkeleton77
        sk = SOMASkeleton77().double()
        skel_name = "somaskel77"
        asset_file = DATA / "baselines/kimodo/kimodo/assets/skeletons/somaskel77/joints.p"
    elif method == "ardy":
        repo = str(DATA / "baselines/ardy")
        sys.path.insert(0, repo)
        from ardy.skeleton.definitions import CoreSkeleton27
        sk = CoreSkeleton27().double()
        skel_name = "cskel27"
        asset_file = DATA / "baselines/ardy/ardy/assets/skeletons/cskel27/joints.p"
    else:
        raise ValueError(method)

    raw_names = list(sk.bone_order_names)
    aliases = joint_aliases(skel_name)
    names = [aliases.get(n, n) for n in raw_names]
    parents = [int(p) for p in sk.joint_parents.cpu().numpy()]
    rest = sk.neutral_joints.detach().cpu().numpy().astype(float)
    n = len(names)

    rig = dict(
        version="source-rest-rig-3",
        adapter=method,
        units="m",
        axes="right-handed Y-up",
        names=names,
        raw_names=raw_names,
        parents=parents,
        observed_nodes=[True] * n,
        neutral_joints=rest.tolist(),
        canonical_basis=SMPL_CHART.tolist(),
        segment_frame_basis=np.tile(np.eye(3), (n, 1, 1)).tolist(),
        decoded_native_right_basis=np.eye(3).tolist(),
        static_source=ref(asset_file),
        static_identity=method,
        geometry_policy="fixed_for_actor_across_all_windows",
    )
    out = SETUP / "native" / method
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "input_rig.json", rig)
    print(f"[{method}] Wrote input_rig.json ({n} joints, skeleton={skel_name})", flush=True)


def build_and_freeze_actor(method: str):
    """Run in opensim-api python to build M_K_actor.osim, M_X_actor.osim, mapping.json, shoe.json, actor_spec.json."""
    sys.path.insert(0, str(EVAL_REPO / "utils"))
    from motiogen.evalkit.alignment import s7_formats as s7
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    from motiogen.evalkit.alignment.protocol_d_v2 import VERSION, anatomy, calibration as c
    from motiogen.evalkit.alignment.artifacts import write_new

    rig_path = SETUP / "native" / method / "input_rig.json"
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    names = [{"Neck": "neck"}.get(n, n) for n in s7.public_names(rig["names"])]
    joints = np.asarray(rig["neutral_joints"], float)
    chart = np.asarray(rig["canonical_basis"], float)
    pts = dict(zip(names, joints @ chart))

    # Plantar 8-point contact proxy from SMPL-H neutral mesh scaled to native ankle-to-toe length
    with np.load(HUMAN, allow_pickle=False) as z:
        vertices = z["v_template"].astype(float)
        skeleton = z["J_regressor"] @ vertices
        weights = z["weights"].argmax(1)
    soles = {}
    for side, j, t in [("L", 7, 10), ("R", 8, 11)]:
        side_name = "left" if side == "L" else "right"
        cloud = (vertices[np.isin(weights, [j, t])] - skeleton[j]) @ SMPL_CHART
        nat_len = float(np.linalg.norm(pts[side_name + "_foot"] - pts[side_name + "_ankle"]))
        ref_len = float(np.linalg.norm(skeleton[t] - skeleton[j]))
        soles[side] = sole_points(cloud * (nat_len / ref_len))

    source = {name: pts[key] for name, key in s7.SEGMENTS.items()}
    T = np.tile(np.eye(4), (1, len(CANONICAL_BODIES), 1, 1))
    T[0, :, :3, 3] = [source[n] for n in CANONICAL_BODIES]
    rec = dict(frames=T, position_valid=np.ones(T.shape[:2], bool), rotation_valid=np.ones(T.shape[:2], bool))

    actor_dir = SETUP / "actors" / method
    frozen_dir = actor_dir / "frozen"
    if frozen_dir.exists():
        import shutil
        shutil.rmtree(actor_dir)
    actor_dir.mkdir(parents=True, exist_ok=True)
    frozen_dir.mkdir(parents=True, exist_ok=True)

    actor_id = "baseline/" + method
    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    o = c.osim()
    m = o.Model(str(BASE))
    c.apply_contract(m, domain)
    m.setName("KineLoad_" + method)
    base = c.save_model(m, actor_dir / "registered_base.osim")

    scales, est = c.anatomical_rulers([rec], c.TargetFK(base, domain), {}, "native_static", base["path"])
    ss = o.ScaleSet()
    for body, scale in scales.items():
        s = o.Scale()
        s.setSegmentName(body)
        s.setScaleFactors(o.Vec3(*scale))
        s.setApply(True)
        ss.cloneAndAppend(s)
    if not m.scale(m.initSystem(), ss, True, -1):
        raise ValueError(f"{method} native model scale failed")
    mk = c.save_model(m, actor_dir / "M_K_actor.osim")

    audit = anatomy.scaling_audit(base, mk, scales)
    write_new(actor_dir / "scaling_receipt.json", audit)
    if not audit["passed"]:
        raise ValueError(f"{method} physical scale audit failed: {audit}")

    fk = c.TargetFK(mk, domain)
    mappings, _ = c.initial_readouts([rec], fk)
    x = np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs, ps = fk.forward(x)
    points = dict(zip(mappings, fk.canonical(x, mappings)[1][0]))
    for name, spec in mappings.items():
        body = spec["body"]
        D = np.eye(3)
        if name not in ("Pelvis", "Thorax"):
            side = name[0]
            n = name[1:]
            part = {
                "UpperArm": ("UpperArm", "Forearm"),
                "Forearm": ("Forearm", "Hand"),
                "Hand": ("Forearm", "Hand"),
                "Thigh": ("Thigh", "Shank"),
                "Shank": ("Shank", "Foot"),
            }.get(n)
            if part:
                a, b = (side + k for k in part)
                ds, dt = source[b] - source[a], points[b] - points[a]
                secondary = np.array([1.0, 0.0, 0.0])
            else:
                ds = pts[("left" if side == "L" else "right") + "_foot"] - source[name]
                dt = ps["toes_" + side.lower()][0] - points[name]
                secondary = np.array([0.0, 1.0, 0.0])
            D = axes(dt, secondary) @ axes(ds, secondary).T
        local = np.asarray(spec["local_frame"])
        local[:3, :3] = rs[body][0].T @ D
        spec["local_frame"] = local.tolist()

    # Shoulder-midpoint trunk reference (matching all 6 baselines in v2!)
    pair = ["LUpperArm", "RUpperArm"]
    q = np.mean([points[n] - source[n] for n in pair], axis=0) + source["Thorax"]
    L = np.array(mappings["Thorax"]["local_frame"])
    L[:3, 3] = (rs["torso"][0].T @ (q - ps["torso"][0])).tolist()
    mappings["Thorax"]["local_frame"] = L.tolist()
    mappings["Head"] = dict(body="attachment:head", local_frame=c.frame())

    shoe = {}
    for side in "LR":
        spec = mappings[side + "Foot"]
        local = np.asarray(spec["local_frame"])
        shoe[side.lower()] = (soles[side] @ local[:3, :3].T + local[:3, 3]).tolist()

    sources = [ref(rig_path), rig["static_source"], ref(HUMAN)]
    attachment = write_new(
        frozen_dir / "head_neck_attachment.json",
        dict(
            actor_id=actor_id,
            fixed=True,
            m_k_actor=mk,
            parameters=dict(
                thorax_to_neck=c.frame(pts["neck"] - pts["spine3"]),
                neck_to_head=c.frame(pts["head"] - pts["neck"]),
            ),
        ),
    )
    mapping = write_new(
        frozen_dir / "mapping.json",
        dict(
            actor_id=actor_id,
            m_k_actor=mk,
            canonical_bodies=list(CANONICAL_BODIES),
            segments={k: mappings[k] for k in CANONICAL_BODIES},
            source_pose="official rest",
            trunk_reference="shoulder_midpoint",
        ),
    )
    shoe_rec = write_new(
        frozen_dir / "shoe.json",
        dict(
            actor_id=actor_id,
            source="SMPL-H neutral plantar proxy scaled to native ankle-to-toe length",
            local_vertices_calcn=shoe,
            measured_optical_shoe=False,
        ),
    )
    mass = 75.337
    prov = write_new(
        frozen_dir / "sources.json",
        dict(
            actor_id=actor_id,
            geometry_scale_applications=1,
            mass_source="template_default",
            effective_mass_kg=mass,
            static_inputs=sources,
            scale_audit=ref(actor_dir / "scaling_receipt.json"),
            scales={k: v.tolist() for k, v in scales.items()},
            validation_frames_used=0,
        ),
    )
    fr = write_new(
        frozen_dir / "freeze.json",
        dict(
            version=VERSION,
            variant="subtalar_locked",
            actor_id=actor_id,
            frozen=True,
            model=mk,
            mapping=mapping,
            attachment=attachment,
            protocol=ref(PROTOCOL),
            provenance=prov,
            immutable_assets=[mk, mapping, attachment, prov, shoe_rec, ref(PROTOCOL)],
            model_mode="prebuilt_assets",
        ),
    )
    mx = c.derive_mx(fr, frozen_dir / "model_x", mass)
    modelx = json.loads(Path(mx["path"]).read_text(encoding="utf-8"))["model"]
    km = anatomy.inspect_model(mk, domain)
    xm = anatomy.inspect_model(modelx, domain)
    agree = anatomy.native_agreement(mk, modelx, domain)
    structural = all(not info["contract_issues"] and all(b["inertia_valid"] for b in info["bodies"]) for info in (km, xm))
    gate = dict(
        structural_passed=structural and agree["passed"],
        mass_passed=abs(xm["total_mass_kg"] - mass) < 1e-6,
        native_FK_passed=agree["passed"],
        height_passed=None,
        waist_passed=audit["passed"],
    )
    if any(v is False for v in gate.values()):
        raise ValueError(f"{method} anatomy gate failed: {gate}")

    info = write_new(
        frozen_dir / "anatomy.json",
        dict(
            gate=gate,
            native_agreement=agree,
            K=km,
            X=xm,
            effective_mass_kg=mass,
            normalization_height_m=km["mesh_height_m"],
            mass_origin="template_default",
        ),
    )
    manifest = write_new(
        frozen_dir / "assets.json",
        dict(
            actor_id=actor_id,
            freeze=fr,
            mx_receipt=mx,
            head_neck_attachment=attachment,
            shoe_geometry=shoe_rec,
            model_contract=ref(DOMAIN),
            anatomy=info,
        ),
    )
    spec = write_new(
        frozen_dir / "actor_spec.json",
        dict(
            actor_id=actor_id,
            mass_kg=mass,
            mass_source="template_default",
            asset_manifest=manifest["path"],
            mk_osim=mk["path"],
            mx_osim=modelx["path"],
            canonical_mapping=mapping["path"],
            model_mode="prebuilt_assets",
            extensions=dict(static_identity=method, source_mass="template_default"),
        ),
    )
    print(
        f"[{method}] FROZEN Protocol D v2 actor OK! height={km['mesh_height_m']:.3f}m, "
        f"mass={xm['total_mass_kg']:.3f}kg, gate={gate} -> {spec['path']}",
        flush=True,
    )


def main():
    mode = sys.argv[1]
    method = sys.argv[2]
    if mode == "rig":
        build_native_rig(method)
    elif mode == "actor":
        build_and_freeze_actor(method)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
