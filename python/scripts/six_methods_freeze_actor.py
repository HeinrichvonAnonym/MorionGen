"""Seal the selected static readouts and verify the two native models."""
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from six_methods_actor import BASE, DOMAIN, PROTOCOL, OSC, PY, IDENTITIES, NATIVE, ROOT, SETUP, read, ref


def freeze(identity, actor, out):
    from motiogen.evalkit.alignment.protocol_d_v2 import VERSION, anatomy, calibration as c
    from motiogen.evalkit.alignment.artifacts import write_new
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    snapshot=read(actor/"candidates.json")
    if ref(actor/"M_K_actor.osim")!=snapshot["model"] or not read(actor/"scaling_receipt.json")["passed"]:
        raise ValueError("static geometry changed")
    if snapshot["builder"]!=ref(ROOT/"python/scripts/six_methods_actor.py"):
        raise ValueError("candidate builder changed")
    actor_id=snapshot["actor_id"]
    mk=snapshot["model"]
    segments=snapshot["segments"]
    L=np.array(segments["Thorax"]["local_frame"])
    selected=snapshot["candidates"]["shoulder_midpoint"]
    L[:3,3]=selected["local_m"]
    segments["Thorax"]["local_frame"]=L.tolist()
    segments["Head"]=dict(body="attachment:head",local_frame=c.frame())
    pts={k:np.array(v) for k,v in snapshot["native_skeleton_points_m"].items()}
    attachment=write_new(out/"head_neck_attachment.json",dict(actor_id=actor_id,fixed=True,m_k_actor=mk,
        parameters=dict(thorax_to_neck=c.frame(pts["neck"]-pts["spine3"]),neck_to_head=c.frame(pts["head"]-pts["neck"]))))
    mapping=write_new(out/"mapping.json",dict(actor_id=actor_id,m_k_actor=mk,
        canonical_bodies=list(CANONICAL_BODIES),segments={k:segments[k] for k in CANONICAL_BODIES},
        source_pose=snapshot["source_pose"],trunk_reference="shoulder_midpoint"))
    shoe=write_new(out/"shoe.json",dict(actor_id=actor_id,source=snapshot["shoe_source"],
        local_vertices_calcn=snapshot["local_vertices_calcn"],measured_optical_shoe=False))
    mass=read(NATIVE/identity/"physics_mass.json")["mass_kg"] if identity=="closd" else 75.337
    mass_origin="IsaacGym rigid-body mass sum" if identity=="closd" else "template_default"
    prov=write_new(out/"sources.json",dict(actor_id=actor_id,geometry_scale_applications=1,
        mass_source=mass_origin,effective_mass_kg=mass,static_inputs=snapshot["input_sources"],
        source_receipt=ref(actor/"candidates.json"),scale_audit=ref(actor/"scaling_receipt.json"),
        scales=snapshot["scales"],builder=ref(__file__),validation_frames_used=0))
    fr=write_new(out/"freeze.json",dict(version=VERSION,variant="subtalar_locked",actor_id=actor_id,
        frozen=True,model=mk,mapping=mapping,attachment=attachment,protocol=ref(PROTOCOL),provenance=prov,
        immutable_assets=[mk,mapping,attachment,prov,shoe,ref(PROTOCOL)],model_mode="prebuilt_assets"))
    mx=c.derive_mx(fr,out/"model_x",mass)
    modelx=read(mx["path"])["model"]
    d=read(DOMAIN)
    km=anatomy.inspect_model(mk,d)
    xm=anatomy.inspect_model(modelx,d)
    agree=anatomy.native_agreement(mk,modelx,d)
    structural=all(not info["contract_issues"] and all(b["inertia_valid"] for b in info["bodies"]) for info in (km,xm))
    gate=dict(structural_passed=structural and agree["passed"],mass_passed=abs(xm["total_mass_kg"]-mass)<1e-6,
              native_FK_passed=agree["passed"],height_passed=None,height_reason="no independently registered stature",
              waist_passed=read(actor/"scaling_receipt.json")["passed"])
    if any(v is False for v in gate.values()):
        raise ValueError("anatomy gate failed: "+str(gate))
    info=write_new(out/"anatomy.json",dict(gate=gate,native_agreement=agree,K=km,X=xm,effective_mass_kg=mass,
        normalization_height_m=km["mesh_height_m"],mass_origin=mass_origin,static_lengths=selected["lengths"]))
    manifest=write_new(out/"assets.json",dict(actor_id=actor_id,freeze=fr,mx_receipt=mx,head_neck_attachment=attachment,
        shoe_geometry=shoe,model_contract=ref(DOMAIN),anatomy=info))
    write_new(out/"actor_spec.json",dict(actor_id=actor_id,mass_kg=mass,mass_source="estimated" if identity=="closd" else "template_default",
        asset_manifest=manifest["path"],mk_osim=mk["path"],mx_osim=modelx["path"],canonical_mapping=mapping["path"],
        model_mode="prebuilt_assets",extensions=dict(static_identity=identity,source_mass=mass_origin)))


def launch(identity):
    actor=SETUP/"actors"/identity
    out=actor/"frozen"
    out.mkdir()
    paths=[PY.parent.parent,Path("/home/heinrich/.local/share/uv/python"),ROOT/"utils",ROOT/"config/evalkit_k_v2.json",
        DOMAIN,PROTOCOL,ROOT/"python/scripts/six_methods_actor.py",ROOT/"python/scripts/six_methods_native_rigs.py",Path(__file__).resolve(),
        *[actor/n for n in ("M_K_actor.osim","candidates.json","scaling_receipt.json")],
        *[OSC/"geometry"/e.text for e in ET.parse(BASE).findall(".//Mesh/mesh_file")]]
    if identity=="closd":
        paths.append(NATIVE/identity/"physics_mass.json")
    cmd=["bwrap","--unshare-net","--unshare-pid","--die-with-parent","--tmpfs","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for p in ("/bin","/sbin","/lib","/lib64"):
        cmd+=["--symlink",os.readlink(p),p]
    for p in dict.fromkeys(map(str,["/usr","/etc",*paths])):
        cmd+=["--ro-bind",p,p]
    cmd+=["--bind",str(out),str(out),"--chdir",str(out),str(PY),"-B",str(Path(__file__).resolve()),identity,"--worker"]
    with (out/"freeze.log").open("x") as log:
        subprocess.run(["strace","-f","-yy","-s","4096","-e","trace=%file","-o",str(out/"freeze.trace"),*cmd],
            env=dict(HOME="/tmp",PATH="/usr/bin:/bin",PYTHONPATH=str(ROOT/"utils"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),
            stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    identity=sys.argv[1]
    if identity not in IDENTITIES:
        raise ValueError(identity)
    actor=SETUP/"actors"/identity
    if "--worker" in sys.argv:
        freeze(identity,actor,actor/"frozen")
    else:
        launch(identity)
