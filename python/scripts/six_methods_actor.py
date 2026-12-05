"""Build and compare static anatomical readouts in a file-isolated OpenSim process."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from six_methods_native_rigs import ROOT, SETUP, SMPL_CHART, Y_TO_Z, ref, write

OSC = Path("/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator")
BASE = OSC / "models/RajagopalModel/RajagopalLaiUhlrich2023.osim"
DOMAIN = ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json"
PROTOCOL = ROOT / "config/evalkit_osim_alignment_v1/protocol_d_v2.json"
HUMAN = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/assets/chois/processed_data/smpl_all_models/smplh_amass/neutral/model.npz")
PY = Path("/home/heinrich/.local/share/opensim-api/bin/python")
NATIVE = SETUP / "native"
IDENTITIES = ["closd", "dart", "primal", "chois_sub16", "chois_sub17", "humanml"]
PAIRS = [("Pelvis","Thorax")] + [(s+a,s+b) for s in "LR" for a,b in
          [("Thigh","Shank"),("Shank","Foot"),("UpperArm","Forearm"),("Forearm","Hand")]]


def read(path):
    return json.loads(Path(path).read_text())


def unit(v):
    return v / np.linalg.norm(v)


def axes(direction, secondary):
    a = unit(direction)
    b = unit(secondary - a * np.dot(a, secondary))
    return np.column_stack((a,b,np.cross(a,b)))


def sole_points(cloud):
    """Eight directional support points in the plantar 20 mm contact band."""
    band = cloud[cloud[:,1] <= cloud[:,1].min()+.02]
    angle = (np.arange(8)+.5)*np.pi/4
    xy = band[:,[0,2]]
    indices = (xy @ np.stack((np.cos(angle),np.sin(angle)))).argmax(0)
    return band[indices]


def static_source(identity):
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22, public_names
    if identity == "humanml":
        requested = NATIVE / identity / "reference.json"
        if ref(HUMAN)["sha256"] != "a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df":
            raise ValueError("SMPL-H static template identity")
        parents = PARENTS22
        lengths = np.linalg.norm(read(requested)["offsets_m"],axis=1)
        with np.load(HUMAN,allow_pickle=False) as z:
            skeleton = z["J_regressor"] @ z["v_template"]
        joints = np.zeros((22,3))
        for j,p in enumerate(parents[1:],1):
            joints[j] = joints[p]+lengths[j]*unit(skeleton[j]-skeleton[p])
        names,chart = HUMANML,SMPL_CHART
        model,shape = HUMAN,[]
        sources = [ref(requested),ref(HUMAN)]
    else:
        requested = NATIVE / identity / "input_rig.json"
        rig = read(requested)
        sdk = read(NATIVE/identity/"sdk.json")
        if ref(sdk["sources"][0]["path"])!=rig["static_source"]:
            raise ValueError("rest source identity")
        model,shape = Path(rig["static_source"]["path"]),sdk["model_shape"]
        names = [{"Neck":"neck"}.get(n,n) for n in public_names(rig["names"])]
        joints,chart = np.asarray(rig["neutral_joints"]),np.asarray(rig["canonical_basis"])
        sources = [ref(requested),ref(NATIVE/identity/"sdk.json"),ref(model)]
    pts = dict(zip(names,joints@chart))
    foot = {}
    if identity=="closd":
        xml = ET.parse(model)
        for side in "LR":
            corners = []
            for node in (side+"_Ankle",side+"_Toe"):
                b = xml.find(f'.//body[@name="{node}"]')
                g = b.find("geom")
                if g.get("type")!="box":
                    raise ValueError("unsupported native contact geometry")
                half,pos,quat = [np.fromstring(g.get(k),sep=" ") for k in ("size","pos","quat")]
                vertices = np.array(list(itertools.product([-1,1],repeat=3)))*half
                xyz = Rotation.from_quat(quat[[1,2,3,0]]).apply(vertices)+pos
                if node.endswith("Toe"):
                    xyz += np.fromstring(b.get("pos"),sep=" ")
                corners.extend(xyz @ Y_TO_Z)
            foot[side] = sole_points(np.array(corners))
    else:
        with np.load(model,allow_pickle=False) as z:
            vertices=z["v_template"].astype(float)
            if shape is not None and np.any(shape):
                vertices+=z["shapedirs"][:,:,:len(shape)] @ np.asarray(shape)
            skeleton=z["J_regressor"]@vertices
            weights=z["weights"].argmax(1)
        for side,j,t in [("L",7,10),("R",8,11)]:
            cloud=(vertices[np.isin(weights,[j,t])]-skeleton[j])@chart
            scale = np.linalg.norm(joints[t]-joints[j])/np.linalg.norm(skeleton[t]-skeleton[j])
            foot[side] = sole_points(cloud * scale)
    return pts,foot,sources


def static_actor(identity,out):
    from motiogen.evalkit.alignment import s7_formats as s7
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    from motiogen.evalkit.alignment.protocol_d_v2 import calibration as c, anatomy
    from motiogen.evalkit.alignment.artifacts import write_new
    if ref(BASE)["sha256"]!="8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec" or ref(DOMAIN)["sha256"]!="2da864d74107faf4a4cd414bde7b60013036eb04b5971c03496505bbdf6a459d":
        raise ValueError("base geometry contract SHA mismatch")
    pts,soles,sources=static_source(identity)
    source = {name:pts[key] for name,key in s7.SEGMENTS.items()}
    T = np.tile(np.eye(4),(1,len(CANONICAL_BODIES),1,1))
    T[0,:,:3,3] = [source[n] for n in CANONICAL_BODIES]
    rec = dict(frames=T,position_valid=np.ones(T.shape[:2],bool),rotation_valid=np.ones(T.shape[:2],bool))
    actor = "baseline/"+identity
    domain=read(DOMAIN)
    o=c.osim()
    m=o.Model(str(BASE))
    c.apply_contract(m,domain)
    m.setName("KineLoad_"+identity)
    base=c.save_model(m,out/"registered_base.osim")
    scales,est=c.anatomical_rulers([rec],c.TargetFK(base,domain),{},"native_static",base["path"])
    ss=o.ScaleSet()
    for body,scale in scales.items():
        s=o.Scale()
        s.setSegmentName(body)
        s.setScaleFactors(o.Vec3(*scale))
        s.setApply(True)
        ss.cloneAndAppend(s)
    if not m.scale(m.initSystem(),ss,True,-1):
        raise ValueError("native model scale failed")
    mk=c.save_model(m,out/"M_K_actor.osim")
    fk=c.TargetFK(mk,domain)
    mappings,details=c.initial_readouts([rec],fk)
    x=np.array([[fk.defaults[fk.index[n]] for n in fk.free]])
    rs,ps=fk.forward(x)
    points=dict(zip(mappings,fk.canonical(x,mappings)[1][0]))
    for name,spec in mappings.items():
        body=spec["body"]
        D=np.eye(3)
        if name not in ("Pelvis","Thorax"):
            side=name[0]
            n=name[1:]
            part={"UpperArm":("UpperArm","Forearm"),"Forearm":("Forearm","Hand"),"Hand":("Forearm","Hand"),
                  "Thigh":("Thigh","Shank"),"Shank":("Shank","Foot")}.get(n)
            if part:
                a,b=(side+k for k in part)
                ds,dt=source[b]-source[a],points[b]-points[a]
                secondary=np.array([1.,0,0])
            else:
                ds=pts[("left" if side=="L" else "right")+"_foot"]-source[name]
                dt=ps["toes_"+side.lower()][0]-points[name]
                secondary=np.array([0.,1,0])
            D=axes(dt,secondary)@axes(ds,secondary).T
        local=np.asarray(spec["local_frame"])
        local[:3,:3]=rs[body][0].T@D
        spec["local_frame"]=local.tolist()
    # Two independent anatomical references for an intermediate spine joint.
    # The physical hip/shoulder ruler constrains length but not sagittal offset.
    trunk_options={}
    for tag,adjacent in [("shoulder_midpoint","UpperArm"),("hip_midpoint","Thigh")]:
        pair=["L"+adjacent,"R"+adjacent]
        q=np.mean([points[n]-source[n] for n in pair],axis=0)+source["Thorax"]
        targets=dict(points,Thorax=q)
        lengths={}
        for a,b in PAIRS:
            obs=float(np.linalg.norm(source[a]-source[b])*1000)
            tgt=float(np.linalg.norm(targets[a]-targets[b])*1000)
            lengths[a+"-"+b]=dict(source_mm=obs,target_mm=tgt,delta_target_minus_source_mm=tgt-obs)
        origins={n:1000*float(np.linalg.norm(q-(np.mean([points[z]-source[z] for z in nodes],axis=0)+source["Thorax"])))
                 for n,nodes in [("hip_reference",["LThigh","RThigh"]),("shoulder_reference",["LUpperArm","RUpperArm"])]}
        trunk_options[tag]=dict(local_m=(rs["torso"][0].T@(q-ps["torso"][0])).tolist(),lengths=lengths,anchor_errors_mm=origins)
    shoe={}
    for side in "LR":
        body="calcn_"+side.lower()
        spec=mappings[side+"Foot"]
        local=np.asarray(spec["local_frame"])
        points_src=soles[side]@local[:3,:3].T+local[:3,3]
        shoe[side.lower()]=points_src.tolist()
    snap=dict(schema="static-anatomical-candidates-v1",actor_id=actor,input_sources=sources,
              base=ref(BASE),domain=ref(DOMAIN),builder=ref(__file__),native_skeleton_points_m={k:v.tolist() for k,v in pts.items()},
              candidates=trunk_options,model=mk,segments=mappings,local_vertices_calcn=shoe,scales={k:v.tolist() for k,v in scales.items()},
              scale_estimation=est,source_pose="SMPL-H neutral directions with HumanML3D 000021 lengths" if identity=="humanml" else "official rest",
              shoe_source="native ankle and toe collision boxes" if identity=="closd" else "plantar surface of static shaped mesh; barefoot proxy",
              validation_frames_used=0)
    audit=anatomy.scaling_audit(base,mk,scales)
    write_new(out/"scaling_receipt.json",audit)
    if not audit["passed"]:
        raise ValueError("physical scale audit")
    write_new(out/"candidates.json",snap)


def sandbox(identity,out):
    stage=NATIVE/identity
    inputs=[ROOT/"config/evalkit_k_v2.json",DOMAIN,BASE,PROTOCOL,Path(__file__).resolve(),ROOT/"python/scripts/six_methods_native_rigs.py",
            ROOT/"utils",PY.parent.parent,Path("/home/heinrich/.local/share/uv/python"),
            *[OSC/"geometry"/el.text for el in ET.parse(BASE).findall(".//Mesh/mesh_file")]]
    if identity=="humanml":
        inputs.extend([HUMAN,stage/"reference.json"])
    else:
        inputs.extend([stage/"input_rig.json",stage/"sdk.json",Path(read(stage/"input_rig.json")["static_source"]["path"])])
    out.mkdir(parents=True,exist_ok=False)
    cmd=["bwrap","--unshare-net","--unshare-pid","--die-with-parent","--tmpfs","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for p in ("/bin","/lib","/lib64","/sbin"):
        cmd.extend(["--symlink",os.readlink(p),p])
    for p in dict.fromkeys(map(str,["/usr","/etc",*inputs])):
        cmd.extend(["--ro-bind",p,p])
    cmd.extend(["--bind",str(out),str(out),"--chdir",str(out),str(PY),"-B",str(Path(__file__).resolve()),identity,"--worker","--out",str(out)])
    with (out/"build.log").open("x") as log:
        subprocess.run(["strace","-f","-yy","-s","4096","-e","trace=%file","-o",str(out/"build.trace"),*cmd],
                       env=dict(PATH="/usr/bin:/bin",HOME="/tmp",PYTHONPATH=str(ROOT/"utils"),
                                OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1"),stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("identity",choices=IDENTITIES)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    out=args.out or SETUP/"actors"/args.identity
    (static_actor if args.worker else sandbox)(args.identity,out)
