"""X5 scoped adapter to byte-frozen K2.0 math, with position-only KIT-21 input.

Grand Challenge has seven observed segments. The other points are a disclosed
neutral model convention and remain masked from the K objective. This adapter
adds no actors to the frozen global development registry or qualifications.
"""
from pathlib import Path
import numpy as np
from .s9_load_access import ROOT,OUT,read,asset,verify,write
from .s7_formats import decode,SEGMENTS,Y_TO_Z
from .core.handoff_contract import CANONICAL_BODIES
from .core.actor_projection import Projector
from .core.k2_fixed_actor import FixedCapability,FixedActorSolver
from .core.s7_metrics import canonical_native

NAMES=('pelvis','spine1','spine2','neck','head','right_shoulder','right_elbow','right_wrist','left_shoulder','left_elbow','left_wrist','right_hip','right_knee','right_ankle','right_foot','right_toe','left_hip','left_knee','left_ankle','left_foot','left_toe')
OBSERVED=('Pelvis','LThigh','LShank','LFoot','RThigh','RShank','RFoot')


def degrade_and_fit(model,time,q,names,output,source_valid=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    protocol=asset(ROOT/'config/evalkit_osim_alignment_v1/s6_projection_v3_3.json')
    if protocol['sha256']!='e129d32379d7ac7125536037ed17307db45eeeae7fcfc4644041337428d7c3a6':raise ValueError('frozen_K2_protocol_changed')
    freeze=read(model['freeze']);freeze.update(variant='subtalar_locked',frozen=True)
    model=dict(model,freeze=write(output/'runtime_freeze.json',freeze))
    projector=Projector(model['freeze'],dict(model_contract=model['model_contract'],solver=dict(orientation_lever_m=.1,position_RMS_target_m=.02,observable_rotation_RMS_target_deg=5.)))
    q=q[:,[names.index(n) for n in projector.fk.names]]
    head=np.tile(np.eye(3),(len(time),1,1));frames=canonical_native(projector,q,head)[0]
    points=np.zeros((len(time),21,3));valid=np.zeros((len(time),21),bool)
    for j,b in enumerate(CANONICAL_BODIES):
        name=SEGMENTS[b]
        if name not in NAMES:continue
        i=NAMES.index(name);points[:,i]=frames[:,j,:3,3];valid[:,i]=b in OBSERVED
    pelvis=frames[:,0,:3,3];thorax=frames[:,1,:3,3]
    for name,a in [('spine1',1/3),('spine2',2/3),('neck',1.)]:points[:,NAMES.index(name)]=pelvis+a*(thorax-pelvis)
    for s in ('left','right'):
        ankle=points[:,NAMES.index(s+'_ankle')]
        for suffix,dist in [('foot',.15),('toe',.2)]:points[:,NAMES.index(s+'_'+suffix)]=ankle+np.array([dist,0,0])
    if source_valid is not None:valid&=np.asarray(source_valid)[:,None]
    native=output/'motion.npz';np.savez_compressed(native,joints=points@Y_TO_Z.T,joint_names=np.array(NAMES),fps=1/np.median(np.diff(time)),times=time,position_valid=valid)
    D,meta=decode('motionlcm',[asset(native)])
    assert not D['rotation_valid'].any()
    protected=(model['freeze'],model['model_contract'],read(model['freeze'])['model'],read(model['freeze'])['mapping'],read(model['freeze'])['attachment'],protocol)
    cap=FixedCapability('grand_challenge/collection_'+model['competition']+'_layout_1','C',model['freeze'],model['model_contract'],protocol,'X5_scoped_not_global_K_qualification',protected,('trial',),'current_D_geometry_v2')
    solver=FixedActorSolver(cap,'motionlcm');parts=[]
    for i in range(len(time)):parts.append(solver.step(['trial'],{k:v[i:i+1] for k,v in D.items()}))
    solver.close();out={k:np.concatenate([p[k] for p in parts]) for k in parts[0]};out['time']=time;out['coordinate_names']=np.array(solver.projector.fk.names)
    np.savez_compressed(output/'D_canonical.npz',**D);np.savez_compressed(output/'F_K.npz',**out)
    return out
