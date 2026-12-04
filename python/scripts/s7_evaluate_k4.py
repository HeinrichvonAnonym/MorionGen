"""Read-only Arm A evaluation. No K4 initializer, selector or fitter is imported."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.core._io import read,asset,write_new
from motiogen.evalkit.alignment.core.target_kinematics import NativeTarget
from motiogen.evalkit.alignment.core.continuity_projection_v3_3 import source_events
from motiogen.evalkit.alignment.core.s7_metrics import error_arrays,summarize,dynamics
from motiogen.evalkit.alignment.core.subtalar_dynamics import NativeDynamicsProbe
from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES,FLAGS
from motiogen.evalkit.alignment.s7_formats import arrays,decode,resample_observations,SEGMENTS

ROOT=Path(__file__).resolve().parents[2];CFG=ROOT/'config/evalkit_osim_alignment_v1'


def native_coordinates(model,archived_degrees):
    """K4 write_coordinates declares inDegrees=yes; translations stay metres."""
    q=np.asarray(archived_degrees,float).copy()
    rotational=np.array([c.getMotionType()==1 for c in model.cs])
    q[:,rotational]=np.deg2rad(q[:,rotational])
    return q


def main():
    cfg=read(asset(CFG/'s7_k2_fixed_actor_v1.json'));out=Path(cfg['output_root']);panel=read(asset(CFG/'s7_development_panel_v1.json'));rows=[]
    for w in panel['windows']:
        if not w['k4_window_key']:continue
        actor=next(a for a in panel['actors'] if a['actor_id']==w['actor_id']);assert w['role']=='validation'
        A=arrays(w['source']);K=arrays(w['reference_k']);proxy=read(actor['foot_proxy'])
        for method,old in w['k4_routes'].items():
            route=w['window_id']+'_'+method;dest=out/'evaluations'/'A_verified'/route;dest.mkdir(parents=True,exist_ok=True)
            if any(dest.iterdir()):raise FileExistsError('Existing historical audit output: '+str(dest))
            fit=arrays(old['fit']);head=arrays(old['head']);hm=read(old['head_model']);D,meta=decode(method,old['inputs']);t=fit['times']
            if not np.array_equal(t,head['times']):raise ValueError('Frozen K4 head/body clock mismatch')
            labels=fit['labels'].tolist();model=NativeTarget(old['model'],labels);body_names=list(model.bodies)
            q=native_coordinates(model,fit['coords'])
            N=model.evaluate(q,body_names)
            aliases={side+'_'+name:joint+'_'+s for side,s in [('left','l'),('right','r')] for name,joint in
                [('hip','hip'),('knee','walker_knee'),('ankle','ankle'),('foot','mtp'),('shoulder','acromial'),('elbow','elbow'),('wrist','radius_hand')]}
            archived=[]
            for name in fit['body_names']:
                frame=model.model.getJointSet().get(aliases[str(name)]).getChildFrame()
                body=body_names.index(frame.findBaseFrame().getName());p=frame.findTransformInBaseFrame().p();offset=np.array([p.get(i) for i in range(3)])
                archived.append(N[:,body,:3,3]+N[:,body,:3,:3]@offset)
            archived=np.stack(archived,axis=1)
            body_error=float(abs(archived-fit['body_positions']).max())
            if body_error>1e-10:raise ValueError('Archived body FK mismatch after declared degrees-to-radians conversion: '+str(body_error))
            path=dest/'native_roundtrip.osim';model.model.printToXML(str(path));copy=NativeTarget(asset(path),labels).evaluate(q,body_names)
            ep=float(abs(N[...,:3,3]-copy[...,:3,3]).max());er=float(abs(N[...,:3,:3]-copy[...,:3,:3]).max())
            if max(ep,er)>1e-10:raise ValueError('Historical model native export/readback failure')
            T=np.tile(np.eye(4),(len(t),15,1,1));bodies={'Pelvis':'pelvis','Thorax':'torso'}
            for s,label in [('l','L'),('r','R')]:
                bodies.update({label+k:b+'_'+s for k,b in [('UpperArm','humerus'),('Forearm','radius'),('Hand','hand'),('Thigh','femur'),('Shank','tibia'),('Foot','calcn')]})
            for j,body in enumerate(CANONICAL_BODIES):
                if body in bodies:T[:,j]=N[:,body_names.index(bodies[body])]
                node=SEGMENTS[body]
                if node in fit['names'].tolist():T[:,j,:3,3]=fit['positions'][:,fit['names'].tolist().index(node)]
            # Historical pelvis_c and the head chain's cervical_base are the
            # declared tracking origins corresponding to native Hips/Spine3.
            xml=ET.parse(old['model']['path']);pelvis=xml.getroot().find('.//Marker[@name="pelvis_c"]')
            root_available=pelvis is not None
            if root_available:
                offset=np.fromstring(pelvis.findtext('location'),sep=' ')
                T[:,0,:3,3]=N[:,body_names.index('pelvis'),:3,3]+N[:,body_names.index('pelvis'),:3,:3]@offset
            T[:,1,:3,3]=head['positions'][:,0];T[:,2,:3,3]=head['positions'][:,-1]
            basis=meta['canonical_basis'] if meta['rig'] is not None else np.eye(3)
            gauges=hm.get('source_frame_bases',[np.eye(3).tolist()]*len(head['names']))
            T[:,1,:3,:3]=head['world_rotations'][:,0]@np.array(gauges[0]).T@basis
            T[:,2,:3,:3]=head['world_rotations'][:,-1]@np.array(gauges[-1]).T@basis
            data=resample_observations(D,t);events=source_events(data)
            ledger=dict(time=t,q=q,coordinate_names=np.array(labels),source_break=events['source_break'],observed=events['observed'])
            force=None
            try:force=dynamics(NativeDynamicsProbe(old['model'],labels),ledger,dest/'native_clock_ID.npz')
            except Exception as e:force=dict(status='unavailable',reason=type(e).__name__+': '+str(e),force_eligible=False)
            lo=max(t[0],D['time'][0]);hi=min(t[-1],D['time'][-1]);inside=(A['time']>=lo-1e-10)&(A['time']<=hi+1e-10);u=A['time'][inside]
            # Interpolate archived output for evaluation only. Segment labels
            # come exclusively from D, never from archived output jumps/errors.
            right=np.clip(np.searchsorted(t,u),0,len(t)-1);left=np.maximum(right-1,0);span=t[right]-t[left]
            a=np.divide(u-t[left],span,out=np.zeros_like(u),where=span>0)
            result=T[left].copy();result[...,:3,3]=(1-a[:,None,None])*T[left,:,:3,3]+a[:,None,None]*T[right,:,:3,3]
            ra=T[left,:,:3,:3];rb=T[right,:,:3,:3];rot=Rotation.from_matrix((ra.transpose(0,1,3,2)@rb).reshape(-1,3,3)).as_rotvec().reshape(len(u),15,3)
            result[...,:3,:3]=ra@Rotation.from_rotvec((rot*a[:,None,None]).reshape(-1,3)).as_matrix().reshape(len(u),15,3,3)
            input_eval=resample_observations(D,u);observed=input_eval['position_valid'].any(1)|input_eval['rotation_valid'].any(1)
            qref=K['q'][inside];names=K['coordinate_names'].tolist();deep=np.any([abs(qref[:,names.index('knee_angle_'+s)]-np.deg2rad(140))<=1e-8 for s in ('l','r')],axis=0)
            masks=dict(all=np.ones(len(u),bool),knee_below_140=~deep,knee_at_140=deep)
            for s in ('l','r'):masks['standing_'+s]=(qref[:,names.index('knee_angle_'+s)]<=np.deg2rad(15))&(abs(qref[:,names.index('hip_flexion_'+s)])<=np.deg2rad(15))
            metrics={};payload={}
            for label,frames in [('R_A',A['frames'][inside]),('R_K',K['target_transforms'][inside])]:
                valid=A['position_valid'][inside].copy()
                if not root_available:valid[:,0]=False
                reference=dict(frames=frames,position_valid=valid,rotation_valid=A['rotation_valid'][inside])
                errors=error_arrays(result,reference,input_eval['rotation_valid'],observed,proxy)
                metrics[label]={scope:summarize(errors,mask) for scope,mask in masks.items()};payload.update({label+'__'+k:v for k,v in errors.items()})
            np.savez_compressed(dest/'paired_errors.npz',time=u,**payload,**masks)
            rows.append(write_new(dest/'result.json',dict(route=route,window_id=w['window_id'],actor_id=w['actor_id'],arm='A',method=method,
                metrics=metrics,paired_errors=asset(dest/'paired_errors.npz'),frozen_K4=old,frames=len(t),evaluation_frames=len(u),
                native_export_position_max_m=ep,native_export_matrix_max=er,native_clock_dynamics=force,
                archived_body_FK_max_m=body_error,archived_rotation_units='degrees; converted only coordinate motion type 1 to native radians',
                solver_not_rerun=True,historical_different_domain_budget_and_candidates=True,same_D_input_hashes_verified=True,
                thorax_origin='archived cervical_base corresponding to declared source Spine3',pelvis_origin='archived model pelvis_c tracking marker' if root_available else 'unavailable; no registered equivalent root anchor in historical position-only model; n=0, not hip-midpoint substitution',
                interpretation='historical end-to-end comparator; not a same-budget or same-domain ablation',**FLAGS)))
            print(route,'A archived evaluation',flush=True)
    write_new(out/'historical_A_evaluation_verified.json',dict(routes=len(rows),windows=18,records=rows,rerun_K4_fits=0))


if __name__=='__main__':main()
