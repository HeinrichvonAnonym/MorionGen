"""Fresh native demand on analytic rigid cases, on full kinematic support."""
import argparse
import time
import numpy as np
from x_tipping_v2_inputs import *
from x_tipping_v2_geometry import CASES,inject,segments,signed_distance,residuals
from x_tipping_run import demand_grid,native,BODY,CONFIGS
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_propagation import shoe_geometry,resample
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays,key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit

def matched_predict(g,segment_id,actor):
    outputs={key(*c):np.full((len(g['time']),2,6),np.nan) for c in CONFIGS};edge=np.zeros(len(g['time']),bool);diagnostics=[]
    for sid in sorted(set(segment_id)-{-1}):
        ids=np.flatnonzero(segment_id==sid)
        part={k:(v if k=='foot_subtree' else v[ids]) for k,v in g.items()}
        part['required'],edge[ids]=lowpass(part['required'],part['evaluation_support'],10.)
        part['joint_moments']=lowpass(part['joint_moments'],part['evaluation_support'],10.)[0]
        g['required'][ids]=part['required'];g['joint_moments'][ids]=part['joint_moments']
        prediction,diag=predict_arrays(part,*ANTHRO[actor],configurations=CONFIGS)
        for k in outputs:outputs[k][ids]=prediction[k]
        diagnostics.append(diag)
    return outputs,edge,diagnostics

def run(index):
    reg=read(OUT/'registration.json');protocol=read(OUT/'protocol.json');r,m,fk,s,local=source_route(reg,index);actor=r['actor_id']
    for ref in read(OUT/'implementation_v1.json')['code']:verify(ref)
    dest=OUT/'runs'/r['window_id']/r['label'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():raise RuntimeError('immutable_complete_route')
    engine=NativeDemand(m['model']['path'],m['names']);q=s['q'];t=s['time'];valid=s['valid'];br=s['source_break']
    fi=[engine.bi[n] for n in ('calcn_l','toes_l','calcn_r','toes_r')];bi=[engine.bi[n] for n in BODY];ti=engine.bi['torso'];pi=engine.bi['pelvis']
    attachment=read(m['attachment'])['parameters'];neck=np.array(attachment['thorax_to_neck'])[:3,3];head=np.array(attachment['neck_to_head'])[:3,3]
    records=[];base=None;started=time.monotonic()
    for name,kind,d in CASES:
        path=dest/(name+'.npz');receipt=dest/(name+'.json')
        if path.exists() or receipt.exists():raise RuntimeError('immutable_case')
        qnew,diag,geo=inject(fk,q,t,valid,br,local,kind,d,alignment=protocol['alignment'])
        if diag['XML_excess']>1e-10 or not diag['target_reached'] or diag['internal_change_max']!=0:raise ValueError('rigid_injection_gate')
        factor=d if kind=='compression' else 1.;tn=t[0]+(t-t[0])/factor
        z,derivative_edge,failures,identity=native(engine,qnew,tn,valid,br)
        pol,active,_=shoe_geometry(z['origin'][:,fi],z['rotation'][:,fi],local)
        if base is None:base={k:z[k].copy() for k in ('origin','rotation','COM')};base['pol']=pol.copy()
        analyticR,analyticP=fk.forward(qnew[:,[fk.index[n] for n in fk.free]])
        fkerr=max(float(np.nanmax(abs(analyticP[b]-z['origin'][:,engine.bi[b]]))) for b in BODY)
        rigiderr=max(float(np.nanmax(abs(z['origin'][:,engine.bi[b]]-(z['origin'][:,pi]+np.einsum('nij,nj->ni',geo['delta'],base['origin'][:,engine.bi[b]]-base['origin'][:,pi]))))) for b in engine.body_names)
        grid=tn[0]+np.arange(int(np.floor((tn[-1]-tn[0])/.004+1e-8))+1)*.004;phase=t[0]+(grid-t[0])*factor
        nv=valid&np.isfinite(z['required']).all(1)&np.isfinite(z['joint_moments']).all((1,2))
        g={k:(demand_grid if k in ('required','joint_moments') else resample)(tn,z[k],nv,br,grid) for k in ('required','joint_moments','joint_points','COM')}
        polygons=resample(tn,pol,nv,br,grid);g['polygons']=polygons;g['optical_contact']=polygons[:,:,:,1].min(2)<=.02;g['optical_valid']=np.isfinite(polygons).all((1,2,3))
        support=g['optical_valid']&np.isfinite(g['required']).all(1)&np.isfinite(g['joint_moments']).all((1,2));sid=np.full(len(grid),-1,int)
        for j,(a,b) in enumerate(segments(nv,br)):sid[(grid>=tn[a]-1e-10)&(grid<=tn[b-1]+1e-10)]=j
        support&=sid>=0;raw=g['required'].copy();g.update(time=grid,foot_subtree=engine.foot_subtree,evaluation_support=support)
        prediction,filter_edge,solver=matched_predict(g,sid,actor)
        outside=np.full(len(grid),np.nan)
        for i in np.flatnonzero(support&g['optical_contact'].any(1)):
            pts=polygons[i,g['optical_contact'][i]][:,:,[0,2]].reshape(-1,2);outside[i]=signed_distance(pts,g['COM'][i,[0,2]])
        skeleton=z['origin'][:,bi].copy();neckp=z['origin'][:,ti]+np.einsum('nij,j->ni',z['rotation'][:,ti],neck)
        hr=z['rotation'][:,ti]@base['rotation'][:,ti].transpose(0,2,1)@s['target_transforms'][:,2,:3,:3];headp=neckp+np.einsum('nij,j->ni',hr,head)
        skeleton=np.concatenate((skeleton,neckp[:,None],headp[:,None]),axis=1)
        minimum=pol[:,:,:,1].min(2);contact=minimum<=.02
        # Geometric judge: absolute clearance/penetration plus matched-phase contact-edge displacement.
        # A rigid edge can move along the ground; disclose it rather than calling geometry blind.
        clean_min=base['pol'][:,:,:,1].min((1,2));inj_min=pol[:,:,:,1].min((1,2))
        contact_indices=np.argmin(pol[:,:,:,1].reshape(len(pol),-1),axis=1)
        contact_points=pol.reshape(len(pol),-1,3)[np.arange(len(pol)),contact_indices]
        base_points=base['pol'].reshape(len(pol),-1,3)[np.arange(len(pol)),contact_indices]
        slip=np.linalg.norm((contact_points-base_points)[:,[0,2]],axis=1)
        hover=np.maximum(0.,inj_min-.02);penetration=np.maximum(0.,-.025-inj_min)
        geometry=np.maximum.reduce((hover,penetration,slip))
        output=dict(q=qnew,native_time=tn,time=grid,phase_time=phase,native_required=z['required'],required_raw=raw,required_lp10=g['required'],COM=g['COM'],polygons=polygons,active=g['optical_contact'],eligible=support,segment_id=sid,filter_edge=filter_edge,native_derivative_edge=derivative_edge,
            outside=outside,tilt=np.full(len(grid),diag['actual_deg']),geometry=resample(tn,geometry,nv,br,grid),slip=resample(tn,slip,nv,br,grid),minimum=resample(tn,minimum,nv,br,grid),
            foot_drift=resample(tn,np.linalg.norm(pol-base['pol'],axis=-1).max((1,2)),nv,br,grid),skeleton=resample(tn,skeleton,nv,br,grid),ground_shift=resample(tn,geo['shift'],nv,br,grid))
        audits={}
        for label,c in zip(('J','L'),CONFIGS):
            w=prediction[key(*c)];output[label+'_wrench']=w;audits[label]=audit(w,polygons,g['optical_contact'],support)
            output.update({label+'_'+k:v for k,v in residuals(g['required'],w,g['COM'],*ANTHRO[actor]).items()})
        np.savez_compressed(path,**output)
        result=dict(route=index,actor=actor,window=r['window_id'],label=r['label'],family=r['family'],case=name,kind=kind,amplitude=d,geometry=diag,native_frames=len(q),grid_frames=len(grid),eligible_frames=int(support.sum()),coverage=float(support.mean()),native_failed=failures,native_identity_max=identity,native_fk_max_m=fkerr,native_all22_rigid_error_m=rigiderr,
            native_derivative_edge_frames=int(derivative_edge.sum()),filter_edge_frames=int(filter_edge.sum()),min_sole_match_max_m=float(np.nanmax(abs(clean_min-inj_min))),hover_frames=int(np.sum(inj_min>.02)),penetration_frames=int(np.sum(inj_min<-.025)),single=int(np.sum(support&(g['optical_contact'].sum(1)==1))),double=int(np.sum(support&(g['optical_contact'].sum(1)==2))),flight=int(np.sum(support&~g['optical_contact'].any(1))),outside_frames=int(np.sum(support&(outside>0))),constraints=audits,solver=solver,arrays=asset(path),seconds_since_route_start=time.monotonic()-started)
        write(receipt,result);records.append(asset(receipt));print(index,name,'coverage',round(support.mean(),5),'elapsed',round(time.monotonic()-started,1),flush=True)
    write(dest/'complete.json',dict(route=r,cases=records,seconds=time.monotonic()-started,S6_calls=0,K2_calls=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args();run(a.index)
