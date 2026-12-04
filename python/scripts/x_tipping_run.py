"""New native dynamics on pinned Dev windows; no source fitting or tuning."""
import argparse
import time
import traceback
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.signal import resample_poly
from fractions import Fraction
from x_tipping_access import *
from x_tipping_injection import CASES, inject, signed_distance, residuals
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_propagation import legal_derivatives, shoe_geometry, resample
from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays, key
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit

CONFIGS=[('minimum_joint_moment_temporal',.0001),('legacy',0.)]
BODY=['pelvis','femur_l','tibia_l','talus_l','calcn_l','toes_l','femur_r','tibia_r','talus_r','calcn_r','toes_r','torso','humerus_l','ulna_l','hand_l','humerus_r','ulna_r','hand_r']

def demand_grid(t,values,valid,breaks,grid):
    """Prevent compressed high-rate demand folding into the 250 Hz grid."""
    rate=1/np.median(np.diff(t))
    if rate<=250.00001:return resample(t,values,valid,breaks,grid)
    from motiogen.evalkit.alignment.core.s8_core1_math import runs
    ratio=Fraction(250/rate).limit_denominator(1000);out=np.full((len(grid),)+values.shape[1:],np.nan)
    bounds=np.unique(np.r_[0,np.flatnonzero(breaks),len(t)])
    for lo,hi in zip(bounds[:-1],bounds[1:]):
        for a,b in runs(valid[lo:hi]):
            a+=lo;b+=lo
            if b-a<3:continue
            v=resample_poly(values[a:b],ratio.numerator,ratio.denominator,axis=0,window=('kaiser',5.),padtype='reflect')
            tt=t[a]+np.arange(len(v))*.004
            part=resample(tt,v,np.ones(len(v),bool),np.zeros(len(v),bool),grid)
            keep=(grid>=t[a])&(grid<=t[b-1])&np.isfinite(part).reshape(len(grid),-1).all(1);out[keep]=part[keep]
    return out

def native(engine,q,t,valid,breaks):
    d,dd,edges=legal_derivatives(q,t,valid,breaks);n=len(t);j=len(engine.joints)
    z={k:np.full((n,)+shape,np.nan) for k,shape in dict(required=(6,),joint_moments=(j,3),joint_points=(j,3),COM=(3,),origin=(len(engine.body_names),3),rotation=(len(engine.body_names),3,3)).items()}
    failures=[];identity=0.
    ids=np.flatnonzero(valid&np.isfinite(dd).all(1))
    for i in ids:
        try:
            a=engine.demand(q[i],d[i],dd[i],t[i],check_id=bool(i in (ids[0],ids[len(ids)//2],ids[-1])))
            for k in z:z[k][i]=a[k]
            identity=max(identity,a['native_balance_identity_error'])
        except Exception as exc:failures.append(dict(frame=int(i),reason=str(exc)))
    return z,edges,failures,identity

def run(index):
    reg=read(OUT/'registration.json');route=reg['routes'][index];actor=route['actor_id'];require_actor(actor)
    dest=OUT/'final_runs'/route['window_id']/route['label'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():raise RuntimeError('immutable_completed_route')
    model=next(m for m in reg['models'] if m['actor_id']==actor);verify(model['model']);verify(reg['contract'])
    fk=TargetFK(model['model'],read(reg['contract']));engine=NativeDemand(model['model']['path'],model['names'])
    source=arrays(actor,route['q']);prior=arrays(actor,route['prior_arrays']);verify(route['native_demand'])
    sel=(source['time']>=route['bounds_s'][0]-1e-8)&(source['time']<=route['bounds_s'][1]+1e-8)
    q=source['q'][sel];t=source['time'][sel];breaks=source['source_break'][sel].copy();breaks[0]=True
    valid=source['observed'][sel]&np.isfinite(q).all(1)
    # q is already a frozen legal projection; never clip it on read.
    ii=[fk.index[n] for n in fk.free]
    if np.any((q[:,ii]<fk.lo-1e-10)|(q[:,ii]>fk.hi+1e-10)):raise ValueError('source_XML_domain')
    local=next(a['local_vertices_calcn'] for a in read(V1/'rigid_shoe_attachments.json')['actors'] if a['actor_id']==actor);local={k:np.array(v) for k,v in local.items()}
    attachment=read(model['attachment'])['parameters'];neck=np.array(attachment['thorax_to_neck'])[:3,3];head=np.array(attachment['neck_to_head'])[:3,3]
    fi=[engine.bi[n] for n in ('calcn_l','toes_l','calcn_r','toes_r')];bi=[engine.bi[n] for n in BODY];ti=engine.bi['torso']
    base=None;receipts=[];started=time.monotonic()
    for name,kind,amplitude in CASES:
        outfile=dest/(name+'.npz');receipt=dest/(name+'.json')
        if outfile.exists() or receipt.exists():raise RuntimeError('no_overwrite_case')
        qnew,diag=inject(fk,q,kind,amplitude)
        if np.any((qnew[:,ii]<fk.lo-1e-10)|(qnew[:,ii]>fk.hi+1e-10)):raise ValueError('injected_XML_domain')
        for n,c in fk.contract['coordinates'].items():
            if c['locked'] and not np.all(qnew[:,fk.index[n]]==c['default_value']):raise ValueError('locked_coordinate_changed')
        factor=amplitude if kind=='compression' else 1.;tn=t[0]+(t-t[0])/factor
        z,edge,failures,identity=native(engine,qnew,tn,valid,breaks)
        pol,active,clear=shoe_geometry(z['origin'][:,fi],z['rotation'][:,fi],local)
        if base is None:base=dict(pol=pol.copy(),origin=z['origin'].copy(),rotation=z['rotation'].copy(),COM=z['COM'].copy())
        tilt=np.full(len(qnew),diag['actual_deg'])
        if kind.startswith('ankle'):
            forward=base['rotation'][:,engine.bi['pelvis'],:,0]*[1,0,1];forward/=np.linalg.norm(forward,axis=1)[:,None]
            axis=np.cross(np.broadcast_to([0.,1,0],forward.shape),forward) if kind=='ankle_forward' else forward
            lean=np.cross(axis,np.broadcast_to([0.,1,0],axis.shape));pivot=(base['origin'][:,fi[0]]+base['origin'][:,fi[2]])/2
            v0=base['COM']-pivot;v=z['COM']-pivot
            tilt=(np.arctan2(np.sum(v*lean,axis=1),v[:,1])-np.arctan2(np.sum(v0*lean,axis=1),v0[:,1]))*180/np.pi
            diag['proxy_tilt_deg']=diag['actual_deg'];diag['actual_deg']=float(np.nanmedian(tilt));diag['actual_deg_min']=float(np.nanmin(tilt));diag['actual_deg_max']=float(np.nanmax(tilt));diag['target_reached']=bool(np.nanmin(tilt)>=amplitude-.5)
        drift=np.linalg.norm(z['origin'][:,fi]-base['origin'][:,fi],axis=-1).max(1)
        geometry=np.linalg.norm(pol-base['pol'],axis=-1).max((1,2));geometry[geometry<=1e-9]=0.
        R,P=fk.forward(qnew[:,ii]);fkerr=max(float(np.nanmax(abs(P[b]-z['origin'][:,engine.bi[b]]))) for b in BODY)
        step=.004;grid=tn[0]+np.arange(int(np.floor((tn[-1]-tn[0])/step+1e-8))+1)*step
        phase=t[0]+(grid-t[0])*factor
        # Preserve the cached source observation mask at both interpolation neighbours.
        ptime=prior['time'];ix=np.searchsorted(ptime,phase);left=np.clip(ix-1,0,len(ptime)-1);right=np.clip(ix,0,len(ptime)-1)
        pmask=prior['common_kinematic_support']&prior['source_eligible']
        support=pmask[left]&pmask[right]&(phase>=ptime[0]-1e-8)&(phase<=ptime[-1]+1e-8)
        nv=valid&np.isfinite(z['required']).all(1)&~edge
        g={k:(demand_grid if k in ('required','joint_moments') else resample)(tn,z[k],nv,breaks,grid) for k in ('required','joint_moments','joint_points','COM')}
        g['polygons']=resample(tn,pol,nv,breaks,grid);g['optical_contact']=g['polygons'][:,:,:,1].min(2)<=.02
        g['optical_valid']=np.isfinite(g['polygons']).all((1,2,3));eligible=support&g['optical_valid']&np.isfinite(g['required']).all(1)
        # A break is an explicit hole on the grid, including adjacent valid samples.
        for b in np.flatnonzero(breaks)[1:]:eligible[np.abs(grid-tn[b])<=step]=False
        raw=g['required'].copy();g['required'],filter_edge=lowpass(raw,eligible,10.)
        g['joint_moments']=lowpass(g['joint_moments'],eligible,10.)[0]
        g.update(time=grid,foot_subtree=engine.foot_subtree,evaluation_support=eligible)
        predictions,solver=predict_arrays(g,*ANTHRO[actor],configurations=CONFIGS)
        outside=np.full(len(grid),np.nan)
        for i in np.flatnonzero(eligible&g['optical_contact'].any(1)):
            pts=g['polygons'][i,g['optical_contact'][i]][:,:,[0,2]].reshape(-1,2)
            outside[i]=signed_distance(pts,g['COM'][i,[0,2]])
        skeleton=z['origin'][:,bi].copy()
        neckp=z['origin'][:,ti]+np.einsum('nij,j->ni',z['rotation'][:,ti],neck)
        hr=z['rotation'][:,ti]@base['rotation'][:,ti].transpose(0,2,1)@source['target_transforms'][sel,2,:3,:3]
        headp=neckp+np.einsum('nij,j->ni',hr,head)
        skeleton=np.concatenate((skeleton,neckp[:,None],headp[:,None]),axis=1)
        output=dict(q=qnew,native_time=tn,time=grid,phase_time=phase,native_required=z['required'],required_raw=raw,required_lp10=g['required'],COM=g['COM'],polygons=g['polygons'],active=g['optical_contact'],eligible=eligible,filter_edge=filter_edge,
            tilt=resample(tn,tilt,nv,breaks,grid),geometry=resample(tn,geometry,nv,breaks,grid),foot_drift=resample(tn,drift,nv,breaks,grid),outside=outside,
            skeleton=resample(tn,skeleton,nv,breaks,grid))
        audits={}
        for label,config in zip(('J','L'),CONFIGS):
            w=predictions[key(*config)];output[label+'_wrench']=w
            audits[label]=audit(w,g['polygons'],g['optical_contact'],eligible)
            for k,v in residuals(g['required'],w,g['COM'],*ANTHRO[actor]).items():output[label+'_'+k]=v
        np.savez_compressed(outfile,**output)
        result=dict(route=index,actor=actor,window=route['window_id'],label=route['label'],family=route['family'],case=name,kind=kind,amplitude=amplitude,geometry=diag,
            native_frames=len(q),native_failed=failures,native_identity_max=identity,native_fk_max_m=fkerr,foot_drift_max_m=float(np.nanmax(drift)),sole_vertex_drift_max_m=float(np.nanmax(np.linalg.norm(pol-base['pol'],axis=-1))),
            eligible_frames=int(eligible.sum()),single=int(np.sum(eligible&(g['optical_contact'].sum(1)==1))),double=int(np.sum(eligible&(g['optical_contact'].sum(1)==2))),
            outside_frames=int(np.sum(eligible&(outside>0))),constraints=audits,solver=solver,arrays=asset(outfile),seconds_since_route_start=time.monotonic()-started)
        write(receipt,result);receipts.append(asset(receipt));print(index,name,result['eligible_frames'],'tilt',diag['actual_deg'],'elapsed',round(time.monotonic()-started,1),flush=True)
    write(dest/'complete.json',dict(route=route,cases=receipts,seconds=time.monotonic()-started,S6_calls=0,K2_calls=0))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args()
    run(a.index)
