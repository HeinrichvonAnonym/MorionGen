"""Source-paired native demand, conservative observation gate and matched loads."""
import argparse
import time
import xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.s8_core2b_source import table,clock
from motiogen.evalkit.alignment.s8_core2b_observation import optical,force_wrench,chair_window,tristate,anti_alias
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_math import differentiate,interpolate_segments,lowpass,residual_metrics,runs,wrench_components
from motiogen.evalkit.alignment.core.s8_core2a_predict import polygon_distance


def calibration(row):
    names,v,_=table(Path(row['sources']['ik']['path']).read_bytes());t=v[:,0]
    q={n:v[:,i] for i,n in enumerate(names)};y=q['pelvis_ty'];speed=np.gradient(y,t)
    quiet=(y>=np.percentile(y,95)-.05)&(abs(speed)<.05)&(abs(q['knee_angle_l'])<30)&(abs(q['knee_angle_r'])<30)
    o,foot,pelvis=optical(Path(row['sources']['trc']['path']))
    mask=np.interp(o['times'],t,quiet.astype(float),left=0,right=0)==1
    mask&=np.isfinite(foot).all((1,2,3))&np.isfinite(pelvis).all(1)
    if mask.sum()<5:raise ValueError('standing_optical_template_unobserved')
    return dict(marker_standing_y=np.median(foot[mask,:,:,1],axis=0).tolist(),pelvis_standing_y=float(np.median(pelvis[mask,1])),native_pelvis_ty=float(np.median(y[quiet])),frames=int(mask.sum()),source=row['sources']['trc'],ik=row['sources']['ik'],no_force_inputs=True)


def run(row,model,engine,tpl):
    dest=OUT/row['subject']/row['motion'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'native.json').exists():return read(dest/'native.json')
    start=time.monotonic();src=row['sources']
    for ref in src.values():verify(ref)
    names,v,header=table(Path(src['ik']['path']).read_bytes());tn=v[:,0];q=v[:,1:].copy()
    types=np.array([int(c.getMotionType()) for c in engine.coords]);q[:,types==1]*=np.pi/180
    limits=np.array([[c.getRangeMin(),c.getRangeMax()] for c in engine.coords]);valid=np.isfinite(q).all(1)&((q>=limits[:,0]-1e-10)&(q<=limits[:,1]+1e-10)).all(1)
    d,dd,edge=differentiate(q,tn,valid);n=len(tn)
    data={k:np.full((n,)+shape,np.nan) for k,shape in dict(required=(6,),joint_moments=(len(engine.joints),3),joint_points=(len(engine.joints),3),COM=(3,),generalized=(len(engine.coords),)).items()}
    model_foot=np.full((n,2,3,3),np.nan);markers=[[engine.model.getMarkerSet().get(x) for x in ns] for ns in (('L_calc','L_toe','L_5meta'),('r_calc','r_toe','r_5meta'))]
    failures=[];checks=[]
    ids=np.flatnonzero(valid&np.isfinite(dd).all(1));checkset=set(ids[[0,len(ids)//2,-1]]) if len(ids) else set()
    for i in ids:
        try:
            r=engine.demand(q[i],d[i],dd[i],tn[i],check_id=i in checkset)
            for k in data:data[k][i]=r[k]
            for f in range(2):
                for j,m in enumerate(markers[f]):model_foot[i,f,j]=engine.vec3(m.getLocationInGround(engine.state))
            if i in checkset:checks.append(r['native_balance_identity_error'])
        except Exception as exc:
            if len(failures)<10:failures.append(dict(frame=int(i),reason=str(exc)))
    tf,w,forceinfo=force_wrench(Path(src['force']['path']),src['loads']['path']);o,foot,pelvis=optical(Path(src['trc']['path']))
    begin=max(tn[0],tf[0],o['times'][0]);end=min(tn[-1],tf[-1],o['times'][-1]);t=np.arange(np.ceil(begin*250-1e-8),np.floor(end*250+1e-8)+1)/250
    validn=valid&np.isfinite(data['required']).all(1)
    z={k:interpolate_segments(tn,a,validn,t) for k,a in data.items()}
    poly=interpolate_segments(o['times'],foot,np.isfinite(foot).all((1,2,3)),t);py=interpolate_segments(o['times'],pelvis,np.isfinite(pelvis).all(1),t)
    clear=(poly[:,:,:,1]-np.array(tpl['marker_standing_y'])).min(2)
    optical_valid=np.isfinite(poly).all((1,2,3))
    area=np.cross(poly[:,:,1]-poly[:,:,0],poly[:,:,2]-poly[:,:,0])[:,:,1];optical_valid&=(abs(area)>1e-8).all(1)
    gold0=interpolate_segments(tf,w,np.isfinite(w).all((1,2)),t)
    code=tristate(gold0,clear,optical_valid)
    knee=interpolate_segments(tn,v[:,[names.index('knee_angle_l'),names.index('knee_angle_r')]],np.ones(n,bool),t)
    issts=row['condition'].startswith('STS');chair=np.ones(len(t),bool)
    if issts:chair=chair_window(py[:,1],tpl['pelvis_standing_y'],knee,gold0[:,:,1],model['mass_kg']*9.80665)
    eligible=(code>=0).all(1)&chair&np.isfinite(z['required']).all(1)
    aa,aaedge=anti_alias(tf,w,t,eligible);eligible&=np.isfinite(aa).all((1,2))
    for k in ('required','joint_moments'):
        z[k+'_lp10'],fedge=lowpass(z[k],eligible,10.)
    gold10,_=lowpass(aa,eligible,10.)
    z.update(time=t,polygons=poly,optical_contact=clear<=.02,optical_valid=optical_valid,eligible=eligible,
        foot_subtree=engine.foot_subtree,gold_raw=aa,gold_lp10=gold10,gold_native_sample=gold0,contact_code=code,chair_observed=chair,
        clearance=clear,antialias_edges=aaedge,filter_edges=fedge,source_time=tn,source_q=q,source_q_valid=valid,
        source_required=data['required'],source_joint_moments=data['joint_moments'],source_generalized=data['generalized'],
        force_time=tf,force_native_wrench=w,source_derivative_edges=edge,source_foot_points=foot,source_optical_time=o['times'])
    speed=interpolate_segments(tn,d[:,[names.index('pelvis_ty')-1]],validn,t)[:,0]
    pelvisheight=interpolate_segments(tn,q[:,[names.index('pelvis_ty')-1]],validn,t)[:,0]
    quiet=(abs(knee)<30).all(1)&(abs(speed)<.05)&(pelvisheight>=tpl['native_pelvis_ty']-.05)&eligible
    z['quiet']=quiet
    modelpoly=interpolate_segments(tn,model_foot,validn,t)
    f,cop,free=wrench_components(gold0);copvalid=eligible[:,None]&(f[:,:,1]>.05*model['mass_kg']*9.80665)
    cop_audit={}
    for label,p in [('optical',poly),('model_marker',modelpoly)]:
        dist=[polygon_distance(p[i,j][:,[0,2]],cop[i,j,[0,2]]) for i,j in zip(*np.nonzero(copvalid))]
        cop_audit[label]=dict(foot_frames=len(dist),outside_frames=int(np.sum(np.array(dist)>1e-9)),max_m=max(dist,default=None),meaning='unexpanded three-marker proxy; no mask or force correction')
    unloaded=[]
    for k in range(2):
        mask=optical_valid&(clear[:,k]>.02)&np.isfinite(gold0[:,k]).all(1)
        unloaded.append(dict(foot=k,frames=int(mask.sum()),mean_wrench=gold0[mask,k].mean(0).tolist() if mask.any() else None,max_abs_N=float(abs(gold0[mask,k,:3]).max()) if mask.any() else None,raw_plate_baseline_identifiable=False,reason='publisher thresholded per-foot output; not raw individual-plate electronics'))
    path=dest/'native.npz'
    if path.exists():path.rename(dest/('incomplete_native_'+str(time.time_ns())+'.npz'))
    np.savez_compressed(path,**z)
    result=dict(actor_id=row['actor_id'],motion=row['motion'],condition=row['condition'],variant=row['variant'],mass=model['mass_kg'],height=model['height_m'],
        source_frames=n,source_optical_frames=len(foot),grid_frames=len(t),eligible_frames=int(eligible.sum()),
        unknown_foot_frames=int((code<0).sum()),unmeasured_chair_support_frames=int((~chair).sum()),derivative_edge_frames=int(edge.sum()),
        filter_edge_frames=int((fedge&eligible).sum()),short_segments=[int(hi-lo) for lo,hi in runs(eligible) if hi-lo<3],
        code_counts={str(k):int((code==k).sum()) for k in (-1,0,1)},support_counts={str(k):int((eligible&((code==1).sum(1)==k)).sum()) for k in (0,1,2)},
        clocks={'ik':clock(tn),'optical':clock(o['times']),'force':clock(tf)},force_audit=forceinfo,cop_audit=cop_audit,unloaded_channels=unloaded,
        quiet_frames=int(quiet.sum()),quiet_vertical_BW=float(gold0[quiet,:,1].sum(1).mean()/(model['mass_kg']*9.80665)) if quiet.any() else None,
        model_domain_failure_frames=int((~valid).sum()),native_failure_frames=int((valid&~validn).sum()),failures=failures,
        native_ID_balance_identity_max=max(checks,default=None),native_ID_checks=len(checks),
        branches={name:residual_metrics(z['required'] if name=='unfiltered' else z['required_lp10'],aa if name=='unfiltered' else gold10,eligible,model['mass_kg'],model['height_m']) for name in ('unfiltered','lp10')},
        arrays=asset(path),elapsed_seconds=time.monotonic()-start,**FLAGS)
    write(dest/'native.json',result);return result


def main(subject,motions):
    require_subject(subject);reg=read(OUT/'registration.json');sid='subject'+str(subject);model=next(m for m in reg['models'] if m['actor_id']=='opencap/'+sid)
    rows=[r for r in reg['records'] if r['subject']==sid];cal=next(r for r in rows if r['motion']=='squats1');tpl=calibration(cal)
    dest=OUT/sid;dest.mkdir(exist_ok=True);write(dest/'optical_template.json',tpl)
    names,v,_=table(Path(cal['sources']['ik']['path']).read_bytes());engine=NativeDemand(model['model']['path'],names[1:])
    if any(engine.o.Actuator.safeDownCast(engine.model.getForceSet().get(i)) is None for i in range(engine.model.getForceSet().getSize()-2)):raise ValueError('non_actuator_internal_force_requires_explicit_policy')
    eig=np.linalg.eigvalsh(engine.inertia);audit=dict(source=model,model_mass=float(engine.mass.sum()),mass_difference_kg=float(engine.mass.sum()-model['mass_kg']),gravity=engine.vec3(engine.model.getGravity()).tolist(),min_inertia_eigenvalue=float(eig.min()),inertia_triangle_violation=float(np.max(eig[:,2]-eig[:,:2].sum(1))),positive_inertias=bool((eig>0).all()),coordinate_motion_types=[int(c.getMotionType()) for c in engine.coords],disabled_internal_actuators=engine.disabled,topology_mutations=0)
    write(dest/'model_audit.json',audit)
    for row in rows:
        if motions and row['motion'] not in motions:continue
        r=run(row,model,engine,tpl);print(sid,row['motion'],r['eligible_frames'],r['native_failure_frames'],round(r['elapsed_seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',type=int,required=True);p.add_argument('--motions',nargs='*');a=p.parse_args();main(a.subject,a.motions)
