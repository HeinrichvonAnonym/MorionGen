"""Immutable legal-trajectory demand and v2 source closure, per actor."""
import argparse
import time
import numpy as np
from motiogen.evalkit.alignment.s8_core2a_access import *
from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
from motiogen.evalkit.alignment.core.s8_core2a_math import differentiate,antialias,lowpass,residual_metrics,runs
from motiogen.evalkit.alignment.s8_core2a_source import prediction_geometry

BRANCHES={'raw':None,'lp6':6.,'lp10':10.,'lp15':15.}


def run(row,model,engine):
    actor=row['actor_id'];sid=require_actor(actor);dest=OUT/('han__'+sid)/'native'/row['motion_id'];dest.mkdir(parents=True,exist_ok=True)
    if (dest/'result.json').exists():return read(dest/'result.json')
    start=time.monotonic();verify(row['arrays'])
    with np.load(row['arrays']['path'],allow_pickle=False) as z:
        t=z['time'];valid=z['q_valid'];eligible=z['eligible']&~np.full(len(t),row['nonflat']);foot=z['foot_points']
        native=z['native_foot_wrench'];gold_codes=z['contact_code'];old_conflict=z['hard_conflict']
    tpl=read(X3/('han__'+sid)/'source_audit/optical_template.json');geo=prediction_geometry(foot,tpl)
    n=len(t);required=np.full((n,6),np.nan);jm=np.full((n,len(engine.joints),3),np.nan)
    jp=jm.copy();gen=np.full((n,len(engine.coords)),np.nan);com=np.full((n,3),np.nan)
    footnames=['calcn_l','toes_l','calcn_r','toes_r'];fi=[engine.bi[k] for k in footnames]
    bone_o=np.full((n,4,3),np.nan);bone_R=np.full((n,4,3,3),np.nan);failures=[];checks=[];domain=0
    edge=np.zeros(n,bool)
    if row['states']:
        verify(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:q=z['q'];np.testing.assert_array_equal(t,z['time'])
        d,dd,edge=differentiate(q,t,valid)
        for i in np.flatnonzero(valid&np.isfinite(dd).all(1)):
            try:
                r=engine.demand(q[i],d[i],dd[i],t[i],check_id=i in (0,n//2,n-1))
                required[i]=r['required'];jm[i]=r['joint_moments'];jp[i]=r['joint_points'];gen[i]=r['generalized'];com[i]=r['COM']
                bone_o[i]=r['origin'][fi];bone_R[i]=r['rotation'][fi];checks.append(r['native_balance_identity_error'])
            except Exception as exc:
                domain+=int('coordinate_domain' in str(exc))
                if len(failures)<20:failures.append(dict(frame=int(i),reason=type(exc).__name__+': '+str(exc)))
    usable=eligible&np.isfinite(required).all(1);aa,aa_edge=antialias(native,usable)
    branches={};arrays=dict(time=t,required=required,joint_moments=jm,joint_points=jp,generalized=gen,COM=com,
        foot_subtree=engine.foot_subtree,foot_origin=bone_o,foot_rotation=bone_R,polygons=geo['polygons'],
        optical_contact=geo['active'],optical_valid=geo['valid'],optical_clearance=geo['clearance'],
        eligible=usable,source_eligible=eligible,gold_tristate=gold_codes,derivative_edges=edge,
        antialias_edges=aa_edge,source_q_valid=valid,gold_native_sample=native[::8])
    for name,cutoff in BRANCHES.items():
        req,guard=lowpass(required,usable,cutoff);gold,_=lowpass(aa,usable,cutoff)
        arrays['required_'+name]=req;arrays['gold_'+name]=gold;arrays['filter_edges_'+name]=guard
        branches[name]=residual_metrics(req,gold,usable,model['target_mass_kg'],ANTHRO[actor][1])
    arraypath=dest/'demand.npz';np.savez_compressed(arraypath,**arrays)
    result=dict(actor_id=actor,motion_id=row['motion_id'],family=row['family'],action=row['action'],original_group=row['original_group'],
        source_frames=n,source_eligible=int(eligible.sum()),scored_frames=int(usable.sum()),
        optical_prediction_frames=int(np.sum(usable&geo['valid'])),segments=[dict(start=int(a),end=int(b),frames=int(b-a)) for a,b in runs(usable)],
        prop=row['nonflat'],old_hard_conflicts=int(old_conflict.sum()),new_hard_conflicts=0 if row['nonflat'] else int(old_conflict.sum()),
        prop_reclassified_frames=int(old_conflict.sum()) if row['action']=='step' else 0,
        domain_overshoot_frames=domain,native_failure_frames=int(np.sum(valid&~np.isfinite(required).all(1))) if row['states'] else 0,
        failure_examples=failures,native_balance_identity_error_max=max(checks,default=0.),branches=branches,
        arrays=asset(arraypath),inputs=[row['arrays']]+([row['states']] if row['states'] else []),model=model['model'],
        joint_names=[j.getName() for j in engine.joints],elapsed_seconds=time.monotonic()-start,**FLAGS)
    write(dest/'result.json',result);return result


def main(actor,motions):
    require_actor(actor);install_guard();reg=read(OUT/'registration.json');m=next(m for m in reg['models'] if m['actor_id']==actor)
    details=read(m['receipt']);engine=NativeDemand(m['model']['path'],details['coordinate_names'])
    for r in reg['records']:
        if r['actor_id']!=actor or motions and r['motion_id'] not in motions:continue
        result=run(r,m,engine);print(r['motion_id'],result['scored_frames'],round(result['elapsed_seconds'],3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--motions',nargs='*');a=p.parse_args();main(a.actor,a.motions)
