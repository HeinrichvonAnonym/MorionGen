"""Native measured-load closure on immutable trajectories and source segments."""
import argparse
import time
import xml.etree.ElementTree as ET
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import (ROOT, OUT, FLAGS, read, write, verify, asset, require_actor, install_guard)
from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
from motiogen.evalkit.alignment.core.s8_core1_math import (runs, antialias_native, matched, derivatives, closure_statistics)

BRANCHES={'raw_native_sample':None,'unfiltered_antialias':None,'lp6':6.,'lp10':10.,'lp15':15.}


def storage(path,t,values,names):
    with path.open('x') as f:
        f.write(path.stem+'\nversion=1\nnRows='+str(len(t))+'\nnColumns='+str(len(names)+1)+'\ninDegrees=no\nendheader\n')
        f.write('time\t'+'\t'.join(names)+'\n')
        np.savetxt(f,np.column_stack((t,values)),delimiter='\t',fmt='%.17g')


def export_segments(dest,t,q,w,valid,names):
    refs=[]
    for k,(lo,hi) in enumerate(runs(valid)):
        directory=dest/('segment_%04d'%k);directory.mkdir(parents=True,exist_ok=True)
        motion=directory/'R_K.mot';forces=directory/'X_gold.sto'
        storage(motion,t[lo:hi],q[lo:hi],names)
        columns=[];values=[]
        for j,s in enumerate(('left','right')):
            columns.extend([s+'_force_v'+a for a in 'xyz']+[s+'_point_p'+a for a in 'xyz']+[s+'_torque_'+a for a in 'xyz'])
            values.extend([w[lo:hi,j,:3],np.zeros((hi-lo,3)),w[lo:hi,j,3:]])
        storage(forces,t[lo:hi],np.concatenate(values,axis=1),columns)
        xml=ET.Element('OpenSimDocument',Version='40500');loads=ET.SubElement(xml,'ExternalLoads',name='X_gold_world_origin')
        objects=ET.SubElement(loads,'objects')
        for side,name in (('l','left'),('r','right')):
            f=ET.SubElement(objects,'ExternalForce',name='measured_'+side)
            for key,value in dict(applied_to_body='calcn_'+side,force_expressed_in_body='ground',point_expressed_in_body='ground',
                force_identifier=name+'_force_v',point_identifier=name+'_point_p',torque_identifier=name+'_torque_').items():ET.SubElement(f,key).text=value
        ET.SubElement(loads,'groups');ET.SubElement(loads,'datafile').text='X_gold.sto'
        ET.ElementTree(xml).write(directory/'ExternalLoads.xml',encoding='utf-8',xml_declaration=True)
        refs.append(dict(first_frame=int(lo),end_frame_exclusive=int(hi),coordinates=asset(motion),external_loads=asset(directory/'ExternalLoads.xml'),wrenches=asset(forces),
            wrench_reference='fixed world origin, NOT measured COP',runtime='equivalent native PrescribedForce; same SI wrench at identical timestamps'))
    return refs


def run_record(row,model,engine,fk,initialization_seconds=0.):
    sid=require_actor(row['actor_id']);dest=OUT/('han__'+sid)/'closure'/row['motion_id'];path=dest/'result.json'
    if path.exists():return read(path)
    if dest.exists() and any(dest.iterdir()):
        dest.rename(dest.with_name('_incomplete_'+row['motion_id']+'_'+str(time.time_ns())))
    dest.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    verify(row['states']);verify(row['arrays'])
    with np.load(row['states']['path'],allow_pickle=False) as z:q=z['q'].copy();t=z['time'].copy()
    with np.load(row['arrays']['path'],allow_pickle=False) as z:
        native=z['native_foot_wrench'].copy();eligible=z['eligible'].copy();source_t=z['time'].copy()
    np.testing.assert_array_equal(t,source_t)
    aa,aa_valid=antialias_native(native,eligible)
    free_indices=[fk.index[k] for k in fk.free]
    outcomes={};saved={};common=np.ones(len(t),bool)
    for name,cutoff in BRANCHES.items():
        branch_start=time.monotonic();w0=native[::8] if name=='raw_native_sample' else aa
        qfree,w,support=matched(q[:,free_indices],w0,aa_valid,cutoff)
        qfull=fk.full_coordinates(qfree);finite=np.isfinite(qfull).all(1)
        qd,qdd=derivatives(qfull,t,finite)
        force=np.full((len(t),3),np.nan);torque=np.full_like(force,np.nan);generalized=np.full((len(t),6),np.nan)
        status=np.zeros(len(t),np.uint8);errors=[]
        domain=np.ones(len(t),bool)
        for i,n in enumerate(fk.names):
            low,high=fk.contract['coordinates'][n]['range'];domain&=(qfull[:,i]>=low-1e-10)&(qfull[:,i]<=high+1e-10)
        status[support&~domain]=2
        for i in np.flatnonzero(support&domain):
            try:
                g,force[i],torque[i]=engine.solve(qfull[i],qd[i],qdd[i],w[i],t[i]);generalized[i]=g[engine.root_indices]
                if not np.isfinite(force[i]).all() or not np.isfinite(torque[i]).all():raise ValueError('nonfinite_native_ID')
                status[i]=1
            except Exception as exc:
                force[i]=np.nan;torque[i]=np.nan;status[i]=3
                if len(errors)<20:errors.append(dict(frame=int(i),error=type(exc).__name__+': '+str(exc)))
        valid=status==1;common&=valid
        branch=dest/name;branch.mkdir(exist_ok=True)
        arraypath=branch/'closure.npz'
        np.savez_compressed(arraypath,time=t,q=qfull,qd=qd,qdd=qdd,wrench_world_origin=w,
            linear_residual_N=force,angular_residual_Nm=torque,generalized_root=generalized,status=status,
            source_eligible=eligible,antialias_context_valid=aa_valid,comparison_support=support)
        exports=export_segments(branch,t,qfull,w,valid,fk.names)
        outcomes[name]=dict(arrays=asset(arraypath),valid_frames=int(valid.sum()),comparison_support_frames=int(support.sum()),
            domain_overshoot_frames=int(np.sum(status==2)),native_failure_frames=int(np.sum(status==3)),errors=errors,exports=exports,
            own_support_metrics=closure_statistics(force,torque,valid,model['target_mass_kg'],model['height_m']),
            elapsed_seconds=time.monotonic()-branch_start)
        saved[name]=(force,torque,valid)
    for name,(force,torque,valid) in saved.items():
        outcomes[name]['paired_metrics']=closure_statistics(force,torque,common,model['target_mass_kg'],model['height_m'])
    commonpath=dest/'paired_support.npz';np.savez_compressed(commonpath,time=t,paired_support=common)
    result=dict(schema='s8-core1-closure-v1',actor_id=row['actor_id'],motion_id=row['motion_id'],family=row['family'],action=row['action'],
        source=row['source'],states=row['states'],source_audit=row['arrays'],model=model['model'],source_frames=len(t),
        source_eligible_frames=int(eligible.sum()),paired_frames=int(common.sum()),paired_support=asset(commonpath),branches=outcomes,
        elapsed_seconds=time.monotonic()-started,initialization_seconds=initialization_seconds,
        force_application='Native OpenSim PrescribedForce, ground-expressed F/M at fixed world origin on each calcn; all internal ForceSet components disabled',
        generalized_mapping='inverse transpose of native six-root pelvis spatial-velocity Jacobian at pelvis origin',
        status_codes={'0':'not_scored_context_or_unknown','1':'native_ID_computed','2':'filtered_coordinate_domain_overshoot','3':'native_numerical_failure'},**FLAGS)
    write(path,result);return result


def main(actor,motions=None):
    sid=require_actor(actor);denied=install_guard();start=time.monotonic()
    model=next(read(x) for x in read(OUT/'model_registry.json')['actors'] if read(x)['actor_id']==actor)
    cfg=read(ROOT/'config/evalkit_osim_alignment_v1/s8_prep_han_protocol_v1.json');fk=TargetFK(model['model'],read(cfg['model_contract']))
    engine=NativeClosure(model['model']['path'],model['coordinate_names']);init=time.monotonic()-start
    records=[read(r) for r in read(OUT/('han__'+sid)/'source_audit/index.json')['records']]
    if motions is None:
        selected=read(OUT/'closure_execution_plan.json')['selected_motions'];motions=[r['motion_id'] for r in records if r['motion_id'] in selected]
    for name in motions:
        row=next(r for r in records if r['motion_id']==name)
        result=run_record(row,model,engine,fk,init)
        print(actor,name,result['paired_frames'],round(result['elapsed_seconds'],3),flush=True)
    if denied:raise PermissionError('unexpected_sealed_attempt')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);p.add_argument('--motions',nargs='+');a=p.parse_args();main(a.actor,a.motions)
