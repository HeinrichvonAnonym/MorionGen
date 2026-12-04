"""Full 253-source audit; independent contact provenance precedes closure."""
import argparse
import time
import warnings
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import (OUT, ACTORS, FLAGS, asset, read, write, verify, require_actor, install_guard)
from motiogen.evalkit.alignment.s8_core1_c3d import decode
from motiogen.evalkit.alignment.s8_core1_source import (template_from_optics,association,quiet_optics,baseline_summary,polygon_distance)
from motiogen.evalkit.alignment.s8_core1_models import mesh_vertices
from motiogen.evalkit.alignment.core.s8_core1_native import NativeClosure
from motiogen.evalkit.alignment.core.s8_core1_math import G, describe, runs, derivatives


def template(actor,rows,dest):
    path=dest/'optical_template.json'
    if path.exists():return read(path)
    candidates=sorted([r for r in rows if r['action'] in ('static','idling')],key=lambda r:(r['action']!='static',r['motion_id']))
    failures=[]
    for row in candidates:
        try:
            verify(row['source']);t=template_from_optics(row['source']['path'])
            t.update(actor_id=actor,source=row['source'],earlier_candidates=failures)
            write(path,t);return t
        except ValueError as e:failures.append(dict(motion_id=row['motion_id'],reason=str(e)))
    t=dict(actor_id=actor,feet={},status='no_certified_optical_template',earlier_candidates=failures)
    write(path,t);return t


def audit_record(row,model,engine,meshes,tpl,dest):
    started=time.monotonic();verify(row['source']);d=decode(row['source']['path'])
    e=association(d,tpl,row['action']);n=len(d['time']);mass=model['target_mass_kg'];bw=mass*G
    quiet=quiet_optics(d['points']);total=d['force_N'].sum(1).reshape(n,8,3).mean(1)
    total_observable=(e['full_containment'].any(2)|e['optical_air']).all(1)&~e['nonfoot_possible']&~e['hard_conflict']
    total_observable&=~np.any(e['active_board']&~e['possible_overlap'].any(1),axis=1)
    total_observable&=e['finite_native'].reshape(n,8,5).all((1,2))
    hold=quiet&total_observable
    baseline=baseline_summary(d,e)
    com=np.full((n,3),np.nan);model_cop=np.full((n,2),np.nan);optical_cop=np.full((n,2),np.nan)
    qvalid=np.zeros(n,bool);com_velocity=np.full_like(com,np.nan);impulse=[];corr=[None,None]
    if row['states']:
        verify(row['states'])
        with np.load(row['states']['path'],allow_pickle=False) as z:
            q=z['q'].copy();source_break=z['source_break'].copy();observed=z['observed'].copy()
            np.testing.assert_array_equal(d['time'],z['time'])
            if z['coordinate_names'].tolist()!=model['coordinate_names']:raise ValueError('coordinate_order')
        if n!=row['expected_frames']:raise ValueError('reference_frame_extent')
        qvalid=observed&np.isfinite(q).all(1);qvalid[source_break]=False
        for i in np.flatnonzero(qvalid):
            com[i],T=engine.geometry(q[i])
            for f,s in enumerate(('l','r')):
                p=int(e['assignment'][i,f])
                if e['contact_code'][i,f]!=2 or d['force_N'][i*8,p,1]<=.05*bw:continue
                cop=d['cop_m'][i*8,p,[0,2]]
                optical_cop[i,f]=polygon_distance(e['foot_points'][i,f][:,[0,2]],cop)
                verts=np.concatenate([meshes[part+'_'+s]@T[part+'_'+s][0].T+T[part+'_'+s][1] for part in ('calcn','toes')])
                model_cop[i,f]=polygon_distance(verts[:,[0,2]],cop)
        com_velocity,acc=derivatives(com,d['time'],qvalid)
        for k,axis in enumerate((0,2)):
            m=e['complete_cell']&qvalid&np.isfinite(acc).all(1)
            if row['family']!='static' and m.sum()>=3 and np.std(total[m,axis])>1e-10 and np.std(acc[m,axis])>1e-10:
                corr[k]=float(np.corrcoef(mass*acc[m,axis],total[m,axis])[0,1])
        for lo,hi in runs(qvalid):
            rests=[(max(a,lo),min(b,hi)) for a,b in runs(quiet) if min(b,hi)-max(a,lo)>=250]
            if len(rests)<2:continue
            a=(rests[0][0]+rests[0][1]-1)//2;b=(rests[-1][0]+rests[-1][1]-1)//2
            complete=bool(e['complete_cell'][a:b+1].all())
            entry=dict(start_frame=int(a),end_frame=int(b),complete_observation=complete)
            if complete:
                force=e['native_foot_wrench'][a*8:b*8+1,:,:3].sum(1)
                force[:,1]-=bw
                J=np.trapezoid(force,d['native_time'][a*8:b*8+1],axis=0);P=mass*(com_velocity[b]-com_velocity[a])
                entry.update(impulse_Ns=J.tolist(),momentum_change_kgms=P.tolist(),difference_Ns=(J-P).tolist(),
                             vertical_difference_bw_s=float((J-P)[1]/bw))
            else:entry['reason']='unknown_or_unmeasured_support_inside_event'
            impulse.append(entry)
    else:
        # Source-only COP diagnostics remain valid even without a frozen R_K.
        for i in range(n):
            for f in range(2):
                p=int(e['assignment'][i,f])
                if e['contact_code'][i,f]==2 and d['force_N'][i*8,p,1]>.05*bw:
                    optical_cop[i,f]=polygon_distance(e['foot_points'][i,f][:,[0,2]],d['cop_m'][i*8,p,[0,2]])
    eligible=e['complete_cell']&qvalid
    arrays=dest/(row['motion_id']+'.npz')
    if arrays.exists():
        incomplete=dest/'incomplete_runs';incomplete.mkdir(exist_ok=True)
        arrays.rename(incomplete/(row['motion_id']+'_'+str(time.time_ns())+'.npz'))
    np.savez_compressed(arrays,**d,**e,quiet=quiet,total_observable=total_observable,static_hold=hold,
        q_valid=qvalid,eligible=eligible,COM_m=com,COM_velocity_m_s=com_velocity,
        model_COP_outside_m=model_cop,optical_COP_outside_m=optical_cop)
    finite=e['finite_native'];dirty=int((~finite).sum());conflicts=int(e['hard_conflict'].sum())
    issues=[]
    if dirty:issues.append('nonfinite_native_sensor')
    if conflicts:issues.append('optical_force_hard_conflict')
    if e['shared_board'].any():issues.append('two_feet_same_board')
    if e['nonfoot_possible'].any():issues.append('unmeasured_nonfoot_support_possible')
    if (~e['complete_cell']).any():issues.append('partial_observability_or_transition')
    if not row['states']:issues.append('no_frozen_R_K')
    bucket=1 if dirty or conflicts else 2 if (~e['complete_cell']).any() or not row['states'] else 3
    def cop_summary(values):
        v=values[np.isfinite(values)]
        return dict(distance_m=describe(v),outside=int(np.sum(v>1e-10)),outside_fraction=float(np.mean(v>1e-10)) if len(v) else None)
    result=dict(**row,status='audited',arrays=asset(arrays),frames=n,native_frames=len(d['native_time']),
        eligible_optical_frames=int(eligible.sum()),complete_optical_frames=int(e['complete_cell'].sum()),
        complete_native_frames=int(np.all(e['native_contact_code']>0,axis=1).sum()),
        original_frame_count_preserved=True,primary_bucket=bucket,bucket_flags=[bucket,3,4] if bucket in (1,2) else [3,4],issues=issues,
        code_counts={str(k):int(np.sum(e['native_contact_code']==k)) for k in (0,1,2)},
        shared_board_frames=int(e['shared_board'].sum()),hard_conflict_frames=conflicts,nonfinite_sensor_samples=dirty,
        baseline=baseline,static_total_Fz_bw=describe(total[hold,1]/bw),static_original_indices=np.flatnonzero(hold).tolist(),
        total_wrench_observable_frames=int(total_observable.sum()),optical_COP=cop_summary(optical_cop),model_COP=cop_summary(model_cop),
        horizontal_COM_force_correlation=corr,impulse_events=impulse,elapsed_seconds=time.monotonic()-started,
        gate_status=dict(units_clock_wrench='passed_structural_checks',baseline_DC='descriptive_not_mass_calibration',
            COP='descriptive_geometry_limit',impulse='computed' if any(x['complete_observation'] for x in impulse) else 'insufficient_complete_quasistatic_endpoints',
            contact='partial' if not eligible.all() else 'complete'),**FLAGS)
    return result


def main(actor):
    sid=require_actor(actor);denied=install_guard();reg=read(OUT/'registration.json')
    rows=[r for r in reg['records'] if r['actor_id']==actor];dest=OUT/('han__'+sid)/'source_audit';dest.mkdir(parents=True,exist_ok=True)
    model=next(read(x) for x in read(OUT/'model_registry.json')['actors'] if read(x)['actor_id']==actor)
    engine=NativeClosure(model['model']['path'],model['coordinate_names']);meshes=mesh_vertices(model['model']['path'])
    tpl=template(actor,rows,dest);refs=[]
    for row in rows:
        path=dest/(row['motion_id']+'.json')
        if path.exists():
            v=read(path)
            if v['source']!=row['source']:raise ValueError('resume_source_changed')
            if v.get('arrays'):verify(v['arrays'])
            refs.append(asset(path));continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                v=audit_record(row,model,engine,meshes,tpl,dest)
        except Exception as exc:
            import traceback
            v=dict(**row,status='source_audit_failure',error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc(),
                primary_bucket=1,issues=['engineering_or_source_failure_unresolved'],eligible_optical_frames=0,**FLAGS)
            write(dest/'failures'/(row['motion_id']+'_'+str(time.time_ns())+'.json'),v)
            raise  # Never disguise an implementation failure as dirty source data.
        refs.append(write(path,v));print(actor,row['motion_id'],v['status'],v.get('eligible_optical_frames'),v.get('error',''),flush=True)
    write(dest/'index.json',dict(actor_id=actor,records=refs,source_records=len(rows),sealed_denials=denied,**FLAGS))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actor',required=True);args=p.parse_args();main(args.actor)
