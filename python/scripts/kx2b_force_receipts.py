"""Recover JSON metadata from already computed X3 arrays; no source/FK replay."""
import math
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import asset
from motiogen.evalkit.alignment.kx2b_runtime import FLAGS
from motiogen.evalkit.alignment.s8_core1_source import baseline_summary
from motiogen.evalkit.alignment.core.s8_core1_math import G, describe, runs, derivatives


def finite_receipt(value):
    """JSON null denotes unavailable evidence; preserve its exact field path."""
    missing=[]
    def visit(x,path):
        if isinstance(x,dict):return {k:visit(v,path+[k]) for k,v in x.items()}
        if isinstance(x,(list,tuple)):return [visit(v,path+[i]) for i,v in enumerate(x)]
        if isinstance(x,float) and not math.isfinite(x):
            missing.append(dict(path=path,kind='nan' if math.isnan(x) else 'positive_infinity' if x>0 else 'negative_infinity'))
            return None
        return x
    result=visit(value,[])
    result['nonfinite_metadata']=missing
    return result


def from_cached_arrays(row,model,path):
    """The frozen audit's final reductions, using its immutable saved arrays.

    No decoder, contact assignment, model geometry or projection is executed.
    Equations and endpoint selections match s8_core1_audit.audit_record.
    """
    ref=asset(path)
    with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    n=len(z['time']);mass=model['target_mass_kg'];bw=mass*G
    quiet=z['quiet'];hold=z['static_hold'];qvalid=z['q_valid']
    total=z['force_N'].sum(1).reshape(n,8,3).mean(1)
    corr=[None,None];impulse=[]
    if row['states']:
        velocity,acc=derivatives(z['COM_m'],z['time'],qvalid)
        np.testing.assert_array_equal(velocity,z['COM_velocity_m_s'])
        for k,axis in enumerate((0,2)):
            m=z['complete_cell']&qvalid&np.isfinite(acc).all(1)
            if row['family']!='static' and m.sum()>=3 and np.std(total[m,axis])>1e-10 and np.std(acc[m,axis])>1e-10:
                corr[k]=float(np.corrcoef(mass*acc[m,axis],total[m,axis])[0,1])
        for lo,hi in runs(qvalid):
            rests=[(max(a,lo),min(b,hi)) for a,b in runs(quiet) if min(b,hi)-max(a,lo)>=250]
            if len(rests)<2:continue
            a=(rests[0][0]+rests[0][1]-1)//2;b=(rests[-1][0]+rests[-1][1]-1)//2
            complete=bool(z['complete_cell'][a:b+1].all())
            entry=dict(start_frame=int(a),end_frame=int(b),complete_observation=complete)
            if complete:
                force=z['native_foot_wrench'][a*8:b*8+1,:,:3].sum(1);force[:,1]-=bw
                J=np.trapezoid(force,z['native_time'][a*8:b*8+1],axis=0);P=mass*(velocity[b]-velocity[a])
                entry.update(impulse_Ns=J.tolist(),momentum_change_kgms=P.tolist(),difference_Ns=(J-P).tolist(),vertical_difference_bw_s=float((J-P)[1]/bw))
            else:entry['reason']='unknown_or_unmeasured_support_inside_event'
            impulse.append(entry)
    dirty=int((~z['finite_native']).sum());conflicts=int(z['hard_conflict'].sum());issues=[]
    if dirty:issues.append('nonfinite_native_sensor')
    if conflicts:issues.append('optical_force_hard_conflict')
    if z['shared_board'].any():issues.append('two_feet_same_board')
    if z['nonfoot_possible'].any():issues.append('unmeasured_nonfoot_support_possible')
    if (~z['complete_cell']).any():issues.append('partial_observability_or_transition')
    if not row['states']:issues.append('no_frozen_R_K')
    bucket=1 if dirty or conflicts else 2 if (~z['complete_cell']).any() or not row['states'] else 3
    def cop(values):
        v=values[np.isfinite(values)]
        return dict(distance_m=describe(v),outside=int(np.sum(v>1e-10)),outside_fraction=float(np.mean(v>1e-10)) if len(v) else None)
    result=dict(**row,status='audited',arrays=ref,frames=n,native_frames=len(z['native_time']),
        eligible_optical_frames=int(z['eligible'].sum()),complete_optical_frames=int(z['complete_cell'].sum()),
        complete_native_frames=int(np.all(z['native_contact_code']>0,axis=1).sum()),original_frame_count_preserved=True,
        primary_bucket=bucket,bucket_flags=[bucket,3,4] if bucket in (1,2) else [3,4],issues=issues,
        code_counts={str(k):int(np.sum(z['native_contact_code']==k)) for k in (0,1,2)},
        shared_board_frames=int(z['shared_board'].sum()),hard_conflict_frames=conflicts,nonfinite_sensor_samples=dirty,
        baseline=baseline_summary(z,z),static_total_Fz_bw=describe(total[hold,1]/bw),static_original_indices=np.flatnonzero(hold).tolist(),
        total_wrench_observable_frames=int(z['total_observable'].sum()),optical_COP=cop(z['optical_COP_outside_m']),model_COP=cop(z['model_COP_outside_m']),
        horizontal_COM_force_correlation=corr,impulse_events=impulse,elapsed_seconds=None,
        gate_status=dict(units_clock_wrench='passed_structural_checks',baseline_DC='descriptive_not_mass_calibration',COP='descriptive_geometry_limit',
            impulse='computed' if any(x['complete_observation'] for x in impulse) else 'insufficient_complete_quasistatic_endpoints',contact='partial' if not z['eligible'].all() else 'complete'),**FLAGS)
    return finite_receipt(result)
