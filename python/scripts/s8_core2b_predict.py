"""All formal rows, four frozen outputs, identical official/diagnostic metrics."""
import argparse
import time
import numpy as np
from motiogen.evalkit.alignment.s8_core2b_access import *
from motiogen.evalkit.alignment.core.s8_core2b_frozen import predict,validate_manifest
from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
from motiogen.evalkit.alignment.core.s8_core2a_metrics import score,events
from motiogen.evalkit.alignment.core.s8_core2a_math import residual_metrics,wrench_components,runs


def directional(w,mask,t,bw):
    if not mask.any():return None
    f,cop,_=wrench_components(w);y=f[mask,:,1];total=y.sum(1);good=total>1e-10
    weights=y.sum(0)
    copmask=mask[:,None]&(f[:,:,1]>.05*bw)&np.isfinite(cop).all(2)
    return dict(left_ratio=float(weights[0]/weights.sum()) if weights.sum()>1e-10 else None,
        vertical_peak_bw=float(total.max()/bw),ml_shear_bw=float(f[mask,:,2].sum(1).mean()/bw),
        left_cop_z_m=float(cop[:,0,2][copmask[:,0]].mean()) if copmask[:,0].any() else None,
        right_cop_z_m=float(cop[:,1,2][copmask[:,1]].mean()) if copmask[:,1].any() else None,
        frames=int(mask.sum()),meaning='same eligible windows; STS peaks censored, no full-rising peak claim')


def run(row):
    dest=OUT/row['subject']/row['motion'];native=read(dest/'native.json');resultpath=dest/'prediction.json'
    if resultpath.exists():return read(resultpath)
    verify(native['arrays']);start=time.monotonic()
    with np.load(native['arrays']['path'],allow_pickle=False) as f:z={k:f[k] for k in f.files}
    inputs={k:z[k] for k in ('time','COM','joint_points','foot_subtree','polygons','optical_contact','optical_valid')}
    inputs.update(required=z['required_lp10'],joint_moments=z['joint_moments_lp10'],evaluation_support=z['eligible'])
    outputs,diagnostics=predict(inputs,native['mass'],native['height']);mask=z['eligible'];gold=z['gold_lp10'];t=z['time'];bw=native['mass']*9.80665
    family={'walking':'walk','walkingTS':'walk','DJ':'jump','squats':'squat','squatsAsym':'squat'}.get(row['condition'],'censored_chair')
    ev=events(z['optical_contact'],mask,z['quiet'],family) if family!='censored_chair' else []
    subsets={'all':mask,'positive_demand':mask&(z['required_lp10'][:,1]>0),'single':mask&((z['contact_code']==1).sum(1)==1),'double':mask&((z['contact_code']==1).sum(1)==2)}
    results={};constraints={}
    for name,w in outputs.items():
        constraints[name]=audit(w,z['polygons'],z['optical_contact'],mask)
        results[name]={s:dict(score=score(w,gold,t,m,native['mass'],native['height'],ev),balance=residual_metrics(z['required_lp10'],w,m,native['mass'],native['height'])) for s,m in subsets.items()}
        results[name]['directional']=directional(w,mask,t,bw)
    conflict=mask[:,None]&(z['required_lp10'][:,1,None]<=0)&(gold[:,:,1]>.05*bw)
    arrays=dest/'predictions.npz';np.savez_compressed(arrays,**outputs)
    result=dict(actor_id=row['actor_id'],motion=row['motion'],condition=row['condition'],variant=row['variant'],
        eligible_frames=int(mask.sum()),configurations=results,constraints=constraints,solver_diagnostics=diagnostics,
        conflict_foot_frames=int(conflict.sum()),conflict_time_frames=int(conflict.any(1).sum()),
        conflict_intervals=[dict(start=float(t[lo]),end=float(t[hi-1]),frames=int(hi-lo)) for lo,hi in runs(conflict.any(1))],
        complete_events=sum(e['complete'] for e in ev),event_rows=ev,gold_directional=directional(gold,mask,t,bw),arrays=asset(arrays),native=asset(dest/'native.json'),elapsed_seconds=time.monotonic()-start,**FLAGS)
    write(resultpath,result);print(row['subject'],row['motion'],'pred',int(mask.sum()),round(result['elapsed_seconds'],2),flush=True);return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--subject',type=int,required=True);a=p.parse_args();require_subject(a.subject)
    validate_manifest(ROOT/'config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json')
    for row in read(OUT/'registration.json')['records']:
        if row['subject']=='subject'+str(a.subject):run(row)
