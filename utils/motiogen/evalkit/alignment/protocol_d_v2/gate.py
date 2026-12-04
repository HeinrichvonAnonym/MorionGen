"""Evidence-bound user conditional Gate 1 authorization; never unseals held-out."""
import argparse
from pathlib import Path
import time
from ..artifacts import asset,write_new,verify_asset
from ..core._io import read
from .access import OUT,install_guard,PILOTS
from .sandbox import install_write_sandbox


def decide(review,criteria,visual,audit):
    rows={a['actor_id']:a for a in review['actors']}
    if set(rows)!=set(PILOTS):raise PermissionError('exact_pilot_roster_required')
    b=rows['bvh/AirplaneRiveting/S01'];h=rows['han/s006']
    y=b['pelvis_scales'][1];low,high=criteria['bvh_shared_y_range']
    structural=all(a['structural_gate_passed'] for a in rows.values())
    geometry=structural and y==b['torso_scales'][1] and low<=y<=high and visual['passed']
    bm=next(m for m in b['motions'] if m['motion_id']=='AirplaneRiveting/S01/PLNS01P01R04.bvh')
    ca=bm['pelvis_coordinate_audit'];limit=criteria['bvh_pelvis_list_median_delta_deg_strict_max']
    direct=abs(ca['actual_delta_deg'])<limit
    ex=criteria['source_coordinate_exemption_automatic']
    coordinate_proof=(abs(ca['unexplained_delta_deg'])<=ex['unexplained_median_delta_abs_max_deg']
        and abs(ca['new_reexpressed_old_readout_delta_deg'])<ex['old_readout_reexpressed_delta_abs_strict_max_deg']
        and ca['canonical_pelvis_old_new_rotation_RMS_deg']<=ex['canonical_pelvis_old_new_RMS_max_deg'])
    comparable=all(bm['new_K'][k]['rms']<=criteria['bvh_K_relative_RMS_max']*bm['old_K'][k]['rms'] for k in ('position_m','rotation_deg'))
    hm=next(m for m in h['motions'] if 'jumpingjack_3' in m['motion_id'])
    branch=hm['closure']['branches']['lp10'];reductions={}
    for label,old,new in [('paired',branch['paired_old'],branch['paired_new']),('per_model',branch['old']['metrics'],branch['new']['metrics'])]:
        before,after=old['torque_norm_bwh']['rms'],new['torque_norm_bwh']['rms']
        reductions[label]=None if before is None or after is None or before<=0 else 1-after/before
    han=(h['height_acceptance']['status']=='PASS' and all(v is not None and v>=criteria['han_lp10_torque_RMS_reduction_min'] for v in reductions.values()))
    boundary=audit['passed'] and not review['heldout_executed']
    conditions={'1_structure_shared_y_visual':geometry,'2_Han_height_and_torque':han,
                '3_BVH_pose_and_residual':bool((direct or coordinate_proof) and comparable),'4_access_boundary':boundary}
    return dict(passed=all(conditions.values()),conditions=conditions,bvh_y=y,bvh_pelvis_coordinate_audit=ca,
        bvh_direct_under_8_deg=direct,bvh_frozen_coordinate_explanation_passed=coordinate_proof,
        bvh_K_comparable=comparable,han_lp10_torque_reduction_fraction=reductions,
        source_coordinate_proof_is_anatomical_truth=False)


def main(run):
    install_write_sandbox(OUT);guard=install_guard(run/'logs'/('python_gate_'+str(time.time_ns())+'.jsonl'))
    reg=read(asset(run/'registration.json'));protocol=read(reg['protocol']);review_ref=asset(run/'gate1_review_r3.json');review=read(review_ref)
    visual_ref=asset(run/'visual_inspection.json');visual=read(visual_ref)
    if visual['review']!=review_ref:raise ValueError('visual_inspection_identity')
    for ref in visual['images']:verify_asset(ref)
    from .reporting import audit_access
    audit=audit_access(run);aref=write_new(run/'gate_access_audit.json',audit)
    result=decide(review,protocol['automatic_gate1'],visual,audit)
    result.update(schema='protocol-d-v2-r3-conditional-gate',gate='GATE_1',review=review_ref,visual=visual_ref,
        audit=aref,protocol=reg['protocol'],criteria=protocol['automatic_gate1'],phase1_authorized=result['passed'],
        heldout_authorized=False,next_stop='STOP_GATE_2' if result['passed'] else 'STOP_GATE_1')
    ref=write_new(run/'conditional_gate.json',result)
    if guard['denied']:raise PermissionError('unexpected_gate_denial')
    print(result['next_stop'],result['conditions'],ref['path'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();run=Path(a.run)
    if not run.is_relative_to(OUT):raise PermissionError('task_output_only')
    main(run)
