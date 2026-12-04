"""Source-layer paired audits and compact actor evidence, without force fitting."""
import collections
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.kx2b_access import DISK,ACTORS,ANTHRO,read,write,asset,verify
from motiogen.evalkit.alignment.kx2b_runtime import FORCE as OUT,FLAGS
from motiogen.evalkit.alignment.core.s8_core1_math import G, describe
from motiogen.evalkit.alignment.s8_core1_interface import interval_ledger
from motiogen.evalkit.alignment.s8_core2a_source import nonflat


def arrays(ref):
    verify(ref)
    with np.load(ref['path'],allow_pickle=False) as z:return {k:z[k] for k in z.files}


def alias_pair(a,b):
    x=arrays(a['arrays']);y=arrays(b['arrays'])
    tx=np.rint(x['time']*250).astype(np.int64);ty=np.rint(y['time']*250).astype(np.int64)
    common,ix,iy=np.intersect1d(tx,ty,return_indices=True)
    result=dict(base=a['motion_id'],full=b['motion_id'],common_optical_frames=len(common),base_frames=len(tx),full_frames=len(ty),
                source_identity=[a['source'],b['source']],deduplicated_from_primary_denominator=False)
    if not len(common):result['status']='no_shared_acquisition_frames';return result
    if x['names'].tolist()!=y['names'].tolist():result['status']='different_marker_names';return result
    p=x['points'][ix];q=y['points'][iy];valid=np.isfinite(p)&np.isfinite(q)
    delta=float(np.max(abs(p[valid]-q[valid]),initial=0))
    ax=(ix[:,None]*8+np.arange(8)).ravel();ay=(iy[:,None]*8+np.arange(8)).ravel()
    fx=x['force_N'][ax];fy=y['force_N'][ay];ok=np.isfinite(fx)&np.isfinite(fy)
    error=float(np.max(abs(fx[ok]-fy[ok]),initial=0))
    result.update(status='compared',valid_optical_values=int(valid.sum()),optical_max_difference_m=delta,
        force_max_difference_N=error,optical_valid_masks_equal=bool(np.array_equal(np.isfinite(p),np.isfinite(q))),
        exact_shared_observation_alias=bool(delta==0 and error==0 and np.array_equal(np.isfinite(p),np.isfinite(q))))
    return result




def main():
    actors=[];aliases=[];interfaces=[]
    for actor in ACTORS:
        records=[read(r) for r in read(OUT/actor.replace('/','__')/'source_audit/index.json')['records']]
        by={r['motion_id']:r for r in records};mass,height=ANTHRO[actor];bw=mass*G
        for r in records:
            if r['arrays'] and r['motion_id'].endswith('_full') and r['motion_id'][:-5] in by and by[r['motion_id'][:-5]]['arrays']:
                aliases.append(alias_pair(by[r['motion_id'][:-5]],r))
        medians=[]
        def columns(values,operation):
            values=np.asarray(values,float).reshape(-1,6)
            return [float(operation(values[np.isfinite(values[:,j]),j])) if np.isfinite(values[:,j]).any() else None for j in range(6)]
        for plate in range(5):
            entries=[r['baseline'][plate] for r in records if r.get('baseline') and r['baseline'][plate]['native_empty_samples']]
            v=[e['median'] for e in entries];drift=[e['one_second_median_range'] for e in entries if e['one_second_windows']]
            medians.append(dict(plate=plate+1,trial_count=len(entries),native_empty_samples=sum(e['native_empty_samples'] for e in entries),
                finite_median_trial_count=sum(all(x is not None for x in e['median']) for e in entries),
                undefined_median_trials=sum(any(x is None for x in e['median']) for e in entries),
                median_of_trial_medians=columns(v,np.median),
                maximum_trial_absolute_p95=columns([e['absolute_p95'] for e in entries],np.max),
                across_trial_median_min=columns(v,np.min),across_trial_median_max=columns(v,np.max),
                largest_within_trial_window_median_range=columns(drift,np.max),
                positive_empty_conflict_samples=sum(e['optical_empty_positive_over20N'] for e in entries)))
        raw_holds=[];static_holds=[];correction=[];cop_model=[];cop_optical=[];occupied_holds=[];dc_trials=[]
        for r in records:
            if not r['arrays']:
                interfaces.append(write(OUT/actor.replace('/','__')/'external_interface'/(r['motion_id']+'.json'),dict(actor_id=actor,motion_id=r['motion_id'],native_arrays=None,effective_state_arrays=None,
                    source=r['source'],source_frame_denominator_unknown=True,intervals=[],reason_frames=None,bucket_flags=r['bucket_flags'],unscored_reasons=r['issues'],**FLAGS)))
                continue
            z=arrays(r['arrays']);hold=z['static_hold'];total=z['force_N'].sum(1).reshape(len(hold),8,3).mean(1)
            # Original measured values stay untouched; X4.1 prop reasons change
            # only the effective interface and scoring eligibility.
            effective={k:v.copy() for k,v in z.items()}
            if nonflat(r['action']):
                effective['nonfoot_possible'][:]=True;effective['hard_conflict'][:]=False
                effective['contact_code'][:]=0;effective['assignment'][:]=-1
                effective['complete_cell'][:]=False;effective['eligible'][:]=False
            ledger=interval_ledger(r,effective)
            dest=OUT/actor.replace('/','__')/'external_interface';dest.mkdir(exist_ok=True)
            path=dest/(r['motion_id']+'.npz')
            np.savez_compressed(path,effective_foot_state=effective['contact_code'],eligible=effective['eligible'],optical_interval_id=ledger.pop('interval_ids'),optical_reason_bits=ledger.pop('reason_bits'))
            interfaces.append(write(dest/(r['motion_id']+'.json'),dict(actor_id=actor,motion_id=r['motion_id'],native_arrays=r['arrays'],effective_state_arrays=asset(path),nonflat=nonflat(r['action']),**ledger,**FLAGS)))
            occupied=(z['possible_overlap']&~z['optical_air'][:,:,None]).any(1)
            plate_mean=z['force_N'].reshape(len(hold),8,5,3).mean(1)
            same_trial=all(b['native_empty_samples'] and b['median'][1] is not None for b in r['baseline'])
            offset=sum(b['median'][1] for b in r['baseline']) if same_trial else None
            dc_trials.append(dict(motion_id=r['motion_id'],family=r['family'],quiet_frames=int(z['quiet'].sum()),scored_quasistatic_frames=int(hold.sum()),
                all_five_bw=describe(total[hold,1]/bw),occupied_bw=describe((plate_mean[:,:,1]*occupied).sum(1)[hold]/bw),
                per_plate_bw=[describe(plate_mean[hold,j,1]/bw) for j in range(5)],
                same_trial_all_plate_baselines_available=same_trial,
                same_trial_debiased_bw=describe((total[hold,1]-offset)/bw) if same_trial else None,
                unavailable_baseline_plates=[j+1 for j,b in enumerate(r['baseline']) if not b['native_empty_samples'] or b['median'][1] is None],
                old_v348_value_is_unpaired_reference=True))
            occupied_holds.extend(((plate_mean[:,:,1]*occupied).sum(1)[hold]/bw).tolist())
            raw_holds.extend((total[hold,1]/bw).tolist())
            if r['family']=='static':static_holds.extend((total[hold,1]/bw).tolist())
            # Only same-trial strictly empty evidence for EVERY plate permits
            # this diagnostic. Occupied-all-trial plates are never imputed.
            if hold.any() and same_trial:
                offset=sum(b['median'][1] for b in r['baseline']);correction.extend(((total[hold,1]-offset)/bw).tolist())
            cop_model.extend(z['model_COP_outside_m'][np.isfinite(z['model_COP_outside_m'])].tolist())
            cop_optical.extend(z['optical_COP_outside_m'][np.isfinite(z['optical_COP_outside_m'])].tolist())
        pooled_offset=sum(p['median_of_trial_medians'][1] for p in medians if p['median_of_trial_medians'][1] is not None)/bw
        def cop(v):
            return dict(distance_m=describe(v),outside_fraction=float(np.mean(np.array(v)>1e-10)) if v else None)
        events=[dict(motion_id=r['motion_id'],**e) for r in records for e in r['impulse_events']]
        complete=[e for e in events if e['complete_observation']]
        finite=[e for e in complete if e.get('vertical_difference_bw_s') is not None]
        gate_summary=dict(structural_records=sum(r['arrays'] is not None for r in records),source_decode_failures=[{k:r[k] for k in ('motion_id','source','source_error','header','point_parameters')} for r in records if not r['arrays']],nonfinite_native_sensor_samples=sum(r['nonfinite_sensor_samples'] for r in records),
            horizontal_COM_correlation=[describe([r['horizontal_COM_force_correlation'][axis] for r in records if r['horizontal_COM_force_correlation'][axis] is not None]) for axis in range(2)],
            impulse_candidate_events=len(events),impulse_complete_observation_events=len(complete),impulse_finite_events=len(finite),
            impulse_vertical_error_bw_s=describe([e['vertical_difference_bw_s'] for e in finite]),
            source_foot_state_counts={str(k):sum(r['code_counts'][str(k)] for r in records) for k in (0,1,2)},
            nonfinite_metadata_records=sum(bool(r.get('nonfinite_metadata')) for r in records))
        actors.append(dict(actor_id=actor,source_records=len(records),reference_records=sum(r['states'] is not None for r in records),
            reference_frames=sum(r['expected_frames'] or 0 for r in records),source_optical_frames=sum(r['frames'] or 0 for r in records),source_frame_unknown_records=sum(r['frames'] is None for r in records),
            eligible_frames=sum(r['eligible_optical_frames'] for r in records),complete_native_frames=sum(r['complete_native_frames'] for r in records),
            primary_buckets={str(k):sum(r['primary_bucket']==k for r in records) for k in (1,2,3,4)},
            bucket_issue_records={str(k):sum(k in r['bucket_flags'] for r in records) for k in (1,2,3,4)},
            baseline=medians,static_family_Fz_bw=describe(static_holds),all_quasistatic_Fz_bw=describe(raw_holds),
            optical_occupied_plate_quasistatic_Fz_bw=describe(occupied_holds),
            strict_same_trial_empty_debiased_Fz_bw=describe(correction),pooled_empty_offset_bw=pooled_offset,
            pooled_offset_is_primary_correction=False,parent_model_mass_kg=75.337,parent_model_mass_excess_bw=75.337/mass-1,
            MX_mass_kg=mass,unresolved_acquisition_DC_bw=(float(np.mean(raw_holds))-1-pooled_offset) if raw_holds else None,
            DC_trials=dc_trials,old_v348_reference_bw={'han/s003':.927,'han/s005':1.092}.get(actor),
            unresolved_DC_interpretation='diagnostic only; pooled trial baseline need not equal acquisition-period baseline; no independent clothing/shoe mass',
            optical_COP=cop(cop_optical),model_COP=cop(cop_model),hard_conflict_frames=sum(r['hard_conflict_frames'] for r in records),
            shared_board_frames=sum(r['shared_board_frames'] for r in records),
            gate_summary=gate_summary,impulse_events=events,
            correlations=[dict(motion_id=r['motion_id'],family=r['family'],horizontal=r['horizontal_COM_force_correlation']) for r in records],**FLAGS))

    write(OUT/'external_interface_registry.json',dict(schema='kx2b-external-force-registry-v1',records=interfaces,**FLAGS))
    reg=read(OUT/'registration.json')
    write(OUT/'source_evidence.json',dict(actors=actors,aliases=aliases,source_denominator=reg['source_files'],reference_denominator=reg['reference_records'],no_alias_removed=True,**FLAGS))
    print('Source evidence complete',len(aliases),'alias pairs',flush=True)


if __name__=='__main__':main()
