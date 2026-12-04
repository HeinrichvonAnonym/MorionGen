"""Source-layer paired audits and compact actor evidence, without force fitting."""
import collections
from pathlib import Path
import numpy as np
from motiogen.evalkit.alignment.s8_core1_access import (DISK, OUT, ACTORS, ANTHRO, FLAGS, read, write, asset, verify, install_guard)
from motiogen.evalkit.alignment.core.s8_core1_math import G, describe
from motiogen.evalkit.alignment.s8_core1_interface import publish_interface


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


def publisher(rows,actor):
    sid=actor.split('/')[1];root=DISK/'outputs/evalkit_x_20261122/publisher_force_v2'/sid
    paths=sorted(root.rglob('*.npz')) if root.is_dir() else []
    groups=collections.defaultdict(list)
    for p in paths:groups[p.stem].append(p)
    result=[]
    for family in ('static','walk','squat','jump'):
        options=[r for r in rows if r['family']==family and r['motion_id'] in groups]
        if not options:
            result.append(dict(actor_id=actor,family=family,status='no_same_named_publisher_pair'));continue
        row=options[0];raw=arrays(row['arrays'])
        for path in groups[row['motion_id']]:
            with np.load(path,allow_pickle=False) as z:
                F=z['force_N'].copy();keys=z.files
            # Publisher arrays retain laboratory XYZ (Z-up); native decoder
            # arrays are OpenSim XYZ (Y-up). No waveform-based axis fitting.
            ref=asset(path);raw_peak=float(np.nanmax(raw['force_N'][:,:,1].sum(1)));provided_peak=float(np.nanmax(F[:,:,2].sum(1)))
            result.append(dict(actor_id=actor,family=family,motion_id=row['motion_id'],status='same_name_amplitude_only',
                native_source=row['source'],publisher=ref,publisher_variant=str(path.relative_to(root)),publisher_frames=len(F),
                optical_frames=len(raw['time']),native_peak_total_vertical_N=raw_peak,publisher_peak_total_vertical_N=provided_peak,
                peak_ratio=provided_peak/raw_peak if raw_peak else None,free_moment_available=any('moment' in k for k in keys),
                physical_clock_certified=False,pointwise_error_scored=False,peak_difference_is_filter_only=False,
                publisher_basis='laboratory Z-up; vertical component index 2',native_basis='OpenSim Y-up; vertical component index 1',
                switch_comparison='Raw native assignment preserved; publisher has no plate-ID/timing certificate, so transition lag is unidentifiable, not fitted',
                limitation='Same-name whole-record maxima may differ due to filtering, assignment or crop. This is not a certified landing-peak attenuation estimate.'))
    return dict(local_actor_files=len(paths),samples=result)


def main():
    denied=install_guard();actors=[];aliases=[];publishers=[];interfaces=[]
    for actor in ACTORS:
        records=[read(r) for r in read(OUT/actor.replace('/','__')/'source_audit/index.json')['records']]
        by={r['motion_id']:r for r in records};mass,height=ANTHRO[actor];bw=mass*G
        for r in records:
            if r['motion_id'].endswith('_full') and r['motion_id'][:-5] in by:
                aliases.append(alias_pair(by[r['motion_id'][:-5]],r))
        medians=[]
        for plate in range(5):
            entries=[r['baseline'][plate] for r in records if r.get('baseline') and r['baseline'][plate]['native_empty_samples']]
            v=np.array([e['median'] for e in entries]);drift=np.array([e['one_second_median_range'] for e in entries if e['one_second_windows']])
            medians.append(dict(plate=plate+1,trial_count=len(entries),native_empty_samples=sum(e['native_empty_samples'] for e in entries),
                median_of_trial_medians=np.median(v,axis=0).tolist() if len(v) else [None]*6,
                maximum_trial_absolute_p95=np.max([e['absolute_p95'] for e in entries],axis=0).tolist() if entries else [None]*6,
                across_trial_median_min=np.min(v,axis=0).tolist() if len(v) else [None]*6,
                across_trial_median_max=np.max(v,axis=0).tolist() if len(v) else [None]*6,
                largest_within_trial_window_median_range=np.max(drift,axis=0).tolist() if len(drift) else [None]*6,
                positive_empty_conflict_samples=sum(e['optical_empty_positive_over20N'] for e in entries)))
        raw_holds=[];static_holds=[];correction=[];cop_model=[];cop_optical=[];occupied_holds=[]
        for r in records:
            z=arrays(r['arrays']);hold=z['static_hold'];total=z['force_N'].sum(1).reshape(len(hold),8,3).mean(1)
            interfaces.append(publish_interface(r,z))
            occupied=(z['possible_overlap']&~z['optical_air'][:,:,None]).any(1)
            plate_mean=z['force_N'].reshape(len(hold),8,5,3).mean(1)
            occupied_holds.extend(((plate_mean[:,:,1]*occupied).sum(1)[hold]/bw).tolist())
            raw_holds.extend((total[hold,1]/bw).tolist())
            if r['family']=='static':static_holds.extend((total[hold,1]/bw).tolist())
            # Only same-trial strictly empty evidence for EVERY plate permits
            # this diagnostic. Occupied-all-trial plates are never imputed.
            if hold.any() and all(b['native_empty_samples'] for b in r['baseline']):
                offset=sum(b['median'][1] for b in r['baseline']);correction.extend(((total[hold,1]-offset)/bw).tolist())
            cop_model.extend(z['model_COP_outside_m'][np.isfinite(z['model_COP_outside_m'])].tolist())
            cop_optical.extend(z['optical_COP_outside_m'][np.isfinite(z['optical_COP_outside_m'])].tolist())
        pooled_offset=sum(p['median_of_trial_medians'][1] for p in medians if p['trial_count'])/bw
        def cop(v):
            return dict(distance_m=describe(v),outside_fraction=float(np.mean(np.array(v)>1e-10)) if v else None)
        actors.append(dict(actor_id=actor,source_records=len(records),reference_records=sum(r['states'] is not None for r in records),
            reference_frames=sum(r['expected_frames'] or 0 for r in records),source_optical_frames=sum(r['frames'] for r in records),
            eligible_frames=sum(r['eligible_optical_frames'] for r in records),complete_native_frames=sum(r['complete_native_frames'] for r in records),
            primary_buckets={str(k):sum(r['primary_bucket']==k for r in records) for k in (1,2,3,4)},
            bucket_issue_records={str(k):sum(k in r['bucket_flags'] for r in records) for k in (1,2,3,4)},
            baseline=medians,static_family_Fz_bw=describe(static_holds),all_quasistatic_Fz_bw=describe(raw_holds),
            optical_occupied_plate_quasistatic_Fz_bw=describe(occupied_holds),
            strict_same_trial_empty_debiased_Fz_bw=describe(correction),pooled_empty_offset_bw=pooled_offset,
            pooled_offset_is_primary_correction=False,parent_model_mass_kg=75.337,parent_model_mass_excess_bw=75.337/mass-1,
            MX_mass_kg=mass,unresolved_acquisition_DC_bw=(float(np.mean(raw_holds))-1-pooled_offset) if raw_holds else None,
            unresolved_DC_interpretation='diagnostic only; pooled trial baseline need not equal acquisition-period baseline; no independent clothing/shoe mass',
            optical_COP=cop(cop_optical),model_COP=cop(cop_model),hard_conflict_frames=sum(r['hard_conflict_frames'] for r in records),
            shared_board_frames=sum(r['shared_board_frames'] for r in records),
            impulse_events=[dict(motion_id=r['motion_id'],**e) for r in records for e in r['impulse_events']],
            correlations=[dict(motion_id=r['motion_id'],family=r['family'],horizontal=r['horizontal_COM_force_correlation']) for r in records],**FLAGS))
        publishers.append(dict(actor_id=actor,**publisher(records,actor)))
    metadata=DISK/'datasets/groundlink_v1/metadata'
    write(OUT/'external_interface_registry.json',dict(schema='s8-core1-external-force-registry-v1',records=interfaces,**FLAGS))
    write(OUT/'source_evidence.json',dict(actors=actors,aliases=aliases,publisher=publishers,sealed_denials=denied,
        publisher_processing_sources=[asset(metadata/n) for n in ('process_force.py','data_processing_utility.py')],
        source_denominator=253,reference_denominator=245,no_alias_removed=True,**FLAGS))
    print('Source evidence complete',len(aliases),'alias pairs',flush=True)


if __name__=='__main__':main()
