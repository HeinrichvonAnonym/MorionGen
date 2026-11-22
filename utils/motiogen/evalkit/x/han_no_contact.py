"""Source association with explicit optical absence; measured/zero/unknown stay distinct."""
import json
from pathlib import Path
import numpy as np

from .common import save_json,sha256,stamp
from .learned_data import associations


def associations_with_air(contained,activity,hints,no_contact):
    old=associations(contained,activity,hints)
    absence=np.asarray(no_contact,bool)
    if absence.shape!=old.shape:raise ValueError('Explicit per-foot optical absence labels required')
    result=old.copy();conflict=np.zeros(len(old),bool)
    for t in range(len(old)):
        # Independent measured associations remain the registered primary layer.
        # An optical disagreement is surfaced; it never silently zeroes a sensor.
        if np.all(old[t]>=0):
            conflict[t]=any(absence[t,c] and activity[t,old[t,c]]for c in range(2))
            continue
        codes=np.full(2,-1,int);candidates=[]
        for c,side in enumerate(['foot_l','foot_r']):
            choices=np.flatnonzero(contained[t,c])
            candidate=int(choices[0])if len(choices)==1 and int(choices[0])+1 in hints.get(side,[])else None
            candidates.append(candidate)
            codes[c]=-2 if absence[t,c]else candidate if candidate is not None else -1
        if np.any(codes==-1):continue
        ground=[int(s)for s in codes if s>=0]
        if len(set(ground))!=len(ground):continue
        if any(activity[t,s]for s in range(activity.shape[1])if s not in ground):
            conflict[t]=True;continue
        for c in range(2):
            s=candidates[c]
            if absence[t,c] and s is not None and s not in ground and candidates[1-c]!=s:
                codes[c]=s  # retain an independent noise-bearing measurement
        result[t]=codes
    return result,old,conflict


def coverage_audit(cohort,labels_root,output):
    cohort,labels_root,output=map(Path,(cohort,labels_root,output))
    if output.exists():raise FileExistsError('Preserve source association capability versions')
    output.mkdir(parents=True);rows=[]
    for row in json.loads(cohort.read_text())['cases']:
        if row['action']!='walk':continue
        directory=labels_root/row['subject'];receipt=json.loads((directory/'labels.json').read_text())
        if receipt['source_sha256']!=row['source_sha256']or receipt.get('no_force_or_prediction_read')is not True or sha256(directory/'known_no_contact.npz')!=receipt['arrays_sha256']:
            raise ValueError('Source-bound reviewed optical absence labels required')
        audit_path=Path(row['measurement_audit']);audit=json.loads(audit_path.read_text())
        with np.load(audit_path.parent/'geometry_evidence.npz')as z:
            times=z['times'];contained=z['projection_contained'];activity=z['active_sensor_interval']
        with np.load(directory/'known_no_contact.npz')as z:
            if not np.array_equal(times,z['times']):raise ValueError('Physical optical source clocks differ')
            absence=z['no_contact_confirmed']
        codes,old,conflict=associations_with_air(contained,activity,audit['publisher_hints']['feet'],absence)
        oldvalid=np.all(old>=0,axis=1);valid=np.all(codes!=-1,axis=1)
        if not np.array_equal(old[oldvalid],codes[oldvalid]):raise AssertionError('Existing measured source associations changed')
        dest=output/row['subject'];dest.mkdir();np.savez_compressed(dest/'source_association.npz',times=times,
            source_code=codes,old_source_code=old,optical_no_contact=absence,optical_measurement_conflict=conflict)
        step=float(np.median(np.diff(times)))
        result=dict(subject=row['subject'],original_id=row['original_id'],source_sha256=row['source_sha256'],
                    optical_record_duration_s=len(times)*step,old_optical_candidate_duration_s=float(oldvalid.sum()*step),
                    with_absence_optical_candidate_duration_s=float(valid.sum()*step),
                    added_optical_samples=int((valid&~oldvalid).sum()),known_zero_optical_samples_per_foot=(codes==-2).sum(axis=0).tolist(),
                    conflict_optical_samples=int(conflict.sum()),source_codes={'-1':'unknown, no valid per-foot GT','-2':'physical zero from approved optical no-contact','nonnegative':'source plate index, native measurement retained'},
                    native_wrench_export_performed=False,native_boundary_qualification_pending=True,
                    formal_source_qualification=False,no_X_error_read=True,labels_sha256=sha256(directory/'labels.json'),
                    arrays_sha256=sha256(dest/'source_association.npz'))
        save_json(dest/'audit.json',result);rows.append(result)
    result=dict(time=stamp(),role='source optical-clock capability audit, not X prediction or a formal eligible list',
                results=rows,source_original_denominator=388,known_zeros_are_not_sensor_measurements=True,
                all_old_measured_associations_preserved=True,native_clock_and_unknown_gap_export_pending=True)
    save_json(output/'index.json',result);return result


def native_body_layer(native,optical_times,codes,no_contact,threshold=20.):
    """World-origin measured or known-zero wrenches on the untouched native clock."""
    from .wrench import WrenchSeries
    n=len(native.times);clock=np.rint((optical_times-native.times[0])*2000).astype(int)
    if codes.shape!=(len(optical_times),2)or no_contact.shape!=codes.shape or np.any(codes<-2)or np.any(codes>=len(native.contacts)):
        raise ValueError('Explicit measured/known-zero/unknown source codes required')
    if np.any((codes[:,0]>=0)&(codes[:,0]==codes[:,1])):raise ValueError('One sensor cannot supply independent GT for two contacting feet')
    if not np.array_equal(clock,np.arange(len(optical_times))*8)or not np.allclose(native.times[clock],optical_times,atol=1e-9,rtol=0):
        raise ValueError('Registered Han synchronous source sample identity required')
    force=np.full((n,2,3),np.nan);moment=np.full_like(force,np.nan);origin=np.zeros_like(force)
    fv=np.zeros((n,2),bool);mv=np.zeros((n,2),bool)
    provenance=np.full((n,2),-1,np.int16);conflict=np.zeros(n,bool);unexplained=np.zeros(n,bool)
    m0=native.about(np.zeros_like(native.reference))
    for j in range(len(optical_times)):
        last=j==len(optical_times)-1;stop=clock[j]+1 if last else clock[j+1]
        cell=slice(clock[j],stop);following=j if last else j+1
        for foot in range(2):
            sensor=int(codes[j,foot])
            if sensor>=0 and sensor==codes[following,foot]:
                force[cell,foot]=native.force[cell,sensor];moment[cell,foot]=m0[cell,sensor];provenance[cell,foot]=sensor
                fv[cell,foot]=native.force_valid[cell,sensor];mv[cell,foot]=native.force_valid[cell,sensor]&native.moment_valid[cell,sensor]
                if no_contact[j,foot] and no_contact[following,foot]:conflict[cell]|=native.force[cell,sensor,1]>threshold
            elif no_contact[j,foot]and no_contact[following,foot]:
                force[cell,foot]=0.;moment[cell,foot]=0.;provenance[cell,foot]=-2
                fv[cell,foot]=True;mv[cell,foot]=True
        for index in range(clock[j],stop):
            sensors={int(s)for s in provenance[index]if s>=0}
            unexplained[index]=any(native.force[index,s,1]>threshold for s in range(len(native.contacts))if s not in sensors)
    fv&=np.isfinite(force).all(axis=-1);mv&=np.isfinite(moment).all(axis=-1)
    complete=(fv&mv).all(axis=1)&~conflict&~unexplained
    descriptions=[dict(id='foot_'+s,body='calcn_'+s,kind='foot',support='native_sensor_schedule_or_no_contact',
                      plane_normal=[0.,1.,0.],plane_point_m=[0.,0.,0.],
                      assignment_evidence='source optical containment or reviewed absence; per-sample source code retained')for s in ['l','r']]
    series=WrenchSeries(native.times,force,moment,origin,fv,mv,descriptions,
        dict(source_sha256=native.metadata['source_sha256'],layer='native_measured_or_optical_no_contact_physical_zero',
             raw_sensor_values_unchanged=True,no_offset_correction=True,source_provenance_is_per_sample=True,formal_qualification=False)).validate()
    windows=[];edges=np.flatnonzero(np.diff(np.r_[False,complete,False]))
    for a,b in zip(edges[::2],edges[1::2]):
        first=(int(a)+7)//8;last=min(len(optical_times)-1,(int(b)-1)//8)
        if first>last:continue
        windows.append(dict(first_frame=first,last_frame=last,samples=last-first+1,
                    time_start_s=float(optical_times[first]),time_end_s=float(optical_times[last]),
                    endpoint_duration_s=float(optical_times[last]-optical_times[first]),
                    retained_for_diagnostic=bool(last-first+1>=5),formal_source_qualification=False))
    return series,dict(source_code=provenance,complete_native=complete,optical_measurement_conflict=conflict,
                       unexplained_positive_normal_sensor=unexplained,optical_native_indices=clock),windows


def export_source(row,labels_directory,output):
    from .common import ROOT
    from .c3d_native import export
    from .wrench import WrenchSeries
    labels_directory=Path(labels_directory)if labels_directory is not None else None
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve source measurement/zero/missing layers')
    output.mkdir(parents=True)
    config_path=ROOT/'config/evalkit_x_20261122/han_support_measurement_v2.json';cfg=json.loads(config_path.read_text())
    receipt=json.loads((labels_directory/'labels.json').read_text())if labels_directory is not None else None
    if receipt is not None and(receipt['source_sha256']!=row['source_sha256']or receipt.get('no_force_or_prediction_read')is not True or sha256(labels_directory/'known_no_contact.npz')!=receipt['arrays_sha256']):
        raise ValueError('Frozen independent optical absence source binding required')
    audit_path=Path(row['measurement_audit']);audit=json.loads(audit_path.read_text())
    if audit['publisher_hints']['hands']:raise ValueError('Explicit foot-only source adapter; keep hand-supported originals unresolved')
    with np.load(audit_path.parent/'geometry_evidence.npz')as z:
        times=z['times'];contained=z['projection_contained'];old_activity=z['active_sensor_interval']
    if labels_directory is None:
        air=np.zeros((len(times),2),bool)
    else:
        with np.load(labels_directory/'known_no_contact.npz')as z:
            if not np.array_equal(times,z['times']):raise ValueError('Physical source optical clocks differ')
            air=z['no_contact_confirmed']
    labels_sha256=sha256(labels_directory/'labels.json')if labels_directory is not None else None
    native=export(row['source'],output/'native', ['floor']*contained.shape[2],
           [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],[0.,0.,0.],
           'Original GroundLink C3D source lab Z up to OpenSim Y up; unchanged native channels, no offset subtraction or clipping')
    if len(native.times)!=8*len(times):raise ValueError('Han native source-rate ratio changed')
    positive=(native.force[:,:,1].reshape(len(times),8,-1)>cfg['normal_force_threshold_N']).any(axis=1)
    codes,measured_only,optical_conflict=associations_with_air(contained,positive,audit['publisher_hints']['feet'],air)
    legacy=associations(contained,old_activity,audit['publisher_hints']['feet'])
    valid_legacy=np.all(legacy>=0,axis=1)
    if not np.array_equal(codes[valid_legacy],legacy[valid_legacy]):raise AssertionError('Registered independently measured source associations changed')
    series,provenance,windows=native_body_layer(native,times,codes,air,cfg['normal_force_threshold_N'])
    series.metadata.update(provenance_file='source_provenance.npz',config_sha256=sha256(config_path),optical_absence_receipt_sha256=labels_sha256)
    series.save(output/'native_foot_wrenches.npz')
    np.savez_compressed(output/'source_provenance.npz',times_native=native.times,times_optical=times,
        optical_source_code=codes,optical_no_contact=air,old_norm_activity=old_activity,positive_normal_activity=positive,
        optical_disagreement_or_unexplained_activity=optical_conflict,**provenance)
    step=float(np.median(np.diff(times)));raw_negative=[]
    for i in range(len(native.contacts)):
        fn=native.force[:,i,1];raw_negative.append(dict(sensor_1based=i+1,normal_force_min_N=float(fn.min()),normal_force_median_N=float(np.median(fn)),
                  negative_normal_samples=int((fn<0).sum()),old_norm_active_but_not_positive_normal_cells=int((old_activity[:,i]&~positive[:,i]).sum()),
                  no_zero_offset_subtracted=True))
    result=dict(status='native_measured_zero_unknown_source_layer_not_formally_qualified',time=stamp(),original_id=row['original_id'],subject=row['subject'],
            source_sha256=row['source_sha256'],config_sha256=sha256(config_path),optical_absence_sha256=labels_sha256,
            old_norm_projection_candidate_duration_s=float(valid_legacy.sum()*step),
            positive_normal_measured_only_candidate_duration_s=float(np.all(measured_only>=0,axis=1).sum()*step),
            positive_normal_with_air_candidate_duration_s=float(np.all(codes!=-1,axis=1).sum()*step),
            complete_native_sample_extent_s=float(provenance['complete_native'].sum()/2000),windows=windows,
            measured_native_samples_per_foot=(provenance['source_code']>=0).sum(axis=0).tolist(),known_zero_native_samples_per_foot=(provenance['source_code']==-2).sum(axis=0).tolist(),
            unknown_native_samples_per_foot=(provenance['source_code']==-1).sum(axis=0).tolist(),
            optical_measurement_conflict_native_samples=int(provenance['optical_measurement_conflict'].sum()),
            unexplained_positive_normal_native_samples=int(provenance['unexplained_positive_normal_sensor'].sum()),
            raw_negative_normal_diagnostics=raw_negative,raw_values_unchanged=True,source_provenance_sha256=sha256(output/'source_provenance.npz'),
            canonical_arrays_sha256=sha256(output/'native_foot_wrenches.npz'),formal_source_qualification=False,X_prediction_performed=False,
            optical_absence_used=labels_directory is not None,
            diagnostic_training_eligible=labels_directory is None,
            diagnostic_training_policy='Measured-only layer may enter diagnostics; optical-zero layers require a separate source consistency release. This is not formal qualification.')
    save_json(output/'source.json',result);return result
