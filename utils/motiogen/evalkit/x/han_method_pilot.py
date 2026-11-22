"""Registered-grid development diagnostic on one source-audited Han interval.

Not a formal original-record pass or CV selection. Event coverage and complete
denominator qualification remain separate. Force GT never enters the solver's
objective; only the declared given-contact binary state does.
"""
import json
from pathlib import Path
import time

import numpy as np

from .bandwidth import common_pair
from .common import ROOT,identity,save_json,sha256
from .experiment import legacy,save_contacts
from .joint_moments import build
from .registry import grid
from .scoring import score_record
from .solver import Contact,solve
from .wrench import WrenchSeries,body_demands,foot_components,required_wrench


def run(reference,measurement_audit,native_path,output,case_registration=None,sole_regions=None,prepare_only=False):
    reference,measurement_audit,native_path,output=map(Path,(reference,measurement_audit,native_path,output))
    if output.exists():raise FileExistsError('Preserve development pilot feedback')
    output.mkdir(parents=True);started=time.monotonic()
    config_path=ROOT/'config/evalkit_x_20261122/han_method_pilot.json';config=json.loads(config_path.read_text())
    meta=json.loads(reference.with_suffix('.json').read_text());audit=json.loads(measurement_audit.read_text())
    allowed=[config['source_original_id']];cohort={}
    if case_registration is not None:
        cohort=json.loads(Path(case_registration).read_text())
        if cohort['base_config_sha256']!=sha256(config_path) or cohort['source_only_case_selection'] is not True:raise ValueError('Diagnostic cohort must preserve the original method configuration and source-only selection')
        allowed=cohort['allowed_source_original_ids']
    if meta['dataset']!='han' or meta['source_original_id'] not in allowed:
        raise ValueError('This diagnostic is registered for the fixed Han source case only; external prediction is locked')
    if meta['source_sha256']!=audit['source_sha256'] or meta['arrays_sha256']!=sha256(reference):
        raise ValueError('Reference and optical measurement source differ')
    eligible=[w for w in audit['candidate_windows'] if w['observed_duration_s']>=config['timing_window_min_s']]
    if not eligible:raise ValueError('No chronologically first source-only projection window for this timing pilot')
    window=eligible[0];first,last=window['first_frame'],window['last_frame'];sl=slice(first,last+1)
    with np.load(reference) as data:full={k:data[k] for k in data.files}
    with np.load(measurement_audit.parent/'geometry_evidence.npz') as data:
        if not np.array_equal(full['times'],data['times']):raise ValueError('Physical source clocks differ')
        containment=data['projection_contained'][sl];activity=data['active_sensor_interval'][sl]
    assignments=cohort.get('source_plate_assignments_1based',{}).get(meta['source_original_id'],config['plate_assignment_1based'])
    sensors=[assignments['left']-1,assignments['right']-1]
    # Author annotation must agree with every optical projection in the chosen
    # interval; no nearest-COP, force allocation or half-record switch is used.
    if not all(containment[:,c,s].all() for c,s in enumerate(sensors)) or any(activity[:,i].any() for i in range(activity.shape[1]) if i not in sensors):
        raise ValueError('The source-only interval does not establish exclusive measured plate association')
    hints=audit['publisher_hints']['feet']
    if hints['foot_l']!=[assignments['left']] or hints['foot_r']!=[assignments['right']]:raise ValueError('Publisher assignment differs from registered pilot')
    times=full['times'][sl];time_keys={'times','centers','rotations','origins','joint_child_points','joint_child_axes_z','resolved_coordinates_rad_m'}
    k={key:value[sl] if key in time_keys else value for key,value in full.items()}
    dynamics=['times','centers','rotations','masses','inertias_body','gravity']
    # Differentiate on the full original motion before slicing: new eligibility
    # boundaries must not change reference acceleration or the joint prior.
    full_f,full_m,full_com=required_wrench(**{key:full[key] for key in dynamics})
    body_f,body_spin=body_demands(**{key:full[key] for key in dynamics})
    f,m,com=full_f[sl],full_m[sl],full_com[sl]
    optical_path=Path(meta['reference_ik'])/'optical_reference_audit.npz'
    with np.load(optical_path) as data:positions=data['observed'][sl];names=data['names'].tolist()
    geometry=geometry_meta=None
    if sole_regions is not None:
        sole_regions=Path(sole_regions);geometry_meta=json.loads(sole_regions.with_suffix('.json').read_text())
        if geometry_meta['reference_sha256']!=sha256(reference) or geometry_meta['arrays_sha256']!=sha256(sole_regions) or geometry_meta['no_force_or_prediction_error_read'] is not True:raise ValueError('Independent geometry binding changed')
        if geometry_meta['config_sha256']!=sha256(ROOT/'config/evalkit_x_20261122/sole_geometry.json'):raise ValueError('Registered sole construction rule changed')
        if geometry_meta.get('tracking_config_sha256')and geometry_meta['tracking_config_sha256']!=sha256(ROOT/'config/evalkit_x_20261122/sole_geometry_optical.json'):raise ValueError('Registered independent optical tracking rule changed')
        with np.load(sole_regions) as data:
            if not np.array_equal(data['times'],full['times']):raise ValueError('Sole/reference source clocks differ')
            geometry={side:data['vertices_'+side][sl] for side in ['l','r']}
    native=WrenchSeries.load(native_path)
    if native.metadata['source_sha256']!=meta['source_sha256']:raise ValueError('Native GT source changed')
    bw,height=meta['bw_N'],meta['height_m'];contacts=[];descriptions=[]
    # Fz at the optical sample is a supplied operational contact label (20 N),
    # not an estimated activity detector. Raw associated-plate noise below this
    # threshold remains in GT and full-window force scoring; it is never zeroed.
    native_indices=np.rint((times-native.times[0])*native.metadata['native_analog_rate_hz']).astype(int)
    if not np.allclose(native.times[native_indices],times,atol=1e-8,rtol=0):raise ValueError('Optical/analog sample identity failed')
    for c,(side,sensor) in enumerate(zip(['l','r'],sensors)):
        ids=[i for i,name in enumerate(names) if name.startswith(side+'_foot_')]
        if len(ids)!=8:raise ValueError('All eight independent foot markers are required by the registered region')
        marker_vertices=positions[:,ids].copy();marker_vertices[:,:,1]=0.;reference_points=marker_vertices.mean(axis=1)
        vertices=marker_vertices if geometry is None else geometry[side]
        basis=np.tile([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]],(len(times),1,1))
        active=native.force[native_indices,sensor,1]>config['contact_threshold_N']
        description=dict(id='foot_'+side,body='calcn_'+side,support='ground_plate_'+str(sensor+1),kind='foot',
            contact_type='unilateral_region',plane_normal=[0.,1.,0.],plane_point_m=[0.,0.,0.],
            assignment_evidence='author plate annotation + complete optical projection on distinct boards throughout this pilot interval',
            state_evidence='given operational contact label from associated native plate normal force >20 N; GT remains raw below threshold',
            support_region_evidence='unexpanded projections of all eight observed foot markers; declared approximation, no COP fit')
        if geometry is not None:description['support_region_evidence']=geometry_meta['geometric_approximation']+'; independent source receipt '+sha256(sole_regions.with_suffix('.json'))
        contacts.append(Contact(description,active,reference_points,basis,vertices,friction=config['friction']));descriptions.append(description)
    selected=(native.times>=times[0]-1e-9)&(native.times<=times[-1]+1e-9)
    gold=WrenchSeries(native.times[selected],native.force[selected][:,sensors],native.moment[selected][:,sensors],native.reference[selected][:,sensors],
        native.force_valid[selected][:,sensors],native.moment_valid[selected][:,sensors],descriptions,
        dict(layer='source_verified_single_plate_association_diagnostic',source_sha256=meta['source_sha256'],
             no_zeroing=True,association_not_contact_state=True,formal_qualification=False)).validate()
    gold.save(output/'measured_foot_wrenches.npz')
    # Measured-load baseline precedes any predicted load. Full fixed motion is
    # supplied to ID, with hidden filtering disabled and original force elements
    # removed by the shared bridge to prevent double counting.
    from .opensim_io import export_loads,inverse_dynamics
    import opensim as osim
    osim.Logger.removeFileSink()
    _,loads=export_loads(gold,output/'gold_loads')
    motion=reference.parent/'kinematics.mot'
    if sha256(motion)!=meta['motion_sha256']:raise ValueError('Fixed reference coordinate motion changed')
    id_times,id_labels,id_values=inverse_dynamics(meta['model'],motion,loads,output/'gold_id',[times[0],times[-1]])
    if not np.isfinite(id_values).all():raise ValueError('Measured-load ID has nonfinite results')
    indices=np.rint((times-gold.times[0])*native.metadata['native_analog_rate_hz']).astype(int)
    measured_force=gold.force[indices].sum(axis=1)
    measured_moment=np.sum(gold.moment[indices]+np.cross(gold.reference[indices]-com[:,None],gold.force[indices]),axis=1)
    save_json(output/'gold_baseline.json',dict(status='R_plus_measured_single_plate_associations_diagnostic',
        force_closure_rms_bw=float(np.sqrt(np.mean(np.sum((f-measured_force)**2,axis=1)))/bw),
        moment_closure_rms_Nm=float(np.sqrt(np.mean(np.sum((m-measured_moment)**2,axis=1)))),
        id_frames=len(id_times),id_coordinates=len(id_labels),id_finite=bool(np.isfinite(id_values).all()),
        id_loads='both measured plate wrenches at their fixed source references; original model force components removed',
        formal_record_pass=None))
    rule=config['bandwidth_rule'];analysis_times=gold.times.copy()
    # Fixed reference masks and source interval are saved before the first solve.
    given=np.stack([c.active for c in contacts],axis=1)
    analysis_index=np.minimum(np.rint((analysis_times-times[0])*250).astype(int),len(times)-1)
    registration=dict(status='diagnostic_masks_registered_before_first_X_solve',window=window,reference_sha256=sha256(reference),
        measurement_audit_sha256=sha256(measurement_audit),native_sha256=sha256(native_path),config_sha256=sha256(config_path),
        record_pass=None,event_status='source-window boundaries; complete functional events not yet certified',given_contact_label_from_GT=True,
        contact_label_is_binary_only=True,support_region='unexpanded optical-marker hull, no measurement/prediction-error fitting',
        full_original_differentiation_before_interval_slicing=True,independent_record_count=1,method_selection_performed=False,identity=identity())
    if case_registration is not None:registration['case_registration_sha256']=sha256(case_registration)
    if geometry_meta is not None:registration.update(support_region=geometry_meta['geometric_approximation'],sole_geometry_receipt_sha256=sha256(sole_regions.with_suffix('.json')),moment_prior_reference_point_unchanged=True)
    save_json(output/'registration.json',registration)
    save_contacts(contacts,times,output/'given_contacts.npz',dict(active=given))
    joint=build(k,contacts,bw,height,dict(reference_sha256=sha256(reference),full_record_differentiation=True),fixed_body_demands=(body_f[sl],body_spin[sl]))
    joint.save(output/'physical_joint_map.npz')
    if prepare_only:
        # Reuse the exact registration/contact/GT preparation without invoking
        # either a diagnostic or a candidate force solver.
        files=['registration.json','given_contacts.npz','given_contacts.json',
               'measured_foot_wrenches.npz','measured_foot_wrenches.json','gold_baseline.json']
        result=dict(status='Han_diagnostic_inputs_prepared_no_X_solve',reference_sha256=sha256(reference),
                    prepared_files_sha256={name:sha256(output/name)for name in files},
                    formal_record_qualification=False,X_prediction_performed=False)
        save_json(output/'prepared_only.json',result);return result
    physics,rf,rm=solve(times,f,m,com,contacts,bw,height);physics.save(output/'physics_only.npz')
    results=[]
    for entry in grid():
        folder=output/entry['id'];folder.mkdir();tick=time.monotonic()
        try:
            if entry['family']=='legacy':prediction,pf,pm=legacy(times,f,m,com,contacts,bw)
            else:prediction,pf,pm=solve(times,f,m,com,contacts,bw,height,entry['family'],entry['weight'],
                joint.mapping if entry['family'].startswith('minimum_joint') else None,joint.offset if entry['family'].startswith('minimum_joint') else None)
            prediction.save(folder/'prediction.npz')
            paired_gold,paired_pred=common_pair(gold,prediction,rule,bw,analysis_times)
            loaded=np.stack([np.sum(paired_gold.force[:,i]*np.array(d['plane_normal']),axis=1)>=rule['cop_min_normal_force_bw']*bw for i,d in enumerate(descriptions)],axis=1)
            spec=dict(window=np.ones(len(analysis_times),bool),contact=given[analysis_index],loaded=loaded,events=[])
            scored=score_record(paired_gold,paired_pred,spec,bw,height)
            result=dict(entry,status='diagnostic_scored',partial_metrics_pass=all(v['status']!='failed' for v in scored['metrics']),metrics=scored['metrics'],failures=scored['failures'],
                force_closure_rms_bw=float(np.sqrt(np.mean(np.sum(pf**2,axis=1)))/bw),moment_closure_rms_Nm=float(np.sqrt(np.mean(np.sum(pm**2,axis=1)))),
                formal_record_pass=None,events='peak/impulse complete events not qualified; no claim of record pass',elapsed_s=time.monotonic()-tick)
            save_json(folder/'diagnostic.json',result)
        except Exception as exc:
            result=dict(entry,status='pipeline_failure',error=type(exc).__name__+': '+str(exc),formal_record_pass=None,elapsed_s=time.monotonic()-tick)
            save_json(folder/'failure.json',result)
        results.append(result);save_json(output/'pilot.json',dict(status='Han_development_diagnostic_not_formal_acceptance',results=results,
            candidates_expected=13,complete_grid=len(results)==13,source_original_id=meta['source_original_id'],window=window,
            numerical_record_pass=None,formal_groups_passed=0,method_selection_performed=False,external_prediction=False,
            limitations=['only first source-audited timing interval; full original-record qualification and events pending',
                'marker-hull support region is an explicit approximation' if geometry_meta is None else geometry_meta['geometric_approximation'],
                'given contact labels are supplied from measured forces; not end-to-end contact estimation'],
            identity=identity(),elapsed_s=time.monotonic()-started))
        print(json.dumps({k:result[k] for k in ['id','status','elapsed_s']}),flush=True)
    return dict(configurations=len(results),completed=sum(x['status']=='diagnostic_scored' for x in results),formal_record_pass=None)
