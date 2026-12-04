"""Explicit K4 fitting entry. Only D and declared model/configuration are read."""
import json
from pathlib import Path
import numpy as np
from .config import ROOT,digest
from .motion import load
from .fixed_geometry import build


def model_fk(model_path,labels,coordinates,assemble=True,return_coordinates=False,direct_couplers=False):
    import opensim as osim
    import biomech
    model=osim.Model(str(model_path));state=model.initSystem();points=[];consistent=[]
    if direct_couplers:
        from .constraints import couplers,synchronize
        bindings=couplers(model,state)
    for row in coordinates:
        biomech._set(model,state,labels,row)
        if direct_couplers:synchronize(state,bindings)
        elif assemble:model.assemble(state)
        model.realizePosition(state)
        points.append([biomech._child_origin(model,state,joint) for joint,_,_ in biomech.MARKERS.values()])
        consistent.append([model.getCoordinateSet().get(name).getValue(state)*(180/np.pi if model.getCoordinateSet().get(name).getMotionType()==1 else 1) for name in labels])
    result=(np.asarray(points),[source for _,_,source in biomech.MARKERS.values()])
    return (*result,np.asarray(consistent)) if return_coordinates else result


def write_coordinates(path,times,labels,coordinates):
    import opensim as osim
    table=osim.TimeSeriesTable();table.setColumnLabels(list(labels))
    for t,row in zip(times,coordinates):table.appendRow(float(t),osim.RowVector(row.tolist()))
    table.addTableMetaDataString('inDegrees','yes');osim.STOFileAdapter.write(table,str(path))


def resample_native(times,labels,coordinates,rate=100.,clock_policy="uniform_endpoint"):

    """Preserve native samples as targets, unwrap only the free heading chart.

    Use a uniform grid including both boundaries. Actual spacing is recorded;
    no endpoint extrapolation or time shift is introduced.
    """
    data=np.array(coordinates,copy=True)
    if 'pelvis_rotation' in labels:
        j=list(labels).index('pelvis_rotation');data[:,j]=np.rad2deg(np.unwrap(np.deg2rad(data[:,j])))
    n=max(1,int(round((times[-1]-times[0])*rate)))
    if clock_policy=='uniform_endpoint':new=np.linspace(times[0],times[-1],n+1)
    elif clock_policy=='native_multiple':
        from .resampling.clock import native_multiple_clock
        new,_=native_multiple_clock(times,rate)
    else:raise ValueError('Unknown export clock policy')
    return new,np.stack([np.interp(new,times,c) for c in data.T],1)


def fit(run,work,mass,floor,config,*,fixed_model=None):
    import biomech
    settings=json.loads(Path(config).read_text()) if not isinstance(config,dict) else dict(config)
    if settings.get('version')=='k4-candidate-pool-1':
        if fixed_model is not None:raise ValueError('Fixed actor model requires a k5 candidate pool')
        from .candidate_pool import fit as fit_pool
        return fit_pool(run,work,mass,floor,settings)
    expected='k4-fit-1' if fixed_model is None else 'k5-fit-1'
    if settings.get('version')!=expected:raise ValueError('Unsupported K4 fit configuration')
    if fixed_model is not None:
        from .actor_prior.fitting import validate_settings
        validate_settings(settings)
    if settings.get('solver') not in ('nominal_model_marker_IK','direction_position_refinement'):
        raise ValueError('Unsupported K4 solver')
    if settings.get('trajectory_refinement') and settings['solver']!='direction_position_refinement':
        raise ValueError('Trajectory refinement requires the direction-position native seed')
    if settings.get('trajectory_kinematic_domain') and not settings.get('trajectory_refinement'):
        raise ValueError('Post-seed domain requires an explicit trajectory refinement')
    if settings.get('root_policy') not in ('IK','input_hip_midpoint'):
        raise ValueError('Unsupported K4 root policy')
    if settings.get('hip_rotation_resampling') and settings.get('postprocess')!='native_preserving':
        raise ValueError('Hip joint interpolation requires native-preserving postprocessing')
    if settings.get('rotation_resampling'):
        if settings.get('hip_rotation_resampling') or settings.get('postprocess')!='native_preserving' or settings['rotation_resampling']!='whole_body_so3':
            raise ValueError('Select one explicit native-preserving rotation resampling policy')
    clock_policy=settings.get('export_clock','uniform_endpoint')
    if clock_policy not in ('uniform_endpoint','native_multiple'):raise ValueError('Unknown export clock policy')
    if clock_policy=='native_multiple' and settings.get('postprocess')!='native_preserving':raise ValueError('Native-knot export requires native-preserving postprocessing')
    motion=load(run,settings.get('method'),config=ROOT/'config/evalkit_k4_20261117/input.json')
    out=Path(work);out.mkdir(parents=True,exist_ok=True)
    key={'inputs':motion.provenance['inputs'],'config':settings,'mass_kg':mass,'floor_m':floor,
         'model_sha256':digest(biomech.MODEL),'implementation':{str(p.relative_to(Path(__file__).parent)):digest(p) for p in sorted(Path(__file__).parent.rglob('*.py'))},
         'input_config_sha256':digest(ROOT/'config/evalkit_k4_20261117/input.json'),
         'biomech_sha256':digest(biomech.__file__)}
    rom=None
    if fixed_model is not None:
        from .actor_prior.fitting import identity as actor_identity
        key['actor_prior']=actor_identity(fixed_model,motion.method)
        if fixed_model['contract'].get('rom'):
            from ..rom.constraint import RomConstraint,implementation as rom_implementation
            rom=RomConstraint.from_contract(fixed_model['contract'])
            key['rom_implementation']=rom_implementation()
    receipt_path=out/'receipt.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['key']!=key:raise ValueError('K4 cache identity changed; use a new output directory')
        with np.load(out/'fit.npz') as z:return {**{k:z[k] for k in z.files},'receipt':receipt}
    if fixed_model is not None:
        from .actor_prior.fitting import prepare_solve_model
        geometry=prepare_solve_model(out/'model.osim',motion,fixed_model)
    else:geometry=build(motion,out/'model.osim',mass,settings['independent_geometry'],settings.get('marker_registration','legacy'),settings.get('joint_centres','scaled_asset'),settings.get('shoulder_width_source','declared_or_observed'),settings.get('position_trunk_strategy','model_prior'),settings.get('foot_geometry','scaled_asset'))
    if settings.get('diagnostic_domain') and settings.get('kinematic_domain'):raise ValueError('Select one explicit model domain')
    initialization_settings=settings.get('initialization');initialization_clipping=None
    if fixed_model is not None and initialization_settings:
        from .actor_prior.fitting import clip_search
        initialization_settings,initialization_clipping=clip_search(initialization_settings,out/'model.osim')
    model_domain=settings.get('kinematic_domain',settings.get('diagnostic_domain'))
    if model_domain:
        from .diagnostic_domain import apply
        domain=apply(out/'model.osim',model_domain)
        geometry['diagnostic_domain']=domain
        for name,change in domain['changes'].items():
            geometry['joint_domain'][name].update(locked=change['locked_after'],range_native=change['range_native_after'])
        geometry['joint_domain_source']='Original asset plus recorded diagnostic lock/range interventions'
    if settings.get('kinematic_coupling'):
        if not settings.get('kinematic_domain'):raise ValueError('Coupling extension requires independent model domain')
        from .coupling_extension import apply as extend_coupling
        geometry['coupling_extension']=extend_coupling(out/'model.osim',settings['kinematic_coupling'])
    if settings.get('position_foot_geometry'):
        if settings.get('marker_registration')!='owned_joint_frame':
            raise ValueError('Estimated foot endpoints require owned-frame marker registration')
        import shutil
        from .position_foot_geometry import apply as calibrate_foot
        shutil.copyfile(out/'model.osim',out/'model_before_position_foot.osim')
        foot=calibrate_foot(out/'model.osim',motion,settings['position_foot_geometry'])
        geometry['position_foot_geometry']=foot
        if 'measurements_after' in foot:geometry['after']=foot['measurements_after']
    points,names,fps=motion.legacy()
    biomech.write_trc(points,names,fps,out/'markers.trc')
    weights={n:w for n,w in biomech.WEIGHTS.items() if n in biomech.MARKERS or n in geometry['registered_axial_markers']}
    (out/'ik').mkdir(exist_ok=True)
    initialization=None
    if settings.get('initialization'):
        import shutil
        from .initialization import run as initialize
        selected,initialization=initialize(out/'model.osim',out/'markers.trc',points,names,motion.times,
                                           weights,out/'initialization',initialization_settings)
        if initialization_clipping is not None:initialization['actor_domain_clipping']=initialization_clipping
        for path in selected.iterdir():
            if path.is_file():shutil.copyfile(path,out/'ik'/path.name)
    else:
        biomech.inverse_kinematics(out/'model.osim',out/'markers.trc',out/'ik/ik.mot',0.,(len(points)-1)/fps,weights)
    nt,labels,native=biomech.read_storage(out/'ik/ik.mot')
    from .timebase import native_clock
    nt,clock_receipt=native_clock(nt,motion.times)
    refinement=None
    if settings['solver']=='direction_position_refinement':
        from .refinement import refine
        if len(nt)!=len(points) or not np.allclose(nt,np.arange(len(points))/fps,atol=1e-6):
            raise ValueError('Native IK/input clocks differ')
        body_targets={};body_target_receipt={'status':'not_requested'}
        if settings['refinement'].get('native_frame_weight',0):
            from .body_frames import targets
            body_targets,body_target_receipt=targets(motion)
        native,refinement=refine(out/'model.osim',labels,native,points,names,settings['refinement'],body_targets,times=motion.times,rom=rom)
        refinement['body_target_source']=body_target_receipt
        if settings.get('trajectory_refinement'):
            if body_targets:raise ValueError('Trajectory objective has no native body-frame targets; select a compatible configuration')
            from .trajectory import refine as refine_trajectory
            write_coordinates(out/'coordinates_before_trajectory.mot',nt,labels,native)
            if settings.get('trajectory_kinematic_domain'):
                import shutil
                from .diagnostic_domain import apply as apply_trajectory_domain
                shutil.copyfile(out/'model.osim',out/'model_before_trajectory.osim')
                domain=apply_trajectory_domain(out/'model.osim',settings['trajectory_kinematic_domain'])
                before,_=model_fk(out/'model_before_trajectory.osim',labels,native,direct_couplers=True)
                after,_=model_fk(out/'model.osim',labels,native,direct_couplers=True)
                np.testing.assert_allclose(after,before,atol=1e-9,rtol=0)
                geometry['trajectory_domain']=domain
                for name,change in domain['changes'].items():
                    geometry['joint_domain'][name].update(locked=change['locked_after'],range_native=change['range_native_after'])
                geometry['joint_domain_source']='Initial declared domain plus explicit post-seed trajectory range intervention; seed FK checked unchanged'
            observed=np.array(points,copy=True)
            for n in motion.legacy_prior_names():
                if n in names:observed[:,names.index(n)]=np.nan
            native,candidate,trajectory=refine_trajectory(out/'model.osim',labels,native,observed,names,motion.times,settings['trajectory_refinement'],rom=rom)
            write_coordinates(out/'coordinates_trajectory_candidate.mot',nt,labels,candidate)
            (out/'trajectory_refinement.json').write_text(json.dumps(trajectory,indent=2)+'\n')
        write_coordinates(out/'coordinates_refined_native.mot',nt,labels,native)
        (out/'refinement.json').write_text(json.dumps(refinement,indent=2)+'\n')
    rotation_resampling=None;export_clock_receipt={'policy':clock_policy}
    if settings.get('postprocess','legacy_lowpass')=='native_preserving':
        minimum_rate=float(settings.get('resample_min_rate_hz',100.))
        times,coordinates=resample_native(nt,labels,native,minimum_rate,clock_policy)
        if clock_policy=='native_multiple':
            from .resampling.clock import native_multiple_clock
            _,export_clock_receipt=native_multiple_clock(nt,minimum_rate)
        if settings.get('hip_rotation_resampling'):
            if settings['hip_rotation_resampling']!='joint_slerp':raise ValueError('Unknown hip resampling policy')
            from .rotation_resampling import hip_slerp
            coordinates,rotation_resampling=hip_slerp(out/'model.osim',labels,native,nt,times,coordinates)
        elif settings.get('rotation_resampling')=='whole_body_so3':
            from .resampling import interpolate_rotations
            coordinates,rotation_resampling=interpolate_rotations(out/'model.osim',labels,native,nt,times,coordinates,
                                                                  settings.get('rotation_fallback','linear_coordinates'))
    else:
        if refinement is not None:raise ValueError('Refined coordinates require explicit native-preserving resampling')
        times,labels,coordinates=biomech.write_coordinates(out/'ik/ik.mot',out/'coordinates.mot')
    path_receipt=None
    if settings.get('coordinated_path'):
        if settings.get('postprocess')!='native_preserving' or clock_policy!='native_multiple':
            raise ValueError('Coordinated path requires exact native-knot export')
        if settings.get('constraint_policy')!='direct_couplers':
            raise ValueError('Coordinated path requires explicit direct couplers')
        from .resampling.coordinated import refine_path
        before_path=coordinates.copy()
        coordinates,path_receipt=refine_path(out/'model.osim',labels,native,nt,coordinates,times,motion,settings['coordinated_path'],rom=rom)
        np.savez_compressed(out/'interpolation_before_coordination.npz',times=times,labels=labels,coords=before_path)
        (out/'coordinated_path.json').write_text(json.dumps(path_receipt,indent=2)+'\n')
    from .output import write_output
    values,head_definition,native_frames_result=write_output(motion,out,labels,coordinates,times,settings)
    consistent=values['coords']
    actor_gate=None
    if fixed_model is None:
        from .original_domain import assess as assess_original_domain
        original_domain=assess_original_domain(biomech.MODEL,labels,consistent)
    else:
        from .actor_prior.fitting import gate
        original_domain={'status':'not_applicable','reason':'fixed actor model; contract gate replaces base-asset diagnostics'}
        actor_gate=gate(out/'model.osim',labels,consistent,key['actor_prior'],fixed_model['receipt']['contract']['path'])
        (out/'actor_prior_gate.json').write_text(json.dumps(actor_gate,indent=2,allow_nan=False)+'\n')
    (out/'original_domain_diagnostics.json').write_text(json.dumps(original_domain,indent=2)+'\n')
    receipt={'original_domain_diagnostics':original_domain,'key':key,'version':settings['version'],'geometry':geometry,
             'scope':'constraint-consistent body FK and optional attached head/neck FK; native rotations reported separately',
             'head_neck_model':head_definition,
             'kinematic_only':True,'force_eligible':False,'clock_origin_s':float(motion.times[0]),
             'input_rig_status':motion.provenance['input_geometry'],
             'coordinate_contract':'coordinates.mot satisfies declared model constraints; pre-root and pre-constraint coordinates preserved separately',
             'constraint_policy':settings.get('constraint_policy','assembly'),
             'resampling':settings.get('postprocess','legacy_lowpass'),
             'rotation_resampling':rotation_resampling,'export_clock':export_clock_receipt,
             'coordinated_path':None if path_receipt is None else {k:v for k,v in path_receipt.items() if k!='frames'},
             'root_policy':settings['root_policy'],'refinement_ran':refinement is not None,
             'initialization':initialization,
             'output_dt_s':float(np.median(np.diff(times))),
             'clock_boundary_roundoff_s':1e-9,
             'native_clock':clock_receipt,
             'input_fidelity_scope':'Per-input-point engineering fidelity; separate from independent end-to-end accuracy',
             'native_head_thorax_scope':native_frames_result.get('scope',native_frames_result.get('reason'))}
    if actor_gate is not None:receipt['actor_prior_gate']=actor_gate
    receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
    return {**values,'receipt':receipt}
