#!/usr/bin/env python
"""Check published common OSIM/coordinate sources with Nimble and OpenSim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'utils'),str(ROOT/'utils/motiogen')]
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.provided_motion import read_coordinates,linear_coupling_evidence,native_oracle_aliases
from motiogen.evalkit.alignment.provided_joint import dependent_source_joints


def register(config,output):
    import opensim as osim
    from osim_alignment import environment
    cfg=json.loads(config.read_text());archive=asset(cfg['archive']);objects=[]
    folder=output.with_name(output.stem+'_sources');folder.mkdir(parents=True,exist_ok=False)
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',Path(cfg['native_python']),
           ROOT/'utils/motiogen/evalkit/k/constraints.py'}
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    for site in Path(cfg['native_python']).parent.parent.glob('lib/python*/site-packages'):
        for package in ('nimblephysics','nimblephysics_libs'):
            paths.update(p for p in (site/package).rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    osim.Logger.setLevelString('error')
    with zipfile.ZipFile(archive['path']) as z:
        native_models=sorted(n for n in z.namelist() if '/OpenSimData/Mocap/Model/' in n and n.endswith('_scaled.osim'))
        for member in native_models:
            subject=member.split('/')[1];out=folder/subject;out.mkdir();p=out/Path(member).name;p.write_bytes(z.read(member));paths.add(p)
            model=osim.Model(str(p));state=model.initSystem();cs=model.getCoordinateSet()
            motion_types={cs.get(i).getName():int(cs.get(i).getMotionType()) for i in range(cs.getSize())}
            coords={cs.get(i).getName():{'motion_type':int(cs.get(i).getMotionType()),
                'locked':bool(cs.get(i).getLocked(state)),'dependent':bool(cs.get(i).isDependent(state)),
                'range':[float(cs.get(i).getRangeMin()),float(cs.get(i).getRangeMax())]} for i in range(cs.getSize())}
            affine=[]
            for c in ET.parse(p).getroot().iter('CoordinateCouplerConstraint'):
                drivers=c.findtext('independent_coordinate_names','').split()
                coeff=c.findtext('coupled_coordinates_function/LinearFunction/coefficients','').split()
                if len(drivers)!=1 or len(coeff)!=2 or float(c.findtext('scale_factor','1'))!=1:
                    raise ValueError('Source coupler requires an independently verified precision propagation')
                affine.append((c.findtext('dependent_coordinate_name').strip(),drivers[0],*map(float,coeff)))
            aliased,aliases=native_oracle_aliases(p.read_bytes());oracle=out/'native_oracle_names.osim';oracle.write_bytes(aliased);paths.add(oracle)
            prefix=member.split('/OpenSimData/')[0]+'/OpenSimData/Mocap/IK/'
            motions=[]
            for name in sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith('.mot')):
                path=out/Path(name).name;path.write_bytes(z.read(name));paths.add(path)
                parsed=read_coordinates(path.read_text(),motion_types)
                evidence=linear_coupling_evidence(parsed,affine)
                if not all(e['passed'] for e in evidence):raise ValueError('Original source dependent coordinates violate source model coupling: '+name)
                # Trace the publisher's IK setup back to the same actor model.
                candidates=[n for n in z.namelist() if n.startswith(prefix) and n.endswith('.xml') and Path(n).stem.startswith(path.stem+'_')]
                setups=[]
                for setup in candidates:
                    xml=ET.fromstring(z.read(setup));models=[s.text.strip() for s in xml.iter('model_file') if s.text]
                    if models:
                        if any(Path(s.replace('\\','/')).name!=p.name for s in models):raise ValueError('Source action uses a different actor model')
                        subjects=[part for s in models for part in s.replace('\\','/').split('/') if re.fullmatch(r'subject\d+',part)]
                        if any(s!=subject for s in subjects):raise ValueError('Published IK setup refers to another source actor')
                        dest=out/Path(setup).name;dest.write_bytes(z.read(setup));paths.add(dest);setups.append(asset(dest))
                if not setups:raise ValueError('Missing published per-action actor binding: '+name)
                motions.append({'source_member':name,'source':asset(path),'frames':len(parsed['times']),'setups':setups,
                                'original_dependent_coordinate_evidence':evidence})
            if len(motions)<2:raise ValueError('Cross-action source coverage missing')
            objects.append({'actor_id':'opencap/'+subject,'source_model_member':member,'model':asset(p),'motions':motions,
                'oracle_alias_model':asset(oracle),'oracle_aliases':aliases,'source_affine_couplers':affine,
                'motion_types':motion_types,'coordinates':coords,
                'bodies':[model.getBodySet().get(i).getName() for i in range(model.getBodySet().getSize())],
                'gravity_m_s2':[model.getGravity().get(i) for i in range(3)],
                'head_neck_observation':'No independent head/neck coordinates in this provided model; not complete head kinematics'})
    refs=[asset(p) for p in sorted(paths)]+[archive];snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.relative_to(ROOT).parts[0] in ('utils','python','config'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'schema':'provided-OSIM-source-alignment-v1','config':cfg,'objects':objects,'identity':refs,
        'environment':environment(),'reference_origin':'Publisher Mocap branch scaled model and original IK coordinates; video predictions are separate dataset channels, not gold anatomical truth',
        'data_use':'Models and source tables newly registered; no actor calibration or K-derived reference',
        'k_fit_used':False,'k2_0_allowed':False})
    print('registered',len(objects),'actors',sum(len(o['motions']) for o in objects),'actions',flush=True)


def checked(path,native=False):
    r=json.loads(path.read_text())
    if native:
        if Path(sys.executable).resolve()!=Path(r['config']['native_python']).resolve():raise ValueError('Wrong registered Nimble environment')
    else:
        from osim_alignment import environment
        if environment()!=r['environment']:raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def native(registration,output):
    import nimblephysics as nimble
    r=checked(registration,True);output.mkdir(parents=True,exist_ok=False);results=[]
    for obj in r['objects']:
        source=nimble.biomechanics.OpenSimParser.parseOsim(obj['model']['path'],ignoreGeometry=True);skel=source.skeleton
        oracle=nimble.biomechanics.OpenSimParser.parseOsim(obj['oracle_alias_model']['path'],ignoreGeometry=True).skeleton
        original_bodies=obj['bodies'];oracle_dofs=[d.getName() for d in oracle.getDofs()]
        declared_joints=dependent_source_joints(obj['model']['path'],['patella_r','patella_l'])
        body_alias=lambda name:obj['oracle_aliases'].get(name,name)
        if {oracle.getBodyNode(i).getName() for i in range(oracle.getNumBodyNodes())}!={body_alias(n) for n in original_bodies}:
            raise ValueError('Independent oracle dropped or added source bodies')
        dofs=[d.getName() for d in skel.getDofs()];bodies=[skel.getBodyNode(i).getName() for i in range(skel.getNumBodyNodes())]
        joint_types=[skel.getJoint(d.getJointName()).getType() for d in skel.getDofs()]
        paths=[]
        for motion in obj['motions']:
            table=nimble.biomechanics.OpenSimParser.loadMot(skel,motion['source']['path'])
            poses=np.asarray(table.poses).T;times=np.asarray(table.timestamps)
            if len(poses)!=motion['frames']:raise ValueError('Native decoder dropped source frames')
            original=read_coordinates(Path(motion['source']['path']).read_text(),obj['motion_types'])
            expanded=original['coordinates'][:,[original['names'].index(n) for n in oracle_dofs]].copy()
            for dependent,independent,slope,intercept in obj['source_affine_couplers']:
                expanded[:,oracle_dofs.index(dependent)]=slope*expanded[:,oracle_dofs.index(independent)]+intercept
            ids=(np.arange(len(poses)) if r['config'].get('source_frame_policy')=='all' else
                 np.unique(np.linspace(0,len(poses)-1,min(len(poses),r['config']['frames_per_motion']),dtype=int)))
            frames=[];raw_frames=[]
            for q in poses[ids]:
                skel.setPositions(q);frames.append(np.stack([skel.getBodyNode(n).getWorldTransform().matrix() for n in bodies]))
            for q in expanded[ids]:
                oracle.setPositions(q)
                if not np.array_equal(np.asarray(oracle.getPositions()),q):raise ValueError('Native reference changed prescribed source coordinates')
                raw_frames.append(np.stack([oracle.getBodyNode(body_alias(n)).getWorldTransform().matrix() for n in original_bodies]))
            sdk_frames=np.array(raw_frames);raw_frames=sdk_frames.copy()
            prescribed={n:expanded[ids,i] for i,n in enumerate(oracle_dofs)}
            for joint in declared_joints:
                raw_frames[:,original_bodies.index(joint.child)]=(sdk_frames[:,original_bodies.index(joint.parent)]
                                                                 @joint.relative(prescribed))
            path=output/(obj['actor_id'].replace('/','__')+'__'+Path(motion['source']['path']).stem+'.npz')
            np.savez_compressed(path,poses=poses[ids],times=times[ids],indices=ids,frames=frames,
                source_coordinate_frames=raw_frames,sdk_source_coordinate_frames=sdk_frames,
                names=np.asarray(dofs),bodies=np.asarray(bodies),joint_types=np.asarray(joint_types))
            paths.append({'source':motion['source'],'fixture':asset(path),'frames':len(ids)})
        result={'actor_id':obj['actor_id'],'model':obj['model'],'motions':paths,
                'native_omitted_bodies':sorted(set(original_bodies)-set(bodies)),
                'complete_reference_bodies':original_bodies,'oracle_alias_model':obj['oracle_alias_model']};results.append(result)
        print(json.dumps({'actor':obj['actor_id'],'native_actions':len(paths),'native_frames':sum(p['frames'] for p in paths)}),flush=True)
    checked(registration,True);write_new(output/'index.json',{'registration':asset(registration),'actors':results,'k_fit_used':False})


def validate(registration,fixtures,output):
    import opensim as osim
    from motiogen.evalkit.k.constraints import couplers,synchronize
    from motiogen.evalkit.alignment.native import _transforms
    from motiogen.evalkit.alignment.transforms import errors,numerical_precision
    r=checked(registration);native=json.loads((fixtures/'index.json').read_text())
    if native['registration']!=asset(registration):raise ValueError('Native fixture belongs to another registration')
    output.mkdir(parents=True,exist_ok=False);results=[];precision=numerical_precision(**r['config']['numerical_budget']);osim.Logger.setLevelString('error')
    for obj in r['objects']:
        supplied=next(o for o in native['actors'] if o['actor_id']==obj['actor_id']);model=osim.Model(obj['model']['path']);state=model.initSystem()
        cs=model.getCoordinateSet();coupling=couplers(model,state);dependent={c.getName() for c,_,_ in coupling};rows=[]
        for entry in supplied['motions']:
            verify_asset(entry['fixture']);source=read_coordinates(Path(entry['source']['path']).read_text(),obj['motion_types'])
            with np.load(entry['fixture']['path']) as z:a={k:z[k] for k in z.files}
            ids=a['indices'];native_names=a['names'].tolist();bodies=a['bodies'].tolist()
            if set(source['names'])-set(obj['motion_types']):raise ValueError('Unexpected source coordinates')
            missing=set(obj['motion_types'])-set(source['names'])
            if missing-dependent:raise ValueError('Missing independently prescribed source coordinates')
            mapping=[source['names'].index(n) for n in native_names]
            differences=abs(source['coordinates'][ids][:,mapping]-a['poses'])
            coordinate_error=float(differences.max())
            # loadMot goes through ball space, then chooses a principal Euler
            # branch. Do not use its rewritten q for source ranges/locks/ROM.
            chart=np.array([t in ('EulerJoint','EulerFreeJoint') and obj['motion_types'][n]==1
                            for t,n in zip(a['joint_types'],native_names)])
            unchanged_error=float(differences[:,~chart].max(initial=0))
            branch_fields=[n for i,n in enumerate(native_names) if differences[:,i].max()>precision.rotation_rad]
            clock_error=float(np.max(abs(source['times'][ids]-a['times'])))
            pred=[];fs={n:model.getBodySet().get(n) for n in obj['bodies']}
            for q in source['coordinates'][ids]:
                for name,value in zip(source['names'],q):cs.get(name).setValue(state,float(value),False)
                synchronize(state,coupling);model.realizePosition(state);pred.append(_transforms(fs,state))
            p,rot=errors(np.asarray(pred)[:,[obj['bodies'].index(n) for n in bodies]],a['frames'],precision)
            raw_p,raw_rot=errors(np.asarray(pred),a['source_coordinate_frames'],precision)
            sdk_p,sdk_rot=errors(np.asarray(pred),a['sdk_source_coordinate_frames'],precision)
            passed=(np.all(p<=precision.translation_m) and np.all(rot<=precision.rotation_rad)
                    and np.all(raw_p<=precision.translation_m) and np.all(raw_rot<=precision.rotation_rad)
                    and unchanged_error<=precision.rotation_rad and clock_error==0)
            rows.append({'source':entry['source'],'status':'passed' if passed else 'failed','frames':len(ids),'source_frames':len(source['times']),
                'translation_max_m':float(p.max()),'rotation_max_rad':float(rot.max()),'coordinate_decode_max_difference':coordinate_error,
                'exact_source_coordinate_FK_translation_max_m':float(raw_p.max()),
                'exact_source_coordinate_FK_rotation_max_rad':float(raw_rot.max()),
                'unrepaired_native_SDK_translation_max_m':float(sdk_p.max()),
                'unrepaired_native_SDK_rotation_max_rad':float(sdk_rot.max()),
                'unrepaired_native_SDK_full_body_passed':bool(np.all(sdk_p<=precision.translation_m) and np.all(sdk_rot<=precision.rotation_rad)),
                'non_Euler_coordinate_decode_max_difference':unchanged_error,
                'native_Euler_branch_changed_fields':branch_fields,
                'native_loader_raw_coordinate_preservation_passed':coordinate_error<=precision.rotation_rad,
                'range_lock_ROM_coordinate_source':'Original typed source table, never native loader principal Euler chart',
                'clock_max_difference_s':clock_error,'expanded_source_dependent_coordinates':sorted(missing)})
        result={'actor_id':obj['actor_id'],'model':obj['model'],'status':'passed' if all(x['status']=='passed' for x in rows) else 'failed',
            'motions':rows,'precision':vars(precision),'same_source_model_all_actions':True,'body_names':obj['bodies'],
            'reference_native_omitted_bodies':supplied['native_omitted_bodies'],
            'reference_full_body_repair':'Reversible identifier-only oracle alias retains all 22 source bodies. Two dependent patella transforms always use the independent source cubic system and endpoint-linear extrapolation; unmodified SDK errors are retained separately. Source actor model unchanged.',
            'scope':'Published common-model and typed-coordinate semantics only; no independent measured anatomy, optical uncertainty, approved new ROM or added head/neck qualification',
            'k_fit_used':False,'A_passed':False,'k2_0_allowed':False}
        path=output/(obj['actor_id'].replace('/','__')+'.json');write_new(path,result)
        summary={'actor_id':obj['actor_id'],'status':result['status'],'actions':len(rows),'frames':sum(x['frames'] for x in rows),
            'translation_max_m':max(x['translation_max_m'] for x in rows),'rotation_max_rad':max(x['rotation_max_rad'] for x in rows),'result':asset(path)}
        results.append(summary);print(json.dumps(summary),flush=True)
    checked(registration);write_new(output/'index.json',{'registration':asset(registration),'actors':results,
        'source_coordinate_mapping_passed':all(x['status']=='passed' for x in results),'A_passed':False,'k2_0_allowed':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['register','native','validate'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--fixtures',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='native':native(a.registration.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.fixtures.resolve(),a.output.resolve())
