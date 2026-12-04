#!/usr/bin/env python
"""Verify dataset definitions with their own source motion, excluding agent rigs."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());inventory=json.loads((ROOT/cfg['han_inventory']).read_text())
    archives=[asset(Path(cfg['bvh_root'])/n) for n in cfg['archives']];han=[]
    for row in inventory['records']:
        source=asset(Path(cfg['han_root'])/row['source_file'])
        if source['sha256']!=row['source_sha256']:raise ValueError('Original B3D identity changed')
        han.append({'subject':row['subject'],'source':source,'expected_embedded_kinematics_sha256':row['models']['kinematics']['sha256']})
    paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',ROOT/cfg['han_inventory'],Path(cfg['han_python'])}
    paths.add(ROOT/'utils/motiogen/evalkit/k/constraints.py')
    if cfg.get('reuse_native_receipt'):
        receipt_path=ROOT/cfg['reuse_native_receipt'];paths.add(receipt_path)
        prior=json.loads(receipt_path.read_text());paths.add(Path(prior['registration']['path']))
        for row in prior['rows']:paths.update([Path(row['embedded_model']['path']),Path(row['states']['path'])])
    paths.update((ROOT/'utils/motiogen/evalkit/alignment').glob('*.py'))
    paths.update([ROOT/'utils/motion_retarget/bvh.py',ROOT/'utils/motion_retarget/rotations.py'])
    site=Path(cfg['han_python']).parent.parent/'lib/python3.10/site-packages'
    for package in ('nimblephysics','nimblephysics_libs'):
        paths.update(p for p in (site/package).rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    refs=[asset(p) for p in sorted(paths)]+archives+[r['source'] for r in han]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix in ('.py','.json'):
            dst=snapshot/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
    write_new(output,{'config':cfg,'identity':refs,'environment':environment(),'archives':archives,'han':han,
        'agent_generated_models_are_references':False,'data_use':'Development. Existing source exposure retained; Television is already K4-exposed. Raw model extraction is source provenance, not anatomical ground truth.',
        'k_fit_used':False,'k2_0_allowed':False})


def checked(registration,native=False):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if native:
        if Path(sys.executable).resolve()!=Path(r['config']['han_python']).resolve():raise ValueError('Wrong native B3D environment')
    elif environment()!=r['environment']:raise ValueError('Wrong registered OpenSim environment')
    for ref in r['identity']:verify_asset(ref)
    return r


def inspect_archive(job):
    from motiogen.evalkit.alignment.source_consistency import inspect_bvh
    archive,bound,output=job;rows=[]
    with zipfile.ZipFile(archive['path']) as z:
        for member in sorted(n for n in z.namelist() if n.lower().endswith('.bvh')):
            raw=z.read(member);parts=Path(member).parts
            # Preserve source namespaces; do not infer cross-task human aliases.
            label='/'.join(parts[:3]) if parts[0]=='Television_AssemblyPackaging' else '/'.join(parts[:2])
            row={'member':member,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'source_namespace':label}
            try:row.update(inspect_bvh(raw,bound))
            except (ValueError,IndexError,KeyError) as exc:row.update(source_encoding_valid=False,error=str(exc))
            rows.append(row)
    path=Path(output)/(Path(archive['path']).stem+'.json')
    write_new(path,{'archive':archive,'records':rows,'agent_generated_model_used':False,'actor_A_qualified':False})
    return {'archive':archive,'result':asset(path),'records':len(rows),
        'readable':sum(r['source_encoding_valid'] for r in rows),
        'fixed_effective':sum(r.get('fixed_effective_geometry_within_arithmetic_check',False) for r in rows),
        'header_matches':sum(r.get('header_matches_effective_geometry_within_arithmetic_check',False) for r in rows)}


def bvh(registration,output):
    from motiogen.evalkit.alignment.transforms import numerical_precision
    r=checked(registration);output.mkdir(parents=True,exist_ok=False)
    precision=numerical_precision(**r['config']['engineering_precision'])
    with ProcessPoolExecutor(max_workers=r['config']['workers']) as pool:
        results=list(pool.map(inspect_archive,[(a,precision.translation_m,str(output)) for a in r['archives']]))
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'index.json',{'registration':asset(registration),'archives':results,'precision':vars(precision),
        'scope':'Raw source definition/motion coherence; numerical checks remain engineering evidence. Different self-consistent rigs do not establish a shared natural actor.',
        'actor_A_qualified':False,'k2_0_allowed':False})
    print(json.dumps(results),flush=True)


def han_native(registration,output):
    r=checked(registration,native=True)
    import nimblephysics as nimble
    output.mkdir(parents=True,exist_ok=False);rows=[]
    for entry in r['han']:
        source=entry['source'];subject=nimble.biomechanics.SubjectOnDisk(source['path'])
        passes={str(subject.getProcessingPassType(i)).split('.')[-1]:i for i in range(subject.getNumProcessingPasses())}
        kin=passes['KINEMATICS'];tag=entry['subject']+'_'+Path(source['path']).stem;folder=output/tag;folder.mkdir()
        text=subject.getOpensimFileText(kin);raw=text.encode();model=folder/'embedded.osim';model.write_bytes(raw)
        same=hashlib.sha256(raw).hexdigest()==entry['expected_embedded_kinematics_sha256']
        skel=subject.readSkel(kin,ignoreGeometry=True)
        dofs=[dof.getName() for dof in skel.getDofs()]
        bodies=[skel.getBodyNode(i).getName() for i in range(skel.getNumBodyNodes())]
        trials=sorted(range(subject.getNumTrials()),key=subject.getTrialName)[:r['config']['trials_per_source']]
        poses=[];frames=[];labels=[];stored_errors=[]
        joints=[skel.getJoint(i) for i in range(skel.getNumJoints())]
        for trial in trials:
            count=subject.getTrialLength(trial)
            indices=np.unique(np.linspace(0,count-1,min(count,r['config']['frames_per_trial']),dtype=int))
            for index in indices:
                f=subject.readFrames(trial,int(index),1,includeSensorData=False,includeProcessingPasses=True)[0]
                q=np.asarray(f.processingPasses[kin].pos,float).reshape(-1);skel.setPositions(q)
                poses.append(q);frames.append(np.stack([skel.getBodyNode(n).getWorldTransform().matrix() for n in bodies]))
                labels.append({'trial':subject.getTrialName(trial),'frame_index':int(index),'time_s':float(index*subject.getTrialTimestep(trial))})
                stored=np.asarray(f.processingPasses[kin].jointCenters,float).reshape(-1)
                native=np.asarray(skel.getJointWorldPositions(joints),float).reshape(-1)
                if stored.shape!=native.shape:raise ValueError('Stored joint-centre semantics require a mapping')
                stored_errors.append(float(np.linalg.norm((stored-native).reshape(-1,3),axis=-1).max()))
        path=folder/'source_states.npz';np.savez_compressed(path,poses=poses,frames=frames,dofs=np.asarray(dofs),bodies=np.asarray(bodies))
        row={**entry,'embedded_model':asset(model),'extraction_matches_previous_source_copy':same,'states':asset(path),
            'labels':labels,'maximum_stored_joint_centre_vs_native_FK_m':max(stored_errors),
            'model_origin':'Dataset B3D embedded KINEMATICS model, re-extracted verbatim in this run; not agent-generated actor OSIM'}
        rows.append(row);print(json.dumps({'source':tag,'matching_embedded_copy':same,'states':len(poses),'stored_joint_error_m':max(stored_errors)}),flush=True)
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'receipt.json',{'registration':asset(registration),'rows':rows,'python':sys.executable,'k_fit_used':False})


def han_osim(registration,native,output):
    from motiogen.evalkit.alignment.transforms import numerical_precision,errors
    r=checked(registration);data=json.loads((native/'receipt.json').read_text())
    if data['registration']!=asset(registration):
        reused=r['config'].get('reuse_native_receipt')
        if not reused or asset(native/'receipt.json')!=asset(ROOT/reused):raise ValueError('Different native source registration')
        verify_asset(data['registration']);prior=json.loads(Path(data['registration']['path']).read_text())
        if prior['han']!=r['han'] or any(prior['config'][k]!=r['config'][k] for k in ['trials_per_source','frames_per_trial','han_python']):
            raise ValueError('Reused fixture source or sampling changed')
    import opensim as osim
    from motiogen.evalkit.alignment.native import _transforms
    from motiogen.evalkit.k.constraints import couplers,synchronize
    osim.Logger.setLevelString('error');output.mkdir(parents=True,exist_ok=False);rows=[]
    precision=numerical_precision(**r['config']['engineering_precision'])
    for entry in data['rows']:
        verify_asset(entry['embedded_model']);verify_asset(entry['states'])
        model=osim.Model(entry['embedded_model']['path']);state=model.initSystem()
        with np.load(entry['states']['path']) as z:poses=z['poses'];reference=z['frames'];dofs=z['dofs'].tolist();bodies=z['bodies'].tolist()
        cs=model.getCoordinateSet();names=[cs.get(i).getName() for i in range(cs.getSize())]
        row={'source':entry['source'],'model':entry['embedded_model'],'frames':len(poses),'actor_A_qualified':False}
        coupling=couplers(model,state);dependent={dep.getName() for dep,_,_ in coupling}
        missing=set(names)-set(dofs)
        if set(dofs)-set(names) or missing-dependent:
            row.update(status='unqualified_coordinate_mapping',native_only=sorted(set(dofs)-set(names)),osim_only=sorted(set(names)-set(dofs)))
        else:
            fs={name:model.getBodySet().get(name) for name in bodies};pred=[];coordinate_error=0.
            for q in poses:
                for name,value in zip(dofs,q):cs.get(name).setValue(state,float(value),False)
                synchronize(state,coupling)
                model.realizePosition(state);pred.append(_transforms(fs,state))
                coordinate_error=max(coordinate_error,max(abs(cs.get(n).getValue(state)-v) for n,v in zip(dofs,q)))
            p,rot=errors(np.asarray(pred),reference,precision)
            row.update(status='passed_engineering_check' if np.all(p<=precision.translation_m) and np.all(rot<=precision.rotation_rad) and coordinate_error==0. else 'failed_engineering_check',
                position_max_m=float(p.max()),rotation_max_rad=float(rot.max()),coordinate_replay_max_change=coordinate_error,
                expanded_source_declared_dependent_coordinates=sorted(missing),
                per_body={name:{'position_max_m':float(p[:,i].max()),'rotation_max_rad':float(rot[:,i].max())} for i,name in enumerate(bodies)})
        rows.append(row);print(json.dumps({k:v for k,v in row.items() if k not in ('per_body','model','source')}),flush=True)
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'result.json',{'registration':asset(registration),'native':asset(native/'receipt.json'),'rows':rows,
        'scope':'Source-supplied model with source-supplied coordinates, independent Nimble/OpenSim evaluation. No agent actor model, K fit, physiological/anatomical claim or cross-file shared-model qualification.',
        'k2_0_allowed':False})


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','bvh','han_native','han_osim'])
    p.add_argument('--config',type=Path);p.add_argument('--registration',type=Path);p.add_argument('--native',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='bvh':bvh(a.registration.resolve(),a.output.resolve())
    elif a.phase=='han_native':han_native(a.registration.resolve(),a.output.resolve())
    else:han_osim(a.registration.resolve(),a.native.resolve(),a.output.resolve())


if __name__=='__main__':main()
