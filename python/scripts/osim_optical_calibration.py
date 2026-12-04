#!/usr/bin/env python
"""Freeze common optical surface geometry and test disjoint source actions."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'utils'))
from motiogen.evalkit.alignment.artifacts import asset,verify_asset,write_new
from motiogen.evalkit.alignment.marker_clusters import calibrate,track
from motiogen.evalkit.alignment.joint_calibration import joint_centres
from motiogen.evalkit.alignment.transforms import numerical_precision
from motiogen.evalkit.alignment.optical_sources import andy_csv,paired_andy_observations,trc_points,opensim_trc_points
from motiogen.evalkit.alignment.optical_catalog import OpticalSourceAdmission,FileOpticalSourceAdmission
from motiogen.evalkit.alignment.source_catalog import ExcludedSource
from motiogen.evalkit.alignment.optical_registry import original_catalog
from motiogen.evalkit.alignment.optical_records import load_record


def andy_sources(cfg):
    archive=asset(cfg['archive']);actors=[]
    if not cfg.get('source_admission') or not cfg.get('csv_archive'):
        raise ValueError('Current Andy A entry requires explicit original-CSV source admission; legacy code remains in frozen snapshots')
    admission=OpticalSourceAdmission(ROOT/cfg['source_admission'])
    if {f'andy/{s}' for s in cfg['actors']}!=set(admission.actor_decisions):
        raise ValueError('Original actor denominator changed')
    with Path(cfg['participant_table']).open() as handle:
        people={r['ID']:r for r in csv.DictReader(handle)}
    with zipfile.ZipFile(archive['path']) as z:
        for subject in cfg['actors']:
            if admission.actor_decisions['andy/'+subject]!='admit':continue
            groups={}
            for name in sorted(z.namelist()):
                match=re.fullmatch(r'Participant_(\d+)_Setup_([AB])_Seq_(\d+)_Trial_(\d+)\.qualisys\.c3d',Path(name).name)
                if match and match[1]==subject:
                    if match[2]!=people[subject]['setup']:raise ValueError('Participant setup contradicts source')
                    groups.setdefault(match[3],[]).append(name)
            # Select without inspecting marker values. Each subject has three task
            # sequences, not four: two calibrate, two trials of the third validate.
            seq=sorted(groups,key=int)
            if len(seq)!=3 or len(groups[seq[2]])<2:raise ValueError('Expected three sequences and two validation trials')
            roles={'calibration':[groups[s][0] for s in seq[:2]],'validation':groups[seq[2]][:2]}
            requested=cfg.get('calibration_member_overrides',{}).get(subject)
            if requested is not None:
                available={n for members in groups.values() for n in members}
                if len(requested)!=2 or len(set(requested))!=2 or not set(requested)<=available:
                    raise ValueError('Two explicit distinct original calibration records required')
                if cfg.get('validation_coverage')!='all_admitted_except_calibration':
                    raise ValueError('A calibration role change requires full retained-source validation')
                roles['calibration']=list(requested)
            if cfg.get('validation_coverage')=='all_admitted_except_calibration':
                roles['validation']=sorted(n for members in groups.values() for n in members if n not in roles['calibration'])
            rows={}
            for role,names in roles.items():
                rows[role]=[]
                for name in names:
                    csv_name=name.replace('qualisys_c3d/','qualisys_csv/').replace('.c3d','.csv')
                    decision=admission.rows.get(csv_name)
                    if decision is None:raise ValueError('Unregistered companion CSV')
                    if decision['decision']!='admit':
                        if role=='calibration':raise ValueError('Registered calibration source excluded; no automatic substitute')
                        continue
                    digest=hashlib.sha256()
                    with z.open(name) as f:
                        for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
                    sequence=re.search(r'_Seq_(\d+)_',name)[1]
                    rows[role].append({'archive':archive,'member':name,'sha256':digest.hexdigest(),
                                      'recording_id':archive['path']+'#'+name,'action':'sequence_'+sequence})
            actors.append({'actor_id':'andy/'+subject,**rows,'anthropometry_source_row':people[subject],
                           'anthropometry_units_and_uncertainty':'Not inferred from magnitudes; not used as geometric truth'})
    if cfg.get('csv_archive'):
        csv_archive=asset(cfg['csv_archive'])
        with zipfile.ZipFile(csv_archive['path']) as z:
            for actor in actors:
                for role in ('calibration','validation'):
                    for row in actor[role]:
                        name=row['member'].replace('qualisys_c3d/','qualisys_csv/').replace('.c3d','.csv')
                        digest=hashlib.sha256()
                        with z.open(name) as f:
                            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
                        row['companion_csv']={'archive':csv_archive,'member':name,'sha256':digest.hexdigest()}
                        admission.resolve_for_alignment(name,digest.hexdigest(),actor_id=actor['actor_id'])
        if csv_archive!=admission.document['archive']:raise ValueError('Wrong admitted CSV archive')
    if cfg.get('validation_coverage')=='all_admitted_except_calibration':
        actual={row['companion_csv']['member'] for a in actors for role in ('calibration','validation') for row in a[role]}
        expected={n for n,row in admission.rows.items() if row['decision']=='admit'}
        if actual!=expected:raise ValueError('Retained original source coverage incomplete')
    return actors


def source_id(ref):
    return ref.get('recording_id') or ref['path']


def opencap_sources(cfg):
    """Use all original optical records, keeping the publisher's actor binding."""
    import xml.etree.ElementTree as ET
    archive=asset(cfg['archive']);provided_path=ROOT/cfg['provided_model_registration']
    provided=json.loads(provided_path.read_text());objects={o['actor_id']:o for o in provided['objects']}
    actors=[];references=[asset(provided_path)]
    with zipfile.ZipFile(archive['path']) as z:
        names=sorted(n for n in z.namelist() if '/MarkerData/Mocap/' in n and n.endswith('.trc'))
        roster={}
        for name in names:
            match=re.fullmatch(r'LabValidation_withoutVideos/(subject\d+)/MarkerData/Mocap/(.+)\.trc',name)
            if not match:raise ValueError('Unregistered OpenCap optical source name')
            roster.setdefault('opencap/'+match[1],[]).append(name)
        if set(roster)!=set(objects):raise ValueError('Original optical and provided-model actor identities differ')
        for actor_id,members in sorted(roster.items()):
            obj=objects[actor_id];verify_asset(obj['model']);references.append(obj['model'])
            if hashlib.sha256(z.read(obj['source_model_member'])).hexdigest()!=obj['model']['sha256']:
                raise ValueError('Provided model is not the original archive member')
            model=ET.fromstring(z.read(obj['source_model_member']))
            gravity=[float(x) for x in model.findtext('.//gravity').split()]
            if gravity[0]!=0 or gravity[2]!=0 or gravity[1]>=0:raise ValueError('Unregistered source model world convention')
            marker_definitions={m.attrib['name']:{'body':m.findtext('socket_parent_frame'),'location_m':m.findtext('location')}
                                for m in model.findall('.//Marker')}
            groups={}
            for member in members:
                action=re.sub(r'\d+$','',Path(member).stem);groups.setdefault(action,[]).append(member)
            chosen=[groups[action][0] for action in cfg['calibration_actions']]
            if len(chosen)!=2 or len(set(chosen))!=2:raise ValueError('Two distinct calibration actions required')
            actor={'actor_id':actor_id,'calibration':[],'validation':[],
                   'provided_model':obj['model'],'provided_marker_definitions':marker_definitions,
                   'world_binding':'Publisher provided OSIM gravity is -Y; each dynamic IK setup uses the original same-actor TRC directly. No fitted alignment.'}
            motion_by_name={Path(m['source_member']).stem:m for m in obj['motions']}
            for member in members:
                stem=Path(member).stem;setups=[]
                if stem!='static1':
                    motion=motion_by_name.get(stem)
                    if motion is None:raise ValueError('Missing original optical/model action binding')
                    for ref in motion['setups']:
                        verify_asset(ref);setup=ET.parse(ref['path'])
                        marker_file=setup.findtext('.//marker_file')
                        if not marker_file or Path(marker_file.replace('\\','/')).name!=Path(member).name:
                            raise ValueError('Original IK setup points at another marker recording')
                        setups.append(ref);references.append(ref)
                raw=z.read(member);decoded=trc_points(raw);role='calibration' if member in chosen else 'validation'
                actor[role].append({'archive':archive,'member':member,'sha256':hashlib.sha256(raw).hexdigest(),
                    'recording_id':archive['path']+'#'+member,'action':re.sub(r'\d+$','',stem),
                    'source_frames':len(decoded['times']),'source_marker_names':decoded['names'],
                    'publisher_model_binding':setups,'static_model_scale_reference':stem=='static1'})
            actors.append(actor)
        if sum(len(a[role]) for a in actors for role in ('calibration','validation'))!=len(names):
            raise ValueError('Incomplete original optical source denominator')
    return actors,references


def register(config,output):
    from osim_alignment import environment
    cfg=json.loads(config.read_text());actors=[];paths={config,Path(__file__),ROOT/'python/scripts/osim_alignment.py',Path(cfg['decoder_python'])}
    kind=cfg.get('source_kind','han_c3d');source_catalog=None
    if kind=='andy_zip_c3d':
        actors=andy_sources(cfg)
        admission=OpticalSourceAdmission(ROOT/cfg['source_admission'])
        paths.update(Path(ref['path']) for ref in admission.references)
        paths.update([Path(cfg['archive']),Path(cfg['participant_table'])])
        if cfg.get('csv_archive'):paths.add(Path(cfg['csv_archive']))
    elif kind=='opencap_zip_trc':
        actors,references=opencap_sources(cfg)
        paths.add(Path(cfg['archive']));paths.update(Path(ref['path']) for ref in references)
    elif kind=='catalog_c3d':
        actors,source_paths,source_catalog=original_catalog(cfg);paths.update(source_paths)
        paths.update(Path(p) for p in cfg['source_definition_files'])
    elif kind!='han_c3d':raise ValueError('Unknown optical source kind')
    file_admission=FileOpticalSourceAdmission(ROOT/cfg['file_source_admission']) if cfg.get('file_source_admission') else None
    if file_admission:
        if kind!='han_c3d' or set(file_admission.actor_decisions)!={'han/'+s for s in cfg['actors']}:
            raise ValueError('Original Han actor admission identity differs')
        paths.update(Path(ref['path']) for ref in file_admission.references)
    for subject in (cfg['actors'] if kind=='han_c3d' else []):
        groups={}
        for p in sorted((Path(cfg['raw_root'])/subject).rglob('*.c3d')):
            match=re.fullmatch(r's\d+_\d+_(.+)_(\d+)(?:_full)?\.c3d',p.name)
            if not match:raise ValueError('Unregistered raw optical source name: '+str(p))
            groups.setdefault(match[1],[]).append(p)
        order=[n for n in cfg['calibration_priority'] if n in groups]
        order += [n for n in sorted(groups) if n not in order]
        cal_names=cfg.get('calibration_overrides',{}).get(subject,order[:2])
        if len(cal_names)!=2 or len(set(cal_names))!=2 or any(n not in groups for n in cal_names):
            raise ValueError('Two distinct existing calibration actions required')
        remaining=[n for n in cfg['validation_priority'] if n in groups and n not in cal_names]
        remaining += [n for n in sorted(groups) if n not in remaining and n not in cal_names]
        selected={'calibration':[groups[n][0] for n in cal_names], 'validation':[groups[n][0] for n in remaining[:2]]}
        if cfg.get('validation_coverage')=='all_original_except_calibration':
            selected['validation']=sorted(p for files in groups.values() for p in files if p not in selected['calibration'])
            if set(selected['calibration']+selected['validation'])!=set((Path(cfg['raw_root'])/subject).rglob('*.c3d')):
                raise ValueError('Incomplete raw optical source denominator')
        rows={role:[dict(asset(p),action=re.fullmatch(r's\d+_\d+_(.+)_(\d+)(?:_full)?\.c3d',p.name)[1]) for p in values] for role,values in selected.items()}
        excluded=[]
        if file_admission:
            for role in ('calibration','validation'):
                kept=[]
                for row in rows[role]:
                    try:file_admission.resolve_for_alignment(row['path'],row['sha256'],actor_id='han/'+subject)
                    except ExcludedSource:
                        if role=='calibration':raise ValueError('Frozen calibration excluded; no automatic replacement')
                        excluded.append({'source':row,'decision':'exclude','reason':file_admission.rows[row['path']]['reason']})
                    else:kept.append(row)
                rows[role]=kept
        variants=[]
        for item in cfg.get('retained_unqualified_variants',{}).get(subject,[]):
            ref=asset(item['path']);paths.add(Path(ref['path']))
            variants.append({'source':ref,'reason':item['reason'],'status':'unqualified'})
        actors.append({'actor_id':'han/'+subject,**rows,'retained_unqualified_variants':variants,'excluded_original_sources':excluded})
        paths.update(p for values in selected.values() for p in values)
    if file_admission:
        included={row['path'] for a in actors for role in ('calibration','validation') for row in a[role]}
        excluded={row['source']['path'] for a in actors for row in a['excluded_original_sources']}
        if included!={p for p,row in file_admission.rows.items() if row['decision']=='admit'} or included|excluded!=set(file_admission.rows):
            raise ValueError('Incomplete admitted/original Han source denominator')
    if cfg.get('calibration_availability_evidence'):
        paths.add(ROOT/cfg['calibration_availability_evidence'])
    if cfg.get('reuse_decoded_receipt'):
        raise ValueError('Legacy observation reuse was not qualified; decode original sources in the frozen environment')
    paths.update(ROOT/'utils/motiogen/evalkit/alignment'/name for name in (
        '__init__.py','artifacts.py','marker_clusters.py','joint_calibration.py',
        'transforms.py','optical_sources.py','optical_catalog.py','source_catalog.py','optical_registry.py','c3d_points.py','optical_records.py'))
    site=Path(cfg['decoder_python']).parent.parent/'lib/python3.11/site-packages'
    paths.update(p for p in (site/'ezc3d').rglob('*') if p.is_file() and p.suffix in ('.py','.so'))
    refs=[asset(p) for p in sorted(paths)]
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(ROOT) and p.suffix=='.py':
            d=snapshot/p.relative_to(ROOT);d.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,d)
    decoder_environment=json.loads(subprocess.run([cfg['decoder_python'],'-B','-c',
        'import json,sys;sys.path.insert(0,sys.argv[1]);from osim_alignment import environment;print(json.dumps(environment()))',
        str(ROOT/'python/scripts')],check=True,text=True,capture_output=True).stdout)
    write_new(output,{'config':cfg,'actors':actors,'identity':refs,'source_catalog':source_catalog,'environment':environment(),'decoder_environment':decoder_environment,
        'reference_origin':'Original optical observations; never K or AddBiomechanics fitted marker positions',
        'data_use':cfg.get('data_use','Development: existing Han exposure retained, newly opened raw recordings recorded here'),
        'calibration_and_validation_recordings_disjoint':True,
        'calibration_and_validation_task_types_disjoint':all(
            not {s['action'] for s in a['calibration']}&{s['action'] for s in a['validation']} for a in actors),
        'independent_capture_sessions':False,
        'measurement_uncertainty_available':False,'k2_0_allowed':False})
    print(json.dumps({'actors':len(actors),'recordings':sum(len(a[x]) for a in actors for x in ('calibration','validation'))}),flush=True)


def decode(registration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if Path(sys.executable).resolve()!=Path(r['config']['decoder_python']).resolve():raise ValueError('Wrong registered C3D environment')
    if 'decoder_environment' in r and environment()!=r['decoder_environment']:raise ValueError('Frozen optical decoder environment changed')
    kind=r['config'].get('source_kind','han_c3d')
    if kind=='opencap_zip_trc':
        import opensim as osim
        decoder_version='OpenSim '+osim.GetVersion();osim.Logger.setLevelString('error')
    else:
        import ezc3d
        decoder_version='ezc3d '+ezc3d.__version__
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);rows=[]
    admission=OpticalSourceAdmission(ROOT/r['config']['source_admission']) if r['config'].get('source_admission') else None
    file_admission=FileOpticalSourceAdmission(ROOT/r['config']['file_source_admission']) if r['config'].get('file_source_admission') else None
    for actor in r['actors']:
        for role in ('calibration','validation'):
            for ref in actor[role]:
                source_path=ref.get('path')
                if file_admission:file_admission.resolve_for_alignment(source_path,ref['sha256'],actor_id=actor['actor_id'])
                if 'archive' in ref:
                    source_path=(output/'raw'/actor['actor_id'].replace('/','_')/Path(ref['member']).name
                                 if kind=='opencap_zip_trc' else output/'raw'/Path(ref['member']).name)
                    source_path.parent.mkdir(parents=True,exist_ok=True)
                    with zipfile.ZipFile(ref['archive']['path']) as z, z.open(ref['member']) as f, source_path.open('xb') as dst:
                        shutil.copyfileobj(f,dst)
                    if asset(source_path)['sha256']!=ref['sha256']:raise ValueError('Frozen archive member changed')
                if kind=='opencap_zip_trc':
                    # Source filenames repeat across actors; original data is
                    # extracted in an actor-specific directory below.
                    original=trc_points(Path(source_path).read_bytes())
                    oracle=opensim_trc_points(source_path);names=oracle['names'];times=oracle['times'];sdk=oracle['source_values']
                    if names!=original['names'] or len(times)!=len(original['times']):raise ValueError('Native TRC parser lost source fields')
                    if not np.array_equal(np.isfinite(sdk),np.isfinite(original['source_values'])):raise ValueError('Native TRC missing mask differs')
                    finite=np.isfinite(sdk);difference=abs(sdk[finite]-original['source_values'][finite])
                    bound=4*np.finfo(float).eps*np.maximum(1.,abs(original['source_values'][finite]))
                    if not np.all(difference<=bound) or not np.array_equal(times,original['times']):
                        raise ValueError('Independent TRC parsing disagrees with OpenSim')
                    path=output/(actor['actor_id'].replace('/','_')+'_'+Path(source_path).stem+'.npz')
                    np.savez_compressed(path,points=original['points'],names=np.asarray(names),times=times,source_times=times,
                                        valid=original['valid'],original_frame_ids=original['frames'])
                    rows.append({'actor_id':actor['actor_id'],'role':role,'action':ref['action'],'source':ref,
                        'decoded':asset(path),'frames':len(times),'marker_names':names,'rate_hz':original['rate_hz'],
                        'original_csv_pairing':None,'source_to_sdk_max_source_units':float(difference.max()) if len(difference) else None,
                        'source_time_exactly_preserved':True,'measurement_accuracy_not_inferred_from_text_precision':True})
                    continue
                c=ezc3d.c3d(str(source_path));meta=c['parameters']['POINT'];units=meta['UNITS']['value'][0].strip()
                if units not in ('m','mm'):raise ValueError('C3D units require an explicit mapping')
                names=[n.removeprefix('QTMMod_') for n in meta['LABELS']['value']]
                if len(set(names))!=len(names):raise ValueError('Ambiguous marker semantics')
                points=c['data']['points'][:3].transpose(2,1,0)*({'m':1.,'mm':.001}[units])
                residual=c['data']['meta_points']['residuals'][0].T
                valid=np.isfinite(points).all(-1)&(residual>=0);points[~valid]=np.nan
                rate=float(meta['RATE']['value'][0]);first=int(c['header']['points']['first_frame'])
                times=(first+np.arange(len(points)))/rate;pairing=None;source_times=times.copy()
                native_byte_check=None
                if kind=='catalog_c3d':
                    from motiogen.evalkit.alignment.c3d_points import IntelFloatPoints
                    independent=IntelFloatPoints(Path(source_path).read_bytes())
                    if (independent.names!=names or not np.array_equal(independent.times,times)
                            or not np.array_equal(independent.valid,valid)):
                        raise ValueError('Independent original C3D metadata/mask decoding differs')
                    if not np.array_equal(independent.points[valid],points[valid]):
                        raise ValueError('Independent original C3D point bytes differ from SDK')
                    native_byte_check={'observed_points_exact':True,'clock_exact':True,'validity_exact':True,
                        'analog_values_per_point_frame':independent.analog_values_per_point_frame,
                        'source_gap_filling_is_not_reversed':r['config']['source_preprocessing']}
                if 'companion_csv' in ref:
                    other=ref['companion_csv']
                    with zipfile.ZipFile(other['archive']['path']) as z:payload=z.read(other['member'])
                    if hashlib.sha256(payload).hexdigest()!=other['sha256']:raise ValueError('Frozen CSV changed')
                    if admission is None:raise ValueError('Optical source admission is required')
                    admission.resolve_for_alignment(other['member'],other['sha256'],actor_id=actor['actor_id'])
                    original=andy_csv(payload)
                    if original['rate_hz']!=rate:raise ValueError('Different C3D/CSV rate')
                    points,pairing=paired_andy_observations(points,names,times,original)
                    valid=np.isfinite(points).all(-1)
                    source_times=original['times']
                path=output/(Path(source_path).stem+'.npz')
                np.savez_compressed(path,points=points,names=np.asarray(names),times=times,source_times=source_times,valid=valid)
                rows.append({'actor_id':actor['actor_id'],'role':role,'action':ref['action'],'source':ref,
                             'decoded':asset(path),'frames':len(points),'marker_names':names,'rate_hz':rate,
                             'original_csv_pairing':pairing,
                             'independent_native_bytes':native_byte_check,
                             'C3D_residual_is_not_independent_3D_uncertainty':True})
    for ref in r['identity']:verify_asset(ref)
    decoder_metadata={'opensim':osim.GetVersion()} if kind=='opencap_zip_trc' else {'ezc3d':ezc3d.__version__}
    write_new(output/'receipt.json',{'registration':asset(registration),'rows':rows,'decoder':decoder_version,**decoder_metadata,
                                   'python':sys.executable,'numpy':np.__version__,'k_fit_used':False})
    print('decoded',len(rows),flush=True)


def load_cluster(row,names):
    return load_record(row).cluster(names)


def build(registration,decoded,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text());data=json.loads((decoded/'receipt.json').read_text())
    if environment()!=r['environment'] or data['registration']!=asset(registration):raise ValueError('Environment or source binding differs')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);actors=[]
    precision=numerical_precision(dtype='float64',operations=4096,coordinate_scale_m=100.)
    for actor in r['actors']:
        rows=[a for a in data['rows'] if a['actor_id']==actor['actor_id'] and a['role']=='calibration']
        observations=[load_record(row) for row in rows]
        templates={};cal_frames={};failures={}
        for variant in actor.get('retained_unqualified_variants',[]):
            failures['source_variant/'+Path(variant['source']['path']).name]=variant['reason']
        for name,cluster in r['config']['clusters'].items():
            try:
                records=[record.cluster(cluster['markers']) for record in observations]
                template=calibrate(records,cluster['support']);templates[name]=template
                cal_frames[name]=[(record['recording_id'],track(record['points'],template,record['recording_id'])[0]) for record in records]
            except ValueError as exc:failures[name]=str(exc)
        joints={}
        for name,(parent,child) in r['config']['joint_hypotheses'].items():
            if parent not in cal_frames or child not in cal_frames:continue
            pp=[];cc=[];ids=[]
            for (rp,p),(rc,c) in zip(cal_frames[parent],cal_frames[child]):
                if rp!=rc:raise ValueError('Different source clocks')
                valid=np.isfinite(p).all((1,2))&np.isfinite(c).all((1,2))
                pp.append(p[valid]);cc.append(c[valid]);ids.extend([rp]*int(valid.sum()))
            try:joints[name]=joint_centres(np.concatenate(pp),np.concatenate(cc),precision,ids)
            except ValueError as exc:failures[name]=str(exc)
        path=output/(actor['actor_id'].replace('/','_')+'.json')
        write_new(path,{'actor_id':actor['actor_id'],'templates':templates,'joint_hypotheses':joints,
                       'failures':failures,'registration':asset(registration),'actor_A_qualified':False,
                       'scope':'Shared optical surface geometry and functional fixed-pivot hypotheses; not a full anatomical actor OSIM',
                       'measurement_uncertainty':'not established; no positive A decision permitted'})
        actors.append({'actor_id':actor['actor_id'],'calibration':asset(path)})
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'receipt.json',{'actors':actors,'registration':asset(registration),'decoded':asset(decoded/'receipt.json')})
    print('frozen calibration',len(actors),flush=True)


def validate(registration,decoded,calibration,output):
    from osim_alignment import environment
    r=json.loads(registration.read_text());data=json.loads((decoded/'receipt.json').read_text())
    models=json.loads((calibration/'receipt.json').read_text())
    if environment()!=r['environment'] or any(v['registration']!=asset(registration) for v in (data,models)):raise ValueError('Wrong frozen binding')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);actors=[]
    for entry in models['actors']:
        verify_asset(entry['calibration']);model=json.loads(Path(entry['calibration']['path']).read_text())
        rows=[a for a in data['rows'] if a['actor_id']==entry['actor_id'] and a['role']=='validation'];results=[]
        for row in rows:
            observation=load_record(row)
            frames={};result={'source':row['source'],'frames':row['frames'],'clusters':{},'joint_hypotheses':{}}
            for name,template in model['templates'].items():
                try:
                    record=observation.cluster(r['config']['clusters'][name]['markers'])
                    frames[name],result['clusters'][name]=track(record['points'],template,record['recording_id'])
                except ValueError as exc:result['clusters'][name]={'status':'unqualified','error':str(exc)}
            for name,centres in model['joint_hypotheses'].items():
                parent,child=r['config']['joint_hypotheses'][name]
                if centres['rank']!=6 or parent not in frames or child not in frames:
                    result['joint_hypotheses'][name]={'status':'unidentifiable_or_missing'};continue
                p=frames[parent];c=frames[child];valid=np.isfinite(p).all((1,2))&np.isfinite(c).all((1,2))
                a=np.asarray(centres['parent_centre_m']);b=np.asarray(centres['child_centre_m'])
                pp=p[valid,:3,:3]@a+p[valid,:3,3];cc=c[valid,:3,:3]@b+c[valid,:3,3]
                error=np.linalg.norm(pp-cc,axis=-1)
                result['joint_hypotheses'][name]={'valid_frames':int(valid.sum()),'total_frames':len(p),
                    'maximum_fixed_pivot_error_m':float(error.max()) if len(error) else None,
                    'median_fixed_pivot_error_m':float(np.median(error)) if len(error) else None,
                    'calibration_not_refit':True,'anatomical_truth':False}
            results.append(result)
        actor={'actor_id':entry['actor_id'],'calibration':entry['calibration'],'validation':results,
               'calibration_failures':model['failures'],'actor_A_qualified':False,'k2_0_allowed':False,
               'status':'unqualified_measurement_uncertainty_and_anatomical_mapping'}
        actors.append(actor);print(json.dumps({'actor':actor['actor_id'],'validated_actions':len(results),'calibration_failures':model['failures']}),flush=True)
    for ref in r['identity']:verify_asset(ref)
    write_new(output/'result.json',{'registration':asset(registration),'actors':actors,'k2_0_allowed':False,
             'independence':'Validation placement uses only frozen support markers; the other marker measurements never determine its pose. No K calls.',
             'uncertainty':'No substitute numerical or K error threshold is used for optical data. C3D residuals and single-session variability are not external calibration certificates.'})


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','decode','build','validate']);p.add_argument('--config',type=Path)
    p.add_argument('--registration',type=Path);p.add_argument('--decoded',type=Path);p.add_argument('--calibration',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.phase=='register':register(a.config.resolve(),a.output.resolve())
    elif a.phase=='decode':decode(a.registration.resolve(),a.output.resolve())
    elif a.phase=='build':build(a.registration.resolve(),a.decoded.resolve(),a.output.resolve())
    else:validate(a.registration.resolve(),a.decoded.resolve(),a.calibration.resolve(),a.output.resolve())


if __name__=='__main__':main()
