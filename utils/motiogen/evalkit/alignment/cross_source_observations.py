"""Fixed local optical sites on a common actor; source poses are auxiliary data.

No time search, body fitting, K states, or validation-driven attachment choice.
The pelvis gauge removes scene placement only; cross-source anatomical and
physical synchronization accuracy remain independent unqualified requirements.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

from .marker_clusters import direct_frames


def named_points(points, original_names, required_names):
    """Bind literal marker names; column order is not a body parameter."""
    if len(set(original_names))!=len(original_names) or set(original_names)!=set(required_names):
        raise ValueError('All original optical fields require frozen attachment hypotheses')
    return np.asarray(points)[:,[original_names.index(n) for n in required_names]]


def sampled_native(times_ms,quaternions,positions,optical_times_s):
    ticks=np.asarray(times_ms,dtype=np.int64);ot=np.asarray(optical_times_s,float)
    relative=(ticks-ticks[0]).astype(float)*.001
    query=ot-ticks[0]/1000.
    keep=(query>=relative[0])&(query<=relative[-1]);selected=query[keep]
    if np.any(np.diff(relative)<=0) or np.any(np.diff(ot)<=0):raise ValueError('Original clocks must increase')
    bodies=quaternions.shape[1];p=np.empty((len(selected),bodies,3));r=np.empty((len(selected),bodies,3,3))
    for i in range(bodies):
        q=quaternions[:,i][:,[1,2,3,0]]
        r[:,i]=Slerp(relative,Rotation.from_quat(q))(selected).as_matrix()
        for j in range(3):p[:,i,j]=np.interp(selected,relative,positions[:,i,j])
    return r,p,keep


def pelvis_relative_observations(optical,names,native_rotation,native_position,definition,source_to_target):
    """Freeze the pelvis gauge from declared local ASI/Sacrum geometry.

    LASI/RASI/LPSI place the optical surface frame. They cannot independently
    validate that placement. RPSI and every other marker are withheld from it.
    A source surface basis is a coordinate convention, not anatomical identity.
    """
    support=[names.index(n) for n in ('LASI','RASI','LPSI')]
    surface,valid=direct_frames(optical,support)
    pelvis=next(s for s in definition['segments'] if s['name']=='Pelvis')
    local=np.asarray([pelvis['points'][n]['pos_b_m'] for n in ('pLeftASI','pRightASI','pSacrum')])
    basis,good=direct_frames(local[None],[0,1,2])
    if not good[0]:raise ValueError('Unidentifiable source pelvis surface basis')
    basis=basis[0];rp=native_rotation[:,0];pp=native_position[:,0]
    # World -> optical surface, then its explicitly frozen native pelvis gauge.
    optical_surface=np.einsum('tji,tmj->tmi',surface[:,:3,:3],optical-surface[:,None,:3,3])
    optical_pelvis=np.einsum('ij,tmj->tmi',basis[:3,:3],optical_surface)+basis[None,None,:3,3]
    relative_rotation=np.einsum('tji,tbjk->tbik',rp,native_rotation)
    relative_origin=np.einsum('tji,tbj->tbi',rp,native_position-pp[:,None])
    target_origin=relative_origin+np.einsum('tbij,bj->tbi',relative_rotation,source_to_target[:,:3,3])
    return optical_pelvis,relative_rotation,target_origin,valid,basis


def local_observations(points,rotations,origins,body_indices,root_valid):
    r=rotations[:,body_indices];p=origins[:,body_indices]
    local=np.einsum('tmji,tmj->tmi',r,points-p)
    valid=np.asarray(root_valid)[:,None]&np.isfinite(points).all(-1)
    local[~valid]=np.nan
    return local,valid


def balanced_sites(recordings):
    """Each registered calibration action has equal weight for every site."""
    means=[];counts=[]
    for local,valid in recordings:
        count=valid.sum(0)
        if np.any(count==0):raise ValueError('A calibration action lacks a required optical site; no automatic replacement')
        means.append(np.nansum(local,axis=0)/count[:,None]);counts.append(count.tolist())
    if len(means)!=2:raise ValueError('The two registered calibration actions must be preserved')
    return np.mean(means,axis=0),counts


def evaluate_sites(local,valid,frozen):
    delta=np.linalg.norm(local-frozen[None],axis=-1);result=[]
    for j in range(len(frozen)):
        values=delta[valid[:,j],j]
        result.append({'valid_frames':int(len(values)),'original_frames':len(local),
            'distance_quantiles_m':np.quantile(values,[0,.5,.95,.99,1.]).tolist() if len(values) else None})
    return result


def register(config,output,root):
    import json,shutil
    from pathlib import Path
    from .artifacts import asset,verify_asset,write_new
    from osim_alignment import environment
    cfg=json.loads(config.read_text());refs=[asset(config)];documents={}
    for value in cfg.get('semantic_evidence',[]):
        path=root/value;refs.append(asset(path))
        if path.suffix=='.json':
            for source in json.loads(path.read_text()).get('sources',[]):
                if source.get('asset'):verify_asset(source['asset']);refs.append(source['asset'])
    for key in ('optical_admission','native_admission','optical_calibrations','clock_index','candidate_index'):
        path=root/cfg[key];documents[key]=json.loads(path.read_text());refs.append(asset(path))
    optical=documents['optical_admission'];candidates={a['actor_id']:a['result'] for a in documents['candidate_index']['actors']}
    native_admitted={a['actor_id'] for a in documents['native_admission']['actors'] if a['decision']=='admit'}
    clocks={}
    for a in documents['clock_index']['actors']:
        verify_asset(a['result']);refs.append(a['result'])
        for row in json.loads(Path(a['result']['path']).read_text())['records']:
            d=json.loads(Path(row['result']['path']).read_text())
            if d['status']!='clock_evidence_preserved':raise ValueError('Complete original clock evidence required')
            clocks[d['optical_clock']['source']['member']]=row['result'];refs.append(row['result'])
    calibrations={}
    for a in documents['optical_calibrations']['actors']:
        ref=a['calibration'];verify_asset(ref);refs.append(ref);d=json.loads(Path(ref['path']).read_text())
        records=d['templates']['head']['calibration_recordings']
        calibrations[a['actor_id']]=[r.split('#',1)[1].replace('qualisys_c3d/','qualisys_csv/').replace('.qualisys.c3d','.qualisys.csv') for r in records]
    actors={}
    for row in optical['records']:
        if row['decision']!='admit':continue
        aid=row['actor_id'];a=actors.setdefault(aid,{'actor_id':aid,'candidate':candidates.get(aid),'native_source_retained':aid in native_admitted,'calibration_members':calibrations[aid],'records':[]})
        a['records'].append({'source':row,'clock':clocks[row['member']],'role':'calibration' if row['member'] in calibrations[aid] else 'development_validation'})
        d=json.loads(Path(clocks[row['member']]['path']).read_text());refs.extend([d['source'],d['clock_arrays']])
    for a in actors.values():
        if {r['source']['member'] for r in a['records'] if r['role']=='calibration'}!=set(a['calibration_members']):
            raise ValueError('Original retained optical calibration identities changed')
        if a['candidate']:
            verify_asset(a['candidate']);refs.append(a['candidate'])
            c=json.loads(Path(a['candidate']['path']).read_text())
            for key in ('model','mapping'):
                if c.get(key):verify_asset(c[key]);refs.append(c[key])
    paths=[root/'python/scripts/osim_andy_cross_source.py',root/'python/scripts/osim_alignment.py']
    paths.extend(root/'utils/motiogen/evalkit/alignment'/n for n in ('cross_source_observations.py','source_observations.py','surface_frame_calibration.py','optical_sources.py','marker_clusters.py','artifacts.py','declared_observations.py','mvnx_kinematics.py'))
    if cfg.get('optical_cluster_shape'):
        paths.extend(root/'utils/motiogen/evalkit/alignment'/n for n in
                     ('optical_cluster_mapping.py','transforms.py','native_point_mapping.py'))
    if cfg.get('task') == 'optical_rotation_invariants':
        paths.extend(root/'utils/motiogen/evalkit/alignment'/n for n in
                     ('rotation_invariants.py','transforms.py','observation_mapping.py'))
    refs.extend(asset(p) for p in paths)
    snapshot=output.with_name(output.stem+'_implementation');snapshot.mkdir(parents=True,exist_ok=False)
    for ref in refs:
        p=Path(ref['path'])
        if p.is_relative_to(root) and p.relative_to(root).parts[0] in ('python','utils','config'):
            target=snapshot/p.relative_to(root);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
    archive=asset(cfg['optical_archive'])
    write_new(output,{'config':cfg,'actors':list(actors.values()),'identity':refs,'optical_archive':archive,'environment':environment(),
        'original_records':len(optical['records']),'retained_records':sum(len(a['records']) for a in actors.values()),'A_qualified':False,'K_used':False})


def _read_record(row,archive,adapter,cfg):
    import hashlib,json
    from pathlib import Path
    from .artifacts import verify_asset
    from .optical_sources import andy_csv
    raw=archive.read(row['source']['member'])
    if hashlib.sha256(raw).hexdigest()!=row['source']['sha256']:raise ValueError('Original optical source changed')
    optical=andy_csv(raw);names=list(cfg['attachments'])
    original_names=optical['names'];optical['points']=named_points(optical['points'],original_names,names)
    clock=json.loads(Path(row['clock']['path']).read_text());source=json.loads(Path(clock['source']['path']).read_text())
    if source['actor_id']!=adapter.actor_id:raise ValueError('Cross-source actor identity differs')
    verify_asset(source['states']);verify_asset(clock['clock_arrays'])
    with np.load(source['states']['path']) as z:q=z['q_wxyz'];p=z['p_m']
    with np.load(clock['clock_arrays']['path']) as z:ticks=z['absolute_ms']
    r,p,keep=sampled_native(ticks,q,p,optical['times'])
    points,r,origins,root_valid,basis=pelvis_relative_observations(optical['points'][keep],names,r,p,source['definition'],adapter.transforms)
    body_indices=[adapter.names.index(cfg['attachments'][name]['body']) for name in names]
    local,valid=local_observations(points,r,origins,body_indices,root_valid)
    return {'local':local,'valid':valid,'names':names,'original_names':original_names,'basis':basis,'original_frames':len(keep),
        'paired_times_s':optical['times'][keep],'paired_optical_frame_indices':np.flatnonzero(keep),
        'paired_raw_optical_points':optical['points'][keep],
        'raw_optical_points':optical['points'],'recording_id':row['source']['member'],
        'surface_points':np.einsum('ji,tmj->tmi',basis[:3,:3],points-basis[None,None,:3,3]),
        'site_rotations':r[:,body_indices],'site_origins':origins[:,body_indices],
        'outside_native_clock_frames':int((~keep).sum()),'root_frame_unavailable_frames':int((~root_valid).sum()),
        'source':row['source'],'clock':row['clock'],'native':clock['source']}


def _write_common_model(candidate,actor,local,names,cfg,output):
    import opensim as osim
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from .artifacts import asset
    osim.Logger.setLevelString('error');model=osim.Model(candidate['model']['path'])
    for name,point in zip(names,local):
        body=cfg['attachments'][name]['body']
        model.addMarker(osim.Marker(body+'__optical_'+name,model.getBodySet().get(body),osim.Vec3(*point)))
    model.finalizeConnections();model.initSystem();path=output/'common_actor.osim';model.printToXML(str(path))
    before=ET.parse(candidate['model']['path']).getroot().find('Model');after=ET.parse(path).getroot().find('Model')
    for key in ('BodySet','JointSet','ConstraintSet'):
        # Ignore XML indentation only. No mechanics/ROM mutation is permitted.
        def tree(e):return None if e is None else (e.tag,sorted(e.attrib.items()),(e.text or '').strip(),tuple(tree(x) for x in e))
        if tree(before.find(key))!=tree(after.find(key)):raise ValueError('Adding observation sites changed frozen actor mechanics: '+key)
    return asset(path)


def actor_run(spec,cfg,archive_ref,directory):
    import json,zipfile
    from pathlib import Path
    from .artifacts import asset,verify_asset,write_new
    from .source_observations import native_observation_map
    output=Path(directory)/spec['actor_id'].replace('/','_');output.mkdir(exist_ok=False)
    base={'actor_id':spec['actor_id'],'original_retained_records':len(spec['records']),'A_qualified':False,'K_allowed':False,'K_used':False}
    if not spec['native_source_retained']:
        return write_new(output/'result.json',{**base,'status':'common_actor_unavailable_from_retained_native_source','records':spec['records'],
            'reason':'Optical actor remains mandatory; excluded MVNX geometry is not used to create its model.'})
    try:
        candidate=json.loads(Path(spec['candidate']['path']).read_text());first=spec['records'][0]
        clock=json.loads(Path(first['clock']['path']).read_text());source=json.loads(Path(clock['source']['path']).read_text())
        adapter=native_observation_map(candidate,source['definition'])
        with zipfile.ZipFile(archive_ref['path']) as archive:
            calibration=[r for r in spec['records'] if r['role']=='calibration']
            data=[_read_record(r,archive,adapter,cfg) for r in calibration]
            names=data[0]['names']
            if any(d['names']!=names for d in data):raise ValueError('Optical source columns changed')
            gauge=data[0]['basis'];gauge_evidence=None
            if cfg.get('surface_frame_calibration'):
                from .surface_frame_calibration import calibrate_surface_frame
                gauge,local,gauge_evidence=calibrate_surface_frame(data,gauge,cfg['surface_frame_calibration']['solver'])
                counts=np.asarray(gauge_evidence['valid_counts_by_site_and_record']).T.tolist()
            else:
                local,counts=balanced_sites([(d['local'],d['valid']) for d in data])
            clusters=None
            if cfg.get('optical_cluster_shape'):
                from .optical_cluster_mapping import calibrate_clusters
                shape_cfg=cfg['optical_cluster_shape']
                local,clusters=calibrate_clusters(data,names,cfg['attachments'],shape_cfg['supports'],
                                                  gauge,local,shape_cfg['numerical_budget'])
            frozen={'actor_id':spec['actor_id'],'candidate':spec['candidate'],'native_mapping':candidate['mapping'],
                'calibration_records':calibration,'local_sites_m':dict(zip(names,local.tolist())),
                'attachments':cfg['attachments'],'valid_calibration_counts':counts,
                'surface_to_pelvis':gauge.tolist(),'surface_frame_calibration':gauge_evidence,
                'optical_cluster_shape':clusters,
                'pelvis_basis_from_source':data[0]['basis'].tolist(),'parameter_provenance':'local sites calibrated; body/joint mechanics unchanged; pelvis gauge calibrated on registered actions when explicitly configured, otherwise source-declared convention; anatomical identity and synchronization unqualified',
                'validation_used_to_fit':False,'A_qualified':False}
            mapping=write_new(output/'optical_mapping.json',frozen)
            model=_write_common_model(candidate,spec['actor_id'],local,names,cfg,output)
            write_new(output/'common_actor.json',{**base,'model':model,'native_mapping':candidate['mapping'],'optical_mapping':mapping,
                'parent_actor':spec['candidate'],'mechanical_structure_unchanged':True,'K_freedoms_added':0,'common_to_sources':['andy_optical','andy_xsens'],
                'source_observation_sites_added':43,'all_native_sites_retained':True,'fixed_before_validation':True})
            results=[]
            for row in spec['records']:
                d=_read_record(row,archive,adapter,cfg)
                if d['names']!=names or not np.array_equal(d['basis'],data[0]['basis']):raise ValueError('Source semantics or fixed pelvis gauge changed')
                if gauge_evidence:
                    from .surface_frame_calibration import apply_surface_frame
                    d['local']=apply_surface_frame(d,gauge)
                checks=evaluate_sites(d['local'],d['valid'],local)
                for name,check in zip(names,checks):check.update(marker=name,body=cfg['attachments'][name]['body'],used_for_root_placement=name in ('LASI','RASI','LPSI'),independent_anatomical_accuracy_qualified=False)
                result={**base,'member':row['source']['member'],'role':row['role'],'source':row['source'],'clock':row['clock'],
                    'original_column_order':d['original_names'],'mapped_column_order':d['names'],
                    'common_model':model,'mapping':mapping,'checks':checks,'original_frames':d['original_frames'],
                    'outside_native_clock_frames':d['outside_native_clock_frames'],'root_frame_unavailable_frames':d['root_frame_unavailable_frames'],
                    'measurement_acceptance_bound':None,'pose_reference':'Original MVNX poses on original absolute clocks; interpolated, never K fitted',
                    'status':'fixed_cross_source_mapping_evaluated'}
                if clusters is not None:
                    from .optical_cluster_mapping import evaluate_cluster_frames
                    result['fixed_cluster_frame_drift']=evaluate_cluster_frames(d,clusters,gauge)
                path=output/(Path(row['source']['member']).stem+'.json');write_new(path,result)
                results.append({'member':row['source']['member'],'role':row['role'],'result':asset(path)})
            verify_asset(candidate['model']);verify_asset(candidate['mapping'])
            return write_new(output/'result.json',{**base,'status':'fixed_cross_source_mapping_evaluated','common_model':model,'mapping':mapping,'records':results})
    except (ValueError,KeyError,OSError,RuntimeError) as exc:
        return write_new(output/'result.json',{**base,'status':'failed','error':str(exc),'records':spec['records']})


def run(registration,output):
    import json,time,multiprocessing
    from pathlib import Path
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
    from .artifacts import asset,verify_asset,write_new
    from osim_alignment import environment
    r=json.loads(registration.read_text())
    if environment()!=r['environment']:raise ValueError('Registered OpenSim environment changed')
    for ref in r['identity']:verify_asset(ref)
    output.mkdir(parents=True,exist_ok=False);started=time.monotonic();complete=[]
    def update(state,error=None):
        observations=r['config'].get('task')=='optical_observation_transport'
        title='Andy 原始光学到冻结共同模型的直接观测转换' if observations else 'Andy 共同演员上的光学局部点标定与独立动作验证'
        detail='原时钟、冻结局部点、独立留点；不使用原生姿态或 K' if observations else '原时钟、既定两条标定，体型和关节不改'
        if r['config'].get('task')=='optical_rotation_invariants':
            title='Andy 固定框架映射的跨姿态必要条件'
            detail='全部保留配对动作；原时钟、原支撑点，不拟合任何映射或时间偏移'
        tmp=output/'progress.tmp';tmp.write_text(json.dumps({'state':state,'title':title,
            'message':f'{len(complete)}/{len(r["actors"])} 位光学保留演员；'+detail,
            'elapsed_s':time.monotonic()-started,'error':error,'A_qualified':False},ensure_ascii=False,indent=2)+'\n');tmp.replace(output/'progress.json')
    update('running')
    try:
        runner=actor_run
        if r['config'].get('task')=='optical_observation_transport':
            from .optical_observations import actor_run as runner
        elif r['config'].get('task')=='optical_rotation_invariants':
            from .rotation_invariants import actor_run as runner
        with ProcessPoolExecutor(max_workers=r['config']['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
            pending={pool.submit(runner,a,r['config'],r['optical_archive'],str(output)):a['actor_id'] for a in r['actors']}
            while pending:
                ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in ready:
                    a=pending.pop(future);ref=future.result();complete.append({'actor_id':a,'result':ref})
                    print(json.dumps({'actor':a,'result':ref}),flush=True)
                update('running')
        for ref in r['identity']+[r['optical_archive']]:verify_asset(ref)
        counts={}
        for row in complete:
            status=json.loads(Path(row['result']['path']).read_text())['status']
            counts[status]=counts.get(status,0)+1
        write_new(output/'index.json',{'registration':asset(registration),'actors':complete,'original_records':r['original_records'],
            'retained_records':r['retained_records'],'elapsed_s':time.monotonic()-started,'actor_status_counts':counts,
            'processing_complete':True,'A_qualified':False,'K_allowed':False})
        update('failed' if counts.get('failed') else 'completed',json.dumps(counts,ensure_ascii=False))
    except BaseException as exc:update('failed',str(exc));raise


def summarize(index,output):
    import json
    from pathlib import Path
    from .artifacts import verify_asset,asset,write_new
    document=json.loads(index.read_text());rows=[]
    for entry in sorted(document['actors'],key=lambda a:a['actor_id']):
        verify_asset(entry['result']);d=json.loads(Path(entry['result']['path']).read_text())
        row={k:d[k] for k in ('actor_id','status','original_retained_records')}
        row.update(evidence=entry['result'],A_qualified=False)
        if d['status']!='fixed_cross_source_mapping_evaluated':
            row['error']=d.get('error',d.get('reason'));rows.append(row);continue
        for key in ('common_model','mapping'):verify_asset(d[key]);row[key]=d[key]
        mapping=json.loads(Path(d['mapping']['path']).read_text())
        row.update(frames=0,records_evaluated=len(d['records']),calibration_records=0,validation_records=0,
            outside_native_clock_frames=0,root_frame_unavailable_frames=0,validation_groups={},
            surface_frame_calibration=mapping.get('surface_frame_calibration'))
        for record in d['records']:
            verify_asset(record['result']);result=json.loads(Path(record['result']['path']).read_text())
            if result['common_model']!=d['common_model'] or result['mapping']!=d['mapping']:
                raise ValueError('Model or mapping changed across records')
            for key in ('outside_native_clock_frames','root_frame_unavailable_frames'):row[key]+=result[key]
            row['frames']+=result['original_frames']
            if record['role']=='calibration':row['calibration_records']+=1;continue
            row['validation_records']+=1
            for check in result['checks']:
                group=row['validation_groups'].setdefault(check['body'],{'maximum_record_site_median_m':0.,'maximum_record_site_p95_m':0.,
                    'maximum_m':0.,'record_site_missing':0,'record_site_total':0})
                group['record_site_total']+=1;quantiles=check['distance_quantiles_m']
                if quantiles is None:group['record_site_missing']+=1;continue
                for key,i in (('maximum_record_site_median_m',1),('maximum_record_site_p95_m',2),('maximum_m',4)):
                    group[key]=max(group[key],quantiles[i])
        rows.append(row)
    return write_new(output,{'index':asset(index),'original_records':document['original_records'],
        'retained_records':document['retained_records'],'evaluated_records':sum(a.get('records_evaluated',0) for a in rows),
        'frames':sum(a.get('frames',0) for a in rows),'elapsed_s':document['elapsed_s'],'actors':rows,
        'actor_status_counts':document.get('actor_status_counts'),'A_qualified':False,'K_allowed':False,
        'interpretation':'Fixed local observations on unchanged joint mechanics; all validation is exposed development data. Residuals are neither measurement bounds nor full A certificates.'})
