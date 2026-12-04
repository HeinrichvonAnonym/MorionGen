"""Check complete optical source/calibration/validation artifact bindings."""
from __future__ import annotations
import json
from pathlib import Path
from .artifacts import asset,verify_asset


def observation_rows(registration,decoded):
    expected={}
    for actor in registration['actors']:
        for role in ('calibration','validation'):
            for source in actor[role]:
                source_id=source.get('recording_id') or source['path']
                if source_id in expected:raise ValueError('Source reused across actor or calibration/validation roles')
                expected[source_id]=(actor['actor_id'],role,source)
    actual={}
    for row in decoded['rows']:
        source=row['source'];source_id=source.get('recording_id') or source['path']
        if source_id in actual:raise ValueError('Duplicate decoded source')
        actual[source_id]=(row['actor_id'],row['role'],source)
    if not expected or actual!=expected:raise ValueError('Decoded source identities or complete recording roles changed')
    return expected


def audit(registration_path,decoded_path,calibration_path,validation_path,prior_calibration_path=None):
    refs={k:asset(p) for k,p in [('registration',registration_path),('decoded',decoded_path),
                               ('calibration',calibration_path),('validation',validation_path)]}
    r,d,c,v=[json.loads(Path(refs[k]['path']).read_text()) for k in ('registration','decoded','calibration','validation')]
    if any(a['registration']!=refs['registration'] for a in (d,c,v)) or c['decoded']!=refs['decoded']:
        raise ValueError('Evidence belongs to another source registration or decoder artifact')
    expected=observation_rows(r,d)
    def actors(rows):
        result={a['actor_id']:a for a in rows}
        if len(result)!=len(rows) or set(result)!={a['actor_id'] for a in r['actors']}:
            raise ValueError('Actor roster is incomplete or changed')
        return result
    models=actors(c['actors']);results=actors(v['actors']);prior={};unchanged=[]
    if prior_calibration_path is not None:
        refs['prior_calibration']=asset(prior_calibration_path)
        prior={a['actor_id']:a for a in json.loads(Path(prior_calibration_path).read_text())['actors']}
    for row in d['rows']:verify_asset(row['decoded'])
    source_rows={row['source'].get('recording_id') or row['source']['path']:row for row in d['rows']}
    for actor,entry in models.items():
        verify_asset(entry['calibration']);model=json.loads(Path(entry['calibration']['path']).read_text())
        if model['actor_id']!=actor or model['registration']!=refs['registration'] or results[actor]['calibration']!=entry['calibration']:
            raise ValueError('Frozen calibration actor or version changed')
        required=set(r['config']['clusters'])
        if set(model['templates'])|set(model['failures']).intersection(required)!=required:
            raise ValueError('A required marker cluster disappeared')
        actual={}
        for row in results[actor]['validation']:
            source=row['source'];key=source.get('recording_id') or source['path']
            if key in actual or key not in source_rows or row['frames']!=source_rows[key]['frames']:
                raise ValueError('Validation source repeated, missing or frame denominator changed')
            actual[key]=(actor,'validation',source)
        if actual!={k:value for k,value in expected.items() if value[:2]==(actor,'validation')}:
            raise ValueError('Full retained validation coverage missing')
        if prior:
            verify_asset(prior[actor]['calibration']);old=json.loads(Path(prior[actor]['calibration']['path']).read_text())
            if any(model[k]!=old[k] for k in ('templates','joint_hypotheses','failures')):
                raise ValueError('Common calibration changed while expanding validation')
            unchanged.append(actor)
    for ref in refs.values():verify_asset(ref)
    return {'schema':'optical-evidence-binding-audit-v1','inputs':refs,'source_and_actor_bindings_passed':True,
            'actors':len(models),'records':len(expected),'frames':sum(row['frames'] for row in d['rows']),
            'calibration_records':sum(row['role']=='calibration' for row in d['rows']),
            'validation_records':sum(row['role']=='validation' for row in d['rows']),
            'validation_frames':sum(row['frames'] for row in d['rows'] if row['role']=='validation'),
            'unchanged_prior_common_calibrations':unchanged,
            'A_passed':False,'k2_0_allowed':False,
            'scope':'Complete source/actor/role/geometry evidence binding only; no measurement or anatomical qualification'}
