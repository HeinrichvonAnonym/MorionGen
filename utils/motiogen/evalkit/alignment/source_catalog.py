"""Explicit source -> admitted actor -> frozen model/map bindings.

This catalog is for A work. A passing representation experiment never enables K.
Historical candidates and excluded files have no implicit fallback entry.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
from .artifacts import asset, verify_asset


class ExcludedSource(ValueError):
    pass


def _load(ref):
    verify_asset(ref)
    return json.loads(Path(ref['path']).read_text())


def assemble(admission_path, models_path, validation_path):
    refs = {name:asset(path) for name,path in
            [('admission',admission_path),('models',models_path),('validation',validation_path)]}
    admission, models, validation = [_load(refs[k]) for k in ('admission','models','validation')]
    if validation['models'] != refs['models'] or models['registration'] != validation['registration']:
        raise ValueError('Model/validation experiment identities differ')
    registration = _load(models['registration'])
    if registration['admission'] != refs['admission']:
        raise ValueError('Actor models were built for another admitted scope')
    expected = {'bvh/'+a['actor_id'] for a in admission['actors'] if a['decision']=='admit'}
    def unique(rows):
        result={row['actor_id']:row for row in rows}
        if len(result)!=len(rows) or set(result)!=expected:
            raise ValueError('Actor roster missing, duplicated or changed')
        return result
    built, validated = unique(models['actors']), unique(validation['actors'])
    actors={}
    for actor_id in sorted(expected):
        b=built[actor_id];v=validated[actor_id]
        receipt=_load(b['receipt']);mapping=_load(b['mapping']);evidence=_load(v['result'])
        if any(row['actor_id']!=actor_id for row in (receipt,mapping,evidence)):
            raise ValueError('Wrong actor identity in object evidence')
        if not b['model']==receipt['model']==mapping['model']==evidence['model']:
            raise ValueError('Wrong frozen model in object evidence')
        verify_asset(b['model'])
        if evidence['mapping']!=b['mapping'] or mapping['nodes']!=receipt['geometry']['names']:
            raise ValueError('Map changed or required parts were dropped')
        if evidence['status']!='passed' or v['status']!='passed':
            raise ValueError('Source mapping validation has not passed')
        if (evidence.get('k_fit_used') is not False or evidence.get('independent_reference') is not True
                or evidence.get('source_mapping_fixed') is not True):
            raise ValueError('Independent fixed mapping evidence required; K results cannot supply it')
        admitted={r['member']:r['sha256'] for r in admission['records']
                  if 'bvh/'+r['actor_id']==actor_id and r['decision']=='admit'}
        cal={r['member']:r['sha256'] for r in mapping['calibration']}
        val={r['member']:r['sha256'] for r in evidence['recordings']}
        if set(cal)&set(val) or {**cal,**val}!=admitted:
            raise ValueError('Retained recording coverage incomplete or calibration overlap')
        if any(row['status']!='passed' or row['fixed_geometry_passed'] is not True for row in evidence['recordings']):
            raise ValueError('A failed recording cannot be concealed by an aggregate pass')
        actors[actor_id]={'actor_id':actor_id,'model':b['model'],'receipt':b['receipt'],'mapping':b['mapping'],
                          'validation':v['result'],'source_mapping_passed':True,
                          'complete_A_certificate':None,'K_allowed':False}
    return {'schema':'osim-admitted-source-catalog-v1','inputs':refs,'actors':actors,
            'records':admission['records'],'original_counts':admission['counts'],
            'purpose':'A alignment only; complete actor/ROM and program acceptance remain mandatory',
            'A_passed':False,'k2_0_allowed':False}


class SourceCatalog:
    def __init__(self, path):
        self.reference=asset(path);self.document=_load(self.reference)
        if self.document['schema']!='osim-admitted-source-catalog-v1':raise ValueError('Unknown catalog')
        for ref in self.document['inputs'].values():verify_asset(ref)
        self.rows={ (r['package'],r['member']):r for r in self.document['records'] }
        if len(self.rows)!=len(self.document['records']):raise ValueError('Duplicate source entry')

    def resolve_for_alignment(self, package, member, sha256, *, actor_id):
        verify_asset(self.reference)
        row=self.rows.get((package,member))
        if row is None:raise ValueError('Unregistered source; no legacy or inferred-actor fallback')
        if row['sha256']!=sha256:raise ValueError('Raw motion identity changed')
        if row['decision']!='admit':raise ExcludedSource(row['reason']+': '+row['actor_id'])
        if actor_id!='bvh/'+row['actor_id']:raise ValueError('Requested actor differs from source actor')
        actor=self.document['actors'][actor_id]
        for key in ('model','receipt','mapping','validation'):verify_asset(actor[key])
        return dict(deepcopy(actor),source={'package':package,'member':member,'sha256':sha256})

    def require_K_qualification(self):
        # Deliberately no escape hatch on a partial representation catalog.
        raise ValueError('This is an A-work catalog, not complete A program evidence; k2_0 remains closed')
