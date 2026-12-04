"""Enforce the immutable original optical source admission at A entry points."""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
from .artifacts import asset,verify_asset
from .source_catalog import ExcludedSource


class OpticalSourceAdmission:
    def __init__(self,path):
        self.reference=asset(path);pointer=json.loads(Path(path).read_text())
        if pointer.get('schema')!='active-optical-source-admission-v1':raise ValueError('Unknown optical admission pointer')
        self.references=[self.reference,pointer['admission'],pointer['registration']]
        for ref in self.references:verify_asset(ref)
        self.document=json.loads(Path(pointer['admission']['path']).read_text())
        registration=json.loads(Path(pointer['registration']['path']).read_text())
        if self.document['registration']!=pointer['registration'] or self.document['archive']!=registration['archive']:
            raise ValueError('Source admission and registration differ')
        self.rows={r['member']:r for r in self.document['records']}
        if not self.rows or len(self.rows)!=len(self.document['records']):raise ValueError('Empty or duplicate optical source roster')
        self.actor_decisions={a['actor_id']:a['decision'] for a in self.document['actors']}
        for row in self.rows.values():
            if row['actor_id'] not in self.actor_decisions:raise ValueError('Unknown source actor')
            if row['decision']=='admit' and (self.actor_decisions[row['actor_id']]!='admit' or row['source_quality_passed'] is not True):
                raise ValueError('Excluded source promoted to admitted')

    def resolve_for_alignment(self,member,sha256,*,actor_id):
        for ref in self.references:verify_asset(ref)
        row=self.rows.get(member)
        if row is None:raise ValueError('Original source not registered')
        if row['sha256']!=sha256:raise ValueError('Original CSV identity changed')
        if row['actor_id']!=actor_id:raise ValueError('Wrong optical actor identity')
        if row['decision']!='admit':raise ExcludedSource(row['reason']+': '+row['actor_id'])
        return deepcopy(row)

    def require_K_qualification(self):
        raise ValueError('Source eligibility is not A qualification; k2_0 remains closed')


class FileOpticalSourceAdmission:
    """An original-file ledger, independent of archive-specific Andy policy."""
    def __init__(self,path):
        self.reference=asset(path);pointer=json.loads(Path(path).read_text())
        if pointer.get('schema')!='active-file-optical-source-admission-v1':raise ValueError('Unknown optical file admission pointer')
        self.references=[self.reference,pointer['admission'],pointer['registration']]
        for ref in self.references:verify_asset(ref)
        self.document=json.loads(Path(pointer['admission']['path']).read_text())
        registration=json.loads(Path(pointer['registration']['path']).read_text())
        if self.document['registration']!=pointer['registration']:raise ValueError('Admission registration changed')
        self.references.append(registration['original_registration']);verify_asset(self.references[-1])
        original=json.loads(Path(registration['original_registration']['path']).read_text())
        expected={(a['actor_id'],r['path'],r['sha256']) for a in original['actors']
                  for role in ('calibration','validation') for r in a[role]}
        self.rows={r['source_id']:r for r in self.document['records']}
        actual={(r['actor_id'],r['source_id'],r['sha256']) for r in self.document['records']}
        if not expected or actual!=expected or len(self.rows)!=len(self.document['records']):
            raise ValueError('Original optical source denominator changed')
        self.actor_decisions={a['actor_id']:a['decision'] for a in self.document['actors']}
        if set(self.actor_decisions)!={a['actor_id'] for a in original['actors']}:raise ValueError('Original optical actor roster changed')
        for row in self.rows.values():
            if row['decision'] not in ('admit','exclude'):raise ValueError('Unknown optical source decision')
            if row['decision']=='admit' and (self.actor_decisions[row['actor_id']]!='admit' or row['source_quality_passed'] is not True):
                raise ValueError('Excluded optical file promoted')

    def resolve_for_alignment(self,path,sha256,*,actor_id):
        for ref in self.references:verify_asset(ref)
        row=self.rows.get(str(Path(path).resolve()))
        if row is None:raise ValueError('Original optical file not registered')
        if row['actor_id']!=actor_id:raise ValueError('Wrong optical actor identity')
        if row['sha256']!=sha256:raise ValueError('Original optical file identity changed')
        verify_asset({'path':row['source_id'],'sha256':sha256})
        if row['decision']!='admit':raise ExcludedSource(row['reason']+': '+row['source_id'])
        return deepcopy(row)

    def require_K_qualification(self):
        raise ValueError('Original source eligibility is not A qualification; k2_0 remains closed')
