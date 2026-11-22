"""Alias duration, audit identity and failed-reference denominator safeguards."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.x.denominator import build, interval_union


def sources(tmp_path):
    raw=[];audits=[]
    # Same capture, two overlapping exports. The full export's extra time is
    # genuine duration; overlap and independently repeated processing are not.
    for i,(name,first,last) in enumerate([('base',1.,3.),('full',0.,4.)]):
        folder=tmp_path/name;folder.mkdir()
        raw.append(dict(original_id='s1:walk_1',source_file=name,source_sha256=name,
            subject='s1',action='walk',condition='known',provided_reference_segments=[]))
        times=np.arange(first,last,.5)
        np.savez(folder/'geometry_evidence.npz',times=times)
        detail=dict(source_sha256=name,rate_hz=2.,frames=len(times),
            candidate_windows=[dict(time_start_s=first,time_end_s=last-.5)])
        path=folder/'audit.json';path.write_text(json.dumps(detail))
        audits.append(dict(source_file=name,audit=str(path),status='candidate'))
    inventory=tmp_path/'inventory.json';inventory.write_text(json.dumps(dict(inventory=raw,original_candidates=1)))
    measurement=tmp_path/'measurement.json';measurement.write_text(json.dumps(dict(results=audits)))
    reference=tmp_path/'reference.json';reference.write_text(json.dumps(dict(results=[
        dict(source_sha256='base',output='failed_reference',status='reference_pipeline_failure',reason='IK failed')
    ])))
    return inventory,measurement,reference


def test_aliases_and_failed_reference_remain_one_pending_original(tmp_path):
    inventory,measurement,reference=sources(tmp_path)
    result=build(inventory,measurement,[reference]);row=result['records'][0]
    assert result['candidate_original_records']==1 and result['source_export_files']==2
    assert row['source_duration_s']==4. and row['candidate_projection_duration_s']==4.
    assert not row['provided_reference_available'] and row['source_exclusion'] is None
    assert row['source_eligibility']=='pending_source_gt_qualification'
    assert len(row['reconstruction_attempts'])==1 and result['groups'][0]['source_pending_original_records']==1
    assert result['source_qualified_original_records']==0


def test_source_audit_failure_is_unresolved_not_excluded(tmp_path):
    inventory,measurement,_=sources(tmp_path)
    d=json.loads(measurement.read_text());d['results'][1]=dict(source_file='full',status='audit_failure',reason='missing channel')
    measurement.write_text(json.dumps(d));result=build(inventory,measurement)
    assert result['measurement_audit_unresolved_exports']==1
    assert result['candidate_original_records']==1
    assert result['records'][0]['source_exclusion'] is None


def test_mismatched_audit_is_rejected_and_bad_intervals_cannot_pass(tmp_path):
    inventory,measurement,_=sources(tmp_path)
    path=tmp_path/'base/audit.json';d=json.loads(path.read_text());d['source_sha256']='different_source';path.write_text(json.dumps(d))
    with pytest.raises(ValueError,match='identity'):build(inventory,measurement)
    assert interval_union([(1,2),(0,1),(1.5,3),(4,5)])==[[0,3],[4,5]]
    with pytest.raises(ValueError):interval_union([(0,float('nan'))])
