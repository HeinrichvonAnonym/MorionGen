import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from motiogen.evalkit.alignment.artifacts import asset, write_new
from motiogen.evalkit.alignment.bilateral import run_raw, spherical_marker_consistency, summarize_raw


def fixture(tmp_path, monkeypatch, wrong_hash=False):
    monkeypatch.setitem(sys.modules, 'osim_alignment', SimpleNamespace(environment=lambda: {'test': 'frozen'}))
    names = ['LFHD', 'RFHD', 'LBHD', 'RBHD']
    header = ('NO_OF_FRAMES,2\nNO_OF_CAMERAS,12\nNO_OF_MARKERS,4\nFREQUENCY,120\n'
              'DATA_INCLUDED,3D\nMARKER_NAMES,'+','.join(names)+'\ntimestamp,'+
              ','.join(n+' '+a for n in names for a in 'XYZ')+'\n[s],'+','.join(['[mm]']*12)+'\n')
    # One correct frame and one literal swapped rear left/right pair.
    raw = (header+'1500000000,-100,0,0,100,0,0,-80,100,0,80,100,0\n'+
           '1500000000.0083333333,-100,0,0,100,0,0,80,100,0,-80,100,0\n').encode()
    archive = tmp_path/'original.zip'
    with zipfile.ZipFile(archive, 'w') as z: z.writestr('person.qualisys.csv', raw)
    registration = tmp_path/'registration.json'
    write_new(registration, {'config': {'groups': {'head': names}}, 'identity': [],
        'environment': {'test': 'frozen'}, 'archive': asset(archive),
        'original_record_count': 2, 'retained_record_count': 1,
        'records': [{'actor_id': 'andy/a', 'member': 'person.qualisys.csv', 'role': 'calibration', 'frames': 2,
                     'sha256': 'wrong' if wrong_hash else hashlib.sha256(raw).hexdigest()}]})
    return registration


def test_raw_diagnosis_preserves_calibration_defects_and_original_denominator(tmp_path, monkeypatch):
    registration = fixture(tmp_path, monkeypatch)
    result = run_raw(registration, tmp_path/'output')
    index = json.loads(open(result['path']).read())
    assert index['original_record_count'] == 2 and index['retained_record_count'] == 1
    assert not index['admission_changed'] and not index['A_qualified']
    record = json.loads(open(index['records'][0]['result']['path']).read())
    assert record['role'] == 'calibration'
    assert record['groups']['head']['opposed_frame_ranges'] == [[1, 1]]
    summary=summarize_raw(tmp_path/'output/index.json',tmp_path/'summary.json')
    value=json.loads(open(summary['path']).read())
    assert value['actors'][0]['direction_checks']['head']['opposed_frames']==1
    assert value['actors'][0]['source_admission_decision'] is None
    index['records']=[]
    (tmp_path/'incomplete.json').write_text(json.dumps(index))
    with pytest.raises(ValueError,match='complete retained'):
        summarize_raw(tmp_path/'incomplete.json',tmp_path/'bad_summary.json')


def test_changed_raw_identity_is_rejected_before_any_diagnosis(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='CSV changed'):
        run_raw(fixture(tmp_path, monkeypatch, True), tmp_path/'output')


def test_all_original_fields_detects_duplicates_without_registered_cluster_groups(tmp_path, monkeypatch):
    registration = fixture(tmp_path, monkeypatch)
    value = json.loads(registration.read_text()); archive = tmp_path/'original.zip'
    with zipfile.ZipFile(archive) as source:
        raw = source.read('person.qualisys.csv')
    raw = raw.replace(b'80,100,0,-80,100,0\n', b'80,100,0,-100,0,0\n')
    with zipfile.ZipFile(archive, 'w') as source: source.writestr('person.qualisys.csv', raw)
    value['archive'] = asset(archive); value['records'][0]['sha256'] = hashlib.sha256(raw).hexdigest()
    value['config'] = {'groups': {}, 'distinct_marker_scope': 'all_original_fields'}
    updated = tmp_path/'all_fields.json'; write_new(updated, value)
    result = run_raw(updated, tmp_path/'all_fields')
    index = json.loads(Path(result['path']).read_text())
    record = json.loads(Path(index['records'][0]['result']['path']).read_text())
    assert record['groups'] == {}
    assert not record['exact_correspondence']['source_quality_passed']
    assert record['exact_correspondence']['faults'][0]['markers'] == ['LFHD', 'RBHD']
    assert record['exact_correspondence']['faults'][0]['frame_indices'] == [1]


def test_sphere_geometry_bound_keeps_missing_and_does_not_become_admission():
    p=np.array([[[0.,0,0],[.002,0,0]],[[0.,0,0],[.0125,0,0]],[[0.,0,0],[np.nan]*3]])
    result=spherical_marker_consistency(p,['front','back'],.0125)
    assert result['nominal_overlap_frames']==1
    assert result['pairs'][0]['frame_ranges']==[[0,0]]
    bound=result['maximum_endpoint_correction_lower_bound_m']
    assert .005249999999 < bound <= .00525
    assert result['source_admission_decision'] is None and not result['A_qualified']
    p[0,1]=[.01,.01,0]  # Axis-aligned broad phase alone must not reject this.
    assert spherical_marker_consistency(p,['a','b'],.0125)['nominal_overlap_frames']==0
