from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from motiogen.evalkit.alignment.artifacts import write_new
from motiogen.evalkit.alignment.source_views import require_same_retained_members, candidate_view, index_view


def fixture(tmp_path):
    rows = [dict(actor_id='andy/a', member='keep', sha256='keep', frames=2, decision='admit'),
            dict(actor_id='andy/b', member='drop', sha256='drop', frames=2, decision='exclude')]
    gate = SimpleNamespace(document={'records': rows}, rows={r['member']: r for r in rows},
        actor_decisions={'andy/a': 'admit', 'andy/b': 'exclude'}, reference={'path': 'ledger', 'sha256': 'frozen'})
    entries = []
    for row in rows:
        record = write_new(tmp_path/(row['member']+'_record.json'), {'source': row, 'original_frames': 2,
            'actor_id': row['actor_id'], 'role': 'calibration', 'error_m': .123})
        result = write_new(tmp_path/(row['member']+'.json'), {'actor_id': row['actor_id'], 'status': 'unqualified',
            'records': [{'member': row['member'], 'role': 'calibration', 'result': record}],
            'model': {'path': 'unchanged.osim', 'sha256': 'same'}, 'mapping': {'path': 'native.json', 'sha256': 'same'},
            'source_mappings': {'andy_optical:CSV': {'path': 'optical.json', 'sha256': 'same'},
                                'andy_xsens:C3D': {'path': 'c3d.json', 'sha256': 'same'}},
            'observation_bundle': {'path': 'bundle.json', 'sha256': 'same'}})
        entries.append({'actor_id': row['actor_id'], 'result': result})
    path = tmp_path/'index.json'; write_new(path, {'actors': entries, 'elapsed_s': 8., 'original_records': 2})
    return gate, path


@pytest.mark.parametrize('members', [[], ['keep', 'keep'], ['drop'], ['keep', 'drop']])
def test_partial_or_duplicate_motion_set_cannot_reuse_aggregate(tmp_path, members):
    gate, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match='unchanged'): require_same_retained_members(gate, 'andy/a', members)


def test_view_reuses_exact_record_references_and_removes_only_excluded_actor(tmp_path):
    gate, path = fixture(tmp_path); before = path.read_bytes()
    ref = index_view(path, gate, tmp_path/'current.json'); result = json.loads(Path(ref['path']).read_text())
    assert path.read_bytes() == before
    assert result['actors'] == json.loads(before)['actors'][:1]
    assert result['retained_records'] == 1 and not result['numerical_reexecution']
    assert result['historical_elapsed_s'] == 8. and not result['A_qualified']


def test_candidate_retires_only_optical_source_and_keeps_native_geometry(tmp_path):
    gate, path = fixture(tmp_path); before = json.loads(path.read_text())
    ref = candidate_view(path, gate, tmp_path/'current/index.json'); result = json.loads(Path(ref['path']).read_text())
    assert result['actors'][0] == before['actors'][0]
    old = json.loads(Path(before['actors'][1]['result']['path']).read_text())
    new = json.loads(Path(result['actors'][1]['result']['path']).read_text())
    assert new['model'] == old['model'] and new['mapping'] == old['mapping'] and new['records'] == old['records']
    assert new['source_mappings'] == {'andy_xsens:C3D': old['source_mappings']['andy_xsens:C3D']}
    assert 'observation_bundle' not in new
    assert new['historical_observation_bundle'] == old['observation_bundle']
    assert new['model_observation_bundle'] == old['observation_bundle']
    assert new['optical_source_allowed'] is False
