import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'utils'))
from motiogen.evalkit.alignment.native_point_mapping import source_bindings, inspect_group, transform_difference


def definition():
    points = {'a': [0., 0., 0.], 'b': [1., 0., 0.], 'c': [0., 1., 0.],
              'd': [.1, .1, .2], 'shared': [.2, .3, .4]}
    return {'segments': [
        {'name': 'body', 'points': {n: {'pos_b_m': p} for n, p in points.items()}},
        {'name': 'other', 'points': {'shared': {'pos_b_m': [0., 0., 0.]}}}]}


def test_known_motion_and_withheld_point_detection():
    d = definition(); binding = source_bindings(d, ['a', 'b', 'c', 'd', 'shared'])
    g = binding['groups']['body']; local = np.array(g['local_m'])
    rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    points = np.stack([local, local@rotation.T+[2., -3., .5]])
    result, frames = inspect_group(points, g)
    assert result['support'] == [0, 1, 2]
    assert g['ambiguous_points'] == {'shared': ['body', 'other']}
    assert max(r['distance_error_m']['maximum_absolute_value'] for r in result['point_errors']) < 2e-15
    assert np.allclose(frames[1, :3, :3], rotation)
    points[1, 3, 2] += .03
    bad, unchanged = inspect_group(points, g)
    assert np.array_equal(frames, unchanged)
    assert abs(bad['point_errors'][3]['distance_error_m']['maximum_absolute_value']-.03) < 1e-15


def test_wrong_scale_and_missing_unique_support_are_not_hidden():
    binding = source_bindings(definition(), ['a', 'b', 'c', 'd', 'shared'])
    g = binding['groups']['body']; p = np.array(g['local_m'])[None]*2
    result, _ = inspect_group(p, g)
    assert max(x['absolute_distance_error_m']['maximum_absolute_value'] for x in result['pair_invariants']) > 1
    p[:, 0] = np.nan
    missing, _ = inspect_group(p, g)
    assert missing['placed_frames'] == 0
    other, frame = inspect_group(np.zeros((2, 1, 3)), binding['groups']['other'])
    assert frame is None
    assert other['frame_status'] == 'insufficient_noncollinear_uniquely_owned_points'


def test_rotation_error_detects_pi_and_not_only_skew():
    a = np.eye(4)[None]; b = a.copy(); b[0, 0, 0] = b[0, 1, 1] = -1
    report = transform_difference(a, b)
    assert report['rotation_error_rad']['maximum_absolute_value'] == np.pi


def test_collinear_points_do_not_gain_full_rotation():
    d = {'segments': [{'name': 'line', 'points': {str(i): {'pos_b_m': [i, 0., 0.]} for i in range(4)}}]}
    g = source_bindings(d, ['0', '1', '2', '3'])['groups']['line']
    assert g['support'] is None
    assert not g['full_frame_observable_from_unique_points']


def test_fixed_ownership_preserves_original_domains_and_cannot_omit_points():
    d = definition(); names = ['a', 'b', 'c', 'd', 'shared']
    assignment = {n: 'body' for n in names}
    frozen = source_bindings(d, names, assignment)
    assert frozen['declared_owners']['shared'] == ['body', 'other']
    assert frozen['owners']['shared'] == ['body']
    assert frozen['unobserved_bodies'] == ['other']
    assert frozen['groups']['body']['ambiguous_points'] == {}
    assert frozen['groups']['body']['support'] == [0, 1, 2]
    assert not frozen['K_used']
    for wrong in ({n: b for n, b in assignment.items() if n != 'shared'},
                  {**assignment, 'shared': 'invented_body'}, {**assignment, 'a': 'other'}):
        with pytest.raises(ValueError, match='literal declared domain'):
            source_bindings(d, names, wrong)


def test_owner_evidence_cannot_cross_actor_calibration_or_source_identity(tmp_path):
    import copy
    from motiogen.evalkit.alignment.artifacts import write_new
    from motiogen.evalkit.alignment.native_point_mapping import bind_frozen_ownership

    d = definition(); names = ['a', 'b', 'c', 'd', 'shared']
    definition_ref = write_new(tmp_path/'definition.json', {'definition': d})
    actor = {'actor_id': 'test/a', 'calibration': ['one', 'two'],
             'records': [{'member': m, 'result': definition_ref} for m in ['one', 'two']],
             'point_sources': [{'member': 'one.c3d', 'names': names, 'sha256': 'source-identity'}],
             'point_archive': {'path': 'original-archive'}, 'point_admission': {'decision': 'admit'}}
    assignment = {n: 'body' for n in names}
    ownership = write_new(tmp_path/'owners.json', {'actor_id': 'test/a', 'validation_used_for_deduction': False,
        'declared_owners': source_bindings(d, names)['owners'],
        'inference': {'status': 'unique_declared_owner_solution', 'assignment': assignment,
                      'domains': {n: [b] for n, b in assignment.items()}}})
    result = write_new(tmp_path/'result.json', {'actor_id': 'test/a', 'source_admission': actor['point_admission'],
        'status': 'unique_declared_owner_solution', 'complete_fixed_assignment_not_refuted': True,
        'contradicted_assigned_pair_hypotheses': 0, 'mapping': ownership})
    registration = write_new(tmp_path/'registration.json', {'actors': [{'actor': actor}], 'identity': []})
    write_new(tmp_path/'index.json', {'actors': [{'actor_id': 'test/a', 'result': result}], 'registration': registration})
    good = copy.deepcopy(actor)
    bind_frozen_ownership([good], tmp_path/'index.json')
    assert good['fixed_point_ownership'] == ownership
    for key, replacement in [('actor_id', 'test/b'), ('calibration', ['one', 'validation']),
                             ('point_admission', {'decision': 'exclude'}),
                             ('point_sources', [{'member': 'changed-source'}])]:
        bad = {**actor, key: replacement}
        with pytest.raises(ValueError):
            bind_frozen_ownership([bad], tmp_path/'index.json')
