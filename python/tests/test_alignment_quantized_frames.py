import numpy as np
import pytest

from motiogen.evalkit.alignment.quantized_frames import (
    prediction_intervals, declared_boxes, frame_interval, QuantizedPointMap)
from motiogen.evalkit.alignment.articulated import compile_osim
from motiogen.evalkit.alignment.artifacts import write_new
from motiogen.evalkit.alignment.observation_mapping import rebase_joint_tree


TOKENS = [['0.000000', '0.000000', '0.000000'],
          ['0.120000', '0.000000', '0.000000'],
          ['0.000000', '0.160000', '0.000000'],
          ['0.040000', '0.050000', '0.060000']]


def observations():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(81702)
    rotations = Rotation.random(257, random_state=rng).as_matrix()
    positions = rng.uniform(-.8, .8, (257, 3))
    local = np.asarray(TOKENS, float)
    points = np.einsum('tij,mj->tmi', rotations, local)+positions[:, None]
    scale = float(np.float32(.09))
    words = np.trunc(points*1000/scale).astype(np.int16)
    return points, words, scale, rotations, positions


def test_known_cross_pose_truth_is_inside_outward_triad_predictions():
    points, words, scale, _, _ = observations()
    predicted, observed, identifiable = prediction_intervals(words, scale, TOKENS, [0, 1, 2])
    assert identifiable.all()
    assert np.all(points >= predicted[0]) and np.all(points <= predicted[1])
    assert np.all(points >= observed[0]) and np.all(points <= observed[1])
    # This is an input-derived small bound, not the K accuracy allowance.
    assert np.max(predicted[1]-predicted[0]) < .005


def test_withheld_error_reflection_and_wrong_units_are_not_self_validated():
    _, words, scale, _, _ = observations()
    first, _, _ = prediction_intervals(words, scale, TOKENS, [0, 1, 2])
    changed = words.copy(); changed[:, 3, 0] += 400
    prediction, observed, _ = prediction_intervals(changed, scale, TOKENS, [0, 1, 2])
    assert all(np.array_equal(a, b) for a, b in zip(first, prediction))
    assert np.all(np.any((prediction[1][:, 3] < observed[0][:, 3])
                        | (prediction[0][:, 3] > observed[1][:, 3]), axis=-1))
    mirrored = words.copy(); mirrored[:, :, 0] *= -1
    prediction, observed, _ = prediction_intervals(mirrored, scale, TOKENS, [0, 1, 2])
    assert np.all(np.any((prediction[1][:, 3] < observed[0][:, 3])
                        | (prediction[0][:, 3] > observed[1][:, 3]), axis=-1))
    prediction, observed, _ = prediction_intervals(words, float(np.float32(scale*10)), TOKENS, [0, 1, 2])
    assert np.all(np.any((prediction[1][:, 1] < observed[0][:, 1])
                        | (prediction[0][:, 1] > observed[1][:, 1]), axis=-1))


def test_unidentifiable_rotation_and_missing_raw_integer_evidence_reject():
    line = [['0.000000']*3, ['0.100000', '0.000000', '0.000000'],
            ['0.200000', '0.000000', '0.000000']]
    _, valid = frame_interval(declared_boxes(line), [0, 1, 2])
    assert not valid.any()
    with pytest.raises(ValueError):
        prediction_intervals(np.zeros((1, 4, 3)), .1, TOKENS, [0, 1, 2])


def test_actual_OSIM_attachment_map_and_partial_capability(tmp_path):
    names = ['a', 'b', 'c', 'd', 'e', 'f']
    points = {n: {'source_tokens': t, 'pos_b_m': list(map(float, t))} for n, t in zip(names, TOKENS)}
    partial = {n: {'source_tokens': t, 'pos_b_m': list(map(float, t))}
               for n, t in zip(names[4:], TOKENS[:2])}
    definition = {'tree': {'names': ['root', 'limb'], 'parents': [-1, 0], 'root': 0},
                  'segments': [{'name': 'root', 'points': points}, {'name': 'limb', 'points': partial}]}
    centers = np.array([[0., 0., 0.], [.03, .01, -.02]])
    skeleton, transforms, sites = rebase_joint_tree(definition, centers, centers)
    model = compile_osim(skeleton, tmp_path/'actor.osim', actor_id='actor',
        geometry_evidence={'status': 'candidate'}, diagnostic_candidate=True, world_up='Z', landmarks=sites)
    mapping = write_new(tmp_path/'map.json', {'actor_id': 'actor',
        'source_to_OSIM_body': dict(zip(definition['tree']['names'], transforms.tolist())),
        'landmarks_in_OSIM_frames': sites})
    adapter = QuantizedPointMap('actor', model['model'], mapping, definition, names)
    _, words, scale, rotations, positions = observations()
    words = np.concatenate([words, words[:, :2]], axis=1)
    frames, reports, masks = adapter.evaluate(words, np.ones(words.shape[:2], bool), scale)
    assert set(frames) == {'root'}
    assert reports['limb']['status'] == 'partial_points_only_no_full_rotation'
    assert reports['root']['independent_point_validation_available']
    assert not any(r['contradicted_frames'] for r in reports['root']['points'])
    assert not np.unpackbits(masks['root__contradicted'], axis=1)[:, :len(words)].any()
    assert np.max(abs(frames['root'][:, :3, :3]-rotations)) < .002
    assert np.max(abs(frames['root'][:, :3, 3]-positions)) < .001
    assert not reports['root']['A_qualified']
    with pytest.raises(ValueError):
        QuantizedPointMap('other', model['model'], mapping, definition, names)


def test_frozen_owners_enable_frame_without_using_withheld_point_or_losing_partial_body(tmp_path):
    names = ['a', 'b', 'c', 'd', 'e', 'f']
    points = {n: {'source_tokens': t, 'pos_b_m': list(map(float, t))} for n, t in zip(names, TOKENS)}
    limb = {n: {'source_tokens': t, 'pos_b_m': list(map(float, t))}
            for n, t in zip(['e', 'f', 'c', 'd'], TOKENS)}
    definition = {'tree': {'names': ['root', 'limb'], 'parents': [-1, 0], 'root': 0},
                  'segments': [{'name': 'root', 'points': points}, {'name': 'limb', 'points': limb}]}
    centers = np.array([[0., 0., 0.], [.03, .01, -.02]])
    skeleton, transforms, sites = rebase_joint_tree(definition, centers, centers)
    model = compile_osim(skeleton, tmp_path/'actor.osim', actor_id='actor',
        geometry_evidence={'status': 'candidate'}, diagnostic_candidate=True, world_up='Z', landmarks=sites)
    mapping = write_new(tmp_path/'map.json', {'actor_id': 'actor',
        'source_to_OSIM_body': dict(zip(definition['tree']['names'], transforms.tolist())),
        'landmarks_in_OSIM_frames': sites})
    old = QuantizedPointMap('actor', model['model'], mapping, definition, names)
    fixed = QuantizedPointMap('actor', model['model'], mapping, definition, names,
                             fixed_owners={n: 'root' if n in names[:4] else 'limb' for n in names})
    assert old.frozen['root']['support'] is None
    assert fixed.frozen['root']['support'] == [0, 1, 2]
    _, words, scale, rotations, _ = observations()
    words = np.concatenate([words, words[:, :2]], axis=1)
    frames, reports, _ = fixed.evaluate(words, np.ones(words.shape[:2], bool), scale)
    assert set(frames) == {'root'}
    assert reports['root']['unique_withheld_point_count'] == 1
    assert not reports['limb']['full_rotation_produced']
    assert np.max(abs(frames['root'][:, :3, :3]-rotations)) < .002
    words[:, 3, 0] += 400
    after, bad, _ = fixed.evaluate(words, np.ones(words.shape[:2], bool), scale)
    assert np.array_equal(frames['root'], after['root'])
    assert bad['root']['points'][3]['contradicted_frames'] == len(words)
    assert not bad['root']['A_qualified']
