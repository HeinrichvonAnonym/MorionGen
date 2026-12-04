import numpy as np
import pytest

from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
from motiogen.evalkit.alignment.s7_degradation import retarget


@pytest.mark.parametrize('missing_shank', [False, True])
def test_retarget_preserves_source_masks_and_frozen_fully_observed_outputs(missing_shank):
    labels = ['Pelvis', 'RThigh', 'RShank', 'RFoot', 'LThigh', 'Thorax', 'Head']
    ids = [CANONICAL_BODIES.index(name) for name in labels]
    rest = np.array([[0., 0., 0.], [0., 0., .125], [0., -.5, .125], [0., -1., .125],
                     [0., 0., -.125], [0., .5, 0.], [0., 1., 0.]])
    rig = dict(names=labels, parents=[-1, 0, 1, 2, 0, 0, 5], neutral_joints=rest,
               source_nodes=labels, source_canonical_basis=np.eye(3))
    valid = np.ones((4, len(CANONICAL_BODIES)), bool)
    frames = np.tile(np.eye(4), valid.shape + (1, 1))
    translation = np.arange(4)[:, None, None] * np.array([.25, .125, -.5])
    frames[..., :3, 3][:, ids] = rest + translation
    record = dict(time=np.arange(4)*.05, frames=frames,
                  position_valid=valid.copy(), rotation_valid=valid.copy())
    if missing_shank:
        record['position_valid'][1:3, ids[2]] = False
    for key in ('position_valid', 'rotation_valid'):
        record[key].flags.writeable = False
    before = {key: record[key].copy() for key in ('position_valid', 'rotation_valid')}
    positions, rotations, pm, rm = retarget(record, rig)
    for key, original in before.items():
        assert record[key].tobytes() == original.tobytes()
    for mask, key in [(pm, 'position_valid'), (rm, 'rotation_valid')]:
        np.testing.assert_array_equal(mask, before[key][:, ids])
    # These axis-aligned, exactly representable frames use the original encoder's
    # identity rotations and translated rest positions.
    observed = pm.all(axis=1)
    for actual, expected in [(positions, rest + translation), (rotations, frames[:, ids, :3, :3])]:
        np.testing.assert_equal(np.max(np.abs(actual[observed] - expected[observed])), 0.)
        assert actual[observed].tobytes() == expected[observed].tobytes()
