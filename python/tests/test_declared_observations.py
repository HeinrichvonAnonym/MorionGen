import numpy as np
import pytest

from motiogen.evalkit.alignment.declared_observations import (
    marker_attachments, observe_attached_points, observation_coverage, point_arithmetic_bound)


def test_point_attachment_keeps_nonzero_local_offset_and_body_identity():
    frames = np.tile(np.eye(4), (2, 2, 1, 1))
    frames[1, 1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    frames[:, 1, :3, 3] = [2, 3, 4]
    attached = {'marker': {'body': 'upper', 'local_m': [.2, .4, .6]}}
    observed = observe_attached_points(frames, ['other', 'upper'], attached)
    expected = np.array([[[2.2, 3.4, 4.6]], [[1.6, 3.2, 4.6]]])
    bound = point_arithmetic_bound(frames, ['other', 'upper'], attached)
    assert np.all(abs(observed-expected) <= bound)
    assert not np.all(abs(observed-frames[:, 1:2, :3, 3]) <= bound)


def test_unsupported_frame_or_missing_location_never_falls_back_to_body_origin():
    xml = '<Model><BodySet><objects><Body name="b"/></objects></BodySet><MarkerSet><objects><Marker name="m"><socket_parent_frame>{}</socket_parent_frame>{}</Marker></objects></MarkerSet></Model>'
    assert marker_attachments(xml.format('/bodyset/b', '<location>1 2 3</location>'))['m']['local_m'] == [1., 2., 3.]
    with pytest.raises(ValueError):
        marker_attachments(xml.format('/bodyset/b/offset', '<location>1 2 3</location>'))
    with pytest.raises(ValueError):
        marker_attachments(xml.format('/bodyset/b', ''))


def test_coverage_keeps_observed_and_model_only_fields_separate():
    result = observation_coverage({'a': {}, 'model_only': {}}, ['a', 'source_only'])
    assert result['shared'] == ['a']
    assert result['observed_without_attachment'] == ['source_only']
    assert result['model_without_observation'] == ['model_only']
