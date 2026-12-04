import io
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from motiogen.evalkit.alignment.mvnx_source import read


def fixture():
    return '''<mvnx xmlns="http://www.xsens.com/mvn/mvnx" version="4">
    <mvn version="2017" build="original"/>
    <subject label="actor" frameRate="120" segmentCount="2" originalFilename="source.mvn">
    <segments>
      <segment label="Thorax" id="1"><points>
        <point label="jNeck"><pos_b>0.01 0.20 -0.03</pos_b></point>
      </points></segment>
      <segment label="Head" id="2"><points>
        <point label="jNeck"><pos_b>0.02 -0.08 0.04</pos_b></point>
        <point label="pEar"><pos_b>0.00 0.10 0.09</pos_b></point>
      </points></segment>
    </segments>
    <joints><joint label="jNeck"><connector1>Thorax/jNeck</connector1>
      <connector2>Head/jNeck</connector2></joint></joints>
    <frames segmentCount="2" sensorCount="1" jointCount="1">
      <frame time="0" type="identity"><orientation>1 0 0 0 1 0 0 0</orientation>
        <position>0 0 0 -0.01 0.28 -0.07</position></frame>
      <frame index="7" time="58.333" type="normal" tc="native-code">
        <orientation>1 0 0 0 0.9999999 0 0 0</orientation>
        <position>0 0 0 -0.01 0.28 -0.07</position><jointAngle>0 0 0</jointAngle></frame>
      <frame index="8" time="66.667" type="normal">
        <orientation>1 0 0 0 0.7071067811865476 0 0 0.7071067811865476</orientation>
        <position>0 0 0 -0.07 0.18 -0.07</position></frame>
    </frames></subject></mvnx>'''


def parse(text=None, **kwargs):
    return read(io.BytesIO((fixture() if text is None else text).encode()), **kwargs)


def test_native_frames_and_both_joint_centres_survive():
    data = parse()
    tree = data.definition['tree']
    assert tree['parents'] == [-1, 0]
    np.testing.assert_array_equal(tree['parent_connector_m'][1], [.01, .2, -.03])
    np.testing.assert_array_equal(tree['child_connector_m'][1], [.02, -.08, .04])
    assert data.orientations_wxyz[0, 1, 0] == .9999999  # No hidden normalization.
    np.testing.assert_array_equal(data.indices, [7, 8])
    np.testing.assert_array_equal(data.times_ms, [58.333, 66.667])
    assert data.timecodes == ['native-code', None]
    assert data.definition['segments'][1]['points']['jNeck']['source_tokens'] == ['0.02', '-0.08', '0.04']
    assert 'jointAngle' in data.available_fields


@pytest.mark.parametrize('old,new', [
    ('version="4"', 'version="3"'),
    ('<connector2>Head/jNeck', '<connector2>Head/jAbsent'),
    ('index="8"', 'index="9"'),
    ('time="66.667"', 'time="58.333"'),
    ('0.9999999 0 0 0', '0 0 0 0'),
    ('0.9999999 0 0 0', 'nan 0 0 0'),
    ('<position>0 0 0 -0.01 0.28 -0.07</position>', '<position>0 0</position>'),
])
def test_original_inconsistency_is_not_repaired(old, new):
    with pytest.raises(ValueError):
        parse(fixture().replace(old, new))


def test_header_inspection_cannot_claim_full_motion_validation():
    d = parse(fixture().replace('index="8"', 'index="9"'), header_only=True)
    assert d['poses']['identity']['position_m'][1] == [-.01, .28, -.07]
    assert 'payload not fully consumed' in d['inspection_scope']
