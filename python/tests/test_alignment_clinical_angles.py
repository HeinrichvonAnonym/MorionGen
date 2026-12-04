import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.clinical_angles import infer_polarity


@pytest.mark.parametrize('field,sequence,order',[
    ('jointAngle','ZXY',[2,0,1]),('jointAngleXZY','XZY',[0,2,1])])
def test_clinical_signs_are_identified_without_fitting_rotations(field,sequence,order):
    signs=np.array([[1,1,-1],[-1,1,1],[1,-1,-1]])
    rng=np.random.default_rng(17);records=[]
    for count in (43,107):
        canonical=rng.uniform(-70,70,(count,3,3))
        relative=Rotation.from_euler(sequence,canonical[...,order].reshape(-1,3),degrees=True).as_matrix().reshape(count,3,3,3)
        records.append((relative,canonical*signs,np.full((count,3),1e-5)))
    result,evidence=infer_polarity(records,field)
    np.testing.assert_array_equal(result,signs)
    assert evidence['parameter_origin']=='calibrated_from_two_registered_actions'
    assert not evidence['validation_used']
    assert not evidence['anatomical_sign_meaning_independently_proven']


def test_no_excitation_or_insufficient_independent_precision_does_not_invent_signs():
    r=np.tile(np.eye(3),(20,1,1,1));a=np.zeros((20,1,3));b=np.full((20,1),1e-5)
    with pytest.raises(ValueError):infer_polarity([(r,a,b),(r,a,b)],'jointAngle')
    with pytest.raises(ValueError):infer_polarity([(r,a,b)],'jointAngle')
    a[...,0]=95.
    with pytest.raises(ValueError):infer_polarity([(r,a,b),(r,a,b)],'jointAngle')
