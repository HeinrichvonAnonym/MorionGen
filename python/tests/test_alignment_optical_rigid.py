import numpy as np
from scipy.spatial.transform import Rotation
from motiogen.evalkit.alignment.optical_rigid import shared_shape,support_placement,complementary_reference
from motiogen.evalkit.alignment.marker_clusters import direct_frames


def test_shared_calibration_uses_all_actions_but_validation_withholds_target():
    rng=np.random.default_rng(28);local=np.array([[0,0,0],[.2,0,0],[0,.15,0],[.18,.14,.025]])
    records=[]
    for i in range(2):
        r=Rotation.random(80,random_state=rng).as_matrix()
        p=np.einsum('tij,mj->tmi',r,local)+rng.uniform(-1,1,(80,1,3))
        records.append(p)
    template,evidence=shared_shape(records,local,[0,1,2]);np.testing.assert_allclose(template,local,atol=1e-14)
    assert not evidence['validation_used'] and not evidence['residual_based_sample_mask']
    original=support_placement(records[0],template,[0,1,2]);changed=records[0].copy();changed[:,3]+=[.1,-.2,.3]
    np.testing.assert_array_equal(support_placement(changed,template,[0,1,2]),original)
    assert np.max(np.linalg.norm(np.einsum('tij,j->ti',original[:,:3,:3],template[3])+original[:,:3,3]-changed[:,3],axis=-1))>.3


def test_reference_conditioning_comes_from_frozen_shape_not_motion_error():
    local=np.array([[0,0,0],[.2,0,0],[0,.2,0],[.1,.1,0]])
    ref=complementary_reference(local,[0,1,2],3)
    # Replacing the origin produces the collinear diagonal; never use it as
    # the independent full-frame reference merely because it is a named triad.
    assert ref['selected_replace_index']!=0
    assert not ref['validation_points_removed']
