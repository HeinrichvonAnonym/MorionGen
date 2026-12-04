import numpy as np
import pytest
from motiogen.evalkit.alignment.optical_pipeline import canonical_points,quality_marker_names


def test_named_columns_preserve_identity_when_publisher_reorders_records():
    p=np.arange(18.).reshape(2,3,3);names=['head','foot','hand']
    out,columns=canonical_points({'points':p[:,[2,0,1]],'names':['hand','head','foot']},names)
    assert columns==[1,2,0]
    np.testing.assert_array_equal(out,p)
    with pytest.raises(ValueError,match='semantics'):
        canonical_points({'points':p,'names':['head','foot','foot']},names)


def test_body_group_revision_cannot_change_raw_cache_column_identity():
    names=['C7','CLAV','T10','STRN']
    cfg={'marker_order':names,'groups':{'sternum':['CLAV','STRN'],'cervical':['C7'],'thoracic':['T10']}}
    assert quality_marker_names(cfg)==names
    cfg['groups']['sternum'].append('C7')
    with pytest.raises(ValueError,match='exactly one'):quality_marker_names(cfg)
