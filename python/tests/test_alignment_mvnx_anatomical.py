import hashlib
import io

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motiogen.evalkit.alignment.mvnx_anatomical import (
    AXES, decimal_array, declared_basis, evaluate_fields, read_joint_fields)


def definition():
    values=['1.000000','0.000000','0.000000','0.000000']*2
    pose={'orientation_tokens':values,'position_tokens':['0.000000']*6}
    return {'segments':[{},{}], 'poses':{'tpose':pose,'tpose-isb':pose},
            'tree':{'names':['Parent','Child']},
            'joints':[{'name':'joint','parent':'Parent/p','child':'Child/c'}]}


def test_declared_body_basis_and_axis_microperturbations_preserve_rotations():
    d=definition();basis,rad=declared_basis(d)
    rotations=Rotation.from_euler('zxy',[[0,0,0],[90,0,0],[0,12,0],[0,0,-23],[145,60,-80]],degrees=True)
    parent=np.tile(np.eye(3),(5,1,1));child=basis[0]@rotations.as_matrix()@basis[1].T
    q=Rotation.from_matrix(np.stack([parent,child],axis=1).reshape(-1,3,3)).as_quat().reshape(5,2,4)[...,[3,0,1,2]]
    fields={}
    for name,(seq,order) in AXES.items():
        values=np.empty((5,1,3));values[:,0,order]=rotations.as_euler(seq,degrees=True)
        fields[name]=values
    checks,masks=evaluate_fields(d,q,fields,basis,rad)
    assert all(not v.any() for v in masks.values())
    wrong={k:v.copy() for k,v in fields.items()};wrong['jointAngle'][2,0,0]+=1.
    assert evaluate_fields(d,q,wrong,basis,rad)[1]['jointAngle_failed'][2,0]
    # Wrong axis, zero position and clock permutation must not share a pass.
    wrong_basis=basis.copy();wrong_basis[1]=wrong_basis[1]@Rotation.from_euler('x',10,degrees=True).as_matrix()
    assert evaluate_fields(d,q,fields,wrong_basis,rad)[1]['jointAngle_failed'].all()
    assert evaluate_fields(d,q[::-1],fields,basis,rad)[1]['jointAngle_failed'].any()


def test_serialization_rule_is_fixed_and_missing_source_channels_fail():
    with pytest.raises(ValueError):decimal_array(b'1.0 0.000000',(2,))
    with pytest.raises(ValueError):decimal_array(b'1.000000 0.000000',(3,))
    d=definition();q=np.array([[[1.,0,0,0],[1.,0,0,0]]])
    tags='<orientation>'+' '.join(['1.000000','0.000000','0.000000','0.000000']*2)+'</orientation>'
    for name in AXES:tags+='<'+name+'>0.000000 0.000000 0.000000</'+name+'>'
    raw=('<mvnx><frame index="0" type="normal">'+tags+'</frame></mvnx>').encode()
    source={'definition':d,'source_sha256':hashlib.sha256(raw).hexdigest(),'source_bytes':len(raw)}
    fields=read_joint_fields(io.BytesIO(raw),source,q,np.array([0]))
    assert set(fields)==set(AXES)
    with pytest.raises(ValueError):read_joint_fields(io.BytesIO(raw),source,q,np.array([1]))
    broken=raw.replace(b'jointAngleXZY',b'absent')
    with pytest.raises(ValueError):read_joint_fields(io.BytesIO(broken),source,q,np.array([0]))
    wrong_q=q.copy();wrong_q[0,1]=[0.,1,0,0]
    with pytest.raises(ValueError):read_joint_fields(io.BytesIO(raw),source,wrong_q,np.array([0]))


def test_clinical_sign_calibration_and_reconstruction_detect_unfitted_holdout_errors():
    from motiogen.evalkit.alignment.clinical_angles import infer_polarity
    from motiogen.evalkit.alignment.mvnx_anatomical import relative_frames_and_bound
    d=definition();basis,rad=declared_basis(d);signs=np.array([[-1,1,-1]])
    rng=np.random.default_rng(12);records=[]
    for count in (51,103,97):
        rotations=Rotation.from_euler('ZXY',rng.uniform(-65,65,(count,3)),degrees=True)
        parent=np.tile(np.eye(3),(count,1,1));child=basis[0]@rotations.as_matrix()@basis[1].T
        q=Rotation.from_matrix(np.stack([parent,child],axis=1).reshape(-1,3,3)).as_quat().reshape(count,2,4)[...,[3,0,1,2]]
        fields={}
        for name,(seq,order) in AXES.items():
            x=np.empty((count,1,3));x[:,0,order]=rotations.as_euler(seq.upper(),degrees=True);fields[name]=x*signs
        records.append((q,fields))
    inputs=[]
    for q,fields in records[:2]:
        relative,bound=relative_frames_and_bound(d,q,basis,rad);inputs.append((relative,fields['jointAngle'],bound))
    frozen,_=infer_polarity(inputs,'jointAngle');np.testing.assert_array_equal(frozen,signs)
    q,fields=records[2];checks,masks=evaluate_fields(d,q,fields,basis,rad,frozen)
    assert all(not v.any() for v in masks.values())
    wrong={k:v*.1 for k,v in fields.items()}
    assert evaluate_fields(d,q,wrong,basis,rad,frozen)[1]['jointAngle_failed'].all()
    assert evaluate_fields(d,q,fields,basis,rad,-frozen)[1]['jointAngle_failed'].all()
