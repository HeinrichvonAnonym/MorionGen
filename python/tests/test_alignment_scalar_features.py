import numpy as np
import pytest

from motiogen.evalkit.alignment.scalar_features import sagittal_flexion


def test_signed_knee_extension_and_unobservable_projection():
    q=np.radians([-10.,0.,20.,120.])
    proximal=np.tile([0.,-1.,0.],(4,1));distal=np.stack([-np.sin(q),-np.cos(q),np.zeros(4)],axis=-1)
    angle,valid=sagittal_flexion(proximal,distal)
    np.testing.assert_allclose(angle,q,atol=1e-15);assert valid.all()
    # Geometry scale and side reflection cannot alter this angle.
    actual,_=sagittal_flexion(proximal*3,distal*7*np.array([1,1,-1]))
    np.testing.assert_allclose(actual,q,atol=1e-15)
    angle,valid=sagittal_flexion([[0,0,1],[0,-1,0]],[[1,0,0],[np.nan,0,0]])
    assert not valid.any() and np.isnan(angle).all()
    with pytest.raises(ValueError):sagittal_flexion([0,1],[1,0])


def test_approved_source_knee_formula_uses_same_signed_semantics():
    import json
    from pathlib import Path
    from motiogen.model_resources import model_path
    from motiogen.evalkit.rom.source_scalar import SourceKnee
    from motiogen.evalkit.alignment.artifacts import asset
    root=Path(__file__).resolve().parents[2]
    gold=json.loads((root/'config/evalkit_rom_v1/gold.json').read_text())['models']['rajagopal2023']
    path=model_path(gold['registry']);assert asset(path)['sha256']==gold['sha256']
    for side in ('r','l'):
        source=SourceKnee(path,gold,side);q=np.linspace(-.15,2.4,65)
        a,b,c=source.centres(q);angle,valid=sagittal_flexion(b-a,c-b)
        assert valid.all();np.testing.assert_allclose(angle,source.angle(q),atol=1e-15)
