"""Independent original-XML expressions versus prescribed native OpenSim states."""
import numpy as np
import pytest
from motiogen.model_resources import model_path
from motiogen.evalkit.rom.gold import Rig, kinematic_copy
from motiogen.evalkit.rom.source_scalar import SourceKnee, SourceFootPin, interval_verdict
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[2]


@pytest.fixture
def source(tmp_path):
    spec=json.loads((ROOT/'config/evalkit_rom_v1/gold.json').read_text())['models']['rajagopal2023']
    original=model_path(spec['registry'])
    rig=Rig(kinematic_copy(original,tmp_path),spec)
    return spec,original,rig


def test_knee_polynomial_and_nonzero_frames_match_native_centres(source):
    spec,path,rig=source
    for side in ('r','l'):
        formula=SourceKnee(path,spec,side);rig.calibrate_hinge('knee',side)
        coordinate=rig.coords.get(formula.driver);coordinate.setClamped(rig.state,False)
        for q in np.linspace(-.3,2.7,79):
            rig.neutral();rig.set({formula.driver:float(q)})
            expected=np.radians(rig.hinge('knee',side))
            assert abs(float(formula.angle(q))-expected)<2e-14
            r=rig.rotation(formula.joint.parent)
            origin=rig.model.getBodySet().get(formula.joint.parent).getPositionInGround(rig.state)
            origin=np.array([origin.get(i) for i in range(3)])
            for position,label in zip(formula.centres(q),('hip','knee','ankle')):
                np.testing.assert_allclose(position,r.T@(rig.centre(spec['sides'][side][label])-origin),atol=2e-15,rtol=0)
        # The projected anatomical angle is not interchangeable with q.
        assert abs(float(formula.angle(2.4))-2.4)>1e-4


def test_all_six_foot_pins_include_fixed_frames_and_pseudovector_sign(source):
    _,path,rig=source
    for side in ('r','l'):
        for feature in ('ankle','subtalar','mtp'):
            formula=SourceFootPin(path,feature,side);name=formula.joint.coordinate
            coordinate=rig.coords.get(name);coordinate.setLocked(rig.state,False);coordinate.setClamped(rig.state,False)
            assert formula.sign==rig.anatomical_sign(feature,name,side)
            for q in np.linspace(-1.3,1.4,31):
                rig.neutral();rig.set({name:float(q)})
                native=rig.rotation(formula.joint.parent).T@rig.rotation(formula.joint.child)
                np.testing.assert_allclose(formula.joint.relative(q)[:3,:3],native,atol=2e-15,rtol=0)


def test_numerical_ambiguity_does_not_become_limit_rejection():
    bounds=np.radians([-50,50]);eps=1e-12
    a=np.array([bounds[0]-1e-8,bounds[0],0,bounds[1],bounds[1]+1e-8])
    assert interval_verdict(a,bounds,eps).tolist()==['outside','unknown','inside','unknown','outside']
    assert interval_verdict(np.array([bounds[0]-.5e-12]),bounds,eps).tolist()==['unknown']
    with pytest.raises(ValueError):interval_verdict([0],bounds,-1)
