import copy
from pathlib import Path
import numpy as np
import pytest

from kineload import security
from kineload.evaluation import MANIFEST, OUT, PIN, configuration, manifest, pair_primal, permit
from kineload.io import asset


def case():
    token = dict(manifest=str(MANIFEST), sha256=PIN.read_text().strip(), id="dart_0001", attempt="001")
    doc = manifest(token["manifest"], token["sha256"])
    return token, OUT/"runs"/token["id"]/"001", configuration(doc,token)


def test_refuses_other_manifest_and_digest():
    with pytest.raises(PermissionError):
        manifest("/other/input", "a"*64)
    with pytest.raises(PermissionError):
        manifest(str(MANIFEST), "a"*64)


def test_exact_inputs_and_output():
    token, out, cfg = case()
    assert cfg["motion"]["source_path"] in permit(token,out,cfg)
    with pytest.raises(PermissionError):
        permit(token,out.parent,cfg)
    bad = copy.deepcopy(cfg)
    bad["runtime"]["read_paths"].append("/private/unregistered.npz")
    with pytest.raises(PermissionError):
        permit(token,out,bad)


def test_dev_and_evaluation_seals(monkeypatch):
    token,out,cfg = case()
    source=cfg["motion"]["source_path"]
    with pytest.raises(security.ForbiddenPath):
        security.checked_path(source)
    monkeypatch.setattr(security,"_EVAL_FILES",frozenset())
    monkeypatch.setattr(security,"_EVAL_RUN",None)
    security.authorize_evaluation(token,out,cfg)
    assert security.checked_path(source)==Path(source)
    for s in ["andy/5124","andy/909","andy/2193","andy/8524","subject4/STSweakLegs1",
              "subject11/squatsAsym1","andy/5319/S2T2","Grouvel","LAAS"]:
        with pytest.raises(security.ForbiddenPath):
            security.checked_path("/forbidden/"+s+"/x")
    with pytest.raises(security.ForbiddenPath):
        security.checked_path(str(Path(source).with_name("other.npz")))


def test_primal_preserves_every_value(tmp_path):
    native=tmp_path/"switch.npz"
    clock=tmp_path/"switch_canonical.npz"
    arrays=dict(joints=np.arange(198,dtype=np.float32).reshape(1,3,22,3),pose=np.arange(207,dtype=np.float32).reshape(1,3,69))
    np.savez(native,**arrays)
    np.savez(clock,fps=np.array(30.))
    out=pair_primal([asset(native),asset(clock)],tmp_path)
    with np.load(out["path"],allow_pickle=False) as z:
        for k,v in arrays.items():
            assert np.max(np.abs(v-z[k]))==0.0
            assert z[k].dtype==v.dtype and z[k].tobytes()==v.tobytes()
        assert z["fps"].item()==30.
