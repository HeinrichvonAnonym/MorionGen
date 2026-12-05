import json
from pathlib import Path
import numpy as np
import pytest
from kineload.io import asset, write_json
from kineload.backends.inputs import decode
from kineload.evaluation import SMOKE_IDS, SMOKE_MANIFEST, SMOKE_PIN, manifest


@pytest.fixture(autouse=True)
def repository_code(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    for path in (root/"utils",root/"python/scripts"):
        monkeypatch.syspath_prepend(str(path))


def rig(tmp, method):
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22
    return write_json(tmp / "input_rig.json",dict(version="source-rest-rig-3",adapter=method,units="m",
        axes="right-handed Y-up",names=HUMANML,parents=PARENTS22,observed_nodes=[True]*22,
        neutral_joints=np.arange(66).reshape(22,3),segment_frame_basis=np.tile(np.eye(3),(22,1,1)),
        decoded_native_right_basis=np.eye(3),canonical_basis=[[0,0,1],[0,1,0],[-1,0,0]]))


def test_missing_rot6_rig(tmp_path):
    p=tmp_path/"motion.npz"
    np.savez(p,fps=30.)
    with pytest.raises(ValueError,match="exactly one declared input_rig.json"):
        decode(dict(source_format="rot6",source_path=str(p),extensions=dict(input=dict(adapter="ardy",files=[asset(p)]))))


def test_primal_clock_retains_declared_basis(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    p=tmp_path/"ground0.npz"
    np.savez(p,pose=np.zeros((1,4,69)),joints=np.zeros((1,4,55,3)))
    clock=tmp_path/"ground0_canonical.npz"
    np.savez(clock,fps=20.)
    refs=[asset(p),asset(clock),rig(tmp_path,"primal")]
    record=decode(dict(source_format="rot6",source_path=str(p),has_head_rotation=True,
        extensions=dict(paired_primal_clock=True,input=dict(adapter="primal",files=refs))))
    np.testing.assert_allclose(record["time"],np.arange(4)/20)
    np.testing.assert_equal(record["frames"][0,1,:3,:3],json.loads(Path(refs[-1]["path"]).read_text())["canonical_basis"])


def test_closd_order_and_chois_wrist_alias(tmp_path):
    from kineload.backends.inputs import rotation_rig
    from motiogen.evalkit.alignment.s7_formats import HUMANML, public_names
    p=tmp_path/"native_physics.npz"
    np.savez(p,body_names=HUMANML[::-1])
    with pytest.raises(ValueError,match="order mismatch"):
        rotation_rig("closd",[asset(p),rig(tmp_path,"closd")])
    names=HUMANML[:-2]+["left_wrist_body","right_wrist_body","left_wrist","right_wrist"]
    assert public_names(names)[20:]==["left_wrist","right_wrist","left_hand_point","right_hand_point"]


@pytest.mark.parametrize("fault", ["digest", "repeated", "left_handed", "units", "mask", "tree"])
def test_reject_invalid_rig_before_decode(tmp_path, fault):
    from kineload.backends.inputs import rotation_rig
    item = rig(tmp_path,"primal")
    refs = [item]
    if fault=="digest":
        refs=[dict(item,sha256="0"*64)]
    elif fault=="repeated":
        refs=refs*2
    else:
        path=Path(item["path"])
        doc=json.loads(path.read_text())
        if fault=="left_handed":
            doc["canonical_basis"][0]=[-x for x in doc["canonical_basis"][0]]
        elif fault=="units":
            doc["units"]="cm"
        elif fault=="mask":
            doc["observed_nodes"][0]=1
        else:
            doc["parents"][1]=1
        path.write_text(json.dumps(doc))
        refs=[asset(path)]
    with pytest.raises(ValueError):
        rotation_rig("primal",refs)


def test_paired_complete_factorial_and_smoke():
    from six_methods_smoke_metrics import paired
    doc=manifest(str(SMOKE_MANIFEST),SMOKE_PIN.read_text().strip())
    roster=json.load(open(doc["roster"]["path"]))["clips"]
    def valued(r):
        return dict(r,values={"v":float(sum(r["condition_settings"].values())+(r["text_level"]=="consistent"))})
    full=paired([valued(r) for r in roster],roster)
    assert {r["method"] for r in full}=={k.split("_")[0] for k in SMOKE_IDS}
    assert all(r["complete_pairs"]>0 and r["metrics"]["v"]["mean"]==1 for r in full)
    assert all(r["complete_pairs"]==0 for r in paired([valued(r) for r in doc["clips"].values()],roster))


def test_foot_break_and_source_median():
    from six_methods_smoke_metrics import foot_geometry,source_bones
    p=np.zeros((5,2,3,3));p[:,:,:,0]=np.arange(5)[:,None,None]*.01
    r=foot_geometry(dict(eligible=np.ones(5,bool),source_break=np.array([0,0,1,0,0]),
        time=np.arange(5)/250,polygons=p,outside=np.array([1.,0,np.nan,-2.,0.])))
    assert r["outside_pct"]==25 and r["contact_span_slip_mm"]["frames"]==4
    points=np.zeros((3,2,3));points[:,1,0]=[.1,.1,.13]
    b=source_bones(points,["left_elbow","left_wrist"],np.ones((3,2),bool))["left_elbow-left_wrist"]
    assert b["max_drift_mm"]==pytest.approx(30) and b["frames"]==3


def test_head_target_position_residual_preserves_masks():
    from kineload.backends.static_positions import PositionReadouts
    from types import SimpleNamespace
    R=np.eye(3)[None,None]
    class FK:
        def canonical(self,x,segs,jacobian):
            p=np.zeros((1,1,3));p[0,0,0]=x[0,0]
            w=np.zeros((1,1,1,3));j=w.copy();j[0,0,0,0]=1.
            return (R,p,w,j) if jacobian else (R,p)
    class Base:
        fk=FK()
        freeze={}
        p=SimpleNamespace(fk=fk,segments={"Thorax":{}},head=np.array([.1,0,0]),neck=np.array([0,.1,0]))
        def residual(self,x,record,jacobian):
            e=np.zeros((1,180))
            return (e,np.zeros((1,180,1))) if jacobian else e
    r=dict(frames=np.tile(np.eye(4),(1,15,1,1)),position_valid=np.ones((1,15),bool),rotation_valid=np.zeros((1,15),bool))
    r["frames"][0,2,:3,3]=[.3,.1,0]
    adapter=PositionReadouts(Base());x=np.zeros((1,1));e,j=adapter.residual(x,r,True)
    assert e[0,6]==pytest.approx(.2) and j[0,6,0]==pytest.approx(-1)
    assert not r["rotation_valid"].any() and r["position_valid"].all()


def test_paired_difference_does_not_include_unpaired_clip_or_weight_duration():
    from six_methods_smoke_metrics import paired
    rows=[]
    for seed,condition,rms,frames in [(1,0,5.,50),(1,1,6.,1000),(2,0,7.,8),(2,1,10.,9),(3,1,1e5,100)]:
        rows.append(dict(method="dart",task=1,seed=seed,condition_settings={"goal_update":condition},
                         frames=frames,values={"rms":rms}))
    result,=paired(rows,rows)
    assert result["complete_pairs"]==2
    assert result["metrics"]["rms"]["finite_pairs"]==2
    assert result["metrics"]["rms"]["mean"]==pytest.approx(2.)


def test_constant_and_variable_rotation_on_observed_clock():
    from six_methods_smoke_metrics import compare_frames
    from scipy.spatial.transform import Rotation
    n=4
    source=np.tile(np.eye(4),(n,15,1,1))
    target=source.copy()
    target[:,0,:3,:3]=Rotation.from_euler("y",[[28.], [32.], [170.], [179.]],degrees=True).as_matrix()
    mask=np.zeros((n,15),bool)
    mask[:3,0]=True
    obs=dict(time=np.arange(n),frames=source,rotation_valid=mask,position_valid=np.ones_like(mask))
    k=dict(time=obs["time"],observed=np.ones(n,bool),solver_status=np.array([1,1,0,1]),target_transforms=target)
    rot,_=compare_frames(obs,k)
    assert rot["Pelvis"]["frames"]==2 and rot["Thorax"]["frames"]==0
    assert rot["Pelvis"]["const_deg"]==pytest.approx(30.)
    assert rot["Pelvis"]["residual_rms_deg"]==pytest.approx(2.)
    k["time"]=obs["time"]+.01
    with pytest.raises(ValueError,match="clocks"):
        compare_frames(obs,k)


@pytest.mark.parametrize("invalid", ["position", "rotation", "clock"])
def test_validate_every_observed_native_channel(tmp_path, invalid):
    from kineload.backends.inputs import validate_stream
    from motiogen.evalkit.alignment.s7_formats import HUMANML
    points = np.zeros((3, 22, 3))
    rotations = np.tile(np.eye(3), (3, 22, 1, 1))
    times = np.arange(3) / 30
    if invalid == "position":
        points[1, 3, 2] = np.inf
    elif invalid == "rotation":
        rotations[2, 12, 0, 1] = np.nan
    else:
        times[2] = times[1]
    motion = tmp_path / "motion.npz"
    pose = tmp_path / "smplx_params.npz"
    np.savez(motion, joints=points, joint_names=HUMANML, fps=30, times=times)
    np.savez(pose, global_orient=rotations[:, 0], body_pose=rotations[:, 1:])
    with pytest.raises(ValueError, match="nonfinite native|native motion clock"):
        validate_stream("dart", [asset(motion), asset(pose)])


def test_full_v2_keeps_parent_roster_and_reviewed_clip_contracts():
    from collections import Counter
    from kineload.evaluation import (
        FULL_BATCHES, FULL_COUNTS, FULL_MANIFEST, FULL_OUT, FULL_PIN,
        MANIFEST, PIN, configuration, inputs_for,
    )
    from kineload.io import sha256
    full = manifest(str(FULL_MANIFEST), FULL_PIN.read_text().strip())
    prior = manifest(str(MANIFEST), PIN.read_text().strip())
    smoke = manifest(str(SMOKE_MANIFEST), SMOKE_PIN.read_text().strip())
    assert full["output_root"] == str(FULL_OUT)
    assert full["batches"] == FULL_BATCHES
    assert full["shared"] == smoke["shared"]
    assert full["ergo_rules"] == smoke["ergo_rules"]
    assert full["roster"] == prior["roster"]
    assert set(full["clips"]) == set(prior["clips"])
    assert Counter(c["method"] for c in full["clips"].values()) == FULL_COUNTS
    registry = full["static_registry"]
    assert sha256(registry["path"]) == registry["sha256"]
    bindings = json.loads(Path(registry["path"]).read_text())["bindings"]
    for key, clip in full["clips"].items():
        assert clip["static_identity"] == bindings[key]["identity"]
        assert clip["original_files"] == prior["clips"][key]["files"]
        assert tuple(clip[k] for k in ("condition_settings","paraphrase","variant","text_level")) == tuple(
            bindings[key][k] for k in ("condition_settings","paraphrase","variant","text_level"))
        if key in SMOKE_IDS:
            assert clip == smoke["clips"][key]
        token = dict(manifest=str(FULL_MANIFEST), sha256=FULL_PIN.read_text().strip(), id=key, attempt="001")
        cfg = configuration(full, token)
        assert set(cfg["runtime"]["read_paths"]) == {r["path"] for r in inputs_for(full, clip)}
        assert {m["module_id"] for m in cfg["modules"]} == {
            "m1_lower80_v1","m2_lumbar324_v1","m3_cervical72_v1","ergo_rula_reba_v1"}


def test_serial_batches_require_every_prior_checkpoint(tmp_path, monkeypatch):
    import run_six_methods as runner
    from kineload.evaluation import FULL_MANIFEST, FULL_PIN
    doc = manifest(str(FULL_MANIFEST), FULL_PIN.read_text().strip())
    completed = set()
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "has_receipt", lambda clip, digest: clip in completed)
    monkeypatch.setattr(runner, "one", lambda clip, parent, digest: completed.add(clip))
    (tmp_path / "memory.peak").write_text("0")
    with pytest.raises(RuntimeError, match="earlier batch incomplete"):
        runner.batch(2, "synthetic", doc, tmp_path, {})
    for number, count in enumerate((136, 160, 224, 320), start=1):
        before = len(completed)
        runner.batch(number, "synthetic", doc, tmp_path, {})
        marker = json.loads((tmp_path / f"batch_{number}_complete.json").read_text())
        assert len(completed) - before == marker["clips"] == count
    assert completed == set(doc["clips"])
