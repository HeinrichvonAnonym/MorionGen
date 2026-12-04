"""K5 actor-prior contract, fixed-model interface and synthetic recovery tests."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
opensim = pytest.importorskip("opensim")
import biomech  # noqa: E402
from motiogen.evalkit.k.actor_prior import contract as contracts  # noqa: E402
from motiogen.evalkit.k.actor_prior import receipt as receipts  # noqa: E402
from motiogen.evalkit.k.actor_prior.model import body_digest, solve_model  # noqa: E402

DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
INPUTS = DATA / "outputs/degradation_20261117/source_v4/inputs"
FROZEN = DATA / "outputs/evalkit_k4_20261117/closure_budget_v3_checkout"
BASE_CONTRACT = ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json"
POOL = ROOT / "config/evalkit_actor_prior_v1/k5_pool.json"
needs_data = pytest.mark.skipif(not (INPUTS / "000/ardy/candidate").exists(), reason="development inputs unavailable")


def load_motion(window, method):
    from motiogen.evalkit.k.motion import load
    from motiogen.evalkit.k.config import ROOT as KROOT
    folder = INPUTS / window / method / "candidate"
    return load(folder / "factorial/reference.npz" if method == "primal" else folder, method,
                config=KROOT / "config/evalkit_k4_20261117/input.json")


@pytest.fixture(scope="module")
def actor(tmp_path_factory):
    from motiogen.evalkit.k.actor_prior.declared import build_declared, format_mapping
    folder = tmp_path_factory.mktemp("actor")
    motion = load_motion("000", "ardy")
    build = build_declared(motion, BASE_CONTRACT, folder / "actor.osim", 75.0)
    mappings = {"ardy": format_mapping(folder / "actor.osim", motion),
                "motionlcm": {"source": "positions_only", "source_sha256": None, "markers": {}}}
    receipts.create(folder / "actor_prior.json", actor_id="synthetic/000", dataset="test", condition="declared_body",
                    model=folder / "actor.osim", contract_path=BASE_CONTRACT, mappings=mappings,
                    provenance={"rig": "window 000 ardy"}, build=build)
    return folder


def test_contract_detects_domain_expansion_unlock_and_trajectory_violations(tmp_path):
    contract = contracts.load(BASE_CONTRACT)
    assert contracts.verify_model(biomech.MODEL, contract) != []  # base asset root ranges are not world-free
    model = opensim.Model(str(biomech.MODEL))
    contracts.apply(model, contract)
    model.initSystem()
    model.printToXML(str(tmp_path / "ok.osim"))
    assert contracts.verify_model(tmp_path / "ok.osim", contract) == []
    knee = model.updCoordinateSet().get("knee_angle_r")
    knee.setRangeMax(math.radians(180))
    model.updCoordinateSet().get("subtalar_angle_l").setDefaultLocked(False)
    model.printToXML(str(tmp_path / "bad.osim"))
    items = {(i["item"], i.get("coordinate")) for i in contracts.verify_model(tmp_path / "bad.osim", contract)}
    assert ("range", "knee_angle_r") in items and ("locked", "subtalar_angle_l") in items
    labels = list(contract["coordinates"])
    values = np.zeros((4, len(labels)))
    values[:, labels.index("pelvis_ty")] = 0.9
    assert contracts.check_trajectory(labels, values, contract)["satisfied"]
    values[2, labels.index("subtalar_angle_r")] = 3.0
    values[1, labels.index("knee_angle_l")] = 150.0
    report = contracts.check_trajectory(labels, values, contract)
    assert not report["satisfied"]
    assert report["locked_moved"]["subtalar_angle_r"]["frames"] == 1
    assert report["out_of_range"]["knee_angle_l"]["above"] == 1


def test_coupling_extension_is_detected_as_joint_structure_change(tmp_path):
    from motiogen.evalkit.k.coupling_extension import apply as extend
    from motiogen.evalkit.k.diagnostic_domain import apply as domain
    contract = contracts.load(BASE_CONTRACT)
    model = opensim.Model(str(biomech.MODEL))
    contracts.apply(model, contract)
    model.initSystem()
    path = tmp_path / "model.osim"
    model.printToXML(str(path))
    domain(path, {"base": "release_subtalar_original_range", "scope": "independent_kinematic",
                  "coordinate_ranges_deg": {"knee_angle_r": [0, 180], "knee_angle_l": [0, 180]}})
    extend(path, {"version": "knee_auxiliary_hermite_v2", "boundary_deg": 140.0, "end_deg": 180.0, "grid_deg": 0.1})
    items = {(i["item"], i.get("joint", i.get("coordinate"))) for i in contracts.verify_model(path, contract)}
    assert ("joint_structure", "walker_knee_r") in items and ("locked", "subtalar_angle_r") in items


GOLD_FREEZE = ROOT / "config/evalkit_actor_prior_v1/contracts/gold_freeze.json"
GOLD_JOINTS = ("hip_", "knee_angle", "ankle_angle", "subtalar_angle", "mtp_angle", "arm_")


@pytest.mark.skipif(not GOLD_FREEZE.exists(), reason="gold contracts not generated")
def test_gold_contracts_are_frozen_derived_and_change_only_signed_off_joints(tmp_path):
    import hashlib
    freeze = json.loads(GOLD_FREEZE.read_text())["contracts"]
    v1 = json.loads((ROOT / "config/evalkit_actor_prior_v1/contracts/freeze.json").read_text())["contracts"]
    for name, entry in v1.items():
        assert hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest() == entry["file_sha256"]
    for name, base_name in (("rajagopal_gold_v1", "rajagopal_base"), ("han_gold_v1", "han_native")):
        gold = contracts.load(ROOT / f"config/evalkit_actor_prior_v1/contracts/{name}.json")
        base = contracts.load(ROOT / f"config/evalkit_actor_prior_v1/contracts/{base_name}.json")
        assert gold["contract_sha256"] == freeze[name]["contract_sha256"]
        assert gold["provenance"]["derived_from"]["contract_sha256"] == base["contract_sha256"]
        rom = gold["rom"]
        npz = Path(rom["npz"])
        if not npz.exists():
            pytest.skip("rom npz unavailable")
        assert hashlib.sha256(npz.read_bytes()).hexdigest() == rom["npz_sha256"]
        arrays = np.load(npz)
        for feature, entry in rom["features"].items():
            if "sdf" in entry:
                sdf, axis = arrays[entry["sdf"]], arrays[entry["axis"]]
                assert sdf.shape == (len(axis),) * 3 and (sdf > 0).any() and (sdf < 0).any()
                for coordinate, box in zip(entry["drivers"], entry["box_deg"]):
                    assert gold["coordinates"][coordinate]["range_deg"] == box
        assert gold["joint_structure"] == base["joint_structure"] and gold["couplers"] == base["couplers"]
        for coordinate, record in gold["coordinates"].items():
            if record["range"] != base["coordinates"][coordinate]["range"] or record["locked"] != base["coordinates"][coordinate]["locked"]:
                assert coordinate.startswith(GOLD_JOINTS), coordinate
                assert record["flag"]["class"].startswith("rom_gold_")
        for side in "rl":
            assert not gold["coordinates"][f"subtalar_angle_{side}"]["locked"]
            assert not gold["coordinates"][f"mtp_angle_{side}"]["locked"]
            assert gold["coordinates"][f"mtp_angle_{side}"]["range_deg"] == [-70.0, 45.0]
            assert gold["coordinates"][f"subtalar_angle_{side}"]["range_deg"] == [-15.0, 35.0]
            assert gold["coordinates"][f"ankle_angle_{side}"]["range_deg"] == [-50.0, 50.0]
    gold = contracts.load(ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json")
    model = opensim.Model(str(biomech.MODEL))
    contracts.apply(model, gold)
    model.initSystem()
    model.printToXML(str(tmp_path / "gold.osim"))
    assert contracts.verify_model(tmp_path / "gold.osim", gold) == []
    assert contracts.verify_model(tmp_path / "gold.osim", contracts.load(BASE_CONTRACT)) != []


GOLD_CONTRACT = ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_gold_v1.json"
JOINT_POINTS = {"hip": "hip", "knee": "walker_knee", "ankle": "ankle", "shoulder": "acromial", "elbow": "elbow", "wrist": "radius_hand"}


@pytest.fixture(scope="module")
def gold_rig(tmp_path_factory):
    from motiogen.evalkit.rom.constraint import RomConstraint
    contract = contracts.load(GOLD_CONTRACT)
    if not Path(contract["rom"]["npz"]).exists():
        pytest.skip("rom npz unavailable")
    path = tmp_path_factory.mktemp("gold") / "gold.osim"
    model = opensim.Model(str(biomech.MODEL))
    contracts.apply(model, contract)
    model.initSystem()
    model.printToXML(str(path))
    return path, contract, RomConstraint(contract["rom"])


def gold_poses(rom, n, rng, depth):
    """Coordinates (deg) with every ball feature's drivers drawn where the set distance is > depth
    (depth > 0) or one feature's drivers where it is < depth (depth < 0); hinges flexed 90."""
    labels = list(contracts.load(GOLD_CONTRACT)["coordinates"])
    q = np.zeros((n, len(labels)))
    q[:, labels.index("pelvis_ty")] = 0.9
    for name in ("elbow_flex_r", "elbow_flex_l", "knee_angle_r", "knee_angle_l"):
        q[:, labels.index(name)] = 90.
    for c in ("lumbar_extension", "lumbar_bending", "lumbar_rotation"):
        q[:, labels.index(c)] = rng.uniform(-30, 30, n)
    names = list(rom.features) if depth > 0 else [rng.choice(list(rom.features))]
    for name in names:
        e = rom.features[name]
        box = np.array(e["box_deg"])
        found = []
        for _ in range(50):
            trial = rng.uniform(box[:, 0], box[:, 1], (4000, 3))
            d, _ = rom.distance(name, trial)
            found.extend(trial[d > depth] if depth > 0 else trial[d < depth])
            if len(found) >= n:
                break
        assert len(found) >= n, f"{name}: no poses at depth {depth}"
        for k, driver in enumerate(e["drivers"]):
            q[:, labels.index(driver)] = np.array(found[:n])[:, k]
    return labels, q, names


def test_rom_gate_accepts_deep_inside_and_rejects_set_exits_inside_the_box(gold_rig):
    from motiogen.evalkit.k.actor_prior.fitting import gate
    from motiogen.evalkit.k.actor_prior.model import body_digest
    path, contract, rom = gold_rig
    rng = np.random.default_rng(5)
    identity = {"contract_sha256": contract["contract_sha256"], "body_digest": body_digest(path)}
    labels, q, _ = gold_poses(rom, 20, rng, 5.)
    good = gate(path, labels, q, identity, GOLD_CONTRACT)
    assert good["passed"] and good["rom_sets_satisfied"] and good["trajectory_contract_satisfied"]
    labels, q, names = gold_poses(rom, 20, rng, -4.)
    bad = gate(path, labels, q, identity, GOLD_CONTRACT)
    assert bad["trajectory_contract_satisfied"] and not bad["rom_sets_satisfied"] and not bad["passed"]
    assert bad["rom_sets"]["features"][names[0]]["frames_outside"] >= 18
    base = gate(path, labels, q, identity | {"contract_sha256": contracts.load(BASE_CONTRACT)["contract_sha256"]}, BASE_CONTRACT)
    assert base["rom_sets"] is None and base["rom_sets_satisfied"]


def test_input_witness_is_a_lower_bound_of_the_exact_excess(gold_rig):
    from motiogen.evalkit.rom.gold import Rig
    path, contract, rom = gold_rig
    rng = np.random.default_rng(6)
    labels, inside_q, _ = gold_poses(rom, 15, rng, 5.)
    _, outside_q, _ = gold_poses(rom, 15, rng, -4.)
    q = np.vstack([inside_q, outside_q])
    rig = Rig(path, rom.spec)
    names = [f"{side}_{p}" for side in ("left", "right") for p in JOINT_POINTS]
    positions = np.zeros((len(q), len(names), 3))
    for i, row in enumerate(q):
        rig.neutral()
        for label, value in zip(labels, row):
            c = rig.coords.get(label)
            c.setValue(rig.state, np.radians(value) if c.getMotionType() == 1 else value, False)
        rig.realize()
        for j, n in enumerate(names):
            side, point = n.split("_", 1)
            positions[i, j] = rig.centre(f"{JOINT_POINTS[point]}_{side[0]}")
    frames = rom.witness_frames(path, contract, positions, names)
    assert set(frames) == set(rom.features)
    values = rom.feature_values(path, labels, q)
    for name, (theta, phi, psi) in values.items():
        swing, twist = rom.balls[rom.features[name]["feature"]].excess(theta, phi, psi)
        exact = np.maximum(swing, np.maximum(np.nan_to_num(twist) - rom.tolerance, 0))
        best, record = frames[name]
        assert record["tilt_deg"][0] < 0 < record["tilt_deg"][1]
        np.testing.assert_array_less(best, exact + 1e-6)
    summary = rom.input_witness(path, contract, positions, names)
    assert all(w["frames"] == len(q) for w in summary.values())


@needs_data
def test_solve_model_keeps_actor_body_and_rejects_foreign_markers(actor, tmp_path):
    receipt, contract = receipts.load(actor / "actor_prior.json")
    built = solve_model(receipt["model"]["path"], tmp_path / "solve.osim", receipt["mappings"]["ardy"]["markers"])
    assert built["body_digest"] == receipt["model"]["body_digest"] == body_digest(actor / "actor.osim")
    assert set(built["registered_axial_markers"]) <= set(biomech.AXIAL)
    assert contracts.verify_model(tmp_path / "solve.osim", contract) == []
    with pytest.raises(ValueError):
        solve_model(receipt["model"]["path"], tmp_path / "bad.osim", {"chest_c": {"body": "pelvis", "location": [0, 0, 0]}})


@needs_data
def test_receipt_detects_model_tampering(actor, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(actor, copy)
    data = json.loads((copy / "actor_prior.json").read_text())
    data["model"]["path"] = str(copy / "actor.osim")
    data["actor_prior_sha256"] = receipts.digest(data)
    (copy / "actor_prior.json").write_text(json.dumps(data))
    receipts.load(copy / "actor_prior.json")
    model = opensim.Model(str(copy / "actor.osim"))
    model.updCoordinateSet().get("knee_angle_r").setRangeMax(math.radians(170))
    model.printToXML(str(copy / "actor.osim"))
    with pytest.raises(ValueError, match="Actor model file changed"):
        receipts.load(copy / "actor_prior.json")


@needs_data
def test_fixed_model_rejects_per_clip_model_settings(actor, tmp_path):
    from motiogen.evalkit.k.actor_prior.fitting import fit_motion
    pool = json.loads(POOL.read_text())
    config = dict(pool["candidates"]["pelvis_continuity"], method="motionlcm",
                  kinematic_domain={"base": "release_subtalar_original_range", "coordinate_ranges_deg": {}})
    with pytest.raises(ValueError, match="forbids per-clip model settings"):
        fit_motion(INPUTS / "000/motionlcm/candidate", tmp_path / "fit", 75.0, 0.0, config,
                   actor_prior=actor / "actor_prior.json")


def synthetic_positions(model_path, labels, q):
    """Joint-centre positions of the HumanML 22-node layout from known coordinates (OpenSim ground)."""
    from motiogen.evalkit.k.k4_fitting import model_fk
    from motiogen.evalkit.k.constraints import couplers, synchronize
    points, names = model_fk(model_path, labels, q, direct_couplers=True)
    model = opensim.Model(str(model_path))
    state = model.initSystem()
    bindings = couplers(model, state)
    torso, pelvis = [], []
    for row in q:
        biomech._set(model, state, labels, row)
        synchronize(state, bindings)
        model.realizePosition(state)
        frames = []
        for body in ("torso", "pelvis"):
            t = model.getBodySet().get(body).getTransformInGround(state)
            frames.append((np.array([t.p().get(i) for i in range(3)]),
                           np.array([[t.R().get(i, j) for j in range(3)] for i in range(3)])))
        torso.append(frames[0])
        pelvis.append(frames[1])
    local = {"spine1": [0, .10, 0], "spine2": [0, .22, 0], "spine3": [0, .34, 0], "neck": [0, .46, 0],
             "head": [0, .60, 0], "left_collar": [0, .42, -.06], "right_collar": [0, .42, .06]}
    out = {name: points[:, i] for i, name in enumerate(names)}
    out["pelvis"] = np.array([p for p, _ in pelvis])
    for name, offset in local.items():
        out[name] = np.array([p + r @ np.array(offset) for p, r in torso])
    from motiogen.evalkit.k.motion import HUMANML_NAMES
    return np.stack([out[n] for n in HUMANML_NAMES], 1), list(HUMANML_NAMES)


@needs_data
def test_synthetic_recovery_on_fixed_actor_model(actor, tmp_path):
    from motiogen.evalkit.k.actor_prior.fitting import fit_motion
    receipt, contract = receipts.load(actor / "actor_prior.json")
    labels = list(contract["coordinates"])
    frames = 40
    t = np.arange(frames) / 20.0
    q = np.zeros((frames, len(labels)))
    wave = np.sin(2 * np.pi * t / t[-1])
    setv = lambda name, value: q.__setitem__((slice(None), labels.index(name)), value)
    setv("pelvis_ty", 0.95)
    setv("pelvis_tx", 0.2 * t)
    setv("pelvis_rotation", 20 + 10 * wave)
    setv("hip_flexion_r", 30 + 20 * wave)
    setv("hip_flexion_l", 10 - 15 * wave)
    setv("knee_angle_r", 40 + 25 * wave)
    setv("knee_angle_l", 20 + 10 * wave)
    setv("knee_angle_r_beta", 40 + 25 * wave)
    setv("knee_angle_l_beta", 20 + 10 * wave)
    setv("ankle_angle_r", 5 * wave)
    setv("arm_flex_r", 30 + 20 * wave)
    setv("arm_add_l", -30 + 10 * wave)
    setv("elbow_flex_r", 60 + 30 * wave)
    setv("elbow_flex_l", 40)
    setv("lumbar_extension", -10 * wave)
    assert contracts.check_trajectory(labels, q, contract)["satisfied"]
    positions, names = synthetic_positions(receipt["model"]["path"], labels, q)
    from motiogen.evalkit.k.motion import Y_TO_Z  # noqa: F401  (documents the axis convention)
    rotation = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])
    folder = tmp_path / "input"
    folder.mkdir()
    np.savez_compressed(folder / "motion.npz", joints=positions @ rotation, joint_names=np.array(names), fps=20.0,
                        times=t, metadata_json=json.dumps({"baseline": "motionlcm", "units": "m", "axes": "right-handed Z-up"}))
    (folder / "k_provenance.json").write_text(json.dumps({"origin": "synthetic_fixed_actor_fk", "prior_joints": [],
                                                          "shape": "observed_positions"}))
    pool = json.loads(POOL.read_text())
    config = dict(pool["candidates"]["pelvis_continuity"], method="motionlcm")
    result = fit_motion(folder, tmp_path / "fit", 75.0, 0.0, config, actor_prior=actor / "actor_prior.json")
    gate = result["receipt"]["actor_prior_gate"]
    assert gate["passed"] and gate["model_invariant"]
    assert body_digest(tmp_path / "fit/model.osim") == receipt["model"]["body_digest"]
    from motiogen.evalkit.k.k4_fitting import model_fk
    fitted, fitted_names = model_fk(tmp_path / "fit/model.osim", list(result["labels"]), result["coords"], direct_couplers=True)
    truth, truth_names = model_fk(receipt["model"]["path"], labels, q, direct_couplers=True)
    assert fitted_names == truth_names
    index = [int(round(x)) for x in (result["times"] - result["times"][0]) * 20.0]
    native = [i for i, x in enumerate((result["times"] - result["times"][0]) * 20.0) if abs(x - round(x)) < 1e-6]
    error = np.linalg.norm(fitted[native] - truth[[index[i] for i in native]], axis=-1)
    # Bounds are engineering conventions (not derived): 1 cm body FK, 3 deg on well-observed coordinates.
    metrics = {"body_fk_max_m": float(error.max()), "body_fk_mean_m": float(error.mean())}
    for name in ("knee_angle_r", "knee_angle_l", "hip_flexion_r", "hip_flexion_l", "elbow_flex_r"):
        j, k = list(result["labels"]).index(name), labels.index(name)
        metrics[name + "_max_abs_deg"] = float(np.abs(result["coords"][native, j] - q[[index[i] for i in native], k]).max())
    evidence = ROOT / "develop_logs/test_runs/20261122_actor_prior/s2/synthetic_recovery.json"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps({"metrics": metrics, "gate": {k: gate[k] for k in ("passed", "model_invariant",
                        "model_contract_satisfied", "trajectory_contract_satisfied")},
                        "frames": frames, "candidate": "pelvis_continuity"}, indent=1) + "\n")
    assert error.max() < 0.01, error.max()
    assert max(v for k, v in metrics.items() if k.endswith("_deg")) < 3.0, metrics


@needs_data
def test_refactored_declared_build_is_byte_identical_to_frozen(tmp_path):
    if not FROZEN.exists():
        pytest.skip("frozen checkout unavailable")
    script = """
import sys,json,hashlib
from pathlib import Path
code=Path(sys.argv[1]);sys.path[:0]=[str(code/'utils'),str(code/'utils/motiogen')]
import opensim as osim;osim.Logger.setLevelString('error')
from motiogen.evalkit.k.motion import load
from motiogen.evalkit.k.fixed_geometry import build
m=load(sys.argv[2],'ardy',config=code/'config/evalkit_k4_20261117/input.json')
build(m,Path(sys.argv[3]),75.,True,'owned_joint_frame','declared_rig','observed_rigid_median','model_prior','declared_rig')
print(hashlib.sha256(Path(sys.argv[3]).read_bytes()).hexdigest())
"""
    hashes = []
    for code, name in ((FROZEN, "frozen.osim"), (ROOT, "worktree.osim")):
        out = subprocess.run([sys.executable, "-c", script, str(code), str(INPUTS / "000/ardy/candidate"), str(tmp_path / name)],
                             capture_output=True, text=True, check=True)
        hashes.append(out.stdout.strip().splitlines()[-1])
    assert hashes[0] == hashes[1]
