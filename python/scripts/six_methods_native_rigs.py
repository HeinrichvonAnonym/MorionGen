"""Build source-rest-rig-3 from hash-bound static assets and independently exercise the native SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "outputs/six_methods_v2_setup"
ASSETS = SETUP / "assets"
REG = ROOT / "config/evalkit_osim_alignment_v1/native_assets_v1.json"
PRECISION_M = 1e-5
PRECISION_DEG = 1e-3
CLOS_FILE = "closd/data/robot_cache/smpl_humanoid_0.xml"
CLOS_DIGEST = "5cb2b04e824c79c4381c78f6991f385082ba0c0dae351f29e0c4200539c65092"
Y_TO_Z = np.array([[1., 0, 0], [0, 0, -1], [0, 1, 0]])
SMPL_CHART = np.array([[0., 0, -1], [0, 1, 0], [1, 0, 0]])


def ref(path):
    p = Path(path)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=1, allow_nan=False)
        f.write("\n")


def source_spec(identity):
    registration = json.loads(REG.read_text())
    method = identity.partition("_")[0]
    spec = dict(registration["methods"][method], method=method)
    disk = Path(registration["data_root"])
    spec["repository"] = str(disk / spec["repository"])
    path = disk / spec["asset"]
    if method == "primal":
        path = ASSETS / "primal/SMPLX_NEUTRAL.npz"
    elif method == "closd":
        # closd_native.run pins get_dependencies to closd-official (SMPL present).
        path = Path(spec["repository"]) / CLOS_FILE
        spec["expected_sha256"] = CLOS_DIGEST
    elif method == "chois":
        path = ASSETS / "chois/SMPLX_MALE.npz"
        rows = json.loads((ROOT / "config/evalkit_k_calibration/chois.json").read_text())["windows"]
        matches = [v for v in rows.values() if v["sequence"].split("_")[0] == identity.split("_")[1]]
        signatures = {(v["gender"], tuple(np.ravel(v["shape"])), v["sha256"]) for v in matches}
        if len(signatures) != 1:
            raise ValueError("ambiguous CHOIS subject shape")
        spec["gender"], spec["shape"], spec["expected_sha256"] = signatures.pop()
    source = ref(path)
    if source["sha256"] != spec["expected_sha256"]:
        raise ValueError("static source changed: " + str(path))
    spec["model_assets"] = [source]
    return spec, disk / "envs" / spec["environment"], registration["protocol"]


def native_worker(identity, out):
    from osim_native_fixture import closd, smpl
    spec, _, protocol = source_spec(identity)
    method = spec["method"]
    fn = closd if method == "closd" else smpl
    names, parents, offsets, probes, positions, native_r, meta = fn(spec, protocol)
    n = len(names) if method == "closd" else 22
    names = list(names[:n])
    parents = parents[:n].tolist()
    offsets = offsets[:n]
    rest = offsets.copy()
    for j, p in enumerate(parents):
        if p >= 0:
            rest[j] += rest[p]
    if method == "closd":
        rest = rest @ Y_TO_Z
    # The rig transports rest-coordinate displacements. The target-side
    # anatomical readout owns the segment-specific physical mounting frame.
    right = Y_TO_Z if method == "closd" else np.eye(3)
    chart = np.eye(3) if method == "closd" else SMPL_CHART
    rig = dict(version="source-rest-rig-3", adapter=method, units="m", axes="right-handed Y-up",
               names=names, parents=parents, observed_nodes=[True]*n, neutral_joints=rest.tolist(),
               canonical_basis=chart.tolist(), segment_frame_basis=np.tile(np.eye(3),(n,1,1)).tolist(),
               decoded_native_right_basis=right.tolist(), static_source=spec["model_assets"][0],
               static_identity=identity, geometry_policy="fixed_for_actor_across_all_windows")
    write(out / "input_rig.json", rig)
    np.savez_compressed(out / "sdk_probes.npz", local=probes["local_rotations"][:,:n], positions=positions[:,:n],
                        rotations=native_r[:,:n], labels=np.asarray(probes["labels"]), parents=parents)
    write(out / "sdk.json", dict(reference=meta["reference"], precision_m=PRECISION_M, precision_deg=PRECISION_DEG,
                                sources=spec["model_assets"], model_shape=spec.get("shape"), gender=spec.get("gender")))
    if method == "closd":
        # Read the actual imported PhysX rigid-body masses, including MJCF geom densities.
        from isaacgym import gymapi
        gym = gymapi.acquire_gym()
        sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, gymapi.SimParams())
        if sim is None:
            raise RuntimeError("IsaacGym failed to initialize")
        try:
            model = Path(spec["model_assets"][0]["path"])
            native = gym.load_asset(sim, str(model.parent), model.name, gymapi.AssetOptions())
            if list(gym.get_asset_rigid_body_names(native)) != names:
                raise ValueError("IsaacGym/MJCF body order differs")
            env = gym.create_env(sim, gymapi.Vec3(-2,-2,0), gymapi.Vec3(2,2,2), 1)
            actor = gym.create_actor(env, native, gymapi.Transform(), "mass_probe", 0, 0)
            props = gym.get_actor_rigid_body_properties(env, actor)
            write(out / "physics_mass.json", dict(mass_kg=sum(p.mass for p in props), per_body_kg=[p.mass for p in props]))
        finally:
            gym.destroy_sim(sim)


def sandbox(identity):
    spec, env, _ = source_spec(identity)
    out = SETUP / "native" / identity
    out.mkdir(parents=True, exist_ok=False)
    cmd = ["bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--tmpfs", "/", "--proc", "/proc",
           "--dev", "/dev", "--tmpfs", "/tmp"]
    mounts = [Path("/usr"), Path("/etc"), env, REG, ROOT / "utils", Path(__file__).resolve(),
              ROOT / "python/scripts/osim_native_fixture.py", Path(spec["model_assets"][0]["path"])]
    if spec["method"] == "closd":
        mounts.extend([Path(spec["repository"])/"closd/__init__.py", Path(spec["repository"])/"closd/utils/poselib"])
    if spec["method"] == "primal":
        mounts.extend([Path(spec["repository"])/"primal/__init__.py", Path(spec["repository"])/"primal/utils"])
    if spec["method"] == "chois":
        mounts.extend([ROOT / "config/evalkit_k_calibration/chois.json", *map(Path,spec["python_paths"])])
    sdk = env.parents[1] / "staged_dependencies/isaacgym-preview4/isaacgym/python"
    if spec["method"] == "closd":
        mounts.append(sdk)
    for p in ("/bin","/lib","/lib64","/sbin"):
        cmd += ["--symlink", os.readlink(p), p] if os.path.islink(p) else ["--ro-bind", p, p]
    for p in mounts:
        if p.exists():
            cmd += ["--ro-bind", str(p), str(p)]
    cmd += ["--bind",str(out),str(out),"--chdir",str(out)]
    cmd += [str(env / "bin/python"), "-B", str(Path(__file__).resolve()), identity,"--worker"]
    environment = dict(PATH="/usr/bin:/bin", HOME="/tmp", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", LD_LIBRARY_PATH=str(env / "lib"))
    if spec["method"] == "closd":
        environment["PYTHONPATH"] = str(sdk)
    with (out / "build.log").open("x") as log:
        subprocess.run(["strace","-f","-yy","-s","4096","-e","trace=%file","-o",str(out/"build.trace"),*cmd],
                       env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("identity",choices=["closd","dart","chois_sub16","chois_sub17","primal"])
    parser.add_argument("--worker",action="store_true")
    args = parser.parse_args()
    if args.worker:
        if args.identity == "closd":
            from isaacgym import gymapi  # IsaacGym requires import before torch.
        native_worker(args.identity, SETUP / "native" / args.identity)
    else:
        sandbox(args.identity)
