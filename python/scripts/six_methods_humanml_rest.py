"""Extract the publisher's designated HumanML3D skeleton reference in isolation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
SOURCE = DISK / "outputs/assets/closd-official/data/humanml3d/t2m_test.npy"
SHA = "a16b386a2b7d357a088c7568b97f6ab0954a508465b1a5d9d0faf29e9e8552fd"
OUT = ROOT / "outputs/six_methods_v2_setup/native/humanml"
REPO = DISK / "baselines/OmniControl"
LCM = DISK / "baselines/MotionLCM/mld/data/humanml/utils/paramUtil.py"


def extract():
    import numpy as np
    import torch
    import runpy
    from data_loaders.humanml.scripts.motion_process import recover_from_ric
    from data_loaders.humanml.common.skeleton import Skeleton
    from data_loaders.humanml.utils.paramUtil import t2m_raw_offsets, t2m_kinematic_chain, t2m_tgt_skel_id
    source_receipt = json.loads(SOURCE.with_suffix(".npy.verified.json").read_text())
    with SOURCE.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
        if not source_receipt["official_lfs_hash_matches"] or h.hexdigest()!=SHA or source_receipt["sha256"]!=SHA:
            raise ValueError("unverified publisher archive")
        f.seek(0)
        # This publisher NPY is one pickled dictionary; verify its LFS identity
        # before deserialization and select only the designated reference.
        features = np.load(f,allow_pickle=True).item()["data_dict"]["000021"]["motion"][:1].copy()
    other = runpy.run_path(str(LCM))
    if (t2m_tgt_skel_id != other["t2m_tgt_skel_id"] or t2m_tgt_skel_id != "000021"
            or not np.array_equal(t2m_raw_offsets,other["t2m_raw_offsets"])
            or t2m_kinematic_chain!=other["t2m_kinematic_chain"] or features.shape != (1,263)):
        raise ValueError("HumanML3D target skeleton definition mismatch")
    positions = recover_from_ric(torch.from_numpy(features).float(),22)[0]
    sk = Skeleton(torch.from_numpy(t2m_raw_offsets),t2m_kinematic_chain,"cpu")
    offsets = sk.get_offsets_joints(positions).numpy()
    rest = offsets.copy()
    for j,p in enumerate(sk.parents()):
        if p>=0:
            rest[j] += rest[p]
    receipt=dict(source=str(SOURCE),sha256=SHA,member="data_dict/000021/motion",frame=0,units="m",
                 observed_rotations=False,parents=sk.parents(),offsets_m=offsets.tolist(),neutral_joints=rest.tolist(),
                 preprocessing="recover_from_ric -> Skeleton.get_offsets_joints", source_files={})
    for p in [LCM, REPO/"data_loaders/humanml/common/skeleton.py", REPO/"data_loaders/humanml/scripts/motion_process.py",
              REPO/"data_loaders/humanml/utils/paramUtil.py",Path(__file__)]:
        receipt["source_files"][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    with (OUT/"reference.json").open("x") as f:
        json.dump(receipt,f,sort_keys=True,indent=1,allow_nan=False)


if __name__ == "__main__":
    import sys
    if "--extract" in sys.argv:
        extract()
    else:
        OUT.mkdir(parents=True,exist_ok=False)
        env = DISK / "envs/motiogen-omnicontrol"
        cmd = ["bwrap","--unshare-net","--unshare-pid","--die-with-parent","--tmpfs","/","--tmpfs","/tmp","--proc","/proc","--dev","/dev"]
        for p in ("/bin","/sbin","/lib","/lib64"):
            cmd.extend(["--symlink",os.readlink(p),p])
        for p in ["/usr","/etc",env,SOURCE,SOURCE.with_suffix(".npy.verified.json"),LCM,
                  REPO/"data_loaders/humanml/common",REPO/"data_loaders/humanml/scripts/motion_process.py",
                  REPO/"data_loaders/humanml/utils/paramUtil.py",Path(__file__).resolve()]:
            cmd.extend(["--ro-bind",str(p),str(p)])
        cmd.extend(["--bind",str(OUT),str(OUT),"--chdir",str(OUT),str(env/"bin/python"),"-B",str(Path(__file__).resolve()),"--extract"])
        subprocess.run(["strace","-f","-yy","-e","trace=%file","-o",str(OUT/"extract.trace"),*cmd],check=True,
            env=dict(PATH="/usr/bin:/bin",HOME="/tmp",LD_LIBRARY_PATH=str(env/"lib"),PYTHONPATH=str(REPO),
                     MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1"))
