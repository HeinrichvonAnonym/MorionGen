"""Prepare only the authorized static source identities for the v2 freeze."""
import os
from pathlib import Path
import subprocess
import tempfile

from six_methods_actor import IDENTITIES, PY, ROOT, SETUP, read, ref


def restore_model(method, suffix, digest):
    target = SETUP / "assets" / method / ("SMPLX_" + suffix + ".npz")
    if target.exists():
        if ref(target)["sha256"] != digest:
            raise ValueError("static model hash mismatch: " + str(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = Path("/home/heinrich/TactileLab/data_archives_20261128/GRAB.tar.zst")
    member = "GRAB/smplx/models/smplx/" + target.name
    with tempfile.NamedTemporaryFile(dir=target.parent) as f:
        subprocess.run(["tar","--zstd","-xOf",str(archive),member],stdout=f,check=True)
        f.flush()
        if ref(f.name)["sha256"] != digest:
            raise ValueError("archived static member differs from registration")
        os.link(f.name,target)


def check_probes(identity):
    folder=SETUP/"native"/identity
    dest=folder/"verification"
    dest.mkdir()
    cmd=["bwrap","--unshare-net","--unshare-pid","--die-with-parent","--tmpfs","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for p in ("/bin","/lib","/lib64","/sbin"):
        cmd+=["--symlink",os.readlink(p),p]
    script=ROOT/"python/scripts/six_methods_verify_rig.py"
    for p in ("/usr","/etc",PY.parent.parent,"/home/heinrich/.local/share/uv/python",ROOT/"utils",ROOT/"config/evalkit_k_v2.json",
              ROOT/"packages/kineload/src",script,ROOT/"python/scripts/six_methods_native_rigs.py",folder/"input_rig.json",folder/"sdk_probes.npz"):
        cmd+=["--ro-bind",str(p),str(p)]
    cmd+=["--bind",str(dest),str(dest),"--chdir",str(dest),str(PY),"-B",str(script),identity,str(dest)]
    with (dest/"check.log").open("x") as log:
        subprocess.run(["strace","-f","-yy","-s","4096","-e","trace=%file","-o",str(dest/"check.trace"),*cmd],check=True,
            env=dict(PATH="/usr/bin:/bin",HOME="/tmp",PYTHONPATH=str(ROOT/"utils")+":"+str(ROOT/"packages/kineload/src"),
                     OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1"),stdout=log,stderr=subprocess.STDOUT)


def prepare():
    reg=read(ROOT/"config/evalkit_osim_alignment_v1/native_assets_v1.json")["methods"]
    restore_model("chois","MALE",reg["chois"]["expected_sha256"])
    restore_model("primal","NEUTRAL",reg["primal"]["expected_sha256"])
    def run(script,*args):
        subprocess.run([str(PY),"-B",str(ROOT/"python/scripts"/script),*args],check=True)
    for identity in IDENTITIES:
        folder=SETUP/"native"/identity
        if identity=="humanml":
            if not (folder/"reference.json").exists():
                run("six_methods_humanml_rest.py")
        else:
            if not (folder/"sdk.json").exists():
                run("six_methods_native_rigs.py",identity)
            if not (folder/"verification/independent_fk.json").exists():
                check_probes(identity)
        actor=SETUP/"actors"/identity
        if not (actor/"candidates.json").exists():
            run("six_methods_actor.py",identity)
        if not (actor/"frozen/actor_spec.json").exists():
            run("six_methods_freeze_actor.py",identity)
    from six_methods_static_registry import main
    main()
