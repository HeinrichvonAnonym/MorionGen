"""Rebind the signed Phase 0 roster to the authorized evaluation checkout."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from kineload.evaluation import MANIFEST, OUT, PIN, ROOT

def ref(path):
    p = Path(path)
    return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())

def checked(record):
    if ref(record["path"]) != record:
        raise ValueError("SHA-256 mismatch: " + record["path"])
    return record

def main():
    previous = ref(MANIFEST.with_name("benchmark_8baselines_prereg_v1.json"))
    if previous["sha256"] != "2845e9108b031e3fab3d1ed68be09e8c4ffa8f3a83b04a00f054153e78feb8f7":
        raise ValueError("incorrect Gate 1 preregistration")
    phase0 = json.loads(Path(previous["path"]).read_bytes())
    roster = json.loads(Path(checked(phase0["roster"])["path"]).read_bytes())
    ids = Counter()
    clips = {}
    for row in roster["clips"]:
        method = row["method"]
        ids[method] += 1
        clip = {k:row[k] for k in ("clip_id","method","task","seed","condition","variant","fps","frames",
                                   "contact_regime","representation","has_head_rotation","files")}
        for item in clip["files"]:
            checked(item)
        clips[f"{method}_{ids[method]:04d}"] = clip
    if ids != dict(closd=56,dart=56,chois=24,motionlcm=160,primal=224,omnicontrol=320):
        raise ValueError(ids)
    examples = ROOT / "packages/kineload/examples"
    actor = json.loads((examples/"han_s001_rot6_demo.json").read_bytes())["actor"]
    actor["asset_manifest"] = str(examples/"han_s001_format_assets.json")
    assets = json.loads(Path(actor["asset_manifest"]).read_bytes())
    shared = [ref(actor["asset_manifest"])] + [assets[k] for k in ("freeze","mx_receipt","head_neck_attachment","model_contract","shoe_geometry")]
    frozen = json.loads(Path(assets["freeze"]["path"]).read_bytes())
    shared += frozen["immutable_assets"] + [phase0["actor"]["M_X"], *phase0["muscle_models"].values()]
    continuity = json.loads((MANIFEST.parent/"s6_projection_v3_3.json").read_bytes())
    def refs(node):
        if isinstance(node,dict):
            if str(node.get("path","")).endswith("/audit_registration.json"):
                yield {k:node[k] for k in ("path","sha256")}
            for value in node.values():
                yield from refs(value)
        if isinstance(node,list):
            for value in node:
                yield from refs(value)
    shared.extend(refs(continuity))
    shared = list({r["path"]:checked(r) for r in shared}.values())
    data=dict(schema="kineload-authorized-six-methods-v1",phase1_authorized=True,
              prior_preregistration=previous, roster=phase0["roster"], python=phase0["python"],output_root=str(OUT),
              methods=dict(ardy=0,kimodo=0,**ids),batches=[["closd","dart","chois"],["motionlcm"],["primal"],["omnicontrol"]],
              shared=shared,actor_spec=actor,clips=clips,metrics=phase0["metrics"],aggregate=phase0["aggregate"],
              gate_policy="Existing module status and gate.passed only; continuous distributions on all eligible receipts; unregistered gates null.",
              resource_limits=dict(workers=10,threads=1,memory_high=16*2**30,memory_max=18*2**30,swap_max=0))
    payload=(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    pin=hashlib.sha256(payload).hexdigest()
    for path,content in [(MANIFEST,payload),(PIN,(pin+"\n").encode())]:
        if path.exists() and path.read_bytes()!=content:
            raise FileExistsError(path)
        if not path.exists():
            with path.open("xb") as f:f.write(content)
    print(pin)

if __name__=="__main__":
    main()
