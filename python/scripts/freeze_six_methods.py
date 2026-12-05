"""Rebind the signed Phase 0 roster to the authorized evaluation checkout."""
import hashlib
import json
from collections import Counter
from pathlib import Path

from kineload.evaluation import FULL_BATCHES, FULL_COUNTS, FULL_MANIFEST, FULL_OUT, FULL_PIN, MANIFEST, OUT, PIN, ROOT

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


def freeze_v2(full=False):
    from kineload.evaluation import SMOKE_IDS, SMOKE_MANIFEST, SMOKE_OUT, SMOKE_PIN, manifest
    from kineload.registry import default_modules
    from six_methods_static_setup import prepare

    prepare()

    legacy = manifest(str(MANIFEST), PIN.read_text().strip())
    roster = json.loads(Path(checked(legacy["roster"])["path"]).read_bytes())["clips"]
    by_id = {r["clip_id"]:r for r in roster}
    if len(by_id) != len(roster) or len(roster) != 840:
        raise ValueError("frozen parent roster mismatch")
    setup = ROOT/"outputs/six_methods_v2_setup"
    shared = [checked(r) for r in legacy["shared"] if Path(r["path"]).name in
              {"FBLSmodel.osim","Mortensen2018.osim","audit_registration.json"}]
    plugin = default_modules().get("ergo_rula_reba_v1","1")
    ergo = checked(dict(path=str(ROOT/"config"/plugin.config_name),sha256=plugin.expected_config_sha256))
    shared.append(ergo)
    signed = manifest(str(SMOKE_MANIFEST), SMOKE_PIN.read_text().strip()) if full else None
    registry = setup / "static_registry.json"
    frozen_registry = MANIFEST.with_name("six_methods_v2_static_registry.json")
    if full:
        registered = json.loads(frozen_registry.read_text())
        if ref(registry)["sha256"] != ref(frozen_registry)["sha256"]:
            raise ValueError("static registry differs from the reviewed freeze")
    actors = {}
    clips = {}
    def actor_contract(identity, representation):
        actor_dir = setup/"actors"/identity/"frozen"
        spec = json.loads((actor_dir/"actor_spec.json").read_text())
        actor = json.loads(Path(spec["asset_manifest"]).read_text())
        anatomy = json.loads(Path(checked(actor["anatomy"])["path"]).read_text())
        if not all(anatomy["gate"][k] is True for k in ("structural_passed","mass_passed","native_FK_passed","waist_passed")):
            raise ValueError("anatomy gate " + identity)
        frozen = json.loads(Path(checked(actor["freeze"])["path"]).read_text())
        mx = json.loads(Path(checked(actor["mx_receipt"])["path"]).read_text())
        references = [ref(spec["asset_manifest"]), actor["freeze"], actor["mx_receipt"], actor["model_contract"],
                      *frozen["immutable_assets"], mx["model"]]
        references = list({r["path"]:checked(r) for r in references}.values())
        rig = None
        if representation=="rot6":
            native = setup/"native"/identity
            fk = json.loads((native/"verification/independent_fk.json").read_text())
            if not fk["passed"] or fk["rig"]!=ref(native/"input_rig.json"):
                raise ValueError("independent FK receipt " + identity)
            rig = fk["rig"]
        return dict(actor_spec=spec, actor_files=references, anatomy=actor["anatomy"], rig=rig)

    for key in (legacy["clips"] if full else SMOKE_IDS):
        old = legacy["clips"][key]
        row = by_id[old["clip_id"]]
        if any(row[k] != old[k] for k in old):
            raise ValueError("frozen clip identity changed " + key)
        method = old["method"]
        identity = method
        if method in ("omnicontrol","motionlcm"):
            identity="humanml"
        if method=="chois":
            subject = row["task_definition"]["native_sequence"].split("_")[0]
            if subject not in ("sub16","sub17"):
                raise ValueError("unknown CHOIS subject")
            identity="chois_"+subject
        if identity not in actors:
            actors[identity] = actor_contract(identity, old["representation"])
        actor = actors[identity]
        clip = dict(old, static_identity=identity, original_files=old["files"],
                    **{k:row[k] for k in ("condition_settings","paraphrase","scenario","text_level")})
        clip.update({k:actor[k] for k in ("actor_spec","actor_files","anatomy")})
        clip["files"] = old["files"] + ([actor["rig"]] if actor["rig"] else [])
        if full:
            binding = registered["bindings"][key]
            if binding["identity"] != identity or any(binding[k] != clip[k] for k in
                    ("method","clip_id","task","seed","condition","variant","text_level","paraphrase","condition_settings")):
                raise ValueError("registered actor or condition mismatch: " + key)
            if binding["files"] != old["files"] or (key in SMOKE_IDS and clip != signed["clips"][key]):
                raise ValueError("reviewed input contract mismatch: " + key)
            for item in old["files"]:
                checked(item)
            for field in ("actor_spec","actor_files","anatomy","files"):
                del clip[field]
        clips[key] = clip
    data={k:legacy[k] for k in ("python","roster","metrics","aggregate","gate_policy","resource_limits")}
    data.update(schema="kineload-six-methods-v2-smoke",parent_manifest=ref(MANIFEST),shared=shared,
        output_root=str(SMOKE_OUT),clips=clips,methods={c["method"]:1 for c in clips.values()},
        batches=[[c["method"] for c in clips.values()]],ergo_rules=ergo)
    target, pin = SMOKE_MANIFEST, SMOKE_PIN
    if full:
        if Counter(c["method"] for c in clips.values()) != FULL_COUNTS:
            raise ValueError("full roster counts changed")
        data.update(schema="kineload-six-methods-v2", output_root=str(FULL_OUT), methods=FULL_COUNTS,
                    batches=FULL_BATCHES, actors=actors, static_registry=ref(frozen_registry),
                    accepted_smoke=ref(SMOKE_MANIFEST))
        target, pin = FULL_MANIFEST, FULL_PIN
    payload=(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
    digest=hashlib.sha256(payload).hexdigest()
    for path,contents in ((target,payload),(pin,(digest+"\n").encode())):
        if path.exists():
            if path.read_bytes()!=contents:
                raise FileExistsError(path)
        else:
            with path.open("xb") as f:
                f.write(contents)
    print(digest)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke",action="store_true")
    modes.add_argument("--full",action="store_true")
    args=parser.parse_args()
    if args.smoke or args.full:
        freeze_v2(full=args.full)
    else:
        main()
