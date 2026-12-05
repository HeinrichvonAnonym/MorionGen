"""Read-only six-clip comparison and reconciliation of the frozen smoke."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

from audit_six_methods import audit_attempt
from kineload.evaluation import ROOT, OUT, SMOKE_OUT, SMOKE_MANIFEST, SMOKE_PIN, SMOKE_IDS, PIN, manifest
from report_six_methods import aggregate, clip_metrics, stage_outcomes, verified
from six_methods_smoke_metrics import compare_frames, distribution, foot_geometry, paired, source_bones

SETUP = ROOT/"outputs/six_methods_v2_setup"
REPORT = SMOKE_OUT/"report"
EXCLUDED = ("andy/5124","andy/909","andy/2193","andy/8524","opencap/subject4/STSweakLegs1",
            "opencap/subject11/squatsAsym1","andy/5319/S2T2")
METRICS = {
    "K pos mm":"K.position_rms_mm","K rot °":"K.rotation_deg.rms","X 力 BW":"X.force.rms",
    "X COM 矩 BW·H":"X.moment_com.rms","COM 越界 %":"X.com_outside_pct","M1 SO 失败 %":"M1.so_failure_pct",
    "M2 L5/S1 p95 N":"M2.ivd_loads.L5_S1.compression_p95_n","M3 skull °":"M3.pose_fit.skull_fit_err_mean_deg",
    "M3 neck limit":"M3.pose_fit.neck_limit_fraction","RULA 确定风险 %":"ERGO.RULA.certain_risk_pct",
    "REBA 确定风险 %":"ERGO.REBA.certain_risk_pct","骨长最大漂移 mm":"source.max_drift_mm"}


def read(p):
    return json.loads(Path(p).read_bytes())


def write(p,doc):
    Path(p).write_text(json.dumps(doc,indent=1,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def prior_receipt(key):
    cp_path=OUT/"checkpoints"/(key+".json")
    cp=read(cp_path)
    if cp["clip_id"]!=key or not re.fullmatch(r"\d{3}",cp["attempt"]) or cp["manifest"]!=PIN.read_text().strip():
        raise ValueError("invalid v1 checkpoint "+key)
    run=OUT/"runs"/key/cp["attempt"]
    ledger_path=run/"run_ledger.json"
    if sha(ledger_path)!=cp["ledger_sha256"]:
        raise ValueError("v1 ledger drift "+key)
    return run, read(ledger_path), [cp_path,ledger_path]


def report_paths(doc):
    paths={Path(doc["roster"]["path"]),SETUP/"actors/candidate_comparison.md",SETUP/"static_registry.json"}
    for key,clip in doc["clips"].items():
        paths.update(Path(r["path"]) for r in clip["files"])
        paths.add(Path(clip["anatomy"]["path"]))
    for p in sorted((SETUP/"native").glob("*/verification/independent_fk.json")):
        paths.add(p)
    for pat in ("native/*/*.trace","native/*/verification/*.trace","actors/*/*.trace","actors/*/frozen/*.trace","regression/*/tests.log","wrapper_final.log","kineload.log"):
        paths.update(SETUP.glob(pat))
    for family in ("native","actors"):
        for directory in (SETUP/family).glob("*_attempt*"):
            attempted=directory/"build.trace"
            if not attempted.is_file():
                raise ValueError("missing static attempt trace: "+str(attempted))
            paths.add(attempted)
    for key in ("closd_0001","dart_0001"):
        run,ledger,control=prior_receipt(key)
        paths.update(control)
        prep=ledger["stages"]["kinematics"]["data"]
        refs=[prep["k"],prep["observations"]]
        if "arrays" in ledger["stages"].get("x",{}).get("data",{}):
            refs.append(ledger["stages"]["x"]["data"]["arrays"])
        for m in ("m1_lower80_v1","m2_lumbar324_v1"):
            series=ledger["modules"][m]["artifacts"].get("series")
            if series:
                refs.append(series)
        for r in refs:
            p=Path(r["path"])
            if not p.is_relative_to(run) or p.resolve(strict=True)!=p:
                raise ValueError("v1 artifact outside paired run")
            paths.add(p)
    return sorted(paths)


def raw_source(clip):
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22, compose
    paths={Path(r["path"]).name:verified(r) for r in clip["original_files"]}
    method=clip["method"]
    predicted_vs_fk=None
    path=paths["native_physics.npz"] if method=="closd" else next(iter(paths.values()))
    with np.load(path,allow_pickle=False) as z:
        if method=="primal":
            points,names=z["joints"][0,:,:22],HUMANML
        else:
            points=z["joints"]
            names=z["body_names" if method=="closd" else "joint_names"].tolist()
        good=z["position_valid"].astype(bool) if "position_valid" in z else np.isfinite(points).all(2)
    if method=="dart":
        rig=read(verified(clip["files"][-1]))
        rest=np.asarray(rig["neutral_joints"])
        with np.load(paths["smplx_params.npz"],allow_pickle=False) as s:
            if not np.all(s["betas"]==0) or str(s["gender"]).lower()!="male":
                raise ValueError("DART generated shape/gender differs from static identity")
            rotations=compose(np.concatenate((s["global_orient"][:,None],s["body_pose"]),axis=1),PARENTS22)
            predicted=np.empty_like(points,dtype=float)
            predicted[:,0]=s["transl"]+s["pelvis_delta"]
            for j,p in enumerate(PARENTS22[1:],1):
                predicted[:,j]=predicted[:,p]+rotations[:,p]@(rest[j]-rest[p])
        count=len(points)
        channel=REPORT/"dart_source_channels.npz"
        with np.load(channel,allow_pickle=False) as official:
            np.testing.assert_array_equal(official["prediction_m"],points)
            fk_points=official["native_fk_m"]
        sdk_vs_rig=1000*np.linalg.norm(fk_points-predicted,axis=-1)
        err=1000*np.linalg.norm(fk_points-points,axis=-1)
        predicted_vs_fk=dict(units="mm",frames=count,method="upstream smplx.build_layer, original world transl/global_orient/body_pose/betas",
            sdk_vs_registered_rig_fk_mm=distribution(sdk_vs_rig),channels=dict(path=str(channel),sha256=sha(channel)),
            per_joint={n:distribution(err[good[:,j],j]) for j,n in enumerate(names)},overall=distribution(err[good]))
    bones=source_bones(points,names,good)
    return dict(input_file=str(path),layer="original unaligned positions",bones=bones,prediction_vs_native_fk=predicted_vs_fk)


def ledger_row(ledger,run,clip,raw):
    prep=ledger["stages"].get("kinematics",{}).get("data",{})
    if ledger["motion"]["source_path"]!=clip["original_files"][0]["path"] or prep.get("input_sha256")!=clip["original_files"][0]["sha256"]:
        raise ValueError("source identity differs across versions")
    row=dict(stages=stage_outcomes(ledger,clip),values=clip_metrics(ledger,run,clip["contact_regime"]=="floor_only"),
             mass_kg=prep["mass_kg"],height_m=prep["effective_height_m"],mass_source=ledger["actor"]["mass_source"],
             actor_id=ledger["actor"]["actor_id"],input_frames=prep["frames"],external_loads=ledger["external_loads"])
    row["bw_n"]=row["mass_kg"]*9.80665
    row["bwh_nm"]=row["bw_n"]*row["height_m"]
    x=ledger["stages"].get("x",{}).get("data",{}).get("arrays")
    row["floor_status"]=("declared" if clip["contact_regime"]=="floor_only" else "assumed") if x else "missing_X"
    if x:
        with np.load(verified(x,run),allow_pickle=False) as z:
            row["foot_geometry"]=foot_geometry(z)
            row["values"]["X.com_outside_pct"]=row["foot_geometry"]["outside_pct"]
    ergo=ledger["modules"].get("ergo_rula_reba_v1")
    if ergo:
        metrics=ergo["metrics"]["all_eligible"]
        row["stages"]["ERGO"]=dict(status=ergo["status"],applicable=ergo["applicable"],reason=ergo["reason"],
            gate_passed=ergo["gate"]["passed"] if ergo["gate"].get("criteria") else None,criteria=ergo["gate"].get("criteria"))
        row["ergo"]=metrics
        for family in ("RULA","REBA"):
            if family in metrics:
                row["values"]["ERGO."+family+".certain_risk_pct"]=100*metrics[family]["class_fractions"]["certain_risk"]
        if "observability" in metrics:
            row["neck_observed_frames"]=round(metrics["observability"]["neck_fraction"]*metrics["total_frames"])
            if clip["representation"]=="pos2" and row["neck_observed_frames"]!=0:
                raise ValueError("pos2 neck became observable")
    else:
        row["stages"]["ERGO"]=dict(status="not_run_v1",gate_passed=None,reason="v1 未启用 ERGO")
    row["values"]["source.max_drift_mm"]=max(v["max_drift_mm"] for v in raw["bones"].values() if v["frames"])
    row["source_bone_provenance"]="recomputed_from_same_original_sha256"
    for layer,module in (("M1","m1_lower80_v1"),("M2","m2_lumbar324_v1"),("M3","m3_cervical72_v1")):
        row["stages"][layer]["criteria"]=ledger["modules"][module]["gate"].get("criteria",{})
    row["missing_metrics"]={}
    for field in METRICS.values():
        if row["values"].get(field) is None:
            layer=field.partition(".")[0]
            stage=row["stages"].get(layer,{})
            reason=stage.get("reason") or stage.get("status","no_finite_value")
            if layer=="K" and field=="K.rotation_deg.rms" and clip["representation"]=="pos2":
                reason="position-only source has zero observed rotations"
            if reason=="ok":
                reason="no finite value in registered scoring set"
            row["missing_metrics"][field]=reason
    return row


def trace_scope(path):
    # Include pathname mutations (including failed attempts) and all tracees,
    # not just Python's audit events. Records include the bwrap setup processes.
    touched=Counter({n:0 for n in EXCLUDED})
    pids=set()
    ended=set()
    exits=Counter()
    v1_write=0
    v1_read=0
    v1_read_paths=set()
    mutation=r'\b(?:unlink(?:at)?|rename(?:at2?)?|mkdir(?:at)?|rmdir|link(?:at)?|symlink(?:at)?|chmod|truncate|utimensat|creat)\('
    with Path(path).open(errors="replace") as f:
        for line in f:
            pid=line.partition(" ")[0]
            if pid.isdecimal():
                pids.add(pid)
                terminal=re.search(r'\+\+\+ (exited with \d+|killed by .+) \+\+\+',line)
                if terminal:
                    ended.add(pid)
                    exits[terminal[1]]+=1
            if not any(word in line.lower() for word in ("andy","participant","subject","s2t2","six_methods_v1")):
                continue
            # execve argv and file contents are not pathname accesses.
            if "execve(" in line or "execveat(" in line:
                continue
            norm=line.lower().replace("__","/")
            for entry in EXCLUDED:
                parts=entry.lower().split("/")
                if entry.startswith("andy/") and len(parts)==2:
                    found=re.search(r"(?:andy[/_]+|participant[/_]+)"+parts[1]+r"(?:[^0-9]|$)",norm)
                elif entry.startswith("andy/"):
                    found="5319" in norm and "s2t2" in norm
                else:
                    found=parts[1] in norm and parts[2] in norm
                touched[entry]+=int(bool(found))
            if str(OUT) in line:
                if re.search(mutation,line) or re.search(r'O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND',line):
                    if "/newroot/" not in line:
                        v1_write+=1
                elif re.search(r'\b(open|openat|openat2)\(',line) and "O_PATH" not in line and "O_DIRECTORY" not in line:
                    v1_read+=1
                    v1_read_paths.update(re.findall(re.escape(str(OUT))+r'/[^"<>]+',line))
    if not pids or pids!=ended:
        raise ValueError("incomplete subprocess trace: "+str(path))
    return dict(path=str(path),sha256=sha(path),pids=len(pids),terminal_states=dict(exits),complete=True,excluded=dict(touched),
                v1_write_calls=v1_write,v1_read_calls=v1_read,v1_read_paths=sorted(v1_read_paths))


def static_access(path, registry):
    from audit_six_methods import OPEN, RESUMED, RESULT, translated
    from kineload.evaluation import MEDIA
    import six_methods_humanml_rest as human
    r=trace_scope(path)
    name=path.relative_to(SETUP).parts[1].split("_attempt")[0]
    contract=registry["sources"][name]
    allowed={v["path"] for v in contract["inputs"]+contract["artifacts"]}
    allowed.update((str(human.SOURCE),str(human.SOURCE.with_suffix(".npy.verified.json"))))
    runtimes=[MEDIA/"envs",MEDIA/"staged_dependencies",Path("/home/heinrich/.local/share/opensim-api"),
              Path("/home/heinrich/.local/share/uv/python"),Path("/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/geometry")]
    own=path.parent
    if "_attempt" in own.name:
        own=own.with_name(name)
    allowed.update([str(SETUP/"native"/name/"sdk_probes.npz"),str(SETUP/"native"/name/"input_rig.json"),
                    str(SETUP/"native"/name/"sdk.json"),str(SETUP/"native"/name/"reference.json"),
                    str(SETUP/"native"/name/"physics_mass.json"),str(SETUP/"actors"/name/"candidates.json"),
                    str(SETUP/"actors"/name/"M_K_actor.osim"),str(SETUP/"actors"/name/"scaling_receipt.json")])
    pending={}
    unregistered=[]
    with path.open(errors="replace") as handle:
        for line in handle:
            m=OPEN.match(line.rstrip())
            if m:
                pid,op,args=m.groups()
                if args.endswith("<unfinished ...>"):
                    pending[(pid,op)]=args.removesuffix("<unfinished ...>")
                    continue
            else:
                m=RESUMED.match(line.rstrip())
                if not m:
                    continue
                pid,op,tail=m.groups()
                args=pending.pop((pid,op))+tail
            result=RESULT.search(args)
            if not result or int(result[1])<0 or "O_DIRECTORY" in args or "O_PATH" in args:
                continue
            if not result[2]:
                raise ValueError("missing file descriptor path in static trace")
            p=Path(translated(result[2]))
            if not str(p).startswith(("/home/","/media/")):
                continue
            if str(p) in allowed or p.is_relative_to(own) or any(p.is_relative_to(v) for v in runtimes):
                continue
            if any(p.is_relative_to(ROOT/k) for k in ("config","utils","python/scripts","packages/kineload/src")):
                continue
            if (p.is_relative_to(MEDIA/"baselines") or "/third_party/human_body_prior/" in str(p)) and p.suffix in (".py",".pyc",".so"):
                continue
            if p.name=="RajagopalLaiUhlrich2023.osim" and str(p).startswith("/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/models/RajagopalModel/"):
                continue
            unregistered.append(str(p))
    if pending:
        raise ValueError("incomplete static opens")
    r["unregistered_reads"]=dict(Counter(unregistered))
    return r


def verify_public_decode(doc,key,attempt,obs_ref):
    from kineload.backends.inputs import decode
    from kineload.evaluation import configuration
    from kineload.security import authorize_evaluation
    token=dict(id=key,attempt=attempt,manifest=str(SMOKE_MANIFEST),sha256=SMOKE_PIN.read_text().strip())
    cfg=configuration(doc,token)
    run=SMOKE_OUT/"runs"/key/attempt
    authorize_evaluation(token,run,cfg)
    record=decode(cfg["motion"])
    fields=["time","frames","position_valid","rotation_valid","source_break"]
    with np.load(verified(obs_ref,run),allow_pickle=False) as observations:
        for field in fields:
            np.testing.assert_array_equal(record[field],observations[field],err_msg=key+"/"+field)
    print(json.dumps(dict(identical=True,frames=len(record["time"]),arrays=fields)))


def public_decode_checks(doc):
    from kineload.evaluation import inputs_for
    receipts={}
    for key in SMOKE_IDS:
        cp=read(SMOKE_OUT/"checkpoints"/(key+".json"))
        run=SMOKE_OUT/"runs"/key/cp["attempt"]
        ledger=read(verified(dict(path=str(run/"run_ledger.json"),sha256=cp["ledger_sha256"]),run))
        ref=ledger["stages"]["kinematics"]["data"]["observations"]
        paths=[r["path"] for r in inputs_for(doc,doc["clips"][key])]
        cmd=["bwrap","--die-with-parent","--unshare-pid","--unshare-net","--tmpfs","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
        for name in ("/bin","/sbin","/lib","/lib64"):
            cmd+=["--symlink",os.readlink(name),name]
        for path in ["/usr","/etc",Path(sys.executable).parent.parent,"/home/heinrich/.local/share/uv/python",
                     ROOT/"utils",ROOT/"python/scripts",ROOT/"config",ROOT/"packages/kineload/src",ref["path"],*paths]:
            cmd+=["--ro-bind",str(path),str(path)]
        cmd+=["--chdir","/tmp",sys.executable,"-B",str(Path(__file__).resolve()),"--decode",key,cp["attempt"],json.dumps(ref)]
        receipts[key]=json.loads(subprocess.check_output(cmd))
    write(REPORT/"decode_parity.json",receipts)


def collect(doc):
    roster=read(verified(doc["roster"]))["clips"]
    if len(roster)!=840 or set(p.name for p in (SMOKE_OUT/"runs").iterdir())!=set(SMOKE_IDS):
        raise ValueError("smoke scope mismatch")
    resources=read(SMOKE_OUT/"batch_1_resources.json")
    if resources["limits"]!={"memory.high":str(16<<30),"memory.max":str(18<<30),"memory.swap.max":"0"} or resources["workers"]!=10:
        raise ValueError("resource limits drift")
    batch=read(SMOKE_OUT/"batch_1_complete.json")
    if batch["clips"]!=len(SMOKE_IDS) or set(batch["methods"])!={key.split("_")[0] for key in SMOKE_IDS}:
        raise ValueError("incomplete smoke batch")
    resources["peak_bytes"]=batch["peak_bytes"]
    if any(str(n)!="1" for n in resources["threads"].values()):
        raise ValueError("worker thread limits drift")
    rows=[]
    audits=[]
    flat=[]
    digest=SMOKE_PIN.read_text().strip()
    for key in SMOKE_IDS:
        clip=doc["clips"][key]
        cp=read(SMOKE_OUT/"checkpoints"/(key+".json"))
        parent=SMOKE_OUT/"runs"/key
        for path in sorted(parent.iterdir()):
            a=audit_attempt(doc,key,path)
            for stage in a["stages"]:
                stage.update(trace_scope(stage["path"]))
            audits.append(a)
        run=parent/cp["attempt"]
        if cp["manifest"]!=digest or sha(run/"run_ledger.json")!=cp["ledger_sha256"]:
            raise ValueError("checkpoint drift")
        ledger=read(run/"run_ledger.json")
        k=ledger["stages"]["kinematics"]["data"]
        if k["frames"]!=clip["frames"] or ledger["motion"]["fps"]!=clip["fps"] or not read(verified(ledger["access_audit"],run))["passed"]:
            raise ValueError("native clock, frame count or access drift")
        raw=raw_source(clip)
        current=ledger_row(ledger,run,clip,raw)
        if current["mass_kg"]!=clip["actor_spec"]["mass_kg"]:
            raise ValueError("wrong actor mass")
        with np.load(verified(k["k"],run),allow_pickle=False) as kin,np.load(verified(k["observations"],run),allow_pickle=False) as obs:
            current["public_decode_parity"]=read(REPORT/"decode_parity.json")[key]
            rotations,lengths=compare_frames(obs,kin)
            posmask=obs["position_valid"] & (kin["solver_status"]>0)[:,None]
            delta=1000*np.linalg.norm(kin["target_transforms"][...,:3,3]-obs["frames"][...,:3,3],axis=2)
            current["position_all_observed"]=dict(point_samples=int(posmask.sum()),
                rms_mm=float(np.sqrt(np.mean(delta[posmask]**2))) if posmask.any() else None)
            if clip["representation"]=="pos2":
                current["head_position"]=distribution(delta[:,2][posmask[:,2]])
                if current.get("neck_observed_frames")!=0 or obs["rotation_valid"].any():
                    raise ValueError("pos2 observation contract")
        row=dict(key=key,method=clip["method"],v2=current,source=raw,rotation=rotations,moving_lengths=lengths,
                 anatomy=read(verified(clip["anatomy"])),attempt=cp["attempt"],ledger_sha256=cp["ledger_sha256"])
        if key in ("closd_0001","dart_0001"):
            old,ledger1,_=prior_receipt(key)
            row["v1"]=ledger_row(ledger1,old,clip,raw)
            k1=ledger1["stages"]["kinematics"]["data"]
            with np.load(verified(k1["k"],old),allow_pickle=False) as kin1, np.load(verified(k1["observations"],old),allow_pickle=False) as obs1:
                row["v1"]["rotation"],_=compare_frames(obs1,kin1)
        else:
            row["v1"]=None
            row["v1_reason"]="v1 无同片完成回执"
        rows.append(row)
        flat.append(dict(clip,modality=clip["representation"],contact=clip["contact_regime"],values=current["values"],stages=current["stages"],
                         complete=all(s["status"]=="ok" for s in current["stages"].values() if s.get("applicable"))))
    fields=sorted({k for r in flat for k in r["values"]})
    strata={}
    for r in flat:
        key=tuple(r[k] for k in ("method","scenario","contact","modality"))
        strata.setdefault(key,[]).append(r)
    cells={}
    for r in roster:
        key=(r["method"],r["condition"],r["variant"],r["text_level"])
        if key not in cells:
            subset=[s for s in flat if all(s[k]==r[k] for k in ("method","condition","variant","text_level"))]
            cells[key]=dict(method=r["method"],condition=r["condition"],variant=r["variant"],text_level=r["text_level"],
                            settings=r["condition_settings"],clips=len(subset),metrics={k:distribution([s["values"][k] for s in subset if s["values"].get(k) is not None]) for k in METRICS.values()})
    registry=read(SETUP/"static_registry.json")
    static_traces=[static_access(p,registry) for pat in ("native/*/*.trace","native/*/verification/*.trace","actors/*/*.trace","actors/*/frozen/*.trace") for p in sorted(SETUP.glob(pat))]
    required=set()
    for identity in registry["sources"]:
        required.update((SETUP/"actors"/identity/name) for name in ("build.trace","frozen/freeze.trace"))
        if identity=="humanml":
            required.add(SETUP/"native"/identity/"extract.trace")
        else:
            required.update((SETUP/"native"/identity/name) for name in ("build.trace","verification/check.trace"))
    if not required.issubset({Path(t["path"]) for t in static_traces}):
        raise ValueError("static trace set incomplete")
    all_traces=[r for a in audits for r in a["stages"]]+static_traces
    counts={e:sum(t["excluded"][e] for t in all_traces) for e in EXCLUDED}
    unregistered=sum(a["forbidden_opens"] for a in audits)
    audit=dict(attempts=audits,static_traces=static_traces,excluded=counts,unregistered_worker_opens=unregistered,unregistered_static_reads=sum(sum(r["unregistered_reads"].values()) for r in static_traces),
               numerical_jobs=sum(len(a["stages"]) for a in audits),worker_pids=sum(t["pids"] for a in audits for t in a["stages"]),
               calibration_or_worker_v1_reads=sum(t["v1_read_calls"] for t in all_traces),v1_writes=sum(t["v1_write_calls"] for t in all_traces))
    log_paths=[SETUP/"wrapper_final.log"]+[SETUP/"regression"/n/"tests.log" for n in
        ("s7_worktree","kx2a_worktree","kx2b_worktree","pd_worktree","optical")]
    optical=SETUP/"regression/optical_broad/tests.log"
    if optical.exists():
        log_paths.append(optical)
    regressions=[dict(path=str(p),sha256=sha(p),result=p.read_text().strip().splitlines()[-1]) for p in log_paths]
    return dict(regressions=regressions,static_registry=dict(path=str(SETUP/"static_registry.json"),sha256=sha(SETUP/"static_registry.json")),manifest_sha256=digest,parent_roster=doc["roster"],resources=resources,clips=rows,audit=audit,
        independent_fk={p.parent.parent.name:read(p) for p in sorted((SETUP/"native").glob("*/verification/independent_fk.json"))},
        strata=[dict(stratum=k,**aggregate(v,fields)) for k,v in strata.items()],factorial_cells=list(cells.values()),
        ablations=paired(flat,roster),floor_counts=dict(Counter(r["v2"]["floor_status"] for r in rows)))


def num(v,precision=3):
    if v is None:
        return "—"
    if isinstance(v,float):
        if 0<abs(v)<0.5*10**(-precision):
            return f"{v:.2e}"
        return f"{v:.{precision}f}"
    return str(v)


def table(lines,headers,rows):
    lines.extend(["","| "+" | ".join(headers)+" |","|"+"---|"*len(headers)])
    for row in rows:
        lines.append("| "+" | ".join(num(v).replace("|","/") for v in row)+" |")
    lines.append("")


def render(data):
    lines=["# KineLoad 六基线冒烟验收","",f"本次登记 6 / 840 片，每种方法 1 片。父清单 SHA-256 为 `{data['parent_roster']['sha256']}`，本次授权 SHA-256 为 `{data['manifest_sha256']}`。",
        "", "## 同片前后对照","",
        "M2 报告 L5/S1 压缩 p95。M3 的 skull 为平均角误差，neck limit 为触及关节限位的帧比例。RULA/REBA 百分比以全部原始 K 帧为分母。源层漂移取逐骨相对片内中位数的最大绝对偏差，再取全骨最大值。v1 只有 CLoSD 56 片和 DART 14 片有完成回执，ERGO 在 v1 未运行。"]
    rows=data["clips"]
    evaluated=[(v["const_deg"],r["key"],n) for r in rows for n,v in r["rotation"].items() if v["frames"]]
    peak,key,body=max(evaluated)
    residual=max((v["residual_rms_deg"],r["key"],n) for r in rows for n,v in r["rotation"].items() if v["frames"])
    failures=[r["key"]+"/"+name for r in rows for name,g in r["v2"]["stages"].items() if g["gate_passed"] is False]
    fk_pos=max(v["position_max_m"] for v in data["independent_fk"].values())*1000
    fk_deg=max(v["rotation_max_deg"] for v in data["independent_fk"].values())
    summary=[f"六片共 {sum(r['v2']['input_frames'] for r in rows)} 个源帧。"
             f"静息及合成姿态的独立 FK 最大位置误差 {fk_pos:.6f} mm，最大旋转误差 {fk_deg:.3e}°。",
             f"四片 rot6 的 {len(evaluated)} 个体段比较中，最大恒定偏置 {peak:.2f}°（{key} / {body}），"
             f"其中 {sum(v>5 for v,_,_ in evaluated)} 个超过 5°。最大时变残差 RMS {residual[0]:.2f}°（{residual[1]} / {residual[2]}）。",
             "未通过的已评估门控为 "+("、".join(failures) or "0 项")+"。"
             "CHOIS 的搬运外力使 X、M1、M2 缺少可计算结果。两片 pos2 的颈部可观测帧数均为 0，M3 均为不适用。",
             f"审计{'通过' if data['audit']['passed'] else '失败'}。本批各方法均为单片，所有消融均为 0 个完整对。"]
    lines[3:3]=["",*["- "+v for v in summary],""]
    def gate(s):
        if s["status"]!="ok":
            return s["status"]
        if s["gate_passed"] is None:
            return "无登记门控"
        return "通过" if s["gate_passed"] else "未通过"
    for labels in (list(METRICS)[:5],list(METRICS)[5:]):
        buf=[]
        for row in data["clips"]:
            for version in ("v1","v2"):
                source=row[version]
                buf.append([row["key"],version]+[source["values"].get(METRICS[k]) if source else None for k in labels])
        table(lines,["片段","版本",*labels],buf)
    lines.append("同片 v1 的骨长漂移由相同 SHA-256 的源文件重算。其余四路的 v1 行缺少同片回执。完整失败、缺失及不适用原因列在下表。")
    buf=[]
    for r in data["clips"]:
        for ver in ("v1","v2"):
            d=r[ver]
            if not d:
                buf.append([r["key"],ver,*[None]*6,r["v1_reason"]])
                continue
            reasons=[]
            for layer,s in d["stages"].items():
                if s.get("reason"):
                    reasons.append(layer+" "+s["reason"])
                if s["gate_passed"] is False:
                    reasons.extend(layer+" "+k for k,v in (s.get("criteria") or {}).items() if v is False)
            buf.append([r["key"],ver,*[gate(d["stages"][l]) for l in ("K","X","M1","M2","M3","ERGO")],", ".join(reasons) or "—"])
    table(lines,["片段","版本","K","X","M1","M2","M3","ERGO","原因 / 未过判据"],buf)
    lines+=["## 静息模型与归一化","",
        "CLoSD 以实际载入 IsaacGym 角色的刚体质量之和归一化，其余来源采用 75.337 kg。无独立身高的演员使用缩放模型网格高度，身高误差门控记为缺少独立观测。两个 pos2 方法共享 000021 骨长与 SMPL-H neutral 方向的解剖姿势假设。Thorax 相对肩中点挂接，足底使用源角色碰撞盒或静息足底表面代理。"]
    table(lines,["片段","版本","演员","质量 kg","高度 m","BW N","BW·H Nm"],[
        [r["key"],v,row["actor_id"],row["mass_kg"],row["height_m"],row["bw_n"],row["bwh_nm"]]
        for r in data["clips"] for v in ("v1","v2") if (row:=r[v])])
    lines+=["## 独立 FK 与实际旋转偏置","",
        "静息、非对称单关节和复合姿态的误差以各自上游 SDK 为参考。位置容差为 0.01 mm，旋转容差为 0.001°。动态恒定项取同钟有效帧上 R_obsᵀR_target 的弦距最小二乘旋转均值，残差取该均值逆乘逐帧相对旋转的测地角。5° 是工程参考值。Head 的已观测旋转由冻结解码器直接传递。"]
    buf=[]
    for name,f in data["independent_fk"].items():
        for b,v in f["segments"].items():
            buf.append([name,b,num(v["position_max_m"]*1000,7),v.get("position_worst"),f'{v["rotation_max_deg"]:.3e}',v["rotation_worst"]])
    table(lines,["身份","体段","FK 最大 mm","位置最差姿态","FK 最大 °","旋转最差姿态"],buf)
    table(lines,["身份","姿态数","90° 注入","180° 注入","左右交换","逆序连乘"],[[k,v["poses"],*[v["negative_controls_max_deg"][f] for f in ("90deg","180deg","left_right","multiplication_order")]] for k,v in data["independent_fk"].items()])
    lines.append("pos2 保留完整源位置掩码。其头部约束使用目标侧颈挂点到可观测头位置的距离，以及静息颈头半径，颈转动自由。前后对照中的 K RMS 沿用冻结计分范围；以下另列纳入头位置的结果。")
    table(lines,["pos2 片段","有效点样本","含头 K RMS mm","头位置有效帧","头位置 p95 mm"],
        [[r["key"],r["v2"]["position_all_observed"]["point_samples"],r["v2"]["position_all_observed"]["rms_mm"],
          r["v2"]["head_position"]["frames"],r["v2"]["head_position"]["p95"]] for r in data["clips"] if "head_position" in r["v2"]])
    table(lines,["片段","体段","有效帧","CONST °","残差 RMS °","残差 p95 °","工程参考"],[
        [r["key"],b,v["frames"],v["const_deg"],v["residual_rms_deg"],v["residual_p95_deg"],
         "，".join(x for x,field in (("恒偏 >5°","const_deg"),("残差 RMS >5°","residual_rms_deg")) if (v[field] or 0)>5) or "—"]
        for r in data["clips"] if r["key"].split("_")[0] not in ("omnicontrol","motionlcm") for b,v in r["rotation"].items()])
    table(lines,["历史同片","体段","v1 恒偏 °","v2 恒偏 °","v1 残差 RMS °","v2 残差 RMS °"],[
        [r["key"],b,old["const_deg"],r["rotation"][b]["const_deg"],old["residual_rms_deg"],r["rotation"][b]["residual_rms_deg"]]
        for r in rows if r["v1"] for b,old in r["v1"]["rotation"].items()])
    lines+=["## 静息及运动骨长","", "单位 mm。静息值比较同名挂点；运动值为同钟有效帧的中位数，差列使用逐帧目标减源。Protocol D 对左右长骨共用标尺，因此保留侧差。"]
    trunk=[r["moving_lengths"]["Pelvis-Thorax"]["delta_target_minus_source_mm"]["median"] for r in rows]
    rest_trunk=[r["anatomy"]["static_lengths"]["Pelvis-Thorax"]["delta_target_minus_source_mm"] for r in rows]
    lines.append(f"按肩中点挂接后，六片的躯干静息差在 {min(rest_trunk):+.2f} 至 {max(rest_trunk):+.2f} mm。运动中逐帧有符号差的片内中位数为 {min(trunk):.2f} 至 {max(trunk):.2f} mm。")
    buf=[]
    for r in data["clips"]:
        for pair,v in r["moving_lengths"].items():
            s=r["anatomy"]["static_lengths"][pair]
            buf.append([r["key"],pair,s["source_mm"],s["target_mm"],s["delta_target_minus_source_mm"],v["frames"],v["source_mm"]["median"],v["target_mm"]["median"],v["delta_target_minus_source_mm"]["median"]])
    table(lines,["片段","骨段","静息源","静息目标","静息差","运动帧","运动源","运动目标","运动差"],buf)
    lines+=["## 源关节与鞋底几何","", "原始源骨长逐帧计算。CLoSD 取原生刚体，CHOIS 取解剖腕，DART 保留独立预测关节。源层差单独计量。"]
    table(lines,["片段","骨段","有效帧","长度均值 mm","SD mm","CV","相对中位数最大漂移 mm"],[
        [r["key"],k,v["frames"],v["mean_mm"],v["bone_length_sd_mm"],num(v["cv"],7),v["max_drift_mm"]]
        for r in data["clips"] for k,v in r["source"]["bones"].items()])
    dart=next(r for r in data["clips"] if r["key"]=="dart_0001")["source"]["prediction_vs_native_fk"]
    lines.append(f"DART 原始预测关节与同帧 SMPL-X FK 的三维距离为均值 {dart['overall']['mean']:.3f} mm，p95 {dart['overall']['p95']:.3f} mm，最大 {dart['overall']['maximum']:.3f} mm。")
    lines+=["","足地几何来自 250 Hz 的 X 鞋底多边形。正净空可来自腾空。鞋底最低顶点在 20 mm 接触带内时跟踪同一材质点，遇时钟缺口、无效帧、顶点更换、离地或源中断即重新分段。COM 越界率仅以活动支撑且可计算的帧为分母。"]
    table(lines,["片段","地面","穿地 p95 mm","正净空 p95 mm","接触段滑移 p95 mm","滑速 p95 m/s","COM 可算帧","COM 越界 %","ERGO 颈可观测帧"],[
        [r["key"],r["v2"]["floor_status"],*[r["v2"].get("foot_geometry",{}).get(k,{}).get("p95") for k in ("penetration_mm","clearance_mm","contact_span_slip_mm","contact_vertex_speed_m_s")],
         r["v2"].get("foot_geometry",{}).get("outside_frames"),r["v2"]["values"].get("X.com_outside_pct"),r["v2"].get("neck_observed_frames")] for r in data["clips"]])
    counts=data["floor_counts"]
    lines.append(f"已声明地面 {counts.get('declared',0)} 片，假定地面 {counts.get('assumed',0)} 片，缺少 X 产物 {counts.get('missing_X',0)} 片。")
    lines+=["## 方法内配对与分层","", "在相同任务、种子、改写及其他固定因子下计算 1−0，再对片段对等权汇总。文本水平的 1 为 consistent，0 为 neutral。"]
    table(lines,["方法","因子","汇总范围","固定项","完整对数"],[[r["method"],r["factor"],r["scope"],json.dumps(r["fixed"],sort_keys=True),r["complete_pairs"]] for r in data["ablations"]])
    table(lines,["方法","条件","变体","文本水平","冒烟片数"],[[r["method"],r["condition"],r["variant"],r["text_level"],r["clips"]] for r in data["factorial_cells"]])
    table(lines,["方法","场景","接触","模态","片数","K 位置中位 mm","X 力中位 BW"],[
        [*r["stratum"],r["roster_n"],r["metrics"]["K.position_rms_mm"]["median"],r["metrics"]["X.force.rms"]["median"]] for r in data["strata"]])
    lines+=["## 访问审计","", "逐尝试比对作业清单、进程退出记录、文件挂载及 strace。完整机器表含每条轨迹的 SHA-256、各尝试和失败的静息构建日志。"]
    table(lines,["回归","结果"],[[v["path"].removeprefix(str(SETUP)+"/"),v["result"]] for v in data["regressions"]])
    lines.append("报告阶段用交付版公共入口重解六片，逐数组核对冒烟落盘的时间、齐次变换、位置掩码、旋转掩码及源分段标记。六片五项均完全一致。")
    if any("skipped" in r["result"] for r in data["regressions"]):
        lines.append("光学全套中的 5 项依赖历史 AnDy 证书索引。回归沙箱未挂载该索引，含读取排除演员的用例按既有 skipif 跳过。全套包含上列两组原生光学测试，计数有重叠。")
    lines.append("静息准备有两次已恢复的失败。CLoSD 初次质量查询使用了当前 IsaacGym 版本缺少的方法；成功构建从已实例化角色读取质量。HumanML 初次隔离环境缺少 evalkit_k_v2.json；加入该只读配置后完成构建。两次失败的轨迹均已计入。")
    a=data["audit"]
    lines.append(f"父 cgroup 使用 MemoryHigh=16 GiB、MemoryMax=18 GiB、MemorySwapMax=0。上限 10 个 worker，每个 worker 单线程，本批内存峰值 {data['resources']['peak_bytes']/(1<<30):.2f} GiB。")
    table(lines,["项目","计数"],list(a["excluded"].items())+[
        ["冒烟尝试",len(a["attempts"])],["数值执行/准备作业",a["numerical_jobs"]],["这些作业的被跟踪进程",a["worker_pids"]],
        ["工作进程未登记文件读取",a["unregistered_worker_opens"]],["静息进程未登记文件读取",a["unregistered_static_reads"]],["静息/工作进程读取 v1",a["calibration_or_worker_v1_reads"]],
        ["报告外 v1 写操作",a["v1_writes"]],["报告 v1 写操作",a["report"]["v1_write_calls"]],["报告未登记 v1 读取",len(a["unexpected_report_v1_paths"])],["报告未登记数据读取",sum(a["unregistered_report_reads"].values())]])
    lines.append("CHOIS 与 PRIMAL 的 SMPL-X 模型来自本地 GRAB 归档的指定模型成员，静息进程仅挂载 SHA-256 符合登记值的模型文件。HumanML 的原始 pickle 以归档粒度校验并反序列化，计算只选取 000021 的第 0 帧。")
    if (REPORT/"report_002_reconciliation.json").exists():
        lines.append("第一次报告重解遇到逐片授权守卫，随后在每片独立子进程安装清单授权。第二次报告对账漏列重解所需的 48 个已冻结演员及共享资产，已逐项核对原清单并更正。所有报告尝试的 strace 均纳入本表。")
    lines.append("审计结果为"+("通过。" if a["passed"] else "失败。"))
    return "\n".join(lines)+"\n"


def report_worker(doc):
    data=collect(doc)
    write(REPORT/"measurements.json",data)


def dart_source_sdk(doc):
    from kineload.evaluation import MEDIA
    clip=doc["clips"]["dart_0001"]
    files={Path(r["path"]).name:r for r in clip["original_files"]}
    model=read(verified(clip["files"][-1]))["static_source"]
    plan=dict(prediction=files["motion.npz"],pose=files["smplx_params.npz"],smplx=model,output=str(REPORT/"dart_source_channels.npz"))
    planfile=REPORT/"dart_source_inputs.json"
    write(planfile,plan)
    script=ROOT/"python/scripts/six_methods_dart_source.py"
    env=MEDIA/"envs/motiogen-dart"
    cmd=["bwrap","--die-with-parent","--unshare-net","--unshare-pid","--tmpfs","/","--tmpfs","/tmp","--proc","/proc","--dev","/dev"]
    for p in ("/bin","/sbin","/lib","/lib64"):
        cmd+=["--symlink",os.readlink(p),p]
    for p in ("/usr","/etc",env,script,files["motion.npz"]["path"],files["smplx_params.npz"]["path"],model["path"]):
        cmd+=["--ro-bind",str(p),str(p)]
    cmd+=["--bind",str(REPORT),str(REPORT),"--chdir",str(REPORT),str(env/"bin/python"),"-B",str(script),str(planfile)]
    subprocess.run(cmd,check=True,env=dict(PATH="/usr/bin:/bin",HOME="/tmp",LD_LIBRARY_PATH=str(env/"lib"),
                                          OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1"))
    return model["path"],str(env)

def orchestrate(doc):
    paths=report_paths(doc)
    model,runtime=dart_source_sdk(doc)
    public_decode_checks(doc)
    from kineload.evaluation import inputs_for
    decoder_mounts={r["path"] for clip in doc["clips"].values() for r in inputs_for(doc,clip)}
    write(REPORT/"allowed_report_files.json",sorted({str(p) for p in paths}|decoder_mounts|{model}))
    write(REPORT/"report_runtimes.json",[runtime])
    write(REPORT/"allowed_v1.json",[str(p) for p in paths if p.is_relative_to(OUT)])
    cmd=["bwrap","--unshare-net","--unshare-pid","--die-with-parent","--tmpfs","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for p in ("/bin","/lib","/lib64","/sbin"):
        cmd.extend(["--symlink",os.readlink(p),p])
    for p in ["/usr","/etc",Path(sys.executable).parent.parent,Path("/home/heinrich/.local/share/uv/python"),
              ROOT/"utils",ROOT/"packages/kineload/src",ROOT/"python/scripts",ROOT/"config",SMOKE_OUT,*paths]:
        cmd.extend(["--ro-bind",str(p),str(p)])
    cmd+=["--bind",str(REPORT),str(REPORT),"--chdir",str(REPORT),sys.executable,"-B",str(Path(__file__).resolve()),"--worker"]
    subprocess.run(cmd,check=True)


def external_report_reads(path, allowed, runtimes):
    from audit_six_methods import OPEN, RESUMED, RESULT, translated
    pending={}
    rejected=[]
    roots=[SMOKE_OUT,Path(sys.executable).parent.parent,Path("/home/heinrich/.local/share/uv/python"),
           *map(Path,runtimes),*(ROOT/rel for rel in ("utils","packages/kineload/src","config","python/scripts"))]
    for line in path.open():
        match=OPEN.match(line.rstrip())
        if match:
            pid,op,args=match.groups()
            if args.endswith("<unfinished ...>"):
                pending[(pid,op)]=args.removesuffix("<unfinished ...>")
                continue
        else:
            match=RESUMED.match(line.rstrip())
            if not match:
                continue
            pid,op,rest=match.groups()
            args=pending.pop((pid,op))+rest
        result=RESULT.search(args)
        if not result or int(result[1])<0 or "O_DIRECTORY" in args or "O_PATH" in args:
            continue
        if not result[2]:
            raise ValueError("unresolved report descriptor")
        p=Path(translated(result[2]))
        if (p.is_relative_to("/media") or p.is_relative_to("/home")) and str(p) not in allowed and not any(p.is_relative_to(root) for root in roots):
            rejected.append(str(p))
    if pending:
        raise ValueError("incomplete report opens")
    return dict(Counter(rejected))


def publish():
    digest=SMOKE_PIN.read_text().strip()
    manifest(str(SMOKE_MANIFEST),digest)
    if read(SMOKE_OUT/"batch_1_complete.json")["manifest"]!=digest:
        raise ValueError("smoke batch incomplete")
    REPORT.mkdir(exist_ok=True)
    # Each report attempt retains its independent trace, including failed attempts.
    trace=REPORT/("report_%03d.trace"%(len(list(REPORT.glob("report_*.trace")))+1))
    cmd=["bwrap","--unshare-net","--die-with-parent","--ro-bind","/","/","--proc","/proc","--dev","/dev","--tmpfs","/tmp",
         "--bind",str(REPORT),str(REPORT),"--chdir",str(REPORT),sys.executable,"-B",str(Path(__file__).resolve()),"--orchestrate"]
    env=dict(HOME="/tmp",PATH="/usr/bin:/bin",PYTHONPATH=":".join(str(ROOT/p) for p in ("packages/kineload/src","utils","python/scripts")),
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    subprocess.run(["strace","-f","-yy","-s","4096","-e","trace=%file,getdents64","-o",str(trace),*cmd],env=env,check=True)
    data=read(REPORT/"measurements.json")
    a=data["audit"]
    reports=[trace_scope(p) for p in sorted(REPORT.glob("report_*.trace"))]
    allow=set(read(REPORT/"allowed_v1.json"))
    bad={p for r in reports for p in r["v1_read_paths"] if p not in allow}
    files=set(read(REPORT/"allowed_report_files.json"))
    unregistered={}
    for t in reports:
        for p,n in external_report_reads(Path(t["path"]),files,read(REPORT/"report_runtimes.json")).items():
            unregistered[p]=unregistered.get(p,0)+n
    a["unregistered_report_reads"]=unregistered
    a.update(report=dict(traces=reports,v1_write_calls=sum(r["v1_write_calls"] for r in reports)),unexpected_report_v1_paths=sorted(bad))
    a["passed"]=not(any(a["excluded"].values()) or bad or unregistered or a["v1_writes"] or a["unregistered_worker_opens"] or a["unregistered_static_reads"] or
                        a["calibration_or_worker_v1_reads"] or any(r["v1_write_calls"] or any(r["excluded"].values()) for r in reports))
    write(REPORT/"acceptance.json",data)
    (REPORT/"acceptance.md").write_text(render(data))
    if not a["passed"]:
        raise ValueError("access reconciliation failed; see acceptance.json")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--orchestrate",action="store_true")
    parser.add_argument("--decode",nargs=3)
    args=parser.parse_args()
    if args.decode:
        key,attempt,ref=args.decode
        verify_public_decode(manifest(str(SMOKE_MANIFEST),SMOKE_PIN.read_text().strip()),key,attempt,json.loads(ref))
    elif args.worker or args.orchestrate:
        doc=manifest(str(SMOKE_MANIFEST),SMOKE_PIN.read_text().strip())
        (report_worker if args.worker else orchestrate)(doc)
    else:
        publish()
