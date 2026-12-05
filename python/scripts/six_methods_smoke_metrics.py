"""Six-method diagnostic measurements on the clocks and masks of the saved layers."""
from collections import defaultdict
import re

import numpy as np
from scipy.spatial.transform import Rotation


def source_bones(points, names, valid):
    from motiogen.evalkit.alignment.s7_formats import HUMANML, PARENTS22, public_names
    aliases = {"Torso":"spine1","Spine":"spine2","Neck":"neck","L_Thorax":"left_collar","R_Thorax":"right_collar",
               "L_Hand":"left_hand","R_Hand":"right_hand"}
    names = [aliases.get(n,n) for n in public_names(names)]
    bones = [(HUMANML[p], HUMANML[j]) for j,p in enumerate(PARENTS22) if p>=0]
    bones.extend((s+"_wrist",s+end) for s in ("left","right") for end in ("_hand","_hand_point"))
    rows = {}
    for a, b in bones:
        if a not in names or b not in names:
            continue
        i, j = names.index(a), names.index(b)
        v = points[:, i] - points[:, j]
        good = valid[:, i] & valid[:, j] & np.isfinite(v).all(1)
        length = 1000 * np.linalg.norm(v[good], axis=1)
        avg = length.mean() if len(length) else 0
        rows[f"{a}-{b}"] = dict(frames=len(length), mean_mm=float(avg) if len(length) else None,
            bone_length_sd_mm=float(length.std()) if len(length) else None,
            cv=float(length.std()/avg) if avg > 0 else None,
            max_drift_mm=float(np.max(abs(length-np.median(length)))) if len(length) else None)
    return rows


def distribution(a):
    a = np.asarray(a)
    a = a[np.isfinite(a)]
    return dict(frames=len(a), mean=float(a.mean()) if len(a) else None, median=float(np.median(a)) if len(a) else None,
                p95=float(np.percentile(a,95)) if len(a) else None, maximum=float(a.max()) if len(a) else None)


def foot_geometry(z):
    p, t = z["polygons"], z["time"]
    good = z["eligible"].astype(bool) & np.isfinite(p).all((1,2,3))
    lowest = p[...,1].min((1,2))
    outside = z["outside"][good]
    outside = outside[np.isfinite(outside)]
    speeds, slips = [], []
    # Track the same material vertex over contiguous contact. A rolling change
    # in contact vertex terminates a span, even when the foot stays in stance.
    for side in range(2):
        sole = p[:,side]
        active = np.where(good[:,None],sole[...,1],np.inf).argmin(1)
        low = sole[np.arange(len(t)),active]
        contact = good & (low[:,1]<=.02)
        intervals = (contact[1:] & contact[:-1] & ~z["source_break"][1:].astype(bool)
                     & (active[1:] == active[:-1]) & np.isclose(np.diff(t),1/250,atol=1e-9,rtol=0))
        lengths = np.linalg.norm(np.diff(low[:,[0,2]],axis=0),axis=1)
        speeds.extend(lengths[intervals]/np.diff(t)[intervals])
        edges = np.diff(np.r_[0, intervals.astype(int), 0])
        for start,end in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
            slips.append(1000*lengths[start:end].sum())
    return dict(penetration_mm=distribution(1000*np.maximum(-lowest[good],0)),
                clearance_mm=distribution(1000*np.maximum(lowest[good],0)),
                strictly_positive_clearance_mm=distribution(1000*lowest[good & (lowest>0)]),
                penetrated_frames=int((good & (lowest<0)).sum()),eligible_frames=int(good.sum()),
                contact_vertex_speed_m_s=distribution(speeds), contact_span_slip_mm=distribution(slips),
                outside_frames=len(outside), outside_pct=float(100*(outside>0).mean()) if len(outside) else None)


def compare_frames(obs, kin):
    from motiogen.evalkit.alignment.core.handoff_contract import CANONICAL_BODIES
    if not np.array_equal(obs["time"],kin["time"]):
        raise ValueError("different native clocks")
    source, target = obs["frames"], kin["target_transforms"]
    accepted = kin["observed"].astype(bool) & (kin["solver_status"]>0)
    rotations, lengths = {}, {}
    for j, name in enumerate(CANONICAL_BODIES):
        ok = accepted & obs["rotation_valid"][:,j]
        if not ok.any():
            rotations[name] = dict(frames=0, const_deg=None, residual_rms_deg=None, residual_p95_deg=None)
            continue
        delta = Rotation.from_matrix(source[ok,j,:3,:3].transpose(0,2,1) @ target[ok,j,:3,:3])
        constant = delta.mean()
        residual = np.rad2deg((constant.inv()*delta).magnitude())
        rotations[name] = dict(frames=int(ok.sum()),const_deg=float(np.rad2deg(constant.magnitude())),
            const_quaternion_xyzw=constant.as_quat().tolist(),
            residual_rms_deg=float(np.sqrt(np.mean(residual**2))),residual_p95_deg=float(np.percentile(residual,95)))
    pairs = [("Pelvis","Thorax")] + [(s+a,s+b) for s in "LR" for a,b in
             [("Thigh","Shank"),("Shank","Foot"),("UpperArm","Forearm"),("Forearm","Hand")]]
    for a,b in pairs:
        i,j = [CANONICAL_BODIES.index(n) for n in (a,b)]
        ok = accepted & obs["position_valid"][:,i] & obs["position_valid"][:,j]
        src,tgt = [1000*np.linalg.norm(x[ok,i,:3,3]-x[ok,j,:3,3],axis=1) for x in (source,target)]
        lengths[a+"-"+b] = dict(frames=int(ok.sum()),source_mm=distribution(src),target_mm=distribution(tgt),
                                delta_target_minus_source_mm=distribution(tgt-src))
    return rotations,lengths


def paired(rows, roster):
    """Condition contrasts within task/seed/paraphrase and fixed settings."""
    specs = defaultdict(set)
    def factors(r):
        values = dict(r["condition_settings"])
        if r["method"] == "primal":
            variant = {k:int(v) for k,v in re.findall(r"(ground|reproject|inertialize)([01])",r["variant"])}
            declared = {key:values[name] for key,name in (("ground","ground_snap"),("reproject","reprojection"),
                                                          ("inertialize","inertialization"))}
            if declared != variant:
                raise ValueError("PRIMAL variant/settings mismatch")
            values = declared
        if r.get("text_level"):
            values["text_condition"] = int(r["text_level"]=="consistent")
        return values
    for row in roster:
        specs[row["method"]].add(tuple(sorted(factors(row).items())))
    output = []
    marginals = defaultdict(lambda: {"pairs":0,"strata":0,"metrics":defaultdict(list)})
    def summarize(values):
        result = distribution(values)
        result["finite_pairs"] = result.pop("frames")
        return result
    for method,cells in sorted(specs.items()):
        selected = [r for r in rows if r["method"]==method]
        for cell in sorted(cells):
            for field,value in cell:
                high = dict(cell)
                if value != 0:
                    continue
                high[field] = 1
                if tuple(sorted(high.items())) not in cells:
                    continue
                pairs = defaultdict(dict)
                for row in selected:
                    f = factors(row)
                    if any(f[k]!=v for k,v in cell if k!=field):
                        continue
                    key = (row["task"],row["seed"],row.get("paraphrase"),row.get("scenario"))
                    if f[field] in pairs[key]:
                        raise ValueError(f"duplicate ablation arm {method} {key}")
                    pairs[key][f[field]] = row
                both = [(p[0],p[1]) for p in pairs.values() if 0 in p and 1 in p]
                metrics = defaultdict(list)
                for lo,hi in both:
                    for k in lo["values"].keys() & hi["values"].keys():
                        a,b = lo["values"][k],hi["values"][k]
                        if a is not None and b is not None:
                            metrics[k].append(b-a)
                pooled = marginals[method,field]
                pooled["strata"] += 1
                pooled["pairs"] += len(both)
                for k,v in metrics.items():
                    pooled["metrics"][k].extend(v)
                output.append(dict(method=method, factor=field, scope="within_fixed_settings",fixed={k:v for k,v in cell if k!=field},
                                   complete_pairs=len(both),metrics={k:summarize(v) for k,v in metrics.items()}))
    for (method,field),pooled in marginals.items():
        if pooled["strata"]>1:
            output.append(dict(method=method,factor=field,scope="pooled_complete_pairs",fixed={},complete_pairs=pooled["pairs"],
                               metrics={k:summarize(v) for k,v in pooled["metrics"].items()}))
    return output
