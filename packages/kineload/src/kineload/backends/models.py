"""Explicit prebuilt/template assets; these modes do not claim Protocol D calibration."""

import copy
from pathlib import Path
import numpy as np
from kineload.io import read_ref, asset, write_json, verify


def build_assets(a, manifest, out, domain_ref, protocol):
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import osim, derive_mx
    from motiogen.evalkit.alignment.protocol_d_v2.anatomy import (
        inspect_model,
        scaling_audit,
    )
    from motiogen.evalkit.alignment.protocol_d_v2 import VERSION

    domain = read_ref(domain_ref)
    out = Path(out)
    target = out / "target"
    target.mkdir()
    if a["model_mode"] == "prebuilt_assets":
        if manifest.get("freeze") and manifest.get("mx_receipt"):
            f = read_ref(manifest["freeze"])
            mxdoc = read_ref(manifest["mx_receipt"])
            if (
                f["model"]["path"] != a["mk_osim"]
                or f["mapping"]["path"] != a["canonical_mapping"]
                or mxdoc["model"]["path"] != a["mx_osim"]
                or f["actor_id"] != a["actor_id"]
            ):
                raise ValueError("prebuilt manifest identity mismatch")
            for ref in f["immutable_assets"]:
                verify(ref)
            info = inspect_model(mxdoc["model"], domain)
            if abs(info["total_mass_kg"] - a["effective_mass_kg"]) > 1e-5:
                raise ValueError("prebuilt mass mismatch")
            return (
                manifest["freeze"],
                manifest["mx_receipt"],
                {"mode": "prebuilt_assets", "verification": info},
            )
        mk = asset(a["mk_osim"])
        mx = asset(a["mx_osim"])
        mapping = asset(a["canonical_mapping"])
        att = manifest["head_neck_attachment"]
        verify(att)
        info = inspect_model(mx, domain)
        if abs(info["total_mass_kg"] - a["effective_mass_kg"]) > 1e-5:
            raise ValueError("prebuilt M_X mass does not match ActorSpec")
        frozen = write_json(
            target / "freeze.json",
            dict(
                model=mk,
                mapping=mapping,
                attachment=att,
                variant="subtalar_locked",
                frozen=True,
                version=VERSION,
                actor_id=a["actor_id"],
                protocol=protocol,
                immutable_assets=[mk, mx, mapping, att, domain_ref],
                model_mode="prebuilt_assets",
            ),
        )
        receipt = write_json(
            out / "mx_receipt.json",
            {
                "model": mx,
                "target_mass_kg": a["effective_mass_kg"],
                "geometry_scale_applications_in_MX": 0,
            },
        )
        return (
            frozen,
            receipt,
            {
                "mode": "prebuilt_assets",
                "verification": info,
                "source_receipts": manifest.get("receipts", {}),
            },
        )
    base = manifest["template_model"]
    mapping = read_ref(manifest["template_mapping"])
    att = read_ref(manifest["head_neck_attachment"])
    verify(base)
    anatomy = inspect_model(base, domain)
    scale = (a["height_m"] / anatomy["mesh_height_m"]) if a["height_m"] else 1.0
    o = osim()
    m = o.Model(base["path"])
    factors = {
        m.getBodySet().get(i).getName(): np.full(3, scale)
        for i in range(m.getBodySet().getSize())
    }
    # Override names are symmetric template segment groups with explicit ruler lengths.
    rulers = manifest.get("template_segment_lengths_m", {})
    groups = {
        "femur": ("femur_l", "femur_r"),
        "tibia": ("tibia_l", "tibia_r"),
        "humerus": ("humerus_l", "humerus_r"),
        "radius": ("radius_l", "radius_r", "ulna_l", "ulna_r"),
    }
    for name, length in (a["segment_lengths_override"] or {}).items():
        if name not in groups or name not in rulers:
            raise ValueError("unregistered template segment ruler: " + name)
        for body in groups[name]:
            factors[body] = np.full(3, length / rulers[name])
    scales = o.ScaleSet()
    for b, f in factors.items():
        s = o.Scale()
        s.setSegmentName(b)
        s.setScaleFactors(o.Vec3(*f))
        s.setApply(True)
        scales.cloneAndAppend(s)
    if not m.scale(m.initSystem(), scales, True, -1.0):
        raise RuntimeError("template scaling failed")
    m.printToXML(str(target / "M_K_actor.osim"))
    mk = asset(target / "M_K_actor.osim")
    for spec in mapping["segments"].values():
        body = spec["body"]
        T = np.asarray(spec["local_frame"])
        T[:3, 3] *= factors.get(body, np.full(3, scale))
        spec["local_frame"] = T.tolist()
    for v in att["parameters"].values():
        for i in range(3):
            v[i][3] *= scale
    mapping["m_k_actor"] = mk
    mapping["actor_id"] = a["actor_id"]
    att["m_k_actor"] = mk
    mr = write_json(target / "canonical_mapping.json", mapping)
    ar = write_json(target / "head_neck_attachment.json", att)
    pr = write_json(
        target / "parameter_sources.json",
        {
            "geometry_scale_applications": 1,
            "mode": "template_scaled",
            "scales": {k: v.tolist() for k, v in factors.items()},
        },
    )
    frozen = write_json(
        target / "freeze.json",
        dict(
            model=mk,
            mapping=mr,
            attachment=ar,
            variant="subtalar_locked",
            frozen=True,
            version=VERSION,
            actor_id=a["actor_id"],
            protocol=protocol,
            provenance=pr,
            immutable_assets=[mk, mr, ar, pr, domain_ref],
            model_mode="template_scaled",
        ),
    )
    mx = derive_mx(frozen, out / "model_x", a["effective_mass_kg"])
    return frozen, mx, scaling_audit(base, mk, factors)
