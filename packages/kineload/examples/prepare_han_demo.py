"""Prepare explicit inputs for the single authorized s001 walk demo; never traverse held-outs."""

import json
from pathlib import Path
from kineload.io import asset, read_json, write_json
from kineload.security import deny_name, ForbiddenPath

DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
PHASE = DISK / "outputs/20261202_protocol_d_v2/phase1_JlUWVZtJ"
HERE = Path(__file__).resolve().parent


def main():
    regref = asset(PHASE / "han_registration.json")
    reg = read_json(regref["path"])
    a = next(a for a in reg["actors"] if a["actor_id"] == "han/s001")
    actorreg = {**reg, "actors": [a]}
    motion = "s001_20220513_walk_1"
    row = next(r for r in a["motions"] if r["motion_id"] == motion)
    record = read_json(row["record"]["path"])
    shoe = asset(PHASE / "han__s001/X_Tip/new/shoe_attachment.json")
    manifest = {
        "schema": "kineload-actor-assets-v1",
        "actor_id": "han/s001",
        "source_registration": regref,
        "model_contract": reg["model_contract"],
        "shoe_geometry": shoe,
    }
    dest = HERE / "han_s001_assets.json"
    write_json(dest, manifest)
    forensics = DISK / "outputs/20261128_s6_outlier_forensics/audit_registration.json"
    paths = {str(dest), regref["path"], record["source"]["path"], str(forensics)}
    queue = []
    seen = set()
    selected = [motion] + [
        r["motion_id"] for r in a["motions"] if r["role"] == "calibration"
    ]

    def collect(v):
        if isinstance(v, dict):
            if "path" in v and isinstance(v["path"], str) and v["path"].startswith("/"):
                p = v["path"]
                try:
                    deny_name(p)
                except ForbiddenPath:
                    return
                # Cross-actor evidence is neither opened nor resolved.
                import re

                if re.search(r"s00[2-7]|han__s00[2-7]|han_s00[2-7]", p):
                    return
                allowed = (
                    "s001" in p
                    or p.startswith("/home/heinrich/")
                    or "/evalkit_rom_v1/" in p
                )
                if not allowed:
                    return
                if p.endswith(".json"):
                    paths.add(p)
                    if p not in seen:
                        queue.append(p)
                        seen.add(p)
                elif any(m in p for m in selected) or not any(
                    r["motion_id"] in p for r in a["motions"]
                ):
                    paths.add(p)
            for k, w in v.items():
                if k in ("actors", "models") and isinstance(w, list):
                    for x in w:
                        if (
                            isinstance(x, dict)
                            and x.get("actor_id", x.get("actor", "han/s001"))
                            != "han/s001"
                        ):
                            continue
                        collect(x)
                else:
                    collect(w)
        elif isinstance(v, list):
            for x in v:
                collect(x)

    collect(actorreg)
    collect(shoe)
    while queue:
        p = queue.pop()
        if "/config/" in p:
            continue  # Config imports are bound read-only as a separate source tree.
        collect(read_json(p))
    for name in ("FBLSmodel.osim", "Mortensen2018.osim"):
        p = (
            DISK
            / "third_party_models"
            / ("fbls" if name.startswith("FBLS") else "mortensen2018")
            / name
        )
        paths.add(str(p))
    # Only the four selected C3D source files are mounted.
    for row in a["motions"]:
        if row["motion_id"] in selected:
            m = read_json(row["record"]["path"])
            paths.add(m["source"]["path"])
    cfg = {
        "actor": {
            "actor_id": "han/s001",
            "mass_kg": 69.86,
            "mass_source": "measured",
            "height_m": 1.68,
            "height_source": "Han force registration",
            "model_mode": "calibrate_protocol_d_v2",
            "calibration_motions": selected[1:],
            "asset_manifest": str(dest),
            "extensions": {"cohort": "han_optical"},
        },
        "motion": {
            "motion_id": motion,
            "source_path": record["source"]["path"],
            "source_format": "c3d",
            "has_head_rotation": True,
            "fps": 250.0,
            "up_axis": "Y",
            "support_regime": "ground_only",
            "impact_regime": "routine",
        },
        "runtime": {"workers": 1, "read_paths": sorted(paths)},
    }
    write_json(HERE / "han_s001_walk.json", cfg)
    print("Declared read files:", len(paths))


if __name__ == "__main__":
    main()
