"""Prepare exactly two authorized Han Dev *format exports*, not model samples."""

from pathlib import Path
from kineload.io import asset, read_ref, write_json
from kineload.specs import RunConfig

DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
PHASE = DISK / "outputs/20261202_protocol_d_v2/phase1_JlUWVZtJ"
HERE = Path(__file__).resolve().parent


def main():
    panel_ref = asset(PHASE / "panel.json")
    group = next(
        g for g in read_ref(panel_ref)["actors"] if g["actor_id"] == "han/s001"
    )
    window = next(w for w in group["windows"] if w["window_id"] == "h001")
    assert (
        window["role"] == "validation" and window["motion_id"] == "s001_20220513_walk_1"
    )
    fref = asset(PHASE / "han__s001/target/freeze.json")
    mxref = asset(PHASE / "han__s001/model_x/receipt.json")
    frozen, mx = read_ref(fref), read_ref(mxref)
    base = read_ref(asset(HERE / "han_s001_assets.json"))
    manifest = {
        "schema": "kineload-actor-assets-v1",
        "actor_id": "han/s001",
        "freeze": fref,
        "mx_receipt": mxref,
        "model_contract": base["model_contract"],
        "head_neck_attachment": frozen["attachment"],
        "shoe_geometry": base["shoe_geometry"],
        "receipts": {"source": "frozen Protocol D v2 Phase 1; no recalibration"},
    }
    manifest_ref = write_json(HERE / "han_s001_format_assets.json", manifest)
    refs = [
        fref,
        mxref,
        mx["model"],
        base["model_contract"],
        frozen["attachment"],
        base["shoe_geometry"],
        manifest_ref,
        *frozen["immutable_assets"],
    ]
    paths = {r["path"] for r in refs}
    paths.add(str(DISK / "third_party_models/fbls/FBLSmodel.osim"))
    paths.add(
        str(DISK / "outputs/20261128_s6_outlier_forensics/audit_registration.json")
    )
    conversions = read_ref(group["source_conversion"])["records"]
    for method, representation in (("ardy", "rot6"), ("motionlcm", "pos2")):
        route = "h001_" + method
        conversion_ref = next(
            r
            for r in conversions
            if r["path"].endswith("/" + route + "/conversion.json")
        )
        conversion = read_ref(conversion_ref)
        assert conversion["actor_id"] == "han/s001" and conversion["route"] == route
        assert conversion["historical_exact_input"] is False
        files = conversion["native_inputs"]
        source = next(r["path"] for r in files if r["path"].endswith("/motion.npz"))
        read_paths = paths | {r["path"] for r in files}
        if representation == "rot6":
            read_paths.add(
                str(DISK / "third_party_models/mortensen2018/Mortensen2018.osim")
            )
        config = {
            "actor": {
                "actor_id": "han/s001",
                "mass_kg": 69.86,
                "mass_source": "measured",
                "height_m": 1.68,
                "height_source": "Han force registration",
                "model_mode": "prebuilt_assets",
                "mk_osim": frozen["model"]["path"],
                "mx_osim": mx["model"]["path"],
                "canonical_mapping": frozen["mapping"]["path"],
                "asset_manifest": manifest_ref["path"],
                "extensions": {"cohort": "han_optical"},
            },
            "motion": {
                "motion_id": route,
                "source_path": source,
                "source_format": representation,
                "has_head_rotation": representation == "rot6",
                "fps": 20.0,
                "up_axis": "Y",
                "support_regime": "ground_only",
                "impact_regime": "routine",
                "extensions": {
                    "input": {"adapter": method, "files": files},
                    "source_provenance": {
                        "kind": "existing_Dev_optical_observation_format_export",
                        "is_model_inference_sample": False,
                        "panel": panel_ref,
                        "conversion": conversion_ref,
                        "window": window,
                        "frames": conversion["frames"],
                    },
                },
            },
            "modules": [
                {"module_id": name, "family": family}
                for name, family in (
                    ("m1_lower80_v1", "M1"),
                    ("m2_lumbar324_v1", "M2"),
                    ("m3_cervical72_v1", "M3"),
                    ("ergo_rula_reba_v1", "ERGO"),
                )
            ],
            "runtime": {"workers": 1, "read_paths": sorted(read_paths)},
        }
        if representation == "pos2":
            config["modules"][2][
                "config_path"
            ] = "/kineload-l4-unavailable/m3-config.json"
        result = RunConfig.from_dict(config)
        ref = write_json(
            HERE / ("han_s001_" + representation + "_demo.json"), result.to_dict()
        )
        print(ref["path"], "declared input files:", len(read_paths))


if __name__ == "__main__":
    main()
