"""Frozen numerical calls plus task-local I/O. No historical stage runners are invoked."""

import json
from pathlib import Path
import numpy as np
from kineload.io import asset, read_json, read_ref, write_json, verify
from .inputs import decode


def prepare(job):
    from motiogen.evalkit.alignment.protocol_d_v2.calibration import (
        calibrate,
        derive_mx,
        osim,
    )
    from motiogen.evalkit.alignment.protocol_d_v2.anatomy import (
        inspect_model,
        scaling_audit,
        native_agreement,
    )
    from motiogen.evalkit.alignment.protocol_d_v2.capability import (
        AnatomicalFixedActorSolver,
    )
    from motiogen.evalkit.alignment.core.k2_fixed_actor import FixedCapability
    from motiogen.evalkit.alignment.protocol_d_v2_phase1.kinematics import solve_routes
    from motiogen.evalkit.alignment.protocol_d_v2.evaluation import metrics

    cfg = job["config"]
    a = cfg["actor"]
    motion = cfg["motion"]
    out = Path(job["stage_dir"])
    out.mkdir()
    o = osim()
    manifest = read_json(a["asset_manifest"])
    source = None
    domain_ref = manifest["model_contract"]
    domain = read_ref(domain_ref)
    protocol = asset(
        Path(cfg["runtime"]["akx_root"])
        / "config/evalkit_osim_alignment_v1/protocol_d_v2.json"
    )
    if "source_registration" in manifest:
        original = manifest["source_registration"]
        reg = read_ref(original)
        reg["actors"] = [r for r in reg["actors"] if r["actor_id"] == a["actor_id"]]
        if len(reg["actors"]) != 1:
            raise ValueError("actor missing from source registration")
        regref = write_json(out / "source_registration.json", reg)
        if a["actor_id"].startswith("han/"):
            from motiogen.evalkit.alignment.han_projection_source import (
                HanProjectionSource,
            )

            source = HanProjectionSource(
                regref, a["actor_id"], out / "source_access.jsonl"
            )
        else:
            from motiogen.evalkit.alignment.projection_sources_v3 import (
                DevelopmentSource,
            )

            source = DevelopmentSource(
                regref, a["actor_id"], out / "source_access.jsonl"
            )
    if a["model_mode"] == "calibrate_protocol_d_v2":
        if source is None:
            raise ValueError("registered calibration source required")
        expected = sorted(
            m for m, r in source.access.rows.items() if r["role"] == "calibration"
        )
        if sorted(a["calibration_motions"]) != expected:
            raise ValueError("exact frozen calibration motions required")
        records = [source.load(m) for m in expected]
        frozen = calibrate(source, records, out / "target", protocol)
        del records
        mx = derive_mx(frozen, out / "model_x", a["effective_mass_kg"])
        f = read_ref(frozen)
        sources = read_ref(f["provenance"])
        scale_receipt = scaling_audit(
            asset(out / "target/registered_base.osim"), f["model"], sources["scales"]
        )
    else:
        from .models import build_assets

        frozen, mx, scale_receipt = build_assets(a, manifest, out, domain_ref, protocol)
        f = read_ref(frozen)
    mxdoc = read_ref(mx)
    if source is not None:
        source.enable_evaluation(frozen)
    anatomy = inspect_model(f["model"], domain)
    anatomy["native_agreement"] = native_agreement(f["model"], mxdoc["model"], domain)
    if not anatomy["native_agreement"]["passed"]:
        raise ValueError("M_K/M_X geometry or native FK mismatch")
    anatomy["effective_mass_kg"] = a["effective_mass_kg"]
    anatomy["height_observation_m"] = a["height_m"]
    anatomy["height_used_in_frozen_calibration"] = False
    anatomy["height_relative_error"] = (
        None
        if a["height_m"] is None
        else (anatomy["mesh_height_m"] - a["height_m"]) / a["height_m"]
    )
    anatomy["gate"] = {
        "structural_passed": anatomy["native_agreement"]["passed"]
        and not anatomy["contract_issues"]
        and all(b["inertia_valid"] for b in anatomy["bodies"]),
        "height_passed": (
            None
            if a["height_m"] is None
            else abs(anatomy["height_relative_error"]) <= 0.05
        ),
    }
    write_json(out / "anatomy.json", anatomy)
    write_json(out / "scaling_receipt.json", scale_receipt)
    import importlib

    module, func = job["input_backend"].split(":")
    adapter = getattr(importlib.import_module(module), func)
    input_ref = asset(motion["source_path"])
    record = adapter(motion, source)
    np.savez_compressed(
        out / "observations.npz",
        **{k: v for k, v in record.items() if isinstance(v, np.ndarray)}
    )
    solver_ref = asset(
        Path(cfg["runtime"]["akx_root"])
        / "config/evalkit_osim_alignment_v1/s6_projection_v3_3.json"
    )
    cap = FixedCapability(
        a["actor_id"],
        "C",
        frozen,
        domain_ref,
        solver_ref,
        frozen["sha256"],
        tuple([frozen, domain_ref, solver_ref, *f.get("immutable_assets", [])]),
        (motion["motion_id"],),
    )
    method = "ardy" if motion["source_format"] != "pos2" else "motionlcm"
    if motion["source_format"] == "pos2" and a["extensions"].get("static_identity") == "humanml":
        from .static_positions import StaticPositionSolver
        solver = StaticPositionSolver(cap, method)
    else:
        solver = AnatomicalFixedActorSolver(cap, method)
    arr = solve_routes(
        solver, [record], [motion["motion_id"]], actor=a["actor_id"], label="kineload K"
    )[0]
    names = solver.projector.fk.names
    solver.close()
    arr["coordinate_names"] = np.asarray(names)
    np.savez_compressed(out / "kinematics.npz", **arr)
    k_metrics = metrics(record, arr["target_transforms"], arr["solver_status"])
    if source is not None:
        source.verify_inputs()
    verify(input_ref)
    return dict(
        freeze=frozen,
        mx=mx,
        model_contract=domain_ref,
        anatomy=asset(out / "anatomy.json"),
        scaling=asset(out / "scaling_receipt.json"),
        k=asset(out / "kinematics.npz"),
        observations=asset(out / "observations.npz"),
        metrics=k_metrics,
        effective_height_m=a["height_m"] or anatomy["mesh_height_m"],
        mass_kg=a["effective_mass_kg"],
        input_sha256=input_ref["sha256"],
        frames=len(record["time"]),
        model_mode=a["model_mode"],
    )


def x(job):
    from .pelvis import unwrap_pelvis_coordinates, runtime_pelvis_model
    from motiogen.evalkit.alignment.core.target_kinematics import TargetFK
    from motiogen.evalkit.alignment.core.s8_core2a_native import NativeDemand
    from motiogen.evalkit.alignment.core.s8_core2a_propagation import (
        native_trajectory,
        resample,
        shoe_geometry,
    )
    from motiogen.evalkit.alignment.core.s8_core2a_math import lowpass
    from motiogen.evalkit.alignment.core.s8_core2a_v3_predict import predict_arrays, key
    from motiogen.evalkit.alignment.core.s8_core2a_v2_inputs import audit
    from x_tipping_v2_geometry import residuals, signed_distance
    from x_tipping_run import demand_grid

    cfg = job["config"]
    out = Path(job["stage_dir"])
    out.mkdir()
    prep = job["inputs"]["kinematics"]
    verify(prep["k"])
    model = read_ref(prep["mx"])
    domain = read_ref(prep["model_contract"])
    fk = TargetFK(model["model"], domain)
    with np.load(prep["k"]["path"], allow_pickle=False) as nz:
        z = {k: nz[k] for k in nz.files}
    t = z["time"]
    q = z["q"]
    valid = z["observed"] & np.isfinite(q).all(1)
    br = z["source_break"]
    q, unwrap = unwrap_pelvis_coordinates(q, z["coordinate_names"], br, valid)
    runtime_model = runtime_pelvis_model(model["model"], out / "M_X_runtime.osim")
    manifest = read_json(cfg["actor"]["asset_manifest"])
    shoe = read_ref(manifest["shoe_geometry"])
    # Shoe geometry is calibrated on this actor, never drawn from another actor.
    if "actors" in shoe:
        shoe = next(
            a for a in shoe["actors"] if a["actor_id"] == cfg["actor"]["actor_id"]
        )
    local = {k: np.asarray(v) for k, v in shoe["local_vertices_calcn"].items()}
    engine = NativeDemand(runtime_model["model"]["path"], fk.names)
    raw, failures = native_trajectory(engine, q, t, valid, br)
    pol, active, clearance = shoe_geometry(
        raw["foot_origin"], raw["foot_rotation"], local
    )
    grid = np.arange(int(np.ceil(t[0] * 250)), int(np.floor(t[-1] * 250)) + 1) / 250.0
    good = (
        valid
        & np.isfinite(raw["required"]).all(1)
        & np.isfinite(raw["joint_moments"]).all((1, 2))
    )
    g = {
        k: (demand_grid if k in ("required", "joint_moments") else resample)(
            t, raw[k], good, br, grid
        )
        for k in ("required", "joint_moments", "joint_points", "COM")
    }
    g["polygons"] = resample(t, pol, good, br, grid)
    g["optical_contact"] = g["polygons"][:, :, :, 1].min(2) <= 0.02
    support = (
        np.isfinite(g["polygons"]).all((1, 2, 3))
        & np.isfinite(g["required"]).all(1)
        & np.isfinite(g["joint_moments"]).all((1, 2))
    )
    g.update(
        time=grid,
        foot_subtree=engine.foot_subtree,
        optical_valid=np.isfinite(g["polygons"]).all((1, 2, 3)),
        evaluation_support=support,
    )
    # Reset the temporal kernel and filters at every original source boundary.
    segment_id = np.full(len(grid), -1, int)
    bounds = np.unique(np.r_[0, np.flatnonzero(br), len(t)])
    for sid, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        segment_id[(grid >= t[lo] - 1e-9) & (grid <= t[hi - 1] + 1e-9)] = sid
    support &= segment_id >= 0
    configurations = [("minimum_joint_moment_temporal", 0.0001)]
    wrench = np.full((len(grid), 2, 6), np.nan)
    diagnostics = []
    for sid in sorted(set(segment_id) - {-1}):
        ids = np.flatnonzero(segment_id == sid)
        part = {k: (v if k == "foot_subtree" else v[ids]) for k, v in g.items()}
        part["required"], edge = lowpass(
            part["required"], part["evaluation_support"], 10.0
        )
        part["joint_moments"] = lowpass(
            part["joint_moments"], part["evaluation_support"], 10.0
        )[0]
        g["required"][ids] = part["required"]
        g["joint_moments"][ids] = part["joint_moments"]
        pred, detail = predict_arrays(
            part,
            prep["mass_kg"],
            prep["effective_height_m"],
            configurations=configurations,
            mu=0.8,
            f_floor=0.005,
        )
        wrench[ids] = pred[key(*configurations[0])]
        diagnostics.append(detail)
    diag = {"segments": diagnostics, "source_segment_count": len(diagnostics)}
    declared = cfg["x"]["external_loads"]
    measured = [l for l in declared if l["kind"] == "foot_grf_measured"]
    if len(measured) > 1:
        raise ValueError("v1 accepts one bilateral measured-foot channel")
    if measured:
        load = measured[0]
        if (
            load["frame"] != "ground"
            or load["params"].get("moment_origin", "world_origin") != "world_origin"
        ):
            raise ValueError("measured v1 loads require ground/world_origin")
        with np.load(load["source_path"], allow_pickle=False) as m:
            if m["wrench_6d"].shape != (len(m["time"]), 2, 6):
                raise ValueError("measured wrenches must be (N,2,6), left/right")
            wrench = resample(
                m["time"],
                m["wrench_6d"],
                m["valid"].astype(bool),
                m["source_break"].astype(bool),
                grid,
            )
    support &= np.isfinite(wrench).all((1, 2))
    # Keep full-duration forces for frozen interpolation. Only the scoring mask
    # changes: explicit upstream windows take precedence over the default trim.
    from .eligibility import score_eligibility

    verify(prep["observations"])
    upstream = None
    with np.load(prep["observations"]["path"], allow_pickle=False) as observations:
        if "eligible" in observations:
            values = resample(
                observations["time"],
                observations["eligible"].astype(float),
                np.ones(len(observations["time"]), bool),
                observations["source_break"],
                grid,
            )
            # Interpolated support is eligible only when both bracketing samples
            # are eligible; gaps and source boundaries never become observations.
            upstream = np.isclose(values, 1.0, rtol=0, atol=1e-12)
    support, eligibility = score_eligibility(
        support, segment_id, 250.0, cfg["x"]["edge_trim_seconds"], upstream
    )
    if not support.any():
        raise ValueError("no eligible X scoring frames after upstream/edge masking")
    constraints = audit(wrench, g["polygons"], g["optical_contact"], support)
    tip = residuals(
        g["required"], wrench, g["COM"], prep["mass_kg"], prep["effective_height_m"]
    )
    outside = np.full(len(grid), np.nan)
    for i in np.flatnonzero(support & g["optical_contact"].any(1)):
        outside[i] = signed_distance(
            g["polygons"][i, g["optical_contact"][i]][:, :, [0, 2]].reshape(-1, 2),
            g["COM"][i, [0, 2]],
        )
    q250 = resample(t, q, valid, br, grid)
    source_break_250 = np.zeros(len(grid), bool)
    for stamp in t[br]:
        idx = int(np.searchsorted(grid, stamp))
        if idx < len(grid):
            source_break_250[idx] = True
    np.savez_compressed(
        out / "external_loads.npz",
        time=grid,
        wrench_6d=wrench,
        eligible=support,
        source_break=source_break_250,
        q=q250,
        coordinate_names=z["coordinate_names"],
        polygons=g["polygons"],
        required=g["required"],
        outside=outside,
        **{"xtip_" + k: v for k, v in tip.items()}
    )
    stats = {
        k: {
            "rms": float(np.sqrt(np.mean(np.asarray(v)[support] ** 2))),
            "p95": float(np.percentile(np.asarray(v)[support], 95)),
        }
        for k, v in tip.items()
    }
    return dict(
        arrays=asset(out / "external_loads.npz"),
        **unwrap,
        pelvis_runtime_model=runtime_model,
        constraints=constraints,
        diagnostics=diag,
        native_failures=failures,
        eligible_frames=int(support.sum()),
        frames=len(grid),
        total_frames=len(grid),
        edge_trim_seconds=cfg["x"]["edge_trim_seconds"],
        eligibility=eligibility,
        x_tip={
            "metrics": stats,
            "com_outside_frames": int(np.sum(support & (outside > 0))),
            "threshold_status": "not_classified_without_matching_frozen_score_registration",
        },
        injected=[l for l in declared if l["kind"] != "zero_foot"],
        kernel_ref={
            "kernel": cfg["x"]["kernel"],
            "version": cfg["x"]["version"],
            "load_mode": "foot_grf_measured" if measured else "foot_grf_predicted",
        },
    )
