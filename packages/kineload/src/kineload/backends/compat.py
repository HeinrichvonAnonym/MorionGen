from pathlib import Path
import numpy as np
from kineload.io import write_json, asset, read_ref


def m1(job):
    from motiogen.evalkit.alignment.core.s8_core2a_propagation import resample
    from .pelvis import unwrap_pelvis_coordinates, m1_pelvis_model
    from motiogen.evalkit.alignment.m1_opencap_metrics import lowpass_sos10

    prep = job["inputs"]["kinematics"]
    xr = job["inputs"]["x"]
    out = Path(job["stage_dir"]) / "kineload" / job["config"]["motion"]["motion_id"]
    out.mkdir(parents=True)
    with np.load(prep["k"]["path"], allow_pickle=False) as z:
        k = {n: z[n] for n in z.files}
    with np.load(xr["arrays"]["path"], allow_pickle=False) as z:
        x = {n: z[n] for n in z.files}
    t = k["time"]
    valid = k["observed"] & np.isfinite(k["q"]).all(1)
    continuous_q, unwrap = unwrap_pelvis_coordinates(
        k["q"], k["coordinate_names"], k["source_break"], valid
    )
    grid = np.arange(int(np.ceil(t[0] * 100)), int(np.floor(t[-1] * 100)) + 1) / 100.0
    q = resample(
        t, continuous_q, valid, k["source_break"], grid
    )
    if not np.isfinite(q).all():
        raise ValueError(
            "M1 requires a contiguous finite coordinate support; no gap filling"
        )
    samples = {"native": continuous_q[valid], "resampled_100hz": q}
    # M1 already refuses multi-segment dynamics. Never probe its whole-trial
    # filter across a source break while preparing that refusal.
    if not np.any(k["source_break"][1:]):
        samples["filtered_100hz"] = lowpass_sos10(q, cutoff=10.0, fs=100.0)
    runtime_model = m1_pelvis_model(
        read_ref(prep["mx"])["model"], out / "M1_runtime.osim",
        k["coordinate_names"], unwrap, samples,
    )
    unwrap["pelvis_model_relaxation_applied"] = runtime_model["relaxation_applied"]
    np.savez_compressed(
        out / "native.npz",
        source_time=grid,
        source_q=q,
        time=x["time"],
        eligible=x["eligible"],
        gold_lp10=x["wrench_6d"],
    )
    np.savez_compressed(
        out / "predictions.npz",
        minimum_joint_moment_temporal_0_0001=x["wrench_6d"],
        **{"minimum_joint_moment_temporal_0.0001": x["wrench_6d"]}
    )
    write_json(
        out / "native.json",
        {
            "arrays": asset(out / "native.npz"),
            "mass": prep["mass_kg"],
            "height": prep["effective_height_m"],
            "condition": "kineload",
            "variant": job["config"]["motion"]["impact_regime"],
            **unwrap,
            "pelvis_runtime_model": runtime_model,
        },
    )
    write_json(out / "prediction.json", {"arrays": asset(out / "predictions.npz")})
    return {
        "directory": str(out),
        **unwrap,
        "pelvis_runtime_model": runtime_model,
        "mounts": [
            {
                "source": job["stage_dir"],
                "target": "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261130_s8_core2b_opencap_confirmation",
            }
        ],
    }


def m2(job):
    from kineload.io import read_ref

    prep = job["inputs"]["kinematics"]
    out = Path(job["stage_dir"])
    f = read_ref(prep["freeze"])
    doc = {
        "actors": [
            {
                "actor_id": job["config"]["actor"]["actor_id"],
                "mass_kg": prep["mass_kg"],
                "height_m": prep["effective_height_m"],
                "model": f["model"],
            }
        ],
        "records": [],
    }
    write_json(out / "registration.json", doc)
    return {
        "mounts": [
            {
                "source": str(out / "registration.json"),
                "target": "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261129_s8_core1_han_force_audit_and_closure/registration.json",
            }
        ]
    }


def m3(job):
    cache = Path(job["stage_dir"]) / "model_cache"
    cache.mkdir()
    return {
        "mounts": [
            {
                "source": str(cache),
                "target": "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen/outputs/20261202_m2_m3_upper_validation/m3_hyoid/model_cache",
                "writable": True,
            }
        ]
    }
