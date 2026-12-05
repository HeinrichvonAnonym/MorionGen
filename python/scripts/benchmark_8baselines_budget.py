"""Estimate resource requirements from Dev receipts and header-only clip durations."""
from pathlib import Path
from benchmark_8baselines_phase0 import OUT, publish, read, ref

DEV = Path("/home/heinrich/MorionGen-kineload-runs")
EXAMPLES = {"rot6": "smoke_unwrap_rot6_retry2", "pos2": "demo_dev_007_pos2"}


def sample(folder):
    ledger = read(folder / "run_ledger.json")
    config = read(folder / "run_config.json")
    stages = {k: v["wall_seconds"] for k, v in ledger["stages"].items()
              if not k.startswith("ergo") and v["status"] == "ok"}
    groups = dict(retained_bytes=0, traces_bytes=0, scratch_bytes=0)
    for f in folder.rglob("*"):
        if f.is_symlink() or not f.is_file():
            continue
        name = f.relative_to(folder)
        if name.parts[0] == "tmp":
            bucket = "scratch_bytes"
        elif f.suffix == ".trace":
            bucket = "traces_bytes"
        else:
            bucket = "retained_bytes"
        groups[bucket] += f.stat().st_size
    frames = ledger["stages"]["kinematics"]["data"]["frames"]
    return dict(stages_seconds=stages, frames=frames, duration_s=frames/config["motion"]["fps"],
                ledger=ref(folder / "run_ledger.json"), peak_RAM_bytes=ledger["runtime"]["memory_peak_bytes"],
                **groups)


def forecast(clips):
    samples = {rep: sample(DEV / name) for rep, name in EXAMPLES.items()}
    worker_seconds = retained = traces = max_clip_bytes = 0
    for c in clips:
        s = samples[c["representation"]]
        scale = c["duration_s"] / s["duration_s"]
        for stage, seconds in s["stages_seconds"].items():
            if c["external_channels"] and (stage == "x" or stage.startswith(("m1_", "m2_"))):
                continue
            factor = scale
            if stage.endswith(".prepare"):
                factor = 1
            if stage == "kinematics":
                factor = c["frames"] / s["frames"]
            worker_seconds += seconds * factor
        # Conservatively retain an entire scaled Dev run, even for unsupported branches.
        retained += s["retained_bytes"] * max(1, scale)
        traces += s["traces_bytes"] * max(1, scale)
        max_clip_bytes = max(max_clip_bytes, max(1, scale) * sum(s[k] for k in
                             ("retained_bytes", "traces_bytes", "scratch_bytes")))
    return dict(samples=samples, clips=len(clips), worker_hours=worker_seconds/3600,
                assumptions=["Conditional estimate for the registered corpus after blockers are resolved.",
                             "Budget all PRIMAL variants at full rot6 cost; CHOIS uses K and M3.",
                             "K scales by native frame count, other numerical stages by duration; preparation is fixed.",
                             "Measured sequential Dev timings; 60–85% parallel efficiency is a planning assumption.",
                             "File bytes include native outputs and access logs; traces measured separately. Entire Dev size per duration is conservative.",
                             "Additional scratch allowance equals one largest projected whole run per concurrent worker; 25% disk contingency. Transient high-water usage and HDD contention are unmeasured."],
                retained_GiB=retained/2**30, strace_GiB=traces/2**30,
                scenarios={str(w): dict(wall_hours=[worker_seconds/(3600*w*e) for e in (.85, .60)],
                                scratch_allowance_GiB=w*max_clip_bytes/2**30,
                                peak_disk_GiB=1.25*(retained+traces+w*max_clip_bytes)/2**30)
                           for w in (10, 12)})


if __name__ == "__main__":
    publish(OUT / "resource_estimate.json", forecast(read(OUT / "roster.json")["clips"]))
