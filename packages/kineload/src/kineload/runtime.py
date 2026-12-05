"""Clean process entry, cgroup budget, mount allowlist and disposable fork worker."""

import os
import subprocess
import sys
import time
from pathlib import Path
from .io import read_json, write_json, asset
from .security import checked_path, deny_name

THREAD_ENV = {
    k: "1"
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    )
}
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def environment(out):
    env = dict(os.environ)
    env.update(THREAD_ENV)
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONSAFEPATH="1",
        PYTHONPATH=str(PACKAGE_ROOT),
        TMPDIR=str(out / "tmp"),
        XDG_CACHE_HOME=str(out / "tmp/cache"),
        MPLCONFIGDIR=str(out / "tmp/matplotlib"),
    )
    return env


def cgroup_stats():
    p = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split(
        "::", 1
    )[1].lstrip("/")
    result = {}
    for k in (
        "memory.current",
        "memory.peak",
        "memory.max",
        "memory.swap.current",
        "memory.swap.max",
        "memory.events",
    ):
        f = p / k
        try:
            result[k.replace(".", "_")] = f.read_text().strip()
        except FileNotFoundError:
            result[k.replace(".", "_")] = None
    return result


def require_budget():
    s = cgroup_stats()
    if (
        s["memory_max"] is None
        or s["memory_max"] == "max"
        or int(s["memory_max"]) > 6000000000
        or s["memory_swap_max"] != "0"
    ):
        raise RuntimeError(
            "kineload requires cgroup memory.max<=6000000000 and memory.swap.max=0"
        )
    return s


def require_evaluation_budget():
    require_budget()
    leaf = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::", 1)[1].lstrip("/")
    parent = leaf.parent
    limits = [(parent / name).read_text().strip() for name in ("memory.high", "memory.max", "memory.swap.max")]
    if limits != [str(16 << 30), str(18 << 30), "0"]:
        raise RuntimeError("missing authorized aggregate evaluation cgroup")


def launch_supervisor(config_path, out, python):
    unit = "kineload-" + out.name.replace("_", "-") + "-" + str(time.time_ns())
    cmd = [
        "systemd-run",
        "--user",
        "--quiet",
        "--wait",
        "--collect",
        "--pipe",
        "--unit",
        unit,
        "-p",
        "MemoryAccounting=yes",
        "-p",
        "MemoryMax=6000000000",
        "-p",
        "MemoryHigh=5500000000",
        "-p",
        "MemorySwapMax=0",
        "/usr/bin/env",
        *[
            k + "=" + v
            for k, v in environment(out).items()
            if k
            in (
                *THREAD_ENV,
                "PYTHONDONTWRITEBYTECODE",
                "PYTHONSAFEPATH",
                "PYTHONPATH",
                "TMPDIR",
                "XDG_CACHE_HOME",
                "MPLCONFIGDIR",
            )
        ],
        python,
        "-B",
        "-m",
        "kineload.supervisor",
        str(config_path),
        str(out),
    ]
    return subprocess.run(cmd, env=environment(out), check=False).returncode


def sandbox_command(job, job_path, out):
    cfg = job["config"]
    r = cfg["runtime"]
    root = Path(r[job["source"] + "_root"])
    # A minimal mount tree exposes no original data directories. Explicit files only.
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-net",
        "--new-session",
        "--tmpfs",
        "/",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ]
    system_dirs = [
        "/usr",
        "/etc",
        "/sys/fs/cgroup",
        "/home/heinrich/.local/share/opensim-api",
        "/home/heinrich/.local/share/uv/python",
        "/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/geometry",
    ]
    for p in system_dirs:
        if Path(p).exists():
            cmd += ["--ro-bind", p, p]
    for p in ("/bin", "/sbin", "/lib", "/lib64"):
        if Path(p).is_symlink():
            cmd += ["--symlink", os.readlink(p), p]
        elif Path(p).exists():
            cmd += ["--ro-bind", p, p]
    cmd += ["--ro-bind", str(PACKAGE_ROOT), str(PACKAGE_ROOT)]
    for srcroot in (Path(r["akx_root"]), Path(r["m_root"])):
        for folder in ("utils", "python/scripts", "config"):
            p = srcroot / folder
            if p.exists():
                cmd += ["--ro-bind", str(p), str(p)]
    if cfg.get("extensions", {}).get("evaluation"):
        # Frozen continuity configs contain absolute references to these earlier versions.
        from .evaluation import ROOT
        from .io import verify
        folder = "config/evalkit_osim_alignment_v1"
        current = read_json(ROOT / folder / "s6_projection_v3_3.json")
        for reference in (current["v3_2_protocol"], current["v3_1_protocol"], current["causal_protocol"]):
            name = Path(reference["path"]).name
            src = ROOT / folder / name
            verify(dict(path=str(src), sha256=reference["sha256"]))
            cmd += ["--ro-bind", str(src), reference["path"]]
    for path in r["read_paths"]:
        p = checked_path(path)
        if not p.is_file():
            raise ValueError(
                "runtime.read_paths must list files, not directory inventories: "
                + str(p)
            )
        cmd += ["--ro-bind", str(p), str(p)]
    work = out / "tmp" / job["name"]
    work.mkdir(exist_ok=False)
    cmd += ["--bind", str(out), str(out), "--chdir", str(work), "--dir", "/tmp"]
    for mapping in job.get("mounts", []):
        source = checked_path(mapping["source"])
        target = deny_name(mapping["target"])
        if not source.is_relative_to(out):
            raise PermissionError("compat mount must originate in current run")
        cmd += [
            "--bind" if mapping.get("writable") else "--ro-bind",
            str(source),
            target,
        ]
    cmd += [r["python"], "-B", "-m", "kineload.worker", str(job_path)]
    return cmd


def execute_job(job, out):
    stage = job["name"]
    jobs = out / "jobs"
    jobs.mkdir(exist_ok=True)
    path = jobs / (stage + ".json")
    write_json(path, job)
    logpath = out / "logs" / (stage + ".log")
    trace = out / "logs" / (stage + ".trace")
    cmd = [
        "strace",
        "-f",
        "-s",
        "4096",
        "-yy",
        "-e",
        "trace=%file,getdents64",
        "-o",
        str(trace),
        *sandbox_command(job, path, out),
    ]
    start = time.monotonic()
    with logpath.open("x") as log:
        try:
            process = subprocess.Popen(
                cmd,
                env=environment(out),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            process.wait(timeout=job["config"]["runtime"]["timeout_seconds"])
            r = process
        except subprocess.TimeoutExpired:
            import signal

            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return {
                "status": "failed",
                "reason": "worker timeout",
                "wall_seconds": time.monotonic() - start,
                "log": asset(logpath),
            }
    receipt = out / "jobs" / (stage + ".result.json")
    if receipt.exists():
        result = read_json(receipt)
    else:
        result = {
            "status": "failed",
            "reason": "worker exited without receipt: " + str(r.returncode),
        }
    result.update(
        wall_seconds=time.monotonic() - start,
        log=asset(logpath),
        trace=asset(trace),
        process_exit_code=r.returncode,
    )
    return result
