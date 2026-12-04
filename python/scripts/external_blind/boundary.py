"""Gate 1 isolated, read-only inputs and audited native children."""

import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/heinrich/MorionGen")
BASE = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
OUT = BASE / "outputs/20261204_external_blind_grouvel_laas"
BASELINE = "f6826e89f2a94a7b6fef3a4f16ac34aebfaf46ef"
ENV = Path("/home/heinrich/.local/share/opensim-api")
PYTHON = str(ENV / "bin/python")
HISTORY = BASE / "outputs/evalkit_x_20261122"
STUDIES = {"grouvel": "grouvel_2023_v1", "laas": "laas_parkour_v1"}
FORBIDDEN = [
    r"/tmp/akxm_upload(?:/|$)",
    r"(?:andy[/_]+|participant[/_]+)(?:5124|909|2193|8524)(?:\D|$)",
    r"(?:subject[/_]?4[/_]+.*stsweaklegs1|subject[/_]?11[/_]+.*squatsasym1|5319[/_]+.*s2t2)",
    r"(?:benchmarks?[/_].*(?:held.?out|tasks|rows|baseline)|(?:held.?out|benchmarks?)[/_].*(?:ardy|chois|closd|dart|kimodo|primal|motionlcm|omnicontrol))",
    r"(?:/baselines?/|/(?:ardy|chois|closd|dart|kimodo|primal|motionlcm|omnicontrol)[/_].*(?:held.?out|benchmark|final.task|evaluation.rows))",
    r"grouvel_calibration_",
]
CODE = Path(__file__).resolve().parent


def allowed(path):
    p = Path(path)
    if (
        not p.is_absolute()
        or ".." in p.parts
        or any(re.search(rx, str(p), re.I) for rx in FORBIDDEN)
    ):
        raise PermissionError(str(p))
    if p.resolve(strict=True) != p:
        raise PermissionError("unexpected link: " + str(p))
    return p


def write_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def isolated(name, mounts, command, env=None):
    """Each attempt has its own immutable manifest, trace and scratch area."""
    allowed(OUT)
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid audit directory name")
    dest = OUT / "audit" / name
    dest.mkdir()
    work = OUT / "tmp" / name
    work.mkdir()
    system = [
        "/usr",
        "/etc",
        str(ENV),
        "/home/heinrich/.local/share/uv/python",
        "/sys/fs/cgroup",
    ]
    system_mounts = [(Path(s), s) for s in system]
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--unshare-all",
        "--new-session",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
    ]
    for s in ("bin", "sbin", "lib", "lib64"):
        cmd.extend(["--symlink", os.readlink("/" + s), "/" + s])
    mapping = {}
    for host, guest in system_mounts + mounts:
        allowed(host)
        if guest in mapping:
            raise ValueError("duplicate guest mount " + guest)
        mapping[guest] = str(host)
        cmd.extend(["--ro-bind", str(host), guest])
    for host, guest in [(work, "/work"), (work, str(OUT / "tmp")), (dest, "/receipt")]:
        mapping[guest] = str(host)
        cmd.extend(["--bind", str(host), guest])
    cmd.extend(["--remount-ro", "/", "--chdir", "/work"])
    settings = dict(
        PATH="/usr/bin:/bin",
        HOME="/work",
        TMPDIR=str(OUT / "tmp"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        XDG_CACHE_HOME="/work",
        MPLCONFIGDIR="/work",
    )
    for k, v in (settings | (env or {})).items():
        cmd.extend(["--setenv", k, v])
    write_json(dest / "mounts.json", mapping)
    bounded = any(guest.startswith("/raw/") for guest in mapping)
    calls = "open,openat,openat2,creat"
    if bounded:
        calls += (
            ",read,pread64,readv,preadv,preadv2,mmap,sendfile,splice,copy_file_range"
        )
    cmd.extend(
        [
            "strace",
            "-ff",
            "-yy",
            "-s",
            "0" if bounded else "8192",
            "-o",
            "/receipt/opens",
            "-e",
            "trace=" + calls,
            *command,
        ]
    )
    with (dest / "stdout.log").open("xb") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    files = sorted(dest.glob("opens.*"))
    trace_sha256 = {}
    count = denied = 0
    errors = []
    ranges = defaultdict(list)
    for file in files:
        with file.open("rb") as trace:
            trace_sha256[file.name] = hashlib.file_digest(trace, "sha256").hexdigest()
        lines = file.read_text().splitlines()
        if not lines or not re.match(r"^\+\+\+ (?:exited with|killed by)", lines[-1]):
            errors.append("incomplete " + file.name)
        for line in lines:
            raw = re.search(r"<(/raw/[^>]+\.c3d)>", line)
            if (
                bounded
                and raw
                and not line.startswith(("open(", "openat(", "openat2("))
            ):
                call = re.match(
                    r"pread64\(\d+<[^>]+>, .*?, (\d+), (\d+)\) = (\d+)$", line
                )
                if not call or int(call[1]) != int(call[3]):
                    errors.append("unapproved raw data transfer: " + line[:220])
                else:
                    ranges[raw[1]].append([int(call[2]), int(call[1])])
            if not re.match(r"^(?:open(?:at2?)?|creat)\(", line):
                continue
            match = re.search(r" = (\d+)<(.+)>$", line)
            if not match:
                if " = -1 " in line:
                    if any(re.search(rx, line, re.I) for rx in FORBIDDEN):
                        errors.append("forbidden open attempt: " + line[:250])
                    denied += 1
                    continue
                errors.append(line)
                continue
            count += 1
            guest = match[2].removesuffix(" (deleted)")
            prefix = next(
                (
                    s
                    for s in sorted(mapping, key=len, reverse=True)
                    if guest == s or guest.startswith(s + "/")
                ),
                None,
            )
            host = mapping[prefix] + guest[len(prefix) :] if prefix else guest
            if any(re.search(rx, host, re.I) for rx in FORBIDDEN):
                errors.append(host)
            if not prefix and not (
                guest.startswith(("/proc/", "/dev/"))
                or guest in ("/", "/dev", "/proc", "/work", "/home", "/sys")
                or any(Path(guest) in Path(m).parents for m in mapping)
            ):
                errors.append("unresolved fd " + guest)
    if bounded and result.returncode == 0:
        records = json.loads((dest / "records.json").read_text())
        if len(records) != len(ranges) or len(ranges) != sum(
            s.startswith("/raw/") for s in mapping
        ):
            errors.append("raw reader coverage mismatch")
        for row in records:
            key = "/raw/" + row["study"] + "/" + row["id"] + ".c3d"
            start, end = row["parameter_offset"], row["parameter_end"]
            if (
                ranges[key] != [[0, 512], [start, 4], [start + 4, end - start - 4]]
                or end > row["sample_offset"]
            ):
                errors.append("unexpected read extent: " + key)
    receipt = dict(
        command=command,
        bounded_c3d_reads=len(ranges),
        exit_code=result.returncode,
        trace_files=len(files),
        successful_opens=count,
        failed_opens=denied,
        trace_sha256=trace_sha256,
        violations_or_unresolved=errors,
        passed=result.returncode == 0 and bool(files) and count > 0 and not errors,
    )
    write_json(dest / "receipt.json", receipt)
    print(
        dest,
        {
            k: v
            for k, v in receipt.items()
            if k not in ("command", "violations_or_unresolved")
        },
        errors[:6],
        flush=True,
    )
    if not receipt["passed"]:
        raise RuntimeError("see " + str(dest))


def suite(name):
    # Export only tracked program text and the exact test configuration from HEAD.
    # Both historical path mounts point into this verified snapshot on /media.
    snap = OUT / "suite" / name
    snap.mkdir()
    paths = subprocess.check_output(
        [
            "git",
            "ls-tree",
            "-r",
            "--name-only",
            BASELINE,
            "--",
            "utils/motiogen",
            "packages/kineload",
        ],
        cwd=ROOT,
        text=True,
    ).splitlines()
    paths = [
        p
        for p in paths
        if p.endswith(".py") or p.startswith("packages/kineload/src/kineload/data/")
    ]
    paths += [
        "packages/kineload/pyproject.toml",
        "config/ergo_rula_reba_20261105.json",
        "config/ergonomic_tables.json",
        "config/evalkit_k_v2.json",
        "config/evalkit_osim_alignment_v1/m3_hyoid_frozen_config_v1.json",
    ]
    p = subprocess.Popen(
        ["git", "archive", BASELINE, "--", *paths], cwd=ROOT, stdout=subprocess.PIPE
    )
    subprocess.run(["tar", "-x", "-C", str(snap)], stdin=p.stdout, check=True)
    if p.wait():
        raise RuntimeError("git archive failed")
    mounts = [(snap / "packages/kineload", "/package")]
    for tree in ("MorionGen-protocold-v2", "MorionGen-k2-handoff"):
        for d in ("utils", "config"):
            mounts.append((snap / d, "/home/heinrich/" + tree + "/" + d))
    isolated(
        name,
        mounts,
        [
            PYTHON,
            "-B",
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp=/work/pytest",
            "/package/tests",
        ],
        {"PYTHONPATH": "/package/src"},
    )


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "adapter":
        snap = allowed(OUT / "suite" / sys.argv[3])
        isolated(
            sys.argv[2],
            [
                (CODE, "/code"),
                (snap / "utils", "/frozen/utils"),
                (snap / "config", "/frozen/config"),
            ],
            [
                PYTHON,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--basetemp=/work/pytest",
                "/code/test_adapter.py",
            ],
            {"PYTHONPATH": "/code:/frozen/utils"},
        )
    else:
        suite(sys.argv[1])
