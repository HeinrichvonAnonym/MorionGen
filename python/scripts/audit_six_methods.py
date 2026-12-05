"""Reconcile every numerical-stage trace, including historical failed attempts."""

import ast
import hashlib
import json
import os
from pathlib import Path
import re

from benchmark_8baselines_phase0 import FORBIDDEN
from kineload.evaluation import MANIFEST, PIN, manifest

OPEN = re.compile(r"^(\d+)\s+(openat2?|open|creat)\((.*)")
RESUMED = re.compile(r"^(\d+)\s+<\.\.\. (openat2?|open|creat) resumed>(.*)")
STRING = re.compile(r'"(?:\\.|[^"\\])*"')
RESULT = re.compile(r"\s+=\s+(-?\d+)(?:<([^>]+)>)?")
EXTERNAL = re.compile(r"grouvel|laas|orthoload|grand[ _-]?challenge", re.I)


def read(p):
    return json.loads(p.read_bytes())


def translated(p):
    for root in ("/oldroot/", "/newroot/"):
        if p.startswith(root):
            p = p[len(root) - 1 :]
            break
    return os.path.normpath(p)


def inspect_trace(path, permitted, run, aliases):
    pending = {}
    calls = success = 0
    violations = []
    sha = hashlib.sha256()
    ends = ""
    worker_started = False
    missing_meshes = 0
    model_dirs = {Path(p).parent for p in permitted if p.endswith(".osim")}
    ancestors = {str(p) for r in permitted for p in Path(r).parents}
    ancestors.update(str(p) for p in run.parents)
    for root in aliases:
        ancestors.update(str(p) for p in Path(root).parents)
    for raw in path.open("rb"):
        sha.update(raw)
        line = raw.decode(errors="replace").rstrip()
        ends = line
        if (
            re.search(r'execve\("[^"]*/python[0-9.]*"', line)
            and '"kineload.worker"' in line
        ):
            worker_started = True
        m = OPEN.match(line)
        if m:
            pid, op, args = m.groups()
            if args.endswith("<unfinished ...>"):
                pending[(pid, op)] = args.removesuffix("<unfinished ...>")
                continue
        else:
            m = RESUMED.match(line)
            if not m:
                continue
            pid, op, rest = m.groups()
            args = pending.pop((pid, op)) + rest
        calls += 1
        result = RESULT.search(args)
        quoted = STRING.search(args)
        if not result or not quoted:
            raise ValueError(f"unparsed open in {path}: {line[:200]}")
        requested = ast.literal_eval(quoted[0])
        # Resolve AT_FDCWD and directory descriptors from strace -yy.
        if not requested.startswith("/"):
            directory = re.search(r"<([^>]+)>", args[: quoted.start()])
            if not directory:
                raise ValueError(f"unresolved relative pathname in {path}: {line[:200]}")
            requested = os.path.join(directory[1], requested)
        actual = result[2]
        success += int(int(result[1]) >= 0)
        for candidate in {requested, actual} - {None}:
            name = (
                os.path.normpath(candidate) if worker_started else translated(candidate)
            )
            if FORBIDDEN.search(name.replace("__", "/")) or EXTERNAL.search(name):
                violations.append([op, name, "excluded"])
                continue
            if not name.startswith("/media/"):
                continue
            if name in permitted or name == str(run) or name.startswith(str(run) + "/"):
                continue
            if any(name == a or name.startswith(a + "/") for a in aliases):
                continue
            if name in ancestors and ("O_PATH" in args or "O_DIRECTORY" in args):
                continue
            # bwrap may create empty mountpoints; authorized files have already matched above.
            # Missing meshes probed beside registered actor models are runtime geometry lookups.
            # Preserve these attempts separately from successful opens.
            mesh = Path(name)
            if (
                int(result[1]) < 0
                and "ENOENT" in args
                and mesh.suffix.lower() == ".vtp"
                and (
                    mesh.parent in model_dirs
                    or (
                        mesh.parent.name == "Geometry"
                        and mesh.parent.parent in model_dirs
                    )
                )
            ):
                missing_meshes += 1
                continue
            violations.append([op, name, "unregistered data"])
    if (
        pending
        or not calls
        or not re.search(r"\+\+\+ (exited with \d+|killed by .+) \+\+\+$", ends)
    ):
        raise ValueError(f"incomplete trace {path}")
    return dict(
        path=str(path),
        sha256=sha.hexdigest(),
        open_calls=calls,
        successful_opens=success,
        missing_model_mesh_probes=missing_meshes,
        violations=violations,
    )


def audit_attempt(doc, clip_id, run):
    allowed = {r["path"] for r in doc["clips"][clip_id]["files"] + doc["shared"]}
    jobs = {
        p.stem: p
        for p in (run / "jobs").glob("*.json")
        if not p.name.endswith(".result.json")
    }
    files = {p.stem: p for p in (run / "logs").glob("*.trace")}
    if jobs.keys() != files.keys() or not files:
        raise ValueError(f"missing job/trace {run}")
    receipts = []
    for stage, p in sorted(files.items()):
        job = read(jobs[stage])
        if (
            job["output"] != str(run)
            or set(job["config"]["runtime"]["read_paths"]) != allowed
        ):
            raise ValueError(f"unregistered mounts {p}")
        aliases = []
        for m in job.get("mounts", []):
            if not Path(m["source"]).is_relative_to(run / "compat"):
                raise ValueError("invalid compatibility mount")
            aliases.append(m["target"])
        receipts.append(inspect_trace(p, allowed, run, aliases))
    return dict(
        clip_id=clip_id,
        attempt=run.name,
        stages=receipts,
        forbidden_opens=sum(len(r["violations"]) for r in receipts),
    )


if __name__ == "__main__":
    import sys

    d = manifest(str(MANIFEST), PIN.read_text().strip())
    r = Path(sys.argv[1])
    print(json.dumps(audit_attempt(d, r.parent.name, r), indent=2))
