"""Read syscall receipts; never resolve or probe denied names while auditing."""

import json
import os
import re
from pathlib import Path
from .security import deny_name, ForbiddenPath


def audit_run(out):
    out = Path(out)
    write_violations = []
    write_calls = 0
    files = sorted((out / "logs").glob("*.trace"))
    violations = []
    opens = 0
    missing = 0
    for file in files:
        stage = file.stem
        job = out / "jobs" / (stage + ".json")
        mappings = json.loads(job.read_text()).get("mounts", []) if job.exists() else []
        worker_started = False
        for line in file.open():
            if (
                re.search(r'execve\("[^"]*/python[0-9.]*"', line)
                and "kineload.worker" in line
            ):
                worker_started = True
            # Only pathname operations, not argv/environment strings or diagnostics.
            m = re.search(
                r"\b(openat2?|open|newfstatat|statx|stat|lstat|access|readlink|readlinkat|mkdir|mkdirat|unlink|unlinkat|rename|renameat2?)\(",
                line,
            )
            if not m:
                continue
            strings = re.findall(r'"((?:[^"\\]|\\.)*)"', line[m.end() :])
            if not strings:
                continue
            path = strings[0]
            try:
                audit_path = path
                if not worker_started:
                    # bwrap setup uses temporary root prefixes for the same mount endpoints.
                    for prefix in ("/oldroot/", "/newroot/"):
                        if path.startswith(prefix):
                            audit_path = path[len(prefix)-1:]
                            break
                deny_name(audit_path)
            except ForbiddenPath:
                violations.append(
                    {
                        "trace": str(file),
                        "operation": m[1],
                        "path": path,
                        "reason": "sealed pathname syscall",
                    }
                )
            if worker_started:
                writing = (
                    m[1].startswith("open")
                    and bool(re.search(r"O_WRONLY|O_RDWR|O_CREAT|O_TRUNC", line))
                ) or m[1].startswith(("mkdir", "unlink", "rename"))
                if writing:
                    write_calls += 1
                    actual = path
                    for mapping in mappings:
                        target = mapping["target"]
                        if mapping.get("writable") and (
                            actual == target or actual.startswith(target + "/")
                        ):
                            actual = mapping["source"] + actual[len(target) :]
                            break
                    if actual.startswith("/") and not (
                        actual == str(out)
                        or actual.startswith(str(out) + "/")
                        or actual.startswith("/tmp/")
                        or actual.startswith("/dev/")
                    ):
                        write_violations.append(
                            {"trace": str(file), "path": path, "operation": m[1]}
                        )
            if m[1].startswith("open"):
                opens += 1
            if "= -1 ENOENT" in line:
                missing += 1
    return {
        "schema": "kineload-access-audit-v1",
        "trace_files": len(files),
        "open_syscalls": opens,
        "missing_path_syscalls": missing,
        "sealed_path_syscalls": violations,
        "native_write_syscalls": write_calls,
        "writes_outside_run": write_violations,
        "passed": bool(files) and not violations and not write_violations,
        "native_boundary": "bwrap minimal mount allowlist; only current run writable; no original dataset directory exposed",
    }
