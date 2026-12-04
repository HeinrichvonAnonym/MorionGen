#!/usr/bin/env python3
"""Whole-process strace, ZIP receipt, and frozen code/manifest SHA-256 audit for M1 Phase 3 Held-out validation."""
from __future__ import annotations

import argparse
import ast
import collections
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from motiogen.evalkit.alignment.m1_opencap_heldout_access import (
    DEV_SUBJECTS,
    HELDOUT_SUBJECTS,
    MAIN_FORBIDDEN,
    OUT_DEV_PILOT,
    OUT_HELDOUT,
    ROOT,
    X42_OUT,
    install_heldout_guard,
    is_forbidden_heldout_path,
    load_heldout_roster,
    sha256_file,
    verify_frozen_m1_lock,
)

WRITE_CALLS = {
    "mkdir",
    "mkdirat",
    "rmdir",
    "unlink",
    "unlinkat",
    "rename",
    "renameat",
    "renameat2",
    "link",
    "linkat",
    "symlink",
    "symlinkat",
    "chmod",
    "fchmodat",
    "truncate",
    "utime",
    "utimes",
    "utimensat",
}
PATTERN = re.compile(r"^\d+\s+(\w+)\((.*)\)\s+=\s+(.*)$")
QUOTES = re.compile(r'"(?:[^"\\]|\\.)*"')


@lru_cache(maxsize=131072)
def decode_token(token: str) -> str:
    return ast.literal_eval(token) if "\\" in token else token[1:-1]


@lru_cache(maxsize=262144)
def classify_heldout_trace_path(fn: str, s: str, actual_write: bool, is_pytest_trace: bool) -> tuple[tuple[str, ...], bool]:
    if s.startswith(("/synthetic/", "/raw/s003/", "/sealed_probe/")):
        return (), True

    p = Path(s)
    if not actual_write and p.is_relative_to(ROOT / "python/tests"):
        return (), False
    if s.startswith("/dev/shm/sem."):
        return (), False

    reasons: list[str] = []
    low = s.lower()

    # In pytest regression traces that ALSO execute `test_m1_opencap_pilot.py` (Dev unit tests),
    # `load_dev_roster()` reads `X42_OUT / registration.json` (which has no subject in its path).
    sub_m = re.search(r"subject(\d+)(?:[/_.]|$)", low)
    if sub_m:
        sid = f"subject{int(sub_m.group(1))}"
        if sid in DEV_SUBJECTS:
            reasons.append("dev_opencap_subject_probed_during_heldout")
        elif sid not in HELDOUT_SUBJECTS:
            reasons.append("unauthorized_opencap_subject_probed")
        elif sid == "subject4" and "stsweaklegs1" in low:
            reasons.append("quarantined_opencap_trial_probed")

    if is_forbidden_heldout_path(s) and not reasons:
        if p == MAIN_FORBIDDEN or MAIN_FORBIDDEN in p.parents:
            reasons.append("main_repo_touched")
        else:
            reasons.append("sealed_payload_probed")

    fd_alias = bool(re.fullmatch(r"/(?:dev/fd|proc/(?:self|\d+)/fd)/\d+", s))
    if actual_write and not fd_alias and s not in ("/dev/null", "/dev/tty"):
        allowed_writes = [OUT_HELDOUT, ROOT / "develop_logs/notes"]
        if is_pytest_trace:
            allowed_writes.extend([Path("/tmp"), ROOT / ".pytest_cache", OUT_DEV_PILOT / "split_manifest_lock.json"])
        if not any(p == w or w in p.parents for w in allowed_writes):
            reasons.append("write_outside_allowed_roots")

    return tuple(reasons), False


def audit_single_trace(path: Path) -> dict[str, Any]:
    is_pytest_trace = "pytest" in path.name
    counts: collections.Counter[str] = collections.Counter()
    violations: list[dict[str, Any]] = []
    synthetic_probes = 0
    truncated = 0
    reconstructed = 0
    fragments: dict[str, str] = {}
    cwd: dict[str, str] = {}

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if "<unfinished ...>" in line:
                pid = line.split()[0]
                fragments[pid] = line.split("<unfinished ...>")[0]
                reconstructed += 1
                continue
            if "resumed>" in line:
                pid = line.split()[0]
                if pid not in fragments:
                    raise ValueError(f"Unmatched strace resume in {path}: {line}")
                line = fragments.pop(pid) + line.split("resumed>", 1)[1].lstrip()
            m = PATTERN.match(line.strip())
            if not m:
                continue
            pid = line.split()[0]
            fn, args, result = m.groups()
            if fn in ("execve", "execveat"):
                continue

            names: list[str] = []
            operands: list[str] = []
            quoted = QUOTES.findall(args)
            if fn in ("symlink", "symlinkat"):
                quoted = quoted[1:]
            for token in quoted:
                s = decode_token(token)
                if not isinstance(s, str):
                    continue
                if fn in ("readlink", "readlinkat") and token != quoted[0]:
                    continue
                if fn == "getcwd":
                    if s.startswith("/"):
                        cwd[pid] = s
                    continue
                if not s.startswith("/"):
                    prefix = args[: args.index(token)]
                    bases = re.findall(r"<(/[^<>]*)", prefix)
                    base = bases[-1] if bases else cwd.get(pid, str(ROOT))
                    s = os.path.join(base, s)
                truncated += int((token + "...") in args)
                norm_s = os.path.normpath(s)
                names.append(norm_s)
                operands.append(norm_s)

            if fn == "chdir" and operands and result == "0":
                cwd[pid] = operands[0]
            names += [s.removesuffix(" (deleted)") for s in re.findall(r"<(/[^<>]*)", args + " " + result)]
            if fn == "fchdir" and names and result == "0":
                cwd[pid] = names[0]

            writing = fn in WRITE_CALLS or (
                fn in ("open", "openat", "openat2", "creat")
                and any(v in args for v in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC"))
            )
            successful = not result.startswith("-1 ")
            for s in set(names):
                directory_annotation = ("<" + s + ">" in args) and (s not in operands)
                actual_write = writing and successful and not directory_annotation
                if fn in ("link", "linkat") and operands and s == operands[0]:
                    actual_write = False
                reasons, is_synth = classify_heldout_trace_path(fn, s, actual_write, is_pytest_trace=is_pytest_trace)
                if is_synth:
                    synthetic_probes += 1
                for r in reasons:
                    violations.append({"syscall": fn, "path": s, "reason": r, "result": result})
            counts[fn] += 1

    return {
        "trace": {"path": str(path), "sha256": sha256_file(path)},
        "syscalls": dict(counts),
        "violations": violations,
        "synthetic_probes": synthetic_probes,
        "truncated_path_lines": truncated,
        "reconstructed_unfinished_calls": reconstructed,
        "unresolved_calls": len(fragments),
    }


def main() -> None:
    install_heldout_guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-trace", default=os.environ.get("M1_CURRENT_TRACE", ""))
    parser.add_argument("--receipt", default="access_acceptance.json")
    opts = parser.parse_args()

    # 1. Verify frozen M1 config, parent manifests, pinned solver/metrics code, and all 47 Held-out X4.2 assets
    lock_res = verify_frozen_m1_lock()
    preserved: list[dict[str, str]] = list(lock_res["verified_assets"])
    seen = {r["path"] for r in preserved}

    roster = load_heldout_roster()
    for rec in roster:
        for ref in [rec["model"]]:
            if ref["path"] not in seen:
                if sha256_file(ref["path"]) != ref["sha256"]:
                    raise ValueError(f"Held-out model SHA mismatch: {ref['path']}")
                preserved.append(ref)
                seen.add(ref["path"])
        tdir = X42_OUT / rec["subject"] / rec["motion"]
        nat_j = json.loads((tdir / "native.json").read_text())
        pred_j = json.loads((tdir / "prediction.json").read_text())
        for arr_ref in (nat_j["arrays"], pred_j["arrays"]):
            if arr_ref["path"] not in seen:
                if sha256_file(arr_ref["path"]) != arr_ref["sha256"]:
                    raise ValueError(f"Held-out X4.2 array SHA mismatch: {arr_ref['path']}")
                preserved.append(arr_ref)
                seen.add(arr_ref["path"])

    # 2. Audit ZIP member receipts
    zip_logs = sorted((OUT_HELDOUT / "logs").glob("zip_members_heldout_*.jsonl"))
    zip_entries: list[dict[str, Any]] = []
    zip_violations: list[dict[str, Any]] = []
    for zpath in zip_logs:
        for line in zpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            zip_entries.append(entry)
            member = entry.get("member", "")
            parts = member.split("/")
            sub = parts[1] if len(parts) >= 2 else ""
            if entry.get("phase") != "m1_phase3_heldout_only" or sub not in HELDOUT_SUBJECTS or (
                sub == "subject4" and "STSweakLegs1" in member
            ):
                zip_violations.append({"log": str(zpath), "entry": entry})

    # 3. Audit all closed strace files in OUT_HELDOUT/logs
    trace_files = [p for p in sorted((OUT_HELDOUT / "logs").glob("*.trace")) if p.name != opts.current_trace]
    trace_rows = [audit_single_trace(p) for p in trace_files]
    trace_violations = [v for r in trace_rows for v in r["violations"]]
    total_violations = len(trace_violations) + len(zip_violations)
    total_truncated = sum(r["truncated_path_lines"] for r in trace_rows)
    total_unresolved = sum(r["unresolved_calls"] for r in trace_rows)

    summary = {
        "schema": "m1-opencap-heldout-access-audit-v1",
        "total_violations": total_violations,
        "strace_violations_count": len(trace_violations),
        "zip_member_violations_count": len(zip_violations),
        "dev_subject_cross_probes": sum(v["reason"] == "dev_opencap_subject_probed_during_heldout" for v in trace_violations),
        "unauthorized_opencap_accesses": sum(v["reason"] == "unauthorized_opencap_subject_probed" for v in trace_violations),
        "quarantined_trial_accesses": sum(v["reason"] == "quarantined_opencap_trial_probed" for v in trace_violations),
        "sealed_payload_accesses": sum(v["reason"] == "sealed_payload_probed" for v in trace_violations),
        "main_repo_violations": sum(v["reason"] == "main_repo_touched" for v in trace_violations),
        "outside_output_writes": sum(v["reason"] == "write_outside_allowed_roots" for v in trace_violations),
        "truncated_path_lines": total_truncated,
        "unresolved_syscalls": total_unresolved,
        "preserved_assets_verified": len(preserved),
        "preserved_hashes_identical": True,
        "solver_and_metrics_code_unchanged_since_phase2_freeze": True,
        "closed_traces_audited": len(trace_rows),
        "zip_receipt_files": len(zip_logs),
        "zip_phase3_heldout_reads": len(zip_entries),
        "traces": trace_rows,
        "zip_violations": zip_violations,
    }
    dest = OUT_HELDOUT / opts.receipt
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Held-out access audit complete -> {dest}: closed_traces={len(trace_rows)}, "
        f"preserved_assets={len(preserved)}, total_violations={total_violations}, "
        f"truncated={total_truncated}, unresolved={total_unresolved}",
        flush=True,
    )
    if total_violations > 0 or total_truncated > 0 or total_unresolved > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
