#!/usr/bin/env python3
"""Whole-process strace, ZIP member receipt, and SHA-256 preservation audit for M1 OpenCap Dev Pilot."""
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

from motiogen.evalkit.alignment.m1_opencap_access import (
    DEV_SUBJECTS,
    FROZEN_MANIFESTS,
    HELDOUT_SUBJECTS,
    MAIN_FORBIDDEN,
    OUT_PILOT,
    ROOT,
    X42_OUT,
    asset_ref,
    install_guard,
    is_forbidden_path,
    load_dev_roster,
    verify_asset,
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
def classify_trace_path(
    fn: str,
    s: str,
    actual_write: bool,
    is_pytest_trace: bool,
    is_phase0_trace: bool,
) -> tuple[tuple[str, ...], bool]:
    # Synthetic unit-test probe paths (ENOENT / blocked tests) that never map to real dataset files
    if s.startswith(("/synthetic/", "/raw/s003/", "/sealed_probe/")):
        return (), True

    p = Path(s)
    # Worktree test source files (e.g., pytest ENOTDIR probes `<ROOT>/python/tests/test_grand_challenge_*.py/pyvenv.cfg`)
    # are repository code metadata, never actor/dataset payloads.
    if not actual_write and p.is_relative_to(ROOT / "python/tests"):
        return (), False

    # Kernel POSIX named semaphore IPC (`/dev/shm/sem.*`) used by Python ProcessPoolExecutor
    if s.startswith("/dev/shm/sem."):
        return (), False

    reasons: list[str] = []
    low = s.lower()

    # Check Held-out OpenCap subjects explicitly
    sub_m = re.search(r"subject(\d+)(?:[/_.]|$)", low)
    if sub_m:
        sid = f"subject{int(sub_m.group(1))}"
        if sid in HELDOUT_SUBJECTS:
            # Phase 0 (prior to STOP GATE 1 split freeze) was explicitly authorized to inventory
            # metadata/clocks across all 6 certified subjects (`native.json` only, zero .npz/EMG payload).
            if not (is_phase0_trace and not actual_write and p.is_relative_to(X42_OUT) and p.name == "native.json"):
                reasons.append("heldout_opencap_subject_probed")
        elif sid not in DEV_SUBJECTS:
            reasons.append("unauthorized_opencap_subject_probed")
        elif sid == "subject11" and "squatsasym1" in low:
            reasons.append("quarantined_opencap_trial_probed")

    if is_forbidden_path(s) and not reasons:
        if is_phase0_trace and not actual_write and p.is_relative_to(X42_OUT) and p.name == "native.json" and sub_m and f"subject{int(sub_m.group(1))}" in HELDOUT_SUBJECTS:
            pass
        elif p == MAIN_FORBIDDEN or MAIN_FORBIDDEN in p.parents:
            reasons.append("main_repo_touched")
        else:
            reasons.append("sealed_payload_probed")

    fd_alias = bool(re.fullmatch(r"/(?:dev/fd|proc/(?:self|\d+)/fd)/\d+", s))
    if actual_write and not fd_alias and s not in ("/dev/null", "/dev/tty"):
        allowed_writes = [OUT_PILOT, ROOT / "develop_logs/notes"]
        if is_pytest_trace:
            allowed_writes.extend([Path("/tmp"), ROOT / ".pytest_cache", ROOT / "python/tests/__pycache__"])
        if not any(p == w or w in p.parents for w in allowed_writes):
            reasons.append("write_outside_allowed_roots")

    return tuple(reasons), False


def audit_single_trace(path: Path) -> dict[str, Any]:
    is_pytest_trace = "pytest" in path.name
    is_phase0_trace = path.name.startswith("phase0_")
    counts: collections.Counter[str] = collections.Counter()
    violations: list[dict[str, Any]] = []
    synthetic_probes: list[dict[str, Any]] = []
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
                # In pytest trace, intentional negative-test ENOENT / blocked PermissionError probes before real IO:
                # wait—in Python audit hook, blocked paths NEVER reach OS syscalls at all!
                directory_annotation = ("<" + s + ">" in args) and (s not in operands)
                actual_write = writing and successful and not directory_annotation
                if fn in ("link", "linkat") and operands and s == operands[0]:
                    actual_write = False
                reasons, is_synth = classify_trace_path(
                    fn,
                    s,
                    actual_write,
                    is_pytest_trace=is_pytest_trace,
                    is_phase0_trace=is_phase0_trace,
                )
                if is_synth:
                    synthetic_probes.append({"syscall": fn, "path": s})
                for r in reasons:
                    violations.append({"syscall": fn, "path": s, "reason": r, "result": result})
            counts[fn] += 1

    return {
        "trace": asset_ref(path),
        "syscalls": dict(counts),
        "violations": violations,
        "synthetic_probes": len(synthetic_probes),
        "truncated_path_lines": truncated,
        "reconstructed_unfinished_calls": reconstructed,
        "unresolved_calls": len(fragments),
    }


def main() -> None:
    install_guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-trace", default=os.environ.get("M1_CURRENT_TRACE", ""))
    parser.add_argument("--receipt", default="access_acceptance.json")
    opts = parser.parse_args()

    # 1. Verify all frozen manifests + all 47 Dev X4.2 input assets unchanged
    preserved_assets: list[dict[str, str]] = []
    for p, exp_sha in FROZEN_MANIFESTS:
        ref = {"path": str(p), "sha256": exp_sha}
        verify_asset(ref)
        preserved_assets.append(ref)

    roster = load_dev_roster()
    seen_paths: set[str] = {r["path"] for r in preserved_assets}
    for rec in roster:
        if rec["model"]["path"] not in seen_paths:
            verify_asset(rec["model"])
            preserved_assets.append(rec["model"])
            seen_paths.add(rec["model"]["path"])
        tdir = X42_OUT / rec["subject"] / rec["motion"]
        nat_j = json.loads((tdir / "native.json").read_text())
        pred_j = json.loads((tdir / "prediction.json").read_text())
        for arr_ref in (nat_j["arrays"], pred_j["arrays"]):
            if arr_ref["path"] not in seen_paths:
                verify_asset(arr_ref)
                preserved_assets.append(arr_ref)
                seen_paths.add(arr_ref["path"])

    # 2. Audit ZIP member receipts
    zip_logs = sorted((OUT_PILOT / "logs").glob("zip_members_*.jsonl"))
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
            # Note: phase0_header_only inspected headers of all 6 certified subjects before STOP GATE 1;
            # Phase 2 (`m1_phase2_dev_only`) must ONLY touch DEV_SUBJECTS!
            phase = entry.get("phase", "")
            if phase == "m1_phase2_dev_only":
                if sub not in DEV_SUBJECTS or (sub == "subject11" and "squatsAsym1" in member):
                    zip_violations.append({"log": str(zpath), "entry": entry, "reason": "non_dev_zip_member_in_phase2"})
            elif phase == "phase0_header_only":
                if entry.get("payload_values_read") is not False:
                    zip_violations.append({"log": str(zpath), "entry": entry, "reason": "phase0_payload_read_flag"})
            else:
                zip_violations.append({"log": str(zpath), "entry": entry, "reason": "unknown_zip_receipt_phase"})

    # 3. Audit all closed strace files
    trace_files = [
        p for p in sorted((OUT_PILOT / "logs").glob("*.trace")) if p.name != opts.current_trace
    ]
    trace_rows = [audit_single_trace(p) for p in trace_files]
    trace_violations = [v for r in trace_rows for v in r["violations"]]
    total_violations = len(trace_violations) + len(zip_violations)
    total_truncated = sum(r["truncated_path_lines"] for r in trace_rows)
    total_unresolved = sum(r["unresolved_calls"] for r in trace_rows)

    summary = {
        "schema": "m1-opencap-access-audit-v1",
        "total_violations": total_violations,
        "strace_violations_count": len(trace_violations),
        "zip_member_violations_count": len(zip_violations),
        "heldout_subject_accesses": sum(v["reason"] == "heldout_opencap_subject_probed" for v in trace_violations),
        "unauthorized_opencap_accesses": sum(v["reason"] == "unauthorized_opencap_subject_probed" for v in trace_violations),
        "quarantined_trial_accesses": sum(v["reason"] == "quarantined_opencap_trial_probed" for v in trace_violations),
        "sealed_payload_accesses": sum(v["reason"] == "sealed_payload_probed" for v in trace_violations),
        "main_repo_violations": sum(v["reason"] == "main_repo_touched" for v in trace_violations),
        "outside_output_writes": sum(v["reason"] == "write_outside_allowed_roots" for v in trace_violations),
        "truncated_path_lines": total_truncated,
        "unresolved_syscalls": total_unresolved,
        "preserved_assets_verified": len(preserved_assets),
        "preserved_hashes_identical": True,
        "closed_traces_audited": len(trace_rows),
        "zip_receipt_files": len(zip_logs),
        "zip_phase2_dev_reads": sum(e.get("phase") == "m1_phase2_dev_only" for e in zip_entries),
        "zip_phase0_header_reads": sum(e.get("phase") == "phase0_header_only" for e in zip_entries),
        "traces": trace_rows,
        "zip_violations": zip_violations,
    }
    dest = OUT_PILOT / opts.receipt
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Access audit complete -> {dest}: closed_traces={len(trace_rows)}, "
        f"preserved_assets={len(preserved_assets)}, total_violations={total_violations}, "
        f"truncated={total_truncated}, unresolved={total_unresolved}",
        flush=True,
    )
    if total_violations > 0 or total_truncated > 0 or total_unresolved > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
