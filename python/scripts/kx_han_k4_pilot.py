#!/usr/bin/env python
"""Orchestrate the registered 10 x 8 Han KX-dev frozen-K4 pilot.

Phases are resumable and keep preparation, D-only numerical fitting, native
model access, and post-hoc audit separated.  In particular, runtime job JSON
contains no R or native-model path.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
FROZEN = DATA / "outputs/evalkit_k4_20261117/closure_budget_v3_checkout"
POOL = FROZEN / "config/evalkit_k4_20261118/closure_budget_v1/pool.json"
POOL_SHA256 = "7e48648207d68460281cc45eaf989cdce6c92216cedd8f2e9e4bb048da7774db"
FROZEN_COMMIT = "dfe82393261902b4b4003c6b0943ca146176d279"
ADDB_PYTHON = DATA / "envs/motiogen-addb/bin/python"
OSIM_PYTHON = Path("/home/heinrich/.local/share/opensim-api/bin/python")
METHODS = ("motionlcm", "omnicontrol", "ardy", "chois", "closd", "dart", "kimodo", "primal")
ENV = {
    **os.environ,
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def call(command, log: Path, *, check: bool = True) -> subprocess.CompletedProcess:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        return subprocess.run(
            [str(item) for item in command],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=ENV,
            check=check,
        )


def verify_frozen() -> dict:
    commit = subprocess.check_output(["git", "-C", str(FROZEN), "rev-parse", "HEAD"]).decode().strip()
    if commit != FROZEN_COMMIT:
        raise ValueError(f"Frozen K4 commit changed: {commit}")
    pool_hash = sha(POOL)
    if pool_hash != POOL_SHA256:
        raise ValueError(f"Frozen K4 pool changed: {pool_hash}")
    for python in (ADDB_PYTHON, OSIM_PYTHON):
        if not python.exists():
            raise FileNotFoundError(python)
    return {
        "frozen_code": str(FROZEN),
        "frozen_commit": commit,
        "fit_config": str(POOL),
        "fit_config_sha256": pool_hash,
        "transport_script": str(ROOT / "python/scripts/evalkit_k4_test_evaluate.py"),
        "transport_script_sha256": sha(ROOT / "python/scripts/evalkit_k4_test_evaluate.py"),
        "controller_sha256": sha(Path(__file__)),
    }


def register(args) -> None:
    identity = verify_frozen()
    manifest = args.manifest.resolve()
    if not manifest.exists():
        raise FileNotFoundError(manifest)
    sample = read(manifest)
    records = sample.get("records", sample.get("sample", []))
    if len(records) != 10:
        raise ValueError(f"Expected 10 registered trials, found {len(records)}")
    subjects = {row["subject"] for row in records}
    if not subjects <= {"s001", "s002", "s004", "s006"}:
        raise ValueError(f"KX-test leakage: {subjects}")
    protocol = {
        "version": "kx-han-k4-parameter-pilot-1",
        "created_unix_s": time.time(),
        "scope": "descriptive KX-dev parameter pilot; no residual/ID/M_KX/pass threshold",
        "manifest": str(manifest),
        "manifest_sha256": sha(manifest),
        "expected_trials": 10,
        "methods": list(METHODS),
        "expected_routes": 80,
        "workers": args.workers,
        "window_policy": "central at most five physical seconds; shorter trial full segment",
        "mass_policy": "B3D header mass is K4 input; DYNAMICS optimized mass is audit-only",
        "minimum_free_GiB": args.minimum_free_gib,
        "identity": identity,
    }
    target = args.run / "protocol.json"
    if target.exists() and read(target) != protocol:
        # created_unix_s is intentionally immutable after first registration.
        old = read(target)
        protocol["created_unix_s"] = old.get("created_unix_s")
        if old != protocol:
            raise ValueError("Registered protocol changed; use a new run directory")
    else:
        args.run.mkdir(parents=True, exist_ok=True)
        atomic(target, protocol)
    atomic(args.run / "state.json", {"phase": "registered", "updated_unix_s": time.time()})
    args.evidence.mkdir(parents=True, exist_ok=True)
    atomic(args.evidence / "run_pointer.json", {
        "run": str(args.run),
        "protocol": str(target),
        "protocol_sha256": sha(target),
        "manifest": str(manifest),
        "manifest_sha256": sha(manifest),
    })
    print(target)


def prepare(args) -> None:
    protocol = read(args.run / "protocol.json")
    verify_frozen()
    command = [
        ADDB_PYTHON,
        ROOT / "python/scripts/kx_han_prepare.py",
        "--manifest", protocol["manifest"],
        "--output", args.run / "prepared",
    ]
    call(command, args.run / "logs/prepare.log")
    prepared = sorted((args.run / "prepared").glob("H*/receipt.json"))
    if len(prepared) != 10:
        raise ValueError(f"Expected 10 Han preparation receipts, found {len(prepared)}")

    def transport(receipt_path: Path):
        trial = receipt_path.parent
        receipt = read(receipt_path)
        output = trial / "transport"
        if receipt.get("status") != "prepared":
            records = {
                method: {
                    "status": "adapter_failed",
                    "error": receipt.get("error", "Han adapter failed"),
                }
                for method in METHODS
            }
            atomic(output / "receipt.json", {
                "identity": {"han_receipt": str(receipt_path.resolve())},
                "records": records,
            })
            return trial.name, 1
        command = [
            OSIM_PYTHON,
            ROOT / "python/scripts/kx_han_transport.py",
            "--reference", trial / "reference.npz",
            "--provenance", trial / "provenance.json",
            "--output", output,
            "--frozen-code", FROZEN,
            "--transport-script", ROOT / "python/scripts/evalkit_k4_test_evaluate.py",
            "--mass-kg", str(receipt["header_mass_kg"]),
        ]
        result = call(command, trial / "transport.log", check=False)
        return trial.name, result.returncode

    with ThreadPoolExecutor(max_workers=min(args.workers, 2)) as pool:
        results = list(pool.map(transport, prepared))
    atomic(args.run / "preparation_completion.json", {"results": results, "expected_trials": 10})
    atomic(args.evidence / "preparation_completion.json", {"results": results, "expected_trials": 10})
    # Adapter failures are preserved as route outcomes; registration/sample are never rewritten.
    atomic(args.run / "state.json", {"phase": "prepared", "updated_unix_s": time.time()})
    print(json.dumps(results))


def route_result(args, trial: Path, method: str) -> dict:
    key = f"{trial.name}_{method}"
    route = args.run / "routes" / trial.name / method
    result_path = route / "result.json"
    if result_path.exists():
        return read(result_path)
    route.mkdir(parents=True, exist_ok=True)
    start = time.time()
    result = {"route": key, "trial": trial.name, "method": method, "status": "running"}
    try:
        transport = read(trial / "transport/receipt.json")["records"][method]
        if transport["status"] != "prepared":
            result.update(status="adapter_failed", error=transport.get("error", "adapter failed"))
        else:
            for path, digest in transport["input_hashes"].items():
                if sha(Path(path)) != digest:
                    raise ValueError(f"Transport input changed: {path}")
            fit = route / "fit"
            job = {
                "input": transport["input"],
                "method": method,
                "output": str(fit.resolve()),
                "mass_kg": transport["mass_kg"],
                "floor_m": transport["floor_m"],
                "fit_config": str(POOL.resolve()),
            }
            # This exact-field assertion is the runtime R/native-model firewall.
            if set(job) != {"input", "method", "output", "mass_kg", "floor_m", "fit_config"}:
                raise AssertionError("Invalid K4 runtime job fields")
            atomic(route / "job.json", job)
            if shutil.disk_usage(args.run).free < args.minimum_free_gib * 1024**3:
                raise RuntimeError("80 GiB disk reserve reached")
            code = call(
                [OSIM_PYTHON, FROZEN / "python/scripts/evalkit_k4_run.py", "--code-root", FROZEN, "--job", route / "job.json"],
                route / "fit.log",
                check=False,
            ).returncode
            status = read(fit / "status.json") if (fit / "status.json").exists() else {"status": "worker_failed"}
            if code != 0 or status["status"] != "completed":
                result.update(status="fit_failed", error=status.get("error", f"worker exit {code}"))
            elif not (fit / "model.osim").exists() or not (fit / "candidate_selection.json").exists():
                raise FileNotFoundError("Completed route lacks selected model/selection receipt")
            else:
                selection = read(fit / "candidate_selection.json")
                result.update(
                    status="completed",
                    selected=selection["selected"],
                    early_accepted=selection.get("budget", {}).get("early_accepted"),
                    visited_candidates=len(selection.get("qualities", {})),
                    candidate_failures=selection.get("failures", {}),
                    model=str((fit / "model.osim").resolve()),
                    model_sha256=sha(fit / "model.osim"),
                )
    except Exception as error:
        result.update(status="controller_failed", error=str(error), traceback=traceback.format_exc())
    result["elapsed_s"] = time.time() - start
    atomic(result_path, result)
    print(key, result["status"], flush=True)
    return result


def run_routes(args) -> None:
    verify_frozen()
    trials = sorted(path.parent for path in (args.run / "prepared").glob("H*/receipt.json"))
    if len(trials) != 10:
        raise ValueError("Preparation is incomplete")

    def run_batch(batch):
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(route_result, args, trial, method) for trial, method in batch}
            for future in as_completed(futures):
                results.append(future.result())
        return results

    first = [(trials[0], method) for method in METHODS]
    first_results = run_batch(first)
    interface_ok = all(result["status"] == "completed" for result in first_results)
    atomic(args.run / "first_trial_interface_check.json", {"passed": interface_ok, "results": first_results})
    if not interface_ok:
        # The interface gate prevents numerical launch, but the registered
        # denominator remains 80.  Materialize an explicit terminal receipt
        # for every withheld route rather than silently shrinking the pilot.
        for trial in trials[1:]:
            for method in METHODS:
                route = args.run / "routes" / trial.name / method
                route.mkdir(parents=True, exist_ok=True)
                result_path = route / "result.json"
                if not result_path.exists():
                    atomic(result_path, {
                        "route": f"{trial.name}_{method}",
                        "trial": trial.name,
                        "method": method,
                        "status": "not_launched_interface_gate",
                        "error": "first trial eight-route interface check failed",
                        "elapsed_s": 0.0,
                    })
    else:
        remaining = [(trial, method) for trial in trials[1:] for method in METHODS]
        run_batch(remaining)
    results = [read(path) for path in sorted((args.run / "routes").glob("H*/*/result.json"))]
    completion = {
        "expected": 80,
        "finished": len(results),
        "status_counts": {status: sum(r["status"] == status for r in results)
                          for status in sorted({r["status"] for r in results})},
        "results": results,
    }
    atomic(args.run / "completion.json", completion)
    atomic(args.evidence / "completion_summary.json", {
        "run": str(args.run),
        "expected": completion["expected"],
        "finished": completion["finished"],
        "status_counts": completion["status_counts"],
        "route_receipts": [
            {key: row.get(key) for key in ("route", "trial", "method", "status", "elapsed_s", "error")}
            for row in results
        ],
    })
    atomic(args.run / "state.json", {
        "phase": "fitted" if interface_ok else "interface_gate_failed",
        "updated_unix_s": time.time(),
    })
    print(json.dumps({k: v for k, v in completion.items() if k != "results"}))
    if len(results) != 80:
        raise RuntimeError(f"Expected 80 explicit route receipts, found {len(results)}")


def audit(args) -> None:
    results = read(args.run / "completion.json")["results"]

    def audit_route(result):
        if result["status"] != "completed":
            return result["route"], "skipped"
        trial = args.run / "prepared" / result["trial"]
        route = args.run / "routes" / result["trial"] / result["method"]
        for label in ("dynamics", "kinematics"):
            target = route / "audit" / f"{label}.json"
            if target.exists():
                continue
            call(
                [
                    OSIM_PYTHON,
                    ROOT / "python/scripts/kx_model_audit.py",
                    "--reference", trial / "native" / f"{label}.osim",
                    "--candidate", result["model"],
                    "--output", target,
                    "--reference-label", label,
                ],
                route / "audit" / f"{label}.log",
            )
        return result["route"], "completed"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        audit_results = list(pool.map(audit_route, results))
    atomic(args.run / "audit_completion.json", {"results": audit_results})
    atomic(args.evidence / "audit_completion.json", {"run": str(args.run), "results": audit_results})
    atomic(args.run / "state.json", {"phase": "audited", "updated_unix_s": time.time()})
    print(json.dumps(audit_results))


def recover(args) -> None:
    """Archive and clear only routes interrupted by the removed checkout."""
    verify_frozen()
    completion = read(args.run / "completion.json")
    archive_root = args.run / "interrupted_attempts/checkout_removed_20261122"
    recovered = []
    for result in completion["results"]:
        if result["status"] != "fit_failed":
            continue
        route = args.run / "routes" / result["trial"] / result["method"]
        log = route / "fit.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        checkout_missing = (
            "closure_budget_v3_checkout" in text
            and ("No such file or directory" in text or "can't open file" in text)
        )
        if not checkout_missing:
            continue
        target = archive_root / result["trial"] / result["method"]
        if target.exists():
            raise FileExistsError(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(route), str(target))
        recovered.append({
            "route": result["route"],
            "original_status": result["status"],
            "original_error": result.get("error"),
            "archived_route": str(target),
            "fit_log_sha256": sha(target / "fit.log") if (target / "fit.log").exists() else None,
            "reason": "registered frozen checkout was externally removed during execution",
        })
    receipt = {
        "frozen_identity_after_restore": verify_frozen(),
        "archived_count": len(recovered),
        "routes": recovered,
    }
    atomic(archive_root / "recovery_receipt.json", receipt)
    atomic(args.evidence / "checkout_interruption_recovery.json", receipt)
    atomic(args.run / "state.json", {"phase": "checkout_interruption_archived", "updated_unix_s": time.time()})
    print(json.dumps({"archived_count": len(recovered), "archive": str(archive_root)}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("register", "prepare", "run", "recover", "audit", "all"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "config/kx_han_k4_smoke_20261122/sample_manifest.json")
    parser.add_argument(
        "--evidence",
        type=Path,
        default=ROOT / "develop_logs/test_runs/20261122_k4_han_kx_smoke",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minimum-free-gib", type=int, default=80)
    args = parser.parse_args()
    args.run = args.run.resolve()
    args.evidence = args.evidence.resolve()
    if args.workers != 2:
        raise ValueError("This registered pilot requires exactly two numerical workers")
    phases = ("register", "prepare", "run", "audit") if args.phase == "all" else (args.phase,)
    for phase in phases:
        globals()["run_routes" if phase == "run" else phase](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
