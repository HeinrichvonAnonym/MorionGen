#!/usr/bin/env python
"""K5 route runner: fixed-actor-model fits, frozen K4 scoring, consistency hard gates.

Phases:
  fit       one child fit (input-only; never sees R or scores)
  run       execute a registered route list with a bounded worker pool

Per route, after the fit child exits: native/export views of every visited
candidate, frozen-K4 score maths and strict acceptance on both clocks (scoring
code root = frozen K4 checkout), export MOT readback audit, the fit's
``actor_prior_gate``, and an optional dataset-specific comparison step.
Hard gates: actor gate (model invariant + contract on model and trajectory),
native/export view consistency, export readback.  The 5 deg / 5 cm strict
acceptance keeps its K4 definition and is reported as ``target_met`` /
``target_not_met``; it is not a hard gate.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
ROUTE_FIELDS = {"key", "method", "input", "actor_prior", "contract", "mass_kg", "floor_m", "reference", "artifact"}
REVIEW_FIELDS = {"key", "method", "input", "fit", "reference", "artifact"}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def fit_child(job_path):
    sys.path[:0] = [str(ROOT / "utils"), str(ROOT / "utils/motiogen")]
    import opensim as osim
    osim.Logger.setLevelString("error")
    from motiogen.evalkit.k.actor_prior.fitting import fit_motion
    job = read(job_path)
    if set(job) != {"input", "method", "output", "mass_kg", "floor_m", "fit_config", "actor_prior", "contract"}:
        raise ValueError("Invalid K5 runtime job fields")
    out = Path(job["output"])
    out.mkdir(parents=True, exist_ok=True)
    try:
        config = read(job["fit_config"])
        config["method"] = job["method"]
        result = fit_motion(job["input"], out, job["mass_kg"], job["floor_m"], config,
                            actor_prior=job["actor_prior"], contract=job["contract"])
        status = {"status": "completed", "frames": len(result["times"]), "kinematic_only": True, "force_eligible": False}
    except Exception as error:
        status = {"status": "failed", "error": str(error), "traceback": traceback.format_exc()}
    atomic(out / "status.json", status)
    print(json.dumps({k: v for k, v in status.items() if k != "traceback"}), flush=True)
    return 0 if status["status"] == "completed" else 1


def contract_check(fit, contract_path):
    """Exported coordinates of a fit against a contract (pairing evidence for non-K5 fits)."""
    for path in (str(ROOT / "utils/motiogen"), str(ROOT / "utils")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import biomech
    from motiogen.evalkit.k.actor_prior import contract as contracts
    _, labels, q = biomech.read_storage(Path(fit) / "coordinates.mot")
    contract = contracts.load(contract_path)
    known = [i for i, n in enumerate(labels) if n in contract["coordinates"]]
    report = contracts.check_trajectory([labels[i] for i in known], q[:, known], contract, degrees=True)
    return {"satisfied": report["satisfied"], "out_of_range": report.get("out_of_range"),
            "locked_moved": report.get("locked_moved"), "contract_sha256": contract["contract_sha256"]}


def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    registration = read(args.registration)
    saved = out / "registration.json"
    if saved.exists() and read(saved) != registration:
        raise ValueError("Run directory belongs to a different registration")
    atomic(saved, registration)
    for path, digest in registration["identity"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered identity changed: {path}")
    for route in registration["routes"]:
        fields = REVIEW_FIELDS if route.get("fit") else ROUTE_FIELDS
        if not fields <= set(route):
            raise ValueError(f"Route {route.get('key')} lacks fields {sorted(fields - set(route))}")
    lock = (out / ".controller.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    scoring = Path(registration["scoring_code_root"])
    pool = Path(registration["pool"])
    reserve = registration.get("minimum_free_GiB", 80)
    stop = threading.Event()
    results, state = {}, threading.Lock()
    for file in (out / "routes").glob("*/result.json"):
        value = read(file)
        if value.get("status") == "completed" or not args.retry_failed:
            results[file.parent.name] = value

    def call(script, arguments, log):
        while not stop.is_set():
            available = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines()
                                 if l.startswith("MemAvailable:"))) * 1024
            if available >= registration.get("minimum_available_GiB", 6) * 1024 ** 3:
                break
            time.sleep(15)
        if stop.is_set():
            raise RuntimeError("Paused")
        if shutil.disk_usage(out).free < reserve * 1024 ** 3:
            stop.set()
            raise RuntimeError(f"Disk reserve {reserve} GiB reached")
        with Path(log).open("a") as handle:
            subprocess.run([sys.executable, str(script), *map(str, arguments)], env=ENV, stdout=handle,
                           stderr=subprocess.STDOUT, check=True)

    def review(route, candidate, dest):
        file = dest / "review.json"
        if file.exists():
            return read(file)
        dest.mkdir(parents=True, exist_ok=True)
        views = dest / "views"
        if not (views / "receipt.json").exists():
            if views.exists():
                shutil.rmtree(views)
            alias = ["--input-alias", route["input_alias"]] if route.get("input_alias") else []
            call(ROOT / "python/scripts/evalkit_k4_native_export_views.py",
                 ["--code-root", ROOT, "--fit", candidate, "--input", route["input"], "--method", route["method"],
                  "--window", route["key"], "--output", views, *alias], dest / "views.log")
        accept, scores = {}, {}
        for view in ("native", "export"):
            score = dest / f"{view}_score.json"
            if not Path(str(score) + ".acceptance.json").exists():
                request = dest / f"{view}_request.json"
                atomic(request, {"reference": route["reference"], "input": route["input"], "method": route["method"],
                                 "artifact": route["artifact"], "fk": str(views / view / route["key"] / route["method"] / "fk.npz"),
                                 "output": str(score)})
                call(ROOT / "python/scripts/evalkit_k4_test_evaluate.py",
                     ["score", "--code-root", scoring, "--request", request], dest / f"{view}_score.log")
            accept[view] = read(str(score) + ".acceptance.json")
            scores[str(score)] = sha(score)
        audit = dest / "roundtrip/audit.json"
        if not audit.exists():
            if audit.parent.exists():
                shutil.rmtree(audit.parent)
            try:
                call(ROOT / "python/scripts/evalkit_k4_export_audit.py", ["--fit", candidate, "--output", audit.parent],
                     dest / "roundtrip.log")
            except subprocess.CalledProcessError:
                if not audit.exists():
                    raise
        receipt = read(candidate / "receipt.json")
        gate = receipt.get("actor_prior_gate")
        failures = [dict(view=v, clock=c, **x) for v, b in accept.items() for c, t in b.items()
                    for x in t["required"] + t["temporal"] + t["full_window_coverage"]
                    if x["status"] not in ("passed", "unobservable")]
        value = {
            "target_met": all(t["status"] == "passed" for b in accept.values() for t in b.values()),
            "export_audit_passed": read(audit)["passed"], "views_consistent": True,
            "actor_gate_passed": bool(gate and gate["passed"]),
            "actor_gate": {k: gate.get(k, True) for k in ("model_invariant", "model_contract_satisfied",
                                                          "trajectory_contract_satisfied", "rom_sets_satisfied")} if gate else None,
            "trajectory_violations": ({"out_of_range": gate["trajectory"].get("out_of_range"),
                                       "locked_moved": gate["trajectory"].get("locked_moved"),
                                       "rom_sets_outside": {n: f for n, f in (gate.get("rom_sets") or {}).get("features", {}).items()
                                                            if f["frames_outside"]}} if gate else None),
            "failed_metrics": failures, "score_hashes": scores, "export_audit_sha256": sha(audit),
            "acceptance_files": {v: str(dest / f"{v}_score.json.acceptance.json") for v in accept},
        }
        if gate is None and registration.get("pairing_contract"):
            value["pairing_contract_trajectory"] = contract_check(candidate, registration["pairing_contract"])
        value["hard_gates_passed"] = value["actor_gate_passed"] and value["export_audit_passed"] and value["views_consistent"]
        atomic(file, value)
        return value

    def review_only(route, key, task, result):
        """Existing (e.g. frozen K4) fit: same views, frozen scorer and readback audit; no fitting."""
        chosen = review(route, Path(route["fit"]), task / "review")
        result.update(status="completed", selected=route.get("selected"), target_met=chosen["target_met"],
                      export_audit_passed=chosen["export_audit_passed"],
                      outcome="target_met" if chosen["target_met"] else "target_not_met",
                      failed_metrics=chosen["failed_metrics"],
                      pairing_contract_trajectory=chosen.get("pairing_contract_trajectory"))

    def execute(route):
        key = f"{route['key']}_{route['method']}"
        if stop.is_set() or key in results:
            return
        task = out / "routes" / key
        task.mkdir(parents=True, exist_ok=True)
        start = time.time()
        result = {"route": key, "key": route["key"], "method": route["method"], "actor_prior": route.get("actor_prior"), "actor_id": route.get("actor_id"),
                  "status": "running"}
        atomic(task / "state.json", result)
        try:
            if route.get("fit"):
                review_only(route, key, task, result)
                raise StopIteration
            fit = task / "fit"
            if fit.exists() and not (fit / "status.json").exists():
                fit.rename(task / f"fit_interrupted_{time.time_ns()}")
            job = {"input": route["input"], "method": route["method"], "output": str(fit), "mass_kg": route["mass_kg"],
                   "floor_m": route["floor_m"], "fit_config": str(pool), "actor_prior": route["actor_prior"],
                   "contract": route["contract"]}
            atomic(task / "job.json", job)
            if not (fit / "status.json").exists():
                try:
                    call(Path(__file__), ["fit", "--job", task / "job.json"], task / "fit.log")
                except subprocess.CalledProcessError:
                    pass
            status = read(fit / "status.json")
            if status["status"] != "completed":
                raise RuntimeError(f"fit failed: {status.get('error')}")
            selection = read(fit / "candidate_selection.json")
            atomic(task / "selection_frozen_before_R.json", {"selection_sha256": sha(fit / "candidate_selection.json"),
                                                            "selected": selection["selected"], "at_unix_s": time.time()})
            evaluated = {name: review(route, fit / "candidates" / name, task / "visited" / name)
                         for name in selection["qualities"]}
            if sha(fit / "candidate_selection.json") != read(task / "selection_frozen_before_R.json")["selection_sha256"]:
                raise ValueError("Selection changed during scoring")
            chosen = evaluated[selection["selected"]]
            for path in (str(ROOT / "utils/motiogen"), str(ROOT / "utils")):
                if path not in sys.path:
                    sys.path.insert(0, path)
            from motiogen.evalkit.k.actor_prior.attribution import candidate_secondary, classify_review, gold
            from motiogen.evalkit.k.actor_prior.reachability import input_witnesses
            try:
                witness = None if chosen["target_met"] else input_witnesses(
                    fit / "candidates" / selection["selected"] / "model.osim", route["input"], route["method"], route["contract"])
            except Exception as error:
                witness = {"error": str(error)}
            extra = {"failure_classes": classify_review(
                task / "visited" / selection["selected"], candidate_secondary(read(pool), selection["selected"]), witness,
                gold(route["contract"]))}
            if route.get("native_motion"):
                compare = task / "native_compare.json"
                if not compare.exists():
                    call(ROOT / "python/scripts/actor_prior_han_native.py",
                         ["--fit", fit / "candidates" / selection["selected"], "--native", route["native_motion"],
                          "--output", compare], task / "native_compare.log")
                extra["native_compare"] = read(compare)["summary"]
            result.update(status="completed", selected=selection["selected"],
                          hard_gates_passed=chosen["hard_gates_passed"], target_met=chosen["target_met"],
                          outcome=("hard_gate_failed" if not chosen["hard_gates_passed"] else
                                   "target_met" if chosen["target_met"] else "target_not_met"),
                          actor_gate=chosen["actor_gate"], trajectory_violations=chosen["trajectory_violations"],
                          failed_metrics=chosen["failed_metrics"], visited=len(evaluated),
                          visited_target_met=sum(v["target_met"] for v in evaluated.values()),
                          visited_hard_gates_passed=sum(v["hard_gates_passed"] for v in evaluated.values()),
                          runtime_candidate_failures=selection.get("failures", {}),
                          early_accepted=selection.get("budget", {}).get("early_accepted"),
                          same_model_candidates=selection.get("same_model_candidates"), **extra)
        except StopIteration:
            pass
        except Exception as error:
            result.update(status="failed", error=str(error), traceback=traceback.format_exc())
        result["elapsed_s"] = time.time() - start
        atomic(task / "result.json", result)
        with state:
            results[key] = result
        print(key, result["status"], result.get("outcome"), round(result["elapsed_s"]), flush=True)

    routes = registration["routes"]
    expected = {f"{r['key']}_{r['method']}" for r in routes}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(execute, r) for r in routes if f"{r['key']}_{r['method']}" not in results}
        while pending:
            done, pending = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for item in done:
                item.result()
            with state:
                atomic(out / "progress.json", {"finished": len(results), "expected": len(expected),
                                               "at_unix_s": time.time(), "stopped": stop.is_set()})
    changed = [p for p, h in registration["identity"].items() if sha(p) != h]
    summary = {"expected": len(expected), "finished": len(results),
               "status": {s: sum(r["status"] == s for r in results.values()) for s in ("completed", "failed")},
               "outcome": {o: sum(r.get("outcome") == o for r in results.values())
                           for o in ("target_met", "target_not_met", "hard_gate_failed")},
               "identity_changed_after_run": changed, "runner_sha256": sha(Path(__file__))}
    atomic(out / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 0 if summary["finished"] == len(expected) and not changed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "run"])
    parser.add_argument("--job", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.phase == "fit":
        return fit_child(args.job)
    if not 1 <= args.workers <= 12:
        raise ValueError("Worker cap is 12")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
