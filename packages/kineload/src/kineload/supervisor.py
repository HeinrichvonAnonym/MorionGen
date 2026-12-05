import copy
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from .io import read_json, read_ref, write_json, asset, digest, clean
from .specs import RunConfig
from .registry import (
    default_modules,
    default_x,
    default_inputs,
    ordered_modules,
    envelope,
)
from .provenance import module_config, AKX_COMMIT, M_COMMIT, DATA
from .runtime import execute_job, require_budget, cgroup_stats
from .security import deny_name, checked_path
from .ledger import summary

DISK = "/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen"


def compatibility(cfg, out, prep, x, plugin):
    if plugin.prepare_backend is None:
        return None, [], None
    directory = out / "compat" / plugin.plugin_id
    directory.mkdir(parents=True)
    job = {
        "name": plugin.plugin_id + "_prepare",
        "source": plugin.prepare_source,
        "backend": plugin.prepare_backend,
        "config": cfg,
        "output": str(out),
        "stage_dir": str(directory),
        "inputs": {"kinematics": prep, "x": x},
    }
    r = execute_job(job, out)
    if r["status"] != "ok":
        raise RuntimeError(r.get("reason"))
    return str(directory), r["data"].get("mounts", []), r


def noise_ref(plugin, cfg):
    registry = read_json(DATA / "noise_floors.json")
    row = registry.get(plugin.plugin_id)
    if not row:
        return {
            "sigma_conv": None,
            "mdd_95": None,
            "unit": None,
            "source_config_sha256": None,
            "reason": "no authoritative frozen noise-floor reference registered",
        }
    representation = "pos2" if cfg["motion"]["source_format"] == "pos2" else "rot6"
    support = cfg["motion"]["resolved_support_regime"]
    cohort = cfg["actor"]["extensions"].get(
        "cohort",
        "han_optical" if cfg["actor"]["actor_id"].startswith("han/") else "unknown",
    )
    key = (
        {"support_regime": support, "cohort": cohort}[row["stratify_by"]]
        + "/"
        + representation
    )
    value = row["values"].get(key)
    if not value:
        return {
            "sigma_conv": None,
            "mdd_95": None,
            "unit": None,
            "source_config_sha256": None,
            "reason": "no matching frozen cohort/support/representation ruler",
        }
    return {
        **value,
        "source_config_sha256": asset(DATA / "noise_floors.json")["sha256"],
        "source": row["source"],
        "reference_scope": "CARBON Dev; not re-estimated for Protocol D v2",
    }


def execute(config, out):
    start = time.monotonic()
    evaluation = config.get("extensions", {}).get("evaluation")
    if evaluation is not None:
        from .security import authorize_evaluation
        authorize_evaluation(evaluation, out, config)
    budget = require_budget()
    obj = RunConfig.from_dict(config)
    cfg = obj.to_dict()
    r = cfg["runtime"]
    modules = default_modules()
    xregistry = default_x()
    inputs = default_inputs()
    cfg["actor"]["effective_mass_kg"] = obj.actor.effective_mass_kg
    cfg["motion"]["resolved_support_regime"] = obj.motion.support_regime
    if obj.motion.support_regime == "auto":
        cfg["motion"]["resolved_support_regime"] = obj.motion.extensions.get(
            "authorized_support_regime", "unknown"
        )
    xplugin = xregistry.get(obj.x.kernel, obj.x.version)
    xplugin.validate_x(obj.x)
    requested_loads = copy.deepcopy(cfg["x"]["external_loads"])
    declared = xplugin.resolve_loads(obj.x)
    cfg["x"]["external_loads"] = declared
    stage_receipts = {}
    results = {}
    active = []
    verified = []
    for spec in ordered_modules(obj.modules, modules):
        p = modules.get(spec.module_id, spec.version)
        result = envelope(spec, p, obj.motion)
        if spec.family != p.family:
            raise ValueError("module family mismatch")
        if not spec.enabled:
            result.update(status="skipped", reason="disabled")
        elif result["applicable"]:
            frozen, ref = p.validate_config(spec, r[p.source + "_root"])
            verified.append(ref) if ref else None
            if frozen.get("base_model"):
                from .io import verify

                verify(frozen["base_model"])
                verified.append(frozen["base_model"])
            result["extensions"].update(
                config_fingerprint=digest(
                    {
                        "plugin": p.describe(),
                        "config": ref["sha256"] if ref else None,
                        "parameters": spec.params_override,
                        "x_scoring": (
                            {
                                "edge_trim_seconds": obj.x.edge_trim_seconds,
                                "eligibility_policy": "upstream_or_segment_edge_trim_v1",
                            }
                            if "x" in p.requires
                            else None
                        ),
                        "loads": (
                            [
                                {
                                    k: l.get(k)
                                    for k in (
                                        "kind",
                                        "target_bodies",
                                        "frame",
                                        "params",
                                        "constant_mass_kg",
                                        "wrench_6d",
                                    )
                                }
                                for l in declared
                            ]
                            if "x" in p.requires or p.uses_load_declarations
                            else []
                        ),
                        "model_mode": cfg["actor"]["model_mode"],
                    }
                ),
                metric_units={},
            )
            active.append((spec, p))
        results[spec.module_id] = result
    unsupported = [l for l in declared if l["kind"] not in xplugin.capabilities]
    external = {
        "policy": r["unsupported_load_policy"],
        "declared": requested_loads,
        "resolved": declared,
        "injected": [],
        "unsupported": [
            {**l, "status": "unsupported_in_kernel_v1"} for l in unsupported
        ],
        "unmeasured_support": {},
    }
    prep = None
    xdata = None
    need_kin = bool(active) or (obj.x.enabled and not unsupported)
    if need_kin:
        try:
            input_plugin = inputs.get(obj.motion.source_format)
        except ValueError:
            raise NotImplementedError(
                "input format is reserved without an installed adapter: "
                + obj.motion.source_format
            ) from None
        job = {
            "name": "kinematics",
            "source": "akx",
            "backend": "kineload.backends.akx:prepare",
            "input_backend": input_plugin.backend,
            "config": cfg,
            "output": str(out),
            "stage_dir": str(out / "kinematics"),
            "inputs": {},
        }
        print("kineload: fresh actor calibration and K", flush=True)
        stage_receipts["kinematics"] = execute_job(job, out)
        if stage_receipts["kinematics"]["status"] == "ok":
            prep = stage_receipts["kinematics"]["data"]
    if prep is not None and obj.x.enabled and not unsupported:
        job = {
            "name": "x",
            "source": xplugin.source,
            "backend": xplugin.backend,
            "config": cfg,
            "output": str(out),
            "stage_dir": str(out / "x"),
            "inputs": {"kinematics": prep},
        }
        print("kineload: X/J and X_Tip", flush=True)
        stage_receipts["x"] = execute_job(job, out)
        if stage_receipts["x"]["status"] == "ok":
            xdata = stage_receipts["x"]["data"]
            external["injected"] = xdata["injected"]

    def run_one(spec, p):
        result = results[spec.module_id]
        dependencies = set(spec.depends_on) | set(p.requires)
        if (
            not prep
            or ("x" in dependencies and xdata is None)
            or any(d in results and results[d]["status"] != "ok" for d in dependencies)
        ):
            result.update(
                status=(
                    "unsupported_load_type"
                    if unsupported and "x" in dependencies
                    else "skipped"
                ),
                reason="required dependency unavailable",
            )
            return
        if "x" in p.requires and any(l["kind"] not in p.capabilities for l in declared):
            result.update(
                status="unsupported_load_type",
                reason="module plugin does not support declared load channel",
            )
            return
        print("kineload: " + spec.module_id, flush=True)
        try:
            compat, mounts, preparation = compatibility(cfg, out, prep, xdata, p)
            if preparation is not None:
                stage_receipts[spec.module_id + ".prepare"] = preparation
            job = {
                "name": spec.module_id,
                "plugin_id": p.plugin_id,
                "source": p.source,
                "backend": p.backend,
                "config": cfg,
                "output": str(out),
                "stage_dir": str(out / spec.module_id),
                "compat_dir": compat,
                "mounts": mounts,
                "inputs": {"kinematics": prep, "x": xdata},
            }
            receipt = execute_job(job, out)
            stage_receipts[spec.module_id] = receipt
            result["status"] = receipt["status"]
            result["reason"] = receipt.get("reason")
            if receipt["status"] != "failed":
                data = receipt["data"]
                g = data["gate"]
                result["gate"].update(g)
                result["metrics"]["all_eligible"] = clean(data["metrics"])
                if g["passed"]:
                    result["metrics"]["gate_passing"] = copy.deepcopy(
                        result["metrics"]["all_eligible"]
                    )
                result["artifacts"] = data.get("artifacts", {})
                result["reason"] = data.get("reason")
                result["extensions"]["metric_units"] = data.get("metric_units", {})
                result["x_kernel_ref"] = (
                    xdata["kernel_ref"] if "x" in p.requires and xdata else None
                )
                result["noise_floor_ref"] = noise_ref(p, cfg)
                result["extensions"].update(
                    files_opened=receipt.get("access", {}).get("opens"),
                    load_name=data.get("load_name"),
                    injected_channels=data.get(
                        "injected_channels",
                        external["injected"] if "x" in p.requires else [],
                    ),
                    compatibility_mounts=mounts,
                    plugin=clean(data.get("extensions", {})),
                )
                if "unmeasured_support" in data:
                    external["unmeasured_support"][spec.module_id] = data[
                        "unmeasured_support"
                    ]
        except Exception as e:
            result.update(status="failed", reason=type(e).__name__ + ": " + str(e))

    from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
    import threading

    heavy = threading.Semaphore(1)

    def guarded(spec, p):
        if p.heavy:
            with heavy:
                run_one(spec, p)
        else:
            run_one(spec, p)

    pending = list(active)
    running = {}
    done = set(results) - {s.module_id for s, p in active}
    with ThreadPoolExecutor(max_workers=r["workers"]) as pool:
        while pending or running:
            for spec, p in list(pending):
                module_deps = (set(spec.depends_on) | set(p.requires)) & set(results)
                if module_deps <= done and len(running) < r["workers"]:
                    running[pool.submit(guarded, spec, p)] = spec.module_id
                    pending.remove((spec, p))
            if not running:
                if pending:
                    raise RuntimeError("module scheduling deadlock")
                break
            finished, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
                done.add(running.pop(future))
    from .audit import audit_run

    access_audit = audit_run(out)
    write_json(out / "access_audit.json", access_audit)
    after = cgroup_stats()
    frozen_assets = {a["path"]: a for a in verified}
    for receipt in stage_receipts.values():
        for a in receipt.get("frozen_assets", []) + receipt.get("imported_code", []):
            frozen_assets[a["path"]] = a
    source_assets = []
    # Assets declared for read access are metadata allowlists, not all consumed inputs.
    for log in (out / "logs").glob("*.access.jsonl"):
        for line in log.read_text().splitlines():
            entry = json.loads(line)
            if (
                not entry["write"]
                and entry["path"] not in frozen_assets
                and not entry["path"].startswith(str(out))
            ):
                source_assets.append(entry["path"])
    wrapper = cfg["extensions"].get(
        "kineload_build", {"commit": None, "state": "unknown"}
    )
    ledger = {
        "schema_version": "kineload-run-ledger-v1",
        "run_id": out.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "akx_commit": AKX_COMMIT,
            "m_commit": M_COMMIT,
            "wrapper_commit": wrapper["commit"],
            "wrapper_build": wrapper,
            "frozen_assets": list(frozen_assets.values()),
            "read_source_paths": sorted(set(source_assets)),
            "input_assets": [
                asset(p) for p in sorted(set(source_assets) & set(r["read_paths"]))
            ],
        },
        "actor": {**cfg["actor"], "actual": prep},
        "motion": {
            **cfg["motion"],
            "input_sha256": prep.get("input_sha256") if prep else None,
        },
        "external_loads": external,
        "x": cfg["x"],
        "modules": results,
        "access_audit": asset(out / "access_audit.json"),
        "stages": stage_receipts,
        "runtime": {
            "wall_seconds": time.monotonic() - start,
            "memory_peak_bytes": (
                int(after["memory_peak"]) if after["memory_peak"] else None
            ),
            "budget": budget,
            "final_cgroup": after,
            "workers_requested": r["workers"],
            "workers_effective": r["workers"],
            "scheduler": "dependency DAG; at most one heavy module",
        },
        "extensions": cfg["extensions"],
    }
    write_json(out / "run_ledger.json", ledger)
    with (out / "summary.md").open("x") as f:
        f.write(summary(ledger))
    print("kineload: ledger " + str(out / "run_ledger.json"), flush=True)
    return (
        1
        if (stage_receipts and not access_audit["passed"])
        or any(v["status"] == "failed" for v in stage_receipts.values())
        or any(
            v["status"] == "failed"
            or (
                v["status"] == "unsupported_load_type"
                and r["unsupported_load_policy"] == "error"
            )
            for v in results.values()
        )
        else 0
    )


def main():
    return execute(read_json(sys.argv[1]), Path(sys.argv[2]))


if __name__ == "__main__":
    sys.exit(main())
