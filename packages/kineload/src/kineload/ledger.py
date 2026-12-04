import json
import math
import statistics
from collections import Counter, defaultdict
from .io import digest, read_json


def numeric_leaves(value, prefix=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from numeric_leaves(v, (prefix + "." if prefix else "") + k)
    elif (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        yield prefix, float(value)


def aggregate_ledgers(ledger_paths):
    seen = {}
    groups = {}
    for path in ledger_paths:
        d = read_json(path)
        if d.get("schema_version") != "kineload-run-ledger-v1":
            raise ValueError("unsupported ledger schema")
        sig = digest(d)
        run_id = d["run_id"]
        if run_id in seen:
            if seen[run_id] != sig:
                raise ValueError("conflicting duplicate run_id: " + run_id)
            continue
        seen[run_id] = sig
        for mid, m in d["modules"].items():
            x = m["x_kernel_ref"]
            motion = d["motion"]
            ext = m.get("extensions", {})
            dims = dict(
                x_kernel=x,
                module_id=mid,
                module_version=m["version"],
                impact_regime=motion["impact_regime"],
                support_regime=motion.get(
                    "resolved_support_regime", motion["support_regime"]
                ),
                config_fingerprint=ext.get("config_fingerprint"),
                input_representation=motion["source_format"],
                metric_units=ext.get("metric_units", {}),
            )
            key = digest(dims)
            if key not in groups:
                groups[key] = {"dimensions": dims, "rows": []}
            groups[key]["rows"].append(m)
    result = []
    for g in groups.values():
        rows = g.pop("rows")
        status = Counter(r["status"] for r in rows)
        denom = [r for r in rows if r["applicable"] and r["status"] != "skipped"]
        passed = sum(r["status"] == "ok" and r["gate"]["passed"] for r in denom)
        report = {
            **g,
            "runs": len(rows),
            "applicable_denominator": len(denom),
            "gate_passing": passed,
            "gate_rate": passed / len(denom) if denom else None,
            "status_counts": dict(status),
            "metrics": {},
        }
        for view in ("all_eligible", "gate_passing"):
            vals = defaultdict(list)
            for row in rows:
                if view == "gate_passing" and not (
                    row["status"] == "ok" and row["gate"]["passed"]
                ):
                    continue
                for k, v in numeric_leaves(row["metrics"][view]):
                    vals[k].append(v)
            report["metrics"][view] = {
                k: {
                    "n": len(v),
                    "mean": statistics.fmean(v),
                    "median": statistics.median(v),
                }
                for k, v in sorted(vals.items())
            }
        result.append(report)
    return {
        "schema_version": "kineload-aggregate-v1",
        "unique_runs": len(seen),
        "groups": result,
    }


def summary(d):
    lines = [
        "# kineload run " + d["run_id"],
        "",
        f"Actor: {d['actor']['actor_id']}; motion: {d['motion']['motion_id']}",
        f"Elapsed: {d['runtime'].get('wall_seconds',0):.3f} s; cgroup peak: {d['runtime'].get('memory_peak_bytes')} bytes; swap limit: 0",
        "",
        "| Module | Status | Gate | Reason |",
        "|---|---|---|---|",
    ]
    for k, r in d["modules"].items():
        lines.append(
            f"| {k} | {r['status']} | {r['gate']['passed']} | {r['reason'] or ''} |"
        )
    lines += [
        "",
        "Gate failures are retained in all_eligible. No parameter tuning or trial replacement.",
        "M3 consumes head/thorax observations, with no foot-wrench injection.",
        "Noise-floor references describe the frozen CARBON Dev population; missing references remain null.",
        "",
        "## Stage receipts",
        "",
        "```json",
        json.dumps(d["stages"], ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)
