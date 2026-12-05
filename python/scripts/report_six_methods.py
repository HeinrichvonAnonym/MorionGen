"""Publish the signed roster's equal-clip distributions and stage denominators."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from audit_six_methods import audit_attempt
from kineload.evaluation import MANIFEST, OUT, PIN, ROOT, manifest
from run_six_methods import has_receipt, save

LAYERS = {
    "K": "kinematics",
    "X": "x",
    "M1": "m1_lower80_v1",
    "M2": "m2_lumbar324_v1",
    "M3": "m3_cervical72_v1",
}
REPORT = ROOT / "develop_logs/notes/20261205_benchmark_6baselines_eval"


def verified(ref, run=None):
    path = Path(ref["path"])
    if run and not path.resolve(strict=True).is_relative_to(run):
        raise ValueError(f"artifact outside its run: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError(f"artifact hash mismatch: {path}")
    return path


def collect(values, prefix, obj):
    if isinstance(obj, dict):
        for name, child in obj.items():
            collect(values, f"{prefix}.{name}", child)
    elif obj is None or (type(obj) in (float, int) and math.isfinite(obj)):
        values[prefix] = obj


def geometry(values, prefix, array):
    finite = array[np.isfinite(array)]
    values[prefix + ".finite_frames"] = len(finite)
    if finite.size:
        for field, num in zip(
            ("median", "p95", "peak"), np.percentile(finite, [50, 95, 100])
        ):
            values[prefix + "." + field] = float(num)


def clip_metrics(ledger, run, floor):
    values = {}
    k = ledger["stages"].get("kinematics", {}).get("data", {})
    collect(values, "K", k.get("metrics", {}))
    rms = values.get("K.position_m.rms")
    values["K.position_rms_mm"] = None if rms is None else 1000 * rms
    if "k" in k:
        with np.load(verified(k["k"], run), allow_pickle=False) as z:
            mask = z["domain_diagnostic_complete"].astype(bool)
            values["K.knee_domain.complete_frames"] = int(mask.sum())
            if mask.any():
                values["K.knee_domain.outside_pct"] = float(
                    100 * z["outside_musculoskeletal_domain"][mask].mean()
                )
    x = ledger["stages"].get("x", {}).get("data", {})
    collect(values, "X", x.get("x_tip", {}).get("metrics", {}))
    collect(values, "X.constraints", x.get("constraints", {}))
    collect(values, "X.eligibility", x.get("eligibility", {}))
    if isinstance(x.get("native_failures"), list):
        values["X.native_failure_count"] = len(x["native_failures"])
    for field in ("eligible_frames", "total_frames", "native_failures"):
        if field in x:
            collect(values, "X." + field, x[field])
    if "arrays" in x:
        with np.load(verified(x["arrays"], run), allow_pickle=False) as z:
            mask = z["eligible"].astype(bool)
            # Keep conditional-floor geometry in its own stratum.
            label = "" if floor else ".assumed_floor"
            clearance = z["polygons"][mask, :, :, 1].min(axis=(1, 2)) * 1000
            geometry(values, "X" + label + ".sole_height_mm", clearance)
            geometry(
                values,
                "X" + label + ".com_support_distance_mm",
                1000 * z["outside"][mask],
            )
            depth = np.maximum(-clearance, 0)
            geometry(values, "K" + label + ".penetration_mm", depth)
            finite = depth[np.isfinite(depth)]
            if finite.size:
                values["K" + label + ".penetration_gt_25mm_pct"] = float(
                    100 * (finite > 25).mean()
                )
    for layer in ("M1", "M2", "M3"):
        mod = ledger["modules"][LAYERS[layer]]
        collect(values, layer, mod["metrics"]["all_eligible"])
        series = mod["artifacts"].get("series")
        if series and layer == "M1":
            with np.load(verified(series, run), allow_pickle=False) as z:
                labels = z["act_labels"].tolist()
                cols = [labels.index(name) for name in z["muscle_names"]]
                acts = z["so_acts_50"][z["elig50"].astype(bool)][:, cols]
                finite = acts[np.isfinite(acts)]
                values["M1.activation.finite_entries"] = int(finite.size)
                values["M1.activation.expected_entries"] = int(acts.size)
                if finite.size:
                    values["M1.activation.p95"] = float(np.percentile(finite, 95))
        if series and layer == "M2":
            with np.load(verified(series, run), allow_pickle=False) as z:
                shear = z["l5s1_shear_n"]
                finite = shear[np.isfinite(shear)]
                if finite.size:
                    values["M2.ivd_loads.L5_S1.total_shear_peak_n"] = float(
                        finite.max()
                    )
    for field, value in list(values.items()):
        if field.endswith(".compression_max_bw") and value is not None and k.get("mass_kg") is not None:
            values[field.removesuffix("_bw") + "_n"] = value * k["mass_kg"] * 9.80665
    for layer, field in (
        ("M1", "so_convergence.SO_failure_fraction"),
        ("M3", "numerical_self_consistency.so_failure_fraction"),
    ):
        failure = values.get(layer + "." + field)
        if failure is not None:
            values[layer + ".so_failure_pct"] = 100 * failure
            values[layer + ".so_convergence_pct"] = 100 * (1 - failure)
    values["runtime.wall_seconds"] = ledger["runtime"]["wall_seconds"]
    return values


def stage_outcomes(ledger, row):
    stages = {}
    for layer, name in LAYERS.items():
        mod = layer.startswith("M")
        source = ledger["modules" if mod else "stages"].get(name, {})
        status = source.get("status", "missing")
        if layer == "X" and not source and ledger["external_loads"]["unsupported"]:
            status = "unsupported_load_type"
        gate = source.get("gate", {})
        applicable = source.get("applicable", True)
        # An unevaluated module envelope also stores false. It has no gate criteria.
        assessed = bool(gate.get("criteria")) and applicable
        stages[layer] = dict(
            status=status,
            applicable=applicable,
            gate_passed=gate.get("passed") if assessed else None,
            emitted_gate_passed=gate.get("passed"),
            reason=source.get("reason"),
        )
    if not row["has_head_rotation"] and stages["M3"]["status"] != "not_applicable":
        raise ValueError("pos2 M3 applicability drift")
    return stages


def distribution(rows, name):
    finite = [r["values"][name] for r in rows if r["values"].get(name) is not None]
    quantiles = (
        np.percentile(finite, [25, 50, 75, 95]).tolist() if finite else [None] * 4
    )
    missing_reasons = Counter()
    layer = name.split(".", 1)[0]
    for row in rows:
        if row["values"].get(name) is not None:
            continue
        status = row["stages"].get(layer, {}).get("status")
        if name.startswith("unavailable."):
            reason = "no_frozen_definition"
        elif status not in (None, "ok"):
            reason = status
        elif row.get("modality") == "pos2" and name.startswith("K.rotation_deg."):
            reason = "rotation_unobserved"
        elif row.get("contact") == "no_declared_floor" and name.startswith(
            ("K.penetration", "X.sole_height", "X.com_support_distance")
        ):
            reason = "floor_undeclared"
        else:
            reason = "no_finite_value"
        missing_reasons[reason] += 1
    return dict(
        roster_n=len(rows),
        missing_by_reason=dict(missing_reasons),
        finite_n=len(finite),
        missing_n=len(rows) - len(finite),
        **dict(zip(("p25", "median", "p75", "p95"), quantiles)),
        maximum=max(finite, default=None),
    )


def aggregate(rows, fields):
    stages = {}
    for layer in LAYERS:
        outcomes = [r["stages"][layer] for r in rows]
        applicable = sum(r["applicable"] for r in outcomes)
        evaluated = sum(r["gate_passed"] is not None for r in outcomes)
        passed = sum(r["gate_passed"] is True for r in outcomes)
        stages[layer] = dict(
            status_counts=dict(Counter(r["status"] for r in outcomes)),
            applicable_n=applicable,
            evaluated_gate_n=evaluated,
            passed_gate_n=passed,
            passed_per_applicable=(
                passed / applicable if applicable and layer.startswith("M") else None
            ),
            passed_per_evaluated=passed / evaluated if evaluated else None,
        )
    n = sum(r["complete"] for r in rows)
    return dict(
        roster_n=len(rows),
        complete_n=n,
        completion_rate=n / len(rows) if rows else None,
        full_chain_scientific_gate_rate=None,
        stages=stages,
        metrics={f: distribution(rows, f) for f in fields},
    )


def analyze(doc, digest):
    roster = {
        r["clip_id"]: r
        for r in json.loads(verified(doc["roster"]).read_bytes())["clips"]
    }
    if len(roster) != 840 or len(doc["clips"]) != 840:
        raise ValueError("roster cardinality mismatch")
    # Reconcile the complete attempt tree, including failures preceding a checkpoint.
    if {d.name for d in (OUT / "runs").iterdir()} != set(doc["clips"]):
        raise ValueError("attempt directories do not match registration")
    all_audits, rows = [], []
    builds = Counter()
    for key, lock in doc["clips"].items():
        if not has_receipt(key, digest):
            raise ValueError("missing checkpoint " + key)
        cp = json.loads((OUT / "checkpoints" / (key + ".json")).read_bytes())
        parent = OUT / "runs" / key
        for attempt in sorted(parent.iterdir()):
            all_audits.append(audit_attempt(doc, key, attempt))
        run = parent / cp["attempt"]
        ledger = json.loads((run / "run_ledger.json").read_bytes())
        row = roster[lock["clip_id"]]
        if (
            ledger["motion"]["motion_id"] != key
            or ledger["motion"]["source_path"] != row["files"][0]["path"]
        ):
            raise ValueError("clip identity mismatch " + key)
        if not json.loads(verified(ledger["access_audit"], run).read_bytes())["passed"]:
            raise ValueError("unsuccessful native audit " + key)
        prep = ledger["stages"].get("kinematics", {}).get("data", {})
        if prep and (
            prep["frames"] != lock["frames"]
            or prep["input_sha256"] != lock["files"][0]["sha256"]
            or prep["effective_height_m"] != doc["actor_spec"]["height_m"]
            or prep["mass_kg"] != doc["actor_spec"]["mass_kg"]
        ):
            raise ValueError("kinematic input or actor drift " + key)
        if (
            ledger["motion"]["fps"] != lock["fps"]
            or ledger["motion"]["has_head_rotation"] != lock["has_head_rotation"]
        ):
            raise ValueError("motion registration drift " + key)
        if (
            cp["parent_max"] != str(18 << 30)
            or ledger["runtime"]["budget"]["memory_swap_max"] != "0"
        ):
            raise ValueError("containment drift " + key)
        builds[ledger["provenance"]["wrapper_commit"]] += 1
        stages = stage_outcomes(ledger, row)
        values = clip_metrics(ledger, run, row["contact_regime"] == "floor_only")
        values["runtime.peak_bytes"] = cp["peak_bytes"]
        rows.append(
            dict(
                key=key,
                attempt=cp["attempt"],
                method=row["method"],
                clip_id=row["clip_id"],
                scenario=row["scenario"],
                contact=row["contact_regime"],
                modality=row["representation"],
                task=row["task"],
                seed=row["seed"],
                condition=row["condition_settings"],
                variant=row["variant"],
                text_level=row["text_level"],
                paraphrase=row["paraphrase"],
                stages=stages,
                complete=all(
                    s["status"] == "ok" for s in stages.values() if s["applicable"]
                ),
                values=values,
                ledger_sha256=cp["ledger_sha256"],
            )
        )
    receipt = dict(
        manifest_sha256=digest,
        clips=len(rows),
        attempts=len(all_audits),
        trace_files=sum(len(a["stages"]) for a in all_audits),
        forbidden_opens=sum(a["forbidden_opens"] for a in all_audits),
        attempts_detail=all_audits,
    )
    path = OUT / "full_access_receipt.json"
    save(path, receipt)
    if receipt["forbidden_opens"]:
        raise ValueError(f"forbidden opens require review: {path}")
    unavailable = {
        f"unavailable.{m['layer']}.{m['id']}"
        for m in doc["metrics"]
        if m["availability"] == "unavailable"
    }
    fields = sorted(unavailable.union(*(r["values"] for r in rows)))
    strata = defaultdict(list)
    for r in rows:
        strata[(r["method"], r["scenario"], r["contact"], r["modality"])].append(r)
    methods = {
        m: aggregate([r for r in rows if r["method"] == m], fields)
        for m in doc["methods"]
    }
    # Keep clip-level metrics on /media. The repository contains the full distributions.
    clip_path = OUT / "clip_outcomes.json"
    save(clip_path, rows)

    def bound(p):
        return dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())

    return dict(
        schema="six-methods-phase1-summary-v1",
        manifest=bound(MANIFEST),
        roster=doc["roster"],
        phase0=doc["prior_preregistration"],
        runner_commits=dict(builds),
        tests={
            name: bound(OUT / "tests" / filename)
            for name, filename in (
                ("dev_seal_119", "dev_pinned.xml"),
                ("release_and_allowlist_123", "dev_mounts.xml"),
                ("adapter_projector_masks_and_reporting_30", "report_regressions.xml"),
            )
        },
        actor=doc["actor_spec"],
        shared=doc["shared"],
        measures=doc["metrics"],
        policy=doc["aggregate"],
        methods=methods,
        strata=[
            dict(
                zip(("method", "scenario", "contact", "modality"), group),
                **aggregate(rr, fields),
            )
            for group, rr in sorted(strata.items())
        ],
        clip_outcomes=bound(clip_path),
        access={
            **bound(path),
            **{k: v for k, v in receipt.items() if k != "attempts_detail"},
        },
        batch_resources=[
            {
                **json.loads((OUT / f"batch_{i}_resources.json").read_bytes()),
                **json.loads((OUT / f"batch_{i}_complete.json").read_bytes()),
            }
            for i in range(1, 5)
        ],
    )


def render(data):
    lines = [
        "# Frozen KineLoad v0.1 held-out benchmark",
        "",
        "The November registration contains 644 generation rows across six methods. Expanding the eight registered PRIMAL switches gives 840 evaluation clips. Each clip has equal weight within its stratum. Different task families and contact regimes have separate rows.",
        "",
        f"All methods use the registered Protocol D v2 {data['actor']['actor_id']} actor at {data['actor']['mass_kg']} kg and {data['actor']['height_m']} m, the registered shoes, conditional pelvis unwrap and 0.20 s edge trim.",
        "",
        "## Completion and scientific gates",
        "",
        "| Method | Task family | Contacts | Input | Roster | Complete | M1 | M2 | M3 |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in data["strata"]:
        gates = [s["stages"][k] for k in ("M1", "M2", "M3")]
        cells = [
            f"{g['passed_gate_n']}/{g['applicable_n']} ({g['evaluated_gate_n']} assessed)"
            if g["applicable_n"]
            else "Inapplicable"
            for g in gates
        ]
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    [
                        s["method"],
                        s["scenario"].replace("_", " "),
                        s["contact"].replace("_", " "),
                        s["modality"],
                        s["roster_n"],
                        s["complete_n"],
                        *cells,
                    ],
                )
            )
            + " |"
        )
    for m in ("ardy", "kimodo"):
        lines.append(f"| {m} | No registered holdout | — | — | 0 | — | — | — | — |")
    lines += [
        "",
        "Completion requires successful applicable stages and a clean access receipt. Gate cells give passes per applicable roster and the number of assessed gates. Both position-only methods exclude M3. CHOIS declares an unsupported carried-object load. K and X do not emit a full-clip scientific gate. The full-chain scientific pass rate is therefore unavailable.",
        "",
        "## Physical measurements",
        "",
        "Cells show the median across clips, the interquartile range in brackets, the 95th percentile and finite clips divided by registered clips. Failed-gate clips contribute their finite measurements.",
        "",
    ]
    display = [
        (
            "Projection and contact geometry",
            [
                ("Position RMS (mm)", "K.position_rms_mm"),
                ("Rotation RMS (deg)", "K.rotation_deg.rms"),
                ("Penetration p95 (mm)", "K.penetration_mm.p95"),
                ("Sole height p95 (mm)", "X.sole_height_mm.p95"),
                ("Projected CoM distance p95 (mm)", "X.com_support_distance_mm.p95"),
            ],
        ),
        (
            "Residuals and lower-limb demand",
            [
                ("Force RMS (BW)", "X.force.rms"),
                ("CoM moment RMS (BW·H)", "X.moment_com.rms"),
                ("SO failure (%)", "M1.so_failure_pct"),
                ("Activation p95", "M1.activation.p95"),
                ("Reserve / ID RMS", "M1.consistency.lower_dof10.reserve_to_ID_ratio"),
            ],
        ),
        (
            "Spinal and cervical loads",
            [
                ("L5/S1 compression p95 (N)", "M2.ivd_loads.L5_S1.compression_p95_n"),
                ("L5/S1 shear p95 (N)", "M2.ivd_loads.L5_S1.total_shear_p95_n"),
                (
                    "C7–T1 compression p95 (N)",
                    "M3.cervical_loads.C7_T1.compression_p95_n",
                ),
                (
                    "C0–C1 compression p95 (N)",
                    "M3.cervical_loads.C0_C1.compression_p95_n",
                ),
            ],
        ),
        (
            "Runtime",
            [
                ("Elapsed (s)", "runtime.wall_seconds"),
                ("Peak RAM (bytes)", "runtime.peak_bytes"),
            ],
        ),
    ]
    for title, fields in display:
        lines += [
            "### " + title,
            "",
            "| Method / contacts | " + " | ".join(l for l, _ in fields) + " |",
            "|---|" + "---:|" * len(fields),
        ]
        for s in data["strata"]:
            vals = []
            for _, field in fields:
                x = s["metrics"].get(field)
                if not x or not x["finite_n"]:
                    vals.append(f"— (0/{s['roster_n']})")
                else:
                    vals.append(
                        "{median:.3g} [{p25:.3g}, {p75:.3g}], {p95:.3g} ({finite_n}/{roster_n})".format(
                            **x
                        )
                    )
            lines.append(
                "| "
                + s["method"]
                + " / "
                + s["contact"].replace("_", " ")
                + " | "
                + " | ".join(vals)
                + " |"
            )
        lines.append("")
    lines += [
        "Positive projected CoM distance means the projection lies outside the active support polygon. Positive sole height can include flight. The JSON includes the native physical readouts, joint reaction forces, peak loads, status counts and all registered metric definitions. PRIMAL trials without a declared floor retain separate assumed-floor diagnostics. ZMP margin, full-clip tipping and floating classifications, foot skating, full-joint ROM violations and framewise reserve-ratio quantiles have no matching frozen estimator.",
        "",
        "## Reproducibility and access",
        "",
        f"The signed roster completed four checkpointed batches under a 16 GiB memory-high setting, an 18 GiB hard parent limit and zero swap. Each batch used up to ten single-threaded clip workers. The access audit covered {data['access']['attempts']} attempts and {data['access']['trace_files']} stage traces. It found {data['access']['forbidden_opens']} forbidden opens.",
        "",
        f"Manifest SHA-256 `{data['manifest']['sha256']}`. Access receipt SHA-256 `{data['access']['sha256']}`.",
        "",
        f"[Structured summary]({REPORT.name}.summary.json) · [Full access receipt]({data['access']['path']}) · [Clip outcomes]({data['clip_outcomes']['path']})",
        "",
    ]
    return "\n".join(lines)


def main():
    digest = PIN.read_text().strip()
    doc = manifest(str(MANIFEST), digest)
    for i in range(1, 5):
        marker = OUT / f"batch_{i}_complete.json"
        if not marker.exists() or json.loads(marker.read_bytes())["manifest"] != digest:
            raise SystemExit(f"batch {i} has no signed completion receipt")
    data = analyze(doc, digest)
    summary = REPORT.with_suffix(".summary.json")
    summary.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    )
    REPORT.with_suffix(".md").write_text(render(data))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    if parser.parse_args().smoke:
        from six_methods_smoke_report import publish
        publish()
    else:
        main()
