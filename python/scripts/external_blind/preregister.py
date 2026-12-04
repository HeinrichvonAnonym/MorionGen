"""Build the signed-input roster from audited Phase 0 receipts; never open C3D payloads."""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from boundary import (
    BASE,
    BASELINE,
    CODE,
    FORBIDDEN,
    OUT,
    ROOT,
    STUDIES,
    allowed,
    write_json,
)
from resources import estimate

CONFIG = Path("config/evalkit_osim_alignment_v1")
MANIFEST = CONFIG / "external_blind_grouvel_laas_prereg_v1.json"
SOURCE_RECEIPT = "metadata_final"
SUITE = "suite_final"
ADAPTER_TEST = "adapter_final"
ASSET_MODELS = [
    (
        Path(
            "/home/heinrich/.local/share/opensimcreator/resources/OpenSimCreator/models/RajagopalModel/RajagopalLaiUhlrich2023.osim"
        ),
        "8f30d0b64750b87eb7f705907862590535212b4afd7e919faa3fd7d1683d22ec",
    ),
    (
        BASE / "third_party_models/fbls/FBLSmodel.osim",
        "d9b00516805c9221663c4e971fe7ec53d537293f39f02fbab7c6f324283a1ce4",
    ),
    (
        BASE / "third_party_models/mortensen2018/Mortensen2018.osim",
        "f85b25349a0132938769c18a9f1e6c3049b6e1395c12ffb693e03f38e51acf0b",
    ),
]
COMPARATORS = [
    "docs/validation/protocol_d_v2/phase2_reverification.md",
    "develop_logs/notes/20261203_m2_protocol_d_v2_j_recheck.md",
    "develop_logs/notes/20261202_m1_opencap_dev_pilot.md",
    "develop_logs/notes/20261130_s8_core2b_opencap_confirmation.md",
    "develop_logs/notes/20261202_m2_m3_dev_pilot.md",
]
POLICIES = [
    "protocol_d_v2",
    "kx2a_execution_v1",
    "kx1_execution_policy_v1",
    "s8_core1_protocol_v1",
    "m1_opencap_frozen_config_v1",
    "m2_fbls_frozen_config_v1",
    "m3_hyoid_frozen_config_v1",
    "s8_core2b_xpred_frozen_manifest_v1",
    "grouvel_optical_v1",
    "laas_optical_v1",
    "s7_development_panel_v2",
    "s6_projection_v3_3",
]


def sha(p):
    with allowed(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def frozen_paths():
    paths = set(ROOT / CONFIG / (n + ".json") for n in POLICIES)
    paths.update(ROOT / p for p in COMPARATORS)
    paths.add(ROOT / "config/evalkit_actor_prior_v1/contracts/rajagopal_base.json")
    paths.add(ROOT / "packages/kineload/pyproject.toml")
    for folder, patterns in [
        ("packages/kineload/src/kineload", ("**/*.py", "data/*.json")),
        (
            "utils/motiogen/evalkit/alignment",
            (
                "protocol_d_v2*/*.py",
                "m[123]*solver.py",
                "m[123]*metrics.py",
                "core/*.py",
                "s8_core*.py",
                "s7*.py",
                "pig_tracking.py",
            ),
        ),
        (
            "python/scripts",
            (
                "protocol_d_v2*.py",
                "s8_core2a_v3*.py",
                "x_tipping_v2_geometry.py",
                "x_tipping_injection.py",
                "s7_*.py",
            ),
        ),
    ]:
        for pattern in patterns:
            paths.update((ROOT / folder).glob(pattern))
    paths.update(CODE.glob("*.py"))
    return sorted(paths)


def locks():
    result = {str(p.relative_to(ROOT)): sha(p) for p in frozen_paths()}
    for p, expected in ASSET_MODELS:
        if sha(p) != expected:
            raise ValueError("frozen model changed: " + str(p))
        result[str(p)] = expected
    return result


def build():
    root = OUT / "audit" / SOURCE_RECEIPT
    for name in (SOURCE_RECEIPT, SUITE, ADAPTER_TEST):
        if not load(OUT / "audit" / name / "receipt.json")["passed"]:
            raise ValueError("failed prerequisite: " + name)
    if not re.search(
        r"^119 passed in ", (OUT / "audit" / SUITE / "stdout.log").read_text(), re.M
    ):
        raise ValueError("expected 119 tests, zero skipped")
    records = load(root / "records.json")
    profiles = load(root / "profiles.json")
    codes = load(root / "published_plates.json")
    subjects = {}
    for rec in records:
        study = rec["study"]
        actor = (
            study
            + "/"
            + (rec["id"].split("_")[0] if study == "grouvel" else rec["id"][:2])
        )
        if actor in subjects:
            continue
        if study == "grouvel":
            meta = next(
                r["anthropometry"]
                for r in records
                if r["id"] == actor.split("/")[1] + "_S01_Static_01"
            )
            subjects[actor] = dict(
                mass_kg=meta["WEIGHT_KG"]["values"][0],
                height_m=meta["HEIGHT_MM"]["values"][0] / 1000,
                sex=meta["GENDER"]["values"][0],
                leg_lengths_mm=[
                    meta[k]["values"][0] for k in ("LLEGLENGTH_MM", "RLEGLENGTH_MM")
                ],
                evidence="SUBJECTS block of actor Static_01 C3D; stature audit only",
            )
        else:
            subjects[actor] = dict(
                mass_kg=None,
                height_m=None,
                sex=None,
                evidence="No linked actor-specific demographics; duplicated author-model template and five-person thesis group are inadmissible.",
            )
    calibration = set()
    for actor in subjects:
        a = actor.split("/")[1]
        if actor.startswith("grouvel/"):
            calibration.update(a + "_S01_CalibrationTask_" + i for i in ("02", "03"))
        else:
            for action in ("PKLP", "PKLT"):
                calibration.add(
                    min(
                        r["id"]
                        for r in records
                        if r["id"].startswith(a) and r["id"].endswith("_" + action)
                    )
                )
    roster = []
    for r in records:
        study, trial = r["study"], r["id"]
        g = study == "grouvel"
        actor = study + "/" + (trial.split("_")[0] if g else trial[:2])
        action = trial.split("_")[2 if g else 1]
        role = "calibration" if trial in calibration else "evaluation"
        names = set(profiles[r["profile"]]["named_points"])
        trunk = {"C7", "T10"} <= names and (
            {"CLAV", "STRN"} if g else {"STR", "SUP"}
        ) <= names
        head = (
            {"LFHD", "RFHD", "LBHD", "RBHD"} if g else {"LTEMP", "RTEMP", "SEL"}
        ) <= names
        hands = [
            (s + "WRA" in names and s + "WRB" in names)
            if g
            else (s + "RS" in names and s + "US" in names)
            for s in "LR"
        ]
        code = codes.get(trial)
        if role == "calibration":
            category = "calibration"
        elif not trunk:
            category = "insufficient_named_markers"
        elif not g:
            category = "parkour_" + action
        elif code is not None:
            category = ("running" if action == "Running" else "walking") + (
                "_assigned" if set(code) & set("LR") else "_no_correct_plate"
            )
        elif action in ("SitToStand", "Sitting", "TUG"):
            category = "chair_or_stool"
        elif action == "Static":
            category = "static_no_plate"
        else:
            category = action
        k = role == "evaluation" and trunk
        force = (
            "primary_candidate"
            if category == "walking_assigned"
            else "dynamic_candidate"
            if category == "running_assigned"
            else "unavailable"
        )
        hasmass = subjects[actor]["mass_kg"] is not None
        # M1 convergence is a model diagnostic with J, including static kinematics.
        m1 = k and hasmass and category not in ("chair_or_stool", "Synchronization")
        roster.append(
            dict(
                actor=actor,
                id=trial,
                role=role,
                action=action,
                stratum=category,
                source=r["file"],
                source_sha256=r["source_sha256"],
                header_sha256=r["header_sha256"],
                profile=r["profile"],
                frames=r["frames"],
                hz=r["marker_hz"],
                plates=r["plate_count"],
                plate_assignment=code,
                trunk=trunk,
                head=head,
                left_right_wrist=hands,
                K=k,
                X_truth=force,
                M1=m1,
                M2=force != "unavailable" and hasmass,
                M3=k and head and hasmass,
            )
        )
    locomotion = [
        r
        for r in roster
        if r["action"] in ("Gait", "FastGait", "SlowGait", "Running", "2minWalk")
    ]
    if any(
        r["plate_assignment"] is None or r["plate_assignment"] == "NA"
        for r in locomotion
    ):
        raise ValueError("publisher and source motion rosters disagree")
    if (
        len(locomotion) != 186
        or sum(bool(set(r["plate_assignment"]) & set("LR")) for r in locomotion) != 141
    ):
        raise ValueError("unexpected Grouvel attribution coverage")
    if (
        len(roster) != 402
        or len({r["id"] for r in roster}) != 402
        or sum(r["role"] == "calibration" for r in roster) != 28
    ):
        raise ValueError("denominator mismatch")
    for actor in subjects:
        if sum(r["role"] == "calibration" and r["actor"] == actor for r in roster) != 2:
            raise ValueError(actor)
    counts = {}
    for study in STUDIES:
        rows = [r for r in roster if r["actor"].startswith(study + "/")]
        counts[study] = dict(
            trials=len(rows),
            actors=len(set(r["actor"] for r in rows)),
            frames=sum(r["frames"] for r in rows),
            calibration=sum(r["role"] == "calibration" for r in rows),
            strata=dict(Counter(r["stratum"] for r in rows)),
            K=sum(r["K"] for r in rows),
            X_truth=dict(Counter(r["X_truth"] for r in rows)),
            M1=sum(r["M1"] for r in rows),
            M2=sum(r["M2"] for r in rows),
            M3=sum(r["M3"] for r in rows),
            M3_kinematic=sum(r["K"] and r["head"] for r in rows),
        )
    evidence = [
        root / n
        for n in (
            "records.json",
            "profiles.json",
            "published_plates.json",
            "anthropometry.json",
            "mounts.json",
            "receipt.json",
            "laas_methods.json",
            "grouvel_methods.json",
        )
    ]
    for name in (SUITE, ADAPTER_TEST):
        evidence.extend(
            OUT / "audit" / name / n
            for n in ("receipt.json", "mounts.json", "stdout.log")
        )
    evidence.extend(
        (BASE / "datasets" / STUDIES[study] / f)
        for study, f in [
            ("grouvel", "supplementary/grouvel_2023_published_official.pdf"),
            ("laas", "metadata/maldonado_thesis_2017.txt"),
        ]
    )
    payload = dict(
        schema="external-blind-grouvel-laas-prereg-v1",
        baseline=BASELINE,
        gate="STOP_GATE_1",
        phase1_authorized=False,
        branch="codex/external-blind-grouvel-laas-v1",
        data_roots={k: str(BASE / "datasets" / v / "raw") for k, v in STUDIES.items()},
        output_root=str(OUT),
        tmpdir=str(OUT / "tmp"),
        forbidden_path_regex=FORBIDDEN,
        study_policy=load(CODE / "policy.json"),
        assets=locks(),
        evidence={str(f): sha(f) for f in evidence},
        metadata_profiles=str(root / "profiles.json"),
        historical_whole_source_hash_policy="Copied from the November inventory. Independently verify all 402 complete files after approval before numerical evaluation; Phase 0 verifies size and current header/parameter SHA only.",
        subjects=subjects,
        counts=counts,
        resources=estimate(roster, BASE),
        roster=roster,
    )
    payload["assets"][str((CODE / "policy.json").relative_to(ROOT))] = sha(
        CODE / "policy.json"
    )
    return payload


def freeze(attempt):
    from boundary import isolated, PYTHON

    if (
        subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip()
        != "codex/external-blind-grouvel-laas-v1"
    ):
        raise RuntimeError("wrong branch")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", BASELINE, "HEAD"], cwd=ROOT, check=True
    )
    files = frozen_paths()
    pinned = [str(p.relative_to(ROOT)) for p in files if not p.is_relative_to(CODE)]
    subprocess.run(
        ["git", "diff", "--quiet", BASELINE, "--", *pinned], cwd=ROOT, check=True
    )
    mounts = [(p, str(p)) for p in files if not p.is_relative_to(CODE)]
    mounts += [(CODE, str(CODE))] + [(p, str(p)) for p, _ in ASSET_MODELS]
    audit = OUT / "audit"
    for name in (SUITE, ADAPTER_TEST, SOURCE_RECEIPT):
        for f in (audit / name).glob("*.json"):
            mounts.append((f, str(f)))
        log = audit / name / "stdout.log"
        mounts.append((log, str(log)))
    history = BASE / "outputs"
    actor = history / "20261202_protocol_d_v2/phase1_JlUWVZtJ/han__s001"
    muscle = history / "20261202_m2_m3_upper_validation"
    evidence = [actor / f for f in ("native", "stress/C_new", "X_Tip/new", "target")]
    evidence += list((actor.parent / "execution").glob("full_han__s001_*.json"))
    evidence += [
        muscle / "m2_fbls/dev_full/exp1/PhysON_J/han__s001",
        muscle / "m3_hyoid/dev_full/exp1/PhysON_lp6/h000",
        history / "20261202_m1_opencap_pilot/logs/phase2_03_dev_shard_0.trace",
    ]
    evidence += list(
        (history / "20261202_m1_opencap_pilot/runs_14dof/subject3").glob("*/J_PhysON")
    )
    evidence += [
        BASE
        / "datasets"
        / STUDIES["grouvel"]
        / "supplementary/grouvel_2023_published_official.pdf",
        BASE / "datasets" / STUDIES["laas"] / "metadata/maldonado_thesis_2017.txt",
    ]
    mounts += [(p, str(p)) for p in evidence]
    isolated(attempt, mounts, [PYTHON, "-B", str(CODE / "preregister.py"), "candidate"])
    candidate = audit / attempt / "candidate.json"
    # Exclusive publication: preserve a previously frozen manifest even on a retry.
    import shutil

    with candidate.open("rb") as inp, (ROOT / MANIFEST).open("xb") as out:
        shutil.copyfileobj(inp, out)
    if sha(candidate) != sha(ROOT / MANIFEST):
        raise OSError("publication digest mismatch")
    write_json(
        audit / attempt / "manifest_lock.json",
        {"sha256": sha(candidate), "repo_path": str(MANIFEST)},
    )
    print(sha(candidate))


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "candidate":
        write_json(Path("/receipt/candidate.json"), build())
    else:
        freeze(sys.argv[1])
