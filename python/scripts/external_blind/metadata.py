"""Inventory only canonical C3D parameter sections and source-method metadata."""

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


from boundary import BASE, CODE, HISTORY, PYTHON, STUDIES, allowed, isolated, write_json


def file_mounts():
    mounts = [(CODE, "/code")]
    for study, dirname in STUDIES.items():
        root = allowed(BASE / "datasets" / dirname / "raw")
        pattern = (
            "researchdata/P??_S??/RAW_DATA/*.c3d"
            if study == "grouvel"
            else "c3d/c3d/*.c3d"
        )
        records = []
        for p in sorted(root.glob(pattern)):
            if p.name.startswith("._"):
                continue
            regex = (
                r"P\d{2}_S\d{2}_[A-Za-z0-9]+_\d{2}\.c3d"
                if study == "grouvel"
                else r"[a-z]{2}\d{2}_PK[A-Z]{2}\.c3d"
            )
            if not re.fullmatch(regex, p.name):
                raise ValueError(p)
            records.append((allowed(p), "/raw/" + study + "/" + p.name))
        if len(records) != {"grouvel": 337, "laas": 65}[study]:
            raise ValueError("roster changed")
        mounts += records
    for name in (
        "inventory_grouvel",
        "inventory_laas",
        "grouvel_anthropometry",
        "laas_anthropometry_search",
        "laas_author_model_audit_v277/receipt",
        "grouvel_upstream_processing_source_audit_v179",
    ):
        mounts.append((HISTORY / (name + ".json"), "/history/" + name + ".json"))
    g = BASE / "datasets" / STUDIES["grouvel"]
    laas = BASE / "datasets" / STUDIES["laas"]
    mounts += [
        (
            g / "supplementary/grouvel_2023_published_official.pdf",
            "/methods/grouvel.pdf",
        ),
        (laas / "metadata/maldonado_thesis_2017.txt", "/methods/laas.txt"),
    ]
    return mounts


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def collect():
    from adapter import c3d_metadata, point_names

    profiles, rows = {}, []
    for study in STUDIES:
        inventory = json.loads(
            Path("/history/inventory_" + study + ".json").read_text()
        )["records"]
        refs = {Path(r["file"]).name: r for r in inventory}
        for p in sorted((Path("/raw") / study).glob("*.c3d")):
            ref = refs.pop(p.name)
            if p.stat().st_size != ref["bytes"]:
                raise ValueError("size changed: " + p.name)
            params, bounds = c3d_metadata(p)
            if params["POINT"]["RATE"]["values"] != [ref["marker_rate"]] or params[
                "ANALOG"
            ]["RATE"]["values"] != [ref["analog_rate"]]:
                raise ValueError("clock mismatch: " + p.name)
            if params["FORCE_PLATFORM"]["USED"]["values"] != [len(ref["platforms"])]:
                raise ValueError("instrument count mismatch: " + p.name)
            if bounds["last_frame"] - bounds["first_frame"] + 1 != ref["marker_frames"]:
                raise ValueError("frame count mismatch: " + p.name)
            labels = point_names(params)
            named = sorted({x for x in labels if x and not x.startswith("*")})
            # Keep source spelling and dimension ordering in physical instrument metadata.
            profile = {
                k: v for k, v in params.items() if k in ("ANALOG", "FORCE_PLATFORM")
            }
            profile.update(
                named_points=named,
                point_metadata={
                    k: v
                    for k, v in params["POINT"].items()
                    if k in ("RATE", "UNITS", "X_SCREEN", "Y_SCREEN")
                },
            )
            profile_id = digest(profile)
            profiles[profile_id] = profile
            rows.append(
                dict(
                    study=study,
                    id=p.stem,
                    source_sha256=ref["sha256"],
                    bytes=ref["bytes"],
                    file=ref["file"],
                    profile=profile_id,
                    frames=ref["marker_frames"],
                    marker_hz=ref["marker_rate"],
                    analog_hz=ref["analog_rate"],
                    plate_count=len(ref["platforms"]),
                    anthropometry=params.get("SUBJECTS", {})
                    | params.get("PROCESSING", {}),
                    **bounds,
                )
            )
        if refs:
            raise ValueError("missing original recordings")
    hist = Path("/history")
    anthropometry = json.loads((hist / "grouvel_anthropometry.json").read_text())[
        "subjects"
    ]
    audit = json.loads((hist / "laas_author_model_audit_v277/receipt.json").read_text())
    ancestry = json.loads(
        (hist / "grouvel_upstream_processing_source_audit_v179.json").read_text()
    )
    print(
        "model metadata keys", list(audit), "processing provenance keys", list(ancestry)
    )
    print("historical anthropometry", anthropometry[:1])
    print("source identity", rows[0]["file"])
    print("profile count", len(profiles))
    for study in STUDIES:
        study_rows = [r for r in rows if r["study"] == study]
        print(
            study,
            "subject-metadata keys",
            Counter(tuple(r["anthropometry"]) for r in study_rows),
        )
        profile = profiles[study_rows[0]["profile"]]
        print(study, profile["point_metadata"], profile["FORCE_PLATFORM"].keys())
    write_json(Path("/receipt/profiles.json"), profiles)
    write_json(Path("/receipt/records.json"), rows)
    write_json(Path("/receipt/anthropometry.json"), anthropometry)
    documents = {
        "grouvel": subprocess.check_output(
            ["pdftotext", "-layout", "/methods/grouvel.pdf", "-"], text=True
        ),
        "laas": Path("/methods/laas.txt").read_text(),
    }
    # Publisher Table 3 is categorical foot attribution. Never infer the side from a force trace.
    codes = {}
    paper = documents["grouvel"]
    for line in paper.splitlines():
        fields = line.split()
        if (
            len(fields) == 11
            and re.fullmatch(
                r"(Gait|FastGait|SlowGait|2minWalk|Running)_\d+", fields[0]
            )
            and all(re.fullmatch(r"[LRX]{3}|NA", cell) for cell in fields[1:])
        ):
            for i, cell in enumerate(fields[1:], 1):
                codes[f"P{i:02d}_S01_{fields[0]}"] = cell
    if not codes:
        raise ValueError("missing published plate assignment table")
    write_json(Path("/receipt/published_plates.json"), codes)
    print("plate assignment counts", Counter(codes.values()))
    print(
        "anthropometry evidence",
        [
            x.strip()
            for x in paper.splitlines()
            if re.search(
                r"female| male| women| men |gender|sex |body height|Bodymass", x, re.I
            )
        ][:12],
    )
    for study, doc in documents.items():
        selected = [
            s.strip()
            for s in doc.splitlines()
            if re.search(
                r"force (?:plate|platform)s? (?:were|embedded)|handle bar sensors|coordinate (system|axes)|vertical axis|positive [xyz].axis|weight \(kg\)|height \(m\)|sex |gender |kinetic data|anthropometric characteristics|body (?:mass|height) of|inertial sensors|insoles| electromyography",
                s,
                re.I,
            )
        ]
        write_json(Path("/receipt") / (study + "_methods.json"), selected)


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "collect":
        collect()
    else:
        isolated(
            sys.argv[1], file_mounts(), [PYTHON, "-B", "/code/metadata.py", "collect"]
        )
