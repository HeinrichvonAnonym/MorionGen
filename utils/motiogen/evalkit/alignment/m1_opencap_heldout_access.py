"""M1 OpenCap Phase 3 process boundary: strictly authorize Within-OpenCap Subject Held-out (subject4, 5, 9) ONLY.

Verifies cryptographic SHA-256 lock on `m1_opencap_frozen_config_v1.json` AND pinned `m1_opencap_solver.py` +
`m1_opencap_metrics.py` BEFORE unlocking any Held-out trial. Continues to hard-block `subject4/STSweakLegs1`,
non-certified subjects (`2, 6, 7, 8`), publisher `SO/JR/Video`, Dev raw arrays (`3, 10, 11`), sealed datasets,
and main WIP repo `/home/heinrich/MorionGen`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path("/home/heinrich/MorionGen-k2-handoff")
MAIN_FORBIDDEN = Path("/home/heinrich/MorionGen")
DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
ARCHIVE = DISK / "datasets/opencap_labvalidation_v1/files/LabValidation_withoutVideos.zip"
X42_OUT = DISK / "outputs/20261130_s8_core2b_opencap_confirmation"
OUT_DEV_PILOT = DISK / "outputs/20261202_m1_opencap_pilot"
OUT_HELDOUT = DISK / "outputs/20261202_m1_opencap_heldout"

FROZEN_CONFIG_PATH = ROOT / "config/evalkit_osim_alignment_v1/m1_opencap_frozen_config_v1.json"
FROZEN_CONFIG_SHA256 = "5678a338f4c3c327fdd74588bf365ffa0a87fb8fe31ee29ed1892c4d7e22d896"

HELDOUT_SUBJECTS = ("subject4", "subject5", "subject9")
DEV_SUBJECTS = ("subject3", "subject10", "subject11")
EXCLUDED_SUBJECTS = ("subject2", "subject6", "subject7", "subject8")
QUARANTINED_PAIRS = {("subject4", "STSweakLegs1"), ("subject11", "squatsAsym1")}

_HELDOUT_GUARD_STATE: dict[str, Any] | None = None


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_m1_lock() -> dict[str, Any]:
    """Verify frozen config SHA-256 plus all parent manifests and pinned solver/metrics code hashes."""
    actual_cfg_sha = sha256_file(FROZEN_CONFIG_PATH)
    if actual_cfg_sha != FROZEN_CONFIG_SHA256:
        raise ValueError(
            f"M1_Phase3_frozen_config_tampered: {FROZEN_CONFIG_PATH} ({actual_cfg_sha} != {FROZEN_CONFIG_SHA256})"
        )
    cfg = json.loads(FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
    checked = [{"path": str(FROZEN_CONFIG_PATH), "sha256": actual_cfg_sha}]

    for entry in cfg["parent_manifests"].values():
        p = ROOT / entry["path"]
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            raise ValueError(f"M1_Phase3_parent_manifest_changed: {p} ({actual} != {entry['sha256']})")
        checked.append({"path": str(p), "sha256": actual})

    for entry in cfg["pinned_solver_code"].values():
        p = ROOT / entry["path"]
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            raise ValueError(f"M1_Phase3_solver_code_modified_after_freeze: {p} ({actual} != {entry['sha256']})")
        checked.append({"path": str(p), "sha256": actual})

    return {"config": cfg, "verified_assets": checked}


def require_heldout_subject(subject: str | int) -> str:
    sid = f"subject{subject}" if isinstance(subject, int) or str(subject).isdigit() else str(subject)
    if sid.startswith("opencap/"):
        sid = sid.split("/", 1)[1]
    if sid in DEV_SUBJECTS:
        raise PermissionError(f"M1_dev_subject_denied_in_heldout_runner: {sid}")
    if sid not in HELDOUT_SUBJECTS:
        raise PermissionError(f"M1_subject_not_authorized_for_heldout: {sid}")
    return sid


def require_heldout_trial(subject: str | int, motion: str) -> tuple[str, str]:
    sid = require_heldout_subject(subject)
    if (sid, motion) in QUARANTINED_PAIRS or motion.startswith("static"):
        raise PermissionError(f"M1_quarantined_or_static_trial_denied: {sid}/{motion}")
    return sid, motion


def is_forbidden_heldout_path(path: os.PathLike | str) -> bool:
    """Return True if path touches sealed datasets, main WIP repo, non-Held-out OpenCap subjects, or quarantined trials."""
    s = os.fsdecode(path)
    low = s.lower()
    lexical = Path(os.path.abspath(s))

    # Allow reading worktree source/config/notes
    if lexical.is_relative_to(ROOT) and (
        s.endswith((".py", ".pyc", ".sh"))
        or lexical.is_relative_to(ROOT / "config")
        or lexical.is_relative_to(ROOT / "develop_logs/notes")
    ):
        return False

    # Allow reading top-level Dev pilot summary JSON (`dev_pilot_results.json`) for final Dev-vs-Held-out table only
    if lexical == (OUT_DEV_PILOT / "dev_pilot_results.json"):
        return False

    # Block main WIP repo
    if lexical == MAIN_FORBIDDEN or MAIN_FORBIDDEN in lexical.parents:
        return True

    # Block sealed datasets & evaluations
    if any(k in low for k in ("grouvel", "grand_challenge", "orthoload", "/laas", "television_assemblypackaging")):
        return True
    if re.search(r"(?:^|[/_])(s003|s005|s007)(?:[/_.]|$)", s, re.I):
        return True
    if re.search(r"(?:andy[/_]+|Participant_)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)", s):
        return True
    if ("5319" in s and "S2T2" in s) or re.search(r"/(?:benchmark|Benchmark)/(?:heldout|test|tasks|rows)(?:/|$)", s):
        return True

    # Enforce Held-out subject boundary (`subject4, subject5, subject9` ONLY, minus `subject4/STSweakLegs1`)
    sub_match = re.search(r"subject(\d+)(?:[/_.]|$)", low)
    if sub_match:
        sub_id = f"subject{int(sub_match.group(1))}"
        if sub_id not in HELDOUT_SUBJECTS:
            return True
        if sub_id == "subject4" and "stsweaklegs1" in low:
            return True

    # Block publisher-derived OpenCap SO / JR / Video
    if "labvalidation_withoutvideos" in low and any(
        seg in low for seg in ("/opensimdata/mocap/so/", "/opensimdata/mocap/jr/", "/opensimdata/video/", "/markerdata/video/")
    ):
        return True

    return False


def load_heldout_roster() -> list[dict[str, Any]]:
    """Return the exact 47 authorized Within-OpenCap Subject Held-out dynamic trial records."""
    verify_frozen_m1_lock()
    disp = json.loads((ROOT / "config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json").read_text())
    retained_set = {
        (r["actor_id"].split("/")[1], r["motion"])
        for r in disp["records"]
        if r["decision"] == "retained" and not r["motion"].startswith("static")
    }
    reg = json.loads((X42_OUT / "registration.json").read_text())
    rows = []
    for r in reg["records"]:
        sub = r["subject"]
        mot = r["motion"]
        if sub in HELDOUT_SUBJECTS:
            require_heldout_trial(sub, mot)
            if (sub, mot) not in retained_set:
                raise PermissionError(f"M1_heldout_trial_not_retained: {sub}/{mot}")
            rows.append(r)
    if len(rows) != 47:
        raise RuntimeError(f"Expected 47 Held-out dynamic trials, got {len(rows)}")
    return rows


def install_heldout_member_guard(log_dir: Path | None = None) -> None:
    """Whitelist-guard ZipFile.open so ONLY the 47 Held-out trials' EMG / metadata files can be opened."""
    target_log_dir = (log_dir or (OUT_HELDOUT / "logs")).resolve()
    target_log_dir.mkdir(parents=True, exist_ok=True)
    disp = json.loads((ROOT / "config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json").read_text())
    allowed_ho_trials = {
        (r["actor_id"].split("/")[1], r["motion"])
        for r in disp["records"]
        if r["actor_id"].split("/")[1] in HELDOUT_SUBJECTS
        and r["decision"] == "retained"
        and not r["motion"].startswith("static")
    }
    # Unwrap to true stdlib ZipFile.open even if a previous test installed another guard
    base_open = getattr(zipfile.ZipFile, "_m1_raw_open", zipfile.ZipFile.open)
    while getattr(base_open, "__module__", "") != "zipfile" and getattr(base_open, "__closure__", None):
        next_fn = next(
            (
                cell.cell_contents
                for cell in base_open.__closure__
                if callable(cell.cell_contents) and getattr(cell.cell_contents, "__name__", "") in ("open", "guarded_open")
            ),
            None,
        )
        if next_fn is None or next_fn is base_open:
            break
        base_open = next_fn
    zipfile.ZipFile._m1_raw_open = base_open  # type: ignore[attr-defined]

    def guarded_open(zf: zipfile.ZipFile, name: str | zipfile.ZipInfo, mode: str = "r", *args: Any, **kwargs: Any):
        archive_name = str(getattr(zf, "filename", ""))
        if archive_name.endswith("LabValidation_withoutVideos.zip"):
            if mode != "r":
                raise PermissionError("M1_heldout_zip_write_denied")
            member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
            parts = member.split("/")
            if len(parts) < 3 or parts[0] != "LabValidation_withoutVideos" or ".." in parts:
                raise PermissionError(f"M1_heldout_zip_invalid_member: {member}")
            sub = parts[1]
            if not re.fullmatch(r"subject\d+", sub):
                raise PermissionError(f"M1_heldout_zip_non_subject_member_denied: {member}")
            require_heldout_subject(sub)
            suffix = "/".join(parts[2:])
            ok = suffix == "sessionMetadata.yaml"
            if suffix.startswith("EMGData/") and suffix.endswith("_EMG.sto"):
                motion = parts[3][: -len("_EMG.sto")] if len(parts) == 4 else ""
                require_heldout_trial(sub, motion)
                ok = (sub, motion) in allowed_ho_trials
            if not ok:
                raise PermissionError(f"M1_heldout_zip_member_not_whitelisted: {member}")
            receipt_file = target_log_dir / f"zip_members_heldout_{os.getpid()}.jsonl"
            with receipt_file.open("a", encoding="utf-8") as logf:
                logf.write(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "phase": "m1_phase3_heldout_only",
                            "subject": sub,
                            "member": member,
                            "archive": archive_name,
                        }
                    )
                    + "\n"
                )
        return base_open(zf, name, mode, *args, **kwargs)

    zipfile.ZipFile.open = guarded_open  # type: ignore[assignment]


def install_heldout_guard(allow_notes_write: bool = False) -> dict[str, Any]:
    """Install Phase 3 runtime audit hook, verify frozen M1 config + solver hashes, and guard ZIP opens."""
    global _HELDOUT_GUARD_STATE
    if _HELDOUT_GUARD_STATE is not None:
        return _HELDOUT_GUARD_STATE

    lock_info = verify_frozen_m1_lock()
    OUT_HELDOUT.mkdir(parents=True, exist_ok=True)
    (OUT_HELDOUT / "logs").mkdir(parents=True, exist_ok=True)
    lock_file = OUT_HELDOUT / "frozen_m1_lock_receipt.json"
    lock_text = json.dumps({"verified_assets": lock_info["verified_assets"]}, indent=2) + "\n"
    if lock_file.exists():
        if lock_file.read_text(encoding="utf-8") != lock_text:
            raise ValueError("M1_Phase3_lock_receipt_changed")
    else:
        lock_file.write_text(lock_text, encoding="utf-8")

    denied: list[str] = []
    allowed_write_roots = [OUT_HELDOUT.resolve()]
    if allow_notes_write:
        allowed_write_roots.append((ROOT / "develop_logs/notes").resolve())
    if "pytest" in sys.modules or os.environ.get("M1_ALLOW_TMP_WRITE") == "1":
        allowed_write_roots.extend([Path("/tmp").resolve(), (ROOT / ".pytest_cache").resolve()])

    resolving = False
    originals = {k: getattr(os, k) for k in ("stat", "lstat", "listdir", "scandir", "readlink")}

    def _with_dirfd(target: Any, dir_fd: Any = None) -> Any:
        if (
            isinstance(dir_fd, int)
            and dir_fd >= 0
            and isinstance(target, (str, bytes, os.PathLike))
            and not os.path.isabs(os.fsdecode(target))
        ):
            try:
                base = originals["readlink"](f"/proc/self/fd/{dir_fd}")
                return os.path.join(base, os.fsdecode(target))
            except OSError:
                return target
        return target

    def check_path(path: Any, writing: bool = False, listing: bool = False) -> None:
        nonlocal resolving
        if resolving or not isinstance(path, (str, bytes, os.PathLike)):
            return
        s = os.fsdecode(path)
        if is_forbidden_heldout_path(s):
            denied.append(s)
            raise PermissionError(f"M1_Phase3_forbidden_path_blocked: {s}")
        resolving = True
        try:
            abs_p = Path(os.path.abspath(s))
            if originals["lstat"] and abs_p.exists():
                real_p = Path(os.path.realpath(s))
                if is_forbidden_heldout_path(str(real_p)):
                    denied.append(str(real_p))
                    raise PermissionError(f"M1_Phase3_forbidden_symlink_blocked: {real_p}")
            else:
                real_p = abs_p
        except PermissionError:
            raise
        except OSError:
            real_p = Path(os.path.abspath(s))
        finally:
            resolving = False

        if listing and real_p in (
            DISK / "datasets",
            DISK / "datasets/groundlink_v1/raw",
            DISK / "datasets/groundlink_v1/force_raw",
        ):
            denied.append(str(real_p))
            raise PermissionError(f"M1_Phase3_shared_dataset_listing_blocked: {real_p}")

        if writing and str(real_p) not in ("/dev/null", "/dev/tty"):
            if not any(real_p == r or r in real_p.parents for r in allowed_write_roots):
                denied.append(str(real_p))
                raise PermissionError(f"M1_Phase3_write_outside_heldout_output_blocked: {real_p}")

    def audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open" and args:
            mode = args[1] if len(args) > 1 else "r"
            flags = (args[2] or 0) if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool(
                flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
            )
            check_path(args[0], writing=writing)
        elif event in ("os.listdir", "os.scandir") and args:
            check_path(args[0], listing=True)
        elif event in ("os.mkdir", "os.chmod", "os.remove", "os.rmdir") and args:
            dfd = args[1] if (event in ("os.remove", "os.rmdir") and len(args) > 1) else (args[2] if len(args) > 2 else None)
            check_path(_with_dirfd(args[0], dfd), writing=True)
        elif event in ("os.rename", "os.link") and len(args) >= 2:
            if event == "os.rename":
                check_path(args[0], writing=True)
            else:
                check_path(args[0], writing=False)
            check_path(args[1], writing=True)
        elif event == "os.symlink" and len(args) >= 2:
            check_path(args[1], writing=True)

    sys.addaudithook(audit_hook)
    for name, fn in originals.items():
        def _wrap(path=".", *a, _fn=fn, _name=name, **kw):
            check_path(path, listing=_name in ("listdir", "scandir"))
            return _fn(path, *a, **kw)
        setattr(os, name, _wrap)

    install_heldout_member_guard()
    _HELDOUT_GUARD_STATE = {"denied": denied, "config": lock_info["config"], "verified_assets": lock_info["verified_assets"]}
    return _HELDOUT_GUARD_STATE
