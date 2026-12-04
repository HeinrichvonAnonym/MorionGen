"""M1 OpenCap Phase 2 process boundary: Dev-only authorization, Held-out hard block, and ZIP member receipts."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path("/home/heinrich/MorionGen-k2-handoff")
MAIN_FORBIDDEN = Path("/home/heinrich/MorionGen")
DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
ARCHIVE = DISK / "datasets/opencap_labvalidation_v1/files/LabValidation_withoutVideos.zip"
X42_OUT = DISK / "outputs/20261130_s8_core2b_opencap_confirmation"
OUT_PILOT = DISK / "outputs/20261202_m1_opencap_pilot"

SPLIT_MANIFEST = ROOT / "config/evalkit_osim_alignment_v1/m1_opencap_subject_split_v1.json"
SPLIT_MANIFEST_SHA256 = "90087b552d8f117af980a0acddd272cd15bd1fc886996c97c650a28f0873ba8e"

FROZEN_MANIFESTS = (
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json",
        "45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/s8_core2b_xpred_frozen_manifest_v1.json",
        "1db509aa873b1d6d54b86b868842f30ddf080614db98023873b3550df99b8ab8",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json",
        "afd9198e3b3b18213a71f0a737e78e9f98f707fb8ac6ad59440d25d04dcf6dfe",
    ),
    (SPLIT_MANIFEST, SPLIT_MANIFEST_SHA256),
)

DEV_SUBJECTS = ("subject3", "subject10", "subject11")
HELDOUT_SUBJECTS = ("subject4", "subject5", "subject9")
EXCLUDED_SUBJECTS = ("subject2", "subject6", "subject7", "subject8")
QUARANTINED_PAIRS = {("subject4", "STSweakLegs1"), ("subject11", "squatsAsym1")}

_GUARD_STATE: dict[str, Any] | None = None


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def asset_ref(path: os.PathLike | str) -> dict[str, str]:
    p = Path(path)
    if is_forbidden_path(str(p)):
        raise PermissionError(f"M1_forbidden_asset_hash: {p}")
    return {"path": str(p), "sha256": sha256_file(p)}


def verify_asset(ref: dict[str, str]) -> None:
    actual = sha256_file(ref["path"])
    if actual != ref["sha256"]:
        raise ValueError(f"M1_asset_sha256_mismatch: {ref['path']} ({actual} != {ref['sha256']})")


def verify_frozen_manifests() -> list[dict[str, str]]:
    verified = []
    for path, expected in FROZEN_MANIFESTS:
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"M1_frozen_manifest_changed: {path} ({actual} != {expected})")
        verified.append({"path": str(path), "sha256": actual})
    return verified


def require_dev_subject(subject: str | int) -> str:
    sid = f"subject{subject}" if isinstance(subject, int) or str(subject).isdigit() else str(subject)
    if sid.startswith("opencap/"):
        sid = sid.split("/", 1)[1]
    if sid in HELDOUT_SUBJECTS:
        raise PermissionError(f"M1_heldout_subject_denied_in_phase2: {sid}")
    if sid not in DEV_SUBJECTS:
        raise PermissionError(f"M1_subject_not_authorized: {sid}")
    return sid


def require_dev_trial(subject: str | int, motion: str) -> tuple[str, str]:
    sid = require_dev_subject(subject)
    if (sid, motion) in QUARANTINED_PAIRS or motion.startswith("static"):
        raise PermissionError(f"M1_quarantined_or_static_trial_denied: {sid}/{motion}")
    return sid, motion


def is_forbidden_path(path: os.PathLike | str) -> bool:
    """Classify any path that touches sealed datasets, main WIP repo, or non-Dev OpenCap subjects."""
    s = os.fsdecode(path)
    low = s.lower()
    lexical = Path(os.path.abspath(s))

    # Worktree source/config files are allowed to be read
    if lexical.is_relative_to(ROOT) and (
        s.endswith((".py", ".pyc", ".sh")) or lexical.is_relative_to(ROOT / "config")
    ):
        return False

    # Strictly forbid touching /home/heinrich/MorionGen (main repo with WIP)
    if lexical == MAIN_FORBIDDEN or MAIN_FORBIDDEN in lexical.parents:
        return True

    # Strictly forbid sealed datasets & evaluations
    if any(k in low for k in ("grouvel", "grand_challenge", "orthoload", "/laas", "television_assemblypackaging")):
        return True
    if re.search(r"(?:^|[/_])(s003|s005|s007)(?:[/_.]|$)", s, re.I):
        return True
    if re.search(r"(?:andy[/_]+|Participant_)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)", s):
        return True
    if ("5319" in s and "S2T2" in s) or re.search(r"/(?:benchmark|Benchmark)/(?:heldout|test|tasks|rows)(?:/|$)", s):
        return True

    # Strictly enforce Dev-only subject boundary on any OpenCap / X4.2 / M1 path
    sub_match = re.search(r"subject(\d+)(?:[/_.]|$)", low)
    if sub_match:
        sub_id = f"subject{int(sub_match.group(1))}"
        if sub_id not in DEV_SUBJECTS:
            return True
        if sub_id == "subject11" and "squatsasym1" in low:
            return True

    # Forbid publisher-derived OpenCap SO / JR / Video directories if ever extracted
    if "labvalidation_withoutvideos" in low and any(
        seg in low for seg in ("/opensimdata/mocap/so/", "/opensimdata/mocap/jr/", "/opensimdata/video/", "/markerdata/video/")
    ):
        return True

    return False


def load_dev_roster() -> list[dict[str, Any]]:
    """Return the exact 47 authorized Dev dynamic trial records from X4.2 registration."""
    verify_frozen_manifests()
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
        if sub in DEV_SUBJECTS:
            require_dev_trial(sub, mot)
            if (sub, mot) not in retained_set:
                raise PermissionError(f"M1_trial_not_in_disposition_retained: {sub}/{mot}")
            rows.append(r)
    if len(rows) != 47:
        raise RuntimeError(f"Expected 47 Dev dynamic trials, got {len(rows)}")
    return rows


def install_member_guard(log_dir: Path | None = None) -> None:
    """Whitelist-guard ZipFile.open so only the 47 Dev subjects' EMG / metadata files can be opened."""
    target_log_dir = (log_dir or (OUT_PILOT / "logs")).resolve()
    target_log_dir.mkdir(parents=True, exist_ok=True)
    disp = json.loads((ROOT / "config/evalkit_osim_alignment_v1/opencap_optical_disposition_v2.json").read_text())
    allowed_dev_trials = {
        (r["actor_id"].split("/")[1], r["motion"])
        for r in disp["records"]
        if r["actor_id"].split("/")[1] in DEV_SUBJECTS
        and r["decision"] == "retained"
        and not r["motion"].startswith("static")
    }
    original_open = zipfile.ZipFile.open
    if getattr(original_open, "_m1_guarded", False):
        return

    def guarded_open(zf: zipfile.ZipFile, name: str | zipfile.ZipInfo, mode: str = "r", *args: Any, **kwargs: Any):
        archive_name = str(getattr(zf, "filename", ""))
        if archive_name.endswith("LabValidation_withoutVideos.zip"):
            if mode != "r":
                raise PermissionError("M1_zip_write_denied")
            member = name.filename if isinstance(name, zipfile.ZipInfo) else str(name)
            parts = member.split("/")
            if len(parts) < 3 or parts[0] != "LabValidation_withoutVideos" or ".." in parts:
                raise PermissionError(f"M1_zip_invalid_member: {member}")
            sub = parts[1]
            if not re.fullmatch(r"subject\d+", sub):
                raise PermissionError(f"M1_zip_non_subject_member_denied: {member}")
            require_dev_subject(sub)
            suffix = "/".join(parts[2:])
            ok = suffix == "sessionMetadata.yaml"
            if suffix.startswith("EMGData/") and suffix.endswith("_EMG.sto"):
                motion = parts[3][: -len("_EMG.sto")] if len(parts) == 4 else ""
                require_dev_trial(sub, motion)
                ok = (sub, motion) in allowed_dev_trials
            if not ok:
                raise PermissionError(f"M1_zip_member_not_whitelisted: {member}")
            receipt_file = target_log_dir / f"zip_members_{os.getpid()}.jsonl"
            with receipt_file.open("a", encoding="utf-8") as logf:
                logf.write(
                    json.dumps(
                        {
                            "pid": os.getpid(),
                            "phase": "m1_phase2_dev_only",
                            "subject": sub,
                            "member": member,
                            "archive": archive_name,
                        }
                    )
                    + "\n"
                )
        return original_open(zf, name, mode, *args, **kwargs)

    guarded_open._m1_guarded = True  # type: ignore[attr-defined]
    zipfile.ZipFile.open = guarded_open  # type: ignore[assignment]


def install_guard(allow_notes_write: bool = False) -> dict[str, Any]:
    """Install Python audit hook, os metadata wrappers, manifest SHA check, and ZIP member guard."""
    global _GUARD_STATE
    if _GUARD_STATE is not None:
        return _GUARD_STATE

    verified = verify_frozen_manifests()
    OUT_PILOT.mkdir(parents=True, exist_ok=True)
    (OUT_PILOT / "logs").mkdir(parents=True, exist_ok=True)
    lock_path = OUT_PILOT / "split_manifest_lock.json"
    lock_payload = json.dumps({"verified_manifests": verified}, indent=2) + "\n"
    if lock_path.exists():
        if lock_path.read_text() != lock_payload:
            raise ValueError("M1_split_manifest_lock_tampered")
    else:
        lock_path.write_text(lock_payload)

    denied: list[str] = []
    allowed_write_roots = [OUT_PILOT.resolve()]
    if allow_notes_write:
        allowed_write_roots.append((ROOT / "develop_logs/notes").resolve())
    # Allow pytest cache/tmp only when running under pytest
    if "pytest" in sys.modules or os.environ.get("M1_ALLOW_TMP_WRITE") == "1":
        allowed_write_roots.extend([Path("/tmp").resolve(), (ROOT / ".pytest_cache").resolve()])

    resolving = False
    originals = {k: getattr(os, k) for k in ("stat", "lstat", "listdir", "scandir", "readlink")}

    def check_path(path: Any, writing: bool = False, listing: bool = False) -> None:
        nonlocal resolving
        if resolving or not isinstance(path, (str, bytes, os.PathLike)):
            return
        s = os.fsdecode(path)
        if is_forbidden_path(s):
            denied.append(s)
            raise PermissionError(f"M1_forbidden_path_blocked: {s}")
        resolving = True
        try:
            abs_p = Path(os.path.abspath(s))
            if originals["lstat"] and abs_p.exists():
                real_p = Path(os.path.realpath(s))
                if is_forbidden_path(str(real_p)):
                    denied.append(str(real_p))
                    raise PermissionError(f"M1_forbidden_symlink_target_blocked: {real_p}")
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
            raise PermissionError(f"M1_shared_dataset_root_listing_blocked: {real_p}")

        if writing and str(real_p) not in ("/dev/null", "/dev/tty"):
            if not any(real_p == r or r in real_p.parents for r in allowed_write_roots):
                denied.append(str(real_p))
                raise PermissionError(f"M1_write_outside_allowed_roots_blocked: {real_p}")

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

    install_member_guard()
    _GUARD_STATE = {"denied": denied, "verified_manifests": verified}
    return _GUARD_STATE
