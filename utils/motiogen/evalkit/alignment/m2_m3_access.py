"""M2 (FBLS) + M3 (HYOID) Phase 2 process boundary: Dev-only authorization, Held-out hard block, Contract L4, and strace audit."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/home/heinrich/MorionGen-k2-handoff")
MAIN_FORBIDDEN = Path("/home/heinrich/MorionGen")
DISK = Path("/media/heinrich/9bbdd73e-4410-4279-9639-6161f0c958391/MorionGen")
OUT_ROOT = DISK / "outputs/20261202_m2_m3_upper_validation"
OUT_M2 = OUT_ROOT / "m2_fbls"
OUT_M3 = OUT_ROOT / "m3_hyoid"

FBLS_MODEL_PATH = DISK / "third_party_models/fbls/FBLSmodel.osim"
FBLS_MODEL_SHA256 = "d9b00516805c9221663c4e971fe7ec53d537293f39f02fbab7c6f324283a1ce4"

HYOID_MODEL_PATH = DISK / "third_party_models/mortensen2018/Mortensen2018.osim"
HYOID_MODEL_SHA256 = "f85b25349a0132938769c18a9f1e6c3049b6e1395c12ffb693e03f38e51acf0b"

M2_SPLIT_MANIFEST = ROOT / "config/evalkit_osim_alignment_v1/m2_han_subject_split_v1.json"
M2_SPLIT_SHA256 = "e091b1a3dcbd9d686962e871762c50e2fc684b06fd1ac0b1bc9c55c09c76298d"

M3_SPLIT_MANIFEST = ROOT / "config/evalkit_osim_alignment_v1/m3_hyoid_subject_split_v1.json"
M3_SPLIT_SHA256 = "db0eaaca572949474df1271a5aa39118d01d9bf8a3f344c2439f21332b029fff"

FROZEN_MANIFESTS = (
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json",
        "45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/s8_prep_han_stress_panel_v1.json",
        "cb65e70575dfd45167f86a76d1dd66e2ce07a1c16e068af736a01621d5289823",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/s8_core2a_xpred_freeze_candidate_v2.json",
        "a7646803941c0ce957ca3f9c39597e44f43adfe67bc102e2be58a27854429abb",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/s7_development_panel_v2.json",
        "6ee1fa24ae14e7a70f0b64e03cdf3800c4bef378ab24ce7bc90a909d5ff337bf",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/s7_k2_fixed_actor_v2.json",
        "c833ab66a6b87d3e07017cfd2ec703499f0ce0f16553265a450558b02da5b520",
    ),
    (M2_SPLIT_MANIFEST, M2_SPLIT_SHA256),
    (M3_SPLIT_MANIFEST, M3_SPLIT_SHA256),
    (FBLS_MODEL_PATH, FBLS_MODEL_SHA256),
    (HYOID_MODEL_PATH, HYOID_MODEL_SHA256),
)

M2_DEV_SUBJECTS = ("han/s001", "han/s002", "han/s004", "han/s006")
M2_HELDOUT_SUBJECTS = ("han/s003", "han/s005", "han/s007")

ROT6_METHODS = ("ardy", "chois", "closd", "dart", "kimodo", "primal")
POS2_METHODS = ("motionlcm", "omnicontrol")
ALL_8_METHODS = ROT6_METHODS + POS2_METHODS

_GUARD_STATE: dict[str, Any] | None = None
_SPLIT_CACHE: dict[str, Any] = {}


def sha256_file(path: os.PathLike | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_manifests() -> list[dict[str, str]]:
    verified = []
    for path, expected in FROZEN_MANIFESTS:
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"M2_M3_frozen_asset_changed: {path} ({actual} != {expected})")
        verified.append({"path": str(path), "sha256": actual})
    return verified


def load_m2_split() -> dict[str, Any]:
    if "m2" not in _SPLIT_CACHE:
        if sha256_file(M2_SPLIT_MANIFEST) != M2_SPLIT_SHA256:
            raise ValueError("M2 split manifest SHA-256 mismatch")
        _SPLIT_CACHE["m2"] = json.loads(M2_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    return _SPLIT_CACHE["m2"]


def load_m3_split() -> dict[str, Any]:
    if "m3" not in _SPLIT_CACHE:
        if sha256_file(M3_SPLIT_MANIFEST) != M3_SPLIT_SHA256:
            raise ValueError("M3 split manifest SHA-256 mismatch")
        _SPLIT_CACHE["m3"] = json.loads(M3_SPLIT_MANIFEST.read_text(encoding="utf-8"))
    return _SPLIT_CACHE["m3"]


def normalize_han_actor(actor: str) -> str:
    s = str(actor).strip().replace("__", "/")
    if not s.startswith("han/") and re.fullmatch(r"s00\d", s, re.I):
        s = f"han/{s.lower()}"
    return s


def require_m2_dev_subject(actor: str) -> str:
    aid = normalize_han_actor(actor)
    if aid in M2_HELDOUT_SUBJECTS:
        raise PermissionError(f"M2_heldout_subject_denied_in_phase2: {aid}")
    if aid not in M2_DEV_SUBJECTS:
        raise PermissionError(f"M2_subject_not_authorized: {aid}")
    return aid


def require_m2_dev_trial(actor: str, motion_id: str) -> dict[str, Any]:
    aid = require_m2_dev_subject(actor)
    split = load_m2_split()
    for row in split["dev_exp1_xpred_27_trials"]:
        if row["actor_id"] == aid and row["motion_id"] == motion_id:
            return dict(row)
    raise PermissionError(f"M2_trial_not_in_dev_27: {aid}/{motion_id}")


def require_m2_dev_window(window_id: str) -> dict[str, Any]:
    split = load_m2_split()
    for row in split["dev_exp2_k2_16_windows"]:
        if row["window_id"] == window_id:
            require_m2_dev_subject(row["actor_id"])
            return dict(row)
    raise PermissionError(f"M2_window_not_in_dev_16: {window_id}")


def require_m3_dev_actor(actor_id: str) -> tuple[str, str]:
    split = load_m3_split()
    for cohort_key, cohort in split["dev_cohorts"].items():
        if actor_id in cohort["actors"]:
            return actor_id, cohort_key
    for _, hcohort in split["internal_heldout_cohorts"].items():
        if isinstance(hcohort, dict) and actor_id in hcohort.get("actors", []):
            raise PermissionError(f"M3_heldout_actor_denied_in_phase2: {actor_id}")
    raise PermissionError(f"M3_actor_not_authorized: {actor_id}")


def require_m3_dev_window(window_id: str) -> tuple[str, str]:
    split = load_m3_split()
    for cohort_key, cohort in split["dev_cohorts"].items():
        if window_id in cohort["window_ids"]:
            return window_id, cohort_key
    raise PermissionError(f"M3_window_not_in_dev_48: {window_id}")


def check_m3_contract_l4(method: str) -> dict[str, Any]:
    """Top-level Contract L4 gate: position-only baselines MUST deterministically return not_applicable without reading files."""
    m = str(method).strip()
    if m in POS2_METHODS:
        return {
            "applicable": False,
            "status": "not_applicable",
            "reason": "Contract_L4_position_only_baseline_lacks_head_neck_rotation",
            "method": m,
            "m3_gate_passed": False,
        }
    if m == "R_K" or m in ROT6_METHODS:
        return {
            "applicable": True,
            "status": "applicable",
            "reason": "native_or_rot6_head_thorax_rotation_present",
            "method": m,
        }
    raise ValueError(f"Unknown M3 route/method: {m}")


def is_forbidden_path_phase2(path: os.PathLike | str) -> bool:
    """Classify any path touching main WIP repo, M2/M3 held-out cohorts, KX2 outputs, or permanently sealed datasets."""
    s = os.fsdecode(path)
    low = s.lower()
    lexical = Path(os.path.abspath(s))

    if lexical.is_relative_to(ROOT) and (
        s.endswith((".py", ".pyc", ".sh"))
        or any(lexical.is_relative_to(ROOT / sub) for sub in ("python", "utils", "scripts", "config"))
    ):
        return False

    # 1. Main repo WIP forbidden
    if lexical == MAIN_FORBIDDEN or MAIN_FORBIDDEN in lexical.parents:
        return True

    # 2. KX2 held-out confirmation outputs forbidden in Phase 2
    if "20261130_kx2a_" in low or "20261130_kx2b_" in low:
        return True

    # 3. Permanently sealed external benchmarks & held-out Industrial BVH
    if any(
        k in low
        for k in (
            "grouvel",
            "grand_challenge",
            "orthoload",
            "/laas",
            "television_assemblypackaging",
        )
    ):
        return True

    # 4. Han held-out subjects (s003, s005, s007)
    if re.search(r"(?:^|[/_\-])(s003|s005|s007)(?:[/_\-.]|$)", s, re.I):
        return True

    # 5. Andy held-out (541, 5535, 9266, 9875) + excluded (5124, 909, 2193, 8524) + quarantined 5319/S2T2
    if re.search(r"(?:andy[/_\-]+|Participant_)(541|5535|9266|9875|5124|909|2193|8524)(?:\D|$)", s):
        return True
    if ("5319" in s and "s2t2" in low) or re.search(
        r"/(?:benchmark|Benchmark)/(?:heldout|test|tasks|rows)(?:/|$)", s
    ):
        return True

    # 6. Non-certified / quarantined OpenCap paths
    sub_match = re.search(r"subject(\d+)(?:[/_\-.]|$)", low)
    if sub_match:
        sub_id = f"subject{int(sub_match.group(1))}"
        if sub_id in ("subject2", "subject4", "subject5", "subject6", "subject7", "subject8", "subject9"):
            return True
        if sub_id == "subject11" and "squatsasym1" in low:
            return True

    return False


def install_m2_m3_guard(allow_notes_write: bool = False) -> dict[str, Any]:
    """Install Python runtime audit hook + os metadata wrappers + SHA-256 verification."""
    global _GUARD_STATE
    if _GUARD_STATE is not None:
        return _GUARD_STATE

    verified = verify_frozen_manifests()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "logs").mkdir(parents=True, exist_ok=True)

    denied: list[str] = []
    allowed_write_roots = [OUT_ROOT.resolve()]
    if allow_notes_write:
        allowed_write_roots.append((ROOT / "develop_logs/notes").resolve())
    if "pytest" in sys.modules or os.environ.get("M2_M3_ALLOW_TMP_WRITE") == "1":
        allowed_write_roots.extend([Path("/tmp").resolve(), (ROOT / ".pytest_cache").resolve()])

    resolving = False
    originals = {k: getattr(os, k) for k in ("stat", "lstat", "listdir", "scandir", "readlink")}

    def check_path(path: Any, writing: bool = False) -> None:
        nonlocal resolving
        if resolving or path is None or isinstance(path, int):
            return
        try:
            s = os.fsdecode(path)
        except Exception:
            return
        resolving = True
        try:
            if is_forbidden_path_phase2(s):
                denied.append(s)
                raise PermissionError(f"M2_M3_phase2_forbidden_path: {s}")
            if writing:
                rp = Path(os.path.abspath(s))
                if not any(rp == root or root in rp.parents for root in allowed_write_roots):
                    denied.append(f"WRITE:{s}")
                    raise PermissionError(f"M2_M3_phase2_write_outside_out_root: {s}")
        finally:
            resolving = False

    def audit_hook(event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            mode = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
            writing = any(m in mode for m in ("w", "a", "x", "+"))
            check_path(args[0], writing=writing)
        elif event in ("os.listdir", "os.scandir", "os.stat", "os.readlink"):
            if args:
                check_path(args[0], writing=False)
        elif event in ("os.mkdir", "os.remove", "os.unlink", "os.rmdir", "os.truncate"):
            if args:
                check_path(args[0], writing=True)
        elif event in ("os.rename", "os.replace", "shutil.copyfile", "shutil.move"):
            if len(args) >= 2:
                check_path(args[0], writing=False)
                check_path(args[1], writing=True)

    def make_os_wrapper(fn_name: str):
        orig = originals[fn_name]

        def wrapped(path: Any = ".", *a: Any, **kw: Any):
            check_path(path, writing=False)
            return orig(path, *a, **kw)

        return wrapped

    for fn_name in originals:
        setattr(os, fn_name, make_os_wrapper(fn_name))

    sys.addaudithook(audit_hook)
    _GUARD_STATE = {
        "verified_manifests": verified,
        "denied_attempts": denied,
        "out_root": str(OUT_ROOT),
    }
    return _GUARD_STATE


_STRACE_PATH_RE = re.compile(r'"(/[^"]+)"')
_EXIT_RE = re.compile(r"\+\+\+ exited with (\d+) \+\+\+")


def audit_closed_strace_logs(log_dir: Path | str) -> dict[str, Any]:
    """Verify closed Phase 2 strace logs in log_dir have zero forbidden Phase 2 file accesses."""
    ldir = Path(log_dir)
    all_traces = sorted(
        p for p in ldir.glob("*.trace*") if p.is_file() and not p.name.endswith(".summary.json")
    )
    phase0_traces = [p for p in all_traces if p.name.startswith("phase0_")]
    trace_files = [p for p in all_traces if not p.name.startswith("phase0_")]
    violations: list[dict[str, Any]] = []
    unclosed: list[str] = []
    total_paths_checked = 0

    active_self = os.environ.get("M2_M3_ACTIVE_TRACE_NAME", "")
    for tf in trace_files:
        text = tf.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        has_exit = any(_EXIT_RE.search(ln) for ln in lines[-30:]) if lines else False
        if not has_exit and tf.name != active_self:
            unclosed.append(tf.name)
        for line_no, ln in enumerate(lines, 1):
            for m in _STRACE_PATH_RE.finditer(ln):
                p = m.group(1)
                total_paths_checked += 1
                if is_forbidden_path_phase2(p):
                    violations.append(
                        {
                            "trace_file": tf.name,
                            "line": line_no,
                            "path": p,
                            "raw": ln[:240],
                        }
                    )

    return {
        "log_dir": str(ldir),
        "phase0_inventory_trace_count": len(phase0_traces),
        "trace_file_count": len(trace_files),
        "trace_files": [p.name for p in trace_files],
        "unclosed_trace_files": unclosed,
        "total_paths_checked": total_paths_checked,
        "total_violations": len(violations),
        "violations": violations[:50],
    }
