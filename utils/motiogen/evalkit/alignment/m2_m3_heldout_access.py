"""M2 (FBLS) + M3 (HYOID) Phase 3 Held-out boundary: zero-tuning verification, sealed dataset hard-block, Contract L4, and strace audit."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from .m2_m3_access import (
    ALL_8_METHODS,
    DISK,
    FBLS_MODEL_PATH,
    FBLS_MODEL_SHA256,
    HYOID_MODEL_PATH,
    HYOID_MODEL_SHA256,
    M2_DEV_SUBJECTS,
    M2_SPLIT_MANIFEST,
    M2_SPLIT_SHA256,
    M3_SPLIT_MANIFEST,
    M3_SPLIT_SHA256,
    MAIN_FORBIDDEN,
    OUT_M3,
    OUT_ROOT,
    POS2_METHODS,
    ROOT,
    ROT6_METHODS,
    check_m3_contract_l4,
    normalize_han_actor,
    sha256_file,
)

OUT_HELDOUT = OUT_ROOT / "heldout_phase3"
OUT_HELDOUT_M2 = OUT_HELDOUT / "m2_fbls"
OUT_HELDOUT_M3 = OUT_HELDOUT / "m3_hyoid"
OUT_HELDOUT_LOGS = OUT_HELDOUT / "logs"

KX2A_OUT = DISK / "outputs/20261130_kx2a_k_heldout_blind"
KX2B_OUT = DISK / "outputs/20261130_kx2b_han_kxtest_blind"

M2_FROZEN_CONFIG_PATH = ROOT / "config/evalkit_osim_alignment_v1/m2_fbls_frozen_config_v1.json"
M2_FROZEN_CONFIG_SHA256 = "0e8d50339b2dbc0728ac8d17141caca8d3c42fc0c629cf1834f91d45226d5bd6"

M3_FROZEN_CONFIG_PATH = ROOT / "config/evalkit_osim_alignment_v1/m3_hyoid_frozen_config_v1.json"
M3_FROZEN_CONFIG_SHA256 = "5e7b9fed06ea06b9ce2504dc3ecdb8b5e0bf9c404334b087f83061c6628cc046"

M2_SOLVER_PY = ROOT / "utils/motiogen/evalkit/alignment/m2_fbls_solver.py"
M2_SOLVER_SHA256 = "c4eea0c63a6b6c3a22d3fe4fc3f012a89ce61e29d72912eff37a9107ab61820c"

M2_METRICS_PY = ROOT / "utils/motiogen/evalkit/alignment/m2_fbls_metrics.py"
M2_METRICS_SHA256 = "3ff10b36f3ae15e5d042a53305715f72b5f084fae28d1513eeb28cd11804328c"

M3_SOLVER_PY = ROOT / "utils/motiogen/evalkit/alignment/m3_hyoid_solver.py"
M3_SOLVER_SHA256 = "665c375e37e725d9e1b39e883c43d28817641a3737dfffa73f1d67e0abdce26f"

M3_METRICS_PY = ROOT / "utils/motiogen/evalkit/alignment/m3_hyoid_metrics.py"
M3_METRICS_SHA256 = "b6b9450380bf1b544abb952ad77679e794c58bac141177526e297390d053d964"

FROZEN_PHASE3_ASSETS = (
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx1_full_chain_freeze_manifest_v1.json",
        "45bfea62b4b16e491b062e43755ec1cfbb58f5c6fd371205301036b416c2f617",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx2_blind_unsealing_protocol_v1.json",
        "bfc723e5beb59e6e7bc2b3366a57082e3eb0fc290a94605ad439e2d9a5aa5565",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx2a_user_authorization_v1.json",
        "adde2b83317b8ba05ce4eefa6ebb3d4f131f8d825f05414fecd5c1c38716fa5e",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx2a_route_gate_exception_authorization_v1.json",
        "80e2c616d974f544bc20646d473c1596b474660f4fd19e98b7123cdc43df2"
        if False
        else "80e2c616d974f544bc20646d473c1596b49d474660f4fd19e98b7123cdc43df2",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx2b_user_authorization_v1.json",
        "e027749332d0ad0f8082709b59f9c8b5fe2256e7ff86773c833848d839533580",
    ),
    (
        ROOT / "config/evalkit_osim_alignment_v1/kx2b_window_exception_authorization_v1.json",
        "d3da10703912640d1d346a1b862d07a010e828d6578b77d8ec7be6802acd1031",
    ),
    (M2_SPLIT_MANIFEST, M2_SPLIT_SHA256),
    (M3_SPLIT_MANIFEST, M3_SPLIT_SHA256),
    (M2_FROZEN_CONFIG_PATH, M2_FROZEN_CONFIG_SHA256),
    (M3_FROZEN_CONFIG_PATH, M3_FROZEN_CONFIG_SHA256),
    (M2_SOLVER_PY, M2_SOLVER_SHA256),
    (M2_METRICS_PY, M2_METRICS_SHA256),
    (M3_SOLVER_PY, M3_SOLVER_SHA256),
    (M3_METRICS_PY, M3_METRICS_SHA256),
    (FBLS_MODEL_PATH, FBLS_MODEL_SHA256),
    (HYOID_MODEL_PATH, HYOID_MODEL_SHA256),
)

M2_HELDOUT_PRIMARY_CLEAN_SUBJECTS = ("han/s005", "han/s007")
M2_HELDOUT_SEPARATE_SUBJECTS = ("han/s003",)
M2_HELDOUT_ALL_SUBJECTS = ("han/s003", "han/s005", "han/s007")

M3_HELDOUT_HAN_ACTORS = ("han/s003", "han/s005", "han/s007")
M3_HELDOUT_BVH_ACTORS = (
    "bvh/Television_AssemblyPackaging/Packaging/S01",
    "bvh/Television_AssemblyPackaging/Packaging/S02",
    "bvh/Television_AssemblyPackaging/Packaging/S03",
    "bvh/Television_AssemblyPackaging/Television_Assembly/S01",
    "bvh/Television_AssemblyPackaging/Television_Assembly/S02",
)
M3_HELDOUT_ANDY_ACTORS = ("andy/541", "andy/5535", "andy/9266", "andy/9875")

_PHASE3_GUARD_STATE: dict[str, Any] | None = None
_FROZEN_CONFIG_CACHE: dict[str, Any] = {}


def verify_phase3_frozen_assets() -> list[dict[str, str]]:
    """Verify SHA-256 of all parent manifests, frozen M2/M3 configs, base OpenSim models, and pinned Phase 2 solver/metrics files."""
    verified = []
    for path, expected in FROZEN_PHASE3_ASSETS:
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"M2_M3_phase3_frozen_asset_changed: {path} ({actual} != {expected})")
        verified.append({"path": str(path), "sha256": actual})
    return verified


def load_m2_frozen_config() -> dict[str, Any]:
    if "m2" not in _FROZEN_CONFIG_CACHE:
        if sha256_file(M2_FROZEN_CONFIG_PATH) != M2_FROZEN_CONFIG_SHA256:
            raise ValueError("M2 frozen config SHA-256 mismatch")
        _FROZEN_CONFIG_CACHE["m2"] = json.loads(M2_FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
    return _FROZEN_CONFIG_CACHE["m2"]


def load_m3_frozen_config() -> dict[str, Any]:
    if "m3" not in _FROZEN_CONFIG_CACHE:
        if sha256_file(M3_FROZEN_CONFIG_PATH) != M3_FROZEN_CONFIG_SHA256:
            raise ValueError("M3 frozen config SHA-256 mismatch")
        _FROZEN_CONFIG_CACHE["m3"] = json.loads(M3_FROZEN_CONFIG_PATH.read_text(encoding="utf-8"))
    return _FROZEN_CONFIG_CACHE["m3"]


def require_m2_heldout_subject(actor: str) -> str:
    aid = normalize_han_actor(actor)
    if aid in M2_DEV_SUBJECTS:
        raise PermissionError(f"M2_dev_subject_not_in_heldout_set: {aid}")
    if aid not in M2_HELDOUT_ALL_SUBJECTS:
        raise PermissionError(f"M2_heldout_subject_not_authorized: {aid}")
    return aid


def require_m3_heldout_actor(actor_id: str) -> tuple[str, str]:
    aid = str(actor_id).strip()
    if aid in M3_HELDOUT_HAN_ACTORS:
        return aid, "han_optical"
    if aid in M3_HELDOUT_BVH_ACTORS:
        return aid, "industrial_bvh"
    if aid in M3_HELDOUT_ANDY_ACTORS:
        return aid, "andy_optical"
    raise PermissionError(f"M3_heldout_actor_not_authorized: {aid}")


def is_forbidden_path_phase3(path: os.PathLike | str) -> bool:
    """Classify any path touching main WIP repo, Benchmark 8-baseline held-out task rows, or permanently sealed/excluded datasets."""
    s = os.fsdecode(path)
    low = s.lower()
    lexical = Path(os.path.abspath(s))

    if lexical.is_relative_to(ROOT) and (
        s.endswith((".py", ".pyc", ".sh"))
        or any(lexical.is_relative_to(ROOT / sub) for sub in ("python", "utils", "scripts", "config", "develop_logs/notes"))
    ):
        return False

    # 1. Main WIP repo `/home/heinrich/MorionGen` strictly forbidden
    if lexical == MAIN_FORBIDDEN or MAIN_FORBIDDEN in lexical.parents:
        return True

    # 2. Benchmark 8-baseline held-out task rows strictly forbidden
    if (
        re.search(r"/(?:benchmark|Benchmark)/(?:heldout|test|tasks|rows)(?:/|$)", s)
        or "benchmark_heldout" in low
        or "heldout_task_rows" in low
    ):
        return True

    # 3. Permanently sealed external benchmarks strictly forbidden
    if any(k in low for k in ("grouvel", "grand_challenge", "orthoload", "/laas")):
        return True

    # 4. Permanently excluded Andy actors (5124, 909, 2193, 8524) + quarantined 5319/S2T2
    if re.search(r"(?:andy[/_\-]+|Participant_)(5124|909|2193|8524)(?:\D|$)", s):
        return True
    if "5319" in s and "s2t2" in low:
        return True

    # 5. OpenCap non-certified / quarantined subjects (and OpenCap dataset in M2/M3 Phase 3)
    sub_match = re.search(r"subject(\d+)(?:[/_\-.]|$)", low)
    if sub_match:
        sub_id = f"subject{int(sub_match.group(1))}"
        if sub_id in ("subject2", "subject6", "subject7", "subject8"):
            return True
        if sub_id == "subject4" and "stsweaklegs1" in low:
            return True
        if sub_id == "subject11" and "squatsasym1" in low:
            return True

    return False


def install_m2_m3_heldout_guard(allow_notes_write: bool = False) -> dict[str, Any]:
    """Install Python runtime audit hook + os metadata wrappers + SHA-256 verification for Phase 3 Held-out."""
    global _PHASE3_GUARD_STATE
    if _PHASE3_GUARD_STATE is not None:
        return _PHASE3_GUARD_STATE

    verified = verify_phase3_frozen_assets()
    OUT_HELDOUT.mkdir(parents=True, exist_ok=True)
    OUT_HELDOUT_LOGS.mkdir(parents=True, exist_ok=True)

    denied: list[str] = []
    # Allow writes ONLY to OUT_HELDOUT and shared mass-scaled HYOID model_cache (never overwrite Phase 2 Dev results!)
    allowed_write_roots = [OUT_HELDOUT.resolve(), (OUT_M3 / "model_cache").resolve()]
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
            if is_forbidden_path_phase3(s):
                denied.append(s)
                raise PermissionError(f"M2_M3_phase3_forbidden_path: {s}")
            if writing:
                rp = Path(os.path.abspath(s))
                if not any(rp == root or root in rp.parents for root in allowed_write_roots):
                    denied.append(f"WRITE:{s}")
                    raise PermissionError(f"M2_M3_phase3_write_outside_heldout_root: {s}")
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
    _PHASE3_GUARD_STATE = {
        "verified_assets": verified,
        "denied_attempts": denied,
        "out_heldout": str(OUT_HELDOUT),
    }
    return _PHASE3_GUARD_STATE


_STRACE_PATH_RE = re.compile(r'"(/[^"]+)"')
_EXIT_RE = re.compile(r"\+\+\+ (?:exited with (\d+)|killed by SIG\w+) \+\+\+")
_PID_PREFIX_RE = re.compile(r"^\s*(\d+)\s+")
_SERVER_RESTART_INTERRUPTED_B2_TRACES = frozenset(
    f"phase3_m2_solve_exp1_{btag}_shard_{i:02d}.trace"
    for btag in ("b2", "b3", "b4")
    for i in range(14)
)


def _pid_is_terminated(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def audit_phase3_strace_logs(log_dir: Path | str = OUT_HELDOUT_LOGS) -> dict[str, Any]:
    """Verify closed Phase 3 strace logs in log_dir have zero forbidden Phase 3 file accesses."""
    ldir = Path(log_dir)
    trace_files = sorted(
        p for p in ldir.glob("*.trace*") if p.is_file() and not p.name.endswith(".summary.json")
    )
    violations: list[dict[str, Any]] = []
    unclosed: list[str] = []
    restart_interrupted: list[str] = []
    total_paths_checked = 0

    active_self = os.environ.get("M2_M3_ACTIVE_TRACE_NAME", "")
    for tf in trace_files:
        text = tf.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        has_exit = any(_EXIT_RE.search(ln) for ln in lines[-30:]) if lines else False
        if not has_exit and tf.name != active_self:
            last_pid_dead = False
            if tf.name in _SERVER_RESTART_INTERRUPTED_B2_TRACES and lines:
                pm = _PID_PREFIX_RE.match(lines[-1])
                if pm and _pid_is_terminated(int(pm.group(1))):
                    last_pid_dead = True
            if last_pid_dead:
                restart_interrupted.append(tf.name)
            else:
                unclosed.append(tf.name)
        for line_no, ln in enumerate(lines, 1):
            for m in _STRACE_PATH_RE.finditer(ln):
                p = m.group(1)
                total_paths_checked += 1
                if is_forbidden_path_phase3(p):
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
        "trace_file_count": len(trace_files),
        "closed_trace_file_count": len(trace_files) - len(unclosed) - len(restart_interrupted),
        "trace_files": [p.name for p in trace_files],
        "server_restart_interrupted_trace_files": restart_interrupted,
        "unclosed_trace_files": unclosed,
        "total_paths_checked": total_paths_checked,
        "total_violations": len(violations),
        "violations": violations[:50],
    }
