"""M2 (FBLS) x Protocol D v2 single-column J replacement recheck guard: zero-modification SHA-256 check, write isolation, and strace audit."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from .m2_m3_access import (
    DISK,
    FBLS_MODEL_PATH,
    FBLS_MODEL_SHA256,
    FROZEN_MANIFESTS,
    HYOID_MODEL_PATH,
    HYOID_MODEL_SHA256,
    M2_DEV_SUBJECTS,
    M2_SPLIT_MANIFEST,
    M2_SPLIT_SHA256,
    M3_SPLIT_MANIFEST,
    M3_SPLIT_SHA256,
    MAIN_FORBIDDEN,
    OUT_M2,
    OUT_ROOT,
    ROOT,
    normalize_han_actor,
    sha256_file,
)
from .m2_m3_heldout_access import (
    FROZEN_PHASE3_ASSETS,
    M2_FROZEN_CONFIG_PATH,
    M2_FROZEN_CONFIG_SHA256,
    M2_HELDOUT_ALL_SUBJECTS,
    M2_HELDOUT_PRIMARY_CLEAN_SUBJECTS,
    M2_HELDOUT_SEPARATE_SUBJECTS,
    M2_METRICS_PY,
    M2_METRICS_SHA256,
    M2_SOLVER_PY,
    M2_SOLVER_SHA256,
    M3_FROZEN_CONFIG_PATH,
    M3_FROZEN_CONFIG_SHA256,
    M3_METRICS_PY,
    M3_METRICS_SHA256,
    M3_SOLVER_PY,
    M3_SOLVER_SHA256,
    OUT_HELDOUT_M2,
    is_forbidden_path_phase3,
)

OUT_RECHECK = OUT_ROOT / "m2_protocol_d_v2_j_recheck"
OUT_RECHECK_LOGS = OUT_RECHECK / "logs"

PDV2_ROOT = DISK / "outputs/20261202_protocol_d_v2"
PDV2_PHASE1_DEV_DIR = PDV2_ROOT / "phase1_JlUWVZtJ"
PDV2_PHASE2_HELDOUT_DIR = PDV2_ROOT / "phase2_2Ccz45GL"

MAX_ALLOWED_SHARDS = 4

FROZEN_PHASE2_PHASE3_NOTES = (
    (
        ROOT / "develop_logs/notes/20261202_m2_m3_dev_pilot.md",
        "e71d7b5237931050074d1dd33c114ea7081f64c0d7242d74500f486ca74051c2",
    ),
    (
        ROOT / "develop_logs/notes/20261202_m2_m3_dev_pilot.summary.json",
        "c0995b8b2f3dca9b23c9843e6e904c97282db1caaba0ca0d10d65d9a0f5433c3",
    ),
    (
        ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.md",
        "3d3378b7073c2751d1a648c9cb3fbe71d097be6b507b1b271dbfb153db0e3dea",
    ),
    (
        ROOT / "develop_logs/notes/20261202_m2_m3_heldout_validation.summary.json",
        "ac8b318aaac1857fdc725d00288a980a5233ef590cf64e2ccbd19906230c9f6"
        if False
        else "ac8b318aaac1857fdc725d00288a980a5233ef590cf64e2ccbd1990621f826f6",
    ),
)

PDV2_FORCES_RESULT_SHA256: dict[str, tuple[Path, str]] = {
    "han/s001": (
        PDV2_PHASE1_DEV_DIR / "han__s001/forces_result.json",
        "a3a47dae97b6182f097bc8bda342d7d654e387d33124a72048a273086230c322",
    ),
    "han/s002": (
        PDV2_PHASE1_DEV_DIR / "han__s002/forces_result.json",
        "1381850c87f513041bf7c1ab705b91189d36bb940f3d28e0d55f779a2abc253f",
    ),
    "han/s004": (
        PDV2_PHASE1_DEV_DIR / "han__s004/forces_result.json",
        "a79ab0848c1d825347c459f94ce12dcdff2b06524ad35e10996fb3cfc06dbd90",
    ),
    "han/s006": (
        PDV2_PHASE1_DEV_DIR / "han__s006/forces_result.json",
        "0bc5eb9bff70f7754b3b1a3da4750c3662abcce4fda8912ebb8cab72a6b4edb5",
    ),
    "han/s003": (
        PDV2_PHASE2_HELDOUT_DIR / "han__s003/forces_result.json",
        "93ce61d2c0aa2b9151f47fa70028406a16a6453b887565dd3352398cd4c50036",
    ),
    "han/s005": (
        PDV2_PHASE2_HELDOUT_DIR / "han__s005/forces_result.json",
        "733adb23cf529def9167524917ac95c53daef6a72f72be85e0c9296e9c764bc5",
    ),
    "han/s007": (
        PDV2_PHASE2_HELDOUT_DIR / "han__s007/forces_result.json",
        "367a3ab10d51bd9363f4710b76fa9692576ca29774b7b515cc49aa270f617f3b",
    ),
}

_IMMUTABLE_NOTE_PATHS = frozenset(p.resolve() for p, _ in FROZEN_PHASE2_PHASE3_NOTES)
_RECHECK_GUARD_STATE: dict[str, Any] | None = None


def build_pinned_recheck_asset_list() -> list[tuple[Path, str]]:
    """Collect deduplicated list of all frozen Phase 2/3 configs, solvers, metrics, notes, and Protocol D v2 manifests."""
    seen: set[Path] = set()
    ordered: list[tuple[Path, str]] = []
    combined = (
        list(FROZEN_MANIFESTS)
        + list(FROZEN_PHASE3_ASSETS)
        + list(FROZEN_PHASE2_PHASE3_NOTES)
        + list(PDV2_FORCES_RESULT_SHA256.values())
    )
    for path, expected in combined:
        rp = Path(path).resolve()
        if rp not in seen:
            seen.add(rp)
            ordered.append((Path(path), expected))
    return ordered


def verify_pdv2_recheck_frozen_assets() -> list[dict[str, str]]:
    """Verify zero-byte modification across all 31 frozen Phase 2/3 assets, notes, and Protocol D v2 manifests."""
    verified: list[dict[str, str]] = []
    for path, expected in build_pinned_recheck_asset_list():
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"M2_PDV2_frozen_asset_modified: {path} ({actual} != {expected})")
        verified.append({"path": str(path), "sha256": actual})
    return verified


def validate_num_shards(num_shards: int, shard_id: int = 0) -> None:
    """Enforce hard concurrency ceiling (`--num-shards` <= 4) to prevent OpenSim C++ heap OOM."""
    if int(num_shards) < 1 or int(num_shards) > MAX_ALLOWED_SHARDS:
        raise ValueError(
            f"M2_PDV2_num_shards_exceeds_hard_cap: num_shards={num_shards} (strictly 1..{MAX_ALLOWED_SHARDS})"
        )
    if int(shard_id) < 0 or int(shard_id) >= int(num_shards):
        raise ValueError(f"M2_PDV2_invalid_shard_id: shard_id={shard_id} for num_shards={num_shards}")


def require_m2_pdv2_subject(actor: str, cohort: str) -> str:
    aid = normalize_han_actor(actor)
    if cohort == "dev":
        if aid not in M2_DEV_SUBJECTS:
            raise PermissionError(f"M2_PDV2_actor_not_in_dev_cohort: {aid}")
        return aid
    if cohort == "heldout":
        if aid not in M2_HELDOUT_ALL_SUBJECTS:
            raise PermissionError(f"M2_PDV2_actor_not_in_heldout_cohort: {aid}")
        return aid
    raise ValueError(f"Unknown cohort: {cohort}")


def is_forbidden_path_pdv2_recheck(path: os.PathLike | str) -> bool:
    """Block main WIP repo, Benchmark 8-baseline held-out task rows, and all permanently sealed/excluded datasets."""
    return is_forbidden_path_phase3(path)


def install_m2_pdv2_recheck_guard(allow_notes_write: bool = False) -> dict[str, Any]:
    """Install Python runtime audit hook + os wrappers locking writes strictly to OUT_RECHECK (and new 20261203 notes)."""
    global _RECHECK_GUARD_STATE
    if _RECHECK_GUARD_STATE is not None:
        return _RECHECK_GUARD_STATE

    verified = verify_pdv2_recheck_frozen_assets()
    OUT_RECHECK.mkdir(parents=True, exist_ok=True)
    OUT_RECHECK_LOGS.mkdir(parents=True, exist_ok=True)

    denied: list[str] = []
    allowed_write_roots = [OUT_RECHECK.resolve()]
    if allow_notes_write:
        allowed_write_roots.append((ROOT / "develop_logs/notes").resolve())
    if "pytest" in sys.modules or os.environ.get("M2_PDV2_ALLOW_TMP_WRITE") == "1":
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
            if is_forbidden_path_pdv2_recheck(s):
                denied.append(s)
                raise PermissionError(f"M2_PDV2_forbidden_path: {s}")
            if writing:
                rp = Path(os.path.abspath(s)).resolve()
                if rp in _IMMUTABLE_NOTE_PATHS:
                    denied.append(f"WRITE_FROZEN_NOTE:{s}")
                    raise PermissionError(f"M2_PDV2_write_to_frozen_20261202_note_denied: {s}")
                if not any(rp == root or root in rp.parents for root in allowed_write_roots):
                    denied.append(f"WRITE:{s}")
                    raise PermissionError(f"M2_PDV2_write_outside_recheck_root: {s}")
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
    _RECHECK_GUARD_STATE = {
        "verified_assets_count": len(verified),
        "verified_assets": verified,
        "denied_attempts": denied,
        "out_recheck": str(OUT_RECHECK),
        "check_path": check_path,
    }
    return _RECHECK_GUARD_STATE


_STRACE_PATH_RE = re.compile(r'"(/[^"]+)"')
_EXIT_RE = re.compile(r"\+\+\+ (?:exited with (\d+)|killed by SIG\w+) \+\+\+")
_PYTEST_GC_DANGLING_TEST_RE = re.compile(
    r"^/tmp/pytest-of-[^/]+/(?:pytest-\d+|garbage-[^/]+)/test_symlink_alias_denied_"
)


def audit_pdv2_recheck_strace_logs(log_dir: Path | str = OUT_RECHECK_LOGS) -> dict[str, Any]:
    """Verify all strace logs in OUT_RECHECK_LOGS are closed (except active self) and have 0 forbidden accesses."""
    ldir = Path(log_dir)
    trace_files = sorted(
        p for p in ldir.glob("*.trace*") if p.is_file() and not p.name.endswith(".summary.json")
    )
    violations: list[dict[str, Any]] = []
    unclosed: list[str] = []
    pytest_gc_ignored = 0
    total_paths_checked = 0

    active_self = os.environ.get("M2_PDV2_ACTIVE_TRACE_NAME", "")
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
                if _PYTEST_GC_DANGLING_TEST_RE.match(p):
                    pytest_gc_ignored += 1
                    continue
                if is_forbidden_path_pdv2_recheck(p):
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
        "trace_files": [p.name for p in trace_files],
        "unclosed_trace_files": unclosed,
        "total_paths_checked": total_paths_checked,
        "pytest_gc_dangling_test_entries_ignored": pytest_gc_ignored,
        "total_violations": len(violations),
        "violations": violations[:50],
    }
