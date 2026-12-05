"""Lexical denial before metadata, component-wise link checks, inherited audit guard."""

import os
import re
import stat
import sys
from pathlib import Path


class ForbiddenPath(PermissionError):
    pass


# One supervisor (or sandbox process) is dedicated to one registered clip.
_EVAL_FILES = frozenset()
_EVAL_RUN = None
_EVAL_PARENTS = frozenset()
_EVAL_ALIASES = ()


def authorize_evaluation(token, out, config):
    from .evaluation import permit

    global _EVAL_FILES, _EVAL_RUN, _EVAL_PARENTS
    if _EVAL_RUN is not None:
        raise ForbiddenPath("evaluation authorization already installed")
    files = permit(token, out, config)
    for filename in files:
        normalized = filename.lower().replace("__", "/")
        if re.search(r"(?:andy[/_]+|participant[/_]+)(?:5124|909|2193|8524)(?:\D|$)|subject[/_]?4[/_].*stsweaklegs1|subject[/_]?11[/_].*squatsasym1|5319[/_].*s2t2|grouvel|laas|orthoload|grand[ _-]?challenge", normalized):
            raise ForbiddenPath("excluded input named in authorization")
    _EVAL_FILES = frozenset(files)
    _EVAL_RUN = str(out)
    _EVAL_PARENTS = frozenset(str(parent) for f in (*files, str(out)) for parent in Path(f).parents)


def _check_evaluation_data(path):
    if _EVAL_RUN is None or not path.startswith("/media/"):
        return
    if path in _EVAL_FILES or path in _EVAL_PARENTS or path == _EVAL_RUN or path.startswith(_EVAL_RUN + "/"):
        return
    if any(path == alias or path.startswith(alias + "/") or alias.startswith(path + "/") for alias in _EVAL_ALIASES):
        return
    raise ForbiddenPath("data outside authorized clip: " + path)


def deny_name(path):
    s = os.fsdecode(path).replace("\\", "/")
    normalized = s.replace("__", "/").lower()
    bad = (
        re.search(r"grouvel|laas|orthoload|grand[ _-]?challenge", normalized)
        or re.search(
            r"(?:benchmark|benchmarks).*?(?:held.?out|test|tasks|rows|baseline)",
            normalized,
        )
        or re.search(
            r"(?:andy[/_]+|participant[_/])(5124|909|2193|8524)(?:\D|$)", normalized
        )
        or ("5319" in normalized and "s2t2" in normalized)
        or ("subject4" in normalized and "stsweaklegs1" in normalized)
        or ("subject11" in normalized and "squatsasym1" in normalized)
        or re.search(r"(?:han[/_]+|/raw/|/)(s003|s005|s007)(?:[/_.]|$)", normalized)
        or "phase2_2ccz45gl" in normalized
        or "/home/heinrich/moriongen/" in normalized
        or normalized == "/home/heinrich/moriongen"
    )
    if "/moriongen/batch_runs/" in normalized and not (
        s in _EVAL_FILES or any(f.startswith(s.rstrip("/") + "/") for f in _EVAL_FILES)
    ):
        bad = True
    if bad:
        raise ForbiddenPath("sealed path denied before metadata: " + s)
    return s


_LSTAT = os.lstat
_READLINK = os.readlink


def checked_path(path):
    s = deny_name(path)
    if "/moriongen/batch_runs/" in os.path.abspath(s).lower():
        if s not in _EVAL_FILES or os.path.normpath(s) != s:
            raise ForbiddenPath("unregistered batch input")
    _check_evaluation_data(os.path.abspath(s))
    # Check raw spelling too: normpath must never erase a sealed component.
    pending = os.path.abspath(s).split("/")
    resolved = "/"
    links = 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            resolved = os.path.dirname(resolved)
            continue
        candidate = os.path.join(resolved, part)
        deny_name(candidate)
        try:
            mode = _LSTAT(candidate).st_mode
        except (FileNotFoundError, NotADirectoryError):
            resolved = candidate
            continue
        if stat.S_ISLNK(mode):
            target = _READLINK(candidate)
            deny_name(target)
            links += 1
            if links > 40:
                raise ForbiddenPath("symlink cycle")
            expanded = os.path.join(
                target if os.path.isabs(target) else os.path.join(resolved, target),
                *pending
            )
            deny_name(expanded)
            pending = expanded.split("/")
            resolved = "/"
        else:
            resolved = candidate
    if "/moriongen/batch_runs/" in resolved.lower() and resolved not in _EVAL_FILES:
        raise ForbiddenPath("unregistered resolved batch input")
    _check_evaluation_data(resolved)
    return Path(resolved)


def install_guard(output, audit_path, aliases=()):
    global _EVAL_ALIASES
    if _EVAL_RUN is not None and str(output) != _EVAL_RUN:
        raise ForbiddenPath("evaluation writes outside registered run")
    if _EVAL_RUN is not None:
        from .evaluation import MEDIA
        allowed = {str(MEDIA / "outputs" / rel) for rel in (
            "20261130_s8_core2b_opencap_confirmation",
            "20261129_s8_core1_han_force_audit_and_closure/registration.json",
            "20261202_m2_m3_upper_validation/m3_hyoid/model_cache")}
        for entry in aliases:
            if entry["target"] not in allowed or not Path(entry["source"]).resolve().is_relative_to(output):
                raise ForbiddenPath("invalid run-local compatibility mount")
        _EVAL_ALIASES = tuple(entry["target"] for entry in aliases)
    output = str(checked_path(output))
    audit_path = str(checked_path(audit_path))
    log = open(audit_path, "x", buffering=1)
    state = {"opens": 0, "denied": 0}
    busy = False

    def check(path, writing=False):
        if not isinstance(path, (str, bytes, os.PathLike)):
            return None
        p = str(checked_path(path))
        if writing:
            for alias in aliases:
                target = alias["target"]
                if alias.get("writable") and (
                    p == target or p.startswith(target + "/")
                ):
                    p = str(checked_path(alias["source"] + p[len(target) :]))
                    break
        if (
            writing
            and p != "/dev/null"
            and not (p == output or p.startswith(output + "/"))
        ):
            raise ForbiddenPath("write outside run: " + p)
        return p

    def hook(event, args):
        nonlocal busy
        if busy:
            return
        busy = True
        try:
            if event == "open":
                flags = args[2] or 0
                mode = args[1]
                writing = bool(
                    flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
                ) or (isinstance(mode, str) and any(x in mode for x in "wax+"))
                p = check(args[0], writing)
                if p:
                    import json

                    state["opens"] += 1
                    log.write(json.dumps({"path": p, "write": writing}) + "\n")
            elif event in ("os.listdir", "os.scandir"):
                check(args[0])
            elif event in ("os.mkdir", "os.remove", "os.rmdir", "os.chmod"):
                check(args[0], True)
            elif event in ("os.rename", "os.link", "os.symlink"):
                check(args[0])
                check(args[1], True)
        except ForbiddenPath:
            state["denied"] += 1
            raise
        finally:
            busy = False

    sys.addaudithook(hook)
    for name in ("stat", "lstat", "listdir", "scandir", "readlink"):
        orig = getattr(os, name)

        def wrapped(path, *args, _original=orig, **kwargs):
            if not busy:
                check(path)
            return _original(path, *args, **kwargs)

        setattr(os, name, wrapped)
    return state
