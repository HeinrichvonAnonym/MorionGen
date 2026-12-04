"""Lexical denial before metadata, component-wise link checks, inherited audit guard."""

import os
import re
import stat
import sys
from pathlib import Path


class ForbiddenPath(PermissionError):
    pass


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
    if bad:
        raise ForbiddenPath("sealed path denied before metadata: " + s)
    return s


_LSTAT = os.lstat
_READLINK = os.readlink


def checked_path(path):
    s = deny_name(path)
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
    return Path(resolved)


def install_guard(output, audit_path, aliases=()):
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
