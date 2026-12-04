import hashlib
import json
import math
from pathlib import Path
from .security import checked_path


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with checked_path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def asset(path):
    return {"path": str(checked_path(path)), "sha256": sha256(path)}


def verify(ref):
    if sha256(ref["path"]) != ref["sha256"]:
        raise ValueError("SHA256 mismatch: " + ref["path"])
    return ref


def read_json(path):
    return json.loads(checked_path(path).read_text())


def read_ref(ref):
    verify(ref)
    return read_json(ref["path"])


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    p = checked_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x") as f:
        json.dump(clean(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
    return asset(p)
